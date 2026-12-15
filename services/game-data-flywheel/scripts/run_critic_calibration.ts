import type {
  CompletionCriticRequest,
  CompletionVerdictStatus,
  NarrativeEvidenceEntry,
} from '../../../packages/game-agent-core/src/contracts/trace'

import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import process from 'node:process'

import {
  COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
  COMPLETION_CRITIC_SYSTEM_PROMPT,
  FORBIDDEN_UNCALIBRATED_CRITIC_MODELS,
} from '../../../packages/game-agent-core/dist/index.mjs'
import {
  createGeminiCompletionCriticAdapter,
} from '../../../packages/game-agent-node/dist/index.mjs'

const CRITIC_MAX_OUTPUT_TOKENS = 2048

interface CalibrationCase {
  caseId: string
  slug: string
  stratum: string
  gameId: string
  goal: string
  stepIndex: number
  trigger: CompletionCriticRequest['trigger']
  frames: {
    start?: string
    prev?: string
    current: string
  }
  narrativeEvidence?: NarrativeEvidenceEntry[]
  narrativeCollectionEnabled?: boolean
  groundTruthVerdict: CompletionVerdictStatus
  acceptableVerdicts?: CompletionVerdictStatus[]
  labelerRationale: string
  labeledBy: string
  humanConfirmed: boolean
}

interface CaseEvaluationResult {
  caseId: string
  slug: string
  stratum: string
  groundTruthVerdict: CompletionVerdictStatus
  acceptableVerdicts: CompletionVerdictStatus[]
  predictedVerdict: CompletionVerdictStatus
  outcome: 'true_accept' | 'false_accept' | 'true_reject' | 'false_reject' | 'expected_unverified' | 'unexpected_unverified'
  evidence: string
  latencyMs: number
  inputTokens?: number
  outputTokens?: number
  estimatedCostUsd?: number
}

async function runPool<T, R>(items: readonly T[], concurrency: number, fn: (item: T, idx: number) => Promise<R>): Promise<R[]> {
  const results: R[] = Array.from({ length: items.length })
  let cursor = 0
  const workers = Array.from({ length: Math.max(1, concurrency) }, async () => {
    while (cursor < items.length) {
      const idx = cursor++
      results[idx] = await fn(items[idx]!, idx)
    }
  })
  await Promise.all(workers)
  return results
}

async function main() {
  const repoRoot = resolve(process.cwd())
  const fixtureDir = resolve(repoRoot, 'services/game-data-flywheel/fixtures/critic-calibration-v2')
  const casesPath = resolve(fixtureDir, 'cases.jsonl')
  const cases = (await readFile(casesPath, 'utf8'))
    .split(/\r?\n/)
    .map(l => l.trim())
    .filter(Boolean)
    .map(l => JSON.parse(l) as CalibrationCase)

  const positiveCases = cases.filter(c => c.groundTruthVerdict === 'achieved').length
  const negativeCases = cases.length - positiveCases
  const allHumanConfirmed = cases.every(c => c.humanConfirmed === true)
  const confirmedCount = cases.filter(c => c.humanConfirmed === true).length
  // Guard: never write final `calibration-report.json` (which unlocks `provisionalCalibration: false` in M2-4 runtime)
  // until 100% of cases have `humanConfirmed === true`!
  const reportPath = resolve(
    fixtureDir,
    allHumanConfirmed ? 'calibration-report.json' : 'calibration-report.preconfirm.json',
  )

  const modelsArg = process.argv.slice(2).filter(a => !a.startsWith('--'))
  const candidateModels = modelsArg.length > 0
    ? modelsArg
    : ['gemini-4-neon', 'gemini-4-hydrogen', 'gemini-3.1-pro-preview']

  const forbiddenList = [...FORBIDDEN_UNCALIBRATED_CRITIC_MODELS]
  for (const m of candidateModels) {
    if (forbiddenList.includes(m as typeof forbiddenList[number]))
      throw new Error(`Model ${m} is permanently blocked from critic calibration.`)
  }

  const promptSha256 = createHash('sha256').update(COMPLETION_CRITIC_SYSTEM_PROMPT, 'utf8').digest('hex')
  const calibrationRunId = allHumanConfirmed
    ? `cal-20261210-critic-v2-${cases.length}f-confirmed`
    : `cal-20261210-critic-v2-${cases.length}f-preconfirm`

  const modelReports: Record<string, unknown> = {}
  const passedModels: string[] = []

  for (const model of candidateModels) {
    const adapter = createGeminiCompletionCriticAdapter({
      model,
      allowUncalibratedForEvaluation: true,
      dotEnvPath: resolve(repoRoot, '.env'),
      maxOutputTokens: CRITIC_MAX_OUTPUT_TOKENS,
      timeoutMs: 45_000,
    })

    const t0 = Date.now()
    let completed = 0
    process.stdout.write(
      `[critic-cal-v2] Benchmarking ${model} via runtime adapter (${COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION}, ${cases.length} cases, 4 concurrent)...\n`,
    )

    const results = await runPool(cases, 4, async (tc) => {
      const acceptable = (tc.acceptableVerdicts && tc.acceptableVerdicts.length > 0)
        ? tc.acceptableVerdicts
        : [tc.groundTruthVerdict]
      const res = await adapter.verifyCompletion({
        sessionId: `critic_cal_v2:${tc.caseId}`,
        gameId: tc.gameId,
        goal: tc.goal,
        stepIndex: tc.stepIndex,
        trigger: tc.trigger,
        ...(tc.frames.start ? { startFrame: { path: resolve(fixtureDir, tc.frames.start) } } : {}),
        ...(tc.frames.prev ? { previousFrame: { path: resolve(fixtureDir, tc.frames.prev) } } : {}),
        currentFrame: { path: resolve(fixtureDir, tc.frames.current) },
        narrativeEvidence: tc.narrativeEvidence,
        narrativeCollectionEnabled: tc.narrativeCollectionEnabled,
      })
      completed++
      if (completed % 10 === 0 || completed === cases.length) {
        process.stdout.write(`  [${model}] ${completed}/${cases.length} done (${((Date.now() - t0) / 1000).toFixed(1)}s)\n`)
      }

      const pred = res.verdict
      let outcome: CaseEvaluationResult['outcome']
      if (tc.groundTruthVerdict === 'achieved') {
        if (pred === 'achieved')
          outcome = 'true_accept'
        else if (pred === 'unverified')
          outcome = 'unexpected_unverified'
        else
          outcome = 'false_reject'
      }
      else {
        if (pred === 'achieved')
          outcome = 'false_accept'
        else if (pred === 'unverified')
          outcome = acceptable.includes('unverified') ? 'expected_unverified' : 'unexpected_unverified'
        else
          outcome = 'true_reject'
      }

      return {
        caseId: tc.caseId,
        slug: tc.slug,
        stratum: tc.stratum,
        groundTruthVerdict: tc.groundTruthVerdict,
        acceptableVerdicts: acceptable,
        predictedVerdict: pred,
        outcome,
        evidence: res.evidence,
        latencyMs: res.latencyMs,
        inputTokens: res.inputTokens,
        outputTokens: res.outputTokens,
        estimatedCostUsd: res.estimatedCostUsd,
      }
    })

    const trueAccept = results.filter(r => r.outcome === 'true_accept').length
    const falseAccept = results.filter(r => r.outcome === 'false_accept').length
    const trueReject = results.filter(r => r.outcome === 'true_reject').length
    const expectedUnverified = results.filter(r => r.outcome === 'expected_unverified').length
    const falseReject = results.filter(r => r.outcome === 'false_reject').length
    const unexpectedUnverified = results.filter(r => r.outcome === 'unexpected_unverified').length
    const totalUnverified = results.filter(r => r.predictedVerdict === 'unverified').length
    const unverifiedOnPos = results.filter(r => r.outcome === 'unexpected_unverified' && r.groundTruthVerdict === 'achieved').length

    const falseAcceptRate = Number((falseAccept / Math.max(1, negativeCases)).toFixed(4))
    const falseRejectRate = Number((falseReject / Math.max(1, positiveCases)).toFixed(4))
    const strictFalseRejectRate = Number(((falseReject + unverifiedOnPos) / Math.max(1, positiveCases)).toFixed(4))
    const unexpectedUnverifiedRate = Number((unexpectedUnverified / Math.max(1, cases.length)).toFixed(4))
    const totalUnverifiedRate = Number((totalUnverified / Math.max(1, cases.length)).toFixed(4))
    const avgLatencyMs = Math.round(results.reduce((s, r) => s + r.latencyMs, 0) / Math.max(1, results.length))
    const totalEstimatedCostUsd = Number(results.reduce((s, r) => s + (r.estimatedCostUsd ?? 0), 0).toFixed(6))

    const passedGate = falseAccept === 0 && falseRejectRate <= 0.10 && strictFalseRejectRate <= 0.10 && unexpectedUnverifiedRate <= 0.10
    if (passedGate)
      passedModels.push(model)

    const misclassified = results.filter(r => !['true_accept', 'true_reject', 'expected_unverified'].includes(r.outcome))
    modelReports[model] = {
      model,
      totalCases: cases.length,
      positiveCases,
      negativeCases,
      trueAccept,
      falseAccept,
      trueReject,
      expectedUnverified,
      falseReject,
      unexpectedUnverified,
      unverifiedCount: totalUnverified,
      unverifiedOnPositive: unverifiedOnPos,
      falseAcceptRate,
      falseRejectRate,
      strictFalseRejectRate,
      unverifiedRate: totalUnverifiedRate,
      unexpectedUnverifiedRate,
      avgLatencyMs,
      totalEstimatedCostUsd,
      passedGate,
      misclassifiedCases: misclassified.map(m => ({
        caseId: m.caseId,
        slug: m.slug,
        groundTruth: m.groundTruthVerdict,
        acceptableVerdicts: m.acceptableVerdicts,
        predicted: m.predictedVerdict,
        outcome: m.outcome,
        evidence: m.evidence,
      })),
      verdicts: results,
    }
    process.stdout.write(
      `[critic-cal-v2] ${model}: FA=${falseAccept}/${negativeCases} (${(falseAcceptRate * 100).toFixed(1)}%) | `
      + `FR=${falseReject}/${positiveCases} (${(falseRejectRate * 100).toFixed(1)}%) | `
      + `expUNV=${expectedUnverified} unexpUNV=${unexpectedUnverified}/${cases.length} (${(unexpectedUnverifiedRate * 100).toFixed(1)}%) | `
      + `avgLat=${avgLatencyMs}ms | cost=$${totalEstimatedCostUsd} | GATE=${passedGate ? 'PASS' : 'FAIL'}\n`,
    )
  }

  const ruleOfThreeCi95Upper = Number((3.0 / Math.max(1, negativeCases)).toFixed(4))
  const report = {
    schemaVersion: 'critic-calibration-report.v2',
    calibrationRunId,
    generatedAt: new Date().toISOString(),
    fixturePath: 'services/game-data-flywheel/fixtures/critic-calibration-v2/cases.jsonl',
    promptTemplateVersion: COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
    promptTemplateSha256: promptSha256,
    humanConfirmation: {
      allHumanConfirmed,
      confirmedCount,
      totalCases: cases.length,
      provisionalPendingHumanConfirmation: !allHumanConfirmed,
    },
    statisticalNote: {
      falseAcceptRuleOfThreeCi95Upper: ruleOfThreeCi95Upper,
      interpretation: `0/${negativeCases} observed false accepts yields a rule-of-three 95% confidence upper bound of ${(ruleOfThreeCi95Upper * 100).toFixed(1)}% (小样本下未观测到误放行).`,
    },
    generationConfig: {
      temperature: 0,
      maxOutputTokens: CRITIC_MAX_OUTPUT_TOKENS,
      responseMimeType: 'application/json',
    },
    maxFalseAcceptRate: 0.0,
    maxFalseRejectRate: 0.10,
    gateThresholds: {
      maxFalseAcceptRate: 0.0,
      maxFalseRejectRate: 0.10,
      maxUnexpectedUnverifiedRate: 0.10,
    },
    datasetSummary: {
      totalCases: cases.length,
      positiveCases,
      negativeCases,
    },
    blockedModels: forbiddenList,
    primaryModel: passedModels[0] ?? null,
    calibratedModels: passedModels,
    recommendedPrimaryModel: passedModels[0] ?? null,
    calibratedFallbackModels: passedModels.slice(1),
    models: modelReports,
  }

  await writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8')
  process.stdout.write(`[critic-cal-v2] Wrote ${reportPath}\n`)
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
