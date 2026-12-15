import { readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import process from 'node:process'

import {
  createGeminiCompletionCriticAdapter,
  loadCriticCalibrationLockSync,
} from '../../../packages/game-agent-node/dist/index.mjs'

interface ExistingAchievedRow {
  sample_key: string
  splits: string[]
  source: string
  group_key: string
  sample_id?: string
  goal: string
  action?: unknown
  rationale?: string
  poisoned_settlement_rule?: boolean
  images: string[]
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
  const reportPath = resolve(repoRoot, 'services/game-data-flywheel/fixtures/critic-calibration-v2/calibration-report.json')
  const lock = loadCriticCalibrationLockSync(reportPath)
  if (!lock || !lock.primaryModel || lock.calibratedModels.length === 0) {
    throw new Error(`Calibration lock missing or has zero calibrated models: ${reportPath}`)
  }

  const stageA = resolve(repoRoot, 'tmp/game-data-flywheel/v4_3_stage_a_clean')
  const v42Staging = resolve(repoRoot, 'tmp/game-data-flywheel/v4_2_atomic_staging')
  const inPath = resolve(stageA, 'gemini_achieved_verdicts.jsonl')
  const outPath = resolve(stageA, 'gemini_achieved_verdicts.jsonl')
  const summaryPath = resolve(stageA, 'gemini_achieved_summary.json')

  const rows = (await readFile(inPath, 'utf8'))
    .split(/\r?\n/)
    .map(l => l.trim())
    .filter(Boolean)
    .map(l => JSON.parse(l) as ExistingAchievedRow)

  const adapter = createGeminiCompletionCriticAdapter({
    model: lock.primaryModel,
    calibrationReportPath: reportPath,
    dotEnvPath: resolve(repoRoot, '.env'),
    maxOutputTokens: 2048,
    timeoutMs: 45_000,
  })

  process.stdout.write(
    `[locked-achieved-audit] Re-auditing ${rows.length} unique achieved samples via LOCKED M2-4 adapter: `
    + `primary=${lock.primaryModel} fallbacks=[${lock.calibratedFallbackModels.join(',')}] `
    + `template=${lock.promptTemplateVersion} runId=${lock.calibrationRunId}\n`,
  )

  const t0 = Date.now()
  let done = 0
  const outRows = await runPool(rows, 4, async (r, i) => {
    const imgs = (r.images ?? []).map(rel => resolve(v42Staging, rel))
    const currPath = imgs[imgs.length - 1]
    const prevPath = imgs.length >= 2 ? imgs[imgs.length - 2] : undefined
    const startPath = imgs.length >= 3 ? imgs[0] : undefined

    const res = await adapter.verifyCompletion({
      sessionId: `m2_6_offline_audit:${r.source}:${r.sample_key}`,
      gameId: r.source || 'unknown',
      goal: r.goal || '',
      stepIndex: i + 1,
      trigger: 'model_claim',
      modelClaimedGoalStatus: 'achieved',
      ...(startPath ? { startFrame: { path: startPath } } : {}),
      ...(prevPath ? { previousFrame: { path: prevPath } } : {}),
      currentFrame: { path: currPath },
    })

    done++
    if (done % 15 === 0 || done === rows.length) {
      process.stdout.write(`  [locked-achieved-audit] ${done}/${rows.length} (${((Date.now() - t0) / 1000).toFixed(1)}s)\n`)
    }

    return {
      sample_key: r.sample_key,
      splits: r.splits,
      source: r.source,
      group_key: r.group_key,
      sample_id: r.sample_id,
      goal: r.goal,
      action: r.action,
      rationale: r.rationale,
      poisoned_settlement_rule: Boolean(r.poisoned_settlement_rule),
      images: r.images,
      verdict: res.verdict,
      evidence: res.evidence,
      verifier: `gemini_critic:${res.model}`,
      model: res.model,
      promptTemplateVersion: res.promptTemplateVersion ?? lock.promptTemplateVersion,
      calibrationRunId: res.calibrationRunId ?? lock.calibrationRunId,
      ...(res.fallbackFromModel ? { fallbackFromModel: res.fallbackFromModel } : {}),
      ...(res.fallbackReason ? { fallbackReason: res.fallbackReason } : {}),
      latency_ms: res.latencyMs,
      prompt_tokens: res.inputTokens ?? 0,
      completion_tokens: res.outputTokens ?? 0,
      est_cost_usd: res.estimatedCostUsd ?? 0,
    }
  })

  await writeFile(outPath, `${outRows.map(r => JSON.stringify(r)).join('\n')}\n`, 'utf8')

  const verdictTotals: Record<string, number> = {}
  const bySourceVerdict: Record<string, number> = {}
  const fallbackEvents: Array<Record<string, unknown>> = []
  let poisonedCount = 0
  let totalCost = 0
  let totalLat = 0
  for (const r of outRows) {
    verdictTotals[r.verdict] = (verdictTotals[r.verdict] ?? 0) + 1
    const k = `${r.source}:${r.verdict}`
    bySourceVerdict[k] = (bySourceVerdict[k] ?? 0) + 1
    if (r.poisoned_settlement_rule)
      poisonedCount++
    totalCost += Number(r.est_cost_usd ?? 0)
    totalLat += Number(r.latency_ms ?? 0)
    if ('fallbackFromModel' in r)
      fallbackEvents.push({ sample_key: r.sample_key, model: r.model, fallbackFromModel: r.fallbackFromModel, fallbackReason: r.fallbackReason })
  }

  const summary = {
    schemaVersion: 'm2_6_locked_achieved_audit.v1',
    auditedAt: new Date().toISOString(),
    model: lock.primaryModel,
    calibratedFallbackModels: lock.calibratedFallbackModels,
    promptTemplateVersion: lock.promptTemplateVersion,
    calibrationRunId: lock.calibrationRunId,
    total_unique_achieved_audited: outRows.length,
    verdict_totals: verdictTotals,
    poisoned_settlement_rule_text_count: poisonedCount,
    fallback_count: fallbackEvents.length,
    by_source_verdict: Object.fromEntries(Object.entries(bySourceVerdict).sort()),
    avg_latency_ms: Number((totalLat / Math.max(1, outRows.length)).toFixed(1)),
    total_est_cost_usd: Number(totalCost.toFixed(6)),
  }
  await writeFile(summaryPath, `${JSON.stringify(summary, null, 2)}\n`, 'utf8')
  process.stdout.write(`[locked-achieved-audit] Done!\n${JSON.stringify(summary, null, 2)}\n`)
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
