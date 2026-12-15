import type {
  AtomicRawTurnRecord,
  AtomicSurfaceObservation,
  CompletionVerdictStatus,
} from '../src'

import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  appendNarrativeEvidence,
  buildAtomicGameAgentPrompt,
  buildCompletionCriticPrompts,
  COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
  COMPLETION_CRITIC_SYSTEM_PROMPT,
  createGenericVisualPlaceMemory,
  evaluateDeclarativeSuccessCriteria,
  formatCompletionRejectionScratchpad,
  formatPassiveVisualPlaceTopology,
  recordVisualPlace,
  recordVisualPlaceActionOutcome,
  recordVisualPlaceTransition,
  replayRawTurnTrajectory,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
  selectBudgetedNarrativeEvidence,
  verifyStepCompletion,
} from '../src'
import { createMockPixelGamepadAtomicProfile } from '../src/testing'

function loadFixtureTurns(fileName: string): AtomicRawTurnRecord[] {
  const filePath = resolve(__dirname, 'fixtures', fileName)
  return readFileSync(filePath, 'utf8')
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(Boolean)
    .map(line => JSON.parse(line) as AtomicRawTurnRecord)
}

describe('m2-4 runtime completion verifier & m2-5 passive v2.1 spatial topology', () => {
  it('evaluates declarative SuccessCriteriaConfig (stableFrames, noActiveDialog, text, scene_reached) and fails closed on critic errors', async () => {
    const sampleObs: AtomicSurfaceObservation = {
      observationId: 'obs-sc-1',
      surfaceHash: 'hash-sc-1',
      surfaceMode: 'pixel',
      title: 'Indoor Reception',
      url: 'headless://vbam/center_indoor',
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
      frameMetrics: {
        frameNumber: 240,
        meanLuminance: 162,
        isDarkFrame: false,
        perceptualHash: '01adcde8a6052585',
        diffFromStart: 0.281,
      },
      visibleTextBlocks: [{ region: 'banner', text: 'Pokemon Center Hall' }],
      elements: [],
      diffFromPrevious: {
        changed: false,
        addedElements: [],
        removedElements: [],
        changedElements: [],
        addedTextSnippets: [],
        removedTextSnippets: [],
        pixelDiffRatio: 0.001,
      },
      screenshotBase64: 'SU5ET09SX0ZSQU1F',
      capturedAt: '2026-12-10T00:00:00.000Z',
      evidenceRefs: ['test:sc:1'],
    }

    const dialogBlocked = evaluateDeclarativeSuccessCriteria({
      criteria: {
        stableFrames: 1,
        noActiveDialog: true,
        text: '/Center Hall/i',
        scene_reached: {
          perceptualHash: '01adcde8a6052585',
          minDiffFromStart: 0.25,
          urlIncludes: 'center_indoor',
          titleIncludes: 'Reception',
        },
      },
      observation: sampleObs,
      consecutiveStableFrames: 1,
      bottomOcrText: '好的，请耐心等待几秒钟。',
    })
    expect(dialogBlocked.passed).toBe(false)
    expect(dialogBlocked.evidence).toContain('active dialog still open')

    const allMet = evaluateDeclarativeSuccessCriteria({
      criteria: {
        stableFrames: 1,
        noActiveDialog: true,
        text: '/Center Hall/i',
        scene_reached: {
          perceptualHash: '01adcde8a6052585',
          minDiffFromStart: 0.25,
          urlIncludes: 'center_indoor',
          titleIncludes: 'Reception',
        },
      },
      observation: sampleObs,
      consecutiveStableFrames: 1,
      bottomOcrText: undefined,
    })
    expect(allMet.passed).toBe(true)

    // Fail-closed test: throwing critic adapter MUST result in unverified and max_steps (NEVER completed)
    const baseProfile = createMockPixelGamepadAtomicProfile()
    const profileWithoutCriteria = {
      ...baseProfile,
      successCriteria: undefined,
    }
    let stepSeq = 0
    const failClosedSession = await runAtomicGameAgentSession({
      profile: profileWithoutCriteria,
      arm: 'airi-tiered-full',
      maxSteps: 3,
      enableModelGoalCompletion: true,
      criticAdapter: {
        verifyCompletion: async () => {
          throw new Error('Simulated Gemini critic network timeout')
        },
      },
      driver: {
        observe: async () => ({
          ...sampleObs,
          observationId: `obs-fc-${++stepSeq}`,
          surfaceHash: `hash-fc-${stepSeq}`,
        }),
        executeAction: async () => ({
          dispatched: true,
          actionSummary: 'wait(500ms)',
          afterObservation: {
            ...sampleObs,
            observationId: `obs-fc-${++stepSeq}`,
            surfaceHash: `hash-fc-${stepSeq}`,
          },
          evidenceRefs: ['fc'],
        }),
      },
      modelAdapter: {
        invoke: async req => ({
          requestId: req.requestId,
          adapterId: 'mock',
          latencyMs: 1,
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'wait', ms: 500 },
            goalStatus: 'achieved',
            rationale: 'Claim achieved while critic is unreachable',
            memoryNotes: [],
          }),
        }),
      },
    })

    expect(failClosedSession.outcome).toBe('max_steps')
    expect(failClosedSession.trace.every(t => t.completionVerification?.verdict === 'unverified')).toBe(true)
  })

  it('rejects real v42 T2 step-11 mid-healing false-positive achieved claim and writes rejection feedback to scratchpad', async () => {
    const t2Turns = loadFixtureTurns('m2-4-pixel-t2-false-positive.v1.jsonl')
    expect(t2Turns.at(-1)?.stepIndex).toBe(11)
    expect(t2Turns.at(-1)?.chosenGoalStatus).toBe('achieved')

    const report = await replayRawTurnTrajectory(t2Turns, {
      fixtureId: 'm2-4-pixel-t2-false-positive.v1.jsonl',
      tuning: { promptMode: 'v1-sft-compat' },
      enableModelGoalCompletion: true,
      comparePrompts: false,
      checkTierParity: false,
    })

    expect(report.sessionResult.outcome).toBe('max_steps')
    const lastStep = report.sessionResult.trace.at(-1)!
    expect(lastStep.completionVerification?.verdict).toBe('not_achieved')
    const scratchpadLine = formatCompletionRejectionScratchpad(lastStep.completionVerification!)
    expect(scratchpadLine).toContain('Completion Verifier Rejected goalStatus="achieved"')
  })

  it('rejects real v42 endgame T3 step-32 mid-exp-dialogue false-positive achieved claim', async () => {
    const t3Turns = loadFixtureTurns('m2-4-pixel-t3-false-positive.v1.jsonl')
    expect(t3Turns.at(-1)?.chosenGoalStatus).toBe('achieved')

    const report = await replayRawTurnTrajectory(t3Turns, {
      fixtureId: 'm2-4-pixel-t3-false-positive.v1.jsonl',
      tuning: { promptMode: 'v1-sft-compat' },
      enableModelGoalCompletion: true,
      comparePrompts: false,
      checkTierParity: false,
    })

    expect(report.sessionResult.outcome).toBe('max_steps')
    expect(report.sessionResult.trace.at(-1)?.completionVerification?.verdict).toBe('not_achieved')
  })

  it('recovers real v42 T1 indoor entry missed completion via proactive verifier_detected check', async () => {
    const t1Turns = loadFixtureTurns('m2-4-pixel-t1-verifier-detected.v1.jsonl')
    expect(t1Turns.every(t => t.chosenGoalStatus !== 'achieved')).toBe(true)

    const report = await replayRawTurnTrajectory(t1Turns, {
      fixtureId: 'm2-4-pixel-t1-verifier-detected.v1.jsonl',
      tuning: { promptMode: 'v1-sft-compat' },
      enableModelGoalCompletion: true,
      comparePrompts: false,
      checkTierParity: false,
    })

    expect(report.sessionResult.outcome).toBe('completed')
    expect(report.sessionResult.completionSource).toBe('verifier_detected')
    expect(report.sessionResult.steps).toBeLessThan(t1Turns.length)
  })

  it('injects passive spatial topology summary in v2.1 (marking tree-front up blocked & left untried) while keeping v1 prompts untouched', () => {
    const v21Turns = loadFixtureTurns('m2-5-pixel-t4-topology.v2_1.jsonl')
    const treeFrontStep = v21Turns.find(t => t.stepIndex === 20)!
    expect(treeFrontStep).toBeDefined()

    const userPrompt = treeFrontStep.llmAttempts[0]!.userPrompt
    expect(userPrompt).toContain('Spatial Topology: blocked=[up, down]')
    expect(userPrompt).toContain('untried=[left]')

    // Unit verify v1-sft-compat & v2-structured do NOT inject passive topology line, only v2.1 does
    let mem = createGenericVisualPlaceMemory()
    mem = recordVisualPlace(mem, { perceptualHash: '81410428554a18a4', isDarkFrame: false, meanLuminance: 120 }, 1).memory
    mem = recordVisualPlace(mem, { perceptualHash: '0000ffff0000ffff', isDarkFrame: false, meanLuminance: 120 }, 2).memory
    mem = recordVisualPlaceActionOutcome(mem, 'place-001', 'up', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-001', 'up', 'unchanged')
    mem = recordVisualPlaceTransition(mem, { fromPlaceId: 'place-001', toPlaceId: 'place-002', actionKey: 'right', stepIndex: 2 })

    const summary = formatPassiveVisualPlaceTopology(mem, {
      currentPlaceId: 'place-001',
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
    })
    expect(summary).toContain('Spatial Topology: blocked=[up] | passable=[right->place-002] | untried=[down, left]')

    const obs: AtomicSurfaceObservation = {
      observationId: 'obs-p',
      surfaceHash: 'hash-p',
      surfaceMode: 'pixel',
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
      visibleTextBlocks: [],
      elements: [],
      screenshotBase64: 'RlJBTUU=',
      capturedAt: '2026-12-10T00:00:00.000Z',
      evidenceRefs: ['p'],
    }
    const v1Rendered = buildAtomicGameAgentPrompt({
      profile: createMockPixelGamepadAtomicProfile(),
      toolDescriptors: [],
      observation: obs,
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: false,
      stepIndex: 3,
      passiveTopologySummary: summary,
      tuning: resolveRuntimeTuning({ promptMode: 'v1-sft-compat' }),
    })
    expect(v1Rendered.user).not.toContain('Spatial Topology:')

    const v21Rendered = buildAtomicGameAgentPrompt({
      profile: createMockPixelGamepadAtomicProfile(),
      toolDescriptors: [],
      observation: obs,
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: false,
      stepIndex: 3,
      passiveTopologySummary: summary,
      tuning: resolveRuntimeTuning({ promptMode: 'v2.1' }),
    })
    expect(v21Rendered.user).toContain('Spatial Topology: blocked=[up] | passable=[right->place-002] | untried=[down, left]')

    const v22Rendered = buildAtomicGameAgentPrompt({
      profile: createMockPixelGamepadAtomicProfile(),
      toolDescriptors: [],
      observation: obs,
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: false,
      stepIndex: 3,
      passiveTopologySummary: summary,
      tuning: resolveRuntimeTuning({ promptMode: 'v2.2' }),
    })
    expect(v22Rendered.user).toContain('Spatial Topology: blocked=[up] | passable=[right->place-002] | untried=[down, left]')
  })

  it('enforces critic-goal-verifier.v2 blind prompts (no modelClaimedGoalStatus leak) and RuntimeTuning-budgeted narrative evidence logs', async () => {
    expect(COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION).toBe('critic-goal-verifier.v2')

    let log = appendNarrativeEvidence([], { stepIndex: 8, source: 'ocr_bottom', text: '好的，请耐心等待几秒钟。' })
    log = appendNarrativeEvidence(log, { stepIndex: 9, source: 'ocr_bottom', text: '好的，  请耐心等待几秒钟。' })
    log = appendNarrativeEvidence(log, { stepIndex: 18, source: 'ocr_bottom', text: '我们已经把你的宝可梦恢复到最佳状态了！' })
    log = appendNarrativeEvidence(log, { stepIndex: 20, source: 'ocr_bottom', text: '我们期待与您再次见面！' })
    expect(log).toHaveLength(3)

    const tightBudget = selectBudgetedNarrativeEvidence(log, { maxItems: 2, maxChars: 400 })
    expect(tightBudget.map(e => e.stepIndex)).toEqual([18, 20])

    const blindPrompts = buildCompletionCriticPrompts({
      gameId: 'pixel-pokemon-atomic-v1_T2_indoor_heal_navigation',
      goal: '向上走到柜台前完成恢复并关闭对话框。',
      stepIndex: 21,
      trigger: 'model_claim',
      frameLabels: ['START_FRAME', 'PREV_FRAME', 'CURRENT_FRAME'],
      narrativeEvidence: tightBudget,
      narrativeCollectionEnabled: true,
    })

    expect(blindPrompts.user).not.toContain('modelClaimedGoalStatus')
    expect(blindPrompts.user).toContain('Verification Trigger: model_claim')
    expect(blindPrompts.user).toContain('Episode Key Text Evidence Log (status=collected_readonly):')
    expect(blindPrompts.user).toContain('- [step 18] (ocr_bottom) 我们已经把你的宝可梦恢复到最佳状态了！')
    expect(blindPrompts.user).toContain('- [step 20] (ocr_bottom) 我们期待与您再次见面！')

    const noOcrPrompts = buildCompletionCriticPrompts({
      gameId: 'pixel-pokemon-atomic-v1_T2_indoor_heal_navigation',
      goal: '向上走到柜台前完成恢复并关闭对话框。',
      stepIndex: 21,
      trigger: 'proactive_candidate',
      frameLabels: ['START_FRAME', 'CURRENT_FRAME'],
      narrativeEvidence: [],
      narrativeCollectionEnabled: false,
    })
    expect(noOcrPrompts.user).toContain('status=unavailable_no_ocr')
    expect(noOcrPrompts.system).toContain('History-Dependent Goals Gate')
  })

  it('replays all 48 user-confirmed critic-calibration-v2 cases offline with zero network calls and enforces SHA lock & FA=0 / FR<=10% gate', async () => {
    const calPath = resolve(__dirname, 'fixtures/critic-calibration/recorded-calibration-v2.json')
    const bundle = JSON.parse(readFileSync(calPath, 'utf8')) as {
      calibrationRunId: string
      promptTemplateVersion: string
      systemPromptSha256: string
      maxFalseAcceptRate: number
      maxFalseRejectRate: number
      primaryModel: string
      calibratedModels: string[]
      cases: Array<{
        caseId: string
        slug: string
        stratum: string
        gameId: string
        goal: string
        stepIndex: number
        modelClaimedGoalStatus: 'in_progress' | 'achieved'
        groundTruthVerdict: 'achieved' | 'not_achieved' | 'unverified'
        humanConfirmed?: boolean
        narrativeCollectionEnabled?: boolean
        narrativeEvidence?: Array<{ stepIndex: number, source: 'visible_text' | 'ocr_bottom' | 'ocr_tool', text: string }>
        labelerRationale?: string
      }>
      models: Record<string, {
        model: string
        verdicts: Array<{
          caseId: string
          predictedVerdict: CompletionVerdictStatus
          evidence: string
          latencyMs: number
        }>
      }>
    }

    // Strict prompt template SHA-256 & version lock: any edit to COMPLETION_CRITIC_SYSTEM_PROMPT requires a fresh calibration run
    const liveSysSha = createHash('sha256').update(COMPLETION_CRITIC_SYSTEM_PROMPT, 'utf8').digest('hex')
    expect(bundle.promptTemplateVersion).toBe(COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION)
    expect(liveSysSha).toBe(bundle.systemPromptSha256)
    expect(bundle.cases.length).toBe(48)
    expect(bundle.cases.every(c => c.humanConfirmed === true)).toBe(true)

    // Verify mandatory strata coverage including same-visual different-history hard negatives
    const strata = new Set(bundle.cases.map(c => c.stratum))
    expect(strata.has('t1_entered_true_pos')).toBe(true)
    expect(strata.has('t2_mid_heal_false_pos')).toBe(true)
    expect(strata.has('t2_healed_true_pos')).toBe(true)
    expect(strata.has('t3_xp_dialog_false_pos')).toBe(true)
    expect(strata.has('platinum_fly_map_false_pos')).toBe(true)
    expect(strata.has('same_visual_diff_history_false_pos')).toBe(true)
    expect(strata.has('same_visual_diff_history_no_evidence')).toBe(true)

    const settledObs: AtomicSurfaceObservation = {
      observationId: 'cal-obs',
      surfaceHash: 'cal-hash',
      surfaceMode: 'pixel',
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
      frameMetrics: { frameNumber: 100, meanLuminance: 140, isDarkFrame: false },
      visibleTextBlocks: [],
      elements: [],
      capturedAt: '2026-12-10T00:00:00.000Z',
      evidenceRefs: ['cal'],
    }

    // Offline replay of all 48 cases across every calibrated model through production verifyStepCompletion
    for (const modelName of bundle.calibratedModels) {
      const modelEntry = bundle.models[modelName]!
      expect(modelEntry).toBeDefined()
      const verdictByCase = new Map(modelEntry.verdicts.map(v => [v.caseId, v]))

      let positives = 0
      let negatives = 0
      let falseAccepts = 0
      let falseRejects = 0

      for (const c of bundle.cases) {
        expect((c.labelerRationale ?? '').trim().length).toBeGreaterThan(8)
        const recorded = verdictByCase.get(c.caseId)!
        expect(recorded).toBeDefined()

        const verified = await verifyStepCompletion({
          sessionId: `cal-${c.caseId}`,
          stepIndex: c.stepIndex,
          profile: {
            profileId: `cal-${c.gameId}`,
            gameId: c.gameId,
            displayName: c.slug,
            entryUrl: `cal://${c.gameId}`,
            goal: c.goal,
            safetyPolicy: { forbiddenTextPatterns: [] },
          },
          afterEval: { isTerminal: false },
          afterObs: settledObs,
          isPixelObs: true,
          chosenGoalStatus: c.modelClaimedGoalStatus,
          isProactiveCandidate: c.modelClaimedGoalStatus !== 'achieved',
          consecutiveStableFrames: 2,
          narrativeEvidence: c.narrativeEvidence,
          narrativeCollectionEnabled: c.narrativeCollectionEnabled,
          currentFrame: { base64: 'Q0FMX0ZSQU1F' },
          criticAdapter: {
            verifyCompletion: async () => ({
              verdict: recorded.predictedVerdict,
              evidence: recorded.evidence,
              model: modelName,
              promptTemplateVersion: bundle.promptTemplateVersion,
              calibrationRunId: bundle.calibrationRunId,
              provisionalCalibration: false,
              latencyMs: 0,
            }),
          },
        })

        expect(verified.record?.verifier.model).toBe(modelName)
        expect(verified.record?.verifier.promptTemplateVersion).toBe(COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION)
        expect(verified.record?.verifier.calibrationRunId).toBe(bundle.calibrationRunId)
        expect(verified.record?.verifier.provisionalCalibration).toBe(false)

        if (c.groundTruthVerdict === 'achieved') {
          positives += 1
          if (!verified.completed)
            falseRejects += 1
        }
        else {
          negatives += 1
          if (verified.completed)
            falseAccepts += 1
        }
      }

      const faRate = falseAccepts / negatives
      const frRate = falseRejects / positives
      expect(faRate).toBeLessThanOrEqual(bundle.maxFalseAcceptRate)
      expect(frRate).toBeLessThanOrEqual(bundle.maxFalseRejectRate)
      if (modelName === bundle.primaryModel) {
        expect(falseAccepts).toBe(0)
        expect(falseRejects).toBe(0)
      }
    }
  })
})
