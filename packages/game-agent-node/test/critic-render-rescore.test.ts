import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import {
  COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
  replayRawTurnTrajectory,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  createGeminiCompletionCriticAdapter,
  DEFAULT_CRITIC_CALIBRATION_REPORT_PATH,
  DEFAULT_GEMINI_CRITIC_MODEL,
  loadCriticCalibrationLockSync,
  loadRawTurnsFromJsonlFile,
  parseCriticCalibrationLockManifest,
  parseGeminiApiKeyFromDotEnvText,
  PROVISIONAL_V1_CRITIC_CALIBRATION_REPORT_PATH,
  renderRawTurnTrajectoryPrompts,
  rescoreRawTurnTrajectory,
  validateVerdictVersionCompatibility,
} from '../src'

describe('m2-4 & m2-5 gemini critic fail-closed contract, v2.1 prompt renderer, and trajectory rescorer', () => {
  it('parses .env #GEMINI key blocks without confusing other #section key= lines and never leaks keys on failure', async () => {
    const sampleDotEnv = [
      'DEEPSEEK_API_KEY=ds-123',
      '#智谱',
      'key = zhipu-wrong-key',
      '#GEMINI',
      'key = "AIzaSyTestSecretKey998877"',
      '#OTHER',
      'key = other-wrong-key',
    ].join('\n')

    expect(parseGeminiApiKeyFromDotEnvText(sampleDotEnv)).toBe('AIzaSyTestSecretKey998877')

    const seenUrls: string[] = []
    const seenHeaders: Array<Record<string, string>> = []

    const okCritic = createGeminiCompletionCriticAdapter({
      apiKey: 'AIzaSyTestSecretKey998877',
      calibrationReportPath: null,
      calibrationRunId: 'cal-test-v1',
      calibratedModels: ['gemini-4-neon'],
      fetchImpl: async (input, init) => {
        seenUrls.push(String(input))
        seenHeaders.push((init?.headers ?? {}) as Record<string, string>)
        return new Response(
          JSON.stringify({
            candidates: [{
              finishReason: 'STOP',
              content: {
                parts: [{
                  text: JSON.stringify({
                    verdict: 'not_achieved',
                    evidence: 'Active dialogue box "好的，请耐心等待几秒钟。" is still open.',
                  }),
                }],
              },
            }],
            usageMetadata: {
              promptTokenCount: 1200,
              candidatesTokenCount: 40,
            },
          }),
          { status: 200 },
        )
      },
    })

    const res = await okCritic.verifyCompletion({
      sessionId: 'test-s1',
      gameId: 'pokemon_t2',
      goal: 'Complete healing at Nurse Joy',
      stepIndex: 11,
      trigger: 'model_claim',
      modelClaimedGoalStatus: 'achieved',
      startFrame: { base64: 'U1RBUlRfRlJBTUU=' },
      currentFrame: { base64: 'Q1VSUl9GUkFNRQ==' },
    })

    expect(res.model).toBe(DEFAULT_GEMINI_CRITIC_MODEL)
    expect(res.promptTemplateVersion).toBe(COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION)
    expect(res.calibrationRunId).toBe('cal-test-v1')
    expect(res.verdict).toBe('not_achieved')
    expect(res.evidence).toContain('好的，请耐心等待几秒钟。')
    expect(res.estimatedCostUsd).toBeGreaterThan(0)
    expect(seenUrls[0]).not.toContain('AIzaSyTestSecretKey998877')
    expect(seenHeaders[0]?.['x-goog-api-key']).toBe('AIzaSyTestSecretKey998877')

    // Fail-closed test: network/timeout error that accidentally echoes secret MUST return unverified & redact key
    const failingCritic = createGeminiCompletionCriticAdapter({
      apiKey: 'AIzaSyTestSecretKey998877',
      calibrationReportPath: null,
      allowUncalibratedForEvaluation: true,
      fetchImpl: async () => {
        throw new Error('Request timed out with token AIzaSyTestSecretKey998877')
      },
    })
    const failedRes = await failingCritic.verifyCompletion({
      sessionId: 'test-s2',
      gameId: 'pokemon_t2',
      goal: 'Complete healing',
      stepIndex: 12,
      trigger: 'model_claim',
      modelClaimedGoalStatus: 'achieved',
      currentFrame: { base64: 'Q1VSUl9GUkFNRQ==' },
    })
    expect(failedRes.verdict).toBe('unverified')
    expect(failedRes.evidence).not.toContain('AIzaSyTestSecretKey998877')
    expect(failedRes.evidence).toContain('[REDACTED]')
  })

  it('re-renders v1 trajectories (and human zero-attempt turns) into byte-exact v2.2 prompts matching live runtime', async () => {
    const v1FixturePath = resolve(__dirname, '../../game-agent-core/test/fixtures/pixel-t1-center-entry.v1.jsonl')
    const v1Turns = await loadRawTurnsFromJsonlFile(v1FixturePath)

    // Simulate a human-collected turn on step 1 (empty llmAttempts)
    const humanLikeTurns = v1Turns.map((t, idx) => (idx === 0 ? { ...t, llmAttempts: [] } : t))

    const rendered = await renderRawTurnTrajectoryPrompts(humanLikeTurns)
    expect(rendered.promptFormatVersion).toBe('v2.2')
    expect(rendered.renderedRawTurns).toHaveLength(v1Turns.length)
    expect(rendered.renderedPrompts.length).toBeGreaterThanOrEqual(v1Turns.length)
    expect(rendered.renderedPrompts.some(p => p.userPrompt.includes('Spatial Topology:'))).toBe(true)
    expect(rendered.renderedPrompts.at(-1)?.userPrompt).toContain('place-001')

    const replay = await replayRawTurnTrajectory(rendered.renderedRawTurns, {
      tuning: {
        promptMode: 'v2.2',
        perception: { pixelTier2DualFrame: true },
      },
      enableModelGoalCompletion: false,
      comparePrompts: true,
      checkTierParity: true,
    })
    expect(replay.mismatches).toEqual([])
    expect(replay.parityPassed).toBe(true)
  })

  it('rescores false-positive claims to in_progress, recovers verifier_detected completions, and fails closed on unverified', async () => {
    const v1FixturePath = resolve(__dirname, '../../game-agent-core/test/fixtures/pixel-t1-center-entry.v1.jsonl')
    const baseTurns = await loadRawTurnsFromJsonlFile(v1FixturePath)

    // Case A: Step 6 model claimed `achieved`, but critic rejects -> false positive overturned to max_steps / in_progress
    const falsePosRes = await rescoreRawTurnTrajectory(baseTurns, {
      originalOutcome: 'completed',
      criticAdapter: {
        verifyCompletion: async () => ({
          verdict: 'not_achieved',
          evidence: 'Dialogue box is still active on frame.',
          model: 'gemini-4-neon',
          latencyMs: 12,
        }),
      },
    })
    expect(falsePosRes.summary.originalOutcome).toBe('completed')
    expect(falsePosRes.summary.rescoredOutcome).toBe('max_steps')
    expect(falsePosRes.summary.falsePositiveEpisodeOverturned).toBe(true)
    expect(falsePosRes.verdicts.at(-1)?.correctedGoalStatus).toBe('in_progress')

    // Case B: Critic returns `unverified` (fail-closed) -> MUST NOT mark completed
    const unverifiedRes = await rescoreRawTurnTrajectory(baseTurns, {
      originalOutcome: 'completed',
      criticAdapter: {
        verifyCompletion: async () => ({
          verdict: 'unverified',
          evidence: 'Timeout contacting critic.',
          model: 'gemini-4-neon',
          latencyMs: 25000,
        }),
      },
    })
    expect(unverifiedRes.summary.rescoredOutcome).toBe('max_steps')
    expect(unverifiedRes.verdicts.at(-1)?.verdict).toBe('unverified')
    expect(unverifiedRes.verdicts.at(-1)?.correctedGoalStatus).toBe('in_progress')

    // Case C: Model never claimed `achieved` (`in_progress` on all steps), but final distinct settled scene is verified achieved
    const missedTurns = baseTurns.map(t => ({ ...t, chosenGoalStatus: 'in_progress' as const }))
    const recoveredRes = await rescoreRawTurnTrajectory(missedTurns, {
      originalOutcome: 'max_steps',
      criticAdapter: {
        verifyCompletion: async () => ({
          verdict: 'achieved',
          evidence: 'Protagonist is standing inside Pokemon Center reception hall.',
          model: 'gemini-4-neon',
          latencyMs: 15,
        }),
      },
    })
    expect(recoveredRes.summary.rescoredOutcome).toBe('completed')
    expect(recoveredRes.summary.completionSource).toBe('verifier_detected')
    expect(recoveredRes.summary.verifierDetectedEpisodeRecovered).toBe(true)
    expect(recoveredRes.verdicts.some(v => v.correctedGoalStatus === 'achieved')).toBe(true)
  })

  it('enforces critic calibration gate, version locking, calibrated fallback routing, and blocks uncalibrated/gemini-2.5-flash fallbacks', async () => {
    const parsedLock = parseCriticCalibrationLockManifest({
      calibrationRunId: 'cal-critic-v1-20261210',
      promptTemplateVersion: COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
      maxFalseAcceptRate: 0,
      maxFalseRejectRate: 0.1,
      primaryModel: 'gemini-4-neon',
      models: {
        'gemini-4-neon': {
          model: 'gemini-4-neon',
          totalCases: 40,
          falseAcceptCount: 0,
          falseRejectCount: 1,
          unverifiedCount: 0,
          falseAcceptRate: 0,
          falseRejectRate: 0.05,
          unverifiedRate: 0,
          passedGate: true,
        },
        'gemini-4-hydrogen': {
          model: 'gemini-4-hydrogen',
          totalCases: 40,
          falseAcceptCount: 0,
          falseRejectCount: 0,
          unverifiedCount: 0,
          falseAcceptRate: 0,
          falseRejectRate: 0,
          unverifiedRate: 0,
          passedGate: true,
        },
        'gemini-3-flash-preview': {
          model: 'gemini-3-flash-preview',
          totalCases: 40,
          falseAcceptCount: 2,
          falseRejectCount: 0,
          unverifiedCount: 0,
          falseAcceptRate: 0.1,
          falseRejectRate: 0,
          unverifiedRate: 0,
          passedGate: false,
        },
        'gemini-2.5-flash': {
          model: 'gemini-2.5-flash',
          totalCases: 40,
          falseAcceptCount: 0,
          falseRejectCount: 0,
          unverifiedCount: 0,
          falseAcceptRate: 0,
          falseRejectRate: 0,
          unverifiedRate: 0,
          passedGate: true,
        },
      },
    })

    expect(parsedLock.calibratedModels).toEqual(['gemini-4-neon', 'gemini-4-hydrogen'])
    expect(parsedLock.calibratedFallbackModels).toEqual(['gemini-4-hydrogen'])

    let fetchCount = 0
    // 1. Disqualified model (gemini-2.5-flash) MUST fail-closed to unverified with 0 HTTP calls
    const forbiddenAdapter = createGeminiCompletionCriticAdapter({
      model: 'gemini-2.5-flash',
      apiKey: 'AIzaTestKey123456',
      calibrationReportPath: null,
      allowUncalibratedForEvaluation: true,
      fetchImpl: async () => {
        fetchCount += 1
        return new Response('{}', { status: 200 })
      },
    })
    const forbiddenRes = await forbiddenAdapter.verifyCompletion({
      sessionId: 'gov-1',
      gameId: 'g1',
      goal: 'goal',
      stepIndex: 1,
      trigger: 'model_claim',
      modelClaimedGoalStatus: 'achieved',
      currentFrame: { base64: 'Q1VSUg==' },
    })
    expect(forbiddenRes.verdict).toBe('unverified')
    expect(fetchCount).toBe(0)

    // 2. Rate-limited primary (HTTP 429) falls back ONLY to calibrated backup and records fallback metadata
    const calledEndpoints: string[] = []
    const fallbackAdapter = createGeminiCompletionCriticAdapter({
      model: 'gemini-4-neon',
      apiKey: 'AIzaTestKey123456',
      calibrationReportPath: null,
      calibrationRunId: parsedLock.calibrationRunId,
      calibratedModels: parsedLock.calibratedModels,
      calibratedFallbackModels: ['gemini-2.5-flash', 'gemini-3-flash-preview', 'gemini-4-hydrogen'],
      fetchImpl: async (input) => {
        const url = String(input)
        calledEndpoints.push(url)
        if (url.includes('gemini-4-neon'))
          return new Response('rate limit exceeded', { status: 429 })
        return new Response(
          JSON.stringify({
            candidates: [{
              finishReason: 'STOP',
              content: {
                parts: [{ text: '{"verdict":"achieved","evidence":"Indoor reception reached and settled."}' }],
              },
            }],
          }),
          { status: 200 },
        )
      },
    })
    const fallbackRes = await fallbackAdapter.verifyCompletion({
      sessionId: 'gov-2',
      gameId: 'g1',
      goal: 'Enter Pokemon Center',
      stepIndex: 14,
      trigger: 'proactive_candidate',
      modelClaimedGoalStatus: 'in_progress',
      currentFrame: { base64: 'Q1VSUg==' },
    })
    expect(calledEndpoints).toHaveLength(2)
    expect(calledEndpoints[0]).toContain('gemini-4-neon')
    expect(calledEndpoints[1]).toContain('gemini-4-hydrogen')
    expect(fallbackRes.verdict).toBe('achieved')
    expect(fallbackRes.model).toBe('gemini-4-hydrogen')
    expect(fallbackRes.fallbackFromModel).toBe('gemini-4-neon')
    expect(fallbackRes.fallbackReason).toBe('http_429')
    expect(fallbackRes.promptTemplateVersion).toBe(COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION)
    expect(fallbackRes.calibrationRunId).toBe('cal-critic-v1-20261210')

    // 3. Version-compatibility guard catches mixed promptTemplateVersion / uncalibrated model
    const compat = validateVerdictVersionCompatibility(
      [{
        sessionId: 's1',
        gameId: 'g1',
        stepIndex: 9,
        modelClaimedGoalStatus: 'in_progress',
        verdict: 'achieved',
        correctedGoalStatus: 'achieved',
        falsePositiveRejected: false,
        verifierDetected: true,
        evidence: 'ok',
        verifier: {
          kind: 'critic',
          model: 'gemini-4-hydrogen',
          promptTemplateVersion: COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
          calibrationRunId: 'cal-critic-v1-20261210',
        },
      }],
      {
        allowedModels: parsedLock.calibratedModels,
        promptTemplateVersion: COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
        calibrationRunId: 'cal-critic-v1-20261210',
      },
    )
    expect(compat.compatible).toBe(true)

    // 4. Verify v2 report lock when present, or provisionalCalibration=true fallback to v1 before v2 lands
    const repoCalV2Path = resolve(__dirname, '../../../..', DEFAULT_CRITIC_CALIBRATION_REPORT_PATH)
    const repoCalV1Path = resolve(__dirname, '../../../..', PROVISIONAL_V1_CRITIC_CALIBRATION_REPORT_PATH)
    if (existsSync(repoCalV2Path)) {
      const diskManifest = JSON.parse(readFileSync(repoCalV2Path, 'utf8'))
      const diskLock = parseCriticCalibrationLockManifest(diskManifest)
      expect(diskLock.promptTemplateVersion).toBe(COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION)
      expect(diskLock.calibratedModels.length).toBeGreaterThanOrEqual(1)
    }
    else if (existsSync(repoCalV1Path)) {
      const provisional = loadCriticCalibrationLockSync(repoCalV2Path)
      expect(provisional?.provisionalCalibration).toBe(true)
      expect(provisional?.calibratedModels.length).toBeGreaterThanOrEqual(1)
    }

    // 5. Verify default maxOutputTokens=4096 and automatic single retry at 8192 on MAX_TOKENS truncation
    const seenMaxTokens: number[] = []
    const retryCritic = createGeminiCompletionCriticAdapter({
      model: 'gemini-4-neon',
      apiKey: 'AIzaTestKey123456',
      calibrationReportPath: null,
      calibrationRunId: 'cal-retry-test',
      calibratedModels: ['gemini-4-neon'],
      fetchImpl: async (_input, init) => {
        const reqBody = JSON.parse(String(init?.body ?? '{}')) as {
          generationConfig?: { maxOutputTokens?: number }
        }
        const budget = reqBody.generationConfig?.maxOutputTokens ?? 0
        seenMaxTokens.push(budget)
        if (seenMaxTokens.length === 1) {
          return new Response(
            JSON.stringify({
              candidates: [{
                finishReason: 'MAX_TOKENS',
                content: {
                  parts: [{ text: '{"verdict":"achieved","evidence":"PREV_FRAME shows final Nurse Joy line and CURRENT_FRAME' }],
                },
              }],
              usageMetadata: { promptTokenCount: 1500, candidatesTokenCount: 40, thoughtsTokenCount: 4056 },
            }),
            { status: 200 },
          )
        }
        return new Response(
          JSON.stringify({
            candidates: [{
              finishReason: 'STOP',
              content: {
                parts: [{ text: '{"verdict":"achieved","evidence":"Healing dialogue completed and dialogue box closed on CURRENT_FRAME."}' }],
              },
            }],
            usageMetadata: { promptTokenCount: 1500, candidatesTokenCount: 48, thoughtsTokenCount: 3800 },
          }),
          { status: 200 },
        )
      },
    })
    expect(retryCritic.metadata?.maxOutputTokens).toBe(4096)
    const retriedRes = await retryCritic.verifyCompletion({
      sessionId: 'retry-1',
      gameId: 't2',
      goal: 'Complete healing and close dialogue',
      stepIndex: 20,
      trigger: 'proactive_candidate',
      currentFrame: { base64: 'Q1VSUg==' },
    })
    expect(seenMaxTokens).toEqual([4096, 8192])
    expect(retriedRes.verdict).toBe('achieved')

    // 6. Verify rescorer P2-1 dialog-close candidate & P2-2 completed_provisional distinction
    const v1FixturePath = resolve(__dirname, '../../game-agent-core/test/fixtures/pixel-t1-center-entry.v1.jsonl')
    const baseTurns = await loadRawTurnsFromJsonlFile(v1FixturePath)
    const sameSceneTurns = baseTurns.slice(0, 3).map((t, idx) => ({
      ...t,
      chosenGoalStatus: 'in_progress' as const,
      uiChanged: true,
      observationBefore: {
        ...t.observationBefore,
        frameMetrics: { frameNumber: idx * 30 + 1, meanLuminance: 150, isDarkFrame: false, perceptualHash: '01adcde8a6052585', diffFromStart: 0.02 },
      },
      observationAfter: {
        ...t.observationAfter,
        diffFromPrevious: { ...(t.observationAfter.diffFromPrevious ?? { changed: true, addedElements: [], removedElements: [], changedElements: [], addedTextSnippets: [], removedTextSnippets: [] }), changed: true, pixelDiffRatio: 0.12 },
        frameMetrics: { frameNumber: idx * 30 + 20, meanLuminance: 150, isDarkFrame: false, perceptualHash: '01adcde8a6052585', diffFromStart: 0.02 },
      },
    }))
    let imgCall = 0
    const dialogCloseRescored = await rescoreRawTurnTrajectory(sameSceneTurns, {
      originalOutcome: 'max_steps',
      readBottomOcrForImage: async () => {
        imgCall += 1
        return imgCall === 1 ? '我们已经把你的宝可梦恢复到最佳状态了！' : undefined
      },
      criticAdapter: {
        verifyCompletion: async () => ({
          verdict: 'achieved',
          evidence: 'Healing text confirmed and dialogue box closed.',
          model: 'gemini-4-neon',
          provisionalCalibration: true,
          latencyMs: 8,
        }),
      },
    })
    expect(dialogCloseRescored.summary.rescoredCompletionStep).toBe(2)
    expect(dialogCloseRescored.summary.rescoredOutcome).toBe('completed_provisional')
  })
})
