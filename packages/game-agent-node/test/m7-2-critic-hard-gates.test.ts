import { Buffer } from 'node:buffer'

import { COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION } from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  createGeminiCompletionCriticAdapter,
  parseCriticCalibrationLockManifest,
} from '../src/index'

describe('m7-2 gemini completion critic hard gates (b2-02, b2-15)', () => {
  it('enforces b2-15: fails closed to empty calibratedModels when metrics exist and zero models pass calibration thresholds', () => {
    const parsed = parseCriticCalibrationLockManifest({
      calibrationRunId: 'cal-all-failed',
      promptTemplateVersion: COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
      maxFalseAcceptRate: 0,
      maxFalseRejectRate: 0.1,
      primaryModel: 'gemini-3-flash-preview',
      calibratedModels: ['gemini-3-flash-preview', 'gemini-2.5-pro'],
      models: [
        {
          model: 'gemini-3-flash-preview',
          falseAcceptRate: 0.05, // violates 0.0!
          falseRejectRate: 0.02,
          passedGate: false,
        },
        {
          model: 'gemini-2.5-pro',
          falseAcceptRate: 0,
          falseRejectRate: 0.25, // violates 0.10!
          passedGate: false,
        },
      ],
    })

    expect(parsed.calibratedModels).toEqual([])
    expect(parsed.primaryModel).toBeUndefined()
    expect(parsed.calibratedFallbackModels).toEqual([])
  })

  it('enforces b2-02: rejects thought-only JSON, MAX_TOKENS truncation, and empty achieved evidence, while isolating unreadable optional frames via Promise.allSettled', async () => {
    const validPngB64 = Buffer.from('fake-png-image').toString('base64')

    // 1. `thought: true` part ONLY with empty non-thought text MUST NOT be parsed as a verdict!
    const thoughtOnlyCritic = createGeminiCompletionCriticAdapter({
      model: 'gemini-3-flash-preview',
      calibrationReportPath: null,
      allowUncalibratedForEvaluation: true,
      apiKey: 'test-dummy-key-123456',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            candidates: [
              {
                finishReason: 'STOP',
                content: {
                  parts: [
                    {
                      thought: true,
                      text: '{"verdict":"achieved","evidence":"Internal draft inside reasoning block"}',
                    },
                  ],
                },
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
    })

    const thoughtRes = await thoughtOnlyCritic.verifyCompletion({
      sessionId: 's1',
      gameId: 'g1',
      goal: 'Clear stage.',
      stepIndex: 1,
      trigger: 'model_claim',
      currentFrame: { base64: validPngB64 },
    })
    expect(thoughtRes.verdict).toBe('unverified')

    // 2. `finishReason: 'MAX_TOKENS'` MUST fail closed (`unverified`) even if truncated text accidentally closes braces
    let maxTokensCalls = 0
    const maxTokensCritic = createGeminiCompletionCriticAdapter({
      model: 'gemini-3-flash-preview',
      calibrationReportPath: null,
      allowUncalibratedForEvaluation: true,
      apiKey: 'test-dummy-key-123456',
      maxOutputTokens: 1024,
      fetchImpl: async () => {
        maxTokensCalls += 1
        return new Response(
          JSON.stringify({
            candidates: [
              {
                finishReason: 'MAX_TOKENS',
                content: {
                  parts: [
                    {
                      text: '{"verdict":"achieved","evidence":"Truncated"}',
                    },
                  ],
                },
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      },
    })

    const maxTokRes = await maxTokensCritic.verifyCompletion({
      sessionId: 's2',
      gameId: 'g1',
      goal: 'Clear stage.',
      stepIndex: 2,
      trigger: 'model_claim',
      currentFrame: { base64: validPngB64 },
    })
    expect(maxTokensCalls).toBe(2) // retried expanded budget once, then failed closed
    expect(maxTokRes.verdict).toBe('unverified')
    expect(maxTokRes.evidence).toContain('MAX_TOKENS')

    // 3. `verdict: "achieved"` with empty/blank `evidence` MUST downgrade to `unverified`
    const emptyEvidenceCritic = createGeminiCompletionCriticAdapter({
      model: 'gemini-3-flash-preview',
      calibrationReportPath: null,
      allowUncalibratedForEvaluation: true,
      apiKey: 'test-dummy-key-123456',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            candidates: [
              {
                finishReason: 'STOP',
                content: {
                  parts: [{ text: '{"verdict":"achieved","evidence":"   "}' }],
                },
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
    })

    const emptyEvRes = await emptyEvidenceCritic.verifyCompletion({
      sessionId: 's3',
      gameId: 'g1',
      goal: 'Clear stage.',
      stepIndex: 3,
      trigger: 'model_claim',
      currentFrame: { base64: validPngB64 },
    })
    expect(emptyEvRes.verdict).toBe('unverified')
    expect(emptyEvRes.evidence).toContain('without non-empty evidence')

    // 4. Unreadable optional `previousFrame.path` MUST NOT discard a valid `currentFrame` (`Promise.allSettled`)
    const resilientFrameCritic = createGeminiCompletionCriticAdapter({
      model: 'gemini-3-flash-preview',
      calibrationReportPath: null,
      allowUncalibratedForEvaluation: true,
      apiKey: 'test-dummy-key-123456',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            candidates: [
              {
                finishReason: 'STOP',
                content: {
                  parts: [
                    {
                      text: '{"verdict":"achieved","evidence":"Victory banner clearly visible on CURRENT_FRAME."}',
                    },
                  ],
                },
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
    })

    const resilientRes = await resilientFrameCritic.verifyCompletion({
      sessionId: 's4',
      gameId: 'g1',
      goal: 'Clear stage.',
      stepIndex: 4,
      trigger: 'model_claim',
      startFrame: { path: 'G:/nonexistent-dir-m7-2/missing-start.png' },
      previousFrame: { path: 'G:/nonexistent-dir-m7-2/missing-prev.png' },
      currentFrame: { base64: validPngB64 },
    })
    expect(resilientRes.verdict).toBe('achieved')
    expect(resilientRes.evidence).toContain('Victory banner clearly visible')
  })
})
