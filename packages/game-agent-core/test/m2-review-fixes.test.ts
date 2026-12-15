import type {
  AtomicSurfaceObservation,
  RebindDomCandidate,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  runAtomicGameAgentSession,
  selectStrictReboundElement,
} from '../src'

describe('milestone 2 review fixes: p1-2 strict dom rebinding, p2-1 dialog-close proactive critic, and p2-2 provisional outcome', () => {
  it('p1-2 strict rebinding: rejects substring/opposite labels (取消盯着点 vs 盯着点, 不连锁，让过 vs 让过), rejects role mismatch, re-checks forbidden & consequence policy, and emits refRebound receipt', async () => {
    const candidates: RebindDomCandidate[] = [
      {
        index: 0,
        ref: 'e21',
        role: 'button',
        tag: 'button',
        name: '取消盯着点',
        disabled: false,
        bbox: { x: 400, y: 300, width: 96, height: 32 },
      },
      {
        index: 1,
        ref: 'e22',
        role: 'button',
        tag: 'button',
        name: '不连锁，让过',
        disabled: false,
        bbox: { x: 520, y: 600, width: 110, height: 36 },
      },
      {
        index: 2,
        ref: 'e23',
        role: 'link',
        tag: 'a',
        name: '设置',
        disabled: false,
        bbox: { x: 900, y: 40, width: 64, height: 28 },
      },
      {
        index: 3,
        ref: 'e24',
        role: 'button',
        tag: 'button',
        name: '提交方案',
        description: '危险操作：投降并离开当前对局',
        disabled: false,
        bbox: { x: 300, y: 450, width: 88, height: 34 },
      },
      {
        index: 4,
        ref: 'e25',
        role: 'button',
        tag: 'button',
        name: '确认操作',
        description: '立即购买高级通行证',
        disabled: false,
        bbox: { x: 620, y: 450, width: 88, height: 34 },
      },
      {
        index: 5,
        ref: 'e26',
        role: 'button',
        tag: 'button',
        name: '跳过无关',
        disabled: false,
        bbox: { x: 512, y: 506, width: 84, height: 32 },
      },
    ]

    // 1. Substring / opposite toggle "盯着点" MUST NOT rebind to "取消盯着点" even at identical coordinates
    const oppositeToggle = selectStrictReboundElement({
      original: { ref: 'e10', role: 'button', tag: 'button', name: '盯着点', bbox: { x: 402, y: 302, width: 96, height: 32 } },
      candidates,
      action: { op: 'click', ref: 'e10' },
    })
    expect(oppositeToggle.status).toBe('missing')

    // Reverse check: "取消盯着点" MUST NOT rebind to "盯着点"
    const reverseToggle = selectStrictReboundElement({
      original: { ref: 'e10', role: 'button', tag: 'button', name: '取消盯着点', bbox: { x: 402, y: 302, width: 96, height: 32 } },
      candidates: [{ index: 0, ref: 'e30', role: 'button', tag: 'button', name: '盯着点', disabled: false, bbox: { x: 402, y: 302, width: 96, height: 32 } }],
      action: { op: 'click', ref: 'e10' },
    })
    expect(reverseToggle.status).toBe('missing')

    // 2. Substring "让过" MUST NOT rebind to "不连锁，让过"
    const passSubstring = selectStrictReboundElement({
      original: { ref: 'e11', role: 'button', tag: 'button', name: '让过', bbox: { x: 522, y: 600, width: 80, height: 36 } },
      candidates,
      action: { op: 'click', ref: 'e11' },
    })
    expect(passSubstring.status).toBe('missing')

    // 3. Same label "设置" with different role (button -> link) MUST NOT rebind
    const roleMismatch = selectStrictReboundElement({
      original: { ref: 'e12', role: 'button', tag: 'button', name: '设置', bbox: { x: 902, y: 40, width: 64, height: 28 } },
      candidates,
      action: { op: 'click', ref: 'e12' },
    })
    expect(roleMismatch.status).toBe('missing')

    // 4. Rebound element whose live description matches forbiddenTextPatterns MUST be blocked
    const forbiddenRebind = selectStrictReboundElement({
      original: { ref: 'e13', role: 'button', tag: 'button', name: '提交方案', bbox: { x: 300, y: 450, width: 88, height: 34 } },
      candidates,
      action: { op: 'click', ref: 'e13' },
      forbiddenTextPatterns: ['投降'],
    })
    expect(forbiddenRebind.status).toBe('blocked_forbidden')

    // 5. Rebound element whose live description triggers real_money consequence MUST be blocked
    const consequenceRebind = selectStrictReboundElement({
      original: { ref: 'e14', role: 'button', tag: 'button', name: '确认操作', bbox: { x: 620, y: 450, width: 88, height: 34 } },
      candidates,
      action: { op: 'click', ref: 'e14' },
    })
    expect(consequenceRebind.status).toBe('blocked_consequence')
    if (consequenceRebind.status === 'blocked_consequence')
      expect(consequenceRebind.violation.consequence).toBe('real_money')

    // 6. Exact role + exact normalized label within 140px succeeds and records refRebound receipt
    const exactValid = selectStrictReboundElement({
      original: { ref: 'e15', role: 'button', tag: 'button', name: '跳过无关', bbox: { x: 500, y: 500, width: 84, height: 32 } },
      candidates,
      action: { op: 'click', ref: 'e15' },
      forbiddenTextPatterns: ['投降'],
    })
    expect(exactValid.status).toBe('rebound')
    if (exactValid.status === 'rebound') {
      expect(exactValid.receipt).toEqual({
        from: 'e15',
        to: 'e26',
        role: 'button',
        oldLabel: '跳过无关',
        newLabel: '跳过无关',
        distance: 13.4,
      })
    }

    // 7. End-to-end trace & rawTurn propagation of refRebound + kernelCommit + criticConfig
    let obsSeq = 0
    const makeObs = (): AtomicSurfaceObservation => ({
      observationId: `dom-rb-${++obsSeq}`,
      surfaceHash: `rev-0000000${obsSeq}`,
      surfaceMode: 'dom',
      url: 'https://example.test/board',
      viewport: { width: 1280, height: 800 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [
        { ref: 'e15', role: 'button', tag: 'button', name: '跳过无关', disabled: false, bbox: { x: 500, y: 500, width: 84, height: 32 } },
      ],
      capturedAt: '2026-12-10T15:00:00.000Z',
      evidenceRefs: [`dom-rb-${obsSeq}`],
    })

    const rawTurns: Array<{ kernelCommit?: string, refRebound?: unknown, criticConfig?: unknown }> = []
    const sessionRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'rb-test',
        gameId: 'rb_test',
        displayName: 'Rebind Receipt Test',
        entryUrl: 'https://example.test/board',
        goal: 'Test rebound receipt propagation.',
        safetyPolicy: { forbiddenTextPatterns: ['投降'] },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      kernelCommit: 'f791b571cf94eff502614f7d8613fbaf490e58ea',
      criticAdapter: {
        metadata: {
          model: 'gemini-4-neon',
          promptTemplateVersion: 'critic-goal-verifier.v2',
          calibrationRunId: 'cal-20261210-critic-v2-48f-confirmed',
          provisionalCalibration: false,
        },
        verifyCompletion: async () => ({
          verdict: 'not_achieved',
          evidence: 'in progress',
          model: 'gemini-4-neon',
          latencyMs: 5,
        }),
      },
      dumpTrainingTrace: true,
      onRawTurn: (turn) => {
        rawTurns.push({
          kernelCommit: turn.kernelCommit,
          refRebound: turn.refRebound,
          criticConfig: turn.criticConfig,
        })
      },
      driver: {
        observe: async () => makeObs(),
        executeAction: async () => ({
          dispatched: true,
          actionSummary: 'click(跳过无关)',
          refRebound: {
            from: 'e15',
            to: 'e26',
            role: 'button',
            oldLabel: '跳过无关',
            newLabel: '跳过无关',
            distance: 13.4,
          },
          afterObservation: makeObs(),
          evidenceRefs: ['dom:ref_rebound:e15->e26:d=13.4'],
        }),
      },
      modelAdapter: {
        invoke: async req => ({
          requestId: req.requestId,
          adapterId: 'mock',
          latencyMs: 1,
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e15' },
            goalStatus: 'in_progress',
            rationale: 'Click skip',
            memoryNotes: [],
          }),
        }),
      },
    })

    expect(sessionRes.kernelCommit).toBe('f791b571cf94eff502614f7d8613fbaf490e58ea')
    expect(sessionRes.criticConfig?.calibrationRunId).toBe('cal-20261210-critic-v2-48f-confirmed')
    expect(sessionRes.trace[0]?.refRebound).toEqual({
      from: 'e15',
      to: 'e26',
      role: 'button',
      oldLabel: '跳过无关',
      newLabel: '跳过无关',
      distance: 13.4,
    })
    expect(rawTurns[0]?.kernelCommit).toBe('f791b571cf94eff502614f7d8613fbaf490e58ea')
    expect(rawTurns[0]?.refRebound).toEqual(sessionRes.trace[0]?.refRebound)
    expect(rawTurns[0]?.criticConfig).toEqual(sessionRes.criticConfig)
  })

  it('p2-1 dialog-close proactive candidate & p2-2 completed_provisional distinction: triggers critic when bottom OCR dialogue closes in same place and isolates provisional completions', async () => {
    // Same perceptual hash across all steps (like T2 Nurse Joy indoor counter: no scene transition!)
    let stepObsCalls = 0
    const makeIndoorObs = (changed: boolean): AtomicSurfaceObservation => ({
      observationId: `t2-obs-${++stepObsCalls}`,
      surfaceHash: `t2-hash-${stepObsCalls}`,
      surfaceMode: 'pixel',
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
      frameMetrics: {
        frameNumber: stepObsCalls * 30,
        meanLuminance: 158,
        isDarkFrame: false,
        perceptualHash: '01adcde8a6052585',
      },
      visibleTextBlocks: [],
      elements: [],
      diffFromPrevious: {
        changed,
        addedElements: [],
        removedElements: [],
        changedElements: [],
        addedTextSnippets: [],
        removedTextSnippets: [],
        pixelDiffRatio: changed ? 0.14 : 0.001,
      },
      screenshotBase64: 'SU5ET09SX0NPVU5URVI=',
      capturedAt: '2026-12-10T15:00:00.000Z',
      evidenceRefs: [`t2-${stepObsCalls}`],
    })

    // Step 1 afterObs: dialogue open ("我们已经把你的宝可梦恢复到最佳状态了！")
    // Step 2 afterObs: dialogue closed ("") -> MUST trigger proactive critic even though model claims in_progress and placeId never changed!
    const ocrTextsByCall = [
      '我们已经把你的宝可梦恢复到最佳状态了！',
      '',
    ]
    let ocrIdx = 0
    let criticTriggeredOnSteps: number[] = []
    let capturedLogLen = 0

    const runWithProvisionalFlag = async (provisionalCalibration: boolean) => {
      stepObsCalls = 0
      ocrIdx = 0
      criticTriggeredOnSteps = []
      capturedLogLen = 0

      return runAtomicGameAgentSession({
        profile: {
          profileId: 't2-dialog-close',
          gameId: 't2_dialog_close',
          displayName: 'T2 Dialogue Close Proactive Test',
          entryUrl: 'headless://vbam/t2',
          goal: 'Complete healing at Nurse Joy and close the dialogue box.',
          safetyPolicy: { forbiddenTextPatterns: [] },
        },
        arm: 'airi-tiered-full',
        maxSteps: 4,
        enableModelGoalCompletion: true,
        criticAdapter: {
          verifyCompletion: async (req) => {
            criticTriggeredOnSteps.push(req.stepIndex)
            capturedLogLen = req.narrativeEvidence?.length ?? 0
            return {
              verdict: 'achieved',
              evidence: 'Healing text confirmed in [step 1] and dialogue box closed on CURRENT_FRAME.',
              model: 'gemini-4-neon',
              promptTemplateVersion: 'critic-goal-verifier.v2',
              calibrationRunId: provisionalCalibration ? 'cal-v1-provisional' : 'cal-20261210-critic-v2-48f-confirmed',
              provisionalCalibration,
              latencyMs: 10,
            }
          },
        },
        driver: {
          observe: async () => makeIndoorObs(true),
          readVisibleText: async () => {
            const txt = ocrTextsByCall[Math.min(ocrIdx, ocrTextsByCall.length - 1)] ?? ''
            ocrIdx += 1
            return {
              lines: txt ? [{ text: txt, score: 0.96 }] : [],
              rawText: txt,
            }
          },
          executeAction: async () => ({
            dispatched: true,
            actionSummary: 'press_key a',
            afterObservation: makeIndoorObs(true),
            evidenceRefs: ['act'],
          }),
        },
        modelAdapter: {
          invoke: async req => ({
            requestId: req.requestId,
            adapterId: 'mock',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'press_key', key: 'a' },
              goalStatus: 'in_progress',
              rationale: 'Advance dialogue',
              memoryNotes: [],
            }),
          }),
        },
      })
    }

    // Confirmed v2 calibration -> official 'completed' at step 2
    const confirmedRes = await runWithProvisionalFlag(false)
    expect(criticTriggeredOnSteps).toEqual([2])
    expect(capturedLogLen).toBe(1)
    expect(confirmedRes.steps).toBe(2)
    expect(confirmedRes.outcome).toBe('completed')
    expect(confirmedRes.completionSource).toBe('verifier_detected')

    // Provisional calibration -> 'completed_provisional' (isolated from official completion counts)
    const provisionalRes = await runWithProvisionalFlag(true)
    expect(criticTriggeredOnSteps).toEqual([2])
    expect(provisionalRes.steps).toBe(2)
    expect(provisionalRes.outcome).toBe('completed_provisional')
    expect(provisionalRes.completionSource).toBe('verifier_detected')
  })
})
