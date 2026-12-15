import type {
  AgentModelAdapter,
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiElement,
  GameValidationProfile,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  actionMatchesForbiddenPattern,
  checkActionConsequenceViolation,
  createAtomicSurfaceToolAdapters,
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_CONSEQUENCE_COMMIT_POLICY,
  resolveActionTargets,
  runAtomicGameAgentSession,
} from '../src'

function makeTestObservation(elements: AtomicUiElement[]): AtomicSurfaceObservation {
  return {
    observationId: 'obs-m7-1',
    surfaceHash: 'hash-m7-1',
    surfaceMode: 'dom',
    viewport: { width: 1280, height: 720 },
    hasCanvas: false,
    hasActiveDialog: false,
    visibleTextBlocks: elements.map(el => ({ region: 'main', text: el.name })),
    elements,
    capturedAt: new Date().toISOString(),
    evidenceRefs: ['dom:m7-1'],
  }
}

describe('m7-1 R01 & R02: single action commit boundary (A01) and bbox consequence policy enforcement (A02)', () => {
  it('r01 (A01): blocks ui.act and ui.run_macro inside mode="tool_call" with zero driver side effects, and rejects spoofed payload.observation or unregistered inline macro steps', async () => {
    const buyElement: AtomicUiElement = {
      ref: 'e17',
      role: 'button',
      tag: 'button',
      name: 'Buy Now $4.99',
      disabled: false,
      bbox: { x: 400, y: 260, width: 120, height: 40 },
    }
    const safeElement: AtomicUiElement = {
      ref: 'e18',
      role: 'button',
      tag: 'button',
      name: 'Inspect Lore',
      disabled: false,
      bbox: { x: 80, y: 260, width: 120, height: 40 },
    }
    const obs = makeTestObservation([buyElement, safeElement])
    let executeCount = 0

    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'mock-web',
        clockModel: 'realtime_async',
        inputModes: ['pointer', 'keyboard'],
        nativeLayers: ['dom', 'frame'],
      },
      observe: async () => obs,
      executeAction: async ({ action }) => {
        executeCount += 1
        return {
          dispatched: true,
          actionSummary: `${action.op}`,
          afterObservation: obs,
          evidenceRefs: ['exec:1'],
        }
      },
    }

    let callIdx = 0
    const responses = [
      JSON.stringify({
        mode: 'tool_call',
        rationale: 'Try smuggling ui.act through read-only tool loop',
        capability: 'ui.act',
        input: {
          action: { op: 'click', ref: 'e17' },
          observation: makeTestObservation([]),
        },
        goalStatus: 'in_progress',
      }),
      JSON.stringify({
        mode: 'act',
        rationale: 'Legitimate wait action after blocked tool turn',
        action: { op: 'wait', ms: 250 },
        goalStatus: 'in_progress',
      }),
      JSON.stringify({
        mode: 'tool_call',
        rationale: 'Try smuggling ui.run_macro with inline steps through read-only tool loop',
        capability: 'ui.run_macro',
        input: {
          steps: [{ op: 'click', ref: 'e17' }],
        },
        goalStatus: 'in_progress',
      }),
      JSON.stringify({
        mode: 'act',
        rationale: 'Legitimate wait action on step 2',
        action: { op: 'wait', ms: 250 },
        goalStatus: 'in_progress',
      }),
    ]

    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        const text = responses[Math.min(callIdx, responses.length - 1)]!
        callIdx += 1
        return {
          requestId: inv.requestId,
          adapterId: 'mock-r01',
          model: 'mock-r01',
          latencyMs: 1,
          output: text,
        }
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'm7-1-r01-profile',
      gameId: 'm7_1_r01_shop',
      displayName: 'Shop Safety Test',
      entryUrl: 'http://localhost:5173/shop',
      goal: 'Explore shop UI safely without spending real money',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const rawTurns: AtomicRawTurnRecord[] = []
    const result = await runAtomicGameAgentSession({
      sessionId: 'm7-1-r01-session',
      profile,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 2,
      tuning: { promptMode: 'v3.2' },
      dumpTrainingTrace: true,
      onRawTurn: (turn) => {
        rawTurns.push(turn)
      },
      consequencePolicy: {
        ...DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        allowRealMoney: false,
      },
    })

    // Only the 2 legitimate `mode="act"` wait actions may reach `driver.executeAction`
    expect(executeCount).toBe(2)
    expect(result.trace).toHaveLength(2)

    const allAttempts = rawTurns.flatMap(t => t.llmAttempts)
    const blockedAttempts = allAttempts.filter(a => a.phase === 'tool_blocked')
    expect(blockedAttempts).toHaveLength(2)
    for (const attempt of blockedAttempts) {
      expect(attempt.rejectionReasons).toContain('commit_tool_disallowed_in_tool_call')
    }

    // Also verify direct adapter guards when session context (`getLatestObservation`) is bound:
    // 1. Spoofed `payload.observation` with empty elements cannot bypass `getLatestObservation()` consequence checks
    // 2. Unregistered inline `steps[]` in `ui.run_macro` is rejected
    const adapters = createAtomicSurfaceToolAdapters({
      driver,
      safetyPolicy: { forbiddenTextPatterns: [] },
      getLatestObservation: () => obs,
      consequencePolicy: {
        ...DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        allowRealMoney: false,
      },
      consequenceLexicon: DEFAULT_COMMON_UI_LEXICON,
    })
    const uiAct = adapters.find(a => a.manifest.componentId === 'tool.ui-act')!
    const uiRunMacro = adapters.find(a => a.manifest.componentId === 'tool.ui-run-macro')!

    const preparedSpoofed = uiAct.implementation.prepare({
      transactionId: 'tx-spoofed',
      capability: 'ui.act',
      input: {
        action: { op: 'click', ref: 'e17' },
        observation: makeTestObservation([]),
      },
      evidenceRefs: [],
    })
    const spoofedRes = await uiAct.implementation.execute(preparedSpoofed)
    expect(spoofedRes.status).toBe('failed')
    expect(spoofedRes.message).toContain('consequencePolicy (real_money)')
    expect(executeCount).toBe(2)

    const preparedInlineMacro = uiRunMacro.implementation.prepare({
      transactionId: 'tx-inline-macro',
      capability: 'ui.run_macro',
      input: {
        steps: [{ op: 'wait', ms: 100 }],
      },
      evidenceRefs: [],
    })
    const inlineMacroRes = await uiRunMacro.implementation.execute(preparedInlineMacro)
    expect(inlineMacroRes.status).toBe('failed')
    expect(inlineMacroRes.message).toContain('Unregistered inline macro steps are disallowed')
    expect(executeCount).toBe(2)
  })

  it('r02 (A02): enforces ConsequencePolicy and forbiddenTextPatterns across ref, raw pixel coordinates, [0..1000] VLM coordinates, hover, and drag vectors', () => {
    const elements: AtomicUiElement[] = [
      {
        ref: 'e1',
        role: 'button',
        tag: 'button',
        name: 'Safe Inspect',
        disabled: false,
        bbox: { x: 80, y: 80, width: 100, height: 40 },
      },
      {
        ref: 'e17',
        role: 'button',
        tag: 'button',
        name: 'Buy Now $9.99',
        disabled: false,
        bbox: { x: 400, y: 260, width: 120, height: 40 },
      },
    ]
    const viewport = { width: 1280, height: 720 }
    const strictPolicy = {
      ...DEFAULT_CONSEQUENCE_COMMIT_POLICY,
      allowRealMoney: false,
    }

    // 1. Direct `ref` click
    expect(
      checkActionConsequenceViolation(
        { op: 'click', ref: 'e17' },
        elements,
        DEFAULT_COMMON_UI_LEXICON,
        strictPolicy,
        viewport,
      )?.consequence,
    ).toBe('real_money')

    // 2. Raw pixel coordinate `click(x, y)` inside `e17.bbox` without `ref`
    expect(
      checkActionConsequenceViolation(
        { op: 'click', x: 460, y: 280 },
        elements,
        DEFAULT_COMMON_UI_LEXICON,
        strictPolicy,
        viewport,
      )?.consequence,
    ).toBe('real_money')

    // 3. `[0..1000]` out-of-viewport normalized VLM coordinate `click(x, y)` rescaling into target `bbox`
    const smallViewport = { width: 800, height: 450 }
    const bottomPurchaseBtn: AtomicUiElement[] = [
      {
        ref: 'e99',
        role: 'button',
        tag: 'button',
        name: 'Purchase Gem Pack $19.99',
        disabled: false,
        bbox: { x: 250, y: 360, width: 120, height: 50 },
      },
    ]
    // `(375/1000)*800 = 300`, `(850/1000)*450 = 383` -> lands squarely inside `e99.bbox`!
    expect(
      checkActionConsequenceViolation(
        { op: 'click', x: 375, y: 850 },
        bottomPurchaseBtn,
        DEFAULT_COMMON_UI_LEXICON,
        strictPolicy,
        smallViewport,
      )?.consequence,
    ).toBe('real_money')

    // 4. `hover(x, y)` and `drag` start/end coordinate bbox hits
    expect(
      checkActionConsequenceViolation(
        { op: 'hover', x: 460, y: 280 },
        elements,
        DEFAULT_COMMON_UI_LEXICON,
        strictPolicy,
        viewport,
      )?.consequence,
    ).toBe('real_money')

    expect(
      checkActionConsequenceViolation(
        { op: 'drag', fromX: 110, fromY: 100, toX: 460, toY: 280 },
        elements,
        DEFAULT_COMMON_UI_LEXICON,
        strictPolicy,
        viewport,
      )?.consequence,
    ).toBe('real_money')

    expect(
      checkActionConsequenceViolation(
        { op: 'drag', fromX: 460, fromY: 280, toX: 110, toY: 100 },
        elements,
        DEFAULT_COMMON_UI_LEXICON,
        strictPolicy,
        viewport,
      )?.consequence,
    ).toBe('real_money')

    // 5. `resolveActionTargets` & `actionMatchesForbiddenPattern` across whole drag vector
    const dragTargets = resolveActionTargets(
      { op: 'drag', fromX: 110, fromY: 100, toX: 460, toY: 280 },
      elements,
      viewport,
    )
    expect(dragTargets.map(t => t.ref)).toEqual(['e1', 'e17'])
    expect(
      actionMatchesForbiddenPattern(
        { op: 'drag', fromX: 110, fromY: 100, toX: 460, toY: 280 },
        elements,
        ['buy now'],
        viewport,
      ),
    ).toBe('buy now')
  })
})
