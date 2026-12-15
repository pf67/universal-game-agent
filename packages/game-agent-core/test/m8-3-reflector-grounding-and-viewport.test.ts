import type {
  AtomicSurfaceObservation,
  MetaReflectorSnapshotInput,
  MetaStepEvidence,
} from '../src'

import { describe, expect, it } from 'vitest'

import * as v from 'valibot'

import {
  agentModelAdapterRegistration,
  appendAnchorWithinBudget,
  appendStepEvidenceToRingBuffer,
  arbitrateProposalWithSupervisor,
  areCoolingSignaturesEquivalent,
  buildAtomicGameAgentPrompt,
  buildExcludedRecommendedSignatures,
  buildMetaReflectorPrompt,
  buildSemanticObservationSketch,
  consumeReflectionMailboxAtStage2,
  createAgentModelAdapterRegistry,
  createGenericMemoryLedger,
  createReflectionSupervisorState,
  enumerateSafeRecoveryPlans,
  isNonProgressStepEvidence,
  MetaReflectionVerdictSchema,
  parseAndSanitizeMetaReflectionVerdict,
  recordStepAndMaybeScheduleReflection,
  resolveEmpiricallyGroundedCooledTarget,
  resolveReflectionMode,
  resolveRuntimeTuning,
  sanitizeRecommendedActionHint,
} from '../src'

function makeTestObs(params: {
  id: string
  hash: string
  viewport?: { width: number, height: number }
  hasActiveDialog?: boolean
  availableKeys?: string[]
  elements?: AtomicSurfaceObservation['elements']
  text?: string
}): AtomicSurfaceObservation {
  return {
    observationId: params.id,
    capturedAt: '2026-12-13T00:00:00.000Z',
    surfaceKind: 'web_dom',
    surfaceHash: params.hash,
    viewport: params.viewport ?? { width: 1280, height: 720 },
    hasCanvas: true,
    hasActiveDialog: params.hasActiveDialog ?? true,
    availableKeys: params.availableKeys ?? ['Enter', 'Space', 'Escape', 'Tab'],
    visibleTextBlocks: params.text ? [{ region: 'dialog', text: params.text }] : [],
    elements: params.elements ?? [],
    evidenceRefs: [],
  }
}

function makeSnapshot(overrides?: Partial<MetaReflectorSnapshotInput>): MetaReflectorSnapshotInput {
  return {
    requestId: 'req-m83',
    sessionId: 'sess-m83',
    gameId: 'generic_interactive_suite',
    goal: 'Advance interactive objective.',
    goalMode: 'autonomous',
    timelineEpoch: 0,
    memoryRevisionAtRequest: 0,
    requestedAtStep: 12,
    triggerReason: 'pressure_fast',
    pressure: {
      stepScore: 0.78,
      fastPressure: 0.82,
      slowPressure: 0.56,
      windows: [],
      topRepeatedActionSignature: 'click:收起待完成的选择',
    },
    recentEvidences: [],
    memoryLedgerSnapshot: createGenericMemoryLedger(),
    viewport: { width: 1280, height: 720 },
    candidatePlans: [],
    filmstrip: [],
    ...overrides,
  }
}

describe('m8.3 reflector empirical cooling grounding, viewport pixel ruler, and recommendedActionHint contract', () => {
  it('m8.3-1: strips polarity-inverted escape actions & prose from cooledTargetHint, falls back to empirical repeated trap actions, and never self-locks recommended escape targets', async () => {
    const supState = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
    })
    const modelReg = createAgentModelAdapterRegistry()
    const ledger = createGenericMemoryLedger()
    const tuning = resolveRuntimeTuning({ promptMode: 'v3.2' })

    const pauseModalObs = makeTestObs({
      id: 'pause-hub',
      hash: 'hash-pause-hub',
      text: '牌桌已暂停 · 已保存',
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '收起待完成的选择', disabled: false, inDialog: true, bbox: { x: 200, y: 180, width: 160, height: 36 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: '恢复对局', disabled: false, inDialog: true, bbox: { x: 420, y: 180, width: 140, height: 36 } },
      ],
    })

    // Record 4 repeated non-progress clicks on `收起待完成的选择` (`e1`), zero clicks on `恢复对局` (`e2`)
    for (let s = 1; s <= 4; s++) {
      await recordStepAndMaybeScheduleReflection({
        state: supState,
        sessionId: 'sess-m83-dom',
        gameId: 'generic_interactive_suite',
        goal: 'Resume active session.',
        goalMode: 'directed',
        runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
        hasSavedCheckpoints: false,
        stepIndex: s,
        beforeObservation: pauseModalObs,
        afterObservation: pauseModalObs,
        chosenPayload: {
          kind: 'act',
          action: { op: 'click', ref: 'e1' },
          targetKey: '收起待完成的选择',
          summary: 'click 收起待完成的选择',
        },
        uiChanged: false,
        canonicalProgress: false,
        memoryLedger: ledger,
        modelRegistry: modelReg,
      })
    }

    const originHubSketch = buildSemanticObservationSketch({
      observation: pauseModalObs,
      stepIndex: 4,
      timelineEpoch: 0,
    })
    const candidatePlans = enumerateSafeRecoveryPlans({
      latestSketch: originHubSketch,
      recentHubSketch: originHubSketch,
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
      hasSavedCheckpoints: false,
      goalMode: 'directed',
    })

    const snap = makeSnapshot({
      recentEvidences: [...supState.ringBuffer],
      originHubSketch,
      originActionSignature: 'click:收起待完成的选择',
      candidatePlans,
    })

    // Case A: Reflector mistakenly puts its recommended escape button `"click:恢复对局"` into `cooledTargetHint.actionSignature`!
    const invertedVerdict = parseAndSanitizeMetaReflectionVerdict({
      rawOutput: JSON.stringify({
        classification: 'belief_trap_loop',
        confidence: 0.94,
        diagnosisSummary: 'Toggling collapse inside paused panel makes no progress; click 恢复对局 instead.',
        retractMemoryKeys: [],
        cooledTargetHint: { actionSignature: 'click:恢复对局', focusedTarget: '恢复对局' },
        recommendedActionHint: { kind: 'click_element', label: '恢复对局' },
        selectedPlanId: 'plan-select-alternative-control',
        recoveryHypothesis: 'Click 恢复对局 to unpause.',
        evidenceStepIndices: [2, 3, 4],
      }),
      snapshot: snap,
    })
    // Polarity-inverted `cooledTargetHint` MUST be stripped at sanitization!
    expect(invertedVerdict.cooledTargetHint).toBeUndefined()

    // Case B: Free-form prose / pseudo-token `"wait_or_resume_match"` or `"点击菜单右上角关闭按钮"` is also stripped!
    for (const proseSig of ['wait_or_resume_match', '点击菜单右上角关闭按钮（×）', 'select_alternative_control:恢复对局']) {
      const proseGrounded = resolveEmpiricallyGroundedCooledTarget({
        hinted: { actionSignature: proseSig },
        recentEvidences: supState.ringBuffer,
      })
      expect(proseGrounded.actionSignature).toBeUndefined()
    }

    // Deliver a raw un-sanitized polarity-inverted packet directly into `supState.mailbox` to prove Stage 2 ALSO defends closed!
    supState.mailbox = {
      requestId: 'req-m83-invert',
      requestedAtStep: 4,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 0,
      triggerReason: 'pressure_fast',
      pressureAtTrigger: { fast: 0.85, slow: 0.5 },
      originHubSketch,
      originActionSignature: 'click:收起待完成的选择',
      viewport: { width: 1280, height: 720 },
      recentEvidencesAtRequest: [...supState.ringBuffer],
      candidatePlans,
      filmstripSteps: [1, 2, 3, 4],
      latencyMs: 6,
      verdict: {
        classification: 'belief_trap_loop',
        confidence: 0.94,
        diagnosisSummary: 'Click 恢复对局 instead of collapsing panel.',
        retractMemoryKeys: [],
        cooledTargetHint: { actionSignature: 'click:恢复对局', focusedTarget: '恢复对局' },
        recommendedActionHint: { kind: 'click_element', label: '恢复对局' },
        selectedPlanId: 'plan-select-alternative-control',
        recoveryHypothesis: 'Click 恢复对局 to resume.',
        evidenceStepIndices: [2, 3, 4],
      },
    }

    consumeReflectionMailboxAtStage2({
      state: supState,
      stepIndex: 5,
      observation: pauseModalObs,
      memoryLedger: ledger,
    })

    // Installed `ActionCoolingRule` MUST cool the empirical trap `"click:收起待完成的选择"`, NEVER `"click:恢复对局"`!
    expect(supState.coolingRules).toHaveLength(1)
    expect(supState.coolingRules[0]!.actionSignature).toBe('click:收起待完成的选择')

    // Proposing the recommended escape action (`click 恢复对局`) passes Stage 4 with ZERO cooling interception!
    const escapeProposal = {
      kind: 'act' as const,
      action: { op: 'click' as const, ref: 'e2' },
      targetKey: '恢复对局',
      summary: 'click 恢复对局',
    }
    const escapeArb = arbitrateProposalWithSupervisor({
      state: supState,
      proposedPayload: escapeProposal,
      proposedMemoryNotesCount: 0,
      observation: pauseModalObs,
      stepIndex: 5,
      tuning,
    })
    expect(escapeArb.chosenPayload).toEqual(escapeProposal)
    expect(supState.currentStepArbitration).toBeUndefined()

    // Conversely, proposing the actual trap action (`click 收起待完成的选择`) IS redirected to `恢复对局`!
    const trapArb = arbitrateProposalWithSupervisor({
      state: supState,
      proposedPayload: {
        kind: 'act',
        action: { op: 'click', ref: 'e1' },
        targetKey: '收起待完成的选择',
        summary: 'click 收起待完成的选择',
      },
      proposedMemoryNotesCount: 0,
      observation: pauseModalObs,
      stepIndex: 5,
      tuning,
    })
    expect(trapArb.chosenPayload.summary).toContain('恢复对局')
  })

  it('m8.3-1: preserves legitimate >=2 repeated non-progress actions (including <=32px coordinate buckets) while blocking coordinate polarity inversion', () => {
    const canvasObs = makeTestObs({
      id: 'canvas-menu',
      hash: 'hash-canvas-menu',
      elements: [],
    })
    const sketch = buildSemanticObservationSketch({
      observation: canvasObs,
      stepIndex: 1,
      timelineEpoch: 0,
    })

    let ring: MetaStepEvidence[] = []
    // 3 dead-zone clicks around `(823, 219)` -> canonicalized to 32px bucket `click:xy(832,224)`
    for (let s = 1; s <= 3; s++) {
      ring = appendStepEvidenceToRingBuffer({
        ringBuffer: ring,
        ringCapacity: 24,
        stepIndex: s,
        timelineEpoch: 0,
        before: sketch,
        after: sketch,
        payload: {
          kind: 'act',
          action: { op: 'click', x: 823, y: 219 },
          summary: 'click xy(823,219)',
        },
        uiChanged: false,
        canonicalProgress: false,
        strategyWriteClusters: [],
      }).ringBuffer
    }

    // 1. Hinted raw coordinate `click:xy(823,219)` (`dist = 10.3 <= 32` from `click:xy(832,224)`) is preserved & canonicalized to `click:xy(832,224)`!
    const groundedTrap = resolveEmpiricallyGroundedCooledTarget({
      hinted: { actionSignature: 'click:xy(823,219)' },
      recentEvidences: ring,
      excludedRecommendedSignatures: ['click:xy(827,160)', 'click:xy(832,160)'],
    })
    expect(groundedTrap.actionSignature).toBe('click:xy(832,224)')

    // 2. Polarity-inverted coordinate `click:xy(648,164)` (never clicked in `ring` AND/OR recommended as escape) is stripped!
    const strippedEscapeCoord = resolveEmpiricallyGroundedCooledTarget({
      hinted: { actionSignature: 'click:xy(648,164)' },
      recentEvidences: ring,
      excludedRecommendedSignatures: ['click:xy(648,164)', 'click:xy(640,160)'],
    })
    expect(strippedEscapeCoord.actionSignature).toBeUndefined()

    // 3. Empty `recentEvidences` fails closed (never passes ungrounded hints through)
    expect(resolveEmpiricallyGroundedCooledTarget({
      hinted: { actionSignature: 'click:xy(832,224)' },
      recentEvidences: [],
    })).toEqual({})
  })

  it('m8.3-2: renders explicit viewport pixel ruler + declared keys + uiChanged trace, converts norm1000 hints to verified client pixels, and drops out-of-bounds coordinates or undeclared keys', () => {
    const modalObs = makeTestObs({
      id: 'court-detail',
      hash: 'hash-court-detail',
      viewport: { width: 1280, height: 720 },
      availableKeys: ['Enter', 'Space', 'Escape', 'Tab'],
      text: '证物详情 · 律师徽章',
    })
    const sketch = buildSemanticObservationSketch({
      observation: modalObs,
      stepIndex: 10,
      timelineEpoch: 0,
    })
    const ring = appendStepEvidenceToRingBuffer({
      ringBuffer: [],
      ringCapacity: 24,
      stepIndex: 10,
      timelineEpoch: 0,
      before: sketch,
      after: sketch,
      payload: {
        kind: 'act',
        action: { op: 'click', x: 960, y: 32 },
        summary: 'click xy(960,32)',
      },
      uiChanged: false,
      canonicalProgress: false,
      strategyWriteClusters: [],
    }).ringBuffer

    const snap = makeSnapshot({
      viewport: { width: 1280, height: 720 },
      originHubSketch: sketch,
      recentEvidences: ring,
      candidatePlans: [
        {
          planId: 'plan-inspect-or-backtrack',
          kind: 'inspect_or_backtrack',
          label: 'Close overlay',
          description: 'Close detail overlay.',
          suggestedActions: ['press_key:Escape'],
        },
      ],
    })

    // 1. Prompt contains explicit `1280x720` pixel ruler, `Declared Available Keys`, and `uiChanged=false` on traceLines!
    const built = buildMetaReflectorPrompt(snap)
    expect(built.user).toContain('Surface Viewport (RAW CLIENT PIXELS): 1280x720 (x in [0..1279], y in [0..719]; top-left=(0,0), center=(640,360), top-right=(1279,0), bottom-right=(1279,719)')
    expect(built.user).toContain('Declared Available Keys: [Enter, Space, Escape, Tab]')
    expect(built.user).toContain('| uiChanged=false |')
    expect(built.system).toContain('NEVER put your recommended new escape action')

    // 2. `click_norm1000 (964, 49)` in `1280x720` -> `click_pixel (1234, 35)` + `[Verified Target: click (1234, 35) in 1280x720 px]`!
    const verdictTopRight = parseAndSanitizeMetaReflectionVerdict({
      rawOutput: JSON.stringify({
        classification: 'affordance_misgrounding',
        confidence: 0.95,
        diagnosisSummary: 'Close button (×) is at the top-right corner of the 1280x720 frame.',
        counterBeliefRule: {
          title: 'Detail View Close Button',
          summary: 'Click the top-right close icon instead of (960, 32).',
        },
        recommendedActionHint: {
          kind: 'click_norm1000',
          x: 964,
          y: 49,
        },
        selectedPlanId: 'plan-inspect-or-backtrack',
        recoveryHypothesis: 'Click the top-right close button.',
      }),
      snapshot: snap,
    })
    expect(verdictTopRight.recommendedActionHint).toEqual({
      kind: 'click_pixel',
      x: 1234,
      y: 35,
    })
    expect(verdictTopRight.counterBeliefRule?.summary).toContain('[Verified Target: click (1234, 35) in 1280x720 px]')
    expect(verdictTopRight.recoveryHypothesis).toContain('[Verified Target: click (1234, 35) in 1280x720 px]')

    // 3. `click_norm1000 (646, 222)` in `1280x720` -> `click_pixel (827, 160)` and Stage 2 injects anchor into both `Learned Rules` and `overlayDigestLine`!
    const supState = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'strict-heartbeat' })
    supState.mailbox = {
      requestId: 'req-m83-norm',
      requestedAtStep: 10,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 0,
      triggerReason: 'strict_heartbeat',
      pressureAtTrigger: { fast: 0.72, slow: 0.45 },
      originHubSketch: sketch,
      originActionSignature: 'click:xy(960,32)',
      viewport: { width: 1280, height: 720 },
      recentEvidencesAtRequest: ring,
      candidatePlans: snap.candidatePlans,
      filmstripSteps: [10],
      latencyMs: 5,
      verdict: {
        classification: 'belief_trap_loop',
        confidence: 0.93,
        diagnosisSummary: 'Popup close icon is at normalized (646, 222).',
        retractMemoryKeys: [],
        counterBeliefRule: {
          title: 'Popup Close Icon',
          summary: 'Use the verified popup close coordinate.',
        },
        recommendedActionHint: {
          kind: 'click_norm1000',
          x: 646,
          y: 222,
        },
        selectedPlanId: 'plan-inspect-or-backtrack',
        evidenceStepIndices: [10],
      },
    }
    const stage2Out = consumeReflectionMailboxAtStage2({
      state: supState,
      stepIndex: 11,
      observation: modalObs,
      memoryLedger: createGenericMemoryLedger(),
    })
    expect(stage2Out.overlayDigestLine).toContain('[Verified Target: click (827, 160) in 1280x720 px]')
    const writtenRule = Object.values(stage2Out.persistedLedger.rules)[0]!
    expect(writtenRule.summary).toContain('[Verified Target: click (827, 160) in 1280x720 px]')

    // 4. Out-of-bounds coordinates & undeclared hallucinated `press_key` are safely discarded!
    expect(sanitizeRecommendedActionHint({
      hint: { kind: 'click_pixel', x: 1450, y: 300 },
      viewport: { width: 1280, height: 720 },
    })).toBeUndefined()
    expect(sanitizeRecommendedActionHint({
      hint: { kind: 'click_norm1000', x: 1050, y: 200 },
      viewport: { width: 1280, height: 720 },
    })).toBeUndefined()
    expect(sanitizeRecommendedActionHint({
      hint: { kind: 'click_norm1000', x: 500, y: 500 },
      viewport: undefined,
    })).toBeUndefined()
    expect(sanitizeRecommendedActionHint({
      hint: { kind: 'press_key', key: 'F12' },
      viewport: { width: 1280, height: 720 },
      availableKeys: ['Enter', 'Space', 'Escape'],
    })).toBeUndefined()
    expect(sanitizeRecommendedActionHint({
      hint: { kind: 'press_key', key: 'esc' },
      viewport: { width: 1280, height: 720 },
      availableKeys: ['Enter', 'Space', 'Escape'],
    })).toEqual({
      kind: 'press_key',
      key: 'Escape',
    })

    // 5. Legacy prompt modes `v1..v3.1` keep `reflectionMode = 'off'` and zero prompt drift
    for (const legacyMode of ['v1-sft-compat', 'v2-structured', 'v2.1', 'v2.2', 'v3.0', 'v3.1'] as const) {
      expect(resolveReflectionMode({
        promptMode: legacyMode,
        arm: 'airi-tiered-full',
        enableDiagnostics: true,
        explicitMode: 'active',
      })).toBe('off')
      const composed = buildAtomicGameAgentPrompt({
        profile: {
          profileId: 'p1',
          gameId: 'g1',
          displayName: 'Generic Sim',
          entryUrl: 'http://localhost/sim',
          goal: 'Reach exit.',
          safetyPolicy: { forbiddenTextPatterns: [] },
        },
        toolDescriptors: [],
        observation: modalObs,
        memoryDigest: 'empty',
        scratchpad: [],
        enableThinking: false,
        stepIndex: 1,
        tuning: resolveRuntimeTuning({ promptMode: legacyMode }),
      })
      expect(composed.user).not.toContain('[Meta-Recovery Directive')
      expect(composed.user).not.toContain('[Verified Target:')
    }
  })

  it('m8.3.1 P1-01/P1-02/P1-03: enforces cross-representation pixel/element & confirm-key exclusion, grounds fallback cooling candidates & protects successful cursor shifts, and enforces 320/400 schema budgets', () => {
    // 1. `P1-01`: Confirm-key alias equivalence (`press_key:Space` recommended excludes `press_key:enter` / `press_key:a`)
    expect(areCoolingSignaturesEquivalent('press_key:Space', 'press_key:enter')).toBe(true)
    expect(areCoolingSignaturesEquivalent('press_key:Space', 'press_key:a@focus:储物袋')).toBe(true)
    expect(areCoolingSignaturesEquivalent('press_key:a@focus:储物袋', 'press_key:enter@focus:行动')).toBe(false)

    // `P1-01`: Pixel-recommended `click_pixel (450, 195)` inside DOM button `'恢复对局'` (`bbox: 420..560 x 180..216`)
    // MUST exclude semantic `'click:恢复对局'` AND vice-versa!
    const domHubObs = makeTestObs({
      id: 'dom-hub-p101',
      hash: 'hash-dom-p101',
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '收起待完成的选择', disabled: false, inDialog: true, bbox: { x: 200, y: 180, width: 160, height: 36 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: '恢复对局', disabled: false, inDialog: true, bbox: { x: 420, y: 180, width: 140, height: 36 } },
      ],
    })
    const domHubSketch = buildSemanticObservationSketch({ observation: domHubObs, stepIndex: 3, timelineEpoch: 0 })
    const excludedFromPixel = buildExcludedRecommendedSignatures({
      recommendedActionHint: { kind: 'click_pixel', x: 450, y: 195 },
      recentEvidences: [],
      originHubSketch: domHubSketch,
      originElements: domHubObs.elements,
      viewport: { width: 1280, height: 720 },
    })
    expect(excludedFromPixel.some(ex => areCoolingSignaturesEquivalent('click:恢复对局', ex))).toBe(true)

    const excludedFromElement = buildExcludedRecommendedSignatures({
      recommendedActionHint: { kind: 'click_element', label: '恢复对局' },
      recentEvidences: [],
      originHubSketch: domHubSketch,
      originElements: domHubObs.elements,
      viewport: { width: 1280, height: 720 },
    })
    expect(excludedFromElement.some(ex => areCoolingSignaturesEquivalent('click:xy(490,198)', ex))).toBe(true)

    // 2. `P1-02`: Genuine cursor-shift `press_key:down` (`uiChanged: true, expectationStatus: 'satisfied', outcomeTag: 'accepted'`)
    // is NEVER misclassified as non-progress!
    const menuObsA = makeTestObs({
      id: 'menu-a',
      hash: 'hash-menu-a',
      availableKeys: ['up', 'down', 'a', 'b'],
      text: '► 行动\n储物袋',
    })
    const menuObsB = makeTestObs({
      id: 'menu-b',
      hash: 'hash-menu-b',
      availableKeys: ['up', 'down', 'a', 'b'],
      text: '行动\n► 储物袋',
    })
    const menuSketchA = buildSemanticObservationSketch({ observation: menuObsA, stepIndex: 1, timelineEpoch: 0 })
    const menuSketchB = buildSemanticObservationSketch({ observation: menuObsB, stepIndex: 2, timelineEpoch: 0 })
    const shiftAppended = appendStepEvidenceToRingBuffer({
      ringBuffer: [],
      ringCapacity: 24,
      stepIndex: 1,
      timelineEpoch: 0,
      before: menuSketchA,
      after: menuSketchB,
      payload: {
        kind: 'act',
        action: { op: 'press_key', key: 'down' },
        targetKey: 'down',
        summary: 'press_key down',
      },
      uiChanged: true,
      canonicalProgress: false,
      strategyWriteClusters: [],
    })
    expect(shiftAppended.latestEvidence.outcome.expectationStatus).toBe('satisfied')
    expect(shiftAppended.latestEvidence.outcome.outcomeTag).toBe('accepted')
    expect(isNonProgressStepEvidence(shiftAppended.latestEvidence)).toBe(false)

    // `P1-02`: Ungrounded fallback `packet.originActionSignature` (with only successful cursor-shift steps or empty non-progress history)
    // MUST NOT install an ungrounded `ActionCoolingRule`, while still activating `RecoveryOverlay`!
    const supUngrounded = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'certified-progress' })
    supUngrounded.mailbox = {
      requestId: 'req-p102-ungrounded',
      requestedAtStep: 1,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 0,
      originHubSketch: menuSketchA,
      originActionSignature: 'press_key:down',
      recentEvidencesAtRequest: shiftAppended.ringBuffer,
      triggerReason: 'pressure_fast',
      pressureAtTrigger: { fast: 0.75, slow: 0.4 },
      candidatePlans: [],
      filmstripSteps: [1],
      latencyMs: 3,
      verdict: {
        classification: 'affordance_misgrounding',
        confidence: 0.9,
        diagnosisSummary: 'Do not cool successful cursor move.',
        retractMemoryKeys: [],
        cooledTargetHint: { actionSignature: 'press_key:down' },
        evidenceStepIndices: [1],
      },
    }
    const stage2Ungrounded = consumeReflectionMailboxAtStage2({
      state: supUngrounded,
      stepIndex: 2,
      observation: menuObsB,
      memoryLedger: createGenericMemoryLedger(),
    })
    expect(supUngrounded.coolingRules).toHaveLength(0)
    expect(supUngrounded.activeOverlay).toBeDefined()
    expect(stage2Ungrounded.overlayDigestLine).toContain('[Meta-Recovery Directive')

    // 3. `P1-03`: Budgeted anchor appending keeps `counterBeliefRule.summary <= 320` & `recoveryHypothesis <= 400`,
    // remains idempotent across parse + Stage 2 consumption, and passes `MetaReflectionVerdictSchema`!
    const longSummary = '规'.repeat(312)
    const longHypothesis = '策'.repeat(392)
    const snapBudget = makeSnapshot({
      viewport: { width: 1280, height: 720 },
      originHubSketch: domHubSketch,
      originElements: domHubObs.elements,
      recentEvidences: [],
    })
    const budgetVerdict = parseAndSanitizeMetaReflectionVerdict({
      rawOutput: JSON.stringify({
        classification: 'affordance_misgrounding',
        confidence: 0.95,
        diagnosisSummary: 'Long summary budget test.',
        counterBeliefRule: {
          title: 'Budgeted Counter Rule',
          summary: longSummary,
        },
        recommendedActionHint: {
          kind: 'click_norm1000',
          x: 964,
          y: 49,
        },
        recoveryHypothesis: longHypothesis,
      }),
      snapshot: snapBudget,
    })
    expect(budgetVerdict.counterBeliefRule!.summary.length).toBeLessThanOrEqual(320)
    expect(budgetVerdict.counterBeliefRule!.summary.endsWith('[Verified Target: click (1234, 35) in 1280x720 px]')).toBe(true)
    expect(budgetVerdict.recoveryHypothesis!.length).toBeLessThanOrEqual(400)
    expect(budgetVerdict.recoveryHypothesis!.endsWith('[Verified Target: click (1234, 35) in 1280x720 px]')).toBe(true)
    // Strict post-append Valibot schema validation MUST pass!
    expect(() => v.parse(MetaReflectionVerdictSchema, budgetVerdict)).not.toThrow()
    // Re-applying `appendAnchorWithinBudget` is strictly idempotent
    expect(
      appendAnchorWithinBudget(
        budgetVerdict.counterBeliefRule!.summary,
        '[Verified Target: click (1234, 35) in 1280x720 px]',
        320,
      ),
    ).toBe(budgetVerdict.counterBeliefRule!.summary)
  })

  it('m8.3.1 P2-01/P2-02/P2-03: enforces <=24px per-bucket non-progress threshold & same-hub scoping, drops implicit click_pixel norm1000 scaling, and fails closed on empty availableKeys', () => {
    // 1. `P2-01`: Two distinct 1-hit coordinate buckets `(64, 96)` and `(128, 96)` MUST NOT bridge via `(96, 96)` (`dist = 32 > 24`)
    // AND even two 1-hit distinct standard signatures cannot sum across `totalMatches`!
    const roomBObs = makeTestObs({ id: 'room-b', hash: 'hash-room-b', elements: [] })
    const roomAObs = makeTestObs({ id: 'room-a', hash: 'hash-room-a', elements: [] })
    const roomASketch = buildSemanticObservationSketch({
      observation: roomAObs,
      stepIndex: 1,
      timelineEpoch: 0,
      placeId: 'place_room_a',
    })
    const roomBSketch = buildSemanticObservationSketch({
      observation: roomBObs,
      stepIndex: 3,
      timelineEpoch: 0,
      placeId: 'place_room_b',
    })

    let ring: MetaStepEvidence[] = []
    // 2 failed clicks on `(96, 96)` in OTHER hub `place_room_a`
    for (const s of [1, 2]) {
      ring = appendStepEvidenceToRingBuffer({
        ringBuffer: ring,
        ringCapacity: 24,
        stepIndex: s,
        timelineEpoch: 0,
        before: roomASketch,
        after: roomASketch,
        payload: { kind: 'act', action: { op: 'click', x: 96, y: 96 }, summary: 'click(96,96)' },
        uiChanged: false,
        canonicalProgress: false,
        strategyWriteClusters: [],
      }).ringBuffer
    }
    // 1 failed click on `(64, 96)` and 1 failed click on `(112, 96)` (`bucket (128, 96)`) in CURRENT hub `place_room_b` (`sameHubWindow.length = 2 -> minRequired = 2`)
    ring = appendStepEvidenceToRingBuffer({
      ringBuffer: ring,
      ringCapacity: 24,
      stepIndex: 3,
      timelineEpoch: 0,
      before: roomBSketch,
      after: roomBSketch,
      payload: { kind: 'act', action: { op: 'click', x: 64, y: 96 }, summary: 'click(64,96)' },
      uiChanged: false,
      canonicalProgress: false,
      strategyWriteClusters: [],
    }).ringBuffer
    ring = appendStepEvidenceToRingBuffer({
      ringBuffer: ring,
      ringCapacity: 24,
      stepIndex: 4,
      timelineEpoch: 0,
      before: roomBSketch,
      after: roomBSketch,
      payload: { kind: 'act', action: { op: 'click', x: 112, y: 96 }, summary: 'click(112,96)' },
      uiChanged: false,
      canonicalProgress: false,
      strategyWriteClusters: [],
    }).ringBuffer

    // Cross-hub `(96, 96)` from `place_room_a` is excluded, AND 1-hit `(64, 96)` + 1-hit `(128, 96)` at `place_room_b` do NOT bridge or sum to 2!
    expect(resolveEmpiricallyGroundedCooledTarget({
      hinted: { actionSignature: 'click:xy(96,96)' },
      recentEvidences: ring,
      originHubSketch: roomBSketch,
      timelineEpoch: 0,
    })).toEqual({})
    expect(resolveEmpiricallyGroundedCooledTarget({
      hinted: { actionSignature: 'click:xy(64,96)' },
      recentEvidences: ring,
      originHubSketch: roomBSketch,
      timelineEpoch: 0,
    })).toEqual({})

    // 2. `P2-02`: `click_pixel (900, 500)` on `800x600` is strictly dropped (no implicit `norm1000` conversion!),
    // and `click_pixel` without a valid integer viewport is strictly dropped!
    expect(sanitizeRecommendedActionHint({
      hint: { kind: 'click_pixel', x: 900, y: 500 },
      viewport: { width: 800, height: 600 },
    })).toBeUndefined()
    expect(sanitizeRecommendedActionHint({
      hint: { kind: 'click_pixel', x: 200, y: 200 },
      viewport: undefined,
    })).toBeUndefined()
    expect(sanitizeRecommendedActionHint({
      hint: { kind: 'click_pixel', x: 200, y: 200 },
      viewport: { width: 1280.5, height: 720 },
    })).toBeUndefined()

    // 3. `P2-03`: `press_key` fails closed when `availableKeys` is empty `[]` or `undefined`!
    expect(sanitizeRecommendedActionHint({
      hint: { kind: 'press_key', key: 'Escape' },
      viewport: { width: 1280, height: 720 },
      availableKeys: [],
    })).toBeUndefined()
    expect(sanitizeRecommendedActionHint({
      hint: { kind: 'press_key', key: 'Escape' },
      viewport: { width: 1280, height: 720 },
      availableKeys: undefined,
    })).toBeUndefined()
  })

  it('m8.3.2 closure: pairs beforeElements/beforeViewport with latestContradictedHubEv, rejects same-placeId different-subscreen cross-counting via matchesCoolingHub, and prevents empty summary/recoveryHypothesis after anchor strip', async () => {
    // 1. Homogeneous `latestContradictedHubEv` pairing (`beforeSketch + beforeElements + beforeViewport`):
    // Step 1 is at `hubObs` (`decision_hub` with `'恢复对局'` at `(450, 195)`), and `afterObservation` is a transient feedback modal
    // with completely different elements at `(450, 195)` (`'错误信息弹窗'`). Triggering reflection at Step 1 MUST freeze `hubObs.elements`
    // (from `latestContradictedHubEv.beforeElements`), NOT `feedbackModalObs.elements`!
    const hubObs = makeTestObs({
      id: 'hub-homog',
      hash: 'hash-hub-homog',
      viewport: { width: 1280, height: 720 },
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '收起待完成的选择', disabled: false, inDialog: true, bbox: { x: 200, y: 180, width: 160, height: 36 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: '恢复对局', disabled: false, inDialog: true, bbox: { x: 420, y: 180, width: 140, height: 36 } },
      ],
    })
    const feedbackModalObs = makeTestObs({
      id: 'fb-modal',
      hash: 'hash-fb-modal',
      viewport: { width: 1024, height: 600 },
      text: '操作无效提示',
      elements: [
        { ref: 'e9', source: 'dom', role: 'button', tag: 'button', name: '我知道了', disabled: false, inDialog: true, bbox: { x: 420, y: 180, width: 140, height: 36 } },
      ],
    })

    const supHomog = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'strict-heartbeat',
      policy: { heartbeatSteps: 2, minReflectorIntervalSteps: 1, initialPressureMinStep: 2 },
    })
    const regHomog = createAgentModelAdapterRegistry()
    regHomog.register(agentModelAdapterRegistration({
      componentId: 'mock-reflector-homog',
      roles: ['reflector'],
      priority: 100,
      implementation: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock-reflector-homog',
          latencyMs: 2,
          // Reflector recommends clicking pixel `(450, 195)` (inside `'恢复对局'` on `hubObs`) and mistakenly puts `'click:恢复对局'` in `cooledTargetHint`!
          output: JSON.stringify({
            classification: 'belief_trap_loop',
            confidence: 0.94,
            diagnosisSummary: 'Click 恢复对局 at (450, 195) instead of 收起待完成的选择.',
            retractMemoryKeys: [],
            cooledTargetHint: { actionSignature: 'click:恢复对局' },
            recommendedActionHint: { kind: 'click_pixel', x: 450, y: 195 },
            selectedPlanId: 'plan-select-alternative-control',
            evidenceStepIndices: [1, 2],
          }),
        }),
      },
    }))

    // Step 1: non-progress `click e1` on `hubObs -> hubObs` (`contradicted`)
    await recordStepAndMaybeScheduleReflection({
      state: supHomog,
      sessionId: 'sess-homog',
      gameId: 'generic_suite',
      goal: 'Resume.',
      goalMode: 'directed',
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
      hasSavedCheckpoints: false,
      stepIndex: 1,
      beforeObservation: hubObs,
      afterObservation: hubObs,
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, targetKey: '收起待完成的选择', summary: 'click 收起待完成的选择' },
      uiChanged: false,
      canonicalProgress: false,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: regHomog,
    })
    // Step 2: `hubObs -> feedbackModalObs` (`uiChanged: false` simulated contradicted step where `afterObservation` has foreign `feedbackModalObs.elements` & `1024x600` viewport!)
    await recordStepAndMaybeScheduleReflection({
      state: supHomog,
      sessionId: 'sess-homog',
      gameId: 'generic_suite',
      goal: 'Resume.',
      goalMode: 'directed',
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
      hasSavedCheckpoints: false,
      stepIndex: 2,
      beforeObservation: hubObs,
      afterObservation: feedbackModalObs,
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, targetKey: '收起待完成的选择', summary: 'click 收起待完成的选择' },
      uiChanged: false,
      canonicalProgress: false,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: regHomog,
      awaitInFlightForDeterministicCalibration: true,
    })

    // Mailbox MUST carry `hubObs.elements` (`'恢复对局'`) & `1280x720` viewport from `latestContradictedHubEv`, NOT `feedbackModalObs`!
    expect(supHomog.mailbox?.originElements?.map(e => e.name)).toEqual(['收起待完成的选择', '恢复对局'])
    expect(supHomog.mailbox?.viewport).toEqual({ width: 1280, height: 720 })
    // And `cooledTargetHint: 'click:恢复对局'` WAS stripped via pixel->element exclusion against `originElements`!
    expect(supHomog.mailbox?.verdict.cooledTargetHint).toBeUndefined()

    // 2. Unified `matchesCoolingHub` in `doesEvidenceMatchOriginContext`:
    // Two distinct sub-screens sharing the SAME `placeId: 'shared_place'` and `sceneKey: 'shared_scene'` (e.g., main hub vs sub-panel)
    // MUST NOT cross-count non-progress hits!
    const subPanelA = makeTestObs({
      id: 'sub-a',
      hash: 'hash-sub-a',
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '选项一', disabled: false, inDialog: true, bbox: { x: 40, y: 40, width: 100, height: 32 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: '选项二', disabled: false, inDialog: true, bbox: { x: 160, y: 40, width: 100, height: 32 } },
      ],
    })
    const subPanelB = makeTestObs({
      id: 'sub-b',
      hash: 'hash-sub-b',
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '子页返回', disabled: false, inDialog: true, bbox: { x: 40, y: 40, width: 100, height: 32 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: '子页详情', disabled: false, inDialog: true, bbox: { x: 160, y: 40, width: 100, height: 32 } },
      ],
    })
    const sketchSubA = buildSemanticObservationSketch({ observation: subPanelA, stepIndex: 1, timelineEpoch: 0, sceneKey: 'shared_scene', placeId: 'shared_place' })
    const sketchSubB = buildSemanticObservationSketch({ observation: subPanelB, stepIndex: 3, timelineEpoch: 0, sceneKey: 'shared_scene', placeId: 'shared_place' })
    let subRing: MetaStepEvidence[] = []
    for (const s of [1, 2]) {
      subRing = appendStepEvidenceToRingBuffer({
        ringBuffer: subRing,
        ringCapacity: 24,
        stepIndex: s,
        timelineEpoch: 0,
        before: sketchSubA,
        after: sketchSubA,
        payload: { kind: 'act', action: { op: 'press_key', key: 'Escape' }, targetKey: 'Escape', summary: 'press_key Escape' },
        uiChanged: false,
        canonicalProgress: false,
        strategyWriteClusters: [],
      }).ringBuffer
    }
    expect(resolveEmpiricallyGroundedCooledTarget({
      hinted: { actionSignature: 'press_key:Escape' },
      recentEvidences: subRing,
      originHubSketch: sketchSubB,
      timelineEpoch: 0,
    })).toEqual({})

    // 3. Empty summary / empty recoveryHypothesis safety when raw text ONLY contained a stale/forged `[Verified Target/Key: ...]`
    // and the current `recommendedActionHint` was dropped as out-of-bounds!
    const anchorOnlySnap = makeSnapshot({
      viewport: { width: 800, height: 600 },
      originHubSketch: sketchSubA,
      originElements: subPanelA.elements,
      recentEvidences: subRing,
    })
    const anchorOnlySanitized = parseAndSanitizeMetaReflectionVerdict({
      rawOutput: JSON.stringify({
        classification: 'affordance_misgrounding',
        confidence: 0.92,
        diagnosisSummary: 'Valid diagnosis summary.',
        counterBeliefRule: {
          title: 'Forged Anchor Rule',
          summary: '[Verified Target: click (9999, 9999) in 800x600 px]',
        },
        recommendedActionHint: {
          kind: 'click_pixel',
          x: 9999,
          y: 9999,
        },
        recoveryHypothesis: '   [Verified Key: press_key F12]   ',
      }),
      snapshot: anchorOnlySnap,
    })
    expect(anchorOnlySanitized.recommendedActionHint).toBeUndefined()
    expect(anchorOnlySanitized.counterBeliefRule).toBeUndefined()
    expect(anchorOnlySanitized.recoveryHypothesis).toBeUndefined()
    expect(() => v.parse(MetaReflectionVerdictSchema, anchorOnlySanitized)).not.toThrow()
  })
})
