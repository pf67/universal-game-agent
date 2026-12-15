import type {
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiElement,
  GameValidationProfile,
  MetaReflectorSnapshotInput,
  MetaStepEvidence,
} from '../src'

import { safeParse } from 'valibot'
import { describe, expect, it } from 'vitest'

import {
  agentModelAdapterRegistration,
  agentToolCapability,
  appendStepEvidenceToRingBuffer,
  arbitrateProposalWithSupervisor,
  areSketchesSameDecisionHub,
  buildCanonicalActionSignature,
  buildMetaReflectorPrompt,
  buildSemanticObservationSketch,
  checkActionConsequenceViolation,
  consumeReflectionMailboxAtStage2,
  createAgentModelAdapterRegistry,
  createEmptyPersistentGameMemory,
  createGenericMemoryLedger,
  createGenericMemoryToolAdapters,
  createReflectionSupervisorState,
  createReplaySurfaceDriver,
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_CONSEQUENCE_COMMIT_POLICY,
  doesActionMatchCooledSignature,
  evaluateAndApplyBeliefWrite,
  evaluateAndApplyRuleWrite,
  extractPresentedMemoryEntries,
  filterLedgerForActiveQuarantine,
  formatRecoveryOverlayInSlot,
  hasHardHubStructuralConflict,
  isConfirmActionSignature,
  matchesCoolingHub,
  parseAndSanitizeMetaReflectionVerdict,
  PersistentGameMemoryPayloadSchema,
  recordStepAndMaybeScheduleReflection,
  ReflectorParseError,
  resolveRuntimeTuning,
  retractAndQuarantineMemories,
  runAtomicGameAgentSession,
  selectTemporalFilmstripFrames,
  selectZoneBudgetedElements,
} from '../src'

function makeBaseSnapshot(overrides?: Partial<MetaReflectorSnapshotInput>): MetaReflectorSnapshotInput {
  return {
    requestId: 'req-m82',
    sessionId: 'sess-m82',
    gameId: 'generic_strategy_sim',
    goal: 'Complete current objective.',
    goalMode: 'directed',
    timelineEpoch: 0,
    memoryRevisionAtRequest: 1,
    requestedAtStep: 18,
    triggerReason: 'pressure_fast',
    pressure: { stepScore: 0.75, fastPressure: 0.82, slowPressure: 0.45, windows: [] },
    recentEvidences: [],
    memoryLedgerSnapshot: createGenericMemoryLedger(),
    candidatePlans: [
      {
        planId: 'plan-select-alternative-control',
        archetype: 'select_alternative_control',
        description: 'Pick an uncooled enabled control.',
      },
    ],
    filmstrip: [],
    ...overrides,
  }
}

function makeDomObs(params: {
  id: string
  hash: string
  hasActiveDialog?: boolean
  elements: AtomicUiElement[]
  screenshotPath?: string
  screenshotBase64?: string
  text?: string
}): AtomicSurfaceObservation {
  return {
    observationId: params.id,
    surfaceHash: params.hash,
    surfaceMode: 'dom',
    url: 'http://localhost/sim',
    title: 'Generic Sim',
    viewport: { width: 1600, height: 1000 },
    hasCanvas: false,
    hasActiveDialog: Boolean(params.hasActiveDialog),
    visibleTextBlocks: params.text ? [{ region: 'main', text: params.text }] : [],
    elements: params.elements,
    screenshotPath: params.screenshotPath,
    screenshotBase64: params.screenshotBase64,
    capturedAt: '2026-12-13T00:00:00.000Z',
    evidenceRefs: [],
  }
}

describe('m8.2 R1 core runtime audit closure (R1-01..17 + R2-12, 16..19, 21..22)', () => {
  it('enforces R1-01 (P0): rejects unclosed <think>/<thought> drafts without retracting memory and downgrades under-specified intervention JSON to insufficient_evidence', () => {
    const ledger = createGenericMemoryLedger()
    ledger.facts.strategy_alpha = {
      key: 'strategy_alpha',
      fact: 'Always click primary action after selecting a card.',
      scope: 'general',
      stepIndex: 5,
      updatedAt: '2026-12-13T00:00:05.000Z',
    }
    const snapshot = makeBaseSnapshot({ memoryLedgerSnapshot: ledger })

    // 1. Truncated unclosed `<think>` containing draft JSON MUST throw ReflectorParseError
    const truncatedThinkDraft = [
      '<think>',
      'Wait, maybe {"classification":"belief_trap_loop","confidence":0.95,"diagnosisSummary":"draft hypothesis","retractMemoryKeys":["strategy_alpha"]} applies?',
      'Let me verify the remaining frames before deciding...',
    ].join('\n')

    expect(() =>
      parseAndSanitizeMetaReflectionVerdict({
        rawOutput: truncatedThinkDraft,
        snapshot,
      }),
    ).toThrow(ReflectorParseError)

    // Closed first `<think>...</think>` followed by a second unclosed `<thought>` MUST also throw
    expect(() =>
      parseAndSanitizeMetaReflectionVerdict({
        rawOutput: '<think>step 1</think>\n<thought>draft {"classification":"belief_trap_loop","confidence":0.9,"diagnosisSummary":"x"}',
        snapshot,
      }),
    ).toThrow(ReflectorParseError)

    // 2. Intervention classification missing numeric `confidence` or missing `diagnosisSummary` downgrades to `insufficient_evidence` with zero retractions
    const missingConfidence = parseAndSanitizeMetaReflectionVerdict({
      rawOutput: JSON.stringify({
        classification: 'belief_trap_loop',
        diagnosisSummary: 'Looping on disabled control.',
        retractMemoryKeys: ['strategy_alpha'],
        cooledTargetHint: { actionSignature: 'click:alpha' },
        selectedPlanId: 'plan-select-alternative-control',
      }),
      snapshot,
    })
    expect(missingConfidence.classification).toBe('insufficient_evidence')
    expect(missingConfidence.retractMemoryKeys).toEqual([])
    expect(missingConfidence.cooledTargetHint).toBeUndefined()
    expect(missingConfidence.selectedPlanId).toBeUndefined()

    const missingDiagnosis = parseAndSanitizeMetaReflectionVerdict({
      rawOutput: JSON.stringify({
        classification: 'affordance_misgrounding',
        confidence: 0.91,
        diagnosisSummary: '   ',
        retractMemoryKeys: ['strategy_alpha'],
      }),
      snapshot,
    })
    expect(missingDiagnosis.classification).toBe('insufficient_evidence')
    expect(missingDiagnosis.retractMemoryKeys).toEqual([])
  })

  it('enforces R1-02: restricts retractions to presented prompt window with unchanged entry version and binds cooling/overlay to originHubSketch', () => {
    const ledger = createGenericMemoryLedger()
    // Insert 18 facts: `fact_01` and `fact_02` fall OUTSIDE the `.slice(-16)` prompt window!
    const distinctTopics = [
      'North cellar door requires brass keycard from archive.',
      'East tower elevator uses power fuse from boiler room.',
      'Merchant caravan trades iron ore for lantern oil.',
      'Library terminal accepts four-digit lunar calendar code.',
      'Bridge lever remains locked until aqueduct valve opens.',
      'Garden statue rotates counter-clockwise toward courtyard.',
      'Workshop anvil repairs cracked shield with copper ingots.',
      'Observatory telescope aligns constellations at midnight.',
      'Harbor ferry departs after ringing bronze bell twice.',
      'Clicking collapse details panel repeatedly advances turn.',
      'Clicking top badge submits active round selection.',
      'Harbor warehouse crate hides spare grappling hook.',
      'Clocktower pendulum stops when counterweight is removed.',
      'Subway turnstile accepts silver token from kiosk.',
      'Greenhouse sprinkler extinguishes blue spores on vine.',
      'Armory locker opens with sergeant badge number.',
      ' Chapel organ unlocks hidden crypt staircase.',
      'Lighthouse mirror reflects beam toward reef beacon.',
    ]
    for (let i = 1; i <= 18; i++) {
      const key = `fact_${String(i).padStart(2, '0')}`
      ledger.facts[key] = {
        key,
        fact: distinctTopics[i - 1]!,
        scope: 'general',
        stepIndex: i,
        updatedAt: `2026-12-13T00:00:${String(i).padStart(2, '0')}.000Z`,
      }
    }

    const snapshot = makeBaseSnapshot({ memoryLedgerSnapshot: ledger })
    // Reflector tries to retract `fact_01` (never shown in 16-item prompt!), `fact_10` (shown & unchanged), and `fact_11` (shown, will mutate at S19)
    const verdict = parseAndSanitizeMetaReflectionVerdict({
      rawOutput: JSON.stringify({
        classification: 'belief_trap_loop',
        confidence: 0.92,
        diagnosisSummary: 'Variant 10 and 11 caused repeated no-op.',
        retractMemoryKeys: ['fact_01', 'fact_10', 'fact_11'],
        cooledTargetHint: { actionSignature: 'click:折叠详情' },
      }),
      snapshot,
    })
    // `fact_01` is already stripped at sanitization because it was outside the 16 presented entries!
    expect(verdict.retractMemoryKeys).toEqual(['fact_10', 'fact_11'])

    const hubAObs = makeDomObs({
      id: 'hub-a',
      hash: 'hash-hub-a',
      hasActiveDialog: true,
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: '折叠详情', disabled: false, inDialog: true, bbox: { x: 100, y: 100, width: 120, height: 40 } },
        { ref: 'e2', role: 'button', tag: 'button', name: '提交方案', disabled: false, inDialog: true, bbox: { x: 300, y: 100, width: 120, height: 40 } },
      ],
    })
    const hubBObs = makeDomObs({
      id: 'hub-b',
      hash: 'hash-hub-b',
      hasActiveDialog: false,
      elements: [
        { ref: 'e9', role: 'button', tag: 'button', name: '前往下一章', disabled: false, inDialog: false, bbox: { x: 500, y: 400, width: 160, height: 44 } },
        { ref: 'e10', role: 'button', tag: 'button', name: '查看地图', disabled: false, inDialog: false, bbox: { x: 700, y: 400, width: 160, height: 44 } },
      ],
    })
    const originHubSketch = buildSemanticObservationSketch({
      observation: hubAObs,
      stepIndex: 18,
      timelineEpoch: 0,
    })
    const hubBSketch = buildSemanticObservationSketch({
      observation: hubBObs,
      stepIndex: 20,
      timelineEpoch: 0,
    })

    // Simulate `fact_11` being updated asynchronously at Step 19 BEFORE mailbox consumption at Step 20!
    const presentedEntries = extractPresentedMemoryEntries(ledger)
    ledger.facts.fact_11 = {
      ...ledger.facts.fact_11!,
      fact: 'Updated verified fact at step 19: button 11 unlocks archive.',
      stepIndex: 19,
      updatedAt: '2026-12-13T00:00:59.000Z',
    }

    const state = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'certified-progress' })
    let r102Ring: MetaStepEvidence[] = []
    for (const s of [17, 18]) {
      r102Ring = appendStepEvidenceToRingBuffer({
        ringBuffer: r102Ring,
        ringCapacity: 24,
        stepIndex: s,
        timelineEpoch: 0,
        before: originHubSketch,
        after: originHubSketch,
        beforeElements: hubAObs.elements,
        payload: {
          kind: 'act',
          action: { op: 'click', ref: 'e1' },
          targetKey: '折叠详情',
          summary: 'click 折叠详情',
        },
        uiChanged: false,
        canonicalProgress: false,
        strategyWriteClusters: [],
      }).ringBuffer
    }
    state.mailbox = {
      requestId: 'req-r1-02',
      requestedAtStep: 18,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 18,
      originHubSketch,
      originElements: hubAObs.elements,
      originActionSignature: 'click:折叠详情',
      recentEvidencesAtRequest: r102Ring,
      presentedEntries,
      triggerReason: 'pressure_fast',
      pressureAtTrigger: { fast: 0.82, slow: 0.45 },
      verdict,
      candidatePlans: snapshot.candidatePlans,
      filmstripSteps: [15, 16, 17, 18],
      latencyMs: 12,
    }

    // Consume at Step 20 while current observation has moved to `hubBObs`!
    const consumed = consumeReflectionMailboxAtStage2({
      state,
      stepIndex: 20,
      observation: hubBObs,
      memoryLedger: ledger,
    })

    expect(state.currentStepConsumedVerdict?.requestId).toBe('req-r1-02')
    // `fact_10` (unchanged) retracted; `fact_11` (mutated at S19) & `fact_01` (not presented) BOTH preserved!
    expect(consumed.persistedLedger.facts.fact_10).toBeUndefined()
    expect(consumed.persistedLedger.facts.fact_11?.fact).toContain('Updated verified fact at step 19')
    expect(consumed.persistedLedger.facts.fact_01).toBeDefined()

    // Cooling rule & recovery evaluation tracker MUST bind to `originHubSketch` (`hubA`), NOT `hubB`!
    expect(state.coolingRules).toHaveLength(1)
    expect(state.coolingRules[0]!.decisionHubId).toBe(originHubSketch.decisionHubId)
    expect(state.coolingRules[0]!.decisionHubId).not.toBe(hubBSketch.decisionHubId)
    expect(state.pendingEvaluations.at(-1)?.originHubId).toBe(originHubSketch.decisionHubId)
  })

  it('enforces R1-04, R1-05, R1-06, R1-15: eliminates fakeHubSketch cross-hub false positives, arrowup/alt confirm collision, case-mismatch self-redirect, scroll/select collapse, DOM token leak, and modal bare-key priority', () => {
    const tuning = resolveRuntimeTuning({ promptMode: 'v3.2' })

    // 1. `isConfirmActionSignature` must NEVER match `arrowup`, `alt`, or `enter_portal`
    expect(isConfirmActionSignature('press_key:a')).toBe(true)
    expect(isConfirmActionSignature('press_key:enter')).toBe(true)
    expect(isConfirmActionSignature('press_key:arrowup')).toBe(false)
    expect(isConfirmActionSignature('press_key:alt')).toBe(false)

    // 2. `matchesCoolingHub` must NEVER cross-match an unrelated decision hub B even when both focus "Save"
    const pixHubAObs: AtomicSurfaceObservation = {
      observationId: 'pix-a',
      surfaceHash: 'pix-hash-a',
      surfaceMode: 'pixel',
      viewport: { width: 240, height: 160 },
      hasCanvas: true,
      hasActiveDialog: true,
      availableKeys: ['up', 'down', 'a', 'b'],
      frameMetrics: { frameNumber: 10, meanLuminance: 120, isDarkFrame: false, perceptualHash: '1111111111111111' },
      visibleTextBlocks: [],
      elements: [
        { ref: 'm1', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Resume', disabled: false, bbox: { x: 160, y: 20, width: 60, height: 16 } },
        { ref: 'm2', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Save', disabled: false, bbox: { x: 160, y: 40, width: 60, height: 16 } },
        { ref: 'm3', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Exit', disabled: false, bbox: { x: 160, y: 60, width: 60, height: 16 } },
      ],
      layerV2: {
        schemaVersion: 'observation_v2',
        clock: 'stepped_paused',
        focus: { label: 'Save', confidence: 0.95 },
      } as unknown as AtomicSurfaceObservation['layerV2'],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    const pixHubBObs: AtomicSurfaceObservation = {
      observationId: 'pix-b',
      surfaceHash: 'pix-hash-b',
      surfaceMode: 'pixel',
      viewport: { width: 240, height: 160 },
      hasCanvas: true,
      hasActiveDialog: true,
      availableKeys: ['up', 'down', 'a', 'b'],
      frameMetrics: { frameNumber: 90, meanLuminance: 80, isDarkFrame: false, perceptualHash: 'ffffffffffffffff' },
      visibleTextBlocks: [],
      elements: [
        { ref: 's1', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Slot 1', disabled: false, bbox: { x: 20, y: 70, width: 60, height: 16 } },
        { ref: 's2', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Slot 2', disabled: false, bbox: { x: 20, y: 90, width: 60, height: 16 } },
        { ref: 's3', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Save', disabled: false, bbox: { x: 20, y: 110, width: 60, height: 16 } },
      ],
      layerV2: {
        schemaVersion: 'observation_v2',
        clock: 'stepped_paused',
        focus: { label: 'Save', confidence: 0.95 },
      } as unknown as AtomicSurfaceObservation['layerV2'],
      capturedAt: '2026-12-13T00:01:00.000Z',
      evidenceRefs: [],
    }
    const hubA = buildSemanticObservationSketch({
      observation: pixHubAObs,
      stepIndex: 10,
      timelineEpoch: 0,
      placeId: 'place_room_1',
    })
    const hubB = buildSemanticObservationSketch({
      observation: pixHubBObs,
      stepIndex: 25,
      timelineEpoch: 0,
      placeId: 'place_shrine_9',
    })
    expect(hubA.interactionRole).toBe('decision_hub')
    expect(hubB.interactionRole).toBe('decision_hub')

    const hubARule = {
      ruleId: 'cool-hub-a',
      createdAtStep: 10,
      expiresAtStep: 30,
      timelineEpoch: 0,
      decisionHubId: hubA.decisionHubId,
      hubSceneKey: hubA.sceneKey,
      hubPlaceId: hubA.placeId,
      interactionRole: hubA.interactionRole,
      hubOptionLabels: hubA.optionLabels,
      hubAffordanceSignature: hubA.affordanceSignature,
      hubVisualClusterKey: hubA.visualClusterKey,
      hubPhash: hubA.pHash,
      focusedTarget: hubA.focusedTarget,
      actionSignature: 'press_key:a',
      reason: 'Save option failed repeatedly.',
      cursorShiftedSinceLastConfirm: false,
      triggerCount: 0,
    }
    expect(matchesCoolingHub(hubA, hubARule)).toBe(true)
    expect(matchesCoolingHub(hubB, hubARule)).toBe(false)

    // Verify `press_key:ArrowUp` at `hubA` is NOT intercepted by `press_key:a` cooling rule!
    const statePixel = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'certified-progress' })
    statePixel.currentStepSketch = hubA
    statePixel.coolingRules.push({ ...hubARule })
    const arrowUpArb = arbitrateProposalWithSupervisor({
      state: statePixel,
      stepIndex: 11,
      observation: pixHubAObs,
      proposedPayload: {
        kind: 'act',
        action: { op: 'press_key', key: 'ArrowUp' },
        summary: 'press_key ArrowUp',
      },
      tuning,
      consequencePolicy: {
        allowExitOrSurrender: false,
        allowResetOrDelete: false,
        allowOverwriteSave: false,
        allowRealMoney: false,
        allowExternalNavigation: false,
        allowAccountOrSettingsChange: false,
      },
    })
    expect(statePixel.currentStepArbitration).toBeUndefined()
    expect(arrowUpArb.chosenPayload).toEqual({
      kind: 'act',
      action: { op: 'press_key', key: 'ArrowUp' },
      summary: 'press_key ArrowUp',
    })

    // 3. DOM modal: mixed-case `click:Alpha` cooling rule catches coordinate `click(230, 220)` on `Alpha`,
    // NEVER self-redirects to `Alpha`, NEVER exempts DOM `click` when `cursorShiftedSinceLastConfirm=true`,
    // and chooses `inDialog` DOM button `e2 ("Beta")` instead of bare directional `press_key:up` (`R1-15`)!
    const domModalObs: AtomicSurfaceObservation = {
      ...makeDomObs({
        id: 'dom-modal',
        hash: 'dom-modal-h1',
        hasActiveDialog: true,
        elements: [
          { ref: 'e1', role: 'button', tag: 'button', name: 'Alpha', disabled: false, inDialog: true, bbox: { x: 200, y: 200, width: 120, height: 44 } },
          { ref: 'e2', role: 'button', tag: 'button', name: 'Beta', disabled: false, inDialog: true, bbox: { x: 360, y: 200, width: 120, height: 44 } },
          { ref: 'e3', role: 'combobox', tag: 'select', name: 'TierFilter', disabled: false, inDialog: true, bbox: { x: 200, y: 280, width: 120, height: 36 } },
          { ref: 'e4', role: 'button', tag: 'button', name: 'Gamma', disabled: false, inDialog: true, bbox: { x: 520, y: 200, width: 120, height: 44 } },
        ],
      }),
      availableKeys: ['up', 'down', 'enter', 'escape'],
    }
    const domSketch = buildSemanticObservationSketch({
      observation: domModalObs,
      stepIndex: 12,
      timelineEpoch: 0,
    })

    // `scroll` direction & `select` value preservation (`R1-05`)
    const scrollDownSig = buildCanonicalActionSignature({ kind: 'act', action: { op: 'scroll', deltaY: 320 }, summary: 'scroll down' }, domSketch, domModalObs.elements)
    const scrollUpSig = buildCanonicalActionSignature({ kind: 'act', action: { op: 'scroll', deltaY: -320 }, summary: 'scroll up' }, domSketch, domModalObs.elements)
    expect(scrollDownSig).not.toBe(scrollUpSig)

    const selectA = buildCanonicalActionSignature({ kind: 'act', action: { op: 'select', ref: 'e3', value: 'rank_1' }, summary: 's1' }, domSketch, domModalObs.elements)
    const selectB = buildCanonicalActionSignature({ kind: 'act', action: { op: 'select', ref: 'e3', value: 'rank_2' }, summary: 's2' }, domSketch, domModalObs.elements)
    expect(selectA).not.toBe(selectB)

    // Coordinate click inside `Alpha` bbox resolves to `click:alpha` (`R1-05`)
    const coordOnAlphaSig = buildCanonicalActionSignature(
      { kind: 'act', action: { op: 'click', x: 230, y: 220 }, summary: 'click(230,220)' },
      domSketch,
      domModalObs.elements,
    )
    expect(coordOnAlphaSig).toBe('click:alpha')

    const stateDom = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'certified-progress' })
    stateDom.currentStepSketch = domSketch
    stateDom.coolingRules.push({
      ruleId: 'cool-alpha',
      createdAtStep: 11,
      expiresAtStep: 20,
      timelineEpoch: 0,
      decisionHubId: domSketch.decisionHubId,
      hubSceneKey: domSketch.sceneKey,
      interactionRole: domSketch.interactionRole,
      hubOptionLabels: domSketch.optionLabels,
      hubAffordanceSignature: domSketch.affordanceSignature,
      hubVisualClusterKey: domSketch.visualClusterKey,
      actionSignature: 'click:Alpha', // intentionally mixed-case!
      reason: 'Alpha caused loop.',
      cursorShiftedSinceLastConfirm: true, // must NOT exempt DOM `click`! (`R1-06`)
      triggerCount: 0,
    })

    const coordArb = arbitrateProposalWithSupervisor({
      state: stateDom,
      stepIndex: 12,
      observation: domModalObs,
      proposedPayload: {
        kind: 'act',
        action: { op: 'click', x: 230, y: 220 },
        summary: 'click(230,220)',
      },
      tuning,
      consequencePolicy: {
        allowExitOrSurrender: false,
        allowResetOrDelete: false,
        allowOverwriteSave: false,
        allowRealMoney: false,
        allowExternalNavigation: false,
        allowAccountOrSettingsChange: false,
      },
    })
    expect(stateDom.currentStepArbitration?.intervention).toBe('redirect')
    // Must redirect to `inDialog` DOM button `e2 ("Beta")`, NEVER self-redirect to `e1 ("Alpha")` and NEVER pick bare `press_key:up`!
    expect(coordArb.chosenPayload.kind).toBe('act')
    if (coordArb.chosenPayload.kind === 'act') {
      expect(coordArb.chosenPayload.action).toEqual({ op: 'click', ref: 'e2' })
    }
  })

  it('enforces R1-03, R1-07, R1-17, R2-12, R2-16..19: delivers [Meta-Recovery Directive (7/7)] to Stage 4 prompt while keeping workingMemoryDigest clean, enforces advisory_only note/goal guards, stamps attempt digests, and isolates mid-step session.restore worldlines', async () => {
    // Hard epoch assertion in `appendStepEvidenceToRingBuffer` (`R1-03`)
    const s0 = buildSemanticObservationSketch({
      observation: makeDomObs({ id: 'o0', hash: 'h0', elements: [] }),
      stepIndex: 1,
      timelineEpoch: 0,
    })
    const s1 = buildSemanticObservationSketch({
      observation: makeDomObs({ id: 'o1', hash: 'h1', elements: [] }),
      stepIndex: 1,
      timelineEpoch: 1,
    })
    expect(() =>
      appendStepEvidenceToRingBuffer({
        ringBuffer: [],
        ringCapacity: 24,
        stepIndex: 1,
        timelineEpoch: 1,
        before: s0,
        after: s1,
        payload: { kind: 'act', action: { op: 'wait', ms: 100 }, summary: 'wait' },
        uiChanged: true,
        canonicalProgress: false,
        strategyWriteClusters: [],
      }),
    ).toThrow(/Cross-epoch reflection evidence/)

    // Verify `7/7 steps left` inclusive window formatting (`R1-17`)
    const slotText = formatRecoveryOverlayInSlot({
      overlayId: 'ov-1',
      eventId: 'ev-1',
      createdAtStep: 2,
      expiresAtStep: 8,
      timelineEpoch: 0,
      classification: 'belief_trap_loop',
      selectedPlanId: 'plan-select-alternative-control',
      directiveText: 'Select an alternative card instead of repeating pass.',
    }, 2)
    expect(slotText).toContain('(7/7 steps left')
    expect(slotText).not.toContain('7/6')

    // End-to-end offline `runAtomicGameAgentSession`:
    // Use `deadEndObs` from Step 1 (a 2-button decision hub where `选项乙` is disabled so ONLY `选项甲` is enabled -> `advisory_only` when cooled!),
    // save a checkpoint on `branchRootObs` first, move into `deadEndObs`, trigger reflection on `选项甲`, verify Stage 4 live directive + clean `workingMemoryDigest` + `advisory_only` note/goal scrub, then `session.restore`!
    const branchRootObs = makeDomObs({
      id: 'obs-cp-root',
      hash: 'hash-cp-root',
      hasActiveDialog: false,
      screenshotPath: '/virtual/shot-cp-root.png',
      screenshotBase64: 'AAAA',
      text: 'Branch Root Hub',
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: '进入子面板', disabled: false, bbox: { x: 100, y: 200, width: 140, height: 44 } },
        { ref: 'e2', role: 'button', tag: 'button', name: '直达终点', disabled: false, bbox: { x: 300, y: 200, width: 140, height: 44 } },
      ],
    })
    const deadEndObs = makeDomObs({
      id: 'obs-dead-end',
      hash: 'hash-dead-end',
      hasActiveDialog: true,
      screenshotPath: '/virtual/shot-dead-end.png',
      screenshotBase64: 'BBBB',
      text: 'Stuck Modal',
      elements: [
        // Two enabled buttons in dialog (`decision_hub`), where `e1` gets cooled and `e2` ("投降退出") is destructive so no safe alternative exists -> `advisory_only`!
        { ref: 'e1', role: 'button', tag: 'button', name: '选项甲', disabled: false, inDialog: true, bbox: { x: 100, y: 200, width: 140, height: 44 } },
        { ref: 'e2', role: 'button', tag: 'button', name: '投降退出', disabled: false, inDialog: true, bbox: { x: 300, y: 200, width: 140, height: 44 } },
      ],
    })

    let currentObs: AtomicSurfaceObservation = branchRootObs
    const savedSnapshots = new Map<string, AtomicSurfaceObservation>()
    const mockDriver: AtomicSurfaceDriver = {
      surfaceMode: 'dom',
      capabilities: {
        driverId: 'mock-dom-driver',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer'],
        nativeLayers: ['frame', 'text', 'elements'],
        checkpoint: { maxSlots: 8, supportsBranchTree: true },
        supportsRegionScreenshot: true,
      },
      observe: async () => ({ ...currentObs }),
      captureScreenshot: async (_label, opts) => ({
        path: opts?.region ? '/virtual/zoom-crop.png' : '/virtual/full-shot.png',
        base64: 'CCCC',
        region: opts?.region,
      }),
      checkpoint: async (label: string) => {
        const slotId = label || 'cp_branch'
        savedSnapshots.set(slotId, { ...currentObs })
        return { slotId }
      },
      restore: async (slotId: string) => {
        const snap = savedSnapshots.get(slotId)
        if (!snap)
          throw new Error(`Missing checkpoint ${slotId}`)
        currentObs = { ...snap, observationId: `${snap.observationId}-restored` }
      },
      executeAction: async ({ action }) => {
        if (action.op === 'click' && action.ref === 'e1' && currentObs.surfaceHash === 'hash-cp-root') {
          currentObs = deadEndObs
        }
        else if (action.op === 'click' && action.ref === 'e2' && currentObs.surfaceHash === 'hash-cp-root') {
          currentObs = makeDomObs({
            id: 'obs-branch-b-win',
            hash: 'hash-branch-b-win',
            screenshotPath: '/virtual/shot-win.png',
            screenshotBase64: 'DDDD',
            text: 'Branch B Cleared',
            elements: [],
          })
        }
        return {
          dispatched: true,
          actionSummary: `${action.op}:${'ref' in action ? action.ref : ''}`,
          afterObservation: { ...currentObs },
          evidenceRefs: [],
        }
      },
    }

    let modelCallSeq = 0
    const strategistPromptsByCall: string[] = []
    const rawTurns: AtomicRawTurnRecord[] = []

    const profile: GameValidationProfile = {
      profileId: 'sim-p1',
      gameId: 'generic_strategy_sim',
      displayName: 'Generic Strategy Sim',
      entryUrl: 'http://localhost/sim',
      goal: 'Reach cleared screen.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const sessionRes = await runAtomicGameAgentSession({
      profile,
      driver: mockDriver,
      arm: 'airi-tiered-full',
      maxSteps: 4,
      tuning: { promptMode: 'v3.2' },
      runPolicy: { knowledge: 'none', checkpoint: 'exploration', crossEpisodeMemory: 'off' },
      reflectionMode: 'active',
      heartbeatMode: 'strict-heartbeat',
      reflectionPolicy: {
        initialPressureMinStep: 1,
        minReflectorIntervalSteps: 1,
        heartbeatSteps: 2,
        coolingTtlSteps: 6,
        overlayTtlSteps: 6,
      },
      awaitReflectorInFlight: true,
      enableModelGoalCompletion: true,
      dumpTrainingTrace: true,
      onRawTurn: (turn) => { rawTurns.push(turn) },
      modelAdapter: {
        invoke: async (inv) => {
          modelCallSeq += 1
          strategistPromptsByCall.push((inv.input as { user: string }).user)
          if (modelCallSeq === 1) {
            // Step 1a: save checkpoint `cp_branch`
            return {
              requestId: inv.requestId,
              adapterId: 'mock-strategist',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'session.checkpoint',
                input: { label: 'cp_branch' },
                rationale: 'Save branch checkpoint first.',
              }),
            }
          }
          if (modelCallSeq === 2) {
            // Step 1b: zoom crop screenshot
            return {
              requestId: inv.requestId,
              adapterId: 'mock-strategist',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'ui.screenshot',
                input: { region: [0.05, 0.18, 0.35, 0.45] },
                rationale: 'Inspect button region crop.',
              }),
            }
          }
          if (modelCallSeq === 3) {
            // Step 1c: enter `deadEndObs`
            return {
              requestId: inv.requestId,
              adapterId: 'mock-strategist',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e1' },
                goalStatus: 'in_progress',
                rationale: 'Enter subpanel.',
              }),
            }
          }
          if (modelCallSeq === 4) {
            // Step 2 (on `deadEndObs`): click `选项甲` -> triggers strict-heartbeat at step 2 with `originHubSketch = deadEndObs`!
            return {
              requestId: inv.requestId,
              adapterId: 'mock-strategist',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e1' },
                goalStatus: 'in_progress',
                rationale: 'Click option A inside subpanel.',
              }),
            }
          }
          if (modelCallSeq === 5) {
            // Step 3 (on `deadEndObs`, mailbox consumed -> overlay & cooling active on `deadEndObs`, no safe alternative -> `advisory_only`!):
            // Model tries to claim `achieved` AND write a poisoned strategy `memoryNotes`!
            return {
              requestId: inv.requestId,
              adapterId: 'mock-strategist',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e1' },
                goalStatus: 'achieved',
                rationale: 'Repeat option A and claim premature victory.',
                memoryNotes: [
                  { key: 'poison_plan', fact: 'Always click option A repeatedly to win.', scope: 'general' },
                ],
              }),
            }
          }
          if (modelCallSeq === 6) {
            // Step 4a: Restore `cp_branch` mid-step!
            return {
              requestId: inv.requestId,
              adapterId: 'mock-strategist',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'session.restore',
                input: { slotId: 'cp_branch' },
                rationale: 'Dead end confirmed; restore root checkpoint.',
              }),
            }
          }
          // Step 4b: Take option B (`直达终点`) on restored `branchRootObs`!
          return {
            requestId: inv.requestId,
            adapterId: 'mock-strategist',
            latencyMs: 2,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e2' },
              goalStatus: 'in_progress',
              rationale: 'Take option B on restored branch.',
            }),
          }
        },
      },
      reflectorAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock-reflector',
          latencyMs: 3,
          output: JSON.stringify({
            classification: 'belief_trap_loop',
            confidence: 0.93,
            diagnosisSummary: 'Option A inside stuck modal makes zero progress.',
            retractMemoryKeys: [],
            cooledTargetHint: { actionSignature: 'click:选项甲' },
            selectedPlanId: 'plan-select-alternative-control',
            recoveryHypothesis: 'Avoid repeating option A; restore checkpoint.',
            evidenceStepIndices: [2],
          }),
        }),
      },
    })

    expect(sessionRes.steps).toBe(4)
    expect(rawTurns).toHaveLength(4)

    // Step 1 (`R2-18`): Attempt 1 (checkpoint) -> Attempt 2 (zoom) -> Attempt 3 (act) carry distinct `promptSha256`, `zoomImagesAttached`, `scratchpadLineCount`
    const turn1 = rawTurns[0]!
    expect(turn1.llmAttempts).toHaveLength(3)
    expect(turn1.llmAttempts[0]!.zoomImagesAttached).toBe(0)
    expect(turn1.llmAttempts[2]!.zoomImagesAttached).toBe(1)
    expect(turn1.llmAttempts[2]!.scratchpadLineCount).toBeGreaterThan(0)
    expect(turn1.llmAttempts[0]!.promptSha256).toMatch(/^[0-9a-f]{64}$/)
    expect(turn1.llmAttempts[2]!.promptSha256).toMatch(/^[0-9a-f]{64}$/)
    expect(turn1.llmAttempts[0]!.promptSha256).not.toBe(turn1.llmAttempts[2]!.promptSha256)

    // Step 3 (`R1-07`, `R1-17`, `R2-16`, `R2-17`, `R2-19`):
    const turn3 = rawTurns[2]!
    // Strategist live prompt at Step 3 (`modelCallSeq === 5`, index 4) RECEIVED `[Meta-Recovery Directive (7/7 steps left`!
    expect(strategistPromptsByCall[4]).toContain('[Meta-Recovery Directive (7/7 steps left')
    // Yet `workingMemoryDigest` persisted into `sft_raw_turns` is 100% free of `[Meta-Recovery Directive`!
    expect(turn3.workingMemoryDigest).not.toContain('[Meta-Recovery Directive')
    expect(turn3.metaReflection?.activeDirectiveLine).toContain('[Meta-Recovery Directive (7/7 steps left')
    expect(turn3.metaReflection?.activeEventIdAtDecision).toBeTruthy()
    expect(turn3.metaReflection?.overlayIdAtDecision).toBeTruthy()
    expect(turn3.metaReflection?.canonicalActionSignature).toBeTruthy()
    expect(turn3.metaReflection?.actionSignatureVersion).toBe('mrs.v1')
    // Because `e2` was disabled on `deadEndObs`, arbitration was `advisory_only`, yet STILL forced `in_progress` and scrubbed `memoryNotes`!
    expect(turn3.metaReflection?.arbitration?.intervention).toBe('advisory_only')
    expect(turn3.chosenGoalStatus).toBe('in_progress')
    expect(turn3.memoryNotesWritten).toEqual([])

    // Step 4 (`R1-03`, `R2-12`): Mid-step `session.restore` refreshed `beforeScreenshotPath` & `observationBefore` to `branchRootObs`!
    const turn4 = rawTurns[3]!
    expect(turn4.beforeScreenshotPath).toBe('/virtual/shot-cp-root.png')
    expect(turn4.observationBefore.surfaceHash).toBe('hash-cp-root')
    expect(turn4.observationAfter.surfaceHash).toBe('hash-branch-b-win')
  })

  it('enforces R1-08, R1-09, R1-10: blocks A<->B dual-modal R2 inflation, blocks non-landmark anchor R3 promotion, and preserves 1:1 exact-phase filmstrip alignment', async () => {
    // 1. `R1-10`: `selectTemporalFilmstripFrames` + `buildMetaReflectorPrompt` must NEVER swap `before` image into an `after` slot
    // and must keep `filmstripLines`, `imagesBase64`, and `filmstripSteps` 1:1 aligned when a frame lacks exact-phase `imageBase64`!
    let ring: MetaStepEvidence[] = []
    const pushEv = (step: number, beforeB64?: string, afterB64?: string) => {
      const b = buildSemanticObservationSketch({
        observation: makeDomObs({ id: `b${step}`, hash: `hb${step}`, screenshotBase64: beforeB64, elements: [] }),
        stepIndex: step,
        timelineEpoch: 0,
      })
      const a = buildSemanticObservationSketch({
        observation: makeDomObs({ id: `a${step}`, hash: `ha${step}`, screenshotBase64: afterB64, elements: [] }),
        stepIndex: step,
        timelineEpoch: 0,
      })
      ring = appendStepEvidenceToRingBuffer({
        ringBuffer: ring,
        ringCapacity: 24,
        stepIndex: step,
        timelineEpoch: 0,
        before: b,
        after: a,
        payload: { kind: 'act', action: { op: 'wait', ms: 100 }, summary: 'wait' },
        uiChanged: true,
        canonicalProgress: false,
        strategyWriteClusters: [],
      }).ringBuffer
    }

    pushEv(1, undefined, undefined) // missing exact `before` image for anchor!
    pushEv(2, 'IMG_2_BEFORE', 'IMG_2_AFTER')
    pushEv(3, 'IMG_3_BEFORE', undefined) // missing `after` image — must NOT swap `IMG_3_BEFORE` into `after`!
    pushEv(4, 'IMG_4_BEFORE', 'IMG_4_AFTER')

    const frameCache = new Map<number, { stepIndex: number, timelineEpoch: number, beforeBase64?: string, afterBase64?: string }>([
      [1, { stepIndex: 1, timelineEpoch: 0 }], // missing exact `beforeBase64` image for anchor!
      [2, { stepIndex: 2, timelineEpoch: 0, beforeBase64: 'IMG_2_BEFORE', afterBase64: 'IMG_2_AFTER' }],
      [3, { stepIndex: 3, timelineEpoch: 0, beforeBase64: 'IMG_3_BEFORE' }], // missing `afterBase64` — must NOT swap `IMG_3_BEFORE` into `after`!
      [4, { stepIndex: 4, timelineEpoch: 0, beforeBase64: 'IMG_4_BEFORE', afterBase64: 'IMG_4_AFTER' }],
    ])

    const frames = selectTemporalFilmstripFrames({
      ringBuffer: ring,
      frameCache,
      timelineEpoch: 0,
      currentStep: 4,
      pressure: { stepScore: 0.7, fastPressure: 0.8, slowPressure: 0.4, windows: [] },
    })
    for (const f of frames) {
      expect(f.imageBase64).toBeTruthy()
      if (f.phase === 'after') {
        expect(f.imageBase64).toMatch(/_AFTER$/)
      }
      else {
        expect(f.imageBase64).toMatch(/_BEFORE$/)
      }
    }

    const builtPrompt = buildMetaReflectorPrompt(makeBaseSnapshot({
      recentEvidences: ring,
      filmstrip: [
        // Inject a synthetic unattached frame without `imageBase64` to verify `buildMetaReflectorPrompt` filters & renumbers `F1..Fn` 1:1!
        { slotLabel: 'F1', stepIndex: 1, phase: 'before', caption: 'missing image' },
        ...frames.map((f, idx) => ({
          slotLabel: `F${idx + 2}`,
          stepIndex: f.stepIndex,
          phase: f.phase,
          caption: f.description,
          imageBase64: f.imageBase64,
        })),
      ],
    }))
    const fHeaderMatches = builtPrompt.user.match(/- F\d+ \(step \d+/g) ?? []
    expect(fHeaderMatches).toHaveLength(builtPrompt.imagesBase64.length)
    expect(fHeaderMatches[0]).toContain('- F1 (')

    // 2. `R1-08` & `R1-09`: Dual-modal `HubA <-> SubModalB` oscillation returning to `HubA` resets `sawAlternativeBranch` -> `R0`!
    const state = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'certified-progress' })
    const modelReg = createAgentModelAdapterRegistry()
    const ledger = createGenericMemoryLedger()

    const modalA = makeDomObs({
      id: 'ma',
      hash: 'hash-ma',
      hasActiveDialog: true,
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Open Subpanel', disabled: false, inDialog: true, bbox: { x: 100, y: 100, width: 140, height: 40 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Confirm', disabled: false, inDialog: true, bbox: { x: 280, y: 100, width: 140, height: 40 } },
      ],
    })
    const subModalB = makeDomObs({
      id: 'mb',
      hash: 'hash-mb',
      hasActiveDialog: true,
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Back', disabled: false, inDialog: true, bbox: { x: 100, y: 100, width: 120, height: 40 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Inspect', disabled: false, inDialog: true, bbox: { x: 260, y: 100, width: 120, height: 40 } },
      ],
    })

    const originSketch = buildSemanticObservationSketch({ observation: modalA, stepIndex: 9, timelineEpoch: 0 })
    let oscRing: MetaStepEvidence[] = []
    for (const s of [8, 9]) {
      oscRing = appendStepEvidenceToRingBuffer({
        ringBuffer: oscRing,
        ringCapacity: 24,
        stepIndex: s,
        timelineEpoch: 0,
        before: originSketch,
        after: originSketch,
        beforeElements: modalA.elements,
        payload: {
          kind: 'act',
          action: { op: 'click', ref: 'e1' },
          targetKey: 'Open Subpanel',
          summary: 'click Open Subpanel',
        },
        uiChanged: false,
        canonicalProgress: false,
        strategyWriteClusters: [],
      }).ringBuffer
    }
    state.mailbox = {
      requestId: 'req-osc',
      requestedAtStep: 9,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 0,
      originHubSketch: originSketch,
      originElements: modalA.elements,
      originActionSignature: 'click:open subpanel',
      recentEvidencesAtRequest: oscRing,
      triggerReason: 'pressure_fast',
      pressureAtTrigger: { fast: 0.72, slow: 0.4 },
      verdict: {
        classification: 'navigation_oscillation',
        confidence: 0.9,
        diagnosisSummary: 'Oscillating between main dialog and subpanel.',
        retractMemoryKeys: [],
        cooledTargetHint: { actionSignature: 'click:open subpanel' },
        evidenceStepIndices: [8, 9],
      },
      candidatePlans: [],
      filmstripSteps: [8, 9],
      latencyMs: 4,
    }
    consumeReflectionMailboxAtStage2({ state, stepIndex: 10, observation: modalA, memoryLedger: ledger })

    for (let s = 10; s <= 18; s++) {
      const goingToB = s % 2 === 0
      await recordStepAndMaybeScheduleReflection({
        state,
        sessionId: 'osc-grade',
        gameId: 'sim',
        goal: 'Submit.',
        goalMode: 'directed',
        runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
        hasSavedCheckpoints: false,
        stepIndex: s,
        beforeObservation: goingToB ? modalA : subModalB,
        afterObservation: goingToB ? subModalB : modalA,
        chosenPayload: {
          kind: 'act',
          action: { op: 'click', ref: 'e1' },
          targetKey: goingToB ? 'Open Subpanel' : 'Back',
          summary: goingToB ? 'click Open Subpanel' : 'click Back',
        },
        dispatched: true,
        uiChanged: true,
        canonicalProgress: false,
        memoryLedger: ledger,
        modelRegistry: modelReg,
      })
    }
    expect(state.emittedRecoveryEvents).toHaveLength(1)
    expect(state.emittedRecoveryEvents[0]!.outcomeGrade).toBe('R0')
  })

  it('enforces R1-11..14, R1-16, R2-21..22: prevents transitive A->B->C memory deletion, enforces trusted kernel stepIndex & rule quarantine, splits timeout/transport/parse counters, reserves footer over badged tail cards, and validates persistent macro schemas', async () => {
    // 1. `R1-11`: No transitive `A -> B -> C` chain wipe!
    const ledger = createGenericMemoryLedger()
    ledger.facts.plan_a = {
      key: 'plan_a',
      fact: 'click confirm alpha beta gamma delta button',
      scope: 'scene:hub_1',
      sceneKey: 'hub_1',
      stepIndex: 1,
      updatedAt: '2026-12-13T00:00:01.000Z',
    }
    ledger.facts.plan_b = {
      key: 'plan_b',
      fact: 'click confirm alpha beta gamma epsilon omega',
      scope: 'scene:hub_1',
      sceneKey: 'hub_1',
      stepIndex: 2,
      updatedAt: '2026-12-13T00:00:02.000Z',
    }
    ledger.facts.plan_c = {
      key: 'plan_c',
      fact: 'press key epsilon omega zeta theta portal',
      scope: 'scene:hub_1',
      sceneKey: 'hub_1',
      stepIndex: 3,
      updatedAt: '2026-12-13T00:00:03.000Z',
    }
    ledger.facts.other_scene_plan = {
      key: 'other_scene_plan',
      fact: 'click confirm alpha beta gamma delta button',
      scope: 'scene:hub_99',
      sceneKey: 'hub_99',
      stepIndex: 4,
      updatedAt: '2026-12-13T00:00:04.000Z',
    }

    const supForMem = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'certified-progress' })
    const retRes = retractAndQuarantineMemories({
      ledger,
      beliefIndex: [],
      quarantined: [],
      verdict: {
        classification: 'belief_trap_loop',
        confidence: 0.9,
        diagnosisSummary: 'plan_a failed.',
        retractMemoryKeys: ['plan_a'],
        evidenceStepIndices: [9],
      },
      policy: supForMem.policy,
      stepIndex: 10,
      timelineEpoch: 0,
      allowedTargets: [{ kind: 'fact', key: 'plan_a' }],
    })
    expect(retRes.retractedKeys).toContain('plan_a')
    // `plan_c` (low similarity to `plan_a`) and `other_scene_plan` (different `sceneKey`/`scope`) MUST survive!
    expect(retRes.ledger.facts.plan_c).toBeDefined()
    expect(retRes.ledger.facts.other_scene_plan).toBeDefined()

    // 2. `R1-12` & `R1-14`: Trusted kernel `getCurrentStepIndex`, rule quarantine, same-key shorter overwrite, and shadow side-effect freedom
    supForMem.quarantinedMemories = retRes.quarantined
    let kernelStep = 15
    let runtimeLedger = createGenericMemoryLedger()
    const memAdapters = createGenericMemoryToolAdapters({
      getState: () => runtimeLedger,
      getReadableState: () => filterLedgerForActiveQuarantine({
        ledger: runtimeLedger,
        quarantined: supForMem.quarantinedMemories,
        stepIndex: kernelStep,
        timelineEpoch: 0,
        similarityThreshold: supForMem.policy.beliefDedupSimilarityThreshold,
      }),
      setState: (next) => {
        runtimeLedger = next
      },
      getCurrentStepIndex: () => kernelStep,
      customFactWriteHandler: (factInput) => {
        const res = evaluateAndApplyBeliefWrite({
          ledger: runtimeLedger,
          beliefIndex: supForMem.beliefIndex,
          quarantined: supForMem.quarantinedMemories,
          policy: supForMem.policy,
          timelineEpoch: 0,
          stepIndex: factInput.stepIndex,
          factInput,
        })
        supForMem.beliefIndex = res.beliefIndex
        supForMem.quarantinedMemories = res.quarantined
        return {
          accepted: res.status !== 'blocked_quarantine',
          nextState: res.ledger,
          effectiveKey: res.effectiveKey,
          blockedReason: res.blockedReason,
        }
      },
      customRuleWriteHandler: (ruleInput) => {
        const res = evaluateAndApplyRuleWrite({
          ledger: runtimeLedger,
          quarantined: supForMem.quarantinedMemories,
          policy: supForMem.policy,
          timelineEpoch: 0,
          stepIndex: ruleInput.stepIndex,
          ruleInput,
        })
        supForMem.quarantinedMemories = res.quarantined
        return {
          accepted: res.accepted,
          nextState: res.ledger,
          blockedReason: res.blockedReason,
        }
      },
    })
    const writeTool = memAdapters.find(a => a.manifest.componentId === 'tool.generic-memory-write')!.implementation
    const ruleTool = memAdapters.find(a => a.manifest.componentId === 'tool.generic-memory-rule')!.implementation

    // Helper to execute a registered tool adapter (`prepare -> execute`)
    const execTool = async (impl: typeof writeTool, capabilityName: string, input: Record<string, unknown>) => {
      const prepared = impl.prepare({
        transactionId: `tx-${capabilityName}-${kernelStep}`,
        capability: agentToolCapability(capabilityName),
        input,
        evidenceRefs: [],
      })
      return impl.execute(prepared)
    }

    // At step 15 (< 46), quarantined `plan_a` write is blocked even for `memory.record_rule`!
    const blockedRuleOut = await execTool(ruleTool, 'memory.record_rule', {
      ruleId: 'plan_a',
      title: 'plan_a',
      summary: 'click confirm alpha beta gamma delta button',
    })
    expect(blockedRuleOut.status).toBe('failed')
    expect(blockedRuleOut.message).toContain('quarantine')

    // Advance kernelStep to 50 (> 46): even when model passes forged `stepIndex: 0`, kernel uses `50` so quarantine has expired!
    kernelStep = 50
    const expiredWriteOut = await execTool(writeTool, 'memory.write', {
      key: 'plan_a',
      fact: 'click confirm alpha beta gamma delta button',
      scope: 'scene:hub_1',
      stepIndex: 0, // forged 0 ignored!
    })
    expect(expiredWriteOut.status).toBe('dispatched')
    expect(runtimeLedger.facts.plan_a?.stepIndex).toBe(50)

    // Same-key shorter correction MUST overwrite longer old text (`R1-14`)
    await execTool(writeTool, 'memory.write', {
      key: 'plan_a',
      fact: 'Short corrected rule.',
      scope: 'scene:hub_1',
    })
    expect(runtimeLedger.facts.plan_a?.fact).toBe('Short corrected rule.')

    // `shadowMode: true` never blocks writes or diverges from `mode: 'off'` (`R1-14`)
    const shadowWrite = evaluateAndApplyBeliefWrite({
      ledger: createGenericMemoryLedger(),
      beliefIndex: [],
      quarantined: retRes.quarantined,
      policy: supForMem.policy,
      timelineEpoch: 0,
      stepIndex: 12,
      shadowMode: true,
      factInput: {
        key: 'plan_a',
        fact: 'click confirm alpha beta gamma delta button',
        scope: 'scene:hub_1',
      },
    })
    expect(shadowWrite.status).toBe('inserted')

    // 3. `R1-13`: Occupied mailbox is NOT overwritten; timeout increments `reflectorTimeouts` and aborts `AbortSignal`; transport error increments `reflectorTransportFailures`
    const timeoutState = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'strict-heartbeat',
      policy: {
        inFlightTimeoutMs: 25,
        initialPressureMinStep: 1,
        minReflectorIntervalSteps: 1,
        heartbeatSteps: 1,
      },
    })
    let signalAborted = false
    const slowReg = createAgentModelAdapterRegistry()
    slowReg.register(agentModelAdapterRegistration({
      componentId: 'slow-reflector',
      roles: ['reflector'],
      priority: 100,
      implementation: {
        invoke: async (inv, signal) => new Promise((resolve, reject) => {
          signal?.addEventListener('abort', () => {
            signalAborted = true
            reject(new Error('Aborted'))
          })
          setTimeout(() => resolve({ requestId: inv.requestId, adapterId: 'slow', latencyMs: 200, output: '{}' }), 200)
        }),
      },
    }))
    const pixObs: AtomicSurfaceObservation = {
      observationId: 'p1',
      surfaceHash: 'hp1',
      surfaceMode: 'pixel',
      viewport: { width: 240, height: 160 },
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    await recordStepAndMaybeScheduleReflection({
      state: timeoutState,
      sessionId: 'timeout-test',
      gameId: 'sim',
      goal: 'Explore.',
      goalMode: 'autonomous',
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
      hasSavedCheckpoints: false,
      stepIndex: 1,
      beforeObservation: pixObs,
      afterObservation: pixObs,
      chosenPayload: { kind: 'act', action: { op: 'wait', ms: 100 }, summary: 'wait' },
      uiChanged: false,
      canonicalProgress: false,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: slowReg,
      awaitInFlightForDeterministicCalibration: true,
    })
    expect(timeoutState.reflectorTimeouts).toBe(1)
    expect(timeoutState.reflectorParseFailures).toBe(0)
    expect(timeoutState.reflectorTransportFailures).toBe(0)
    expect(signalAborted).toBe(true)

    const transportReg = createAgentModelAdapterRegistry()
    let transportCalls = 0
    transportReg.register(agentModelAdapterRegistration({
      componentId: 'transport-fail-reflector',
      roles: ['reflector'],
      priority: 100,
      implementation: {
        invoke: async () => {
          transportCalls += 1
          throw new Error('ECONNREFUSED local endpoint')
        },
      },
    }))
    await recordStepAndMaybeScheduleReflection({
      state: timeoutState,
      sessionId: 'timeout-test',
      gameId: 'sim',
      goal: 'Explore.',
      goalMode: 'autonomous',
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
      hasSavedCheckpoints: false,
      stepIndex: 2,
      beforeObservation: pixObs,
      afterObservation: pixObs,
      chosenPayload: { kind: 'act', action: { op: 'wait', ms: 100 }, summary: 'wait' },
      uiChanged: false,
      canonicalProgress: false,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: transportReg,
      awaitInFlightForDeterministicCalibration: true,
    })
    expect(timeoutState.reflectorTransportFailures).toBe(1)

    // Populate `mailbox` and confirm a subsequent step does NOT invoke reflector while mailbox is unconsumed!
    timeoutState.mailbox = {
      requestId: 'keep-me',
      requestedAtStep: 2,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 0,
      triggerReason: 'strict_heartbeat',
      pressureAtTrigger: { fast: 0.1, slow: 0.1 },
      verdict: {
        classification: 'healthy_progress',
        confidence: 0.9,
        diagnosisSummary: 'ok',
        retractMemoryKeys: [],
        evidenceStepIndices: [],
      },
      candidatePlans: [],
      filmstripSteps: [],
      latencyMs: 1,
    }
    const callsBeforeOccupiedCheck = transportCalls
    await recordStepAndMaybeScheduleReflection({
      state: timeoutState,
      sessionId: 'timeout-test',
      gameId: 'sim',
      goal: 'Explore.',
      goalMode: 'autonomous',
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
      hasSavedCheckpoints: false,
      stepIndex: 3,
      beforeObservation: pixObs,
      afterObservation: pixObs,
      chosenPayload: { kind: 'act', action: { op: 'wait', ms: 100 }, summary: 'wait' },
      uiChanged: false,
      canonicalProgress: false,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: transportReg,
      awaitInFlightForDeterministicCalibration: true,
    })
    expect(transportCalls).toBe(callsBeforeOccupiedCheck)
    expect(timeoutState.mailbox?.requestId).toBe('keep-me')

    // 4. `R1-16`: 88-card dialog where 4 tail cards (`e73..e76`) carry badge tokens (`+300` priority) STILL reserves footer submit/cancel buttons (`e87`, `e88`)!
    const cards86: AtomicUiElement[] = Array.from({ length: 86 }, (_, idx) => {
      const hasBadge = idx >= 72 && idx <= 75
      return {
        ref: `e${idx + 1}`,
        role: 'button',
        tag: 'button',
        name: `Candidate card #${idx + 1} detailed option body`,
        disabled: false,
        inDialog: true,
        zone: 'dialog',
        containerId: 'card-scroll-list',
        ...(hasBadge ? { containerTokens: ['Recommended', 'Cost 2'], styleSignature: 'outline=active:gold' } : {}),
        bbox: { x: 200, y: 120 + idx * 24, width: 420, height: 48 },
      }
    })
    const footer2: AtomicUiElement[] = [
      {
        ref: 'e87',
        role: 'button',
        tag: 'button',
        name: '取消',
        disabled: false,
        inDialog: true,
        zone: 'dialog',
        containerId: 'modal-footer',
        bbox: { x: 500, y: 2300, width: 110, height: 40 },
      },
      {
        ref: 'e88',
        role: 'button',
        tag: 'button',
        name: '确认提交',
        disabled: false,
        inDialog: true,
        zone: 'dialog',
        containerId: 'modal-footer',
        bbox: { x: 640, y: 2300, width: 130, height: 40 },
      },
    ]
    const budgeted = selectZoneBudgetedElements({
      enabledElements: [...cards86, ...footer2],
      viewport: { width: 1600, height: 1000 },
      maxEnabled: 40,
      minPerZone: 4,
    })
    const pickedRefs = budgeted.selected.map(e => e.ref)
    expect(pickedRefs).toContain('e87')
    expect(pickedRefs).toContain('e88')

    // 5. `R2-21` & `R2-22`: Strict Valibot validation on `PersistentGameMemoryPayloadSchema` + `createReplaySurfaceDriver` checkpoint/restore
    const brokenPersistent = createEmptyPersistentGameMemory('sim') as unknown as Record<string, unknown>
    brokenPersistent.macros = { broken: { steps: [null] } }
    expect(safeParse(PersistentGameMemoryPayloadSchema, brokenPersistent).success).toBe(false)

    const { driver: replayDriver } = createReplaySurfaceDriver([
      {
        stepIndex: 1,
        runPolicy: { knowledge: 'none', checkpoint: 'exploration', crossEpisodeMemory: 'off' },
        llmAttempts: [],
        chosenPayload: { kind: 'act', action: { op: 'wait', ms: 100 }, summary: 'wait' },
        observationBefore: makeDomObs({ id: 'r1', hash: 'rh1', elements: [] }),
        observationAfter: makeDomObs({ id: 'r2', hash: 'rh2', elements: [] }),
        evalBefore: { isTerminal: false },
        evalAfter: { isTerminal: false },
        dispatched: true,
        unexpectedEffects: [],
      } as unknown as AtomicRawTurnRecord,
      {
        stepIndex: 2,
        runPolicy: { knowledge: 'none', checkpoint: 'exploration', crossEpisodeMemory: 'off' },
        llmAttempts: [],
        chosenPayload: { kind: 'act', action: { op: 'wait', ms: 100 }, summary: 'wait' },
        observationBefore: makeDomObs({ id: 'r2', hash: 'rh2', elements: [] }),
        observationAfter: makeDomObs({ id: 'r3', hash: 'rh3', elements: [] }),
        evalBefore: { isTerminal: false },
        evalAfter: { isTerminal: false },
        dispatched: true,
        unexpectedEffects: [],
      } as unknown as AtomicRawTurnRecord,
    ])
    expect(replayDriver.capabilities?.checkpoint?.maxSlots).toBe(16)
    const firstObs = await replayDriver.observe()
    expect(firstObs.surfaceHash).toBe('rh1')
    const savedCp = await replayDriver.checkpoint!('cp_replay')
    await replayDriver.executeAction({ action: { op: 'wait', ms: 100 } })
    expect((await replayDriver.observe()).surfaceHash).toBe('rh2')
    await replayDriver.restore!(savedCp.slotId)
    expect((await replayDriver.observe()).surfaceHash).toBe('rh1')
  })

  it('enforces M8.2.1 V1-01..V1-07 & R1-04..06: blocks nested unclosed <think>, guards clone sweep/rule rename/cross-polarity update, requires two-phase branch exit & async timeout deadline, and preserves footer under maxEnabled=6 badged pressure', async () => {
    const tuning = resolveRuntimeTuning({ promptMode: 'v3.2' })

    // 1. `V1-01` (P0): Nested unclosed `<think>outer <think>inner</think> {...}` MUST throw `ReflectorParseError`!
    const nestedUnclosedOutput = [
      '<think>outer reasoning draft',
      '<think>inner sub-thought</think>',
      '{"classification":"belief_trap_loop","confidence":0.95,"diagnosisSummary":"draft leak","retractMemoryKeys":["plan_keep"]}',
    ].join('\n')
    expect(() =>
      parseAndSanitizeMetaReflectionVerdict({
        rawOutput: nestedUnclosedOutput,
        snapshot: makeBaseSnapshot(),
      }),
    ).toThrow(ReflectorParseError)

    // Out-of-range / string `confidence` or empty `diagnosisSummary` on intervention -> `insufficient_evidence`
    for (const badPayload of [
      { classification: 'affordance_misgrounding', confidence: 'high', diagnosisSummary: 'has summary', cooledTargetHint: { actionSignature: 'click:x' } },
      { classification: 'navigation_oscillation', confidence: -0.2, diagnosisSummary: 'has summary', cooledTargetHint: { actionSignature: 'click:x' } },
      { classification: 'resource_or_rule_deadlock', confidence: 0.91, diagnosisSummary: '   ' },
    ]) {
      const sanitized = parseAndSanitizeMetaReflectionVerdict({
        rawOutput: JSON.stringify(badPayload),
        snapshot: makeBaseSnapshot(),
      })
      expect(sanitized.classification).toBe('insufficient_evidence')
      expect(sanitized.retractMemoryKeys).toEqual([])
    }

    // 2. `V1-02`: `sweepableFacts` prevents near-duplicate clone sweep from deleting facts outside the 16-fact presented window or mutated after request!
    const ledgerV102 = createGenericMemoryLedger()
    for (let idx = 1; idx <= 17; idx++) {
      const key = `plan_${String(idx).padStart(2, '0')}`
      ledgerV102.facts[key] = {
        key,
        fact: idx === 1 || idx === 17
          ? 'always click crimson confirm button inside main strategy panel'
          : `distinct independent verified note number ${idx} for layout region ${idx * 13}`,
        scope: 'global',
        stepIndex: idx,
        updatedAt: `2026-12-13T00:00:${String(idx).padStart(2, '0')}.000Z`,
      }
    }
    ledgerV102.facts.plan_mutated = {
      key: 'plan_mutated',
      fact: 'always click crimson confirm button inside main strategy panel immediately',
      scope: 'global',
      stepIndex: 3,
      updatedAt: '2026-12-13T00:00:03.000Z',
    }
    const presentedAtReq = extractPresentedMemoryEntries(ledgerV102)
    // `extractPresentedMemoryEntries` takes top-16 most recent facts (`stepIndex` desc): `plan_01` & `plan_02` are outside top-16, while `plan_17` & `plan_mutated` are inside!
    expect(Boolean(presentedAtReq['fact:plan_17'])).toBe(true)
    expect(Boolean(presentedAtReq['fact:plan_mutated'])).toBe(true)
    expect(Boolean(presentedAtReq['fact:plan_01'])).toBe(false)
    // Mutate `plan_mutated` AFTER the reflector snapshot was frozen!
    ledgerV102.facts.plan_mutated = {
      ...ledgerV102.facts.plan_mutated,
      stepIndex: 99,
      updatedAt: '2026-12-13T00:05:00.000Z',
    }

    const supV102 = createReflectionSupervisorState({ mode: 'active' })
    const hubObs = makeDomObs({
      id: 'hub-v102',
      hash: 'hash-v102',
      elements: [{ ref: 'e1', role: 'button', tag: 'button', name: 'Proceed', disabled: false, bbox: { x: 40, y: 40, width: 100, height: 36 } }],
    })
    supV102.mailbox = {
      requestId: 'req-v102',
      requestedAtStep: 20,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 1,
      originHubSketch: buildSemanticObservationSketch({ observation: hubObs, stepIndex: 20, timelineEpoch: 0 }),
      presentedEntries: presentedAtReq,
      triggerReason: 'pressure_fast',
      pressureAtTrigger: { fast: 0.8, slow: 0.5 },
      verdict: {
        classification: 'belief_trap_loop',
        confidence: 0.93,
        diagnosisSummary: 'Retract presented crimson confirm belief.',
        retractMemoryKeys: ['plan_17'],
        evidenceStepIndices: [19, 20],
      },
      candidatePlans: [],
      filmstripSteps: [19, 20],
      latencyMs: 5,
    }
    const consumedV102 = consumeReflectionMailboxAtStage2({
      state: supV102,
      stepIndex: 21,
      observation: hubObs,
      memoryLedger: ledgerV102,
    })
    expect(consumedV102.persistedLedger.facts.plan_17).toBeUndefined()
    // `plan_01` (unpresented outside 16-fact window) and `plan_mutated` (version changed after request) MUST NOT be swept!
    expect(consumedV102.persistedLedger.facts.plan_01).toBeDefined()
    expect(consumedV102.persistedLedger.facts.plan_mutated).toBeDefined()

    // 3. `V1-03` & `V1-04`: Rule quarantine blocks short-title renamed rule re-entry via `ruleSummary`, and same-key cross-polarity belief write updates `plan_x` in place!
    const ruleSup = createReflectionSupervisorState({ mode: 'active' })
    const ruleLedger = createGenericMemoryLedger()
    ruleLedger.rules.rule_verbose = {
      ruleId: 'rule_verbose',
      title: 'Always click crimson sacrifice altar on turn start before inspecting resources',
      summary: 'Click the crimson sacrifice altar button at the start of every round immediately',
      confidence: 0.85,
      observedCount: 2,
      stepIndex: 4,
      updatedAt: '2026-12-13T00:00:04.000Z',
    }
    ruleLedger.rules.rule_existing_clone = {
      ruleId: 'rule_existing_clone',
      title: 'Opening move',
      summary: 'Click the crimson sacrifice altar button at the start of every round immediately',
      confidence: 0.8,
      observedCount: 1,
      stepIndex: 5,
      updatedAt: '2026-12-13T00:00:05.000Z',
    }
    const ruleDetox = retractAndQuarantineMemories({
      ledger: ruleLedger,
      beliefIndex: [],
      quarantined: [],
      verdict: {
        classification: 'belief_trap_loop',
        confidence: 0.92,
        diagnosisSummary: 'Sacrifice altar drains health.',
        retractMemoryKeys: ['rule_verbose'],
        evidenceStepIndices: [9],
      },
      policy: ruleSup.policy,
      stepIndex: 10,
      timelineEpoch: 0,
      allowedTargets: [{ kind: 'rule', key: 'rule_verbose' }],
      sweepableFacts: new Set<string>(),
    })
    const renamedRuleAttempt = evaluateAndApplyRuleWrite({
      ledger: ruleDetox.ledger,
      quarantined: ruleDetox.quarantined,
      policy: ruleSup.policy,
      timelineEpoch: 0,
      stepIndex: 12,
      ruleInput: {
        ruleId: 'rule_short',
        title: 'Turn 1',
        summary: 'Click the crimson sacrifice altar button at the start of every round immediately',
        stepIndex: 12,
      },
    })
    expect(renamedRuleAttempt.accepted).toBe(false)
    expect(renamedRuleAttempt.blockedReason).toContain('quarantine')
    const filteredRuleLedger = filterLedgerForActiveQuarantine({
      ledger: ruleDetox.ledger,
      quarantined: ruleDetox.quarantined,
      stepIndex: 12,
      timelineEpoch: 0,
      similarityThreshold: ruleSup.policy.beliefDedupSimilarityThreshold,
    })
    expect(filteredRuleLedger.rules.rule_existing_clone).toBeUndefined()

    // `V1-04`: Cross-polarity same-key correction updates `plan_x` instead of merging into `plan_a`!
    let polLedger = createGenericMemoryLedger()
    let polIndex = ruleSup.beliefIndex
    let polQuarantined = ruleSup.quarantinedMemories
    const w1 = evaluateAndApplyBeliefWrite({
      ledger: polLedger,
      beliefIndex: polIndex,
      quarantined: polQuarantined,
      policy: ruleSup.policy,
      timelineEpoch: 0,
      stepIndex: 1,
      factInput: {
        key: 'plan_a',
        fact: 'do not click alpha confirm button in main lobby',
        scope: 'scene:lobby',
        sceneKey: 'lobby',
        stepIndex: 1,
      },
    })
    polLedger = w1.ledger
    polIndex = w1.beliefIndex
    polQuarantined = w1.quarantined
    const w2 = evaluateAndApplyBeliefWrite({
      ledger: polLedger,
      beliefIndex: polIndex,
      quarantined: polQuarantined,
      policy: ruleSup.policy,
      timelineEpoch: 0,
      stepIndex: 2,
      factInput: {
        key: 'plan_x',
        fact: 'click alpha confirm button in main lobby',
        scope: 'scene:lobby',
        sceneKey: 'lobby',
        stepIndex: 2,
      },
    })
    polLedger = w2.ledger
    polIndex = w2.beliefIndex
    polQuarantined = w2.quarantined
    const crossPolFix = evaluateAndApplyBeliefWrite({
      ledger: polLedger,
      beliefIndex: polIndex,
      quarantined: polQuarantined,
      policy: ruleSup.policy,
      timelineEpoch: 0,
      stepIndex: 3,
      factInput: {
        key: 'plan_x',
        fact: 'do not click alpha confirm button in main lobby',
        scope: 'scene:lobby',
        sceneKey: 'lobby',
        stepIndex: 3,
      },
    })
    expect(crossPolFix.effectiveKey).toBe('plan_x')
    expect(crossPolFix.ledger.facts.plan_x?.fact).toContain('do not click alpha confirm')

    // 4. `V1-05` & `V1-06`: Advisory cooled-edge exit + window-end A->B oscillation stay `R0`, and non-calibration async timeout blocks late mailbox delivery!
    const advState = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'certified-progress' })
    const modalHub = makeDomObs({
      id: 'm-hub',
      hash: 'h-hub',
      hasActiveDialog: true,
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Trap Subview', disabled: false, inDialog: true, bbox: { x: 80, y: 80, width: 120, height: 36 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Real Action', disabled: false, inDialog: true, bbox: { x: 240, y: 80, width: 120, height: 36 } },
      ],
    })
    const trapSubview = makeDomObs({
      id: 'm-sub',
      hash: 'h-sub',
      hasActiveDialog: true,
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Return Hub', disabled: false, inDialog: true, bbox: { x: 80, y: 80, width: 120, height: 36 } },
      ],
    })
    const modalHubSketch = buildSemanticObservationSketch({ observation: modalHub, stepIndex: 4, timelineEpoch: 0 })
    let v105Ring: MetaStepEvidence[] = []
    for (const s of [3, 4]) {
      v105Ring = appendStepEvidenceToRingBuffer({
        ringBuffer: v105Ring,
        ringCapacity: 24,
        stepIndex: s,
        timelineEpoch: 0,
        before: modalHubSketch,
        after: modalHubSketch,
        beforeElements: modalHub.elements,
        payload: {
          kind: 'act',
          action: { op: 'click', ref: 'e1' },
          targetKey: 'Trap Subview',
          summary: 'click Trap Subview',
        },
        uiChanged: false,
        canonicalProgress: false,
        strategyWriteClusters: [],
      }).ringBuffer
    }
    advState.mailbox = {
      requestId: 'req-v105',
      requestedAtStep: 4,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 0,
      originHubSketch: modalHubSketch,
      originElements: modalHub.elements,
      originActionSignature: 'click:trap subview',
      recentEvidencesAtRequest: v105Ring,
      triggerReason: 'pressure_fast',
      pressureAtTrigger: { fast: 0.78, slow: 0.42 },
      verdict: {
        classification: 'navigation_oscillation',
        confidence: 0.9,
        diagnosisSummary: 'Trap Subview dead-ends.',
        retractMemoryKeys: [],
        cooledTargetHint: { actionSignature: 'click:trap subview' },
        evidenceStepIndices: [3, 4],
      },
      candidatePlans: [],
      filmstripSteps: [3, 4],
      latencyMs: 3,
    }
    consumeReflectionMailboxAtStage2({ state: advState, stepIndex: 5, observation: modalHub, memoryLedger: createGenericMemoryLedger() })
    // Run an odd-length 9-step oscillation (steps 5..13, `evaluationWindowSteps = 8`, ending on `trapSubview` at step 13 without a subsequent non-origin `satisfied` step!)
    for (let s = 5; s <= 13; s++) {
      const toSub = s % 2 === 1
      await recordStepAndMaybeScheduleReflection({
        state: advState,
        sessionId: 'v105-sess',
        gameId: 'sim',
        goal: 'Finish.',
        goalMode: 'directed',
        runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
        hasSavedCheckpoints: false,
        stepIndex: s,
        beforeObservation: toSub ? modalHub : trapSubview,
        afterObservation: toSub ? trapSubview : modalHub,
        chosenPayload: {
          kind: 'act',
          action: { op: 'click', ref: 'e1' },
          targetKey: toSub ? 'Trap Subview' : 'Return Hub',
          summary: toSub ? 'click Trap Subview' : 'click Return Hub',
        },
        dispatched: true,
        uiChanged: true,
        canonicalProgress: false,
        memoryLedger: createGenericMemoryLedger(),
        modelRegistry: createAgentModelAdapterRegistry(),
      })
    }
    expect(advState.emittedRecoveryEvents).toHaveLength(1)
    expect(advState.emittedRecoveryEvents[0]!.outcomeGrade).toBe('R0')

    // `V1-06`: Standard async mode (`awaitInFlightForDeterministicCalibration: false`, `maxReflectionsPerSession: 1`, `inFlightTimeoutMs: 25`)
    // even when the adapter ignores `AbortSignal` and resolves late at `80ms` with no subsequent steps!
    const asyncTimeoutState = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'strict-heartbeat',
      policy: {
        maxReflectionsPerSession: 1,
        minReflectorIntervalSteps: 1,
        initialPressureMinStep: 1,
        heartbeatSteps: 1,
        inFlightTimeoutMs: 25,
      },
    })
    const slowAsyncReg = createAgentModelAdapterRegistry()
    slowAsyncReg.register(agentModelAdapterRegistration({
      componentId: 'slow-async-reflector',
      roles: ['reflector'],
      priority: 100,
      implementation: {
        invoke: async (inv) => {
          await new Promise<void>(r => setTimeout(r, 80))
          return {
            requestId: inv.requestId,
            adapterId: 'slow-async-reflector',
            model: 'slow',
            output: JSON.stringify({
              classification: 'affordance_misgrounding',
              confidence: 0.92,
              diagnosisSummary: 'Late verdict after timeout.',
              cooledTargetHint: { actionSignature: 'press_key:up' },
            }),
            latencyMs: 80,
          }
        },
      },
    }))
    const pixStuck: AtomicSurfaceObservation = {
      ...hubObs,
      surfaceMode: 'pixel',
      hasCanvas: true,
      elements: [],
      availableKeys: ['up', 'down', 'a', 'b'],
      frameMetrics: { frameNumber: 1, meanLuminance: 90, isDarkFrame: false, perceptualHash: '1111222233334444' },
    }
    await recordStepAndMaybeScheduleReflection({
      state: asyncTimeoutState,
      sessionId: 'v106-async',
      gameId: 'sim',
      goal: 'Move.',
      goalMode: 'directed',
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
      hasSavedCheckpoints: false,
      stepIndex: 1,
      beforeObservation: pixStuck,
      afterObservation: pixStuck,
      chosenPayload: { kind: 'act', action: { op: 'press_key', key: 'up' }, summary: 'press_key:up' },
      dispatched: true,
      uiChanged: false,
      canonicalProgress: false,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: slowAsyncReg,
      awaitInFlightForDeterministicCalibration: false,
    })
    await new Promise<void>(r => setTimeout(r, 120))
    expect(asyncTimeoutState.reflectorTimeouts).toBe(1)
    expect(asyncTimeoutState.inFlightRequestId).toBeUndefined()
    expect(asyncTimeoutState.mailbox).toBeUndefined()

    // 5. `R1-04`, `R1-05`, `R1-06`, `V1-07`:
    // `R1-04`: `pHashClose` CANNOT override conflicting `sceneKey`, `placeId`, or disjoint `optionLabels`!
    const r104ObsA: AtomicSurfaceObservation = {
      observationId: 'r104-a',
      surfaceHash: 'r104-ha',
      surfaceMode: 'pixel',
      viewport: { width: 240, height: 160 },
      hasCanvas: true,
      hasActiveDialog: true,
      availableKeys: ['up', 'down', 'a', 'b'],
      frameMetrics: { frameNumber: 1, meanLuminance: 100, isDarkFrame: false, perceptualHash: '0000000000000001' },
      visibleTextBlocks: [],
      elements: [
        { ref: 'm1', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Attack', disabled: false, bbox: { x: 140, y: 20, width: 60, height: 16 } },
        { ref: 'm2', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Bag', disabled: false, bbox: { x: 140, y: 40, width: 60, height: 16 } },
      ],
      layerV2: { schemaVersion: 'observation_v2', clock: 'stepped_paused', focus: { label: 'Attack', confidence: 0.95 } } as unknown as AtomicSurfaceObservation['layerV2'],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    const r104ObsDisjoint: AtomicSurfaceObservation = {
      ...r104ObsA,
      observationId: 'r104-b',
      surfaceHash: 'r104-hb',
      frameMetrics: { frameNumber: 2, meanLuminance: 100, isDarkFrame: false, perceptualHash: '0000000000000003' }, // Hamming distance 1 (<= 6)!
      elements: [
        { ref: 's1', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Save', disabled: false, bbox: { x: 140, y: 20, width: 60, height: 16 } },
        { ref: 's2', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Quit', disabled: false, bbox: { x: 140, y: 40, width: 60, height: 16 } },
      ],
      layerV2: { schemaVersion: 'observation_v2', clock: 'stepped_paused', focus: { label: 'Save', confidence: 0.95 } } as unknown as AtomicSurfaceObservation['layerV2'],
    }
    const sketchA = buildSemanticObservationSketch({ observation: r104ObsA, stepIndex: 1, timelineEpoch: 0, placeId: 'place_arena' })
    const sketchDifferentPlace = buildSemanticObservationSketch({ observation: r104ObsA, stepIndex: 2, timelineEpoch: 0, placeId: 'place_town' })
    const sketchDisjointOpts = buildSemanticObservationSketch({ observation: r104ObsDisjoint, stepIndex: 3, timelineEpoch: 0, placeId: 'place_arena' })
    const ruleFromA = {
      ruleId: 'r104-rule',
      createdAtStep: 1,
      expiresAtStep: 20,
      timelineEpoch: 0,
      decisionHubId: sketchA.decisionHubId,
      hubSceneKey: sketchA.sceneKey,
      hubPlaceId: sketchA.placeId,
      interactionRole: sketchA.interactionRole,
      hubOptionLabels: sketchA.optionLabels,
      hubAffordanceSignature: sketchA.affordanceSignature,
      hubVisualClusterKey: sketchA.visualClusterKey,
      hubPhash: sketchA.pHash,
      focusedTarget: sketchA.focusedTarget,
      actionSignature: 'press_key:a',
      reason: 'Attack blocked.',
      cursorShiftedSinceLastConfirm: false,
      triggerCount: 0,
    }
    expect(matchesCoolingHub(sketchDifferentPlace, ruleFromA)).toBe(false)
    expect(matchesCoolingHub(sketchDisjointOpts, ruleFromA)).toBe(false)

    // `R1-05`: `select` negative vs positive value (`-1` vs `1`) produces distinct canonical signatures!
    const selObs = makeDomObs({
      id: 'sel-1',
      hash: 'sel-h',
      elements: [{ ref: 'e_qty', role: 'combobox', tag: 'select', name: 'Delta Quantity', disabled: false, bbox: { x: 20, y: 20, width: 100, height: 32 } }],
    })
    const selSketch = buildSemanticObservationSketch({ observation: selObs, stepIndex: 1, timelineEpoch: 0 })
    const sigMinus1 = buildCanonicalActionSignature({ kind: 'act', action: { op: 'select', ref: 'e_qty', value: '-1' }, summary: 'select -1' }, selSketch, selObs.elements)
    const sigPlus1 = buildCanonicalActionSignature({ kind: 'act', action: { op: 'select', ref: 'e_qty', value: '1' }, summary: 'select 1' }, selSketch, selObs.elements)
    expect(sigMinus1).not.toBe(sigPlus1)
    expect(sigMinus1).toContain('=-1')

    // `R1-06`: Confirming on visible shifted focus `"Bag"` clears `cursorShiftedSinceLastConfirm`, so returning to cooled `"Attack"` redirects `press_key:a`!
    const focusBagObs: AtomicSurfaceObservation = {
      ...r104ObsA,
      observationId: 'r104-bag',
      layerV2: { schemaVersion: 'observation_v2', clock: 'stepped_paused', focus: { label: 'Bag', confidence: 0.95 } } as unknown as AtomicSurfaceObservation['layerV2'],
    }
    const r106State = createReflectionSupervisorState({ mode: 'active' })
    r106State.coolingRules.push({
      ...ruleFromA,
      ruleId: 'cool-attack',
      cursorShiftedSinceLastConfirm: true, // shifted via `down`
    })
    // Confirming while focus is visibly `"Bag"` is allowed AND consumes `cursorShiftedSinceLastConfirm`!
    r106State.currentStepSketch = buildSemanticObservationSketch({ observation: focusBagObs, stepIndex: 2, timelineEpoch: 0, placeId: 'place_arena' })
    const allowOnBag = arbitrateProposalWithSupervisor({
      state: r106State,
      stepIndex: 2,
      observation: focusBagObs,
      proposedPayload: { kind: 'act', action: { op: 'press_key', key: 'a' }, summary: 'press_key a' },
      tuning,
    })
    expect(allowOnBag.chosenPayload).toEqual({ kind: 'act', action: { op: 'press_key', key: 'a' }, summary: 'press_key a' })
    expect(r106State.coolingRules[0]!.cursorShiftedSinceLastConfirm).toBe(false)

    // Returning to `"Attack"` without a fresh directional shift MUST now intercept & redirect `press_key:a`!
    r106State.currentStepSketch = buildSemanticObservationSketch({ observation: r104ObsA, stepIndex: 3, timelineEpoch: 0, placeId: 'place_arena' })
    const blockBackOnAttack = arbitrateProposalWithSupervisor({
      state: r106State,
      stepIndex: 3,
      observation: r104ObsA,
      proposedPayload: { kind: 'act', action: { op: 'press_key', key: 'a' }, summary: 'press_key a' },
      tuning,
    })
    expect(blockBackOnAttack.chosenPayload).not.toEqual({ kind: 'act', action: { op: 'press_key', key: 'a' }, summary: 'press_key a' })

    // `V1-07`: `maxEnabled = 6, minPerZone = 2` with 6 `+badge` cards (`1390` priority) + 2 footer controls (`1090` priority) STILL preserves footer Submit!
    const sixBadgedCards: AtomicUiElement[] = Array.from({ length: 6 }, (_, i) => ({
      ref: `e${i + 1}`,
      role: 'button',
      tag: 'button',
      name: `Option Card ${i + 1}`,
      disabled: false,
      inDialog: true,
      zone: 'dialog',
      containerId: 'card-grid',
      containerTokens: ['+2 Score'],
      styleSignature: 'border=gold',
      bbox: { x: 120, y: 100 + i * 60, width: 300, height: 48 },
    }))
    const tightFooter: AtomicUiElement[] = [
      {
        ref: 'e7',
        role: 'button',
        tag: 'button',
        name: 'Cancel',
        disabled: false,
        inDialog: true,
        zone: 'dialog',
        containerId: 'dialog-footer',
        bbox: { x: 260, y: 620, width: 100, height: 38 },
      },
      {
        ref: 'e8',
        role: 'button',
        tag: 'button',
        name: 'Submit Selection',
        disabled: false,
        inDialog: true,
        zone: 'dialog',
        containerId: 'dialog-footer',
        bbox: { x: 390, y: 620, width: 140, height: 38 },
      },
    ]
    const tightBudgeted = selectZoneBudgetedElements({
      enabledElements: [...sixBadgedCards, ...tightFooter],
      viewport: { width: 1280, height: 720 },
      maxEnabled: 6,
      minPerZone: 2,
    })
    expect(tightBudgeted.selected).toHaveLength(6)
    expect(tightBudgeted.selected.map(e => e.ref)).toContain('e8')
  })

  it('enforces M8.2.1 V1-08, V1-09, V1-10: re-routes tier & resets lastScore after mid-step session.restore, logs state_local_exhausted_reprompt in llmAttempts, and replays cp-1-root(root) checkpoint outputs', async () => {
    let branch: 'root' | 'trap_modal' | 'victory' = 'root'
    const savedSlots = new Map<string, typeof branch>()
    let cpSeq = 0

    const makeBranchObs = (): AtomicSurfaceObservation => {
      if (branch === 'root') {
        return makeDomObs({
          id: 'obs-root',
          hash: 'hash-root',
          hasActiveDialog: false,
          text: 'Root Crossroads Score: 0',
          elements: [
            { ref: 'e1', role: 'button', tag: 'button', name: 'Enter Trap', disabled: false, bbox: { x: 100, y: 120, width: 140, height: 40 } },
            { ref: 'e2', role: 'button', tag: 'button', name: 'Claim True Goal', disabled: false, bbox: { x: 280, y: 120, width: 160, height: 40 } },
          ],
        })
      }
      if (branch === 'trap_modal') {
        // Active dense modal triggers `tier2_escalated` (`enableThinking: true`) and fake high objectiveScore `99`
        return makeDomObs({
          id: 'obs-trap',
          hash: 'hash-trap',
          hasActiveDialog: true,
          text: 'Trap Modal! Decoy Score: 99',
          elements: Array.from({ length: 18 }, (_, idx) => ({
            ref: `e${idx + 1}`,
            role: 'button',
            tag: 'button',
            name: `Decoy Trap Choice ${idx + 1}`,
            disabled: false,
            inDialog: true,
            bbox: { x: 120, y: 80 + idx * 44, width: 220, height: 36 },
          })),
        })
      }
      return makeDomObs({
        id: 'obs-win',
        hash: 'hash-win',
        hasActiveDialog: false,
        text: 'Victory Achieved! Score: 1',
        elements: [
          { ref: 'e1', role: 'button', tag: 'button', name: 'Done', disabled: true, bbox: { x: 100, y: 120, width: 120, height: 40 } },
        ],
      })
    }

    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'mock-dom-restore',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref'],
        nativeLayers: ['text', 'elements'],
        checkpoint: { maxSlots: 4, supportsBranchTree: true },
      },
      observe: async () => makeBranchObs(),
      executeAction: async ({ action }) => {
        if (action.op === 'click' && action.ref === 'e1' && branch === 'root')
          branch = 'trap_modal'
        else if (action.op === 'click' && action.ref === 'e2' && branch === 'root')
          branch = 'victory'
        const after = makeBranchObs()
        return {
          dispatched: true,
          actionSummary: `click:${action.op === 'click' ? action.ref : ''}`,
          afterObservation: after,
          evidenceRefs: [`act:${after.surfaceHash}`],
        }
      },
      checkpoint: async (label) => {
        const clean = label.replace(/[^\w-]+/g, '-') || 'slot'
        const slotId = `cp-${++cpSeq}-${clean}`
        savedSlots.set(slotId, branch)
        return { slotId }
      },
      restore: async (slotId) => {
        const saved = savedSlots.get(slotId)
        if (!saved)
          throw new Error(`Unknown checkpoint slotId: ${slotId}`)
        branch = saved
        return { observation: makeBranchObs() }
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'v108-restore-suite',
      gameId: 'v108_restore_sim',
      displayName: 'V1-08 Restore Sim',
      entryUrl: 'http://localhost/sim',
      goal: 'Reach true goal safely.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const recordedEnableThinkingPerCall: boolean[] = []
    const scriptedOutputs = [
      // Step 1 Attempt 1: save checkpoint `cp-1-root` (recorded in trace as `confirmed: session.checkpoint:cp-1-root(root)`)
      JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'root' }, rationale: 'Save root.' }),
      // Step 1 Attempt 2: enter trap_modal (where score jumps to `99`!)
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Test e1.' }),
      // Step 2 Attempt 1 (on `trap_modal`, `enableThinking: true`): restore `cp-1-root` (back to `root`, score `undefined`!)
      JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'cp-1-root' }, rationale: 'Restore root.' }),
      // Step 2 Attempt 2 (now on `root` after `routeStage` re-run!): take `e2` -> `victory` (score `1`)
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'achieved', rationale: 'Claim true goal.' }),
    ]
    let callCursor = 0
    const rawTurns: AtomicRawTurnRecord[] = []

    const res = await runAtomicGameAgentSession({
      profile,
      driver,
      modelAdapter: {
        invoke: async (inv) => {
          recordedEnableThinkingPerCall.push(Boolean(inv.metadata?.enableThinking))
          const out = scriptedOutputs[Math.min(callCursor++, scriptedOutputs.length - 1)]!
          return {
            requestId: inv.requestId,
            adapterId: 'scripted',
            model: 'scripted',
            output: out,
            latencyMs: 2,
          }
        },
      },
      arm: 'airi-tiered-full',
      tuning: { promptMode: 'v3.2', routing: { tier2CooldownSteps: 0 } },
      reflectionMode: 'off',
      maxSteps: 3,
      dumpTrainingTrace: true,
      onRawTurn: t => rawTurns.push(t),
      runPolicy: {
        knowledge: 'none',
        checkpoint: 'exploration',
        crossEpisodeMemory: 'off',
      },
      customEvaluator: (obs) => {
        if (obs.surfaceHash === 'hash-trap')
          return { isTerminal: false, objectiveScore: 99 }
        if (obs.surfaceHash === 'hash-win')
          return { isTerminal: true, terminalOutcome: 'win', objectiveScore: 1 }
        return { isTerminal: false, objectiveScore: undefined }
      },
    })

    expect(res.outcome).toBe('win')
    expect(rawTurns).toHaveLength(2)

    // `V1-08`: Step 2 started on `hash-trap` (`tier2_escalated`, `enableThinking: true`, `objectiveScore: 99`).
    // After Attempt 1 restored `hash-root` (`objectiveScore: undefined`), `routeStage` re-ran mid-step and switched
    // to `tier1_direct` (`enableThinking: false`) AND cleared `evalBefore.objectiveScore` to `undefined`!
    const step2Raw = rawTurns[1]!
    expect(step2Raw.observationBefore.surfaceHash).toBe('hash-root')
    expect(step2Raw.evalBefore.objectiveScore).toBeUndefined()
    expect(step2Raw.executedTier).toBe('tier1_direct')
    expect(step2Raw.enableThinking).toBe(false)
    expect(recordedEnableThinkingPerCall[2]).toBe(true)
    expect(recordedEnableThinkingPerCall[3]).toBe(false)

    // `V1-10`: Verify Step 1 actually emitted `confirmed: session.checkpoint:cp-1-root(root)` AND `createReplaySurfaceDriver(rawTurns)` extracts `cp-1-root` (without `(root)`)!
    expect(rawTurns[0]!.llmAttempts[0]!.toolOutputSummary).toContain('session.checkpoint:cp-1-root(root)')
    const { driver: e2eReplayDriver } = createReplaySurfaceDriver(rawTurns)
    expect((await e2eReplayDriver.observe()).surfaceHash).toBe('hash-root')
    const replayedCp = await e2eReplayDriver.checkpoint!('root')
    expect(replayedCp.slotId).toBe('cp-1-root')
    await e2eReplayDriver.executeAction({ action: { op: 'click', ref: 'e1' } })
    expect((await e2eReplayDriver.observe()).surfaceHash).toBe('hash-trap')
    const restoredReplay = await e2eReplayDriver.restore!('cp-1-root')
    expect(restoredReplay.observation.surfaceHash).toBe('hash-root')

    // `V1-09`: In `v3.2` mode without a dedicated reflector, after 6 non-progress steps exhausting `e1`,
    // proposing `e1` on Step 7 triggers `state_local_exhausted_reprompt` AND records that rejected attempt in `rawTurns[6].llmAttempts`!
    let loopWon = false
    const makeLoopObs = () => makeDomObs({
      id: loopWon ? 'loop-win' : 'loop-hub',
      hash: loopWon ? 'hash-loop-win' : 'hash-loop-hub',
      text: loopWon ? 'Cleared' : 'Stuck Hub',
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Noop Button', disabled: false, bbox: { x: 80, y: 100, width: 120, height: 36 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Advance Goal', disabled: false, bbox: { x: 240, y: 100, width: 140, height: 36 } },
      ],
    })
    let loopCalls = 0
    const v109RawTurns: AtomicRawTurnRecord[] = []
    const v109Res = await runAtomicGameAgentSession({
      profile,
      driver: {
        capabilities: { driverId: 'mock-v109', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeLoopObs(),
        executeAction: async ({ action }) => {
          if (action.op === 'click' && action.ref === 'e2')
            loopWon = true
          const after = makeLoopObs()
          return { dispatched: true, actionSummary: 'click', afterObservation: after, evidenceRefs: [] }
        },
      },
      modelAdapter: {
        invoke: async (inv) => {
          loopCalls += 1
          // Calls 1..6 (Steps 1..6) + Call 7 (Step 7 Attempt 1 -> rejected by `state_local_exhausted_reprompt`!) click `e1`; Call 8 (Step 7 Attempt 2) clicks `e2`!
          const pickE2 = loopCalls >= 8
          return {
            requestId: inv.requestId,
            adapterId: 'scripted-v109',
            model: 'scripted',
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: pickE2 ? 'e2' : 'e1' },
              goalStatus: pickE2 ? 'achieved' : 'in_progress',
              rationale: pickE2 ? 'Switch to e2.' : 'Repeat e1.',
            }),
            latencyMs: 2,
          }
        },
      },
      arm: 'airi-tiered-full',
      tuning: { promptMode: 'v3.2' },
      reflectionMode: 'off',
      maxSteps: 8,
      dumpTrainingTrace: true,
      onRawTurn: t => v109RawTurns.push(t),
      customEvaluator: obs => ({
        isTerminal: obs.surfaceHash === 'hash-loop-win',
        terminalOutcome: obs.surfaceHash === 'hash-loop-win' ? 'win' : undefined,
      }),
    })
    expect(v109Res.outcome).toBe('win')
    const step7Raw = v109RawTurns[6]!
    expect(step7Raw.llmAttempts).toHaveLength(2)
    expect(v109Res.trace[6]!.llmCalls).toBe(step7Raw.llmAttempts.length)
    expect(step7Raw.llmAttempts[0]!.phase).toBe('audit_rejected')
    expect(step7Raw.llmAttempts[0]!.rejectionReasons).toContain('state_local_exhausted_reprompt')
    expect(step7Raw.llmAttempts[1]!.phase).toBe('accepted_act')
  })

  it('enforces M8.2.2 P1-F1-01..03, V1-04 P2 & V2-08: unifies <=24px coordinate cooling equivalence across arbitration & grading, executes short_circuit after mid-step session.restore with preRestoreBeforeScreenshotPath, enforces hard structural conflict before pHash/ID shortcuts, and guarantees monotonic clusterIds', async () => {
    // 1. `P1-F1-01` (`V1-05`): `click:xy(96,96)` vs actual click at `(112, 96)` (`dist = 16 <= 24`, crosses 32px quantization bucket `96 -> 128`)
    const canvasHubObs: AtomicSurfaceObservation = {
      observationId: 'cv-hub',
      surfaceHash: 'cv-hub-hash',
      surfaceMode: 'mixed',
      viewport: { width: 800, height: 600 },
      hasCanvas: true,
      hasActiveDialog: true,
      visibleTextBlocks: [{ region: 'dialog', text: 'Canvas Choice Overlay' }],
      elements: [],
      layerV2: {
        schemaVersion: 'observation_v2',
        clock: 'turn_based_dom',
        ocrBlocks: [
          { text: 'Left Crystal', confidence: 0.96, zone: 'center_stage', bbox: { x: 40, y: 70, width: 110, height: 40 } },
          { text: 'Right Portal', confidence: 0.96, zone: 'center_stage', bbox: { x: 420, y: 70, width: 120, height: 40 } },
        ],
      } as unknown as AtomicSurfaceObservation['layerV2'],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    const canvasSubObs: AtomicSurfaceObservation = {
      ...canvasHubObs,
      observationId: 'cv-sub',
      surfaceHash: 'cv-sub-hash',
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'Crystal Trap Room' }],
      layerV2: undefined,
    }
    const canvasHubSketch = buildSemanticObservationSketch({ observation: canvasHubObs, stepIndex: 4, timelineEpoch: 0 })
    const coordClick112 = {
      kind: 'act' as const,
      action: { op: 'click' as const, x: 112, y: 96 },
      summary: 'click(112,96)',
    }
    // Quantizes to `click:xy(128,96)`, yet `doesActionMatchCooledSignature` matches `click:xy(96,96)` via `dist = 16 <= 24`!
    expect(buildCanonicalActionSignature(coordClick112, canvasHubSketch, [])).toBe('click:xy(128,96)')
    expect(doesActionMatchCooledSignature({
      cooledActionSignature: 'click:xy(96,96)',
      payload: coordClick112,
      beforeSketch: canvasHubSketch,
    })).toBe(true)

    // Verify recovery evaluation (`sameCooledEdge`) ALSO treats `(112, 96)` as the cooled edge (never arming `pendingAlternativeExit` -> `R0`, never `R2`!)
    const f101State = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'certified-progress' })
    let f101Ring: MetaStepEvidence[] = []
    for (const s of [3, 4]) {
      f101Ring = appendStepEvidenceToRingBuffer({
        ringBuffer: f101Ring,
        ringCapacity: 24,
        stepIndex: s,
        timelineEpoch: 0,
        before: canvasHubSketch,
        after: canvasHubSketch,
        payload: {
          kind: 'act',
          action: { op: 'click', x: 96, y: 96 },
          summary: 'click(96,96)',
        },
        uiChanged: false,
        canonicalProgress: false,
        strategyWriteClusters: [],
      }).ringBuffer
    }
    f101State.mailbox = {
      requestId: 'req-f101',
      requestedAtStep: 4,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 0,
      originHubSketch: canvasHubSketch,
      originActionSignature: 'click:xy(96,96)',
      recentEvidencesAtRequest: f101Ring,
      triggerReason: 'pressure_fast',
      pressureAtTrigger: { fast: 0.82, slow: 0.5 },
      verdict: {
        classification: 'affordance_misgrounding',
        confidence: 0.91,
        diagnosisSummary: 'Coordinate (96,96) enters trap.',
        retractMemoryKeys: [],
        cooledTargetHint: { actionSignature: 'click:xy(96,96)' },
        evidenceStepIndices: [3, 4],
      },
      candidatePlans: [],
      filmstripSteps: [3, 4],
      latencyMs: 3,
    }
    consumeReflectionMailboxAtStage2({ state: f101State, stepIndex: 5, observation: canvasHubObs, memoryLedger: createGenericMemoryLedger() })
    // Step 5 exits `canvasHubObs` via `(112, 96)` (`dist = 16` from cooled `(96, 96)`), followed by non-origin steps 6..13
    await recordStepAndMaybeScheduleReflection({
      state: f101State,
      sessionId: 'f101-sess',
      gameId: 'sim',
      goal: 'Escape.',
      goalMode: 'directed',
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
      hasSavedCheckpoints: false,
      stepIndex: 5,
      beforeObservation: canvasHubObs,
      afterObservation: canvasSubObs,
      chosenPayload: coordClick112,
      dispatched: true,
      uiChanged: true,
      canonicalProgress: false,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: createAgentModelAdapterRegistry(),
    })
    expect(f101State.pendingEvaluations[0]!.pendingAlternativeExit).toBeFalsy()
    for (let s = 6; s <= 13; s++) {
      const nextSub = { ...canvasSubObs, observationId: `cv-sub-${s}`, surfaceHash: `cv-sub-h-${s}` }
      await recordStepAndMaybeScheduleReflection({
        state: f101State,
        sessionId: 'f101-sess',
        gameId: 'sim',
        goal: 'Escape.',
        goalMode: 'directed',
        runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
        hasSavedCheckpoints: false,
        stepIndex: s,
        beforeObservation: canvasSubObs,
        afterObservation: nextSub,
        chosenPayload: { kind: 'act', action: { op: 'click', x: 450, y: 96 }, summary: 'click(450,96)' },
        dispatched: true,
        uiChanged: true,
        canonicalProgress: false,
        memoryLedger: createGenericMemoryLedger(),
        modelRegistry: createAgentModelAdapterRegistry(),
      })
    }
    expect(f101State.emittedRecoveryEvents[0]!.outcomeGrade).toBe('R0')

    // 2. `P1-F1-03` (`R1-04`): `hasHardHubStructuralConflict` blocks BOTH `areSketchesSameDecisionHub` and `matchesCoolingHub` even at `pHash` distance 0 or identical `decisionHubId`!
    const arenaHubObs: AtomicSurfaceObservation = {
      observationId: 'arena-1',
      surfaceHash: 'arena-h',
      surfaceMode: 'pixel',
      viewport: { width: 240, height: 160 },
      hasCanvas: true,
      hasActiveDialog: true,
      availableKeys: ['up', 'down', 'a', 'b'],
      frameMetrics: { frameNumber: 1, meanLuminance: 100, isDarkFrame: false, perceptualHash: '0000000000000000' },
      visibleTextBlocks: [],
      elements: [
        { ref: 'a1', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Attack', disabled: false, bbox: { x: 140, y: 20, width: 60, height: 16 } },
        { ref: 'a2', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Bag', disabled: false, bbox: { x: 140, y: 40, width: 60, height: 16 } },
      ],
      layerV2: { schemaVersion: 'observation_v2', clock: 'stepped_paused', focus: { label: 'Attack', confidence: 0.95 } } as unknown as AtomicSurfaceObservation['layerV2'],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    const townHubObs: AtomicSurfaceObservation = {
      ...arenaHubObs,
      observationId: 'town-1',
      surfaceHash: 'town-h',
      // Exact same pHash (`Hamming distance = 0`)!
      frameMetrics: { frameNumber: 2, meanLuminance: 100, isDarkFrame: false, perceptualHash: '0000000000000000' },
      elements: [
        { ref: 't1', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Save', disabled: false, bbox: { x: 140, y: 20, width: 60, height: 16 } },
        { ref: 't2', source: 'detector', role: 'menuitem', tag: 'menu', name: 'Quit', disabled: false, bbox: { x: 140, y: 40, width: 60, height: 16 } },
      ],
      layerV2: { schemaVersion: 'observation_v2', clock: 'stepped_paused', focus: { label: 'Save', confidence: 0.95 } } as unknown as AtomicSurfaceObservation['layerV2'],
    }
    const arenaSketch = buildSemanticObservationSketch({ observation: arenaHubObs, stepIndex: 1, timelineEpoch: 0, sceneKey: 'arena', placeId: 'p_arena' })
    const townSketch = buildSemanticObservationSketch({ observation: townHubObs, stepIndex: 2, timelineEpoch: 0, sceneKey: 'town', placeId: 'p_town' })
    expect(hasHardHubStructuralConflict(arenaSketch, townSketch)).toBe(true)
    expect(areSketchesSameDecisionHub(
      { ...arenaSketch, focusedTarget: undefined },
      { ...townSketch, focusedTarget: undefined, decisionHubId: arenaSketch.decisionHubId },
    )).toBe(false)

    // 3. `V1-04` (`P2`): Consecutive cross-polarity updates to TWO distinct existing keys on the SAME step allocate monotonic non-colliding `clusterId`s!
    const supCluster = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'certified-progress' })
    let cLedger = createGenericMemoryLedger()
    let cIdx = supCluster.beliefIndex
    let cQuar = supCluster.quarantinedMemories
    let cSeq = supCluster.nextBeliefClusterSeq
    for (const [key, fact] of [
      ['plan_x', 'always click alpha button'],
      ['plan_y', 'always click beta button'],
    ] as const) {
      const r = evaluateAndApplyBeliefWrite({
        ledger: cLedger,
        beliefIndex: cIdx,
        quarantined: cQuar,
        policy: supCluster.policy,
        timelineEpoch: 0,
        stepIndex: 1,
        nextClusterSeq: cSeq,
        factInput: { key, fact, scope: 'scene:s1', sceneKey: 's1', stepIndex: 1 },
      })
      cLedger = r.ledger
      cIdx = r.beliefIndex
      cQuar = r.quarantined
      cSeq = r.nextClusterSeq
    }
    // Flip BOTH `plan_y` (highest index) and `plan_x` across polarity at `stepIndex: 5`!
    const flipY = evaluateAndApplyBeliefWrite({
      ledger: cLedger,
      beliefIndex: cIdx,
      quarantined: cQuar,
      policy: supCluster.policy,
      timelineEpoch: 0,
      stepIndex: 5,
      nextClusterSeq: cSeq,
      factInput: { key: 'plan_y', fact: 'do not click beta button', scope: 'scene:s1', sceneKey: 's1', stepIndex: 5 },
    })
    const flipX = evaluateAndApplyBeliefWrite({
      ledger: flipY.ledger,
      beliefIndex: flipY.beliefIndex,
      quarantined: flipY.quarantined,
      policy: supCluster.policy,
      timelineEpoch: 0,
      stepIndex: 5,
      nextClusterSeq: flipY.nextClusterSeq,
      factInput: { key: 'plan_x', fact: 'do not click alpha button', scope: 'scene:s1', sceneKey: 's1', stepIndex: 5 },
    })
    expect(flipY.writeAttempt?.clusterId).not.toBe(flipX.writeAttempt?.clusterId)
    expect(new Set(flipX.beliefIndex.map(e => e.clusterId)).size).toBe(flipX.beliefIndex.length)

    // 4. `P1-F1-02` (`V1-08` + `V2-08`): Mid-step `session.restore` onto a verified `short_circuit` singleton surface
    // executes the deterministic `short_circuit` action IMMEDIATELY (`llmAttempts.length === 1`, no extra LLM call!)
    // AND stamps `preRestoreBeforeScreenshotPath` on `AtomicRawTurnRecord`!
    const scPhase: 'warmup_solo' | 'solo_ready' | 'trap_multi' | 'win' = 'warmup_solo'
    const scSaved = new Map<string, typeof scPhase>()
    const makeScObs = (): AtomicSurfaceObservation => {
      if (scPhase === 'warmup_solo' || scPhase === 'solo_ready') {
        return makeDomObs({
          id: `obs-${scPhase}`,
          hash: `hash-${scPhase}`,
          screenshotPath: scPhase === 'warmup_solo' ? '/shots/warmup.png' : '/shots/solo-restored.png',
          text: scPhase === 'warmup_solo' ? 'Intro Notice' : 'Ready Gate',
          elements: [
            { ref: 'e1', role: 'button', tag: 'button', name: 'Continue', disabled: false, bbox: { x: 200, y: 200, width: 140, height: 40 } },
          ],
        })
      }
      if (scPhase === 'trap_multi') {
        return makeDomObs({
          id: 'obs-trap-multi',
          hash: 'hash-trap-multi',
          screenshotPath: '/shots/trap-pre-restore.png',
          text: 'Complex Trap',
          elements: [
            { ref: 'e1', role: 'button', tag: 'button', name: 'Option A', disabled: false, bbox: { x: 100, y: 200, width: 120, height: 40 } },
            { ref: 'e2', role: 'button', tag: 'button', name: 'Option B', disabled: false, bbox: { x: 260, y: 200, width: 120, height: 40 } },
          ],
        })
      }
      return makeDomObs({
        id: 'obs-sc-win',
        hash: 'hash-sc-win',
        screenshotPath: '/shots/sc-win.png',
        text: 'Cleared',
        elements: [],
      })
    }

    const scOutputs = [
      // Step 1 (`warmup_solo`): click sole `"Continue"` -> verifies `"Continue"` into `verifiedSingletonLabels` and enters `solo_ready`!
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Verify Continue.' }),
      // Step 2: `solo_ready` ALSO has sole `"Continue"`, so Step 2 would short-circuit immediately unless we checkpoint first —
      // wait: let's have `warmup_solo` transition to `branch_choice` (2 buttons: `Save & Trap`, `Locked`) where Step 2 checkpoints `solo_ready`?
      // Even better: let `warmup_solo` transition to `solo_ready` ONLY on restore by saving checkpoint on `solo_ready`!
    ]
    void scOutputs

    // Clean 3-step setup:
    // - Step 1 (`warmup_solo`, 1 button `"Continue"`): LLM clicks `"Continue"` -> verifies `"Continue"` into `verifiedSingletonLabels`, transitions to `hub_2btn`!
    // - Step 2 (`hub_2btn`, 2 buttons): Attempt 1 saves checkpoint `cp-1-hub` (which driver maps to `solo_ready` snapshot with 1 button `"Continue"`!), Attempt 2 clicks `e1` -> `trap_multi`!
    // - Step 3 (`trap_multi`, screenshot `/shots/trap-pre-restore.png`): Attempt 1 calls `session.restore('cp-1-hub')` -> restores `solo_ready` (1 verified button `"Continue"`, screenshot `/shots/solo-restored.png`)!
    //   `routeStage` returns `short_circuit` -> `decideStage` IMMEDIATELY breaks and executes `"Continue"` -> `win` WITHOUT calling the model a second time!
    let f102State: 'warmup_solo' | 'hub_2btn' | 'trap_multi' | 'solo_ready' | 'win' = 'warmup_solo'
    const makeF102Obs = (): AtomicSurfaceObservation => {
      if (f102State === 'warmup_solo' || f102State === 'solo_ready') {
        return makeDomObs({
          id: `obs-${f102State}`,
          hash: `hash-${f102State}`,
          screenshotPath: f102State === 'warmup_solo' ? '/shots/s1-warmup.png' : '/shots/s3-restored-solo.png',
          text: f102State,
          elements: [
            { ref: 'e1', role: 'button', tag: 'button', name: 'Continue', disabled: false, bbox: { x: 200, y: 200, width: 140, height: 40 } },
          ],
        })
      }
      if (f102State === 'hub_2btn' || f102State === 'trap_multi') {
        return makeDomObs({
          id: `obs-${f102State}`,
          hash: `hash-${f102State}`,
          screenshotPath: f102State === 'hub_2btn' ? '/shots/s2-hub.png' : '/shots/s3-pre-restore-trap.png',
          text: f102State,
          elements: [
            { ref: 'e1', role: 'button', tag: 'button', name: 'Trap Branch', disabled: false, bbox: { x: 100, y: 200, width: 130, height: 40 } },
            { ref: 'e2', role: 'button', tag: 'button', name: 'Alt Branch', disabled: false, bbox: { x: 260, y: 200, width: 130, height: 40 } },
          ],
        })
      }
      return makeDomObs({ id: 'obs-f102-win', hash: 'hash-f102-win', screenshotPath: '/shots/s3-win.png', text: 'Won', elements: [] })
    }
    void scSaved
    void makeScObs

    let f102ModelCalls = 0
    const f102Script = [
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Click Continue once to verify singleton.' }),
      JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'hub' }, rationale: 'Save checkpoint.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Enter trap.' }),
      JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'cp-1-hub' }, rationale: 'Restore to solo Continue.' }),
    ]
    const f102RawTurns: AtomicRawTurnRecord[] = []
    const f102Res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'f102-suite',
        gameId: 'f102_sim',
        displayName: 'F1-02 Sim',
        entryUrl: 'http://localhost/f102',
        goal: 'Finish.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: {
          driverId: 'mock-f102',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
          checkpoint: { maxSlots: 4, supportsBranchTree: true },
        },
        observe: async () => makeF102Obs(),
        executeAction: async ({ action }) => {
          if (action.op === 'click' && f102State === 'warmup_solo')
            f102State = 'hub_2btn'
          else if (action.op === 'click' && f102State === 'hub_2btn')
            f102State = 'trap_multi'
          else if (action.op === 'click' && f102State === 'solo_ready')
            f102State = 'win'
          const after = makeF102Obs()
          return { dispatched: true, actionSummary: 'click', afterObservation: after, evidenceRefs: [] }
        },
        checkpoint: async () => ({ slotId: 'cp-1-hub' }),
        restore: async () => {
          f102State = 'solo_ready'
          return { observation: makeF102Obs() }
        },
      },
      modelAdapter: {
        invoke: async (inv) => {
          const idx = f102ModelCalls++
          if (idx >= f102Script.length) {
            throw new Error('Unexpected extra LLM call after restore onto short_circuit surface!')
          }
          return {
            requestId: inv.requestId,
            adapterId: 'scripted-f102',
            model: 'scripted',
            output: f102Script[idx]!,
            latencyMs: 2,
          }
        },
      },
      arm: 'airi-tiered-full',
      tuning: { promptMode: 'v3.2' },
      reflectionMode: 'off',
      runPolicy: { knowledge: 'none', checkpoint: 'exploration', crossEpisodeMemory: 'off' },
      maxSteps: 4,
      dumpTrainingTrace: true,
      onRawTurn: t => f102RawTurns.push(t),
      customEvaluator: obs => ({
        isTerminal: obs.surfaceHash === 'hash-f102-win',
        terminalOutcome: obs.surfaceHash === 'hash-f102-win' ? 'win' : undefined,
      }),
    })

    expect(f102Res.outcome).toBe('win')
    expect(f102ModelCalls).toBe(4) // Zero extra LLM call after Step 3 `session.restore`!
    const step3Raw = f102RawTurns[2]!
    expect(step3Raw.executedTier).toBe('short_circuit')
    expect(step3Raw.llmAttempts).toHaveLength(1)
    expect(step3Raw.preRestoreBeforeScreenshotPath).toBe('/shots/s3-pre-restore-trap.png')
    expect(step3Raw.beforeScreenshotPath).toBe('/shots/s3-restored-solo.png')
  })

  it('enforces M8.2.3 S1 closure (P1-F1-01 + multi-attribute consequence independence): preserves cursorShiftExempted into Stage 6 R2 grading, guards hub hash collision eviction, and classifies multi-source attributes independently', async () => {
    // 1. `P1-F1-01` (a): Hidden-focus pixel decision hub (`focusedTarget: undefined`)
    // `press_key:a` cooled -> directional `press_key:down` grants `cursorShiftedSinceLastConfirm = true` ->
    // next step `arbitrateProposalWithSupervisor` allows `press_key:a` (`cursorShiftExempted: true`) AND
    // `recordStepAndMaybeScheduleReflection` sees `sameCooledEdge === false` (`pendingAlternativeExit = true`) -> upgrades to `R2`!
    const supState = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
    })
    const modelReg = createAgentModelAdapterRegistry()
    const ledger = createGenericMemoryLedger()

    const hiddenFocusHubObs = makeDomObs({
      id: 'px-hub-1',
      hash: 'hash-px-hub-1',
      elements: [
        { ref: 'opt1', role: 'button', name: '选项甲', bbox: { x: 20, y: 120, width: 80, height: 24 } },
        { ref: 'opt2', role: 'button', name: '选项乙', bbox: { x: 20, y: 152, width: 80, height: 24 } },
      ],
    })
    const hiddenFocusShiftedObs = makeDomObs({
      id: 'px-hub-2',
      hash: 'hash-px-hub-2',
      elements: hiddenFocusHubObs.elements,
    })
    const hubSketch = buildSemanticObservationSketch({
      observation: hiddenFocusHubObs,
      stepIndex: 1,
      timelineEpoch: 0,
      sceneKey: 'menu_hub',
      placeId: 'place_hub_alpha',
    })
    expect(hubSketch.interactionRole).toBe('decision_hub')
    expect(hubSketch.focusedTarget).toBeUndefined()

    // Step 1: Stagnant `press_key:a` at `hiddenFocusHubObs`
    await recordStepAndMaybeScheduleReflection({
      state: supState,
      modelRegistry: modelReg,
      stepIndex: 1,
      sessionId: 'sess-m823',
      gameId: 'generic_pixel_rpg',
      goal: 'Advance past menu.',
      goalMode: 'directed',
      beforeObservation: hiddenFocusHubObs,
      afterObservation: hiddenFocusHubObs,
      beforeSceneKey: 'menu_hub',
      afterSceneKey: 'menu_hub',
      beforePlaceId: 'place_hub_alpha',
      afterPlaceId: 'place_hub_alpha',
      chosenPayload: { kind: 'act', action: { op: 'press_key', key: 'a' }, summary: 'press_key:a' },
      uiChanged: false,
      canonicalProgress: false,
    })

    // Inject a structurally conflicting cooling rule that artificially collides on `decisionHubId` (`P1-F1-01` collision guard!)
    supState.coolingRules.push({
      ruleId: 'cool-collision-other-room',
      createdAtStep: 1,
      expiresAtStep: 12,
      timelineEpoch: 0,
      decisionHubId: hubSketch.decisionHubId,
      hubSceneKey: 'different_scene_beta',
      hubPlaceId: 'place_hub_beta',
      hubOptionLabels: ['完全不同按钮一', '完全不同按钮二'],
      interactionRole: 'decision_hub',
      actionSignature: 'press_key:a',
      reason: 'Other room cooling rule with simulated 32-bit hash collision',
      triggerCount: 0,
    })

    // Deliver Reflector mailbox cooling `press_key:a` at `place_hub_alpha`
    supState.mailbox = {
      requestId: 'req-px-hub-1',
      requestedAtStep: 1,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 0,
      triggerReason: 'pressure_fast',
      pressureAtTrigger: { fast: 0.82, slow: 0.45 },
      candidatePlans: [],
      filmstripSteps: [1],
      originHubSketch: hubSketch,
      originActionSignature: 'press_key:a',
      latencyMs: 5,
      verdict: {
        classification: 'affordance_misgrounding',
        confidence: 0.91,
        diagnosisSummary: 'Hidden cursor is parked on first menu item; shift cursor before confirming.',
        retractMemoryKeys: [],
        cooledTargetHint: { actionSignature: 'press_key:a' },
        selectedPlanId: 'plan-select-alternative-control',
        recoveryHypothesis: 'Press down to move hidden cursor, then confirm with A.',
        evidenceStepIndices: [1],
      },
    }

    const stage2Res = consumeReflectionMailboxAtStage2({
      state: supState,
      memoryLedger: ledger,
      stepIndex: 2,
      observation: hiddenFocusHubObs,
      sceneKey: 'menu_hub',
      placeId: 'place_hub_alpha',
    })
    expect(stage2Res.consumedScratchpadNote).toContain('affordance_misgrounding')
    // Both the colliding-hash foreign-room rule AND the new `place_hub_alpha` rule must coexist (`P1-F1-01`)!
    expect(supState.coolingRules).toHaveLength(2)
    const alphaRule = supState.coolingRules.find(r => r.hubPlaceId === 'place_hub_alpha')!
    expect(alphaRule).toBeDefined()

    // Step 2: Propose & dispatch directional key `down` at `hiddenFocusHubObs`
    const tuning = resolveRuntimeTuning()
    const step2Payload = { kind: 'act' as const, action: { op: 'press_key' as const, key: 'down' }, summary: 'press_key:down' }
    const step2Arb = arbitrateProposalWithSupervisor({
      state: supState,
      proposedPayload: step2Payload,
      proposedMemoryNotesCount: 0,
      observation: hiddenFocusHubObs,
      stepIndex: 2,
      tuning,
    })
    expect(step2Arb.chosenPayload).toEqual(step2Payload)
    await recordStepAndMaybeScheduleReflection({
      state: supState,
      modelRegistry: modelReg,
      stepIndex: 2,
      sessionId: 'sess-m823',
      gameId: 'generic_pixel_rpg',
      goal: 'Advance past menu.',
      goalMode: 'directed',
      beforeObservation: hiddenFocusHubObs,
      afterObservation: hiddenFocusShiftedObs,
      beforeSceneKey: 'menu_hub',
      afterSceneKey: 'menu_hub',
      beforePlaceId: 'place_hub_alpha',
      afterPlaceId: 'place_hub_alpha',
      chosenPayload: step2Payload,
      uiChanged: true,
      canonicalProgress: false,
    })
    expect(alphaRule.cursorShiftedSinceLastConfirm).toBe(true)

    // Step 3: Propose `press_key:a` after cursor shift -> Stage 4 allows it (`cursorShiftExempted: true`)
    // AND Stage 6 treats `sameCooledEdge === false` (`pendingAlternativeExit === true`)!
    consumeReflectionMailboxAtStage2({
      state: supState,
      memoryLedger: ledger,
      stepIndex: 3,
      observation: hiddenFocusShiftedObs,
      sceneKey: 'menu_hub',
      placeId: 'place_hub_alpha',
    })
    const step3Payload = { kind: 'act' as const, action: { op: 'press_key' as const, key: 'a' }, summary: 'press_key:a' }
    const step3Arb = arbitrateProposalWithSupervisor({
      state: supState,
      proposedPayload: step3Payload,
      proposedMemoryNotesCount: 0,
      observation: hiddenFocusShiftedObs,
      stepIndex: 3,
      tuning,
    })
    expect(step3Arb.chosenPayload).toEqual(step3Payload)
    expect(supState.currentStepArbitration).toBeUndefined()
    expect(alphaRule.cursorShiftedSinceLastConfirm).toBe(false)
    expect(supState.currentStepCursorShiftExempted).toBe(true)

    const branchObs1 = makeDomObs({
      id: 'branch-1',
      hash: 'hash-branch-1',
      elements: [{ ref: 'n1', role: 'button', name: '走廊北门', bbox: { x: 40, y: 40, width: 90, height: 28 } }],
    })
    const branchObs2 = makeDomObs({
      id: 'branch-2',
      hash: 'hash-branch-2',
      elements: [{ ref: 'n2', role: 'button', name: '大厅出口', bbox: { x: 40, y: 40, width: 90, height: 28 } }],
    })

    await recordStepAndMaybeScheduleReflection({
      state: supState,
      modelRegistry: modelReg,
      stepIndex: 3,
      sessionId: 'sess-m823',
      gameId: 'generic_pixel_rpg',
      goal: 'Advance past menu.',
      goalMode: 'directed',
      beforeObservation: hiddenFocusShiftedObs,
      afterObservation: branchObs1,
      beforeSceneKey: 'menu_hub',
      afterSceneKey: 'corridor_scene',
      beforePlaceId: 'place_hub_alpha',
      afterPlaceId: 'place_corridor_1',
      chosenPayload: step3Payload,
      uiChanged: true,
      canonicalProgress: true,
    })
    expect(supState.currentStepCursorShiftExempted).toBeUndefined()
    expect(supState.pendingEvaluations[0]!.pendingAlternativeExit).toBe(true)

    // Step 4 & Step 5 (`evaluateAtStep = 2 + 3 = 5`): Non-origin forward progress confirms `sawAlternativeBranch = true` -> grades `R2`!
    await recordStepAndMaybeScheduleReflection({
      state: supState,
      modelRegistry: modelReg,
      stepIndex: 4,
      sessionId: 'sess-m823',
      gameId: 'generic_pixel_rpg',
      goal: 'Advance past menu.',
      goalMode: 'directed',
      beforeObservation: branchObs1,
      afterObservation: branchObs2,
      beforeSceneKey: 'corridor_scene',
      afterSceneKey: 'hall_scene',
      beforePlaceId: 'place_corridor_1',
      afterPlaceId: 'place_hall_2',
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'n1' }, summary: 'click:n1' },
      uiChanged: true,
      canonicalProgress: true,
    })
    expect(supState.pendingEvaluations[0]!.sawAlternativeBranch).toBe(true)

    await recordStepAndMaybeScheduleReflection({
      state: supState,
      modelRegistry: modelReg,
      stepIndex: 10,
      sessionId: 'sess-m823',
      gameId: 'generic_pixel_rpg',
      goal: 'Advance past menu.',
      goalMode: 'directed',
      beforeObservation: branchObs2,
      afterObservation: branchObs2,
      beforeSceneKey: 'hall_scene',
      afterSceneKey: 'hall_scene',
      beforePlaceId: 'place_hall_2',
      afterPlaceId: 'place_hall_2',
      chosenPayload: { kind: 'act', action: { op: 'wait', ms: 100 }, summary: 'wait' },
      uiChanged: false,
      canonicalProgress: false,
    })
    expect(supState.emittedRecoveryEvents).toHaveLength(1)
    expect(supState.emittedRecoveryEvents[0]!.outcomeGrade).toBe('R2')
    expect(supState.emittedRecoveryEvents[0]!.outcomeReason).toContain('durable alternative branch')

    // 2. Core support for `V2-05`: Multi-attribute and multi-ref consequence checks never allow an allowed higher-precedence
    // class (`allowRealMoney: true` on `"Buy Pack $4.99"`) to mask a disallowed lower-precedence class (`allowIrreversible: false` on `"Delete Save"`)!
    const mixedPolicy = {
      ...DEFAULT_CONSEQUENCE_COMMIT_POLICY,
      allowRealMoney: true,
      allowIrreversible: false,
    }
    const singleElViolation = checkActionConsequenceViolation(
      { op: 'click', ref: 'e_mixed' },
      [{
        ref: 'e_mixed',
        role: 'button',
        tag: 'input',
        name: 'Buy Pack $4.99',
        value: 'Delete Save',
        bbox: { x: 10, y: 10, width: 100, height: 32 },
      }],
      DEFAULT_COMMON_UI_LEXICON,
      mixedPolicy,
    )
    expect(singleElViolation?.consequence).toBe('irreversible')

    const multiEntryViolation = checkActionConsequenceViolation(
      { op: 'click', ref: 'e_split' },
      [
        { ref: 'e_split', role: 'button', name: 'Buy Pack $4.99', bbox: { x: 10, y: 10, width: 100, height: 32 } },
        { ref: 'e_split', role: 'button', name: 'Delete Save', bbox: { x: 10, y: 10, width: 100, height: 32 } },
      ],
      DEFAULT_COMMON_UI_LEXICON,
      mixedPolicy,
    )
    expect(multiEntryViolation?.consequence).toBe('irreversible')
  })
})
