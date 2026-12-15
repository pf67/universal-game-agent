import type {
  AtomicSurfaceObservation,
  AtomicUiElement,
  MetaReflectorSnapshotInput,
  MetaStepEvidence,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  agentModelAdapterRegistration,
  appendStepEvidenceToRingBuffer,
  arbitrateProposalWithSupervisor,
  buildSemanticObservationSketch,
  consumeReflectionMailboxAtStage2,
  createAgentModelAdapterRegistry,
  createGenericMemoryLedger,
  createReflectionSupervisorState,
  parseAndSanitizeMetaReflectionVerdict,
  recordStepAndMaybeScheduleReflection,
  resolveRuntimeTuning,
  selectTemporalFilmstripFrames,
  selectZoneBudgetedElements,
} from '../src'

describe('m8.1 hardening: 88-item dialog footer slot reservation, modal redirect lock, same-hub cooling eviction, strict R0 bounce grading, 4-frame filmstrip backfill, and local VLM verdict tolerance', () => {
  it('enforces M8.1-1: preserves footer submit controls at the bottom of an 88-card truncated dialog zone while keeping exact maxEnabled & hiddenCount', () => {
    const dialogCards: AtomicUiElement[] = Array.from({ length: 85 }, (_, idx) => ({
      ref: `e${idx + 1}`,
      role: 'button',
      tag: 'button',
      name: `Candidate option card #${idx + 1} — detailed description text block for selection`,
      disabled: false,
      inDialog: true,
      zone: 'dialog',
      containerId: 'candidate-scroll-grid',
      bbox: { x: 240, y: 140 + idx * 24, width: 420, height: 48 },
    }))
    const dialogFooter: AtomicUiElement[] = [
      {
        ref: 'e86',
        role: 'button',
        tag: 'button',
        name: '展开详情',
        disabled: false,
        inDialog: true,
        zone: 'dialog',
        containerId: 'dialog-footer-bar',
        bbox: { x: 260, y: 2220, width: 110, height: 40 },
      },
      {
        ref: 'e87',
        role: 'button',
        tag: 'button',
        name: '取消候选',
        disabled: false,
        inDialog: true,
        zone: 'dialog',
        containerId: 'dialog-footer-bar',
        bbox: { x: 520, y: 2220, width: 110, height: 40 },
      },
      {
        ref: 'e88',
        role: 'button',
        tag: 'button',
        name: '确认选择',
        disabled: false,
        inDialog: true,
        zone: 'dialog',
        containerId: 'dialog-footer-bar',
        bbox: { x: 660, y: 2220, width: 130, height: 40 },
      },
    ]
    const backgroundControls: AtomicUiElement[] = Array.from({ length: 6 }, (_, idx) => ({
      ref: `e${90 + idx}`,
      role: 'button',
      tag: 'button',
      name: `Board region ${idx + 1}`,
      disabled: false,
      inDialog: false,
      zone: 'main_board',
      bbox: { x: 100 + idx * 80, y: 300, width: 70, height: 40 },
    }))

    const budgeted = selectZoneBudgetedElements({
      enabledElements: [...dialogCards, ...dialogFooter, ...backgroundControls],
      viewport: { width: 1600, height: 1000 },
      maxEnabled: 42,
      minPerZone: 4,
    })

    expect(budgeted.selected).toHaveLength(42)
    const selectedRefs = budgeted.selected.map(el => el.ref)
    // Head candidate cards AND footer primary submit button `e88` ("确认选择") are BOTH present!
    expect(selectedRefs).toContain('e1')
    expect(selectedRefs).toContain('e2')
    expect(selectedRefs).toContain('e88')

    // Preserves monotonic DOM index ordering within the equal-priority dialog items
    const dialogSelectedNums = budgeted.selected
      .filter(el => el.inDialog)
      .map(el => Number(el.ref.slice(1)))
    for (let i = 1; i < dialogSelectedNums.length; i++)
      expect(dialogSelectedNums[i]!).toBeGreaterThan(dialogSelectedNums[i - 1]!)

    const dialogTrunc = budgeted.truncatedZones.find(z => z.zone === 'dialog')
    expect(dialogTrunc).toBeDefined()
    expect(dialogTrunc!.totalCount).toBe(88)
    expect(dialogTrunc!.shownCount + dialogTrunc!.hiddenCount).toBe(88)
  })

  it('enforces M8.1-2: confines DOM redirects strictly to inDialog controls when modal is active and evicts stale cooling rules on the same decision hub', () => {
    const tuning = resolveRuntimeTuning({ promptMode: 'v3.2' })
    const state = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
    })

    const modalObs: AtomicSurfaceObservation = {
      observationId: 'modal-1',
      surfaceHash: 'modal-hash-1',
      surfaceMode: 'dom',
      url: 'http://localhost/sim',
      title: 'Sim',
      viewport: { width: 1600, height: 1000 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [],
      elements: [
        {
          ref: 'e1',
          role: 'button',
          tag: 'button',
          name: '背景音效开关',
          disabled: false,
          inDialog: false,
          bbox: { x: 1400, y: 120, width: 120, height: 36 },
        },
        {
          ref: 'e2',
          role: 'button',
          tag: 'button',
          name: '查看背景抽屉',
          disabled: false,
          inDialog: false,
          bbox: { x: 80, y: 400, width: 120, height: 36 },
        },
        {
          ref: 'e10',
          role: 'button',
          tag: 'button',
          name: '折叠弹窗面板',
          disabled: false,
          inDialog: true,
          bbox: { x: 900, y: 180, width: 130, height: 36 },
        },
        {
          ref: 'e11',
          role: 'button',
          tag: 'button',
          name: '提交当前选项',
          disabled: false,
          inDialog: true,
          bbox: { x: 900, y: 760, width: 130, height: 40 },
        },
      ],
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
    }

    state.currentStepSketch = buildSemanticObservationSketch({
      observation: modalObs,
      stepIndex: 20,
      timelineEpoch: 0,
    })
    state.coolingRules.push({
      ruleId: 'cool-collapse',
      createdAtStep: 19,
      expiresAtStep: 24,
      timelineEpoch: 0,
      decisionHubId: state.currentStepSketch.decisionHubId,
      interactionRole: 'decision_hub',
      actionSignature: 'click:折叠弹窗面板',
      reason: 'Collapsing modal does not submit choice.',
      triggerCount: 0,
    })

    // 1. When an uncooled `inDialog: true` sibling (`e11`) exists, redirects ONLY to `e11`, never `e1`/`e2`!
    const arbInDialog = arbitrateProposalWithSupervisor({
      state,
      proposedPayload: {
        kind: 'act',
        action: { op: 'click', ref: 'e10' },
        targetKey: '折叠弹窗面板',
        summary: 'click 折叠弹窗面板',
      },
      proposedMemoryNotesCount: 1,
      observation: modalObs,
      stepIndex: 20,
      tuning,
    })
    expect(arbInDialog.chosenPayload.summary).toBe('click 提交当前选项')

    // 2. When `e11` is ALSO cooled (zero uncooled `inDialog` options left), degrades to `advisory_only`
    // instead of leaking outside the dialog to click `背景音效开关` or `查看背景抽屉`!
    state.coolingRules.push({
      ruleId: 'cool-submit',
      createdAtStep: 20,
      expiresAtStep: 24,
      timelineEpoch: 0,
      decisionHubId: state.currentStepSketch.decisionHubId,
      interactionRole: 'decision_hub',
      actionSignature: 'click:提交当前选项',
      reason: 'Already cooled.',
      triggerCount: 0,
    })
    const arbNoEscape = arbitrateProposalWithSupervisor({
      state,
      proposedPayload: {
        kind: 'act',
        action: { op: 'click', ref: 'e10' },
        targetKey: '折叠弹窗面板',
        summary: 'click 折叠弹窗面板',
      },
      proposedMemoryNotesCount: 1,
      observation: modalObs,
      stepIndex: 21,
      tuning,
    })
    expect(arbNoEscape.chosenPayload.summary).toBe('click 折叠弹窗面板')
    expect(state.currentStepArbitration?.intervention).toBe('advisory_only')

    // 3. Same-hub stale cooling rule eviction when a newer verdict arrives on the same 2x2 menu hub
    const hubState = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'strict-heartbeat',
    })
    const makeMenuHubObs = (focused: string): AtomicSurfaceObservation => ({
      observationId: `menu-${focused}`,
      surfaceHash: `menu-hash-${focused}`,
      surfaceMode: 'pixel',
      url: 'headless://sim',
      title: 'Sim',
      viewport: { width: 480, height: 320 },
      hasCanvas: true,
      hasActiveDialog: false,
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
      frameMetrics: { frameNumber: 10, meanLuminance: 160, isDarkFrame: false, perceptualHash: '0080100c00600020' },
      visibleTextBlocks: [],
      elements: [],
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
      layerV2: {
        textSource: 'ocr',
        sceneKey: 'menu-hub-scene',
        focus: { label: focused, confidence: 0.95, method: 'glyph' },
        ocrBlocks: [
          { blockId: '1', text: focused === '行动' ? '►行动' : '行动', zone: 'bottom_dialog', bbox: [0.55, 0.74, 0.68, 0.84], confidence: 0.99, isNew: false },
          { blockId: '2', text: focused === '储物袋' ? '►储物袋' : '储物袋', zone: 'bottom_dialog', bbox: [0.78, 0.74, 0.91, 0.84], confidence: 0.99, isNew: false },
          { blockId: '3', text: '队列', zone: 'bottom_dialog', bbox: [0.55, 0.84, 0.68, 0.94], confidence: 0.99, isNew: false },
          { blockId: '4', text: '撤离', zone: 'bottom_dialog', bbox: [0.78, 0.84, 0.91, 0.94], confidence: 0.99, isNew: false },
        ],
        perceptionTrace: [],
      },
    })

    const bagFocusObs = makeMenuHubObs('储物袋')
    const fightFocusObs = makeMenuHubObs('行动')
    const bagSketch = buildSemanticObservationSketch({ observation: bagFocusObs, stepIndex: 54, timelineEpoch: 0 })

    // Old rule from s54 cooling `press_key:a` on this 2x2 hub (expires at s78)
    hubState.coolingRules.push({
      ruleId: 'cool-s54-1',
      createdAtStep: 54,
      expiresAtStep: 78,
      timelineEpoch: 0,
      decisionHubId: bagSketch.decisionHubId,
      hubOptionLabels: bagSketch.optionLabels,
      hubAffordanceSignature: bagSketch.affordanceSignature,
      hubVisualClusterKey: bagSketch.visualClusterKey,
      hubPhash: bagSketch.pHash,
      interactionRole: 'decision_hub',
      actionSignature: 'press_key:a',
      reason: 'Old bag cooling rule',
      triggerCount: 0,
    })

    // New verdict arrives at s77 on the SAME 2x2 menu hub (focus now on `行动`), cooling ONLY `press_key:right`!
    const fightSketch = buildSemanticObservationSketch({
      observation: fightFocusObs,
      stepIndex: 76,
      timelineEpoch: 0,
      sceneKey: 'menu-hub-scene',
    })
    let s76Ring: MetaStepEvidence[] = []
    for (const s of [75, 76]) {
      s76Ring = appendStepEvidenceToRingBuffer({
        ringBuffer: s76Ring,
        ringCapacity: 24,
        stepIndex: s,
        timelineEpoch: 0,
        before: fightSketch,
        after: fightSketch,
        payload: {
          kind: 'act',
          action: { op: 'press_key', key: 'right' },
          targetKey: 'right',
          summary: 'press_key right',
        },
        uiChanged: false,
        canonicalProgress: false,
        strategyWriteClusters: [],
      }).ringBuffer
    }
    hubState.mailbox = {
      requestId: 'req-s77',
      requestedAtStep: 76,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 0,
      originHubSketch: fightSketch,
      originActionSignature: 'press_key:right',
      recentEvidencesAtRequest: s76Ring,
      triggerReason: 'pressure_fast',
      pressureAtTrigger: { fast: 0.72, slow: 0.45 },
      verdict: {
        classification: 'navigation_oscillation',
        confidence: 0.95,
        diagnosisSummary: 'Stop oscillating right/left; confirm current 行动 selection.',
        retractMemoryKeys: [],
        cooledTargetHint: {
          actionSignature: 'press_key:right',
        },
        selectedPlanId: 'plan-select-alternative-control',
        evidenceStepIndices: [],
      },
      candidatePlans: [],
      filmstripSteps: [73, 74, 75, 76],
      latencyMs: 10,
    }

    consumeReflectionMailboxAtStage2({
      state: hubState,
      stepIndex: 77,
      observation: fightFocusObs,
      sceneKey: 'menu-hub-scene',
      memoryLedger: createGenericMemoryLedger(),
    })

    // Old `cool-s54-1` (`press_key:a`) was evicted; only the new `press_key:right` rule remains!
    expect(hubState.coolingRules.map(r => r.actionSignature)).toEqual(['press_key:right'])
    const fightConfirmArb = arbitrateProposalWithSupervisor({
      state: hubState,
      proposedPayload: {
        kind: 'act',
        action: { op: 'press_key', key: 'a' },
        targetKey: 'a',
        summary: 'press_key a',
      },
      proposedMemoryNotesCount: 0,
      observation: fightFocusObs,
      stepIndex: 77,
      tuning,
    })
    expect(fightConfirmArb.chosenPayload.summary).toBe('press_key a')
  })

  it('enforces M8.1-3: downgrades transient 1-step exit that bounces back to originHubId at evaluateAtStep to R0, and backfills 4th context frame in Temporal Filmstrip', async () => {
    const state = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'strict-heartbeat',
    })
    const modelReg = createAgentModelAdapterRegistry()
    const ledger = createGenericMemoryLedger()

    const hubObs: AtomicSurfaceObservation = {
      observationId: 'hub',
      surfaceHash: 'hub-hash',
      surfaceMode: 'dom',
      url: 'http://localhost/sim',
      title: 'Sim',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: '折叠面板', disabled: false, inDialog: true, bbox: { x: 600, y: 120, width: 100, height: 32 } },
        { ref: 'e2', role: 'button', tag: 'button', name: '候选甲', disabled: false, inDialog: true, bbox: { x: 400, y: 300, width: 100, height: 32 } },
      ],
      screenshotBase64: 'B64_HUB',
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
    }
    const collapsedTransientObs: AtomicSurfaceObservation = {
      ...hubObs,
      observationId: 'collapsed',
      surfaceHash: 'collapsed-hash',
      hasActiveDialog: false,
      elements: [
        { ref: 'e9', role: 'button', tag: 'button', name: '展开待完成面板', disabled: false, inDialog: false, bbox: { x: 600, y: 40, width: 140, height: 32 } },
        { ref: 'e10', role: 'button', tag: 'button', name: '查看侧栏', disabled: false, inDialog: false, bbox: { x: 40, y: 200, width: 100, height: 32 } },
      ],
      screenshotBase64: 'B64_COLLAPSED',
    }

    // Steps 1..9: build history so filmstrip has earlier context steps AND causal p=2 bounce
    for (let s = 1; s <= 9; s++) {
      const isOdd = s % 2 === 1
      await recordStepAndMaybeScheduleReflection({
        state,
        sessionId: 'r0-align',
        gameId: 'sim',
        goal: 'Finish match.',
        goalMode: 'directed',
        runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
        hasSavedCheckpoints: false,
        stepIndex: s,
        beforeObservation: isOdd ? hubObs : collapsedTransientObs,
        afterObservation: isOdd ? collapsedTransientObs : hubObs,
        chosenPayload: {
          kind: 'act',
          action: { op: 'click', ref: isOdd ? 'e1' : 'e9' },
          targetKey: isOdd ? '折叠面板' : '展开待完成面板',
          summary: isOdd ? 'click 折叠面板' : 'click 展开待完成面板',
        },
        uiChanged: true,
        canonicalProgress: false,
        memoryLedger: ledger,
        modelRegistry: modelReg,
      })
    }

    // Check 4-frame Temporal Filmstrip backfill when `returnStep === currentStep` (step 8/9)
    const filmstrip = selectTemporalFilmstripFrames({
      ringBuffer: state.ringBuffer,
      frameCache: state.frameCache,
      timelineEpoch: state.timelineEpoch,
      currentStep: 8,
      pressure: {
        ...state.pressure,
        causalLoopFrames: {
          hubStep: 7,
          feedbackStep: 7,
          returnStep: 8,
          currentStep: 8,
        },
      },
    })
    expect(filmstrip).toHaveLength(4)
    expect(filmstrip.map(f => f.slotLabel)).toEqual(['F1', 'F2', 'F3', 'F4'])
    expect(filmstrip[0]!.stepIndex).toBeLessThan(7)

    // Inject intervention verdict at step 10 (`evaluateAtStep = 18`)
    state.mailbox = {
      requestId: 'req-s9',
      requestedAtStep: 9,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 0,
      triggerReason: 'pressure_fast',
      pressureAtTrigger: { fast: 0.85, slow: 0.55 },
      verdict: {
        classification: 'belief_trap_loop',
        confidence: 0.96,
        diagnosisSummary: 'Collapsing and expanding panel makes zero progress.',
        retractMemoryKeys: [],
        cooledTargetHint: { actionSignature: 'click:折叠面板' },
        selectedPlanId: 'plan-select-alternative-control',
        evidenceStepIndices: [7, 8, 9],
      },
      candidatePlans: [],
      filmstripSteps: [1, 7, 7, 8],
      latencyMs: 5,
    }
    consumeReflectionMailboxAtStage2({
      state,
      stepIndex: 10,
      observation: hubObs,
      memoryLedger: ledger,
    })

    // Step 10 briefly exits `hubObs` -> `collapsedTransientObs`, then Steps 11..18 sit right back inside `hubObs`!
    for (let s = 10; s <= 18; s++) {
      const before = s === 10 ? hubObs : (s === 11 ? collapsedTransientObs : hubObs)
      const after = s === 10 ? collapsedTransientObs : hubObs
      await recordStepAndMaybeScheduleReflection({
        state,
        sessionId: 'r0-align',
        gameId: 'sim',
        goal: 'Finish match.',
        goalMode: 'directed',
        runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
        hasSavedCheckpoints: false,
        stepIndex: s,
        beforeObservation: before,
        afterObservation: after,
        chosenPayload: {
          kind: 'act',
          action: { op: 'click', ref: 'e2' },
          targetKey: '候选甲',
          summary: 'click 候选甲',
        },
        uiChanged: s <= 11,
        canonicalProgress: false,
        memoryLedger: ledger,
        modelRegistry: modelReg,
      })
    }

    expect(state.emittedRecoveryEvents).toHaveLength(1)
    // Because agent bounced back and remained in `originHubId` at `evaluateAtStep=18`, MUST be `R0` (never false `R2`)!
    expect(state.emittedRecoveryEvents[0]!.outcomeGrade).toBe('R0')
  })

  it('enforces M8.1-4: tolerates local VLM <think> tags, null/empty optional fields, string confidence, and >600-char diagnosisSummary while counting genuine parse failures', async () => {
    const snapshot: MetaReflectorSnapshotInput = {
      requestId: 'local-vlm-1',
      sessionId: 'sess-1',
      gameId: 'sim',
      goal: 'Advance story.',
      goalMode: 'autonomous',
      timelineEpoch: 0,
      memoryRevisionAtRequest: 1,
      requestedAtStep: 24,
      triggerReason: 'strict_heartbeat',
      pressure: { stepScore: 0.1, fastPressure: 0.12, slowPressure: 0.08, windows: [] },
      recentEvidences: [],
      memoryLedgerSnapshot: createGenericMemoryLedger(),
      candidatePlans: [],
      filmstrip: [],
    }

    const overlongSummary = `Local model detailed reflection analysis: ${'稳步推进剧情对话阅读。'.repeat(70)}`
    const localQwenStyleOutput = [
      '<think>',
      'Let me inspect whether {"classification":"belief_trap_loop"} applies here.',
      'No, textNovelty is high every turn, so this is healthy_progress with null optional fields.',
      '</think>',
      '```json',
      JSON.stringify({
        classification: 'HEALTHY_PROGRESS',
        confidence: '0.94',
        diagnosisSummary: overlongSummary,
        falsifiedBeliefSummary: null,
        retractMemoryKeys: [null, ''],
        counterBeliefRule: null,
        cooledTargetHint: {
          focusedTarget: null,
          actionSignature: '   ',
        },
        selectedPlanId: null,
        recoveryHypothesis: '',
        evidenceStepIndices: null,
      }),
      '```',
    ].join('\n')

    const parsed = parseAndSanitizeMetaReflectionVerdict({
      rawOutput: localQwenStyleOutput,
      snapshot,
    })
    expect(parsed.classification).toBe('healthy_progress')
    expect(parsed.confidence).toBe(0.94)
    expect(parsed.diagnosisSummary.length).toBe(600)
    expect(parsed.falsifiedBeliefSummary).toBeUndefined()
    expect(parsed.counterBeliefRule).toBeUndefined()
    expect(parsed.cooledTargetHint).toBeUndefined()
    expect(parsed.selectedPlanId).toBeUndefined()
    expect(parsed.retractMemoryKeys).toEqual([])
    expect(parsed.evidenceStepIndices).toEqual([])

    // Also test incomplete `counterBeliefRule` missing `title` (derives title) when valid `[0, 1]` numeric `confidence` and `diagnosisSummary` are present
    const partialRuleVerdict = parseAndSanitizeMetaReflectionVerdict({
      rawOutput: JSON.stringify({
        classification: 'belief_trap_loop',
        confidence: 0.94,
        diagnosisSummary: 'Repeated cancel button does not submit.',
        falsifiedBeliefSummary: 'Repeated cancel button does not submit.',
        counterBeliefRule: {
          title: null,
          summary: 'Click the primary confirm button inside the active panel instead of collapsing.',
          scope: null,
        },
      }),
      snapshot,
    })
    expect(partialRuleVerdict.confidence).toBe(0.94)
    expect(partialRuleVerdict.counterBeliefRule?.title).toContain('Click the primary confirm button')
    expect(partialRuleVerdict.counterBeliefRule?.scope).toBeUndefined()

    // Out-of-range numeric `confidence` (> 1) on an intervention classification downgrades to `insufficient_evidence` (`V1-01`)
    const outOfRangeIntervention = parseAndSanitizeMetaReflectionVerdict({
      rawOutput: JSON.stringify({
        classification: 'belief_trap_loop',
        confidence: 1.4,
        diagnosisSummary: 'Out-of-range confidence must not trigger retractions.',
      }),
      snapshot,
    })
    expect(outOfRangeIntervention.classification).toBe('insufficient_evidence')

    // Verify `reflectorParseFailures` increments cleanly when reflector returns non-JSON garbage
    const supState = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'strict-heartbeat',
    })
    const brokenReg = createAgentModelAdapterRegistry()
    brokenReg.register(agentModelAdapterRegistration({
      componentId: 'broken-local-reflector',
      roles: ['reflector'],
      priority: 100,
      implementation: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'broken',
          latencyMs: 2,
          output: '<think>truncated without closing brace...',
        }),
      },
    }))

    const dummyObs: AtomicSurfaceObservation = {
      observationId: 'd1',
      surfaceHash: 'h1',
      surfaceMode: 'pixel',
      viewport: { width: 480, height: 320 },
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [],
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
    }
    await recordStepAndMaybeScheduleReflection({
      state: supState,
      sessionId: 'parse-fail-test',
      gameId: 'sim',
      goal: 'Explore.',
      goalMode: 'autonomous',
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
      hasSavedCheckpoints: false,
      stepIndex: 24,
      beforeObservation: dummyObs,
      afterObservation: dummyObs,
      chosenPayload: {
        kind: 'act',
        action: { op: 'wait', ms: 500 },
        summary: 'wait(500ms)',
      },
      uiChanged: false,
      canonicalProgress: false,
      memoryLedger: createGenericMemoryLedger(),
      modelRegistry: brokenReg,
      awaitInFlightForDeterministicCalibration: true,
    })
    expect(supState.reflectorParseFailures).toBe(1)
    expect(supState.inFlight).toBe(false)
  })
})
