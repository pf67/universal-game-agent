import type {
  AtomicSurfaceObservation,
  GameValidationProfile,
  RunPolicy,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  buildAuthoritativeObservationSnapshot,
  buildEpistemicAdvisoryPromptBlock,
  buildMetaReflectorPrompt,
  computeGenericTextDigest,
  consumeReflectionMailboxAtStage2,
  createCanonicalProgressState,
  createEpistemicSupervisor,
  createGenericMemoryLedger,
  createReflectionSupervisorState,
  detectGenericModalPanelState,
  enumerateSafeRecoveryPlans,
  formatCanonicalProgressAdvisory,
  projectBoundedObservationForEpistemicSandbox,
  projectNumericHudResourcesFromObservation,
  resolveRunPolicy,
  runAtomicGameAgentSession,
  upsertLearnedRule,
  upsertMemoryFact,
} from '../src'

function makeBaseObs(overrides: Partial<AtomicSurfaceObservation> = {}): AtomicSurfaceObservation {
  const hash = overrides.surfaceHash ?? computeGenericTextDigest(JSON.stringify(overrides.visibleTextBlocks ?? ['default']))
  return {
    observationId: overrides.observationId ?? `obs-${hash}`,
    surfaceHash: hash,
    surfaceMode: overrides.surfaceMode ?? 'dom',
    url: overrides.url ?? 'https://mock.local/game',
    title: overrides.title ?? 'Mock Game',
    viewport: overrides.viewport ?? { width: 1280, height: 720 },
    hasCanvas: overrides.hasCanvas ?? false,
    hasActiveDialog: overrides.hasActiveDialog ?? false,
    visibleTextBlocks: overrides.visibleTextBlocks ?? [],
    elements: overrides.elements ?? [],
    capturedAt: '2026-12-14T00:00:00.000Z',
    evidenceRefs: overrides.evidenceRefs ?? ['ev:1'],
    ...(overrides.layerV2 ? { layerV2: overrides.layerV2 } : {}),
    ...(overrides.diffFromPrevious ? { diffFromPrevious: overrides.diffFromPrevious } : {}),
    ...(overrides.frameMetrics ? { frameMetrics: overrides.frameMetrics } : {}),
  }
}

function makeCampaignPolicy(caps: ('epistemic.search' | 'epistemic.consult')[] = ['epistemic.search', 'epistemic.consult']): RunPolicy {
  return resolveRunPolicy({
    knowledge: 'none',
    checkpoint: 'recovery',
    crossEpisodeMemory: 'read_write',
    campaign: { enabled: true, maxActions: 100 },
    epistemic: {
      mode: 'on_impasse',
      capabilities: caps,
      maxConcurrentRequests: 1,
      maxRequestsPerCampaign: 4,
      escalationCooldownSteps: 6,
      allowVisualEvidence: true,
      persistVerifiedKnowledge: true,
    },
  })
}

const GENERIC_PROFILE: GameValidationProfile = {
  profileId: 'm14-1-generic',
  gameId: 'm14_1_generic',
  displayName: 'M14-1 Generic Test Surface',
  entryUrl: 'https://mock.local/game',
  goal: 'Complete the mission safely.',
  safetyPolicy: { forbiddenTextPatterns: [] },
}

describe('m14-1A: generic numeric HUD resource projector and micro-step survival interrupt', () => {
  it('projects cross-genre survival, action, and currency HUD readings while rejecting waves, stages, scores, pages, timestamps, and enemy HP', () => {
    const obs = makeBaseObs({
      visibleTextBlocks: [
        {
          region: 'hud',
          text: 'Wave 2/10 | Stage 1/4 | Turn 3 | Score: 850 | Defeated: 4/10 | Page 1/3 | 1 / 1 | 16:57 | 23:15 | 2026-12-14 | FPS: 60 | Base HP: 3/3 | DP: 22 | Gold: 150',
        },
        {
          region: 'status',
          text: '波次 2/5 | 关卡 1/3 | 回合 4 | 分数: 99 | 歼敌 4/10 | 第1页 | 威信：4/5 | 部署费用: 18 | Enemy HP: 12/100 | Boss HP: 500/500 | 敌方生命: 30/50',
        },
        {
          region: 'party',
          text: '20/50 HP | PP: 15/20 | Integrity: 75% | Skill Charge: 100%',
        },
      ],
      elements: [
        // Scalar fallback for Base HP should lose deduplication against HUD `Base HP: 3/3`
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Base HP: 3', disabled: false, bbox: { x: 10, y: 10, width: 90, height: 24 } },
        // Navigation link should be ignored
        { ref: 'e2', source: 'dom', role: 'link', tag: 'a', name: 'HP: 999/999', disabled: false, inNavigation: true, bbox: { x: 10, y: 0, width: 90, height: 24 } },
      ],
    })

    const projected = projectNumericHudResourcesFromObservation(obs)
    const byKey = new Map(projected.map(item => [item.canonicalKey, item]))

    expect(byKey.get('base_hp')).toMatchObject({
      channelId: 'base_hp',
      value: 3,
      capacity: 3,
      depletionConsequence: 'terminal_failure',
      role: 'survival',
      depletionEffect: 'terminal_risk',
    })
    expect(byKey.get('hp')).toMatchObject({
      channelId: 'hp',
      value: 20,
      capacity: 50,
      depletionConsequence: 'terminal_failure',
      role: 'survival',
    })
    expect(byKey.get('credibility')).toMatchObject({
      channelId: 'credibility',
      value: 4,
      capacity: 5,
      depletionConsequence: 'terminal_failure',
      role: 'survival',
    })
    expect(byKey.get('integrity')).toMatchObject({
      channelId: 'integrity',
      value: 75,
      capacity: 100,
      depletionConsequence: 'terminal_failure',
    })
    expect(byKey.get('dp')).toMatchObject({
      channelId: 'dp',
      value: 22,
      depletionConsequence: 'action_disabled',
      role: 'action',
      refreshScope: 'encounter',
    })
    expect(byKey.get('pp')).toMatchObject({
      channelId: 'pp',
      value: 15,
      capacity: 20,
      depletionConsequence: 'action_disabled',
      role: 'action',
    })
    expect(byKey.get('charge')).toMatchObject({
      channelId: 'charge',
      value: 100,
      capacity: 100,
      depletionConsequence: 'action_disabled',
    })
    expect(byKey.get('gold')).toMatchObject({
      channelId: 'gold',
      value: 150,
      depletionConsequence: 'currency',
      role: 'stock',
    })

    // Non-resource counters MUST NEVER appear
    expect(projected.map(p => p.canonicalKey).sort()).toEqual([
      'base_hp',
      'charge',
      'credibility',
      'dp',
      'gold',
      'hp',
      'integrity',
      'pp',
    ])
  })

  it('clears logisticsDegradedReason with real safetyMargin from plain HUD text and interrupts multi-step macros mid-flight on live HUD HP drop without custom observer', async () => {
    let baseHp = 3
    let seq = 0
    const executedRefs: string[] = []

    const makeHudObs = (changed = true): AtomicSurfaceObservation => {
      seq += 1
      return makeBaseObs({
        observationId: `td-hud-${seq}`,
        surfaceHash: `td-hud-hp${baseHp}-s${seq}`,
        visibleTextBlocks: [
          { region: 'hud', text: `Wave 1/5 | Base HP: ${baseHp}/3 | DP: 22` },
        ],
        elements: [
          { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Deploy Vanguard', disabled: false, bbox: { x: 40, y: 200, width: 140, height: 36 } },
          { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Deploy Archer', disabled: false, bbox: { x: 200, y: 200, width: 140, height: 36 } },
          { ref: 'e3', source: 'dom', role: 'button', tag: 'button', name: 'Start Wave', disabled: false, bbox: { x: 360, y: 200, width: 140, height: 36 } },
        ],
        ...(changed ? { diffFromPrevious: { changed: true, addedElements: [], removedElements: [], changedElements: [], addedTextSnippets: [] } } : {}),
      })
    }

    const seededLedger = createGenericMemoryLedger()
    seededLedger.macros.deploy_combo = {
      macroId: 'deploy_combo',
      name: 'Deploy Combo',
      description: 'Three-step deployment macro',
      steps: [
        { op: 'click', nameIncludes: 'Deploy Vanguard' },
        { op: 'click', nameIncludes: 'Deploy Archer', optional: true },
        { op: 'click', nameIncludes: 'Start Wave' },
      ],
      usageCount: 0,
      verifiedCount: 0,
      updatedAtStep: 0,
    }

    // Run 1: Healthy `Base HP: 3/3 | DP: 22` populates real channels & finite positive `safetyMargin`!
    const healthyRes = await runAtomicGameAgentSession({
      profile: GENERIC_PROFILE,
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeHudObs(false),
        executeAction: async () => ({
          dispatched: true,
          actionSummary: 'click Deploy Vanguard',
          afterObservation: makeHudObs(true),
          evidenceRefs: ['ev:healthy-1'],
        }),
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock',
          model: 'mock',
          latencyMs: 1,
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Deploy.' }),
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      runPolicy: makeCampaignPolicy(),
      tuning: { promptMode: 'v3.2' },
    })

    expect(healthyRes.logisticsDegradedReason).toBeUndefined()
    expect(Object.keys(healthyRes.logisticsStateSnapshot?.channels ?? {}).sort()).toEqual(['base_hp', 'dp'])
    expect(healthyRes.lastLogisticsDecision?.mode).toBe('normal')
    expect(typeof healthyRes.lastLogisticsDecision?.safetyMargin).toBe('number')
    expect(healthyRes.lastLogisticsDecision?.safetyMargin as number).toBeGreaterThan(0.5)

    // Run 2: Live HUD `Base HP` collapses from `3/3` -> `0/3` during micro-step 1 of `deploy_combo` (zero custom observer, zero semantic probes!)
    baseHp = 3
    seq = 0
    executedRefs.length = 0
    const interruptRes = await runAtomicGameAgentSession({
      profile: GENERIC_PROFILE,
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => makeHudObs(false),
        executeAction: async ({ action }) => {
          if (action.op === 'click' && action.ref) {
            executedRefs.push(action.ref)
            if (action.ref === 'e1')
              baseHp = 0
          }
          return {
            dispatched: true,
            actionSummary: action.op === 'click' ? `click ${action.ref ?? 'xy'}` : action.op,
            afterObservation: makeHudObs(true),
            evidenceRefs: [`ev:micro-${seq}`],
          }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock',
          model: 'mock',
          latencyMs: 1,
          output: JSON.stringify({ mode: 'run_macro', macroId: 'deploy_combo', goalStatus: 'in_progress', rationale: 'Run deploy combo.' }),
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      runPolicy: makeCampaignPolicy(),
      initialMemoryLedger: seededLedger,
      tuning: { promptMode: 'v3.2' },
    })

    expect(interruptRes.logisticsDegradedReason).toBeUndefined()
    expect(executedRefs).toEqual(['e1'])
  })
})

describe('m14-1B: [Epistemic Advisory] strictly v3.2-only, read-only, and adapter-accurate', () => {
  it('never emits on v1..v3.1, stays silent before stall or under preemption/cooldown, and emits exact tool guidance on v3.2 stall with zero quota consumption', () => {
    const supervisor = createEpistemicSupervisor({
      initialTimelineId: 'tl-test',
      initialTimelineEpoch: 0,
      initialStep: 10,
    })
    const policyBoth = makeCampaignPolicy(['epistemic.search', 'epistemic.consult'])
    const baseParams = {
      runPolicy: policyBoth,
      epistemicSupervisor: supervisor,
      hasSearchAdapter: true,
      hasMentorAdapter: true,
      timelineId: 'tl-test',
      timelineEpoch: 0,
      stepIndex: 10,
      goalId: 'goal-puzzle',
      goalInstanceId: 'inst-puzzle-1',
      frontierFingerprint: 'scene-vault',
      consecutiveNonProgressSteps: 3,
      isPreemptedBySurvivalOrLogisticsOrTerminal: false,
      isDarkFrame: false,
    }

    // 1. Strict byte-freeze on v1..v3.1
    for (const frozenMode of ['v1-sft-compat', 'v2-structured', 'v2.1', 'v2.2', 'v3.0', 'v3.1'] as const) {
      expect(buildEpistemicAdvisoryPromptBlock({ ...baseParams, promptMode: frozenMode })).toBeUndefined()
    }

    // 2. Silent when not stalled, preempted, on cooldown, or already called this turn
    expect(buildEpistemicAdvisoryPromptBlock({ ...baseParams, promptMode: 'v3.2', consecutiveNonProgressSteps: 2 })).toBeUndefined()
    expect(buildEpistemicAdvisoryPromptBlock({ ...baseParams, promptMode: 'v3.2', isPreemptedBySurvivalOrLogisticsOrTerminal: true })).toBeUndefined()
    expect(buildEpistemicAdvisoryPromptBlock({ ...baseParams, promptMode: 'v3.2', lastExternalResearchStep: 8 })).toBeUndefined()
    expect(buildEpistemicAdvisoryPromptBlock({ ...baseParams, promptMode: 'v3.2', scratchpad: ['Tool [epistemic.consult] => ok'] })).toBeUndefined()

    // 3. Emits on v3.2 stall preferring `epistemic.consult` when mentor + search are wired
    const bothBlock = buildEpistemicAdvisoryPromptBlock({ ...baseParams, promptMode: 'v3.2' })
    expect(bothBlock).toContain('[Epistemic Advisory]')
    expect(bothBlock).toContain('epistemic.consult')
    expect(bothBlock).toContain('epistemic.search')
    expect(bothBlock).toContain('"capability":"epistemic.consult"')
    expect(supervisor.sandbox.getCampaignRequestsUsed()).toBe(0)

    // 4. Emits ONLY `epistemic.search` when mentor adapter is absent
    const searchOnlyBlock = buildEpistemicAdvisoryPromptBlock({
      ...baseParams,
      promptMode: 'v3.2',
      hasMentorAdapter: false,
    })
    expect(searchOnlyBlock).toContain('[Epistemic Advisory]')
    expect(searchOnlyBlock).toContain('epistemic.search')
    expect(searchOnlyBlock).not.toContain('epistemic.consult')
    expect(searchOnlyBlock).toContain('"capability":"epistemic.search"')

    // 5. Also triggers on recent Meta-Reflection alert even before 3 non-progress steps
    const reflectedBlock = buildEpistemicAdvisoryPromptBlock({
      ...baseParams,
      promptMode: 'v3.2',
      consecutiveNonProgressSteps: 1,
      recentlyTriggeredReflection: true,
    })
    expect(reflectedBlock).toContain('[Epistemic Advisory]')
    expect(supervisor.sandbox.getCampaignRequestsUsed()).toBe(0)
  })

  it('injects [Epistemic Advisory] in v3.2 session prompts during real stall while leaving v3.1 prompts strictly unchanged', async () => {
    const runWithPromptMode = async (promptMode: 'v3.1' | 'v3.2') => {
      const capturedUserPrompts: string[] = []
      const stuckObs = makeBaseObs({
        observationId: 'stuck-1',
        surfaceHash: 'stuck-same-hash',
        visibleTextBlocks: [{ region: 'main', text: 'Sealed gate with rune slots.' }],
        elements: [
          { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Push Gate', disabled: false, bbox: { x: 20, y: 120, width: 120, height: 36 } },
          { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Pull Lever', disabled: false, bbox: { x: 160, y: 120, width: 120, height: 36 } },
        ],
      })
      const stubMentor = {
        componentId: 'test-mentor',
        model: 'test-mentor-model',
        consult: async () => {
          throw new Error('Should not be called during passive advisory test')
        },
      }
      await runAtomicGameAgentSession({
        profile: GENERIC_PROFILE,
        driver: {
          capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
          observe: async () => stuckObs,
          executeAction: async () => ({
            dispatched: true,
            actionSummary: 'click Push Gate',
            afterObservation: stuckObs,
            evidenceRefs: ['ev:stuck'],
          }),
        },
        modelAdapter: {
          invoke: async (inv) => {
            capturedUserPrompts.push(inv.input.user)
            return {
              requestId: inv.requestId,
              adapterId: 'mock',
              model: 'mock',
              latencyMs: 1,
              output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Try gate.' }),
            }
          },
        },
        arm: 'airi-tiered-full',
        maxSteps: 4,
        campaignMode: true,
        runPolicy: makeCampaignPolicy(['epistemic.consult']),
        epistemicMentorAdapter: stubMentor,
        tuning: { promptMode },
      })
      return capturedUserPrompts
    }

    const v32Prompts = await runWithPromptMode('v3.2')
    expect(v32Prompts[0]).not.toContain('[Epistemic Advisory]')
    expect(v32Prompts[3]).toContain('[Epistemic Advisory]')
    expect(v32Prompts[3]).toContain('epistemic.consult')

    const v31Prompts = await runWithPromptMode('v3.1')
    expect(v31Prompts.some(p => p.includes('[Epistemic Advisory]'))).toBe(false)
  })
})

describe('m14-1C: forced_submission_modal detection, advisory, and stale exit-constraint invalidation', () => {
  const makeCanvasMandatorySubmitObs = (): AtomicSurfaceObservation => makeBaseObs({
    observationId: 'mandatory-canvas',
    surfaceHash: 'mandatory-canvas-hash',
    surfaceMode: 'mixed',
    hasCanvas: true,
    hasActiveDialog: false,
    visibleTextBlocks: [
      { region: 'bottom_dialog', text: 'Select the matching item and submit it.' },
    ],
    elements: [
      { ref: 'e1', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: '类别A', disabled: false, bbox: { x: 340, y: 20, width: 80, height: 50 } },
      { ref: 'e2', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: '类别B', disabled: false, bbox: { x: 480, y: 20, width: 80, height: 50 } },
      { ref: 'e7', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: '出示', disabled: false, bbox: { x: 850, y: 310, width: 180, height: 60 } },
      { ref: 'd1', source: 'detector', role: 'button', tag: 'visual-icon', name: 'top-left icon control', disabled: false, bbox: { x: 12, y: 12, width: 52, height: 52 } },
      { ref: 'd2', source: 'detector', role: 'button', tag: 'visual-icon', name: 'grid item slot #1', disabled: false, bbox: { x: 660, y: 420, width: 88, height: 88 } },
      { ref: 'd3', source: 'detector', role: 'button', tag: 'visual-icon', name: 'grid item slot #2', disabled: false, bbox: { x: 770, y: 420, width: 88, height: 88 } },
      { ref: 'd4', source: 'detector', role: 'button', tag: 'visual-icon', name: 'grid item slot #3', disabled: false, bbox: { x: 880, y: 420, width: 88, height: 88 } },
    ],
  })

  it('distinguishes forced_submission_modal from dismissible inspection panels across canvas and DOM surfaces', () => {
    const mandatoryCanvas = makeCanvasMandatorySubmitObs()
    const detectedCanvas = detectGenericModalPanelState(mandatoryCanvas)
    expect(detectedCanvas.panelKind).toBe('forced_submission_modal')
    expect(detectedCanvas.primarySubmitControls).toEqual(['出示'])
    expect(detectedCanvas.hasDismissControl).toBe(false)
    expect(detectedCanvas.advisoryLine).toContain('[Modal State: forced_submission_modal]')

    // Adding a close/dismiss icon immediately downgrades to `none`
    const optionalInspection = makeBaseObs({
      ...mandatoryCanvas,
      elements: [
        ...mandatoryCanvas.elements,
        { ref: 'd9', source: 'detector', role: 'button', tag: 'visual-icon', name: 'top-right close/dismiss icon', disabled: false, bbox: { x: 1200, y: 12, width: 48, height: 48 } },
      ],
    })
    expect(detectGenericModalPanelState(optionalInspection).panelKind).toBe('none')

    // DOM mandatory modal with selectable buttons + Submit + NO Cancel/Close
    const mandatoryDom = makeBaseObs({
      hasActiveDialog: true,
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Option Alpha', disabled: false, inDialog: true, bbox: { x: 100, y: 200, width: 120, height: 40 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Option Beta', disabled: false, inDialog: true, bbox: { x: 240, y: 200, width: 120, height: 40 } },
        { ref: 'e3', source: 'dom', role: 'button', tag: 'button', name: 'Confirm', disabled: false, inDialog: true, bbox: { x: 180, y: 300, width: 100, height: 40 } },
      ],
    })
    expect(detectGenericModalPanelState(mandatoryDom).panelKind).toBe('forced_submission_modal')

    // DOM modal with Cancel button -> NOT forced_submission_modal
    const cancellableDom = makeBaseObs({
      ...mandatoryDom,
      elements: [
        ...mandatoryDom.elements,
        { ref: 'e4', source: 'dom', role: 'button', tag: 'button', name: 'Cancel', disabled: false, inDialog: true, bbox: { x: 300, y: 300, width: 100, height: 40 } },
      ],
    })
    expect(detectGenericModalPanelState(cancellableDom).panelKind).toBe('none')
  })

  it('invalidates stale exit/close MRS constraints while preserving non-conflicting rules, suppresses close plans in Reflector, and guides Progress Advisory', () => {
    const mandatoryObs = makeCanvasMandatorySubmitObs()

    // 1. Progress Advisory directs submitting instead of claiming reversible panel toggling
    const progState = {
      ...createCanonicalProgressState(6),
      consecutiveNonProgressSteps: 4,
      consecutiveReversibleInspectionSteps: 2,
    }
    const advisory = formatCanonicalProgressAdvisory(progState, mandatoryObs)
    expect(advisory).toContain('mandatory selection/submission modal')
    expect(advisory).toContain('出示')
    expect(advisory).not.toContain('toggling reversible UI/detail panels')

    // 2. Stage 2 Meta-Reflection invalidates stale close-panel MRS rule while keeping factual/safety rules intact
    let ledger = createGenericMemoryLedger()
    ledger = upsertLearnedRule(ledger, {
      ruleId: 'mrs_constraint_s250',
      title: 'Exit inventory panel',
      summary: '当前处于弹窗界面，需点击右上角关闭按钮退出该界面。',
      sourceRef: 'meta-reflection:s250',
      lifetime: 'episode',
      verifiedCount: 1,
    })
    ledger = upsertLearnedRule(ledger, {
      ruleId: 'mrs_constraint_s210',
      title: 'Safety rule',
      summary: '严禁点击系统菜单中的保存或读取按钮。',
      sourceRef: 'meta-reflection:s210',
      lifetime: 'episode',
      verifiedCount: 1,
    })
    ledger = upsertMemoryFact(ledger, {
      key: 'clue_timestamp',
      scope: 'narrative',
      fact: '事件发生于16:57。',
      stepIndex: 50,
    })

    const mrsState = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
    })
    mrsState.mailbox = {
      requestId: 'req-mrs-forced',
      requestedAtStep: 300,
      timelineEpoch: 0,
      memoryRevisionAtRequest: ledger.revision,
      triggerReason: 'fast_pressure',
      pressureAtTrigger: { fast: 0.85, slow: 0.4 },
      verdict: {
        classification: 'belief_trap_loop',
        confidence: 0.9,
        diagnosisSummary: '反复在面板内停滞，尝试退出当前面板。',
        retractMemoryKeys: [],
        selectedPlanId: 'plan-inspect-or-backtrack',
        counterBeliefRule: {
          title: 'Close modal panel',
          summary: '点击关闭按钮退出该界面以返回对话流程。',
        },
        evidenceStepIndices: [],
      },
      candidatePlans: [],
      filmstripSteps: [],
      latencyMs: 5,
    }

    const stage2 = consumeReflectionMailboxAtStage2({
      state: mrsState,
      stepIndex: 301,
      observation: mandatoryObs,
      memoryLedger: ledger,
    })

    // Stale close rule retracted; non-conflicting safety rule & factual clue preserved; incoming close counter-rule suppressed!
    expect(stage2.persistedLedger.rules.mrs_constraint_s250).toBeUndefined()
    expect(stage2.persistedLedger.rules.mrs_constraint_s301).toBeUndefined()
    expect(stage2.persistedLedger.rules.mrs_constraint_s210).toBeDefined()
    expect(stage2.persistedLedger.facts.clue_timestamp).toBeDefined()

    // 3. Reflector plan enumeration omits `plan-inspect-or-backtrack` and prompt explicitly flags `forced_submission_modal`
    const plans = enumerateSafeRecoveryPlans({
      latestSketch: mrsState.currentStepSketch!,
      runPolicy: makeCampaignPolicy(),
      hasSavedCheckpoints: false,
      goalMode: 'autonomous',
      modalPanelKind: 'forced_submission_modal',
    })
    expect(plans.some(p => p.planId === 'plan-inspect-or-backtrack')).toBe(false)

    const refPrompt = buildMetaReflectorPrompt({
      requestId: 'req-ref-1',
      sessionId: 'sess-1',
      gameId: 'generic',
      goal: 'Advance',
      goalMode: 'autonomous',
      timelineEpoch: 0,
      memoryRevisionAtRequest: 1,
      requestedAtStep: 301,
      triggerReason: 'fast_pressure',
      pressure: { stepScore: 0.8, fastPressure: 0.8, slowPressure: 0.4, windows: [] },
      recentEvidences: [],
      memoryLedgerSnapshot: ledger,
      modalPanelKind: 'forced_submission_modal',
      candidatePlans: plans,
      filmstrip: [],
    })
    expect(refPrompt.user).toContain('Modal State: forced_submission_modal')
  })

  it('injects [Modal State: forced_submission_modal] strictly in v3.2 and keeps v1/v3.1 prompts untouched', async () => {
    const mandatoryObs = makeCanvasMandatorySubmitObs()
    const runPromptCapture = async (promptMode: 'v1-sft-compat' | 'v3.1' | 'v3.2') => {
      let seenUser = ''
      await runAtomicGameAgentSession({
        profile: GENERIC_PROFILE,
        driver: {
          capabilities: { driverId: 'desktop-win32', clockModel: 'realtime_canvas', inputModes: ['pointer'], nativeLayers: ['image', 'elements'] },
          observe: async () => mandatoryObs,
          executeAction: async () => ({
            dispatched: true,
            actionSummary: 'click 出示',
            afterObservation: mandatoryObs,
            evidenceRefs: ['ev:act'],
          }),
        },
        modelAdapter: {
          invoke: async (inv) => {
            seenUser = inv.input.user
            return {
              requestId: inv.requestId,
              adapterId: 'mock',
              model: 'mock',
              latencyMs: 1,
              output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e7' }, goalStatus: 'in_progress', rationale: 'Submit.' }),
            }
          },
        },
        arm: 'airi-tiered-full',
        maxSteps: 1,
        tuning: { promptMode },
      })
      return seenUser
    }

    expect(await runPromptCapture('v3.2')).toContain('[Modal State: forced_submission_modal]')
    expect(await runPromptCapture('v3.1')).not.toContain('[Modal State: forced_submission_modal]')
    expect(await runPromptCapture('v1-sft-compat')).not.toContain('[Modal State: forced_submission_modal]')
  })
})

describe('m14-2: bounded epistemic observation projection (Bug #2) and cp-0 HUD logistics preservation (Bug #1)', () => {
  it('projects a 700-element web board safely into EpistemicSupervisor without throwing max_array_length_exceeded', async () => {
    const hugeElements = Array.from({ length: 700 }, (_, i) => ({
      ref: `e${i + 1}`,
      source: 'dom' as const,
      role: i < 150 ? 'button' : 'listitem',
      tag: i < 150 ? 'button' : 'div',
      name: i < 150 ? `Playable Card ${i + 1}` : `Board Slot ${i + 1}`,
      disabled: i >= 220,
      inNavigation: i >= 150 && i < 220,
      bbox: { x: (i % 10) * 100, y: Math.floor(i / 10) * 40, width: 90, height: 32 },
    }))
    const hugeTextBlocks = [
      { region: 'hud', text: 'Base HP: 3/3 | DP: 22 | Score: 4' },
      ...Array.from({ length: 599 }, (_, i) => ({
        region: 'card_list',
        text: `Catalog entry #${i + 1}`,
      })),
    ]
    const hugeOcrBlocks = Array.from({ length: 600 }, (_, i) => ({
      blockId: `ocr-${i + 1}`,
      text: `OCR token ${i + 1}`,
      isNew: false,
      confidence: 0.9,
      zone: 'center_stage' as const,
      bbox: [0.1, 0.1, 0.2, 0.2] as [number, number, number, number],
    }))
    const hugeEvidenceRefs = Array.from({ length: 600 }, (_, i) => `ev:${i + 1}`)

    const hugeObs = makeBaseObs({
      observationId: 'huge-board-1',
      surfaceHash: 'huge-board-hash-1',
      url: 'https://mock.local/table/1',
      title: 'Complex Strategy Board',
      viewport: { width: 1600, height: 1000 },
      visibleTextBlocks: hugeTextBlocks,
      elements: hugeElements,
      evidenceRefs: hugeEvidenceRefs,
      screenshotBase64: 'A'.repeat(2048),
      layerV2: {
        sceneKey: 'table_active',
        semantic: { 'resource:base_hp.current': 3, 'resource:base_hp.capacity': 3 },
        ocrBlocks: hugeOcrBlocks,
      },
    })

    const projected = projectBoundedObservationForEpistemicSandbox(hugeObs, 'obs:huge:s1')
    expect(projected.elements.length).toBeLessThanOrEqual(256)
    expect(projected.elements[0]?.name).toBe('Playable Card 1')
    expect(projected.visibleTextBlocks.length).toBeLessThanOrEqual(64)
    expect(projected.visibleTextBlocks[0]?.text).toContain('Base HP: 3/3')
    expect(projected.evidenceRefs.length).toBeLessThanOrEqual(64)
    expect(projected.layerV2?.ocrBlocks?.length).toBeLessThanOrEqual(64)
    expect(projected.layerV2?.semantic?.['resource:base_hp.current']).toBe(3)
    expect(projected.screenshotBase64).toBeUndefined()

    const supervisor = createEpistemicSupervisor({
      initialTimelineId: 'tl-huge',
      initialTimelineEpoch: 0,
      initialStep: 1,
    })
    const beforeSnap = buildAuthoritativeObservationSnapshot({
      observation: hugeObs,
      currentSceneKey: 'table_active',
      timelineId: 'tl-huge',
      timelineEpoch: 0,
      stepIndex: 1,
      evidenceId: 'obs:huge:s1:before',
    })
    expect(() => supervisor.sandbox.recordTrustedObservation(beforeSnap)).not.toThrow()

    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-huge-1',
      stepIndex: 1,
      timelineId: 'tl-huge',
      timelineEpoch: 0,
      beforeObservationId: 'obs:huge:s1:before',
      actionOp: 'click',
      targetRef: 'e1',
    })

    const afterSnap = buildAuthoritativeObservationSnapshot({
      observation: { ...hugeObs, surfaceHash: 'huge-board-hash-2' },
      currentSceneKey: 'table_active',
      timelineId: 'tl-huge',
      timelineEpoch: 0,
      stepIndex: 1,
      evidenceId: 'obs:huge:s1:after',
    })
    expect(() => supervisor.sandbox.recordTrustedProbeOutcomeAndDispatch({
      dispatch: {
        receiptId: 'tx-huge-1',
        stepIndex: 1,
        timelineId: 'tl-huge',
        timelineEpoch: 0,
        beforeObservationId: 'obs:huge:s1:before',
        afterObservationId: 'obs:huge:s1:after',
        actionOp: 'click',
        targetRef: 'e1',
        dispatched: true,
      },
      afterObservation: afterSnap,
    })).not.toThrow()

    // Full session round-trip with a 700-element afterObservation under active epistemicSupervisor
    const res = await runAtomicGameAgentSession({
      profile: GENERIC_PROFILE,
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => hugeObs,
        executeAction: async () => ({
          dispatched: true,
          actionSummary: 'click Playable Card 1',
          afterObservation: { ...hugeObs, observationId: 'huge-board-2', surfaceHash: 'huge-board-hash-2' },
          evidenceRefs: ['tx-huge-sess'],
        }),
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock',
          model: 'mock',
          latencyMs: 1,
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Play card.' }),
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      runPolicy: makeCampaignPolicy(['epistemic.search', 'epistemic.consult']),
      tuning: { promptMode: 'v3.2' },
    })

    expect(res.steps).toBe(1)
    expect(res.receiptClosureRate).toBe(1)
  })

  it('seeds initial HUD resource channels into cp-0 before capture and never falsely reports no_resource_channels_observed after end-of-session rollback', async () => {
    let phase: 'init' | 'mid' | 'loss' = 'init'
    let cpSeq = 0
    const savedPhases = new Map<string, 'init' | 'mid' | 'loss'>()

    const makePhaseObs = (): AtomicSurfaceObservation => {
      if (phase === 'init') {
        return makeBaseObs({
          observationId: 'cp0-init',
          surfaceHash: 'cp0-init-hash',
          visibleTextBlocks: [{ region: 'hud', text: 'OUTCOME: ONGOING | Wave: 1 / 3 | Base HP: 3 / 3 | DP: 12' }],
          elements: [
            { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Advance Wave', disabled: false, bbox: { x: 20, y: 120, width: 120, height: 36 } },
            { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Hold Line', disabled: false, bbox: { x: 160, y: 120, width: 120, height: 36 } },
          ],
        })
      }
      if (phase === 'mid') {
        return makeBaseObs({
          observationId: 'cp0-mid',
          surfaceHash: 'cp0-mid-hash',
          visibleTextBlocks: [{ region: 'hud', text: 'OUTCOME: ONGOING | Wave: 1 / 3 | Base HP: 2 / 3 | DP: 24 | Skill Charge: 40%' }],
          elements: [
            { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Advance Wave', disabled: false, bbox: { x: 20, y: 120, width: 120, height: 36 } },
            { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Hold Line', disabled: false, bbox: { x: 160, y: 120, width: 120, height: 36 } },
          ],
        })
      }
      return makeBaseObs({
        observationId: 'cp0-loss',
        surfaceHash: 'cp0-loss-hash',
        visibleTextBlocks: [{ region: 'hud', text: 'OUTCOME: LOSS | Wave: 1 / 3 | Base HP: 0 / 3 | DP: 26' }],
        elements: [
          { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Retry', disabled: false, bbox: { x: 20, y: 120, width: 120, height: 36 } },
        ],
      })
    }

    const res = await runAtomicGameAgentSession({
      profile: {
        ...GENERIC_PROFILE,
        evaluator: {
          terminalPatterns: {
            loss: ['OUTCOME:\\s*LOSS'],
          },
        },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
          checkpoint: { maxSlots: 4, supportsBranchTree: true },
        },
        observe: async () => makePhaseObs(),
        executeAction: async () => {
          phase = phase === 'init' ? 'mid' : 'loss'
          return {
            dispatched: true,
            actionSummary: 'click Advance Wave',
            afterObservation: makePhaseObs(),
            evidenceRefs: [`ev:${phase}`],
          }
        },
        checkpoint: async (label) => {
          cpSeq += 1
          const slotId = `cp-${cpSeq}`
          savedPhases.set(slotId, phase)
          return { slotId, label, savedAt: '2026-12-14T00:00:00.000Z' }
        },
        restore: async (slotId) => {
          phase = savedPhases.get(slotId) ?? 'init'
          return { observation: makePhaseObs() }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock',
          model: 'mock',
          latencyMs: 1,
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Advance.' }),
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      campaignMode: true,
      autoInitialRecoveryCheckpoint: true,
      runPolicy: makeCampaignPolicy(),
      tuning: { promptMode: 'v3.2' },
    })

    expect(res.checkpointsSaved).toBeGreaterThanOrEqual(1)
    expect(res.restoresUsed).toBeGreaterThanOrEqual(1)
    expect(res.logisticsDegradedReason).toBeUndefined()
    // Initial cp-0 channels survived the end-of-session rollback!
    expect(Object.keys(res.logisticsStateSnapshot?.channels ?? {}).sort()).toEqual(['base_hp', 'dp'])
    // Session-wide observed channels ALSO retain mid-run `charge`!
    expect(res.observedLogisticsChannelIds).toEqual(['base_hp', 'charge', 'dp'])
  })
})
