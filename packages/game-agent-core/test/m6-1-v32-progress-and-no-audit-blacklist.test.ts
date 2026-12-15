import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  assertValidGoalModeAndPromptMode,
  computeTuningHash,
  createCanonicalProgressState,
  evaluateAndRecordCanonicalProgress,
  formatCanonicalProgressAdvisory,
  getExhaustedActionsForObservation,
  isPromptModeV3OrNewer,
  isPromptModeV31OrNewer,
  isPromptModeV32OrNewer,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
} from '../src'

describe('m6-1 promptMode v3.2: abolish hard audit blacklists / decisionAudit & enforce CanonicalProgressTracker', () => {
  it('keeps v1, v2.2, v3.0, and v3.1 tuningHash & version predicates frozen while activating v3.2 for directed & autonomous modes', () => {
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v1-sft-compat' }))).toBe('rev-5dd09d13')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v2.2', perception: { pixelTier2DualFrame: true } }))).toBe('rev-ffd27bd2')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.0' }))).toBe('rev-d52a4580')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1' }))).toBe('rev-dd563470')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1', perception: { pixelTier2DualFrame: true } }))).toBe('rev-9837959b')

    const v32Hash = computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.2' }))
    expect(v32Hash).not.toBe('rev-dd563470')
    expect(isPromptModeV3OrNewer('v3.2')).toBe(true)
    expect(isPromptModeV31OrNewer('v3.2')).toBe(true)
    expect(isPromptModeV32OrNewer('v3.2')).toBe(true)
    expect(isPromptModeV32OrNewer('v3.1')).toBe(false)
    expect(() => assertValidGoalModeAndPromptMode('autonomous', 'v3.2')).not.toThrow()
  })

  it('abolishes decisionAudit, failedApproachSignatures bans, and random fallback overrides across 6 repeated press_key "a" steps in v3.2 while injecting 1-line advisory after >=3 non-progress steps', async () => {
    const gbaKeys = ['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select']
    let stepCalls = 0
    const makePixelObs = (advanced: boolean): AtomicSurfaceObservation => ({
      observationId: `px-${stepCalls}-${advanced ? 'next' : 'anim'}`,
      surfaceHash: advanced ? 'px-settled-2' : 'px-anim-1',
      surfaceMode: 'pixel',
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: gbaKeys,
      frameMetrics: {
        frameNumber: 100 + stepCalls * 18,
        meanLuminance: 145,
        isDarkFrame: false,
        perceptualHash: advanced ? '9999888877776666' : '1111222233334444',
      },
      diffFromPrevious: {
        changed: advanced,
        addedElements: [],
        removedElements: [],
        changedElements: [],
        addedTextSnippets: [],
        removedTextSnippets: [],
        screenshotChanged: advanced,
        pixelDiffRatio: advanced ? 0.14 : 0.0002,
      },
      visibleTextBlocks: [],
      elements: [],
      capturedAt: '2026-12-12T00:00:00.000Z',
      evidenceRefs: [],
    })

    let currentAdvanced = false
    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'emulator-vbam',
        clockModel: 'stepped_paused',
        inputModes: ['gamepad'],
        declaredKeys: gbaKeys,
        nativeLayers: ['frame'],
      },
      observe: async () => makePixelObs(currentAdvanced),
      executeAction: async () => {
        stepCalls += 1
        // First 5 `press_key a` steps represent ongoing multi-turn animation (`changed: false`); 6th advances cleanly
        currentAdvanced = stepCalls >= 6
        return {
          dispatched: true,
          actionSummary: 'press_key a',
          afterObservation: makePixelObs(currentAdvanced),
          evidenceRefs: [],
        }
      },
    }

    const seenSystems: string[] = []
    const seenUsers: string[] = []
    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        const input = inv.input as { system: string, user: string }
        seenSystems.push(input.system)
        seenUsers.push(input.user)
        return {
          requestId: inv.requestId,
          adapterId: 'mock',
          model: 'mock',
          latencyMs: 1,
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'press_key', key: 'a' },
            goalStatus: 'in_progress',
            rationale: 'Continue advancing dialogue/animation with A.',
          }),
        }
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'm6-1-pixel-repeat-a',
      gameId: 'pixel_repeat_a_test',
      displayName: 'Pixel Repeat A Test',
      entryUrl: 'vbam://test',
      goal: 'Finish multi-page item pickup and exit.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const res = await runAtomicGameAgentSession({
      profile,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 6,
      tuning: { promptMode: 'v3.2' },
    })

    expect(res.auditRejections).toBe(0)
    expect(res.llmCalls).toBe(6)
    expect(res.diagnosticTriggers).toEqual([])
    // Every single step executed the model's exact `press_key a` without random fallback override!
    expect(res.trace.map(t => t.actionSummary)).toEqual([
      'press_key a',
      'press_key a',
      'press_key a',
      'press_key a',
      'press_key a',
      'press_key a',
    ])
    expect(res.trace.slice(0, 5).every(t => t.canonicalProgress === false && t.progressClassification === 'no_surface_change')).toBe(true)
    expect(res.trace[5]?.canonicalProgress).toBe(true)
    expect(res.trace[5]?.progressClassification).toBe('canonical_progress')

    for (const sys of seenSystems) {
      expect(sys).not.toContain('decisionAudit')
      expect(sys).not.toContain('failedApproachSignatures')
    }
    for (const usr of seenUsers) {
      expect(usr).not.toContain('OPEN DIAGNOSTIC ASSESSMENT')
      expect(usr).not.toContain('failedApproachSignatures')
    }
    // Steps 1..3 have < 3 prior non-progress steps; Step 4 (after 3 non-progress steps) receives 1-line `[Progress Advisory]`
    expect(seenUsers[0]).not.toContain('[Progress Advisory]:')
    expect(seenUsers[3]).toContain('[Progress Advisory]:')
  })

  it('classifies reversible A<->B detail modal inspection cycles as canonicalProgress=false (reversible_ui_inspection) despite uiChanged=true and prevents false autonomous subgoal completion', async () => {
    const boardObs = (rev = 'rev-board-0'): AtomicSurfaceObservation => ({
      observationId: 'obs-board',
      surfaceHash: rev,
      viewport: { width: 1600, height: 1000 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'status', text: '我方 0 / 8 | 对方 1 / 8' }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '查看地区1 上海', disabled: false, bbox: { x: 200, y: 300, width: 180, height: 80 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: '查看地区2 纽约', disabled: false, bbox: { x: 420, y: 300, width: 180, height: 80 } },
        { ref: 'e3', source: 'dom', role: 'button', tag: 'button', name: '建立资产', disabled: false, bbox: { x: 640, y: 760, width: 160, height: 48 } },
        { ref: 'e4', source: 'dom', role: 'button', tag: 'button', name: '投降退出', disabled: false, bbox: { x: 1420, y: 20, width: 120, height: 36 } },
      ],
      diffFromPrevious: {
        changed: true,
        addedElements: [],
        removedElements: ['e9[button] 关闭卡牌详情'],
        changedElements: [],
        addedTextSnippets: [],
        removedTextSnippets: [],
      },
      capturedAt: '2026-12-12T00:00:00.000Z',
      evidenceRefs: [],
    })

    const modalObs = (regionName: string, hash: string): AtomicSurfaceObservation => ({
      observationId: `obs-modal-${hash}`,
      surfaceHash: hash,
      viewport: { width: 1600, height: 1000 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [
        { region: 'status', text: '我方 0 / 8 | 对方 1 / 8' },
        { region: 'dialog', text: `${regionName} 控制阈值 4，当前无驻军。` },
      ],
      elements: [
        { ref: 'e9', source: 'dom', role: 'button', tag: 'button', name: '关闭卡牌详情', disabled: false, inDialog: true, bbox: { x: 740, y: 680, width: 140, height: 44 } },
      ],
      diffFromPrevious: {
        changed: true,
        addedElements: ['e9[button] 关闭卡牌详情'],
        removedElements: [],
        changedElements: [],
        addedTextSnippets: [`${regionName} 控制阈值 4，当前无驻军。`],
        removedTextSnippets: [],
      },
      capturedAt: '2026-12-12T00:00:01.000Z',
      evidenceRefs: [],
    })

    const assetBuiltObs = (): AtomicSurfaceObservation => ({
      observationId: 'obs-asset-built',
      surfaceHash: 'rev-board-asset-1',
      viewport: { width: 1600, height: 1000 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'status', text: '我方 0 / 8 | 对方 1 / 8 | 我方资产: 1' }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '查看地区1 上海', disabled: false, bbox: { x: 200, y: 300, width: 180, height: 80 } },
        { ref: 'e5', source: 'dom', role: 'button', tag: 'button', name: '让过', disabled: false, bbox: { x: 640, y: 760, width: 160, height: 48 } },
      ],
      diffFromPrevious: {
        changed: true,
        addedElements: ['e5[button] 让过'],
        removedElements: ['e3[button] 建立资产'],
        changedElements: [],
        addedTextSnippets: ['我方已建立 1 项资产。'],
        removedTextSnippets: [],
      },
      capturedAt: '2026-12-12T00:00:05.000Z',
      evidenceRefs: [],
    })

    // Direct unit check on CanonicalProgressTracker
    let tracker = createCanonicalProgressState(6)
    const s1 = evaluateAndRecordCanonicalProgress(tracker, {
      observationBefore: boardObs(),
      observationAfter: modalObs('地区1 上海', 'rev-modal-1'),
      isPixelObs: false,
      dispatched: true,
      uiChanged: true,
      uniqueVisitedPlacesBefore: 0,
      uniqueVisitedPlacesAfter: 0,
      narrativeTextsBefore: ['我方 0 / 8 | 对方 1 / 8'],
      narrativeTextsAfter: ['地区1 上海 控制阈值 4，当前无驻军。'],
    })
    tracker = s1.state
    expect(s1.canonicalProgress).toBe(false)
    expect(s1.classification).toBe('reversible_ui_inspection')

    const s2 = evaluateAndRecordCanonicalProgress(tracker, {
      observationBefore: modalObs('地区1 上海', 'rev-modal-1'),
      observationAfter: boardObs(),
      isPixelObs: false,
      dispatched: true,
      uiChanged: true,
      uniqueVisitedPlacesBefore: 0,
      uniqueVisitedPlacesAfter: 0,
    })
    tracker = s2.state
    expect(s2.canonicalProgress).toBe(false)
    expect(s2.classification).toBe('reversible_ui_inspection')

    const s3 = evaluateAndRecordCanonicalProgress(tracker, {
      observationBefore: boardObs(),
      observationAfter: modalObs('地区2 纽约', 'rev-modal-2'),
      isPixelObs: false,
      dispatched: true,
      uiChanged: true,
      uniqueVisitedPlacesBefore: 0,
      uniqueVisitedPlacesAfter: 0,
      narrativeTextsAfter: ['地区2 纽约 控制阈值 4，当前无驻军。'],
    })
    tracker = s3.state
    expect(s3.canonicalProgress).toBe(false)
    expect(s3.classification).toBe('reversible_ui_inspection')
    expect(tracker.consecutiveNonProgressSteps).toBe(3)
    expect(formatCanonicalProgressAdvisory(tracker)).toContain('toggling reversible UI/detail panels')

    // End-to-end autonomous session check: reversible modal open/close must NOT advance `auto-p2-local`, while `建立资产` DOES!
    let liveObs = boardObs()
    const actions = [
      { op: 'click', ref: 'e1' }, // open modal 1 -> reversible_ui_inspection
      { op: 'click', ref: 'e9' }, // close modal 1 -> reversible_ui_inspection
      { op: 'click', ref: 'e2' }, // open modal 2 -> reversible_ui_inspection
      { op: 'click', ref: 'e9' }, // close modal 2 -> reversible_ui_inspection
      { op: 'click', ref: 'e3' }, // 建立资产 -> canonical_progress!
    ]
    let turn = 0
    const sessionRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'm6-1-dom-fidget',
        gameId: 'dom_fidget_test',
        displayName: 'DOM Fidget Test',
        entryUrl: 'https://mock.local/board',
        goalMode: 'autonomous',
        goal: 'Play card match and win.',
        safetyPolicy: { forbiddenTextPatterns: ['投降退出'] },
      },
      driver: {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => structuredClone(liveObs),
        executeAction: async ({ action }) => {
          if (action.op === 'click' && action.ref === 'e1')
            liveObs = modalObs('地区1 上海', 'rev-modal-1')
          else if (action.op === 'click' && action.ref === 'e2')
            liveObs = modalObs('地区2 纽约', 'rev-modal-2')
          else if (action.op === 'click' && action.ref === 'e9')
            liveObs = boardObs()
          else if (action.op === 'click' && action.ref === 'e3')
            liveObs = assetBuiltObs()
          return {
            dispatched: true,
            actionSummary: `click ${action.op === 'click' ? action.ref : ''}`,
            afterObservation: structuredClone(liveObs),
            evidenceRefs: [],
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 5,
      tuning: { promptMode: 'v3.2' },
      modelAdapter: {
        invoke: async (inv) => {
          if (inv.role !== 'strategist') {
            return {
              requestId: inv.requestId,
              adapterId: 'mock-curator',
              model: 'mock-curator',
              latencyMs: 1,
              output: JSON.stringify({ entitiesUpserted: [], obsoleteEntityKeys: [], leadsUpdated: [] }),
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'mock',
            model: 'mock',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'act',
              action: actions[Math.min(turn++, actions.length - 1)],
              goalStatus: 'in_progress',
              rationale: 'Test reversible inspection vs real asset commit.',
            }),
          }
        },
      },
    })

    expect(sessionRes.auditRejections).toBe(0)
    expect(sessionRes.trace.slice(0, 4).map(t => t.uiChanged)).toEqual([true, true, true, true])
    expect(sessionRes.trace.slice(0, 4).map(t => t.canonicalProgress)).toEqual([false, false, false, false])
    expect(sessionRes.trace.slice(0, 4).map(t => t.progressClassification)).toEqual([
      'reversible_ui_inspection',
      'reversible_ui_inspection',
      'reversible_ui_inspection',
      'reversible_ui_inspection',
    ])
    // Steps 1..4 must NOT falsely complete the autonomous exploration subgoal (`auto-p2-local-s1`)!
    for (const fidgetStep of sessionRes.trace.slice(0, 4))
      expect(fidgetStep.advancedObjectiveIds ?? []).toEqual([])
    // Step 5 (`建立资产`) achieves genuine canonical progress and completes the subgoal!
    expect(sessionRes.trace[4]?.canonicalProgress).toBe(true)
    expect(sessionRes.trace[4]?.progressClassification).toBe('canonical_progress')
    expect((sessionRes.trace[4]?.advancedObjectiveIds ?? []).length).toBeGreaterThanOrEqual(1)
  })

  it('catches <=3-bit sprite-bobbing pixel menu cycles (Move Menu <-> 0-PP Alert) without penalizing alert dismissal and guides cursor shift at the menu hub', () => {
    const gbaKeys = ['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select']
    const makeMoveMenuObs = (phash: string, sHash: string): AtomicSurfaceObservation => ({
      observationId: `obs-${sHash}`,
      surfaceHash: sHash,
      surfaceMode: 'pixel',
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: gbaKeys,
      frameMetrics: { frameNumber: 200, meanLuminance: 150, isDarkFrame: false, perceptualHash: phash },
      visibleTextBlocks: [{ region: 'bottom_dialog', text: '撞击 飞叶快刀 0/35 PP 藤鞭 寄生种子 属性：一般' }],
      elements: [],
      capturedAt: '2026-12-12T00:00:00.000Z',
      evidenceRefs: [],
    })
    const makeAlertObs = (phash: string, sHash: string): AtomicSurfaceObservation => ({
      observationId: `obs-${sHash}`,
      surfaceHash: sHash,
      surfaceMode: 'pixel',
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: true,
      availableKeys: gbaKeys,
      frameMetrics: { frameNumber: 210, meanLuminance: 145, isDarkFrame: false, perceptualHash: phash },
      visibleTextBlocks: [{ region: 'bottom_dialog', text: '没有PP的招式 无法使出！' }],
      elements: [],
      capturedAt: '2026-12-12T00:00:01.000Z',
      evidenceRefs: [],
    })

    let state = createCanonicalProgressState(6)
    // 1. First Move Menu -> Alert (`0010060424a81405` -> `0010060424d85020`)
    const t1 = evaluateAndRecordCanonicalProgress(state, {
      observationBefore: makeMoveMenuObs('0010060424a81405', 'px-menu-1'),
      observationAfter: makeAlertObs('0010060424d85020', 'px-alert-1'),
      isPixelObs: true,
      dispatched: true,
      uiChanged: true,
      actionOp: 'press_key',
      actionSummary: 'press_key a',
      actionTargetKey: 'key:a',
      uniqueVisitedPlacesBefore: 2,
      uniqueVisitedPlacesAfter: 2,
      narrativeTextsBefore: ['撞击 飞叶快刀 0/35 PP 藤鞭 寄生种子 属性：一般'],
      narrativeTextsAfter: ['没有PP的招式 无法使出！'],
    })
    state = t1.state
    expect(t1.canonicalProgress).toBe(true)

    // 2. Dismiss Alert -> Move Menu (`a8 -> d8` 3-bit idle wing bobbing!)
    const t2 = evaluateAndRecordCanonicalProgress(state, {
      observationBefore: makeAlertObs('0010060424d85020', 'px-alert-1'),
      observationAfter: makeMoveMenuObs('0010060424d81405', 'px-menu-bob-2'),
      isPixelObs: true,
      dispatched: true,
      uiChanged: true,
      actionOp: 'press_key',
      actionSummary: 'press_key a',
      actionTargetKey: 'key:a',
      uniqueVisitedPlacesBefore: 2,
      uniqueVisitedPlacesAfter: 2,
      narrativeTextsAfter: ['撞击 飞叶快刀 0/35 PP 藤鞭 寄生种子 属性：一般'],
    })
    state = t2.state
    expect(t2.canonicalProgress).toBe(false)
    expect(t2.classification).toBe('reversible_ui_inspection')

    // 3. Repeat `press_key a` on Move Menu -> Alert (`d8 -> a8` 3-bit idle wing bobbing!)
    const t3 = evaluateAndRecordCanonicalProgress(state, {
      observationBefore: makeMoveMenuObs('0010060424d81405', 'px-menu-bob-2'),
      observationAfter: makeAlertObs('0010060424a85020', 'px-alert-bob-3'),
      isPixelObs: true,
      dispatched: true,
      uiChanged: true,
      actionOp: 'press_key',
      actionSummary: 'press_key a',
      actionTargetKey: 'key:a',
      uniqueVisitedPlacesBefore: 2,
      uniqueVisitedPlacesAfter: 2,
      narrativeTextsAfter: ['没有PP的招式 无法使出'],
    })
    state = t3.state
    expect(t3.canonicalProgress).toBe(false)

    // 4. Dismiss Alert -> Move Menu again
    const t4 = evaluateAndRecordCanonicalProgress(state, {
      observationBefore: makeAlertObs('0010060424a85020', 'px-alert-bob-3'),
      observationAfter: makeMoveMenuObs('0010060424a81405', 'px-menu-bob-4'),
      isPixelObs: true,
      dispatched: true,
      uiChanged: true,
      actionOp: 'press_key',
      actionSummary: 'press_key a',
      actionTargetKey: 'key:a',
      uniqueVisitedPlacesBefore: 2,
      uniqueVisitedPlacesAfter: 2,
      narrativeTextsAfter: ['撞击 飞叶快刀 0 / 35 PP 藤鞭 寄生种子 属性：一般'],
    })
    state = t4.state
    expect(t4.canonicalProgress).toBe(false)
    expect(state.consecutiveNonProgressSteps).toBe(3)

    // Alert screen itself must NEVER mark `key:a` exhausted (so player can always dismiss alerts!)
    const alertExhausted = getExhaustedActionsForObservation(state, makeAlertObs('0010060424a85020', 'px-alert-bob-3'), true, 1)
    expect(alertExhausted.exhaustedTargetKeys.size).toBe(0)

    // Move Menu hub MUST mark `key:a` exhausted (2x) and recommend directional cursor shifts!
    const menuExhausted = getExhaustedActionsForObservation(state, makeMoveMenuObs('0010060424d81405', 'px-menu-bob-2'), true, 2)
    expect(menuExhausted.exhaustedTargetKeys.has('key:a')).toBe(true)
    const advisory = formatCanonicalProgressAdvisory(state, makeMoveMenuObs('0010060424d81405', 'px-menu-bob-2'))
    expect(advisory).toContain('press_key a (2x)')
    expect(advisory).toContain('up, down, left, right')
  })
})
