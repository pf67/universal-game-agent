import type {
  AgentModelAdapter,
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiElement,
  CompletionCriticAdapter,
  CompletionCriticRequest,
  GameValidationProfile,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  createCanonicalProgressState,
  evaluateAndRecordCanonicalProgress,
  normalizeRawPointerActionCoordinates,
  resolveImplicitSoleTextboxAction,
  resolveSynthesizedElementPointerAction,
  runAtomicGameAgentSession,
  verifyStepCompletion,
} from '../src'

describe('m7-2 perception focus symmetry, mixed progress gates, arm isolation, pointer drag normalization, and verifier preconditions', () => {
  it('enforces r07 (a03): evaluates afterObs perception focus symmetrically in v3.2 so unchanged gamepad menus produce zero false uiChanged', async () => {
    const gbaKeys = ['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select']
    let currentCursorItem = '逃跑'
    let obsSeq = 0

    const makeBattleObs = (hashSuffix: string): AtomicSurfaceObservation => ({
      observationId: `obs-r07-${++obsSeq}`,
      surfaceHash: `battle-menu-${hashSuffix}`,
      surfaceMode: 'pixel',
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: gbaKeys,
      frameMetrics: {
        frameNumber: 200 + obsSeq * 10,
        meanLuminance: 140,
        isDarkFrame: false,
        perceptualHash: hashSuffix === 'run' ? 'aaaa1111bbbb2222' : 'aaaa1111bbbb2223',
      },
      diffFromPrevious: {
        changed: false,
        addedElements: [],
        removedElements: [],
        changedElements: [],
        addedTextSnippets: [],
        removedTextSnippets: [],
        screenshotChanged: false,
        pixelDiffRatio: 0.0008,
      },
      visibleTextBlocks: [],
      elements: [],
      capturedAt: '2026-12-12T00:00:00.000Z',
      evidenceRefs: [],
    })

    let stepNo = 0
    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'emulator-vbam',
        clockModel: 'stepped_paused',
        inputModes: ['gamepad'],
        declaredKeys: gbaKeys,
        nativeLayers: ['frame'],
        supportsOcr: true,
      },
      observe: async () => makeBattleObs(currentCursorItem === '逃跑' ? 'run' : 'fight'),
      executeAction: async () => {
        stepNo += 1
        // Step 1: cursor stays stuck on `逃跑`; Step 2: cursor genuinely shifts to `战斗`
        if (stepNo === 2)
          currentCursorItem = '战斗'
        return {
          dispatched: true,
          actionSummary: stepNo === 1 ? 'press_key down' : 'press_key up',
          afterObservation: makeBattleObs(currentCursorItem === '逃跑' ? 'run' : 'fight'),
          evidenceRefs: [],
        }
      },
      readVisibleText: async () => ({
        rawText: currentCursorItem === '逃跑' ? '战斗\n背包\n▶逃跑' : '▶战斗\n背包\n逃跑',
        lines: currentCursorItem === '逃跑'
          ? [
              { text: '战斗', score: 0.96, box: [0.55, 0.72, 0.72, 0.80] },
              { text: '背包', score: 0.96, box: [0.76, 0.72, 0.93, 0.80] },
              { text: '▶逃跑', score: 0.96, box: [0.76, 0.84, 0.95, 0.92] },
            ]
          : [
              { text: '▶战斗', score: 0.96, box: [0.55, 0.72, 0.74, 0.80] },
              { text: '背包', score: 0.96, box: [0.76, 0.72, 0.93, 0.80] },
              { text: '逃跑', score: 0.96, box: [0.76, 0.84, 0.93, 0.92] },
            ],
      }),
    }

    const modelAdapter: AgentModelAdapter = {
      invoke: async inv => ({
        requestId: inv.requestId,
        adapterId: 'mock-r07',
        model: 'mock-r07',
        latencyMs: 1,
        output: JSON.stringify({
          mode: 'act',
          action: { op: 'press_key', key: stepNo === 0 ? 'down' : 'up' },
          goalStatus: 'in_progress',
          rationale: 'Move battle menu cursor.',
        }),
      }),
    }

    const profile: GameValidationProfile = {
      profileId: 'r07-focus-symmetry',
      gameId: 'r07_focus_test',
      displayName: 'R07 Focus Symmetry',
      entryUrl: 'vbam://r07',
      goal: 'Select fight command in battle.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const res = await runAtomicGameAgentSession({
      profile,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 2,
      tuning: { promptMode: 'v3.2' },
    })

    expect(res.trace).toHaveLength(2)
    // Step 1: cursor stayed on `▶逃跑` -> MUST NOT false-trigger `uiChanged = true`!
    expect(res.trace[0]?.uiChanged).toBe(false)
    expect(res.trace[0]?.progressClassification).toBe('no_surface_change')
    // Step 2: cursor shifted `▶逃跑` -> `▶战斗` -> genuine `pixelFocusChanged` triggers `uiChanged = true`!
    expect(res.trace[1]?.uiChanged).toBe(true)
    expect(res.trace[1]?.progressClassification).toBe('canonical_progress')
  })

  it('enforces r09 (a05/a06): matches mixed-surface pHash local states, honors !uiChanged score advances, and caps dark-frame wait credit at 4 steps', () => {
    const makeMixedObs = (id: string, surfaceHash: string, phash: string, text: string): AtomicSurfaceObservation => ({
      observationId: id,
      surfaceHash,
      surfaceMode: 'mixed',
      viewport: { width: 1280, height: 720 },
      hasCanvas: true,
      hasActiveDialog: false,
      frameMetrics: {
        frameNumber: 1,
        meanLuminance: 90,
        isDarkFrame: false,
        perceptualHash: phash,
      },
      visibleTextBlocks: [{ region: 'bottom_dialog', text }],
      elements: [],
      capturedAt: '2026-12-12T00:00:00.000Z',
      evidenceRefs: [],
    })

    let state = createCanonicalProgressState(6)
    const hubA1 = makeMixedObs('m1', 'win32-raw-hash-1', '1111222233334444', 'Courtroom Testimony Line 1')
    const detailB = makeMixedObs('m2', 'win32-raw-hash-2', '9999888877776666', 'Court Record Item Description')
    // Idle cursor blink changes `surfaceHash` (`win32-raw-hash-3`), while `perceptualHash` differs by only 1 bit (`4` -> `5`)!
    const hubA2 = makeMixedObs('m3', 'win32-raw-hash-3', '1111222233334445', 'Courtroom Testimony Line 1')

    const step1 = evaluateAndRecordCanonicalProgress(state, {
      observationBefore: hubA1,
      observationAfter: detailB,
      isPixelObs: false,
      dispatched: true,
      uiChanged: true,
      actionOp: 'click',
      actionSummary: 'click Court Record',
      uniqueVisitedPlacesBefore: 1,
      uniqueVisitedPlacesAfter: 1,
      narrativeTextsBefore: ['Courtroom Testimony Line 1'],
      narrativeTextsAfter: [],
    })
    state = step1.state

    const step2 = evaluateAndRecordCanonicalProgress(state, {
      observationBefore: detailB,
      observationAfter: hubA2,
      isPixelObs: false,
      dispatched: true,
      uiChanged: true,
      actionOp: 'click',
      actionSummary: 'click Close Record',
      uniqueVisitedPlacesBefore: 1,
      uniqueVisitedPlacesAfter: 1,
      narrativeTextsAfter: [],
    })
    expect(step2.classification).toBe('reversible_ui_inspection')
    expect(step2.canonicalProgress).toBe(false)

    // A06 part 1: `dispatched && !uiChanged && scoreImproved` MUST count as `canonical_progress`
    const scoreStep = evaluateAndRecordCanonicalProgress(step2.state, {
      observationBefore: hubA2,
      observationAfter: hubA2,
      isPixelObs: false,
      dispatched: true,
      uiChanged: false,
      actionOp: 'click',
      actionSummary: 'click Hidden Score Trigger',
      evalBefore: { isTerminal: false, objectiveScore: 2 },
      evalAfter: { isTerminal: false, objectiveScore: 3 },
      uniqueVisitedPlacesBefore: 1,
      uniqueVisitedPlacesAfter: 1,
    })
    expect(scoreStep.canonicalProgress).toBe(true)
    expect(scoreStep.classification).toBe('canonical_progress')
    expect(scoreStep.state.bestObjectiveScore).toBe(3)

    // Undispatched step MUST NOT ratchet `bestObjectiveScore`
    const blockedScoreStep = evaluateAndRecordCanonicalProgress(scoreStep.state, {
      observationBefore: hubA2,
      observationAfter: hubA2,
      isPixelObs: false,
      dispatched: false,
      uiChanged: false,
      actionOp: 'click',
      evalBefore: { isTerminal: false, objectiveScore: 3 },
      evalAfter: { isTerminal: false, objectiveScore: 9 },
      uniqueVisitedPlacesBefore: 1,
      uniqueVisitedPlacesAfter: 1,
    })
    expect(blockedScoreStep.canonicalProgress).toBe(false)
    expect(blockedScoreStep.state.bestObjectiveScore).toBe(3)

    // A06 part 2: `waitDuringDark` grants credit for at most 4 consecutive dark wait steps, then turns non-progress
    let darkState = createCanonicalProgressState(6)
    const darkObs: AtomicSurfaceObservation = {
      ...hubA1,
      surfaceMode: 'pixel',
      frameMetrics: { frameNumber: 10, meanLuminance: 1, isDarkFrame: true, perceptualHash: '0000000000000000' },
    }
    for (let i = 1; i <= 5; i++) {
      const darkRes = evaluateAndRecordCanonicalProgress(darkState, {
        observationBefore: darkObs,
        observationAfter: darkObs,
        isPixelObs: true,
        dispatched: true,
        uiChanged: false,
        waitDuringDark: true,
        actionOp: 'wait',
        actionSummary: 'wait(500ms)',
        uniqueVisitedPlacesBefore: 1,
        uniqueVisitedPlacesAfter: 1,
      })
      darkState = darkRes.state
      if (i <= 4) {
        expect(darkRes.canonicalProgress).toBe(true)
      }
      else {
        expect(darkRes.canonicalProgress).toBe(false)
        expect(darkState.consecutiveNonProgressSteps).toBe(1)
      }
    }
  })

  it('enforces r10 (a10/a11): isolates nodiag & bare-think prompts in v3.2 and scrubs goalStatus/memoryNotes/rawAttempts on state-local nudge override', async () => {
    const makeDomObs = (): AtomicSurfaceObservation => ({
      observationId: 'obs-r10',
      surfaceHash: 'hash-r10-stagnant',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'Puzzle Chamber' }],
      elements: [
        {
          ref: 'e1',
          role: 'button',
          tag: 'button',
          name: 'Pull Red Lever',
          disabled: false,
          bbox: { x: 200, y: 300, width: 160, height: 48 },
        },
        {
          ref: 'e2',
          role: 'button',
          tag: 'button',
          name: 'Pull Blue Lever',
          disabled: false,
          bbox: { x: 420, y: 300, width: 160, height: 48 },
        },
      ],
      capturedAt: '2026-12-12T00:00:00.000Z',
      evidenceRefs: [],
    })

    const staticDriver: AtomicSurfaceDriver = {
      observe: async () => makeDomObs(),
      executeAction: async ({ action }) => ({
        dispatched: true,
        actionSummary: `click ${action.op === 'click' ? action.ref : action.op}`,
        afterObservation: makeDomObs(),
        evidenceRefs: [],
      }),
    }

    const profile: GameValidationProfile = {
      profileId: 'r10-isolation',
      gameId: 'r10_puzzle',
      displayName: 'R10 Puzzle',
      entryUrl: 'http://localhost:5173/puzzle',
      goal: 'Open the chamber gate.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    // 1. `nodiag` arm (`enableDiagnostics === false`) must NEVER inject `[Progress Advisory]` even after 4 stagnant steps
    const nodiagPrompts: string[] = []
    await runAtomicGameAgentSession({
      profile,
      driver: staticDriver,
      arm: 'airi-tiered-no-diag',
      maxSteps: 5,
      tuning: { promptMode: 'v3.2' },
      modelAdapter: {
        invoke: async (inv) => {
          const input = inv.input as { user: string }
          nodiagPrompts.push(input.user)
          return {
            requestId: inv.requestId,
            adapterId: 'mock-nodiag',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: 'in_progress',
              rationale: 'Try red lever.',
            }),
          }
        },
      },
    })
    expect(nodiagPrompts.some(p => p.includes('[Progress Advisory]'))).toBe(false)

    // 2. `bare-think` arm (`enableMemory === false`) must NEVER leak ObjectiveTree / Entities / Leads / Narrative slots
    const barePrompts: string[] = []
    await runAtomicGameAgentSession({
      profile,
      driver: staticDriver,
      arm: 'bare-think',
      maxSteps: 2,
      tuning: { promptMode: 'v3.2' },
      initialObjectiveTree: {
        rootGoal: 'Open the chamber gate.',
        revision: 1,
        subgoals: [
          {
            objectiveId: 'sub-1',
            title: 'Test Red Lever',
            status: 'active',
            advanceWhen: { kind: 'surface_changed' },
            maxStepsBudget: 10,
            stepsSpent: 0,
          },
        ],
      },
      modelAdapter: {
        invoke: async (inv) => {
          const input = inv.input as { user: string }
          barePrompts.push(input.user)
          return {
            requestId: inv.requestId,
            adapterId: 'mock-bare',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: 'in_progress',
              rationale: 'Try red lever.',
            }),
          }
        },
      },
    })
    expect(barePrompts.every(p => p.includes('Memory disabled for bare baseline.'))).toBe(true)
    expect(barePrompts.some(p => p.includes('[Active Subgoal]') || p.includes('[ObjectiveTree]') || p.includes('[Entities]'))).toBe(false)

    // 3. `A11`: When `v3.2` state-local dead-loop nudge overrides an exhausted action at step 7,
    // it records the rejected attempt, scrubs `goalStatus: 'achieved'` -> `'in_progress'`, and drops `memoryNotes`!
    let nudgeModelCalls = 0
    const rawTurns: AtomicRawTurnRecord[] = []
    const nudgeRes = await runAtomicGameAgentSession({
      profile,
      driver: staticDriver,
      arm: 'airi-tiered-full',
      maxSteps: 7,
      tuning: { promptMode: 'v3.2' },
      enableModelGoalCompletion: true,
      dumpTrainingTrace: true,
      onRawTurn: turn => rawTurns.push(turn),
      // Mock critic that would accept if `chosenGoalStatus === 'achieved'` leaked through on step 7!
      criticAdapter: {
        metadata: { model: 'mock-critic', promptTemplateVersion: 'critic-goal-verifier.v1', maxOutputTokens: 1024 },
        verifyCompletion: async () => ({
          verdict: 'achieved',
          evidence: 'Would falsely accept if leaked.',
          model: 'mock-critic',
          promptTemplateVersion: 'critic-goal-verifier.v1',
          latencyMs: 1,
        }),
      },
      modelAdapter: {
        invoke: async (inv) => {
          nudgeModelCalls += 1
          const onStep7 = nudgeModelCalls >= 7
          return {
            requestId: inv.requestId,
            adapterId: 'mock-nudge',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: onStep7 ? 'achieved' : 'in_progress',
              rationale: 'Stubbornly click exhausted Pull Red Lever.',
              memoryNotes: onStep7
                ? [{ key: 'poisoned_note', scope: 'rule', fact: 'Pull Red Lever opens gate', lifetime: 'episode' }]
                : [],
            }),
          }
        },
      },
    })

    // Step 7 was nudged to `Pull Blue Lever` (`e2`): must NOT terminate as `completed`, must NOT persist `poisoned_note`, and raw trace records override!
    const step7Trace = nudgeRes.trace[6]!
    expect(step7Trace.actionSummary).toContain('Pull Blue Lever')
    expect(nudgeRes.outcome).toBe('max_steps')
    const step7Turn = rawTurns[6]!
    expect(step7Turn.llmAttempts.some(a => a.rejectionReasons?.includes('state_local_exhausted_nudge_override'))).toBe(true)
    expect(step7Trace.acceptedMemoryNotes ?? []).toHaveLength(0)
  })

  it('enforces r11-core (a14/a16): requires positive target on declarative successCriteria and never passes pre-action screenshotPath as currentFrame', async () => {
    const afterObs: AtomicSurfaceObservation = {
      observationId: 'obs-r11-after',
      surfaceHash: 'hash-r11-after',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'Still on Title Screen' }],
      elements: [],
      capturedAt: '2026-12-12T00:00:00.000Z',
      evidenceRefs: [],
    }

    // 1. A14: `successCriteria` with ONLY preconditions (`stableFrames: 1, noActiveDialog: true`) MUST NOT auto-grant completion!
    let criticInvoked = false
    const mockCritic: CompletionCriticAdapter = {
      metadata: { model: 'mock-critic', promptTemplateVersion: 'critic-goal-verifier.v1', maxOutputTokens: 1024 },
      verifyCompletion: async () => {
        criticInvoked = true
        return {
          verdict: 'not_achieved',
          evidence: 'Still on title screen.',
          model: 'mock-critic',
          promptTemplateVersion: 'critic-goal-verifier.v1',
          latencyMs: 1,
        }
      },
    }

    const precondOnlyRes = await verifyStepCompletion({
      sessionId: 'r11-precond',
      stepIndex: 3,
      afterEval: { isTerminal: false },
      profile: {
        profileId: 'r11-p',
        gameId: 'r11_game',
        displayName: 'R11',
        entryUrl: 'http://localhost',
        goal: 'Defeat the final boss.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        successCriteria: {
          stableFrames: 1,
          noActiveDialog: true,
        },
      },
      afterObs,
      isPixelObs: false,
      chosenGoalStatus: 'achieved',
      actionDispatchedCleanly: true,
      enableModelGoalCompletion: true,
      isProactiveCandidate: false,
      consecutiveStableFrames: 3,
      narrativeCollectionEnabled: true,
      criticAdapter: mockCritic,
      currentFrame: { base64: 'ZmFrZQ==' },
    })

    expect(precondOnlyRes.completed).toBe(false)
    expect(criticInvoked).toBe(true)

    // 2. A16: When `afterObs` has no screenshot and `captureScreenshot` is absent, `currentFrame.path` MUST NOT fall back to pre-action `observation.screenshotPath`!
    let capturedCriticReq: CompletionCriticRequest | undefined
    const beforeObsWithPath: AtomicSurfaceObservation = {
      ...afterObs,
      observationId: 'obs-r11-before',
      surfaceHash: 'hash-r11-before',
      screenshotPath: 'C:/tmp/pre-action-before.png',
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Continue', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } },
      ],
    }
    const afterObsWithoutShot: AtomicSurfaceObservation = {
      ...afterObs,
      screenshotPath: undefined,
      screenshotBase64: undefined,
    }

    let observeCalls = 0
    await runAtomicGameAgentSession({
      profile: {
        profileId: 'r11-a16',
        gameId: 'r11_a16_game',
        displayName: 'R11 A16',
        entryUrl: 'http://localhost',
        goal: 'Reach victory screen.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        observe: async () => (++observeCalls === 1 ? beforeObsWithPath : afterObsWithoutShot),
        executeAction: async () => ({
          dispatched: true,
          actionSummary: 'click Continue',
          afterObservation: afterObsWithoutShot,
          evidenceRefs: [],
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      tuning: { promptMode: 'v3.2' },
      enableModelGoalCompletion: true,
      criticAdapter: {
        metadata: { model: 'mock-critic', promptTemplateVersion: 'critic-goal-verifier.v1', maxOutputTokens: 1024 },
        verifyCompletion: async (req) => {
          capturedCriticReq = req
          return {
            verdict: 'unverified',
            evidence: 'No post-action frame.',
            model: 'mock-critic',
            promptTemplateVersion: 'critic-goal-verifier.v1',
            latencyMs: 1,
          }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock',
          latencyMs: 1,
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'achieved',
            rationale: 'Claim achieved.',
          }),
        }),
      },
    })

    // Note: step 1 `ui.observe` runs once before action (`beforeObsWithPath`) and once after action!
    // Let's verify that `capturedCriticReq.currentFrame.path` is NEVER `pre-action-before.png` if afterObs lacks screenshotPath!
    if (capturedCriticReq) {
      expect(capturedCriticReq.previousFrame?.path).toBe('C:/tmp/pre-action-before.png')
      expect(capturedCriticReq.currentFrame.path).toBeUndefined()
    }
  })

  it('enforces r15 (a39/a40/a47): excludes non-text inputs from sole-textbox resolution, normalizes drag vectors jointly, and demotes interrupted skills', async () => {
    // 1. A39: Sole checkbox / submit button `<input>` must NOT be resolved as an implicit `type` target
    const nonTextInputs: AtomicUiElement[] = [
      {
        ref: 'e_chk',
        role: 'checkbox',
        tag: 'input',
        name: 'Mute Audio',
        disabled: false,
        bbox: { x: 20, y: 20, width: 24, height: 24 },
      },
    ]
    expect(resolveImplicitSoleTextboxAction({ op: 'type', text: 'Hero' }, nonTextInputs).ref).toBeUndefined()

    const realTextInputs: AtomicUiElement[] = [
      ...nonTextInputs,
      {
        ref: 'e_name',
        role: 'textbox',
        tag: 'input',
        name: 'Player Name',
        disabled: false,
        bbox: { x: 100, y: 100, width: 200, height: 36 },
      },
    ]
    expect(resolveImplicitSoleTextboxAction({ op: 'type', text: 'Hero' }, realTextInputs).ref).toBe('e_name')

    // 2. A40: `[0..1000]` vertical VLM drag `(500, 500) -> (500, 850)` on `1280x720` rescales BOTH endpoints jointly!
    const viewport = { width: 1280, height: 720 }
    const normDrag = normalizeRawPointerActionCoordinates(
      { op: 'drag', fromX: 500, fromY: 500, toX: 500, toY: 850 },
      viewport,
    )
    expect(normDrag).toEqual({
      op: 'drag',
      fromX: 640,
      fromY: 360,
      toX: 640,
      toY: 612,
    })

    // Synthesized OCR `fromRef` + `[0..1000]` `toX/toY` resolves both cleanly
    const synthCard: AtomicUiElement = {
      ref: 'e_ocr_card',
      source: 'ocr',
      role: 'button',
      tag: 'canvas-ocr',
      name: 'Strike',
      disabled: false,
      bbox: { x: 200, y: 580, width: 100, height: 80 },
    }
    const resolvedMixedDrag = resolveSynthesizedElementPointerAction(
      { op: 'drag', fromRef: 'e_ocr_card', toX: 500, toY: 850 },
      [synthCard],
      viewport,
    )
    expect(resolvedMixedDrag).toEqual({
      op: 'drag',
      fromX: 250,
      fromY: 620,
      toX: 640,
      toY: 612,
    })

    // 3. A47: Auto-triggered skill that changes `surfaceHash` via abnormal `large_scene_jump` WITHOUT satisfying `termination`
    // MUST be counted as a failure and auto-demoted after 2 consecutive failures!
    let stepSeq = 0
    const makeTrapObs = (jumped: boolean): AtomicSurfaceObservation => ({
      observationId: `trap-${++stepSeq}`,
      surfaceHash: `trap-hash-${stepSeq}`,
      surfaceMode: 'pixel',
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: ['up', 'a'],
      frameMetrics: { frameNumber: stepSeq * 20, meanLuminance: 120, isDarkFrame: false },
      diffFromPrevious: {
        changed: true,
        addedElements: [],
        removedElements: [],
        changedElements: [],
        addedTextSnippets: [],
        removedTextSnippets: [],
        screenshotChanged: true,
        pixelDiffRatio: jumped ? 0.65 : 0.01,
      },
      visibleTextBlocks: [{ region: 'screen', text: 'Ambush Corridor' }],
      elements: [],
      capturedAt: '2026-12-12T00:00:00.000Z',
      evidenceRefs: [],
    })

    const skillRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r15-skill-demote',
        gameId: 'r15_skill_game',
        displayName: 'R15 Skill Demote',
        entryUrl: 'vbam://r15',
        goal: 'Reach corridor exit.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSkills: [
          {
            skillId: 'corridor-sprint',
            name: 'Corridor Sprint',
            description: 'Sprints up corridor unless interrupted by battle jump.',
            autoTrigger: true,
            precondition: { kind: 'text_matches', pattern: 'Ambush Corridor' },
            steps: [
              { op: 'press_key', key: 'up' },
              { op: 'press_key', key: 'up' },
            ],
            interruptOn: ['large_scene_jump'],
            termination: { kind: 'text_matches', pattern: 'Corridor Exit Reached' },
          },
        ],
      },
      driver: {
        capabilities: {
          driverId: 'emulator-vbam',
          clockModel: 'stepped_paused',
          inputModes: ['gamepad'],
          declaredKeys: ['up', 'a'],
          nativeLayers: ['frame'],
        },
        observe: async () => makeTrapObs(false),
        executeAction: async () => ({
          dispatched: true,
          actionSummary: 'press_key up',
          afterObservation: makeTrapObs(true), // triggers `interrupted_large_scene_jump` without satisfying termination!
          evidenceRefs: [],
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      tuning: { promptMode: 'v3.2' },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock',
          latencyMs: 1,
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'press_key', key: 'a' },
            goalStatus: 'in_progress',
            rationale: 'Handle ambush manually after skill demotion.',
          }),
        }),
      },
    })

    const stats = skillRes.skillRegistrySnapshot?.skills['corridor-sprint']?.stats
    expect(stats?.successes).toBe(0)
    expect(stats?.demoted).toBe(true)
    // Step 3 falls back to strategist LLM instead of infinite auto-triggering the broken skill!
    expect(skillRes.trace[2]?.executedTier).not.toBe('specialized')
  })
})
