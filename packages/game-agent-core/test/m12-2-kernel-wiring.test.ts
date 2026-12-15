import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
} from '../src/index'

import { describe, expect, it } from 'vitest'

import {
  actionMatchesForbiddenPattern,
  buildAtomicGameAgentPrompt,
  checkActionConsequenceViolation,
  computeTuningHash,
  computeUnifiedSceneKey,
  createCrossEpisodePriorLedger,
  createEmptyPersistentGameMemory,
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_CONSEQUENCE_COMMIT_POLICY,
  denormalizePointerPointIfOutOfViewport,
  distillEpisodeOutcomeToPriors,
  elementSynthesisProvider,
  evaluateTacticalTempoPolicy,
  mergeSessionIntoPersistentMemory,
  normalizeSceneSignature,
  resolveObservationTacticalTempo,
  resolvePointerViewportPoint,
  resolveRuntimePriorSceneSignature,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
  serializeCrossEpisodePriorLedger,
} from '../src/index'

function makeRealtimeTdObservation(params: {
  id: string
  clockPaused: boolean
  dp: number
  deployedAlly: boolean
  pendingPlacement?: 'none' | 'select_tile' | 'select_facing'
}): AtomicSurfaceObservation {
  const pending = params.pendingPlacement ?? 'none'
  const elements: AtomicSurfaceObservation['elements'] = [
    {
      ref: 'e1',
      source: 'dom',
      role: 'button',
      tag: 'button',
      name: params.clockPaused ? 'Resume Simulation' : 'Pause Simulation',
      description: 'Toggle tactical pause',
      disabled: false,
      inNavigation: true,
      bbox: { x: 24, y: 20, width: 130, height: 34 },
      zone: 'hud',
    },
    {
      ref: 'e2',
      source: 'dom',
      role: 'button',
      tag: 'button',
      name: 'Toggle Speed 1x or 2x',
      disabled: false,
      inNavigation: true,
      bbox: { x: 164, y: 20, width: 92, height: 34 },
      zone: 'hud',
    },
  ]

  if (pending === 'none') {
    elements.push(
      {
        ref: 'e3',
        source: 'dom',
        role: 'button',
        tag: 'button',
        name: 'Select Defender (Cost 10 DP)',
        disabled: params.dp < 10,
        bbox: { x: 32, y: 620, width: 210, height: 48 },
        zone: 'choices',
      },
      {
        ref: 'e4',
        source: 'dom',
        role: 'button',
        tag: 'button',
        name: 'Select Sniper (Cost 12 DP)',
        disabled: params.dp < 12,
        bbox: { x: 256, y: 620, width: 210, height: 48 },
        zone: 'choices',
      },
    )
  }
  else if (pending === 'select_tile') {
    elements.push({
      ref: 'e3',
      source: 'dom',
      role: 'button',
      tag: 'button',
      name: 'Tile r1 c2 [melee, deployable]',
      disabled: false,
      bbox: { x: 360, y: 240, width: 88, height: 88 },
      zone: 'choices',
    })
  }
  else {
    elements.push({
      ref: 'e3',
      source: 'dom',
      role: 'button',
      tag: 'button',
      name: 'Deploy Facing East',
      disabled: false,
      bbox: { x: 480, y: 520, width: 160, height: 44 },
      zone: 'choices',
    })
  }

  if (params.deployedAlly) {
    elements.push({
      ref: 'e9',
      source: 'dom',
      role: 'button',
      tag: 'div',
      name: 'Tile r1 c2 [ally:Defender facing:East]',
      disabled: false,
      bbox: { x: 360, y: 240, width: 88, height: 88 },
      zone: 'center',
    })
  }

  return {
    observationId: params.id,
    surfaceHash: `hash-${params.id}`,
    surfaceMode: 'dom',
    url: 'http://127.0.0.1:4173/arena',
    title: 'Tactical Grid Arena',
    viewport: { width: 1280, height: 720 },
    hasCanvas: false,
    hasActiveDialog: false,
    visibleTextBlocks: [
      {
        region: 'hud',
        text: `Wave 1/2 | Clock: ${params.clockPaused ? 'PAUSED' : 'RUNNING (1.0x)'} | DP: ${params.dp} | Core Integrity: 3/3 | Threats: 0`,
      },
    ],
    elements,
    capturedAt: '2026-12-13T00:00:00.000Z',
    evidenceRefs: [params.id],
  }
}

describe('m12-2 kernel wiring: tactical tempo pacing, single-axis pointer rescue, and cross-episode priors', () => {
  it('routes v3.2 real-time tactical tempo (Tier 1 pause reflex -> Tier 2 paused deliberation -> Tier 1 resume reflex) while remaining zero-token on non-realtime games and preserving frozen v1..v3.1 hashes', async () => {
    // 1. Frozen legacy tuning hashes MUST remain bit-for-bit identical
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v1-sft-compat' }))).toBe('rev-5dd09d13')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v2.2', perception: { pixelTier2DualFrame: true } }))).toBe('rev-ffd27bd2')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.0' }))).toBe('rev-d52a4580')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1' }))).toBe('rev-dd563470')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1', perception: { pixelTier2DualFrame: true } }))).toBe('rev-9837959b')

    // 2. Non-realtime AVG / turn-based / pixel observations return `undefined` (0 extra prompt tokens)
    const turnBasedObs: AtomicSurfaceObservation = {
      observationId: 'avg-1',
      surfaceHash: 'avg-h1',
      surfaceMode: 'mixed',
      viewport: { width: 1280, height: 720 },
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'dialog', text: '请选择你想询问的证人证言。' }],
      elements: [
        { ref: 'e1', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: '选项一', disabled: false, bbox: { x: 400, y: 260, width: 200, height: 40 } },
        { ref: 'e2', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: '选项二', disabled: false, bbox: { x: 400, y: 330, width: 200, height: 40 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: ['avg-1'],
    }
    expect(resolveObservationTacticalTempo({ observation: turnBasedObs })).toBeUndefined()

    // Legacy v3.1 prompt MUST NOT inject `[Tactical Tempo Advisory]` even if `tacticalTempoAdvisory` is passed
    const v31Prompt = buildAtomicGameAgentPrompt({
      profile: {
        profileId: 'legacy-v31',
        gameId: 'legacy-game',
        displayName: 'Legacy Game',
        entryUrl: 'http://127.0.0.1:4173/legacy',
        goal: 'Defend core',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      toolDescriptors: [],
      observation: turnBasedObs,
      memoryDigest: '(empty)',
      scratchpad: [],
      enableThinking: false,
      stepIndex: 1,
      tuning: resolveRuntimeTuning({ promptMode: 'v3.1' }),
      tacticalTempoAdvisory: '[Tactical Tempo Advisory]\n- mode=engage_tactical_pause',
    })
    expect(v31Prompt.user).not.toContain('[Tactical Tempo Advisory]')

    // 3. Full `runAtomicGameAgentSession` (`v3.2`) over a 5-step real-time opening deployment sequence:
    //    Step 1: Running undefended opening (`DP=16`, `alliedDeployedCount=0`) -> `engage_tactical_pause` (`tier1_direct`, `enableThinking=false`)
    //    Step 2: Paused (`DP=16`) -> `deliberate_while_paused` (`tier2_escalated`, `enableThinking=true`) -> clicks `Select Defender`
    //    Step 3: Paused (`DP=16`, `select_tile`) -> `deliberate_while_paused` (`tier2_escalated`) -> clicks `Tile r1 c2`
    //    Step 4: Paused (`DP=16`, `select_facing`) -> `deliberate_while_paused` (`tier2_escalated`) -> clicks `Deploy Facing East`
    //    Step 5: Paused (`DP=6 < minCost 10`, `deployedAlly=true`) -> `resume_clock_execution` (`tier1_direct`, `enableThinking=false`) -> clicks `Resume`
    const states: AtomicSurfaceObservation[] = [
      makeRealtimeTdObservation({ id: 's1-open', clockPaused: false, dp: 16, deployedAlly: false }),
      makeRealtimeTdObservation({ id: 's2-paused', clockPaused: true, dp: 16, deployedAlly: false }),
      makeRealtimeTdObservation({ id: 's3-tile', clockPaused: true, dp: 16, deployedAlly: false, pendingPlacement: 'select_tile' }),
      makeRealtimeTdObservation({ id: 's4-face', clockPaused: true, dp: 16, deployedAlly: false, pendingPlacement: 'select_facing' }),
      makeRealtimeTdObservation({ id: 's5-zero-dp', clockPaused: true, dp: 6, deployedAlly: true }),
      makeRealtimeTdObservation({ id: 's6-running-defended', clockPaused: false, dp: 6, deployedAlly: true }),
    ]
    let stateIdx = 0
    const recordedInvocations: Array<{ userPrompt: string, enableThinking: boolean }> = []

    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'realtime_async',
        inputModes: ['dom_ref', 'pointer', 'keyboard'],
      },
      observe: async () => states[Math.min(stateIdx, states.length - 1)]!,
      executeAction: async ({ action }) => {
        stateIdx = Math.min(stateIdx + 1, states.length - 1)
        const afterObservation = states[stateIdx]!
        return {
          dispatched: true,
          actionSummary: `${action.op}:${'ref' in action ? (action.ref ?? '') : ''}`,
          afterObservation,
          evidenceRefs: [afterObservation.observationId],
        }
      },
    }

    const scriptedActions = ['e1', 'e3', 'e3', 'e3', 'e1']
    let callCursor = 0
    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        const input = inv.input as { system: string, user: string }
        const meta = (inv.metadata ?? {}) as { enableThinking?: boolean }
        if (input.user.startsWith('Step ')) {
          recordedInvocations.push({
            userPrompt: input.user,
            enableThinking: Boolean(meta.enableThinking),
          })
        }
        else {
          return {
            output: JSON.stringify({ episodicBeat: 'Deployed defense unit.' }),
            latencyMs: 5,
          }
        }
        const ref = scriptedActions[Math.min(callCursor++, scriptedActions.length - 1)]!
        return {
          output: JSON.stringify({
            kind: 'atomic_action',
            action: { op: 'click', ref },
            rationale: `execute ${ref}`,
            goalStatus: 'continuing',
          }),
          latencyMs: 12,
        }
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'td-tempo-test',
      gameId: 'generic-tactical-grid',
      displayName: 'Generic Tactical Grid',
      entryUrl: 'http://127.0.0.1:4173/arena',
      goal: 'Deploy defense units and protect core integrity.',
      safetyPolicy: { forbiddenTextPatterns: ['Quit'] },
    }

    const res = await runAtomicGameAgentSession({
      profile,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 5,
      tuning: { promptMode: 'v3.2' },
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
    })

    expect(res.trace.map(t => t.tacticalTempoMode)).toEqual([
      'engage_tactical_pause',
      'deliberate_while_paused',
      'deliberate_while_paused',
      'deliberate_while_paused',
      'resume_clock_execution',
    ])
    expect(res.trace[0]!.executedTier).toBe('tier1_direct')
    expect(recordedInvocations[0]!.enableThinking).toBe(false)
    expect(recordedInvocations[0]!.userPrompt).toContain('[Tactical Tempo Advisory (engage_tactical_pause)]')
    expect(recordedInvocations[0]!.userPrompt).toContain('Click e1 (Pause Simulation) FIRST')

    expect(res.trace[1]!.executedTier).toBe('tier2_escalated')
    expect(recordedInvocations[1]!.enableThinking).toBe(true)
    expect(recordedInvocations[1]!.userPrompt).toContain('[Tactical Tempo Advisory (deliberate_while_paused)]')

    expect(res.trace[4]!.executedTier).toBe('tier1_direct')
    expect(recordedInvocations[4]!.enableThinking).toBe(false)
    expect(recordedInvocations[4]!.userPrompt).toContain('[Tactical Tempo Advisory (resume_clock_execution)]')
  })

  it('rescues single-axis out-of-viewport norm1000 pointer coordinates identically in physical dispatch and safety/consequence hit-testing', async () => {
    const viewport = { width: 1280, height: 720 }

    // 1. Raw pixel `x = 1020 > 1000` paired with `norm1000` `y = 872` in `(720, 1000]`
    //    rescues `y` to `Math.round(872 / 1000 * 720) = 628` while keeping valid pixel `x = 1020`!
    const rescued = resolvePointerViewportPoint({ x: 1020, y: 872, viewport })
    expect(rescued).toEqual({ x: 1020, y: 628, rescaled: true })
    expect(denormalizePointerPointIfOutOfViewport({ x: 1020, y: 872, viewport })).toEqual(rescued)

    // 2. Dual-axis `norm1000` `(800, 872)` (`x <= 1000 && y > 720`) rescales BOTH axes (`1024, 628`)
    const dualRescaled = resolvePointerViewportPoint({ x: 800, y: 872, viewport })
    expect(dualRescaled).toEqual({ x: 1024, y: 628, rescaled: true })

    // 3. Bijection security invariant: a forbidden / real-money button located at rescued `(1020, 628)`
    //    MUST be caught by BOTH `actionMatchesForbiddenPattern` and `checkActionConsequenceViolation`
    //    when the model proposes mixed-coordinate `{ op: 'click', x: 1020, y: 872 }`!
    const dangerousElements: AtomicSurfaceObservation['elements'] = [
      {
        ref: 'e1',
        source: 'ocr',
        role: 'button',
        tag: 'canvas-ocr',
        name: 'Purchase Gems $9.99',
        disabled: false,
        bbox: { x: 960, y: 604, width: 120, height: 48 },
      },
    ]
    expect(
      actionMatchesForbiddenPattern({ op: 'click', x: 1020, y: 872 }, dangerousElements, ['Purchase'], viewport),
    ).toBe('Purchase')
    expect(
      checkActionConsequenceViolation(
        { op: 'click', x: 1020, y: 872 },
        dangerousElements,
        DEFAULT_COMMON_UI_LEXICON,
        DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        viewport,
      )?.consequence,
    ).toBe('real_money')

    // 4. `elementSynthesisProvider` preserves `ov1..ovN` refs, allows up to 14 detector elements,
    //    and propagates risk descriptions onto overlapping OCR elements before pruning
    const synthRes = await elementSynthesisProvider.run({
      observation: {
        observationId: 'obs-ov',
        surfaceHash: 'hash-ov',
        surfaceMode: 'mixed',
        viewport,
        hasCanvas: true,
        hasActiveDialog: false,
        visibleTextBlocks: [],
        layerV2: {
          ocrBlocks: [
            { blockId: 'b1', text: '$4.99', bbox: [0.40, 0.50, 0.50, 0.58], confidence: 0.96, isNew: true },
          ],
        },
        elements: [
          // Overlaps `$4.99` OCR box `[512..640, 360..418]` -> pruned while propagating `open-vocab:dino:purchase` onto `e1`!
          {
            ref: 'ov1',
            source: 'detector',
            role: 'button',
            tag: 'open-vocab',
            name: 'purchase',
            description: 'open-vocab:dino:purchase',
            disabled: false,
            bbox: { x: 520, y: 364, width: 110, height: 50 },
          },
          // Non-overlapping open-vocab target -> kept as `ov1`!
          {
            ref: 'ov2',
            source: 'detector',
            role: 'button',
            tag: 'open-vocab',
            name: 'inventory key item',
            description: 'open-vocab:dino:inventory key item',
            disabled: false,
            bbox: { x: 820, y: 420, width: 88, height: 88 },
          },
        ],
        capturedAt: '2026-12-13T00:00:00.000Z',
        evidenceRefs: [],
      },
      capabilities: {
        driverId: 'desktop-win32',
        clockModel: 'realtime_async',
        inputModes: ['pointer', 'keyboard'],
        supportsOcr: true,
      },
      tuning: resolveRuntimeTuning({ promptMode: 'v3.2' }),
      cache: {
        textBySurfaceHash: new Map(),
        elementsBySurfaceHash: new Map(),
        previousObservation: undefined,
      },
    })
    const patchedEls = synthRes.patch?.elements ?? []
    expect(patchedEls.map(e => `${e.ref}:${e.tag}`)).toEqual(['e1:canvas-ocr', 'ov1:open-vocab'])
    expect(patchedEls[0]!.description).toContain('open-vocab:dino:purchase')
    expect(
      checkActionConsequenceViolation(
        { op: 'click', ref: 'e1' },
        patchedEls,
        DEFAULT_COMMON_UI_LEXICON,
        DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        viewport,
      )?.consequence,
    ).toBe('real_money')
  })

  it('enforces crossEpisodeMemory off/read/read_write gating in v3.2 session lifecycle and round-trips crossEpisodePriorsJson through PersistentGameMemoryPayload', async () => {
    const modalObs: AtomicSurfaceObservation = {
      observationId: 'm-1',
      surfaceHash: 'm-h1',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [{ region: 'dialog', text: 'System Notice' }],
      elements: [
        {
          ref: 'd1',
          source: 'detector',
          role: 'button',
          tag: 'icon',
          name: 'panel-corner close/dismiss icon',
          disabled: false,
          inDialog: true,
          bbox: { x: 600, y: 420, width: 40, height: 40 },
        },
        {
          ref: 'e2',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Details',
          disabled: false,
          inDialog: true,
          bbox: { x: 480, y: 420, width: 96, height: 36 },
        },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: ['m-1'],
    }
    const clearedObs: AtomicSurfaceObservation = {
      ...modalObs,
      observationId: 'm-2',
      surfaceHash: 'm-h2',
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'Stage Cleared' }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Continue',
          disabled: false,
          bbox: { x: 600, y: 500, width: 120, height: 40 },
        },
      ],
    }

    const sceneSig = resolveRuntimePriorSceneSignature(modalObs, computeUnifiedSceneKey({ observation: modalObs }))
    const clearedSceneSig = resolveRuntimePriorSceneSignature(clearedObs, computeUnifiedSceneKey({ observation: clearedObs }))
    // `M12-2.1 P1-05`: Deterministic `domscope-rev-*` signatures MUST NOT collapse to `'*'`!
    expect(sceneSig).toMatch(/^domscope-rev-[0-9a-f]{8}$/)
    expect(clearedSceneSig).toMatch(/^domscope-rev-[0-9a-f]{8}$/)
    expect(sceneSig).not.toBe(clearedSceneSig)

    const seededDistilled = distillEpisodeOutcomeToPriors(
      createCrossEpisodePriorLedger('prior-test-game'),
      {
        outcome: 'win',
        candidates: [
          {
            kind: 'verified_ui_affordance',
            polarity: 'prefer',
            sceneSignature: sceneSig,
            actionKey: 'click:panel-close',
            controlRole: 'icon',
            riskTag: 'verified_dismiss',
            consequence: 'modal_dismissed',
            uiChangedCount: 2,
            stepIndex: 1,
          },
        ],
      },
      { mode: 'read-write' },
    )
    const seededLedger = seededDistilled.ledger
    expect(seededLedger.priors).toHaveLength(1)

    const persistentWithPrior = {
      ...createEmptyPersistentGameMemory('prior-test-game'),
      crossEpisodePriorsJson: serializeCrossEpisodePriorLedger(seededLedger),
    }

    const profile: GameValidationProfile = {
      profileId: 'prior-test',
      gameId: 'prior-test-game',
      displayName: 'Prior Test Game',
      entryUrl: 'http://127.0.0.1:4173/prior',
      goal: 'Dismiss notice and clear stage.',
      evaluator: {
        terminalPatterns: {
          win: ['Stage Cleared'],
        },
      },
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const runWithPolicy = async (crossEpisodeMemory: 'off' | 'read' | 'read_write') => {
      let step = 0
      const prompts: string[] = []
      const driver: AtomicSurfaceDriver = {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref', 'pointer'],
        },
        observe: async () => (step === 0 ? modalObs : clearedObs),
        executeAction: async () => {
          step += 1
          return {
            dispatched: true,
            actionSummary: 'click:e1',
            afterObservation: clearedObs,
            evidenceRefs: ['m-2'],
          }
        },
      }
      const modelAdapter: AgentModelAdapter = {
        invoke: async (inv) => {
          prompts.push((inv.input as { user: string }).user)
          return {
            output: JSON.stringify({
              kind: 'atomic_action',
              action: { op: 'click', ref: 'd1' },
              rationale: 'dismiss modal',
              goalStatus: 'continuing',
            }),
            latencyMs: 8,
          }
        },
      }
      const sessionRes = await runAtomicGameAgentSession({
        profile,
        driver,
        modelAdapter,
        arm: 'airi-tiered-full',
        maxSteps: 3,
        tuning: { promptMode: 'v3.2' },
        runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory },
        persistentMemory: persistentWithPrior,
      })
      return { prompts, sessionRes }
    }

    // 1. `off`: zero `[Cross-Episode Procedural Priors]` bytes and `crossEpisodePriorsSnapshot === undefined`
    const offRun = await runWithPolicy('off')
    expect(offRun.prompts[0]).not.toContain('[Cross-Episode Procedural Priors]')
    expect(offRun.sessionRes.crossEpisodePriorsSnapshot).toBeUndefined()

    // 2. `read`: injects bounded `[Cross-Episode Procedural Priors]` (`<= 480` chars) without mutating `episodeCount`
    const readRun = await runWithPolicy('read')
    expect(readRun.prompts[0]).toContain('[Cross-Episode Procedural Priors]')
    expect(readRun.prompts[0]).toContain('click:panel-close')
    expect(readRun.sessionRes.crossEpisodePriorsSnapshot?.episodeCount).toBe(1)

    // 3. `read_write`: injects prior AND distills episode confirmation (`episodeCount: 1 -> 2`, `confirmations >= 2`)
    //    and persists cleanly via `mergeSessionIntoPersistentMemory`
    const rwRun = await runWithPolicy('read_write')
    expect(rwRun.prompts[0]).toContain('[Cross-Episode Procedural Priors]')
    expect(rwRun.sessionRes.crossEpisodePriorsSnapshot?.episodeCount).toBe(2)
    expect(rwRun.sessionRes.crossEpisodePriorsSnapshot?.priors[0]!.confirmations).toBeGreaterThanOrEqual(2)

    const mergedPayload = mergeSessionIntoPersistentMemory(persistentWithPrior, {
      gameId: 'prior-test-game',
      stateGraph: rwRun.sessionRes.stateGraphSnapshot,
      ruleCandidates: rwRun.sessionRes.persistentRuleCandidates,
      crossEpisodePriors: rwRun.sessionRes.crossEpisodePriorsSnapshot,
    })
    expect(mergedPayload.crossEpisodePriorsJson).toBeTruthy()
    expect(JSON.parse(mergedPayload.crossEpisodePriorsJson!).episodeCount).toBe(2)
  })

  it('m12-2.1 P1-02, P1-03, P1-05, P1-06, P1-07: blocks false dialogue Clock:PAUSED triggers, stops Time(Pause/Resume) ping-pong, isolates domscope-rev-* scenes, rejects 1-click affordance promotion, and round-trips suite domainId across s_a -> s -> s_b', async () => {
    // 1. `P1-02`: Turn-based dialogue or HUD text containing `"Clock: PAUSED"` WITHOUT any pause or slow-time toggle
    //    MUST NOT activate `resume_clock_execution` or inject any tempo advisory!
    const dialogueClockObs: AtomicSurfaceObservation = {
      observationId: 'dlg-clock',
      surfaceHash: 'dlg-clock-h',
      surfaceMode: 'mixed',
      viewport: { width: 1280, height: 720 },
      hasCanvas: true,
      hasActiveDialog: true,
      visibleTextBlocks: [
        { region: 'dialog', text: 'Detective: "The tower Clock: PAUSED at exactly midnight!"' },
        { region: 'hud', text: 'Chapter 2 | Clock: PAUSED' },
      ],
      elements: [
        { ref: 'e1', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: 'Inspect Clock Tower', disabled: false, bbox: { x: 420, y: 300, width: 240, height: 42 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: ['dlg-clock'],
    }
    expect(resolveObservationTacticalTempo({ observation: dialogueClockObs })).toBeUndefined()
    expect(evaluateTacticalTempoPolicy({
      isPaused: true,
      hasPauseToggle: false,
      hasSlowTimeToggle: false,
      enabledCandidateCount: 2,
      activeThreatCount: 0,
      imminentBreachRisk: false,
    }).tempoMode).toBe('steady_cadence')

    // 2. `P1-03`: Button `name="Time"` whose `description` alternates `"Pause"` <-> `"Resume"`,
    //    where running state has an affordable card (`Cost 10`) and paused state disables cards:
    //    Step 1 (`engage_tactical_pause`) -> Step 2 (`resume_clock_execution`) -> Step 3 MUST NOT re-engage pause!
    const makeAmbiguousTimeObs = (stepTag: string, paused: boolean): AtomicSurfaceObservation => ({
      observationId: stepTag,
      surfaceHash: `h-${stepTag}`,
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [
        { region: 'hud', text: `Clock: ${paused ? 'PAUSED' : 'RUNNING (1x)'} · t=1s | DP: 12` },
      ],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Time',
          description: paused ? 'Resume' : 'Pause',
          disabled: false,
          bbox: { x: 24, y: 20, width: 88, height: 32 },
        },
        {
          ref: 'e2',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Speed 1x',
          disabled: false,
          bbox: { x: 124, y: 20, width: 88, height: 32 },
        },
        {
          ref: 'e3',
          source: 'dom',
          role: 'button',
          tag: 'button',
          name: 'Deploy Guard (Cost 10)',
          disabled: paused,
          bbox: { x: 40, y: 600, width: 200, height: 44 },
        },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [stepTag],
    })

    let pingPongStep = 0
    const pingPongStates = [
      makeAmbiguousTimeObs('pp-0', false),
      makeAmbiguousTimeObs('pp-1', true),
      makeAmbiguousTimeObs('pp-2', false),
      makeAmbiguousTimeObs('pp-3', false),
    ]
    const pingPongRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'pp-test',
        gameId: 'pp-game',
        displayName: 'PingPong Test',
        entryUrl: 'http://127.0.0.1:4173/pp',
        goal: 'Deploy guard without pause oscillation.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'realtime_async', inputModes: ['dom_ref', 'pointer'] },
        observe: async () => pingPongStates[Math.min(pingPongStep, pingPongStates.length - 1)]!,
        executeAction: async () => {
          pingPongStep += 1
          const afterObservation = pingPongStates[Math.min(pingPongStep, pingPongStates.length - 1)]!
          return { dispatched: true, actionSummary: 'click:e1', afterObservation, evidenceRefs: [] }
        },
      },
      modelAdapter: {
        invoke: async () => ({
          output: JSON.stringify({
            kind: 'atomic_action',
            action: { op: 'click', ref: pingPongStep < 2 ? 'e1' : 'e3' },
            rationale: 'act',
            goalStatus: 'continuing',
          }),
          latencyMs: 5,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      tuning: { promptMode: 'v3.2' },
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
    })
    expect(pingPongRes.trace[0]!.tacticalTempoMode).toBe('engage_tactical_pause')
    expect(pingPongRes.trace[1]!.tacticalTempoMode).toBe('resume_clock_execution')
    expect(pingPongRes.trace[2]!.tacticalTempoMode).not.toBe('engage_tactical_pause')

    // 3. `P1-05` + `M12-2.2 P1-N01` + `M12-2.3 P1-N04` & `P1-N05`:
    //    Fallback structural signatures (`rawSceneKey = undefined` or `'*'`) preserve historical `:stage:` token and distinguish two different DOM layouts without `*`,
    //    while ephemeral or arbitrary-prefixed forgeries (`e42:dlg:n2:sig-deadbeef`, `foo:dlg:n2:sig-deadbeef`, `dom:nodlg:n2:sig-deadbeef`) are strictly rejected!
    expect(normalizeSceneSignature('domscope-rev-a1b2c3d4')).toBe('domscope-rev-a1b2c3d4')
    expect(normalizeSceneSignature('dom:dlg:n2:sig-deadbeef')).toBe('dom:dlg:n2:sig-deadbeef')
    expect(normalizeSceneSignature('dom:stage:n2:sig-deadbeef')).toBe('dom:stage:n2:sig-deadbeef')
    expect(normalizeSceneSignature('e42')).toBeUndefined()
    expect(normalizeSceneSignature('e42:dlg:n2:sig-deadbeef')).toBeUndefined()
    expect(normalizeSceneSignature('foo:dlg:n2:sig-deadbeef')).toBeUndefined()
    expect(normalizeSceneSignature('dom:nodlg:n2:sig-deadbeef')).toBeUndefined()
    expect(normalizeSceneSignature('ov1:stage:n3:sig-12345678')).toBeUndefined()
    const fallbackSigA = resolveRuntimePriorSceneSignature(pingPongStates[0]!, undefined)
    const fallbackSigB = resolveRuntimePriorSceneSignature(dialogueClockObs, '*')
    expect(fallbackSigA).toMatch(/^dom:stage:n\d+:sig-[0-9a-f]{8}$/)
    expect(fallbackSigB).toMatch(/^mixed:dlg:n\d+:sig-[0-9a-f]{8}$/)
    expect(fallbackSigA).not.toBe(fallbackSigB)

    // 4. `P1-06`: Single unconfirmed close-icon click (`uiChangedCount = 1`) OR close click opening a confirmation modal
    //    MUST NOT promote to `verified_ui_affordance`; 2 verified modal dismissals in the episode DO promote!
    const singleModalA: AtomicSurfaceObservation = {
      observationId: 'sm-1',
      surfaceHash: 'sm-h1',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [{ region: 'dialog', text: 'Popup Notice' }],
      elements: [
        { ref: 'd1', source: 'detector', role: 'button', tag: 'icon', name: 'panel-corner close/dismiss icon', disabled: false, inDialog: true, bbox: { x: 700, y: 200, width: 36, height: 36 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Read More', disabled: false, inDialog: true, bbox: { x: 520, y: 420, width: 110, height: 36 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: ['sm-1'],
    }
    const singleModalConfirmTrap: AtomicSurfaceObservation = {
      ...singleModalA,
      observationId: 'sm-2',
      surfaceHash: 'sm-h2',
      hasActiveDialog: true,
      visibleTextBlocks: [{ region: 'dialog', text: 'Stage Cleared' }],
    }
    let oneStepIdx = 0
    const oneClickRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'one-click',
        gameId: 'one-click-game',
        displayName: 'One Click Test',
        entryUrl: 'http://127.0.0.1:4173/one',
        goal: 'Finish.',
        evaluator: { terminalPatterns: { win: ['Stage Cleared'] } },
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref', 'pointer'] },
        observe: async () => (oneStepIdx === 0 ? singleModalA : singleModalConfirmTrap),
        executeAction: async () => {
          oneStepIdx += 1
          return { dispatched: true, actionSummary: 'click:d1', afterObservation: singleModalConfirmTrap, evidenceRefs: [] }
        },
      },
      modelAdapter: {
        invoke: async () => ({
          output: JSON.stringify({ kind: 'atomic_action', action: { op: 'click', ref: 'd1' }, rationale: 'close', goalStatus: 'continuing' }),
          latencyMs: 5,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      tuning: { promptMode: 'v3.2' },
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'read_write' },
    })
    expect(oneClickRes.crossEpisodePriorsSnapshot?.priors).toEqual([])

    // `M12-2.2 P1-06`:
    // (a) Pressing `Escape` on a non-dialog screen MUST NOT vacuously promote `press:escape` as `verified_ui_affordance`;
    // (b) A single close click in a specific scene MUST NOT borrow confirmations from a pre-existing wildcard `'*'` prior!
    const nonModalObsA: AtomicSurfaceObservation = {
      ...singleModalA,
      observationId: 'nm-1',
      surfaceHash: 'nm-h1',
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'Main Hall' }],
    }
    const nonModalObsB: AtomicSurfaceObservation = {
      ...nonModalObsA,
      observationId: 'nm-2',
      surfaceHash: 'nm-h2',
      visibleTextBlocks: [{ region: 'main', text: 'Stage Cleared' }],
      elements: [],
    }
    const wildcardSeeded = distillEpisodeOutcomeToPriors(
      createCrossEpisodePriorLedger('wildcard-no-borrow-game'),
      {
        outcome: 'win',
        candidates: [
          {
            kind: 'tempo_or_resource_rule',
            polarity: 'prefer',
            sceneSignature: '*',
            actionKey: 'click:panel-close',
            controlRole: 'icon',
            riskTag: 'none',
            consequence: 'tempo_stabilized',
            confidence: 0.7,
            stepIndex: 1,
          },
        ],
      },
      { mode: 'read-write' },
    ).ledger
    expect(wildcardSeeded.priors).toHaveLength(1)

    let nmStep = 0
    const noBorrowRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'no-borrow',
        gameId: 'wildcard-no-borrow-game',
        displayName: 'Wildcard No Borrow Test',
        entryUrl: 'http://127.0.0.1:4173/noborrow',
        goal: 'Finish.',
        evaluator: { terminalPatterns: { win: ['Stage Cleared'] } },
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      initialCrossEpisodePriors: wildcardSeeded,
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref', 'pointer', 'keyboard'] },
        observe: async () => (nmStep === 0 ? nonModalObsA : nonModalObsB),
        executeAction: async () => {
          nmStep += 1
          return { dispatched: true, actionSummary: 'click:d1', afterObservation: nonModalObsB, evidenceRefs: [] }
        },
      },
      modelAdapter: {
        invoke: async () => ({
          output: JSON.stringify({ kind: 'atomic_action', action: { op: 'click', ref: 'd1' }, rationale: 'single close', goalStatus: 'continuing' }),
          latencyMs: 5,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      tuning: { promptMode: 'v3.2' },
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'read_write' },
    })
    // Neither a `verified_ui_affordance` entry nor any cross-kind confirmation borrow was promoted!
    expect(noBorrowRes.crossEpisodePriorsSnapshot?.priors.filter(p => p.kind === 'verified_ui_affordance')).toEqual([])

    let escStep = 0
    const escNoPromoteRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'esc-non-modal',
        gameId: 'esc-non-modal-game',
        displayName: 'Esc Non Modal Test',
        entryUrl: 'http://127.0.0.1:4173/esc',
        goal: 'Finish.',
        evaluator: { terminalPatterns: { win: ['Stage Cleared'] } },
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['keyboard', 'dom_ref'] },
        observe: async () => (escStep === 0 ? nonModalObsA : nonModalObsB),
        executeAction: async () => {
          escStep += 1
          return { dispatched: true, actionSummary: 'press_key:Escape', afterObservation: nonModalObsB, evidenceRefs: [] }
        },
      },
      modelAdapter: {
        invoke: async () => ({
          output: JSON.stringify({ kind: 'atomic_action', action: { op: 'press_key', key: 'Escape' }, rationale: 'esc', goalStatus: 'continuing' }),
          latencyMs: 5,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      tuning: { promptMode: 'v3.2' },
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'read_write' },
    })
    expect(escNoPromoteRes.crossEpisodePriorsSnapshot?.priors).toEqual([])

    // 5. `P1-07`: Suite `s` + Scenario `a` (`gameId = 's_a'`, `domainId = 's'`, `sessionId = 's_a'`) writes dead-end trap prior ->
    //    merges into persistent domain `'s'` -> Scenario `b` (`gameId = 's_b'`, `domainId = 's'`, `sessionId = 's_b'`) reads & injects it!
    const forkSceneObs: AtomicSurfaceObservation = {
      observationId: 'fork-1',
      surfaceHash: 'fork-h1',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [{ region: 'dialog', text: 'Choose corridor' }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Left Door', disabled: false, inDialog: true, bbox: { x: 380, y: 360, width: 140, height: 42 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Right Door', disabled: false, inDialog: true, bbox: { x: 560, y: 360, width: 140, height: 42 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: ['fork-1'],
    }
    const badEndObs: AtomicSurfaceObservation = {
      ...forkSceneObs,
      observationId: 'fork-loss',
      surfaceHash: 'fork-h2',
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'BAD END' }],
      elements: [],
    }
    const winEndObs: AtomicSurfaceObservation = {
      ...forkSceneObs,
      observationId: 'fork-win',
      surfaceHash: 'fork-h3',
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'VICTORY' }],
      elements: [],
    }

    let ep1Step = 0
    const ep1Res = await runAtomicGameAgentSession({
      profile: {
        profileId: 's:a',
        domainId: 's',
        gameId: 's_a',
        displayName: 'Suite S Scenario A',
        entryUrl: 'http://127.0.0.1:4173/s/a',
        goal: 'Escape corridor.',
        evaluator: { terminalPatterns: { loss: ['BAD END'], win: ['VICTORY'] } },
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      sessionId: 's_a',
      persistentDomainId: 's',
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref', 'pointer'] },
        observe: async () => (ep1Step === 0 ? forkSceneObs : badEndObs),
        executeAction: async () => {
          ep1Step += 1
          return { dispatched: true, actionSummary: 'click:e1', afterObservation: badEndObs, evidenceRefs: [] }
        },
      },
      modelAdapter: {
        invoke: async () => ({
          output: JSON.stringify({ kind: 'atomic_action', action: { op: 'click', ref: 'e1' }, rationale: 'try left', goalStatus: 'continuing' }),
          latencyMs: 5,
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      tuning: { promptMode: 'v3.2' },
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'read_write' },
    })
    expect(ep1Res.crossEpisodePriorsSnapshot?.domainScopeId).toBe('s')
    expect(ep1Res.crossEpisodePriorsSnapshot?.priors).toHaveLength(1)
    expect(ep1Res.crossEpisodePriorsSnapshot?.priors[0]!.actionKey).toBe('click:choice#1')

    const persistedSuiteMemory = mergeSessionIntoPersistentMemory(undefined, {
      gameId: 's',
      crossEpisodePriors: ep1Res.crossEpisodePriorsSnapshot,
    })
    expect(persistedSuiteMemory.gameId).toBe('s')
    expect(persistedSuiteMemory.crossEpisodePriorsJson).toBeTruthy()

    let ep2Step = 0
    const ep2Prompts: string[] = []
    await runAtomicGameAgentSession({
      profile: {
        profileId: 's:b',
        domainId: 's',
        gameId: 's_b',
        displayName: 'Suite S Scenario B',
        entryUrl: 'http://127.0.0.1:4173/s/b',
        goal: 'Escape corridor safely.',
        evaluator: { terminalPatterns: { loss: ['BAD END'], win: ['VICTORY'] } },
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      sessionId: 's_b',
      persistentDomainId: 's',
      persistentMemory: persistedSuiteMemory,
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref', 'pointer'] },
        observe: async () => (ep2Step === 0 ? forkSceneObs : winEndObs),
        executeAction: async () => {
          ep2Step += 1
          return { dispatched: true, actionSummary: 'click:e2', afterObservation: winEndObs, evidenceRefs: [] }
        },
      },
      modelAdapter: {
        invoke: async (inv) => {
          const user = (inv.input as { user: string }).user
          if (user.startsWith('Step '))
            ep2Prompts.push(user)
          return {
            output: JSON.stringify({ kind: 'atomic_action', action: { op: 'click', ref: 'e2' }, rationale: 'avoid trap choice#1', goalStatus: 'continuing' }),
            latencyMs: 5,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 2,
      tuning: { promptMode: 'v3.2' },
      runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'read' },
    })
    expect(ep2Prompts[0]).toContain('[Cross-Episode Procedural Priors]')
    expect(ep2Prompts[0]).toContain('click:choice#1')
  })
})
