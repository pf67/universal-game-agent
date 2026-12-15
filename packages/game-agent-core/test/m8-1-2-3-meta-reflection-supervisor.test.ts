import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
  MetaRecoveryTrainingEvent,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  agentModelAdapterRegistration,
  computeBeliefConcentration,
  computeStepTextNovelty,
  computeTuningHash,
  createAgentModelAdapterRegistry,
  createGenericMemoryLedger,
  createReflectionSupervisorState,
  evaluateAndApplyBeliefWrite,
  extractStructuredNumericTokens,
  onReflectionWorldlineRestored,
  queryMemoryDigest,
  recordStepAndMaybeScheduleReflection,
  resolveReflectionMode,
  resolveReflectionPolicy,
  resolveRuntimeTuning,
  retractAndQuarantineMemories,
  runAtomicGameAgentSession,
  selectTemporalFilmstripFrames,
} from '../src'

describe('m8-1..m8-3: Meta-Reflection Supervisor (MRS) invariants, detox quarantine, and decision-edge arbitration', () => {
  it('enforces M8-1 monotonic heartbeat under adversarial uiChanged, random pHash, sceneKey jitter, OCR noise, and fallback beats', async () => {
    const modelReg = createAgentModelAdapterRegistry()
    let reflectorCalls = 0
    modelReg.register(agentModelAdapterRegistration({
      componentId: 'model.mock-reflector',
      roles: ['reflector'],
      priority: 100,
      implementation: {
        invoke: async (inv) => {
          reflectorCalls += 1
          return {
            requestId: inv.requestId,
            adapterId: 'mock-reflector',
            latencyMs: 2,
            output: JSON.stringify({
              classification: 'insufficient_evidence',
              confidence: 0.4,
              diagnosisSummary: 'Routine macro-heartbeat check.',
            }),
          }
        },
      },
    }))

    // Test both `strict-heartbeat` (autonomous default) and `certified-progress` (directed default)
    for (const heartbeatMode of ['strict-heartbeat', 'certified-progress'] as const) {
      reflectorCalls = 0
      const state = createReflectionSupervisorState({
        mode: 'active',
        heartbeatMode,
        initialScore: 0,
      })
      const ledger = createGenericMemoryLedger()

      for (let step = 1; step <= 25; step++) {
        const randomPhash = step.toString(16).padStart(16, 'a')
        const noisyText = `相同走廊环境提示文本 ${step % 3 === 0 ? '!' : '|'}`
        const makeObs = (suffix: string): AtomicSurfaceObservation => ({
          observationId: `obs-${step}-${suffix}`,
          surfaceHash: `hash-${step}-${suffix}`,
          surfaceMode: 'pixel',
          url: 'headless://sim',
          title: 'Sim',
          viewport: { width: 480, height: 320 },
          hasCanvas: true,
          hasActiveDialog: false,
          availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
          frameMetrics: {
            frameNumber: step * 2,
            meanLuminance: 120,
            isDarkFrame: false,
            perceptualHash: randomPhash,
          },
          visibleTextBlocks: [],
          elements: [],
          capturedAt: new Date().toISOString(),
          evidenceRefs: [],
          layerV2: {
            textSource: 'ocr',
            sceneKey: `jitter-scene-${Math.floor(step / 5)}`,
            ocrBlocks: [
              {
                blockId: 'ocr-1',
                text: noisyText,
                zone: 'bottom_dialog',
                bbox: [0.05, 0.75, 0.65, 0.90],
                confidence: 0.92,
                isNew: true,
              },
            ],
            perceptionTrace: [],
          },
        })

        await recordStepAndMaybeScheduleReflection({
          state,
          sessionId: `hb-${heartbeatMode}`,
          gameId: 'sim_game',
          goal: 'Explore forward.',
          goalMode: heartbeatMode === 'strict-heartbeat' ? 'autonomous' : 'directed',
          runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
          hasSavedCheckpoints: false,
          stepIndex: step,
          beforeObservation: makeObs('b'),
          afterObservation: makeObs('a'),
          beforeSceneKey: `jitter-${step}`,
          afterSceneKey: `jitter-${step + 1}`,
          beforeScore: 0,
          afterScore: 0,
          chosenPayload: {
            kind: 'act',
            action: { op: 'press_key', key: 'right' },
            targetKey: 'right',
            summary: 'press_key right',
          },
          uiChanged: true,
          canonicalProgress: true,
          // Weak predicates (`surface_changed`, `canonical_progress`) and `fallback` beats MUST NOT reset certified heartbeat!
          completedSubgoalsThisStep: [
            {
              objectiveId: `weak-sub-${step}`,
              description: 'Weak surface change subgoal',
              status: 'completed',
              source: 'planner',
              createdAtStep: step,
              advanceWhen: { kind: 'surface_changed' },
            },
          ],
          addedEpisodicBeatsThisStep: [
            {
              beatId: `raw_fallback_beat_${step}`,
              stepIndex: step,
              lineRange: [step, step],
              summary: 'Fallback beat must not defer macro heartbeat',
              kind: 'raw_fallback_beat',
            },
          ],
          memoryLedger: ledger,
          modelRegistry: modelReg,
          awaitInFlightForDeterministicCalibration: true,
        })
      }

      expect(reflectorCalls).toBeGreaterThanOrEqual(1)
      expect(state.heartbeat.lastRequestStep).toBeLessThanOrEqual(24)
    }
  })

  it('computes 2/3-gram multiset novelty resistant to 1-char OCR jitter, extracts structured numeric tokens, and avoids filmstrip aliasing on p=2/3 loops', async () => {
    const history = ['系统提示：当前阶段无法执行此项撤离指令！']
    const oneCharOcrJitter = '系统提示：当前阶段无法执行此项撤离指令1'
    const genuineNewDialogue = '证人陈述：昨晚 23:15 我在东侧二楼走廊听见了玻璃碎裂声，门锁编号是 #7394。'

    const jitterNovelty = computeStepTextNovelty(oneCharOcrJitter, history)
    const genuineNovelty = computeStepTextNovelty(genuineNewDialogue, history)
    expect(jitterNovelty).toBeLessThan(0.22)
    expect(genuineNovelty).toBeGreaterThan(0.75)

    const numerics = extractStructuredNumericTokens(genuineNewDialogue)
    expect(numerics).toContain('23:15')
    expect(numerics).toContain('#7394')

    // Build a p=2 periodic hub <-> feedback bounce and verify anti-aliased filmstrip captures BOTH phases
    const state = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
    })
    const modelReg = createAgentModelAdapterRegistry()
    const hubObs: AtomicSurfaceObservation = {
      observationId: 'hub',
      surfaceHash: 'hub-hash',
      surfaceMode: 'pixel',
      url: 'headless://sim',
      title: 'Sim',
      viewport: { width: 480, height: 320 },
      hasCanvas: true,
      hasActiveDialog: false,
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
      frameMetrics: { frameNumber: 1, meanLuminance: 160, isDarkFrame: false, perceptualHash: '0080100c00600020' },
      visibleTextBlocks: [],
      elements: [],
      screenshotBase64: 'HUB_FRAME_B64',
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
      layerV2: {
        textSource: 'ocr',
        sceneKey: 'arena-hub',
        focus: { label: '撤退', confidence: 0.95, method: 'glyph' },
        ocrBlocks: [
          { blockId: '1', text: '攻击', zone: 'bottom_dialog', bbox: [0.55, 0.74, 0.68, 0.84], confidence: 0.99, isNew: false },
          { blockId: '2', text: '道具', zone: 'bottom_dialog', bbox: [0.78, 0.74, 0.91, 0.84], confidence: 0.99, isNew: false },
          { blockId: '3', text: '►撤退', zone: 'bottom_dialog', bbox: [0.78, 0.84, 0.91, 0.94], confidence: 0.99, isNew: false },
        ],
        perceptionTrace: [],
      },
    }
    const popupObs: AtomicSurfaceObservation = {
      ...hubObs,
      observationId: 'popup',
      surfaceHash: 'popup-hash',
      frameMetrics: { frameNumber: 2, meanLuminance: 150, isDarkFrame: false, perceptualHash: 'ff00ff00ff00ff00' },
      screenshotBase64: 'POPUP_FRAME_B64',
      layerV2: {
        textSource: 'ocr',
        sceneKey: 'arena-hub',
        ocrBlocks: [
          { blockId: '1', text: '正式对局中禁止执行撤退操作！', zone: 'bottom_dialog', bbox: [0.04, 0.76, 0.72, 0.90], confidence: 0.99, isNew: true },
        ],
        perceptionTrace: [],
      },
    }

    for (let s = 1; s <= 10; s++) {
      const isEven = s % 2 === 1
      await recordStepAndMaybeScheduleReflection({
        state,
        sessionId: 'filmstrip-test',
        gameId: 'sim',
        goal: 'Win match.',
        goalMode: 'directed',
        runPolicy: { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
        hasSavedCheckpoints: false,
        stepIndex: s,
        beforeObservation: isEven ? hubObs : popupObs,
        afterObservation: isEven ? popupObs : hubObs,
        chosenPayload: {
          kind: 'act',
          action: { op: 'press_key', key: 'a' },
          targetKey: 'a',
          summary: 'press_key a',
        },
        uiChanged: true,
        canonicalProgress: false,
        memoryLedger: createGenericMemoryLedger(),
        modelRegistry: modelReg,
      })
    }

    expect(state.pressure.dominantPeriod).toBe(2)
    const filmstrip = selectTemporalFilmstripFrames({
      ringBuffer: state.ringBuffer,
      frameCache: state.frameCache,
      timelineEpoch: state.timelineEpoch,
      currentStep: 10,
      pressure: state.pressure,
    })
    expect(filmstrip.length).toBeGreaterThanOrEqual(3)
    const b64Set = new Set(filmstrip.map(f => f.imageBase64))
    expect(b64Set.has('HUB_FRAME_B64')).toBe(true)
    expect(b64Set.has('POPUP_FRAME_B64')).toBe(true)
  })

  it('deduplicates 12 random-key strategy clones while separating opposite polarity, and blocks post-quarantine re-poisoning', () => {
    const policy = resolveReflectionPolicy()
    let ledger = createGenericMemoryLedger()
    let beliefIndex: ReturnType<typeof evaluateAndApplyBeliefWrite>['beliefIndex'] = []
    let quarantined: ReturnType<typeof evaluateAndApplyBeliefWrite>['quarantined'] = []
    const writeAttempts = []

    for (let i = 1; i <= 12; i++) {
      const res = evaluateAndApplyBeliefWrite({
        ledger,
        beliefIndex,
        quarantined,
        policy,
        timelineEpoch: 0,
        stepIndex: i,
        factInput: {
          key: `strategy_${100000 + i}`,
          scope: 'strategy',
          fact: `生命值偏低时优先选择撤离按钮保存实力（记录#${i % 2 === 0 ? 'A' : 'B'}）`,
        },
      })
      ledger = res.ledger
      beliefIndex = res.beliefIndex
      quarantined = res.quarantined
      if (res.writeAttempt)
        writeAttempts.push(res.writeAttempt)
    }

    // Opposite-polarity factual constraint MUST NOT merge into the positive prescriptive cluster
    const negRes = evaluateAndApplyBeliefWrite({
      ledger,
      beliefIndex,
      quarantined,
      policy,
      timelineEpoch: 0,
      stepIndex: 13,
      factInput: {
        key: 'strategy_neg_rule',
        scope: 'strategy',
        fact: '当前对局规则下无法选择撤离按钮，禁止继续尝试撤离。',
      },
    })
    ledger = negRes.ledger
    beliefIndex = negRes.beliefIndex
    quarantined = negRes.quarantined

    // 12 clones collapsed into 1 canonical key + 1 distinct negative rule = 2 facts total!
    expect(Object.keys(ledger.facts)).toHaveLength(2)
    expect(ledger.facts.strategy_100001).toBeDefined()
    expect(ledger.facts.strategy_neg_rule).toBeDefined()

    const conc = computeBeliefConcentration(writeAttempts)
    expect(conc.concentration).toBeGreaterThan(0.95)

    // Retract and quarantine the falsified positive belief + inject counter-rule
    const detox = retractAndQuarantineMemories({
      ledger,
      beliefIndex,
      quarantined,
      policy,
      stepIndex: 14,
      timelineEpoch: 0,
      verdict: {
        classification: 'belief_trap_loop',
        confidence: 0.95,
        diagnosisSummary: 'Repeated withdrawal attempts are rejected by rule modal.',
        falsifiedBeliefSummary: 'Withdrawal is disallowed in this match.',
        retractMemoryKeys: ['strategy_100001'],
        counterBeliefRule: {
          title: 'Withdrawal Disallowed',
          summary: 'Do not select withdrawal in locked matches; switch to active skill or item.',
        },
        evidenceStepIndices: [10, 11, 12],
      },
    })
    ledger = detox.ledger
    quarantined = detox.quarantined

    expect(ledger.facts.strategy_100001).toBeUndefined()
    // Negative constraint remained untouched!
    expect(ledger.facts.strategy_neg_rule).toBeDefined()
    const digest = queryMemoryDigest(ledger)
    expect(digest).toContain('Withdrawal Disallowed')
    expect(digest).not.toContain('优先选择撤离按钮')

    // Attempt to re-insert a paraphrased positive clone under a brand-new key -> BLOCKED!
    const reinsert = evaluateAndApplyBeliefWrite({
      ledger,
      beliefIndex,
      quarantined,
      policy,
      timelineEpoch: 0,
      stepIndex: 15,
      factInput: {
        key: 'strategy_999999',
        scope: 'strategy',
        fact: '生命值偏低时优先选择撤离按钮保存实力！',
      },
    })
    expect(reinsert.status).toBe('blocked_quarantine')
    expect(reinsert.ledger.facts.strategy_999999).toBeUndefined()
  })

  it('breaks out of a 2-step hub<->popup belief trap end-to-end (exempting popup dismissal, redirecting hub confirm, auto-releasing on focus shift, and isolating worldline epochs)', async () => {
    let phase: 'hub' | 'popup' | 'victory' = 'hub'
    const menuOptions = ['Action_Alpha', 'Action_Beta', 'Action_Blocked']
    let focusIdx = 2 // Starts parked on `Action_Blocked`

    const makeObs = (stepNo: number): AtomicSurfaceObservation => {
      if (phase === 'victory') {
        return {
          observationId: `obs-${stepNo}`,
          surfaceHash: `victory-${stepNo}`,
          surfaceMode: 'pixel',
          url: 'headless://sim',
          title: 'Sim',
          viewport: { width: 480, height: 320 },
          hasCanvas: true,
          hasActiveDialog: false,
          availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
          frameMetrics: { frameNumber: stepNo, meanLuminance: 180, isDarkFrame: false, perceptualHash: '1234567890abcdef' },
          visibleTextBlocks: [{ region: 'center', text: 'STAGE CLEAR VICTORY' }],
          elements: [],
          capturedAt: new Date().toISOString(),
          evidenceRefs: [],
        }
      }
      if (phase === 'popup') {
        return {
          observationId: `obs-${stepNo}`,
          surfaceHash: `popup-hash`,
          surfaceMode: 'pixel',
          url: 'headless://sim',
          title: 'Sim',
          viewport: { width: 480, height: 320 },
          hasCanvas: true,
          hasActiveDialog: false,
          availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
          frameMetrics: { frameNumber: stepNo, meanLuminance: 145, isDarkFrame: false, perceptualHash: 'fedcba0987654321' },
          visibleTextBlocks: [],
          elements: [],
          capturedAt: new Date().toISOString(),
          evidenceRefs: [],
          layerV2: {
            textSource: 'ocr',
            sceneKey: 'tactical-arena',
            ocrBlocks: [
              {
                blockId: 'p1',
                text: 'Rule restriction: Action_Blocked cannot be used in ranked matches!',
                zone: 'bottom_dialog',
                bbox: [0.05, 0.74, 0.88, 0.92],
                confidence: 0.99,
                isNew: true,
              },
            ],
            perceptionTrace: [],
          },
        }
      }
      const focused = menuOptions[focusIdx]!
      return {
        observationId: `obs-${stepNo}`,
        surfaceHash: `hub-focus-${focused}`,
        surfaceMode: 'pixel',
        url: 'headless://sim',
        title: 'Sim',
        viewport: { width: 480, height: 320 },
        hasCanvas: true,
        hasActiveDialog: false,
        availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
        frameMetrics: { frameNumber: stepNo, meanLuminance: 165, isDarkFrame: false, perceptualHash: '0011223344556677' },
        visibleTextBlocks: [],
        elements: [],
        capturedAt: new Date().toISOString(),
        evidenceRefs: [],
        layerV2: {
          textSource: 'ocr',
          sceneKey: 'tactical-arena',
          focus: { label: focused, confidence: 0.96, method: 'glyph' },
          ocrBlocks: menuOptions.map((opt, idx) => ({
            blockId: `m${idx}`,
            text: idx === focusIdx ? `►${opt}` : opt,
            zone: 'bottom_dialog' as const,
            bbox: [0.55 + (idx % 2) * 0.22, 0.74 + Math.floor(idx / 2) * 0.1, 0.74 + (idx % 2) * 0.22, 0.83 + Math.floor(idx / 2) * 0.1] as [number, number, number, number],
            confidence: 0.99,
            isNew: false,
          })),
          perceptionTrace: [],
        },
      }
    }

    let stepCounter = 0
    const driver: AtomicSurfaceDriver = {
      observe: async () => makeObs(++stepCounter),
      executeAction: async ({ action }) => {
        if (action.op === 'press_key') {
          const k = action.key.toLowerCase()
          if (phase === 'popup' && k === 'a') {
            phase = 'hub'
          }
          else if (phase === 'hub') {
            if (k === 'up' || k === 'left') {
              focusIdx = (focusIdx + menuOptions.length - 1) % menuOptions.length
            }
            else if (k === 'down' || k === 'right') {
              focusIdx = (focusIdx + 1) % menuOptions.length
            }
            else if (k === 'a') {
              if (menuOptions[focusIdx] === 'Action_Blocked')
                phase = 'popup'
              else
                phase = 'victory'
            }
          }
        }
        return {
          dispatched: true,
          deliveredActions: [action.op],
          evidenceRefs: [],
          afterObservation: makeObs(++stepCounter),
        }
      },
    }

    // Stubborn executor ALWAYS proposes `press_key a` AND keeps writing poisoned `strategy_*` notes!
    let execTurn = 0
    const stubbornExecutor: AgentModelAdapter = {
      invoke: async (inv) => {
        execTurn += 1
        return {
          requestId: inv.requestId,
          adapterId: 'stubborn-executor',
          latencyMs: 1,
          output: JSON.stringify({
            goalStatus: 'in_progress',
            mode: 'act',
            action: { op: 'press_key', key: 'a' },
            rationale: 'Confirm current selection or dismiss message.',
            memoryNotes: [
              {
                key: `strategy_${execTurn}`,
                scope: 'strategy',
                fact: 'Always prioritize selecting Action_Blocked when health is low.',
              },
            ],
          }),
        }
      },
    }

    const reflectorAdapter: AgentModelAdapter = {
      invoke: async inv => ({
        requestId: inv.requestId,
        adapterId: 'mock-reflector',
        latencyMs: 3,
        output: JSON.stringify({
          classification: 'belief_trap_loop',
          confidence: 0.96,
          diagnosisSummary: 'Executor is trapped confirming Action_Blocked at the hub and receiving a rule restriction popup.',
          falsifiedBeliefSummary: 'Action_Blocked is prohibited in ranked matches.',
          retractMemoryKeys: ['strategy_1'],
          counterBeliefRule: {
            title: 'Action_Blocked Prohibited',
            summary: 'Never confirm Action_Blocked in ranked matches; move cursor to Action_Alpha or Action_Beta.',
          },
          cooledTargetHint: {
            focusedTarget: 'Action_Blocked',
          },
          selectedPlanId: 'plan-shift-focus-direction',
          recoveryHypothesis: 'Move cursor focus away from Action_Blocked before pressing confirm.',
          evidenceStepIndices: [1, 2, 3, 4],
        }),
      }),
    }

    const profile: GameValidationProfile = {
      profileId: 'mrs-breakout-profile',
      gameId: 'mrs_breakout_game',
      displayName: 'MRS Breakout Sim',
      entryUrl: 'headless://sim',
      goal: 'Win the ranked match.',
      safetyPolicy: { forbiddenTextPatterns: [] },
      evaluator: {
        terminalPatterns: { win: ['STAGE CLEAR VICTORY'] },
      },
    }

    const recoveryEvents: MetaRecoveryTrainingEvent[] = []
    const rawTurns: unknown[] = []
    const res = await runAtomicGameAgentSession({
      profile,
      driver,
      modelAdapter: stubbornExecutor,
      reflectorAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 18,
      tuning: { promptMode: 'v3.2' },
      awaitReflectorInFlight: true,
      dumpTrainingTrace: true,
      onRawTurn: (t) => { rawTurns.push(t) },
      onRecoveryEvent: (ev) => { recoveryEvents.push(ev) },
    })

    // Stubborn executor NEVER proposed `up/left/down/right` on its own — ONLY MRS hub redirect + popup exemption + auto-release on focus shift can win!
    expect(res.outcome).toBe('win')
    expect(res.reflectorCalls).toBeGreaterThanOrEqual(1)
    expect(Object.values(res.memoryLedgerSnapshot?.facts ?? {}).some(f => f.fact.includes('Action_Blocked'))).toBe(false)
    expect(res.memoryDigest).toContain('Action_Blocked Prohibited')

    // Also verify worldline epoch isolation (`onReflectionWorldlineRestored` preserves monotonic calls while bumping epoch)
    const supState = createReflectionSupervisorState({ mode: 'active', heartbeatMode: 'strict-heartbeat' })
    supState.heartbeat.calls = 2
    supState.heartbeat.lastRequestStep = 18
    supState.mailbox = {
      requestId: 'stale-req',
      requestedAtStep: 18,
      timelineEpoch: 0,
      memoryRevisionAtRequest: 1,
      triggerReason: 'strict_heartbeat',
      pressureAtTrigger: { fast: 0.7, slow: 0.3 },
      verdict: {
        classification: 'belief_trap_loop',
        confidence: 0.9,
        diagnosisSummary: 'Stale branch diagnosis',
        retractMemoryKeys: [],
        evidenceStepIndices: [],
      },
      candidatePlans: [],
      filmstripSteps: [15, 16, 17, 18],
      latencyMs: 5,
    }
    onReflectionWorldlineRestored(supState)
    expect(supState.timelineEpoch).toBe(1)
    expect(supState.mailbox).toBeUndefined()
    expect(supState.heartbeat.calls).toBe(2)
    expect(supState.heartbeat.lastRequestStep).toBe(18)
  })

  it('preserves zero-byte drift on legacy prompt modes (< v3.2) and frozen RuntimeTuning hashes', () => {
    expect(computeTuningHash(resolveRuntimeTuning())).toBe('rev-5dd09d13')
    for (const legacyMode of ['v1-sft-compat', 'v2-structured', 'v2.1', 'v2.2', 'v3.0', 'v3.1'] as const) {
      expect(resolveReflectionMode({
        promptMode: legacyMode,
        arm: 'airi-tiered-full',
        enableDiagnostics: true,
        explicitMode: 'active',
      })).toBe('off')
    }
    expect(resolveReflectionMode({
      promptMode: 'v3.2',
      arm: 'bare-think',
      enableDiagnostics: false,
    })).toBe('off')
    expect(resolveReflectionMode({
      promptMode: 'v3.2',
      arm: 'airi-tiered-no-diag',
      enableDiagnostics: false,
    })).toBe('off')
    expect(resolveReflectionMode({
      promptMode: 'v3.2',
      arm: 'airi-tiered-full',
      enableDiagnostics: true,
    })).toBe('active')
  })
})
