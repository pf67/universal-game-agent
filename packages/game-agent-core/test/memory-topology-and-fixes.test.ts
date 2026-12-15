import type { AtomicSurfaceObservation } from '../src'

import { describe, expect, it } from 'vitest'

import {
  advanceDiagnosticRecovery,
  buildAtomicGameAgentPrompt,
  computeDomSceneScopeKey,
  containsSessionLocalId,
  createAgentDiagnosticTrigger,
  createAgentToolAdapterRegistry,
  createAtomicSurfaceToolAdapters,
  createDeterministicDiagnosticAssessment,
  createGenericMemoryLedger,
  createGenericVisualPlaceMemory,
  diagnosticRecoveryMadeProgress,
  extractPersistentMemoryState,
  foldSceneFactsOnTransition,
  formatCausalResolutionRule,
  isDirectionalMovementDiagnosis,
  queryMemoryDigest,
  queryVisualPlaceTopology,
  recordMacroOutcome,
  recordVisualPlace,
  recordVisualPlaceActionOutcome,
  recordVisualPlaceTransition,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
  upsertLearnedMacro,
  upsertLearnedRule,
  upsertMemoryFact,
  verifyToolTransactionWithMutationGuard,
} from '../src'
import {
  createMockPixelGamepadAtomicProfile,
  createMockPixelGamepadAtomicSurface,
} from '../src/testing'

describe('r0.5 memory recency/lifetime, state-transition graph topology, P0-1 scoped diagnosis, and P0-2 prompt modes', () => {
  it('ranks cold-query memory facts by stepIndex desc in v2 while preserving v1 insertion-order option for v1-sft-compat', () => {
    let ledger = createGenericMemoryLedger()
    for (let step = 1; step <= 18; step += 1) {
      ledger = upsertMemoryFact(ledger, {
        key: `fact_${step}`,
        scope: 'spatial',
        fact: step === 4 ? 'Ancient sanctuary key discovered' : `Observed corridor marker ${step}`,
        stepIndex: step,
      })
    }

    const coldDigest = queryMemoryDigest(ledger)
    expect(coldDigest).toContain('fact_18')
    expect(coldDigest).toContain('fact_17')
    expect(coldDigest).not.toContain('fact_1:')

    const v1CompatDigest = queryMemoryDigest(ledger, {
      preserveInsertionOrderWhenNoKeywords: true,
    })
    expect(v1CompatDigest).toContain('fact_1:')
    expect(v1CompatDigest).not.toContain('fact_18')

    const keywordDigest = queryMemoryDigest(ledger, {
      activeKeywords: ['sanctuary'],
    })
    const lines = keywordDigest.split('\n').filter(line => line.startsWith('- (spatial)'))
    expect(lines[0]).toContain('fact_4')
    expect(lines[1]).toContain('fact_18')
  })

  it('folds turn/scene facts, keeps diagnostic rules episode-scoped & ID-free, and only persists rules with verifiedCount >= 2 (P1-3)', () => {
    let ledger = createGenericMemoryLedger()
    ledger = foldSceneFactsOnTransition(ledger, 'place-001', 1)
    ledger = upsertMemoryFact(ledger, {
      key: 'ephemeral_hint',
      scope: 'ui',
      fact: 'Cursor blinked on tile',
      lifetime: 'turn',
      stepIndex: 1,
    })
    ledger = upsertMemoryFact(ledger, {
      key: 'room1_door',
      scope: 'room',
      fact: 'North passage blocked in place-001',
      lifetime: 'scene',
      sceneKey: 'place-001',
      stepIndex: 1,
    })
    ledger = upsertMemoryFact(ledger, {
      key: 'global_mechanic',
      scope: 'mechanics',
      fact: 'Press B cancels submenus cleanly',
      lifetime: 'persistent',
      stepIndex: 1,
    })

    const trigger = createAgentDiagnosticTrigger({
      kind: 'repeated_action_no_progress',
      observations: [{
        frameId: 's1',
        stateRevision: 1,
        taskSignature: 't',
        dispatchedActionCount: 1,
        progress: false,
        evidenceRefs: ['e1'],
      }],
      summary: 'Repeated north move stalled.',
    })
    const diag = createDeterministicDiagnosticAssessment({
      timelineId: 'sess',
      stateRevision: 1,
      trigger,
      failedApproachSignatures: ['press_key:key:up'],
      surfaceScope: 'place-006|rev-0f4d61f7',
    })
    const episodeDiagRule = formatCausalResolutionRule({
      diagnosis: diag,
      effectiveActionSummary: 'press_key right',
      semanticContext: 'pixel_scene(lum=95)',
      promptMode: 'v2-structured',
    })
    expect(episodeDiagRule.lifetime).toBe('episode')
    expect(containsSessionLocalId(episodeDiagRule.summary)).toBe(false)

    // Single creation (verifiedCount = 1) must NOT leak into cross-episode persistent memory
    ledger = upsertLearnedRule(ledger, episodeDiagRule)
    expect(Object.keys(extractPersistentMemoryState(ledger).rules)).toEqual([])

    // Even if verified twice, a rule containing session-local place-xxx or rev-xxxx IDs is never persisted
    ledger = upsertLearnedRule(ledger, {
      ruleId: 'polluted_id_rule',
      title: 'Bad Scope Rule',
      summary: 'Blocked at place-006 -> rev-0f4d61f7',
      sourceRef: 'diag',
      lifetime: 'episode',
    })
    ledger = upsertLearnedRule(ledger, {
      ruleId: 'polluted_id_rule',
      title: 'Bad Scope Rule',
      summary: 'Blocked at place-006 -> rev-0f4d61f7',
      sourceRef: 'diag',
      lifetime: 'episode',
    })

    // Second verification of clean ID-free rule promotes it for persistent extraction
    ledger = upsertLearnedRule(ledger, {
      ...episodeDiagRule,
      ruleId: 'clean_verified_rule',
    })
    ledger = upsertLearnedRule(ledger, {
      ...episodeDiagRule,
      ruleId: 'clean_verified_rule',
    })

    ledger = upsertLearnedRule(ledger, {
      ruleId: 'explicit_persistent_rule',
      title: 'Menu Cancel',
      summary: 'B exits nested menus',
      sourceRef: 'test',
      lifetime: 'persistent',
    })
    ledger = upsertLearnedMacro(ledger, {
      macroId: 'verified_corridor',
      name: 'Corridor Walk',
      description: 'Walk right 2',
      steps: [{ op: 'press_key', key: 'right', repeat: 2 }],
    })
    ledger = recordMacroOutcome(ledger, 'verified_corridor', true)

    ledger = foldSceneFactsOnTransition(ledger, 'place-001', 2)
    expect(ledger.facts.ephemeral_hint).toBeUndefined()
    expect(ledger.facts.room1_door).toBeDefined()

    ledger = foldSceneFactsOnTransition(ledger, 'place-002', 3)
    expect(ledger.facts.room1_door).toBeUndefined()

    const persistent = extractPersistentMemoryState(ledger)
    expect(Object.keys(persistent.facts)).toEqual(['global_mechanic'])
    expect(Object.keys(persistent.rules).sort()).toEqual(['clean_verified_rule', 'explicit_persistent_rule'])
    expect(Object.keys(persistent.macros)).toEqual(['verified_corridor'])
  })

  it('tracks state-transition graph edges, caps landmark growth (P2-4), and gates memory.query_topology on v2-structured (P0-2)', async () => {
    let mem = createGenericVisualPlaceMemory()
    const h1 = '0000000000000000'
    const h2 = 'ffff000000000000'
    const h3 = 'ffffffff00000000'

    mem = recordVisualPlace(mem, { perceptualHash: h1, isDarkFrame: false }, 1).memory
    mem = recordVisualPlace(mem, { perceptualHash: h2, isDarkFrame: false }, 2).memory
    mem = recordVisualPlace(mem, { perceptualHash: h3, isDarkFrame: false }, 3).memory

    mem = recordVisualPlaceActionOutcome(mem, 'place-003', 'up', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-003', 'up', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-003', 'down', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-003', 'down', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-003', 'right', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-003', 'right', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-003', 'left', 'changed')
    mem = recordVisualPlaceTransition(mem, {
      fromPlaceId: 'place-003',
      toPlaceId: 'place-002',
      actionKey: 'left',
      stepIndex: 4,
    })

    mem = recordVisualPlaceActionOutcome(mem, 'place-002', 'up', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-002', 'up', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-002', 'down', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-002', 'down', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-002', 'right', 'changed')
    mem = recordVisualPlaceActionOutcome(mem, 'place-002', 'left', 'jumped')
    mem = recordVisualPlaceTransition(mem, {
      fromPlaceId: 'place-002',
      toPlaceId: 'place-001',
      actionKey: 'left',
      stepIndex: 5,
      isLargeJump: true,
    })
    mem = recordVisualPlaceActionOutcome(mem, 'place-001', 'right', 'changed')
    mem = recordVisualPlaceActionOutcome(mem, 'place-001', 'left', 'unchanged')
    mem = recordVisualPlaceActionOutcome(mem, 'place-001', 'left', 'unchanged')

    const topo = queryVisualPlaceTopology(mem, {
      currentPlaceId: 'place-003',
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
    })
    expect(topo.unexploredActions).toEqual([])
    expect(topo.blockedActions).toEqual(['up', 'down', 'right'])
    expect(topo.nearestFrontier?.targetPlaceId).toBe('place-001')
    expect(topo.nearestFrontier?.path.map(p => p.actionKey)).toEqual(['left', 'left'])

    // P2-4: Cap landmarks (maxLandmarks=1, maxAnchors=3) so repeated battle jumps cannot starve new anchors
    let cappedMem = recordVisualPlace(mem, { perceptualHash: 'ffffffffffff0000', isDarkFrame: false }, 10, undefined, {
      maxAnchors: 3,
      maxLandmarks: 1,
      isLandmark: true,
    }).memory
    cappedMem = recordVisualPlace(cappedMem, { perceptualHash: 'ffffffffffffffff', isDarkFrame: false }, 11, undefined, {
      maxAnchors: 3,
      maxLandmarks: 1,
    }).memory
    expect(cappedMem.anchors.length).toBe(3)
    expect(cappedMem.anchors.map(a => a.placeId)).toContain('place-005')

    // P0-2: v1-sft-compat omits memory.query_topology; v2-structured registers it
    const v1Registry = createAgentToolAdapterRegistry(createAtomicSurfaceToolAdapters({
      driver: createMockPixelGamepadAtomicSurface(),
      safetyPolicy: createMockPixelGamepadAtomicProfile().safetyPolicy,
      getPlaceMemory: () => mem,
      tuning: resolveRuntimeTuning({ promptMode: 'v1-sft-compat' }),
    }))
    expect(v1Registry.resolveInspectCapability('memory.query_topology')).toHaveLength(0)

    const v2Registry = createAgentToolAdapterRegistry(createAtomicSurfaceToolAdapters({
      driver: createMockPixelGamepadAtomicSurface(),
      safetyPolicy: createMockPixelGamepadAtomicProfile().safetyPolicy,
      getPlaceMemory: () => mem,
      tuning: resolveRuntimeTuning({ promptMode: 'v2-structured' }),
    }))
    const topoTool = v2Registry.resolveInspectCapability('memory.query_topology')[0]!
    expect(topoTool.manifest.componentId).toBe('tool.memory-query-topology')
    const prep = topoTool.implementation.prepare({
      transactionId: 'tx-topo',
      capability: 'memory.query_topology',
      input: { placeId: 'place-003' },
      evidenceRefs: ['test'],
    })
    const insp = await topoTool.implementation.inspect!({
      requestId: 'tx-topo',
      capability: 'memory.query_topology',
      input: { placeId: 'place-003' },
      evidenceRefs: ['test'],
    })
    const ver = verifyToolTransactionWithMutationGuard({
      prepared: prep,
      dispatch: {
        transactionId: 'tx-topo',
        toolId: topoTool.manifest.componentId,
        status: 'dispatched',
        dispatchedAt: new Date().toISOString(),
        deliveredActions: ['memory.query_topology'],
        evidenceRefs: [],
      },
      verification: topoTool.implementation.verify({
        prepared: prep,
        dispatch: {
          transactionId: 'tx-topo',
          toolId: topoTool.manifest.componentId,
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: ['memory.query_topology'],
          evidenceRefs: [],
        },
        observation: insp.data,
        evidenceRefs: [],
      }),
    })
    expect(ver.status).toBe('confirmed')
  })

  it('enforces P0-1 diagnosis scope invariants: DOM scene key ignores text drift, strategic_regression ignores passive wait, and directional movement releases on new place', async () => {
    // 1. DOM scope key filters pure timer/text drift while reacting to dialog/button structure
    const baseDomObs: AtomicSurfaceObservation = {
      observationId: 'dom-1',
      surfaceHash: 'rev-11111111',
      url: 'https://board.local/match',
      viewport: { width: 1600, height: 1000 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'hud', text: 'Turn Timer: 29s' }],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Deploy Card', disabled: false },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Yield Turn', disabled: false },
      ],
      capturedAt: '2026-12-10T00:00:00.000Z',
      evidenceRefs: ['d1'],
    }
    const timerTickObs: AtomicSurfaceObservation = {
      ...baseDomObs,
      observationId: 'dom-2',
      surfaceHash: 'rev-22222222',
      visibleTextBlocks: [{ region: 'hud', text: 'Turn Timer: 24s | Opponent hovering...' }],
    }
    const modalOpenedObs: AtomicSurfaceObservation = {
      ...baseDomObs,
      observationId: 'dom-3',
      surfaceHash: 'rev-33333333',
      hasActiveDialog: true,
      elements: [
        ...baseDomObs.elements,
        { ref: 'e3', role: 'button', tag: 'button', name: 'Confirm Target', disabled: false, inDialog: true },
      ],
    }
    expect(computeDomSceneScopeKey(baseDomObs)).toBe(computeDomSceneScopeKey(timerTickObs))
    expect(computeDomSceneScopeKey(baseDomObs)).not.toBe(computeDomSceneScopeKey(modalOpenedObs))

    // 2. strategic_regression never qualifies as directional movement and never resolves on passive wait
    const stratDiag = createDeterministicDiagnosticAssessment({
      timelineId: 'heg',
      stateRevision: 49,
      trigger: createAgentDiagnosticTrigger({
        kind: 'strategic_regression',
        observations: [{
          frameId: 's49',
          stateRevision: 49,
          taskSignature: 'pass',
          dispatchedActionCount: 1,
          progress: true,
          objectiveProgress: false,
          isPassOrNoop: true,
          evidenceRefs: ['s49'],
        }],
        summary: 'Repeated passive passing lost board tempo.',
      }),
      failedApproachSignatures: ['click:让过', 'target:让过'],
      surfaceScope: computeDomSceneScopeKey(baseDomObs),
    })
    expect(isDirectionalMovementDiagnosis(stratDiag)).toBe(false)
    expect(diagnosticRecoveryMadeProgress(stratDiag, {
      frameId: 's51',
      stateRevision: 51,
      taskSignature: 'wait',
      actionSignature: 'wait:none',
      actionCategory: 'wait',
      dispatchedActionCount: 1,
      progress: true,
      objectiveProgress: false,
      isPassOrNoop: true,
      evidenceRefs: ['s51'],
    })).toBe(false)
    expect(advanceDiagnosticRecovery({
      diagnosis: { ...stratDiag, status: 'checking' },
      madeProgress: false,
      verificationFramesElapsed: 1,
      minimumVerificationFrames: 2,
    }).diagnosis.status).toBe('checking')

    // 3. Directional movement stall releases cleanly after agent-verified move into a new placeId
    let tile: 'alcove' | 'turn_corner' | 'goal_north' = 'alcove'
    let seq = 0
    const hashForTile = (t: typeof tile) =>
      t === 'alcove'
        ? '1111000000000000'
        : (t === 'turn_corner' ? '1111ffff00000000' : '1111ffffffff0000')

    const makeObs = (changed: boolean): AtomicSurfaceObservation => ({
      observationId: `ctx-diag-${++seq}`,
      surfaceHash: `hash-${tile}-${seq}`,
      surfaceMode: 'pixel',
      viewport: { width: 240, height: 160 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: ['up', 'down', 'left', 'right', 'a'],
      frameMetrics: {
        frameNumber: seq * 10,
        meanLuminance: 95,
        isDarkFrame: false,
        perceptualHash: hashForTile(tile),
      },
      diffFromPrevious: seq > 1
        ? {
            changed,
            addedElements: [],
            removedElements: [],
            changedElements: [],
            addedTextSnippets: [],
            removedTextSnippets: [],
            pixelDiffRatio: changed ? 0.16 : 0.001,
          }
        : undefined,
      visibleTextBlocks: [],
      elements: [],
      screenshotBase64: `FRAME_${tile}`,
      capturedAt: '2026-12-10T00:00:00.000Z',
      evidenceRefs: [`ctx:${tile}:${seq}`],
    })

    let lastChanged = false
    let upAttemptsInAlcove = 0

    const session = await runAtomicGameAgentSession({
      profile: {
        ...createMockPixelGamepadAtomicProfile(),
        successCriteria: {
          stableFrames: 1,
          noActiveDialog: true,
          scene_reached: {
            perceptualHash: '1111ffffffff0000',
          },
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 10,
      tuning: {
        promptMode: 'v2-structured',
        perception: { pixelTier2DualFrame: true },
      },
      enableModelGoalCompletion: true,
      driver: {
        observe: async () => makeObs(lastChanged),
        executeAction: async ({ action }) => {
          lastChanged = false
          if (action.op === 'press_key') {
            if (tile === 'alcove' && action.key === 'right') {
              tile = 'turn_corner'
              lastChanged = true
            }
            else if (tile === 'turn_corner' && action.key === 'up') {
              tile = 'goal_north'
              lastChanged = true
            }
          }
          return {
            dispatched: true,
            actionSummary: action.op === 'press_key' ? `press_key ${action.key}` : action.op,
            afterObservation: makeObs(lastChanged),
            evidenceRefs: ['ctx:act'],
          }
        },
      },
      modelAdapter: {
        invoke: async (invocation) => {
          const meta = (invocation.metadata ?? {}) as {
            diagnosis?: { diagnosisId: string, status: string, hypotheses: Array<{ hypothesisId: string }> }
          }
          const diag = meta.diagnosis && (meta.diagnosis.status === 'open' || meta.diagnosis.status === 'checking')
            ? meta.diagnosis
            : undefined

          if (tile === 'alcove') {
            if (!diag && upAttemptsInAlcove < 3) {
              upAttemptsInAlcove += 1
              return {
                requestId: invocation.requestId,
                adapterId: 'mock',
                latencyMs: 1,
                output: JSON.stringify({ mode: 'act', action: { op: 'press_key', key: 'up' }, rationale: 'Try north in alcove' }),
              }
            }
            return {
              requestId: invocation.requestId,
              adapterId: 'mock',
              latencyMs: 1,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'press_key', key: 'right' },
                rationale: 'Step right out of alcove',
                ...(diag
                  ? {
                      decisionAudit: {
                        diagnosisId: diag.diagnosisId,
                        acknowledgedHypothesisId: diag.hypotheses[0]!.hypothesisId,
                        changedApproach: true,
                        correctionSummary: 'North is blocked in alcove; move right to corner.',
                        verificationPlan: ['Reach corner tile'],
                      },
                    }
                  : {}),
              }),
            }
          }

          if (tile === 'turn_corner') {
            return {
              requestId: invocation.requestId,
              adapterId: 'mock',
              latencyMs: 1,
              output: JSON.stringify({ mode: 'act', action: { op: 'press_key', key: 'up' }, rationale: 'Turn north at corner' }),
            }
          }

          return {
            requestId: invocation.requestId,
            adapterId: 'mock',
            latencyMs: 1,
            output: JSON.stringify({ mode: 'act', action: { op: 'wait', ms: 500 }, goalStatus: 'achieved', rationale: 'Reached goal north' }),
          }
        },
      },
    })

    expect(session.outcome).toBe('completed')
    expect(session.auditRejections).toBe(0)
    expect(session.diagnosticTriggers).toContain('repeated_action_no_progress')
    expect(session.memoryDigest).toContain('Verified Correction')
    expect(containsSessionLocalId(session.memoryDigest)).toBe(false)
    expect(session.placeMemorySnapshot?.anchors.find(a => a.placeId === 'place-001')?.transitions?.right?.['place-002']?.count).toBe(1)

    // Verify P0-2: v1-sft-compat never attaches dualFrame, while v2-structured + pixelTier2DualFrame does
    const v1Prompt = buildAtomicGameAgentPrompt({
      profile: createMockPixelGamepadAtomicProfile(),
      toolDescriptors: [],
      observation: makeObs(true),
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: true,
      stepIndex: 3,
      previousScreenshotBase64: 'PRIOR_FRAME_B64',
      previousFrameWasDark: false,
      tuning: resolveRuntimeTuning({ promptMode: 'v1-sft-compat', perception: { pixelTier2DualFrame: true } }),
    })
    expect(v1Prompt.dualFrameAttached).toBe(false)
    expect(v1Prompt.user).not.toContain('dualFrame=prev_then_curr')

    const v2Prompt = buildAtomicGameAgentPrompt({
      profile: createMockPixelGamepadAtomicProfile(),
      toolDescriptors: [],
      observation: makeObs(true),
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: true,
      stepIndex: 3,
      previousScreenshotBase64: 'PRIOR_FRAME_B64',
      previousFrameWasDark: false,
      tuning: resolveRuntimeTuning({ promptMode: 'v2-structured', perception: { pixelTier2DualFrame: true } }),
    })
    expect(v2Prompt.dualFrameAttached).toBe(true)
    expect(v2Prompt.imagesBase64).toEqual(['PRIOR_FRAME_B64', 'FRAME_goal_north'])
    expect(v2Prompt.user).toContain('dualFrame=prev_then_curr')
  })
})
