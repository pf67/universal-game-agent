import type {
  AgentModelAdapter,
  AgentToolDescriptor,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
  PromptRenderMode,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  appendNarrativeLinesToTimeline,
  assertValidGoalModeAndPromptMode,
  computeGenericTextDigest,
  computeTuningHash,
  createGenericEntityTable,
  createMetaBranchMemoryState,
  createTimelineMemoryState,
  createUnifiedStateGraph,
  recordBranchOutcomeOnRestore,
  recordStateGraphScene,
  recordStateGraphTransition,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
  synthesizeAutonomousObjectiveIfNeeded,
  upsertEntityRecord,
  wakeupBlockedLeadsFromEntities,
} from '../src'

const MOCK_ISOLATION_PROFILE: GameValidationProfile = {
  profileId: 'm4-3-isolation-profile',
  gameId: 'mock_isolation_game',
  displayName: 'Mock Isolation Game',
  entryUrl: 'https://mock.local/isolation',
  goal: 'Explore rooms and uncover the truth.',
  intent: 'Explore rooms and uncover the truth.',
  safetyPolicy: {
    forbiddenTextPatterns: [],
  },
}

function createSingleStepCaptureHarness() {
  const obs: AtomicSurfaceObservation = {
    observationId: 'obs-iso-1',
    surfaceHash: 'rev-11223344',
    viewport: { width: 1000, height: 700 },
    hasCanvas: false,
    hasActiveDialog: false,
    visibleTextBlocks: [{ region: 'main', text: 'Grand Foyer with locked northern gate.' }],
    elements: [
      {
        ref: 'e1',
        source: 'dom',
        role: 'button',
        tag: 'button',
        name: 'Inspect Northern Gate',
        disabled: false,
        bbox: { x: 120, y: 240, width: 220, height: 48 },
      },
    ],
    capturedAt: '2026-12-11T00:00:00.000Z',
    evidenceRefs: ['dom:obs-iso-1'],
  }

  const driver: AtomicSurfaceDriver = {
    capabilities: {
      driverId: 'web-playwright',
      clockModel: 'turn_based_dom',
      inputModes: ['dom_ref', 'pointer'],
      nativeLayers: ['text', 'elements'],
    },
    observe: async () => structuredClone(obs),
    executeAction: async () => ({
      dispatched: true,
      actionSummary: 'click Inspect Northern Gate',
      afterObservation: structuredClone(obs),
      evidenceRefs: [],
    }),
  }

  let capturedSystem = ''
  let capturedUser = ''
  let capturedToolIds: string[] = []

  const modelAdapter: AgentModelAdapter = {
    invoke: async (inv) => {
      const input = inv.input as { system: string, user: string }
      const meta = (inv.metadata ?? {}) as { toolDescriptors?: AgentToolDescriptor[] }
      if (inv.role === 'strategist') {
        capturedSystem = input.system
        capturedUser = input.user
        capturedToolIds = (meta.toolDescriptors ?? []).map(t => t.componentId)
      }
      return {
        requestId: inv.requestId,
        adapterId: 'capture',
        model: 'capture',
        output: JSON.stringify({
          mode: 'act',
          action: { op: 'click', ref: 'e1' },
          goalStatus: 'in_progress',
          rationale: 'Inspect gate.',
        }),
        latencyMs: 1,
      }
    },
  }

  return {
    driver,
    modelAdapter,
    getCaptured: () => ({
      system: capturedSystem,
      user: capturedUser,
      toolIds: capturedToolIds,
    }),
  }
}

describe('m4-3 LeadLedger key-lock wakeup, autonomous goal synthesis, promptMode v3.1, and G3-A/G3-B gates', () => {
  it('enforces Guardrail G3-A: zero-byte prompt, tool-descriptor, and tuningHash drift on v1-sft-compat, v2.2, and v3.0 even when M4 memories are fully populated, while activating them in v3.1', async () => {
    // Verify exact frozen tuningHash values first
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v1-sft-compat' }))).toBe('rev-5dd09d13')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v2.2', perception: { pixelTier2DualFrame: true } }))).toBe('rev-ffd27bd2')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.0' }))).toBe('rev-d52a4580')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1' }))).toBe('rev-dd563470')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1', perception: { pixelTier2DualFrame: true } }))).toBe('rev-9837959b')

    // Build fully-loaded M4 state (EntityTable, LeadLedger, NarrativeArchive, EpisodicBeats, MetaBranchMemory)
    let sharedEntities = createGenericEntityTable()
    sharedEntities = upsertEntityRecord(sharedEntities, {
      entityKey: 'astral_silver_key',
      kind: 'item',
      label: '星象银匙',
      attrs: { held: true, code: '23:15' },
      stepIndex: 1,
    })

    let fullTimeline = createTimelineMemoryState({
      entityTable: sharedEntities,
      lastCuratedIndex: 2,
      lastDecisionArchiveIndex: 1,
      episodicBeats: [
        {
          beatId: 'beat-1-s1',
          stepIndex: 1,
          sceneKey: 'foyer',
          summary: '守钟人告知天顶停摆时刻为 23:15 且需星象银匙。',
          lineRange: [0, 2],
          kind: 'curated',
        },
      ],
      leadLedger: {
        revision: 2,
        leads: {
          lead_sanctum: {
            leadId: 'lead_sanctum',
            kind: 'locked_obstacle',
            title: 'Unlock northern sanctum with Astral Silver Key',
            evidenceQuote: 'Requires Astral Silver Key at 23:15.',
            requiredPrerequisite: '星象银匙',
            status: 'actionable',
            priority: 10,
            attempts: 0,
            createdAtStep: 1,
            updatedAtStep: 1,
          },
        },
      },
    })
    fullTimeline = appendNarrativeLinesToTimeline(fullTimeline, [
      { stepIndex: 1, sceneKey: 'foyer', speaker: '守钟人', text: '停摆时刻是 23:15。', source: 'dom' },
      { stepIndex: 1, sceneKey: 'foyer', speaker: '守钟人', text: '请收好这把星象银匙。', source: 'micro_step' },
    ]).timeline

    let fullMetaBranch = createMetaBranchMemoryState()
    fullMetaBranch = recordBranchOutcomeOnRestore(fullMetaBranch, {
      restoredSlotId: 'cp-1',
      fromSceneKey: 'fog_trap',
      restoredToSceneKey: 'foyer',
      lastActionSummary: 'click Fog Door',
      reason: 'Fog Door triggered collapse bad ending.',
      abandonedTimeline: fullTimeline,
      stepIndex: 1,
    })

    const frozenModes: Array<{ mode: PromptRenderMode, dualFrame?: boolean }> = [
      { mode: 'v1-sft-compat' },
      { mode: 'v2.2', dualFrame: true },
      { mode: 'v3.0' },
    ]

    for (const entry of frozenModes) {
      const tuning = {
        promptMode: entry.mode,
        ...(entry.dualFrame ? { perception: { pixelTier2DualFrame: true } } : {}),
      }

      // Baseline run without M4 timeline/lead/meta-branch state
      // (Note: v3.0 natively formats `entityTable`, so keep `initialEntityTable` matched for v3.0 while v1/v2.2 ignore even `entityTable`!)
      const baselineHarness = createSingleStepCaptureHarness()
      await runAtomicGameAgentSession({
        profile: MOCK_ISOLATION_PROFILE,
        driver: baselineHarness.driver,
        modelAdapter: baselineHarness.modelAdapter,
        arm: 'airi-tiered-full',
        maxSteps: 1,
        tuning,
        ...(entry.mode === 'v3.0' ? { initialEntityTable: sharedEntities } : {}),
      })
      const baselineSnap = baselineHarness.getCaptured()

      // Full M4-loaded run
      const loadedHarness = createSingleStepCaptureHarness()
      await runAtomicGameAgentSession({
        profile: MOCK_ISOLATION_PROFILE,
        driver: loadedHarness.driver,
        modelAdapter: loadedHarness.modelAdapter,
        arm: 'airi-tiered-full',
        maxSteps: 1,
        tuning,
        initialEntityTable: sharedEntities,
        initialTimelineMemory: fullTimeline,
        initialMetaBranchMemory: fullMetaBranch,
      })
      const loadedSnap = loadedHarness.getCaptured()

      // Byte-for-byte identity across system prompt, user prompt, and registered tools!
      expect(loadedSnap.system).toBe(baselineSnap.system)
      expect(loadedSnap.user).toBe(baselineSnap.user)
      expect(loadedSnap.toolIds).toEqual(baselineSnap.toolIds)
      expect(loadedSnap.toolIds).not.toContain('tool.memory-search-narrative')
      expect(loadedSnap.system).not.toContain('memory.search_narrative')
      expect(loadedSnap.user).not.toContain('[Leads]:')
      expect(loadedSnap.user).not.toContain('[Episodic Beats]:')
      expect(loadedSnap.user).not.toContain('[Cross-Branch Meta-Memory]:')
    }

    // Now verify `v3.1` DOES activate `memory.search_narrative` and all M4 slots, and freeze its exact tool-schema & prompt structure!
    const v31Harness = createSingleStepCaptureHarness()
    await runAtomicGameAgentSession({
      profile: MOCK_ISOLATION_PROFILE,
      driver: v31Harness.driver,
      modelAdapter: v31Harness.modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      tuning: { promptMode: 'v3.1' },
      initialEntityTable: sharedEntities,
      initialTimelineMemory: fullTimeline,
      initialMetaBranchMemory: fullMetaBranch,
    })
    const v31Snap = v31Harness.getCaptured()
    expect(v31Snap.toolIds).toEqual([
      'tool.generic-memory-query',
      'tool.generic-memory-register-macro',
      'tool.generic-memory-rule',
      'tool.generic-memory-write',
      'tool.ui-act',
      'tool.ui-observe',
      'tool.ui-run-macro',
      'tool.ui-screenshot',
      'tool.memory-search-narrative',
      'tool.memory-locate-frame',
      'tool.ui-ocr',
      'tool.ui-inspect-zone',
      'tool.memory-query-topology',
    ])
    expect(v31Snap.system).toContain('memory.search_narrative')
    expect(v31Snap.system).toContain('type:{op:"type",ref?,text,submit?:true}')
    expect(v31Snap.user).toContain('[Leads]:')
    expect(v31Snap.user).toContain('[Episodic Beats]:')
    expect(v31Snap.user).toContain('[Recent Dialogue Delta]:')
    expect(v31Snap.user).toContain('[Cross-Branch Meta-Memory]:')

    // Verify `v3.1` with `pixelTier2DualFrame: true` (`rev-9837959b`) produces identical deterministic prompt & tool descriptors on DOM observation
    const v31DualHarness = createSingleStepCaptureHarness()
    await runAtomicGameAgentSession({
      profile: MOCK_ISOLATION_PROFILE,
      driver: v31DualHarness.driver,
      modelAdapter: v31DualHarness.modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      tuning: { promptMode: 'v3.1', perception: { pixelTier2DualFrame: true } },
      initialEntityTable: sharedEntities,
      initialTimelineMemory: fullTimeline,
      initialMetaBranchMemory: fullMetaBranch,
    })
    const v31DualSnap = v31DualHarness.getCaptured()
    expect(v31DualSnap.toolIds).toEqual(v31Snap.toolIds)
    expect(v31DualSnap.system).toBe(v31Snap.system)
    expect(v31DualSnap.user).toBe(v31Snap.user)
  })

  it('enforces Guardrail G3-B: fail-fast rejection when goalMode="autonomous" is paired with any legacy promptMode (v1..v3.0)', async () => {
    const legacyModes: PromptRenderMode[] = [
      'v1-sft-compat',
      'v2-structured',
      'v2.1',
      'v2.2',
      'v3.0',
    ]

    for (const legacyMode of legacyModes) {
      expect(() => assertValidGoalModeAndPromptMode('autonomous', legacyMode)).toThrow(/G3-B/)

      const harness = createSingleStepCaptureHarness()
      await expect(
        runAtomicGameAgentSession({
          profile: { ...MOCK_ISOLATION_PROFILE, goalMode: 'autonomous' },
          driver: harness.driver,
          modelAdapter: harness.modelAdapter,
          arm: 'airi-tiered-full',
          maxSteps: 1,
          tuning: { promptMode: legacyMode },
        }),
      ).rejects.toThrow(/G3-B/)
    }

    expect(() => assertValidGoalModeAndPromptMode('autonomous', 'v3.1')).not.toThrow()
    expect(() => assertValidGoalModeAndPromptMode('directed', 'v3.0')).not.toThrow()
  })

  it('deterministically wakes blocked leads on EntityTable key acquisition (0-LLM) and synthesizes P0 -> P1 -> P2 autonomous objectives with budget demotion', async () => {
    let entities = createGenericEntityTable()
    let graph = createUnifiedStateGraph()
    graph = recordStateGraphScene(graph, {
      sceneKey: 'town_plaza',
      label: 'Town Plaza',
      candidateActions: ['click Talk to Elder', 'click Enter Study', 'click North Sealed Gate'],
      stepIndex: 1,
    })
    graph = recordStateGraphTransition(graph, {
      fromSceneKey: 'town_plaza',
      toSceneKey: 'study_wing',
      actionSig: 'click Enter Study',
      uiChanged: true,
      stepIndex: 1,
    })
    graph = recordStateGraphScene(graph, {
      sceneKey: 'study_wing',
      label: 'Study Wing',
      candidateActions: ['click Search Desk', 'click Return Plaza'],
      stepIndex: 2,
    })

    const leads = {
      revision: 1,
      leads: {
        north_gate: {
          leadId: 'north_gate',
          kind: 'locked_obstacle' as const,
          title: 'Open North Sealed Gate',
          evidenceQuote: 'Gate requires 星象银匙.',
          sourceSceneKey: 'town_plaza',
          targetSceneHint: 'town_plaza',
          requiredPrerequisite: '星象银匙',
          status: 'blocked' as const,
          priority: 6,
          attempts: 0,
          createdAtStep: 1,
          updatedAtStep: 1,
        },
        inspect_study_desk: {
          leadId: 'inspect_study_desk',
          kind: 'item_clue' as const,
          title: 'Search the antique desk in Study Wing',
          evidenceQuote: 'Elder mentioned a key in the study desk.',
          sourceSceneKey: 'town_plaza',
          targetSceneHint: 'study_wing',
          status: 'actionable' as const,
          priority: 8,
          attempts: 0,
          createdAtStep: 1,
          updatedAtStep: 1,
        },
      },
    }

    const dummyObs: AtomicSurfaceObservation = {
      observationId: 'obs-1',
      surfaceHash: 'rev-aabbccdd',
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [],
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
    }

    // 1. Before acquiring `星象银匙`, `north_gate` remains `blocked`, so P1 synthesizes `inspect_study_desk`
    const synthP1 = synthesizeAutonomousObjectiveIfNeeded({
      objectiveTree: { rootGoal: 'Explore freely', revision: 1, subgoals: [] },
      leadLedger: leads,
      stateGraph: graph,
      observation: dummyObs,
      currentSceneKey: 'study_wing',
      stepIndex: 2,
    })
    expect(synthP1.synthesisTier).toBe('P1_actionable_lead')
    expect(synthP1.objectiveTree.subgoals[0]?.title).toContain('Search the antique desk')

    // Simulate budget expiration on P1 -> demotes `inspect_study_desk` to `blocked` and opens slot
    const expiredTree = structuredClone(synthP1.objectiveTree)
    expiredTree.subgoals[0]!.stepsSpent = expiredTree.subgoals[0]!.maxStepsBudget
    const afterExpire = synthesizeAutonomousObjectiveIfNeeded({
      objectiveTree: expiredTree,
      leadLedger: synthP1.leadLedger,
      stateGraph: graph,
      observation: dummyObs,
      currentSceneKey: 'study_wing',
      stepIndex: 19,
    })
    expect(afterExpire.expiredObjectiveId).toBe(synthP1.synthesizedObjectiveId)
    expect(afterExpire.leadLedger.leads.inspect_study_desk?.status).toBe('blocked')
    // With no `actionable` leads left, automatically falls back to P2 (`UnifiedStateGraph` frontier)!
    expect(afterExpire.synthesisTier).toBe('P2_topology_frontier')
    expect(afterExpire.objectiveTree.subgoals.at(-1)?.title).toContain('click Search Desk')

    // 2. Acquire `星象银匙` in `EntityTable` -> 0-LLM `wakeupBlockedLeadsFromEntities` wakes `north_gate` at priority 10!
    entities = upsertEntityRecord(entities, {
      entityKey: 'silver_star_key',
      kind: 'item',
      label: '星象银匙',
      attrs: { held: true },
      stepIndex: 20,
    })
    const woke = wakeupBlockedLeadsFromEntities(afterExpire.leadLedger, entities, 20)
    expect(woke.awakenedLeadIds).toEqual(['north_gate'])
    expect(woke.leadLedger.leads.north_gate?.status).toBe('actionable')
    expect(woke.leadLedger.leads.north_gate?.priority).toBe(10)

    // Clear active P2 objective and synthesize again -> P0 Unlocked Backtrack wins!
    const clearedTree = structuredClone(afterExpire.objectiveTree)
    clearedTree.subgoals.at(-1)!.status = 'completed'
    const synthP0 = synthesizeAutonomousObjectiveIfNeeded({
      objectiveTree: clearedTree,
      leadLedger: woke.leadLedger,
      stateGraph: graph,
      observation: dummyObs,
      currentSceneKey: 'study_wing',
      stepIndex: 21,
    })
    expect(synthP0.synthesisTier).toBe('P0_unlocked_backtrack')
    expect(synthP0.objectiveTree.subgoals.at(-1)?.title).toContain('[Backtrack Unlocked] Open North Sealed Gate')

    // 3. End-to-end live session test with heterogeneous `curatorAdapter` + `goalMode: 'autonomous'` + `v3.1`
    let room: 'gate' | 'study' | 'sanctum' = 'gate'
    let hasKey = false
    let obsSeq = 0
    const makeLiveObs = (): AtomicSurfaceObservation => {
      const text = room === 'gate'
        ? (hasKey ? 'Gate Plaza: You hold the Astral Key.' : 'Watcher: North Sanctum is sealed! Find the Astral Key in the Study first.')
        : (room === 'study' ? 'Study Desk: You found the Astral Key!' : 'SANCTUM_VICTORY')
      const elements = room === 'gate'
        ? [
            { ref: 'e1', source: 'dom' as const, role: 'button', tag: 'button', name: 'Go to Study', disabled: false, bbox: { x: 80, y: 200, width: 180, height: 44 } },
            { ref: 'e2', source: 'dom' as const, role: 'button', tag: 'button', name: 'Open North Sanctum', disabled: false, bbox: { x: 80, y: 260, width: 180, height: 44 } },
          ]
        : [
            { ref: 'e1', source: 'dom' as const, role: 'button', tag: 'button', name: 'Return to Gate Plaza', disabled: false, bbox: { x: 80, y: 200, width: 200, height: 44 } },
          ]
      const hash = computeGenericTextDigest(`${room}:${hasKey}:${text}`)
      return {
        observationId: `live-${++obsSeq}-${hash}`,
        surfaceHash: hash,
        viewport: { width: 900, height: 650 },
        hasCanvas: false,
        hasActiveDialog: room === 'gate' && !hasKey,
        visibleTextBlocks: [{ region: 'main', text }],
        elements,
        capturedAt: new Date().toISOString(),
        evidenceRefs: [`dom:${hash}`],
      }
    }

    const liveDriver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref'],
        nativeLayers: ['text', 'elements'],
      },
      observe: async () => makeLiveObs(),
      executeAction: async ({ action }) => {
        if (action.op === 'click') {
          if (room === 'gate' && action.ref === 'e1') {
            room = 'study'
            hasKey = true
          }
          else if (room === 'study' && action.ref === 'e1') {
            room = 'gate'
          }
          else if (room === 'gate' && action.ref === 'e2' && hasKey) {
            room = 'sanctum'
          }
        }
        return {
          dispatched: true,
          actionSummary: 'click',
          afterObservation: makeLiveObs(),
          evidenceRefs: [],
        }
      },
    }

    const curatorAdapter: AgentModelAdapter = {
      invoke: async inv => ({
        requestId: inv.requestId,
        adapterId: 'heterogeneous-curator',
        model: 'curator-pro',
        output: JSON.stringify({
          discardedLineRanges: [],
          entityUpserts: hasKey
            ? [{ entityKey: 'astral_key', kind: 'item', label: 'Astral Key', attrs: { held: true } }]
            : [],
          obsoleteFactKeys: [],
          leadUpdates: [
            {
              leadId: 'sealed_sanctum',
              kind: 'locked_obstacle',
              title: 'Unlock North Sanctum',
              evidenceQuote: 'Find the Astral Key in the Study first.',
              targetSceneHint: 'gate',
              requiredPrerequisite: 'Astral Key',
              status: 'blocked',
              priority: 7,
            },
          ],
          episodicBeat: {
            summary: 'Watcher stated North Sanctum requires Astral Key from Study.',
          },
        }),
        latencyMs: 5,
      }),
    }

    let stepTurn = 0
    const strategistReplies = [
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Explore Study.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Return to Gate Plaza with Astral Key.' }),
      JSON.stringify({ mode: 'tool_call', capability: 'memory.search_narrative', input: { query: 'Astral Key' }, rationale: 'Verify Watcher clue.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'Open North Sanctum.' }),
    ]
    const strategistAdapter: AgentModelAdapter = {
      invoke: async inv => ({
        requestId: inv.requestId,
        adapterId: 'fast-strategist',
        model: 'strategist-fast',
        output: strategistReplies[Math.min(stepTurn++, strategistReplies.length - 1)]!,
        latencyMs: 2,
      }),
    }

    const liveRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'auto-live',
        gameId: 'auto_live_rpg',
        displayName: 'Auto Live RPG',
        entryUrl: 'https://mock.local/rpg',
        goal: 'Freely explore the world, gather clues, and progress.',
        goalMode: 'autonomous',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: { terminalPatterns: { win: ['SANCTUM_VICTORY'] } },
      },
      driver: liveDriver,
      modelAdapter: strategistAdapter,
      curatorAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 6,
      tuning: { promptMode: 'v3.1' },
    })

    expect(liveRes.outcome).toBe('win')
    expect(liveRes.goalMode).toBe('autonomous')
    expect(liveRes.curatorCalls).toBeGreaterThanOrEqual(1)
    expect(liveRes.dynamicToolCalls).toBeGreaterThanOrEqual(1)
    expect(liveRes.leadLedgerSnapshot?.leads.sealed_sanctum).toBeDefined()
  })
})
