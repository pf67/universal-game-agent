import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  advanceObjectiveTreeOnStep,
  appendNarrativeLinesToTimeline,
  computeGenericTextDigest,
  createEmptyPersistentGameMemory,
  createGenericEntityTable,
  createGenericMemoryLedger,
  createMetaBranchMemoryState,
  createObjectiveTreeState,
  createSkillRegistry,
  createTimelineCheckpointSnapshot,
  createTimelineMemoryState,
  DEFAULT_RUNTIME_TUNING,
  hydrateSessionFromPersistentMemory,
  mergeSessionIntoPersistentMemory,
  recordBranchOutcomeOnRestore,
  restoreTimelineFromSnapshot,
  runAtomicGameAgentSession,
  upsertEntityRecord,
  upsertLearnedRule,
  upsertMemoryFact,
} from '../src'

const MOCK_BRANCH_PROFILE: GameValidationProfile = {
  profileId: 'mock-branch-m4-1',
  gameId: 'mock_branch_adventure',
  displayName: 'Mock Branch Adventure',
  entryUrl: 'https://mock.local/adventure',
  goal: 'Reach the true sanctuary ending.',
  safetyPolicy: {
    forbiddenTextPatterns: [],
  },
  evaluator: {
    terminalPatterns: {
      win: ['SANCTUARY_CLEARED'],
    },
  },
}

describe('m4-1 three-layer memory scopes, atomic checkpoint rollback (I9/G1-B), and persistent payload rules', () => {
  it('atomically snapshots and rolls back full Layer A TimelineMemoryState (including cursors, L0/L1 narrative, leads, entities, and ObjectiveTree) while Layer B MetaBranchMemory survives (I9 + G1-B)', () => {
    let entities = createGenericEntityTable()
    entities = upsertEntityRecord(entities, {
      entityKey: 'bronze_badge',
      kind: 'item',
      label: 'Bronze Badge',
      attrs: { held: true },
      stepIndex: 2,
    })

    let ledger = createGenericMemoryLedger()
    ledger = upsertMemoryFact(ledger, {
      key: 'ep_clue_1',
      scope: 'episode',
      fact: 'Clock chimes at 23:15.',
      lifetime: 'episode',
      stepIndex: 2,
    })
    ledger = upsertMemoryFact(ledger, {
      key: 'global_lore_1',
      scope: 'lore',
      fact: 'world_mechanic_confirmed',
      lifetime: 'persistent',
      stepIndex: 1,
    })

    let timeline = createTimelineMemoryState({
      entityTable: entities,
      lastCuratedIndex: 2,
      lastDecisionArchiveIndex: 2,
    })
    timeline = appendNarrativeLinesToTimeline(timeline, [
      { stepIndex: 1, sceneKey: 'hall', speaker: 'Caretaker', text: 'Welcome to the grand hall.', source: 'dom' },
      { stepIndex: 2, sceneKey: 'hall', speaker: 'Caretaker', text: 'The clock chimes at 23:15.', source: 'dom' },
    ]).timeline
    timeline = {
      ...timeline,
      lastCuratedIndex: 2,
      lastDecisionArchiveIndex: 2,
      episodicBeats: [
        {
          beatId: 'beat-1',
          stepIndex: 2,
          sceneKey: 'hall',
          summary: 'Caretaker stated the clock chimes at 23:15.',
          lineRange: [0, 2],
          kind: 'curated',
        },
      ],
      leadLedger: {
        revision: 1,
        leads: {
          lead_vault: {
            leadId: 'lead_vault',
            kind: 'locked_obstacle',
            title: 'Unlock east vault',
            evidenceQuote: 'East vault requires silver cipher.',
            sourceSceneKey: 'hall',
            requiredPrerequisite: 'silver_cipher',
            status: 'blocked',
            priority: 8,
            attempts: 0,
            createdAtStep: 2,
            updatedAtStep: 2,
          },
        },
      },
    }

    const initialObjTree = createObjectiveTreeState({
      rootGoal: 'Reach the true sanctuary ending.',
      initialSubgoals: [
        {
          objectiveId: 'sub-1',
          title: 'Inspect cellar passage',
          advanceWhen: { kind: 'text_matches', pattern: 'CELLAR_ENTERED' },
          maxStepsBudget: 10,
        },
        {
          objectiveId: 'sub-2',
          title: 'Open inner sanctum',
          advanceWhen: { kind: 'text_matches', pattern: 'SANCTUARY_CLEARED' },
          maxStepsBudget: 10,
        },
      ],
    })

    // Save checkpoint at step 2 (`hall`)
    const checkpointSnap = createTimelineCheckpointSnapshot({
      slotId: 'cp-1-hall',
      label: 'hall_fork',
      savedAtStep: 2,
      savedSceneKey: 'hall',
      timelineMemory: timeline,
      entityTable: entities,
      memoryLedger: ledger,
      objectiveTree: initialObjTree,
      narrativeLog: [{ stepIndex: 2, source: 'visible_text', text: 'The clock chimes at 23:15.' }],
    })

    // Mutate timeline on doomed Bad End branch (steps 3..5)
    entities = upsertEntityRecord(entities, {
      entityKey: 'cursed_shard',
      kind: 'item',
      label: 'Cursed Shard',
      attrs: { held: true },
      stepIndex: 4,
    })
    ledger = upsertMemoryFact(ledger, {
      key: 'bad_branch_fact',
      scope: 'episode',
      fact: 'False witness claimed code 9999.',
      lifetime: 'episode',
      stepIndex: 4,
    })
    timeline = appendNarrativeLinesToTimeline(timeline, [
      { stepIndex: 3, sceneKey: 'trap_cellar', speaker: 'Decoy', text: 'False witness claimed code 9999.', source: 'dom' },
      { stepIndex: 4, sceneKey: 'trap_cellar', speaker: 'System', text: 'TRAP TRIGGERED — BAD END.', source: 'dom' },
    ]).timeline
    timeline = {
      ...timeline,
      lastCuratedIndex: 4,
      lastDecisionArchiveIndex: 4,
      episodicBeats: [
        ...timeline.episodicBeats,
        {
          beatId: 'beat-bad-2',
          stepIndex: 4,
          sceneKey: 'trap_cellar',
          summary: 'False witness claimed code 9999 before trap collapsed.',
          lineRange: [2, 4],
          kind: 'curated',
        },
      ],
      leadLedger: {
        revision: 2,
        leads: {
          ...timeline.leadLedger.leads,
          lead_false: {
            leadId: 'lead_false',
            kind: 'narrative_mystery',
            title: 'Verify code 9999',
            evidenceQuote: 'False witness claimed code 9999.',
            status: 'actionable',
            priority: 6,
            attempts: 0,
            createdAtStep: 4,
            updatedAtStep: 4,
          },
        },
      },
    }

    const progressedObj = advanceObjectiveTreeOnStep(
      initialObjTree,
      {
        observation: {
          observationId: 'obs-cellar',
          surfaceHash: 'rev-cellar01',
          viewport: { width: 800, height: 600 },
          hasCanvas: false,
          hasActiveDialog: false,
          visibleTextBlocks: [{ region: 'main', text: 'CELLAR_ENTERED' }],
          elements: [],
          capturedAt: new Date().toISOString(),
          evidenceRefs: [],
        },
        consecutiveStableFrames: 2,
      },
      3,
      {
        dispatched: true,
        uiChanged: true,
        beforeEvalCtx: {
          observation: {
            observationId: 'obs-hall-before',
            surfaceHash: 'rev-hall00',
            viewport: { width: 800, height: 600 },
            hasCanvas: false,
            hasActiveDialog: false,
            visibleTextBlocks: [{ region: 'main', text: 'HALL_OUTSIDE' }],
            elements: [],
            capturedAt: new Date().toISOString(),
            evidenceRefs: [],
          },
          consecutiveStableFrames: 1,
        },
      },
    ).tree
    expect(progressedObj.subgoals[0]?.status).toBe('completed')

    // Record failed branch into Layer B BEFORE rolling back Layer A
    let metaBranch = createMetaBranchMemoryState()
    metaBranch = recordBranchOutcomeOnRestore(metaBranch, {
      restoredSlotId: 'cp-1-hall',
      fromSceneKey: 'trap_cellar',
      restoredToSceneKey: 'hall',
      lastActionSummary: 'click Enter Dark Cellar',
      reason: 'Trap cellar led to collapse bad ending.',
      abandonedTimeline: timeline,
      stepIndex: 5,
    })

    const rolledBack = restoreTimelineFromSnapshot({
      snapshot: checkpointSnap,
      currentMemoryLedger: ledger,
    })

    // Layer A rolled back atomically (`I9` + `G1-B`)
    expect(rolledBack.timelineMemory.narrativeArchive).toHaveLength(2)
    expect(rolledBack.timelineMemory.narrativeArchive.some(l => l.text.includes('9999'))).toBe(false)
    expect(rolledBack.timelineMemory.episodicBeats).toHaveLength(1)
    expect(rolledBack.timelineMemory.lastCuratedIndex).toBe(2)
    expect(rolledBack.timelineMemory.lastDecisionArchiveIndex).toBe(2)
    expect(rolledBack.entityTable.entities.cursed_shard).toBeUndefined()
    expect(rolledBack.entityTable.entities.bronze_badge?.attrs.held).toBe(true)
    expect(rolledBack.timelineMemory.leadLedger.leads.lead_false).toBeUndefined()
    expect(rolledBack.timelineMemory.leadLedger.leads.lead_vault?.status).toBe('blocked')
    expect(rolledBack.objectiveTree.subgoals[0]?.status).toBe('active')
    expect(rolledBack.memoryLedger.facts.bad_branch_fact).toBeUndefined()
    expect(rolledBack.memoryLedger.facts.ep_clue_1?.fact).toContain('23:15')
    // Persistent fact survives rollback
    expect(rolledBack.memoryLedger.facts.global_lore_1?.fact).toBe('world_mechanic_confirmed')

    // Layer B survived rollback with exact causal lesson
    expect(metaBranch.branchOutcomes).toHaveLength(1)
    expect(metaBranch.branchOutcomes[0]?.terminalSnippet).toContain('TRAP TRIGGERED')
    expect(metaBranch.deadEndSignatures).toContain('hall::click Enter Dark Cellar')
  })

  it('executes live session.checkpoint -> post-checkpoint entity/fact write -> session.restore rollback in runAtomicGameAgentSession', async () => {
    let scene: 'fork' | 'bad_end' | 'true_end' = 'fork'
    const slots = new Map<string, typeof scene>()
    let seq = 0

    const makeObs = (): AtomicSurfaceObservation => {
      const text = scene === 'fork'
        ? 'Crossroads Hall'
        : (scene === 'bad_end' ? 'Abyss Collapse Bad End' : 'SANCTUARY_CLEARED')
      const elements = scene === 'fork'
        ? [
            {
              ref: 'e1',
              source: 'dom' as const,
              role: 'button',
              tag: 'button',
              name: 'Open Abyss Door',
              disabled: false,
              bbox: { x: 100, y: 200, width: 200, height: 48 },
            },
            {
              ref: 'e2',
              source: 'dom' as const,
              role: 'button',
              tag: 'button',
              name: 'Open Sanctuary Door',
              disabled: false,
              bbox: { x: 100, y: 280, width: 200, height: 48 },
            },
          ]
        : [
            {
              ref: 'e1',
              source: 'dom' as const,
              role: 'button',
              tag: 'button',
              name: 'Continue',
              disabled: false,
              bbox: { x: 100, y: 200, width: 200, height: 48 },
            },
          ]
      const surfaceHash = computeGenericTextDigest(`${scene}:${text}`)
      return {
        observationId: `obs-${++seq}-${surfaceHash}`,
        surfaceHash,
        viewport: { width: 1000, height: 700 },
        hasCanvas: false,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'main', text }],
        elements,
        capturedAt: new Date().toISOString(),
        evidenceRefs: [`dom:${surfaceHash}`],
      }
    }

    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer'],
        nativeLayers: ['text', 'elements'],
        checkpoint: { maxSlots: 4, supportsBranchTree: true },
      },
      observe: async () => makeObs(),
      executeAction: async ({ action }) => {
        if (action.op === 'click' && scene === 'fork') {
          scene = action.ref === 'e1' ? 'bad_end' : 'true_end'
        }
        const after = makeObs()
        return {
          dispatched: true,
          actionSummary: `click:${action.op === 'click' ? action.ref : ''}`,
          afterObservation: after,
          evidenceRefs: [],
        }
      },
      checkpoint: async (label) => {
        const slotId = `cp-1-${label}`
        slots.set(slotId, scene)
        return { slotId }
      },
      restore: async (slotId) => {
        const saved = slots.get(slotId)
        if (!saved)
          throw new Error(`Missing slot ${slotId}`)
        scene = saved
        return { observation: makeObs() }
      },
    }

    const replies = [
      JSON.stringify({
        mode: 'tool_call',
        capability: 'session.checkpoint',
        input: { label: 'fork' },
        rationale: 'Save checkpoint at fork.',
      }),
      JSON.stringify({
        mode: 'act',
        action: { op: 'click', ref: 'e1' },
        goalStatus: 'in_progress',
        rationale: 'Try Abyss Door first.',
        memoryNotes: [
          { key: 'item:doomed_token', scope: 'inventory', fact: 'held=true', hidden: false },
        ],
      }),
      JSON.stringify({
        mode: 'tool_call',
        capability: 'session.restore',
        input: { slotId: 'cp-1-fork', reason: 'Abyss Door caused bad ending.' },
        rationale: 'Restore fork checkpoint.',
      }),
      JSON.stringify({
        mode: 'act',
        action: { op: 'click', ref: 'e2' },
        goalStatus: 'in_progress',
        rationale: 'Choose Sanctuary Door.',
      }),
    ]
    let idx = 0
    const modelAdapter: AgentModelAdapter = {
      invoke: async inv => ({
        requestId: inv.requestId,
        adapterId: 'mock',
        model: 'mock',
        output: replies[Math.min(idx++, replies.length - 1)]!,
        latencyMs: 3,
      }),
    }

    const res = await runAtomicGameAgentSession({
      profile: MOCK_BRANCH_PROFILE,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 6,
      tuning: { ...DEFAULT_RUNTIME_TUNING, promptMode: 'v3.0' },
      runPolicy: {
        knowledge: 'none',
        checkpoint: 'exploration',
        crossEpisodeMemory: 'off',
        humanEscalation: 'off',
      },
    })

    expect(res.outcome).toBe('win')
    expect(res.assistedByRestore).toBe(true)
    expect(res.entityTableSnapshot?.entities.doomed_token).toBeUndefined()
    expect(res.memoryLedgerSnapshot?.facts.item_doomed_token).toBeUndefined()
    expect(res.metaBranchMemorySnapshot?.branchOutcomes).toHaveLength(1)
    expect(res.metaBranchMemorySnapshot?.branchOutcomes[0]?.reason).toBe('Abyss Door caused bad ending.')
  })

  it('enforces Layer C crossEpisodeMemory RunPolicy isolation and rejects ephemeral tokens or missing provenance from persistent promotion', () => {
    let ledger = createGenericMemoryLedger()
    ledger = upsertLearnedRule(ledger, {
      ruleId: 'verified_mechanic',
      title: 'Resource ramp rule',
      summary: 'Build three resource generators before deploying high-cost units.',
      sourceRef: 'step:1',
      lifetime: 'persistent',
      provenance: {
        origin: 'local_inference',
        derivedFrom: ['step:1'],
        verificationProofIds: [],
      },
    })
    ledger = upsertLearnedRule(ledger, {
      ruleId: 'missing_provenance_rule',
      title: 'Unstamped rule',
      summary: 'Direct rule write without provenance must fail closed at persistence.',
      sourceRef: 'test:missing',
      lifetime: 'persistent',
    })
    ledger = upsertLearnedRule(ledger, {
      ruleId: 'bad_ephemeral_rule',
      title: 'Bad e-ref leak',
      summary: 'Always click e17 in place-004 when rev-deadbeef appears.',
      sourceRef: 'step:1',
      lifetime: 'persistent',
      provenance: {
        origin: 'local_inference',
        derivedFrom: ['step:1'],
        verificationProofIds: [],
      },
    })
    ledger = upsertMemoryFact(ledger, {
      key: 'ep_only_fact',
      scope: 'episode',
      fact: 'Current match draw seed.',
      lifetime: 'episode',
      stepIndex: 1,
      provenance: {
        origin: 'game_observation',
        derivedFrom: ['step:1'],
        verificationProofIds: [],
      },
    })
    ledger = upsertMemoryFact(ledger, {
      key: 'world_law',
      scope: 'lore',
      fact: 'Maximum hand capacity is 7 cards.',
      lifetime: 'persistent',
      stepIndex: 1,
      provenance: {
        origin: 'game_observation',
        derivedFrom: ['step:1'],
        verificationProofIds: [],
      },
    })
    ledger = upsertMemoryFact(ledger, {
      key: 'missing_provenance_fact',
      scope: 'lore',
      fact: 'Fact without explicit provenance must fail closed.',
      lifetime: 'persistent',
      stepIndex: 1,
    })

    const merged = mergeSessionIntoPersistentMemory(
      createEmptyPersistentGameMemory('strategy_game'),
      {
        gameId: 'strategy_game',
        memoryLedger: ledger,
        skillRegistry: createSkillRegistry(),
      },
    )

    expect(merged.episodeCount).toBe(1)
    expect(merged.rules.verified_mechanic).toBeDefined()
    expect(merged.rules.missing_provenance_rule).toBeUndefined()
    expect(merged.rules.bad_ephemeral_rule).toBeUndefined()
    expect(merged.staticFacts.world_law?.fact).toContain('7 cards')
    expect(merged.staticFacts.missing_provenance_fact).toBeUndefined()
    expect(merged.staticFacts.ep_only_fact).toBeUndefined()

    // Cold-start `crossEpisodeMemory: 'off'` hydrates 0 bytes
    const coldHydrated = hydrateSessionFromPersistentMemory({
      runPolicy: {
        knowledge: 'none',
        checkpoint: 'forbidden',
        crossEpisodeMemory: 'off',
        humanEscalation: 'off',
      },
      persistentMemory: merged,
      memoryLedger: createGenericMemoryLedger(),
      skillRegistry: createSkillRegistry(),
    })
    expect(coldHydrated.hydratedRulesCount).toBe(0)
    expect(coldHydrated.hydratedFactsCount).toBe(0)
    expect(Object.keys(coldHydrated.memoryLedger.rules)).toHaveLength(0)

    // `crossEpisodeMemory: 'read'` hydrates verified persistent rules & static facts cleanly
    const readHydrated = hydrateSessionFromPersistentMemory({
      runPolicy: {
        knowledge: 'none',
        checkpoint: 'forbidden',
        crossEpisodeMemory: 'read',
        humanEscalation: 'off',
      },
      persistentMemory: merged,
      memoryLedger: createGenericMemoryLedger(),
      skillRegistry: createSkillRegistry(),
    })
    expect(readHydrated.hydratedRulesCount).toBe(1)
    expect(readHydrated.hydratedFactsCount).toBe(1)
    expect(readHydrated.memoryLedger.rules.verified_mechanic?.summary).toContain('three resource generators')
    expect(readHydrated.memoryLedger.facts.world_law?.lifetime).toBe('persistent')
  })

  it('gracefully rejects unknown or missing checkpoint slotIds in session.restore without throwing uncaught exceptions and supports label resolution', async () => {
    let scene: 'fork' | 'bad_end' | 'true_end' = 'fork'
    const saved = new Map<string, typeof scene>()
    let seq = 0

    const buildObs = (): AtomicSurfaceObservation => {
      const text = scene === 'fork' ? 'Fork' : (scene === 'bad_end' ? 'Dead End' : 'CLEARED_OK')
      const hash = computeGenericTextDigest(`${scene}:${text}`)
      return {
        observationId: `obs-safe-${++seq}-${hash}`,
        surfaceHash: hash,
        viewport: { width: 800, height: 600 },
        hasCanvas: false,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'main', text }],
        elements: [
          { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Left', disabled: false, bbox: { x: 40, y: 100, width: 120, height: 40 } },
          { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Right', disabled: false, bbox: { x: 40, y: 160, width: 120, height: 40 } },
        ],
        capturedAt: new Date().toISOString(),
        evidenceRefs: [`dom:${hash}`],
      }
    }

    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref'],
        nativeLayers: ['text', 'elements'],
        checkpoint: { maxSlots: 4, supportsBranchTree: true },
      },
      observe: async () => buildObs(),
      executeAction: async ({ action }) => {
        if (action.op === 'click' && scene === 'fork')
          scene = action.ref === 'e1' ? 'bad_end' : 'true_end'
        return { dispatched: true, actionSummary: 'click', afterObservation: buildObs(), evidenceRefs: [] }
      },
      checkpoint: async (label) => {
        const slotId = `web-cp-1-${label}`
        saved.set(slotId, scene)
        return { slotId }
      },
      restore: async (slotId) => {
        const snap = saved.get(slotId)
        if (!snap)
          throw new Error(`Unknown web checkpoint slotId: ${slotId}`)
        scene = snap
        return { observation: buildObs() }
      },
    }

    let idx = 0
    const scratchpads: string[] = []
    const script = [
      // Calling restore BEFORE any checkpoint exists must return clean failed receipt, never throw!
      JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'slot-1' }, rationale: 'Premature restore.' }),
      JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'fork_anchor' }, rationale: 'Save checkpoint.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Try left.' }),
      // Hallucinated slotId `slot-99` must return valid saved checkpoints in scratchpad, never throw!
      JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'slot-99' }, rationale: 'Bad slotId.' }),
      // Passing label `fork_anchor` resolves cleanly to `web-cp-1-fork_anchor`!
      JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'fork_anchor' }, rationale: 'Restore by label.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'Take right.' }),
    ]

    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        if (inv.role !== 'strategist') {
          return { requestId: inv.requestId, adapterId: 'noop', model: 'noop', output: '{}', latencyMs: 1 }
        }
        const meta = (inv.metadata ?? {}) as { scratchpad?: string[] }
        if (meta.scratchpad?.length)
          scratchpads.push(...meta.scratchpad)
        return {
          requestId: inv.requestId,
          adapterId: 'mock',
          model: 'mock',
          output: script[Math.min(idx++, script.length - 1)]!,
          latencyMs: 1,
        }
      },
    }

    const res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'safe-restore',
        gameId: 'safe_restore_test',
        displayName: 'Safe Restore Test',
        entryUrl: 'https://mock.local/safe',
        goal: 'Reach CLEARED_OK.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: { terminalPatterns: { win: ['CLEARED_OK'] } },
      },
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 5,
      tuning: { promptMode: 'v3.1' },
      runPolicy: {
        knowledge: 'none',
        checkpoint: 'exploration',
        crossEpisodeMemory: 'off',
        humanEscalation: 'off',
      },
    })

    expect(res.outcome).toBe('win')
    expect(res.restoresUsed).toBe(1)
    expect(scratchpads.some(s => s.includes('no checkpoint has been saved yet'))).toBe(true)
    expect(scratchpads.some(s => s.includes('Unknown checkpoint slotId "slot-99"'))).toBe(true)
  })
})
