import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
  NarrativeArchiveLine,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  agentModelAdapterRegistration,
  appendNarrativeLinesToTimeline,
  buildAtomicGameAgentPrompt,
  createAgentModelAdapterRegistry,
  createAgentToolAdapterRegistry,
  createCuratorRuntimeState,
  createGenericEntityTable,
  createGenericMemoryLedger,
  createNarrativeSearchToolAdapter,
  createTimelineMemoryState,
  invokeDynamicAtomicTool,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
  runMemoryCuratorAtBoundary,
  searchTimelineNarrative,
} from '../src'

describe('m7-3 & m7-4 core: full worldline restore, monotonic 20k+ archive indices, curator empty-patch guard, and v3.2 mixed prompt contract', () => {
  it('enforces r12 (a18..21): rolls back canonicalProgress, purges pre-restore turn scratchpad, deduplicates overwritten checkpoint slots, and permits recovery_only restore on v3.2 stagnation', async () => {
    interface SimBranch {
      room: 'fork' | 'trap' | 'exit'
      stagnantClicks: number
    }
    let state: SimBranch = { room: 'fork', stagnantClicks: 0 }
    const slots = new Map<string, SimBranch>()
    let obsSeq = 0

    const makeObs = (): AtomicSurfaceObservation => {
      obsSeq += 1
      if (state.room === 'fork') {
        return {
          observationId: `obs-r12-${obsSeq}`,
          surfaceHash: 'hash-r12-fork',
          surfaceMode: 'dom',
          viewport: { width: 1280, height: 720 },
          hasCanvas: false,
          hasActiveDialog: false,
          visibleTextBlocks: [{ region: 'main', text: 'Crossroads Fork' }],
          elements: [
            { ref: 'e1', role: 'button', tag: 'button', name: 'Enter Trap Hall', disabled: false, bbox: { x: 100, y: 240, width: 180, height: 44 } },
            { ref: 'e2', role: 'button', tag: 'button', name: 'Enter Exit Hall', disabled: false, bbox: { x: 340, y: 240, width: 180, height: 44 } },
          ],
          capturedAt: '2026-12-12T00:00:00.000Z',
          evidenceRefs: [],
        }
      }
      if (state.room === 'trap') {
        return {
          observationId: `obs-r12-${obsSeq}`,
          surfaceHash: 'hash-r12-trap',
          surfaceMode: 'dom',
          viewport: { width: 1280, height: 720 },
          hasCanvas: false,
          hasActiveDialog: false,
          visibleTextBlocks: [{ region: 'main', text: 'Sealed Trap Hall' }],
          elements: [
            { ref: 'e1', role: 'button', tag: 'button', name: 'Push Stone Wall', disabled: false, bbox: { x: 100, y: 240, width: 180, height: 44 } },
            { ref: 'e2', role: 'button', tag: 'button', name: 'Inspect Seal', disabled: false, bbox: { x: 340, y: 240, width: 180, height: 44 } },
          ],
          capturedAt: '2026-12-12T00:00:00.000Z',
          evidenceRefs: [],
        }
      }
      return {
        observationId: `obs-r12-${obsSeq}`,
        surfaceHash: 'hash-r12-exit',
        surfaceMode: 'dom',
        viewport: { width: 1280, height: 720 },
        hasCanvas: false,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'main', text: 'R12 VICTORY EXIT' }],
        elements: [],
        capturedAt: '2026-12-12T00:00:00.000Z',
        evidenceRefs: [],
      }
    }

    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'mock-r12',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer'],
        nativeLayers: ['elements', 'text'],
        checkpoint: { maxSlots: 2, supportsBranchTree: true },
      },
      observe: async () => makeObs(),
      executeAction: async ({ action }) => {
        if (action.op === 'click') {
          if (state.room === 'fork') {
            state = action.ref === 'e1' ? { room: 'trap', stagnantClicks: 0 } : { room: 'exit', stagnantClicks: 0 }
          }
          else if (state.room === 'trap') {
            state = { room: 'trap', stagnantClicks: state.stagnantClicks + 1 }
          }
        }
        return {
          dispatched: true,
          actionSummary: `click ${action.op === 'click' ? action.ref : action.op}`,
          afterObservation: makeObs(),
          evidenceRefs: [],
        }
      },
      // Reuses fixed `slotId: 'fixed-slot-1'` to verify slot overwrite deduplication (`A20`)
      checkpoint: async () => {
        slots.set('fixed-slot-1', structuredClone(state))
        return { slotId: 'fixed-slot-1' }
      },
      restore: async (slotId) => {
        const saved = slots.get(slotId)
        if (!saved)
          throw new Error(`Unknown slot ${slotId}`)
        state = structuredClone(saved)
        return { observation: makeObs() }
      },
    }

    const script = [
      // Step 1: Save twice to the same fixed slotId (verifying deduplication), then enter trap
      JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'fork_a' }, rationale: 'Save fork A.' }),
      JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'fork_b' }, rationale: 'Overwrite fork B.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Enter trap hall.' }),
      // Steps 2..4: 3 reversible/no-change stagnant clicks in trap hall (`consecutiveNonProgressSteps` reaches 3)
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Try stone wall 1.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'Try seal 2.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Try stone wall 3.' }),
      // Step 5: First run a pre-restore read tool (`memory.query`), then `session.restore` under `recovery_only`, then act on restored fork!
      JSON.stringify({ mode: 'tool_call', capability: 'memory.query', input: { query: 'Sealed Trap' }, rationale: 'Pre-restore abandoned tool call.' }),
      JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'fixed-slot-1', reason: 'Trap hall has 0 progress.' }, rationale: 'Restore fork.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'Take exit hall.' }),
    ]

    let callCursor = 0
    let promptRightAfterRestore = ''
    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        const usr = (inv.input as { user: string }).user
        if (callCursor === 8)
          promptRightAfterRestore = usr
        const out = script[Math.min(callCursor, script.length - 1)]!
        callCursor += 1
        return {
          requestId: inv.requestId,
          adapterId: 'mock-r12',
          latencyMs: 1,
          output: out,
        }
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'r12-restore',
      gameId: 'r12_restore_game',
      displayName: 'R12 Restore',
      entryUrl: 'http://localhost/r12',
      goal: 'Reach victory exit.',
      safetyPolicy: { forbiddenTextPatterns: [] },
      evaluator: {
        terminalPatterns: { win: ['R12 VICTORY EXIT'] },
      },
    }

    const res = await runAtomicGameAgentSession({
      profile,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 6,
      tuning: { promptMode: 'v3.2' },
      runPolicy: { checkpoint: 'recovery' },
    })

    expect(res.outcome).toBe('win')
    expect(res.restoresUsed).toBe(1)
    // 1. Overwritten `fixed-slot-1` appears only ONCE in `[Saved Checkpoints]` (with updated label `fork_b`, no stale `fork_a`)
    const savedCpLine = promptRightAfterRestore.split('\n').find(line => line.startsWith('[Saved Checkpoints]:')) ?? ''
    expect(savedCpLine.match(/fixed-slot-1/g) ?? []).toHaveLength(1)
    expect(savedCpLine).toContain('fixed-slot-1(fork_b')
    expect(savedCpLine).not.toContain('fork_a')
    // 2. `canonicalProgress` rolled back to 0 non-progress steps -> NO `[Progress Advisory]` on restored worldline!
    expect(promptRightAfterRestore).not.toContain('[Progress Advisory]')
    // 3. Pre-restore `Tool [memory.query]` scratchpad entry was purged when `session.restore` switched worldlines!
    expect(promptRightAfterRestore).not.toContain('Tool [memory.query]')
    expect(promptRightAfterRestore).toContain('Tool [session.restore]')
  })

  it('enforces r13 (a31, a35, a37): preserves monotonic archive indices past 20,000 lines, rejects empty {} curator patches, and preserves focal search hits in 2400-char tool output', async () => {
    // 1. A37: Seed a 20,000-line archive (`0..19999`) and append 2 new lines (`20000`, `20001`)
    const seededLines: NarrativeArchiveLine[] = Array.from({ length: 20000 }, (_, idx) => ({
      index: idx,
      stepIndex: Math.floor(idx / 4) + 1,
      sceneKey: idx === 15000 ? 'archive-vault' : 'corridor',
      text: idx === 15000
        ? 'Ancient Archivist: The emerald seal code is 4826.'
        : `Ambient chronicle entry number ${idx}.`,
      source: 'dom',
    }))
    let timeline = createTimelineMemoryState({
      narrativeArchive: seededLines,
      lastCuratedIndex: 20000,
      lastDecisionArchiveIndex: 20000,
    })

    const appended = appendNarrativeLinesToTimeline(
      timeline,
      [
        { stepIndex: 5005, sceneKey: 'summit', speaker: 'Oracle', text: 'The final astral key is 9173.', source: 'dom' },
        { stepIndex: 5006, sceneKey: 'summit', speaker: 'Oracle', text: 'Speak 9173 before dawn.', source: 'dom' },
      ],
      20000,
    )
    timeline = appended.timeline

    expect(timeline.narrativeArchive).toHaveLength(20000)
    // Oldest 2 lines (`0, 1`) trimmed, WITHOUT renumbering historical `#15000` or new `#20000, #20001`!
    expect(timeline.narrativeArchive[0]?.index).toBe(2)
    expect(appended.addedLines.map(l => l.index)).toEqual([20000, 20001])
    expect(timeline.narrativeArchive.at(-1)?.index).toBe(20001)

    const hit15000 = searchTimelineNarrative(timeline, { query: 'emerald seal 4826' })
    expect(hit15000.hits[0]?.matchedLineIndices).toContain(15000)
    const hit20000 = searchTimelineNarrative(timeline, { query: 'astral key 9173' })
    expect(hit20000.hits[0]?.matchedLineIndices).toContain(20000)

    // 2. A35: `runMemoryCuratorAtBoundary` rejects empty `{}` patch on non-empty uncurated lines, holding cursor until fallback beat on 3rd failure
    let smallTl = createTimelineMemoryState()
    smallTl = appendNarrativeLinesToTimeline(smallTl, [
      { stepIndex: 1, sceneKey: 'hall', speaker: 'Witness', text: 'Crucial alibi timestamp is 21:45 at East Pier.', source: 'dom' },
    ]).timeline

    const modelReg = createAgentModelAdapterRegistry()
    modelReg.register(agentModelAdapterRegistration({
      componentId: 'model.empty-curator',
      roles: ['curator'],
      priority: 100,
      implementation: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'empty-curator',
          latencyMs: 1,
          output: '{}',
        }),
      },
    }))

    let curState = createCuratorRuntimeState()
    const attempt1 = await runMemoryCuratorAtBoundary({
      sessionId: 'r13-cur',
      stepIndex: 2,
      goal: 'Find alibi.',
      trigger: 'dialogue_closed',
      modelRegistry: modelReg,
      curatorState: curState,
      timeline: smallTl,
      entityTable: createGenericEntityTable(),
      memoryLedger: createGenericMemoryLedger(),
      persistentRuleCandidates: [],
    })
    expect(attempt1.receipt.status).toBe('cursor_held_on_failure')
    expect(attempt1.timeline.lastCuratedIndex).toBe(0)
    curState = attempt1.curatorState

    const attempt2 = await runMemoryCuratorAtBoundary({
      sessionId: 'r13-cur',
      stepIndex: 6,
      goal: 'Find alibi.',
      trigger: 'dialogue_closed',
      modelRegistry: modelReg,
      curatorState: curState,
      timeline: attempt1.timeline,
      entityTable: attempt1.entityTable,
      memoryLedger: attempt1.memoryLedger,
      persistentRuleCandidates: [],
    })
    expect(attempt2.receipt.status).toBe('cursor_held_on_failure')
    expect(attempt2.timeline.lastCuratedIndex).toBe(0)

    const attempt3 = await runMemoryCuratorAtBoundary({
      sessionId: 'r13-cur',
      stepIndex: 10,
      goal: 'Find alibi.',
      trigger: 'dialogue_closed',
      modelRegistry: modelReg,
      curatorState: attempt2.curatorState,
      timeline: attempt2.timeline,
      entityTable: attempt2.entityTable,
      memoryLedger: attempt2.memoryLedger,
      persistentRuleCandidates: [],
    })
    expect(attempt3.receipt.status).toBe('degraded_raw_fallback_beat')
    expect(attempt3.timeline.episodicBeats[0]?.summary).toContain('21:45')

    // 3. A31: `invokeDynamicAtomicTool` on `memory.search_narrative` with long surrounding context preserves focal `★` quote in 2400-char budget
    let longContextTl = createTimelineMemoryState()
    longContextTl = appendNarrativeLinesToTimeline(longContextTl, [
      { stepIndex: 1, sceneKey: 'court', speaker: 'Clerk', text: `Long introductory court preamble ${'alpha '.repeat(55)}`, source: 'dom' },
      { stepIndex: 2, sceneKey: 'court', speaker: 'Clerk', text: `Second verbose procedural paragraph ${'beta '.repeat(55)}`, source: 'dom' },
      { stepIndex: 3, sceneKey: 'court', speaker: 'Detective', text: 'Critical forensic finding: locker combination is 6049.', source: 'dom' },
    ]).timeline

    const toolReg = createAgentToolAdapterRegistry()
    toolReg.register(createNarrativeSearchToolAdapter({
      getTimelineMemory: () => longContextTl,
      getLatestSurfaceHash: () => 'hash-court',
    }))

    const dummyObs: AtomicSurfaceObservation = {
      observationId: 'obs-r13',
      surfaceHash: 'hash-court',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [],
      capturedAt: '2026-12-12T00:00:00.000Z',
      evidenceRefs: [],
    }

    const searchToolOut = await invokeDynamicAtomicTool(
      toolReg,
      'memory.search_narrative',
      { query: 'locker combination 6049' },
      'tx-r13-search',
      dummyObs,
    )
    expect(searchToolOut).toContain('6049')
    expect(searchToolOut).toContain('★')
  })

  it('enforces r18-core (b2-04): keeps pointer click/drag schema on v3.2 mixed surfaces with 0 elements while preserving v2.2 byte-exact compatibility', () => {
    const mixedEmptyObs: AtomicSurfaceObservation = {
      observationId: 'obs-mixed-empty',
      surfaceHash: 'hash-mixed-empty',
      surfaceMode: 'mixed',
      viewport: { width: 1280, height: 720 },
      hasCanvas: true,
      hasActiveDialog: false,
      availableKeys: ['Enter', 'Escape'],
      visibleTextBlocks: [{ region: 'bottom_dialog', text: 'Present the contradicting evidence item.' }],
      elements: [],
      screenshotBase64: 'ZmFrZS1zY3JlZW5zaG90',
      capturedAt: '2026-12-12T00:00:00.000Z',
      evidenceRefs: [],
    }
    const profile: GameValidationProfile = {
      profileId: 'r18-mixed',
      gameId: 'r18_mixed_game',
      displayName: 'R18 Mixed',
      entryUrl: 'win32://court',
      goal: 'Present evidence.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const v32Prompt = buildAtomicGameAgentPrompt({
      profile,
      toolDescriptors: [],
      observation: mixedEmptyObs,
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: true,
      stepIndex: 1,
      tuning: resolveRuntimeTuning({ promptMode: 'v3.2' }),
    })
    expect(v32Prompt.system).toContain('click:{op:"click",ref}|{op:"click",x,y}')
    expect(v32Prompt.system).toContain('drag:{op:"drag"')
    expect(v32Prompt.user).toContain('click(x,y) / drag directly on the attached screenshot')

    // Frozen `v2.2` keeps its exact legacy formula untouched
    const v22Prompt = buildAtomicGameAgentPrompt({
      profile,
      toolDescriptors: [],
      observation: mixedEmptyObs,
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: true,
      stepIndex: 1,
      tuning: resolveRuntimeTuning({ promptMode: 'v2.2' }),
    })
    expect(v22Prompt.user).toContain('Available Hardware Keys: [Enter, Escape]')
  })
})
