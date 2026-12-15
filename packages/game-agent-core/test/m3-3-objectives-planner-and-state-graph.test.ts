import type {
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  createUnifiedStateGraph,
  queryUnifiedStateGraphTopology,
  recordStateGraphScene,
  recordStateGraphTransition,
  runAtomicGameAgentSession,
} from '../src'

describe('m3-3 ObjectiveTree predicate advancement, debounced Planner (Guardrail 5), and unified StateGraph + EntityTable', () => {
  it('blocks premature Tier 1 self-claim subgoal advancement and advances sub-1 -> sub-2 strictly on verified SemanticPredicate + EntityTable ingestion', async () => {
    let roomPhase: 'foyer_closed' | 'foyer_has_key' | 'sanctuary' = 'foyer_closed'
    const makeObs = (seq: number): AtomicSurfaceObservation => ({
      observationId: `obs-if-${seq}`,
      surfaceHash: `hash-if-${roomPhase}-${seq}`,
      viewport: { width: 1000, height: 700 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [
        {
          region: 'h1',
          text: roomPhase === 'sanctuary' ? 'Inner Sanctuary' : 'Clocktower Foyer',
        },
        {
          region: 'main',
          text: roomPhase === 'foyer_closed'
            ? 'A brass key rests on the pedestal. Oak door to the north is locked.'
            : (roomPhase === 'foyer_has_key'
                ? 'Taken: brass key. The oak door to the north awaits.'
                : 'You enter the Inner Sanctuary. Victory Complete!'),
        },
      ],
      elements: [
        {
          ref: 'e1',
          role: 'textbox',
          tag: 'input',
          name: 'Command prompt',
          disabled: false,
          bbox: { x: 50, y: 620, width: 900, height: 40 },
        },
      ],
      capturedAt: '2026-12-11T00:00:00.000Z',
      evidenceRefs: [`test:if:${seq}`],
    })

    let obsSeq = 0
    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer', 'keyboard', 'text'],
      },
      observe: async () => makeObs(++obsSeq),
      executeAction: async ({ action }) => {
        if (action.op === 'type' && action.text.includes('take brass key'))
          roomPhase = 'foyer_has_key'
        else if (action.op === 'type' && action.text.includes('go north') && roomPhase === 'foyer_has_key')
          roomPhase = 'sanctuary'
        return {
          dispatched: true,
          actionSummary: action.op === 'type' ? `type "${action.text}"` : action.op,
          afterObservation: makeObs(++obsSeq),
          evidenceRefs: ['test:if:act'],
        }
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'if-two-stage-test',
      gameId: 'if_clocktower',
      displayName: 'Clocktower IF',
      entryUrl: 'file:///clocktower.html',
      goal: 'Pick up the brass key and enter the Inner Sanctuary.',
      initialSubgoals: [
        {
          objectiveId: 'sub-1',
          title: 'Acquire the brass key into inventory',
          maxStepsBudget: 6,
          advanceWhen: {
            kind: 'entity_attr_equals',
            entityKey: 'brass_key',
            attr: 'held',
            expected: true,
          },
        },
        {
          objectiveId: 'sub-2',
          title: 'Head north into the Inner Sanctuary',
          maxStepsBudget: 6,
          advanceWhen: {
            kind: 'text_matches',
            pattern: 'Inner Sanctuary',
          },
        },
      ],
      safetyPolicy: { forbiddenTextPatterns: [] },
      evaluator: {
        terminalPatterns: {
          win: ['Victory Complete!'],
        },
      },
    }

    const seenWorkingMemories: string[] = []
    let callIdx = 0
    const result = await runAtomicGameAgentSession({
      profile,
      driver,
      arm: 'airi-tiered-full',
      maxSteps: 4,
      tuning: { promptMode: 'v3.0' },
      modelAdapter: {
        invoke: async (inv) => {
          callIdx += 1
          const inp = inv.input as { user: string }
          seenWorkingMemories.push(inp.user)
          if (callIdx === 1) {
            // Step 1: Model prematurely claims goalStatus="achieved" without acquiring the key!
            return {
              requestId: inv.requestId,
              adapterId: 'mock-strategist',
              latencyMs: 5,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'type', ref: 'e1', text: 'look', submit: true },
                goalStatus: 'achieved',
                rationale: 'Prematurely claiming completion on step 1.',
                memoryNotes: [],
              }),
            }
          }
          if (callIdx === 2) {
            // Step 2: Model takes brass key and writes inventory note
            return {
              requestId: inv.requestId,
              adapterId: 'mock-strategist',
              latencyMs: 5,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'type', ref: 'e1', text: 'take brass key', submit: true },
                goalStatus: 'in_progress',
                rationale: 'Take brass key.',
                memoryNotes: [
                  {
                    key: 'item:brass_key',
                    scope: 'inventory',
                    fact: 'Brass key acquired (held=true)',
                  },
                ],
              }),
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'mock-strategist',
            latencyMs: 5,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'type', ref: 'e1', text: 'go north', submit: true },
              goalStatus: 'in_progress',
              rationale: 'Unlock and go north.',
              memoryNotes: [],
            }),
          }
        },
      },
    })

    expect(result.outcome).toBe('win')
    // Step 1 premature self-claim MUST NOT advance sub-1!
    expect(result.trace[0]?.activeObjectiveId).toBe('sub-1')
    expect(result.trace[0]?.advancedObjectiveIds).toBeUndefined()
    // Step 2 satisfies `entity_attr_equals(brass_key.held === true)` -> advances sub-1!
    expect(result.trace[1]?.activeObjectiveId).toBe('sub-1')
    expect(result.trace[1]?.advancedObjectiveIds).toEqual(['sub-1'])
    // Step 3 runs under active sub-2 with both [Objectives] and [Entities] rendered in-slot!
    expect(seenWorkingMemories[2]).toContain('✓ sub-1:')
    expect(seenWorkingMemories[2]).toContain('▶ ACTIVE sub-2')
    expect(seenWorkingMemories[2]).toContain('[Entities]: brass_key[item]')
    expect(result.trace[2]?.activeObjectiveId).toBe('sub-2')
    expect(result.trace[2]?.advancedObjectiveIds).toEqual(['sub-2'])
    expect(result.entityTableSnapshot?.entities.brass_key?.attrs.held).toBe(true)
  })

  it('enforces Planner debounce (minStepsBetweenReplans), session cap (maxPlannerCallsPerSession), and graceful Valibot fallback on malformed Planner JSON [Guardrail 5]', async () => {
    let stepCounter = 0
    const makeObs = (): AtomicSurfaceObservation => ({
      observationId: `obs-plan-${++stepCounter}`,
      surfaceHash: `hash-plan-${stepCounter}`,
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: `Room state ${stepCounter}` }],
      elements: [
        {
          ref: 'e1',
          role: 'button',
          tag: 'button',
          name: 'Explore Corridor',
          disabled: false,
          bbox: { x: 100, y: 200, width: 160, height: 44 },
        },
        {
          ref: 'e2',
          role: 'button',
          tag: 'button',
          name: 'Inspect Statue',
          disabled: false,
          bbox: { x: 300, y: 200, width: 160, height: 44 },
        },
      ],
      capturedAt: '2026-12-11T00:00:00.000Z',
      evidenceRefs: ['test:planner'],
    })

    const driver: AtomicSurfaceDriver = {
      observe: async () => makeObs(),
      executeAction: async () => ({
        dispatched: true,
        actionSummary: 'click e1',
        afterObservation: makeObs(),
        evidenceRefs: [],
      }),
    }

    let plannerInvocations = 0
    const result = await runAtomicGameAgentSession({
      profile: {
        profileId: 'planner-debounce-test',
        gameId: 'planner_dungeon',
        displayName: 'Planner Dungeon',
        entryUrl: 'https://mock.local/',
        goal: 'Find the hidden altar and light the beacon.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver,
      arm: 'airi-tiered-full',
      maxSteps: 8,
      tuning: {
        promptMode: 'v3.0',
        budgets: {
          maxPlannerCallsPerSession: 2,
          minStepsBetweenReplans: 5,
        },
      },
      plannerAdapter: {
        invoke: async (inv) => {
          plannerInvocations += 1
          if (plannerInvocations === 1) {
            // Step 1: Valid decomposition with tiny budget=2 so budget expires at step 2,
            // testing that debounce blocks replanning until step 1 + 5 = 6!
            return {
              requestId: inv.requestId,
              adapterId: 'mock-planner',
              latencyMs: 8,
              output: JSON.stringify({
                subgoals: [
                  {
                    objectiveId: 'plan-sub-1',
                    title: 'Locate the hidden altar',
                    maxStepsBudget: 2,
                    advanceWhen: { kind: 'text_matches', pattern: 'Hidden Altar Reached' },
                  },
                ],
              }),
            }
          }
          // Step 6: Malformed schema (missing advanceWhen) -> must fall back gracefully without throwing!
          return {
            requestId: inv.requestId,
            adapterId: 'mock-planner',
            latencyMs: 6,
            output: JSON.stringify({
              subgoals: [
                {
                  objectiveId: 'broken-sub',
                  title: 'Missing advanceWhen predicate',
                  maxStepsBudget: 5,
                },
              ],
            }),
          }
        },
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock-strategist',
          latencyMs: 3,
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Explore corridor.',
            memoryNotes: [],
          }),
        }),
      },
    })

    // Planner ran ONLY on step 1 and step 6 (debounced across steps 2, 3, 4, 5 despite budget=2 expiring at step 2!)
    expect(plannerInvocations).toBe(2)
    expect(result.plannerCalls).toBe(2)
    expect(result.plannerFallbacks).toBe(1)
    expect(result.trace[0]?.plannerReceipt?.accepted).toBe(true)
    expect(result.trace[0]?.plannerReceipt?.reason).toBe('initial_decomposition')
    expect(result.trace[1]?.plannerReceipt).toBeUndefined()
    expect(result.trace[4]?.plannerReceipt).toBeUndefined()
    expect(result.trace[5]?.plannerReceipt?.triggered).toBe(true)
    expect(result.trace[5]?.plannerReceipt?.accepted).toBe(false)
    expect(result.trace[5]?.plannerReceipt?.reason).toBe('subgoal_budget_expired')
  })

  it('computes multi-hop BFS nearestFrontier and blocked actions across non-pixel scenes in UnifiedStateGraph', () => {
    let graph = createUnifiedStateGraph()
    graph = recordStateGraphScene(graph, {
      sceneKey: 'if-room:foyer',
      label: 'Foyer',
      candidateActions: ['go north', 'go east'],
      stepIndex: 1,
    })
    graph = recordStateGraphTransition(graph, {
      fromSceneKey: 'if-room:foyer',
      toSceneKey: 'if-room:foyer',
      actionSig: 'go north',
      uiChanged: false,
      stepIndex: 1,
    })
    graph = recordStateGraphTransition(graph, {
      fromSceneKey: 'if-room:foyer',
      toSceneKey: 'if-room:study',
      actionSig: 'go east',
      uiChanged: true,
      stepIndex: 2,
    })
    graph = recordStateGraphScene(graph, {
      sceneKey: 'if-room:study',
      label: 'Study',
      candidateActions: ['take key', 'open desk', 'go west'],
      stepIndex: 3,
    })
    graph = recordStateGraphTransition(graph, {
      fromSceneKey: 'if-room:study',
      toSceneKey: 'if-room:foyer',
      actionSig: 'go west',
      uiChanged: true,
      stepIndex: 4,
    })

    const topoAtFoyer = queryUnifiedStateGraphTopology(graph, 'if-room:foyer')
    expect(topoAtFoyer.knownSceneCount).toBe(2)
    expect(topoAtFoyer.blockedActions).toEqual(['go north'])
    expect(topoAtFoyer.unexploredActions).toEqual([])
    expect(topoAtFoyer.nearestFrontier).toEqual({
      targetSceneKey: 'if-room:study',
      unexploredActions: ['take key', 'open desk'],
      path: [
        {
          fromSceneKey: 'if-room:foyer',
          actionSig: 'go east',
          toSceneKey: 'if-room:study',
        },
      ],
    })
  })
})
