import type {
  LogisticsDecision,
  LogisticsRouteStep,
  LogisticsWorldlineSnapshot,
  ResourceAmount,
  ResourceChannel,
  RouteEdgeEvidence,
  RouteEdgeEvidenceInput,
  SuspendedFrontierBookmark,
  VerifiedServiceAnchor,
} from '../src/logistics/logistics-contracts'
import type { GenericVisualPlaceMemory } from '../src/memory/visual-place-memory'
import type { SemanticPredicate } from '../src/objectives/predicates'

import { readFileSync } from 'node:fs'

import { describe, expect, it } from 'vitest'

import * as v from 'valibot'

import {
  adjudicateServiceAnchorInteraction,
  analyzeDirectedSccTopology,
  captureLogisticsCheckpoint,
  computeEmpiricalLowerQuantile,
  createHomeostaticLogisticsState,
  evaluateHomeostaticLogistics,
  isAnchorServiceableForDeficit,
  makeRouteEdgeKey,
  makeStepTripletKey,
  markReverseReachabilityBlocked,
  observeAndDecayResourceChannels,
  reconcileLogisticsTimelineEpoch,
  recordRouteEdgeTraversal,
  syncDirectedTopologyFromStateGraph,
  syncDirectedTopologyFromVisualPlaceMemory,
} from '../src/logistics/homeostatic-logistics-planner'
import {
  CapabilityGroupRequirementSchema,
  createNullProtoRecord,
  entriesOwnRecord,
  getOwnRecordValue,
  HomeostaticLogisticsStateSchema,
  MAX_ROUTE_EDGE_SAMPLES,
  MAX_VALID_REGISTRATION_ORDER,
  normalizeLegacyRefreshScope,
  ResourceRefreshScopeSchema,
  RouteEdgeEvidenceSchema,
  setOwnRecordValue,
} from '../src/logistics/logistics-contracts'
import {
  createUnifiedStateGraph,
  recordStateGraphRestoreEdge,
  recordStateGraphTransition,
} from '../src/memory/state-graph'

function makeVitalChannel(params: {
  channelId?: string
  ownerKey?: string
  current?: number
  capacity?: number
  safetyReserve?: number
  refreshScope?: ResourceChannel['refreshScope']
}): ResourceChannel {
  const hasEstimate = params.current !== undefined
  return {
    channelId: params.channelId ?? 'unit_alpha:vital_channel',
    ownerKey: params.ownerKey ?? 'unit_alpha',
    role: 'survival',
    unitKey: 'vital_units',
    ...(hasEstimate
      ? {
          estimate: {
            lower: params.current!,
            upper: params.current!,
            ...(params.capacity !== undefined ? { capacity: params.capacity } : {}),
            confidence: 1,
          },
        }
      : {}),
    refreshScope: params.refreshScope ?? 'service',
    depletionEffect: 'terminal_risk',
    ...(params.safetyReserve !== undefined ? { safetyReserve: params.safetyReserve } : {}),
    evidenceRefs: ['obs-hud-1'],
    lastObservedAt: 1,
  }
}

function makeRepeatableHealAnchor(
  anchorId: string,
  sceneKey: string,
  verification: VerifiedServiceAnchor['verification'] = 'effect_verified',
  coveredChannelIds: readonly string[] = ['unit_alpha:vital_channel', 'unit_alpha:vital'],
): VerifiedServiceAnchor {
  return {
    anchorId,
    verification,
    availability: 'repeatable',
    scope: { sceneKey },
    interactionKey: 'interact_rest_terminal',
    preconditions: [],
    conversions: [],
    ...(verification === 'effect_verified'
      ? { verifiedCoveredChannelIds: [...coveredChannelIds] }
      : {}),
    successfulUses: verification === 'effect_verified' ? 1 : 0,
    failedUses: 0,
    lastVerifiedAt: 1,
    evidenceRefs: ['ev-anchor-init'],
  }
}

function makeDeterministicEdge(params: {
  fromNode: string
  toNode: string
  actionSignature: string
  vitalChannelId?: string
  lossAmount: number
  reverseReachability?: RouteEdgeEvidence['reverseReachability']
  contextKey?: string
  traversalCount?: number
  successfulArrivalCount?: number
}): RouteEdgeEvidence {
  const chId = params.vitalChannelId ?? 'unit_alpha:vital_channel'
  const count = params.traversalCount ?? 3
  const arrivals = params.successfulArrivalCount ?? count
  const sampleOutcome = params.lossAmount > 0 ? 'encounter' : 'clean'
  return {
    fromNode: params.fromNode,
    toNode: params.toNode,
    actionSignature: params.actionSignature,
    contextKey: params.contextKey ?? 'region_default',
    traversalCount: count,
    successfulArrivalCount: arrivals,
    durationSamples: [1, 1, 1],
    resourceLossSamples: [
      params.lossAmount > 0 ? [{ channelId: chId, amount: params.lossAmount }] : [],
      params.lossAmount > 0 ? [{ channelId: chId, amount: params.lossAmount }] : [],
      params.lossAmount > 0 ? [{ channelId: chId, amount: params.lossAmount }] : [],
    ],
    outcomeSamples: [sampleOutcome, sampleOutcome, sampleOutcome],
    reverseReachability: params.reverseReachability ?? 'unknown',
    prerequisites: [],
    evidenceRefs: ['ev-route'],
  }
}

describe('m13-2 universal homeostatic survival & logistics planner (i2 = 0)', () => {
  it('enforces automated i2 = 0 source purity and exact bijection renaming isomorphism', () => {
    const contractsSource = readFileSync(
      new URL('../src/logistics/logistics-contracts.ts', import.meta.url),
      'utf8',
    )
    const plannerSource = readFileSync(
      new URL('../src/logistics/homeostatic-logistics-planner.ts', import.meta.url),
      'utf8',
    )

    for (const src of [contractsSource, plannerSource]) {
      expect(src).not.toMatch(/:\s*any\b|as\s+any\b|<any>/)
      expect(src).not.toMatch(/from\s+['"]node:|from\s+['"]electron/)
    }

    const buildScenarioWithMapping = (mapToken: (token: string) => string) => {
      const state = createHomeostaticLogisticsState({
        channels: [
          {
            channelId: mapToken('ch_vital'),
            ownerKey: mapToken('owner_1'),
            role: 'survival',
            unitKey: mapToken('unit_pts'),
            estimate: { lower: 30, upper: 30, capacity: 50, confidence: 1 },
            refreshScope: 'service',
            depletionEffect: 'terminal_risk',
            safetyReserve: 5,
            evidenceRefs: ['ev-1'],
            lastObservedAt: 1,
          },
        ],
        anchors: [
          makeRepeatableHealAnchor(
            mapToken('anc_base'),
            mapToken('node_base'),
            'effect_verified',
            [mapToken('ch_vital')],
          ),
        ],
        routeEdges: [
          makeDeterministicEdge({
            fromNode: mapToken('node_base'),
            toNode: mapToken('node_edge'),
            actionSignature: mapToken('act_fwd'),
            vitalChannelId: mapToken('ch_vital'),
            lossAmount: 12,
            reverseReachability: 'verified',
          }),
          makeDeterministicEdge({
            fromNode: mapToken('node_edge'),
            toNode: mapToken('node_base'),
            actionSignature: mapToken('act_back'),
            vitalChannelId: mapToken('ch_vital'),
            lossAmount: 12,
            reverseReachability: 'verified',
          }),
          makeDeterministicEdge({
            fromNode: mapToken('node_edge'),
            toNode: mapToken('node_deep'),
            actionSignature: mapToken('act_drop'),
            vitalChannelId: mapToken('ch_vital'),
            lossAmount: 20,
            reverseReachability: 'blocked',
          }),
        ],
      })

      return evaluateHomeostaticLogistics(state, {
        currentNode: mapToken('node_edge'),
        stepIndex: 10,
        proposedAdvance: {
          optionId: mapToken('opt_1'),
          fromNode: mapToken('node_edge'),
          toNode: mapToken('node_deep'),
          actionSignature: mapToken('act_drop'),
        },
      })
    }

    const mapA = (t: string) => `alpha_${t}`
    const mapB = (t: string) => `omega_99_${t.split('').reverse().join('')}`
    const resA = buildScenarioWithMapping(mapA)
    const resB = buildScenarioWithMapping(mapB)

    expect(resA.decision.mode).toBe(resB.decision.mode)
    expect(resA.decision.preemptActiveObjective).toBe(resB.decision.preemptActiveObjective)
    expect(resA.decision.safetyMargin).toBe(resB.decision.safetyMargin)
    expect(resB.decision.selectedAnchorId).toBe(mapB('anc_base'))
    expect(resB.decision.bottleneckChannelId).toBe(mapB('ch_vital'))
    expect(resB.decision.bookmark?.frontierNodeId).toBe(mapB('node_edge'))
    expect(resB.decision.plannedRoute).toEqual([
      {
        fromNode: mapB('node_edge'),
        toNode: mapB('node_base'),
        actionSignature: mapB('act_back'),
        contextKey: 'region_default',
      },
    ])
  })

  it('validates canonical refreshScope contract (turn | encounter | service | manual | persistent) and explicit legacy migration', () => {
    for (const canonical of ['turn', 'encounter', 'service', 'manual', 'persistent'] as const)
      expect(v.parse(ResourceRefreshScopeSchema, canonical)).toBe(canonical)

    expect(() => v.parse(ResourceRefreshScopeSchema, 'location')).toThrow()
    expect(normalizeLegacyRefreshScope('location')).toBe('service')
    expect(normalizeLegacyRefreshScope('campaign')).toBe('persistent')
    expect(normalizeLegacyRefreshScope('manual')).toBe('manual')
  })

  it('scenario 1: preempts before crossing a one-way boundary at 60% resource (both long detour and unanchored sink SCC)', () => {
    const stateDetour = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({
          current: 30,
          capacity: 50,
          safetyReserve: 5,
        }),
      ],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'ridge_top',
          actionSignature: 'move_north',
          lossAmount: 8,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'ridge_top',
          toNode: 'hub_alpha',
          actionSignature: 'move_south',
          lossAmount: 8,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'ridge_top',
          toNode: 'canyon_floor',
          actionSignature: 'drop_south_cliff',
          lossAmount: 6,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'canyon_floor',
          toNode: 'cavern_pass',
          actionSignature: 'move_east',
          lossAmount: 11,
        }),
        makeDeterministicEdge({
          fromNode: 'cavern_pass',
          toNode: 'hub_alpha',
          actionSignature: 'move_west',
          lossAmount: 11,
        }),
      ],
    })

    const evalDetour = evaluateHomeostaticLogistics(stateDetour, {
      currentNode: 'ridge_top',
      stepIndex: 25,
      proposedAdvance: {
        optionId: 'opt_drop',
        fromNode: 'ridge_top',
        toNode: 'canyon_floor',
        actionSignature: 'drop_south_cliff',
        contextKey: 'region_default',
      },
      frontierContext: {
        campaignId: 'camp_01',
        timelineEpoch: 1,
        parentGoalId: 'goal_traverse_canyon',
        activeObjectiveId: 'obj_push_canyon',
        linkedLeadIds: ['lead_canyon_1'],
        remainingActiveBudget: 14,
      },
    })

    expect(evalDetour.decision.mode).toBe('return_to_service')
    expect(evalDetour.decision.preemptActiveObjective).toBe(true)
    expect(evalDetour.decision.safetyMargin).toBeCloseTo(-0.06, 5)
    expect(evalDetour.decision.selectedAnchorId).toBe('anchor_hub_alpha')
    expect(evalDetour.decision.plannedRoute).toEqual([
      {
        fromNode: 'ridge_top',
        toNode: 'hub_alpha',
        actionSignature: 'move_south',
        contextKey: 'region_default',
      },
    ])
    expect(evalDetour.decision.bookmark?.frontierNodeId).toBe('ridge_top')
    expect(evalDetour.decision.bookmark?.remainingActiveBudget).toBe(14)

    const stateSinkScc = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({
          current: 30,
          capacity: 50,
          safetyReserve: 5,
        }),
      ],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'ridge_top',
          actionSignature: 'move_north',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'ridge_top',
          toNode: 'hub_alpha',
          actionSignature: 'move_south',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'ridge_top',
          toNode: 'basin_sink',
          actionSignature: 'drop_into_basin',
          lossAmount: 4,
          reverseReachability: 'unknown',
        }),
      ],
    })

    const scc = analyzeDirectedSccTopology(stateSinkScc)
    expect(scc.componentByNode.hub_alpha).toBe(scc.componentByNode.ridge_top)
    expect(scc.componentByNode.basin_sink).not.toBe(scc.componentByNode.ridge_top)
    expect(scc.crossComponentEdges).toHaveLength(1)
    expect(scc.crossComponentEdges[0]?.losesReachableServiceAnchor).toBe(true)

    const evalSink = evaluateHomeostaticLogistics(stateSinkScc, {
      currentNode: 'ridge_top',
      stepIndex: 30,
      proposedAdvance: {
        optionId: 'opt_drop_sink',
        fromNode: 'ridge_top',
        toNode: 'basin_sink',
        actionSignature: 'drop_into_basin',
        contextKey: 'region_default',
      },
    })

    expect(evalSink.decision.crossedIrreversibleBoundary).toBe(true)
    expect(evalSink.decision.mode).toBe('return_to_service')
    expect(evalSink.decision.preemptActiveObjective).toBe(true)
    expect(evalSink.decision.selectedAnchorId).toBe('anchor_hub_alpha')
  })

  it('scenario 2: captures high-variance random encounter tail risk across bounded <= 32 samples without survivorship bias', () => {
    let state = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({
          current: 30,
          capacity: 120,
          safetyReserve: 12,
        }),
      ],
      anchors: [makeRepeatableHealAnchor('anchor_outpost_a', 'outpost_a')],
    })

    const pairs: Array<[string, string, string]> = [
      ['outpost_a', 'wilds_b', 'step_east'],
      ['wilds_b', 'outpost_a', 'step_west'],
      ['wilds_b', 'ruins_c', 'step_east'],
      ['ruins_c', 'wilds_b', 'step_west'],
    ]

    for (const [fromNode, toNode, actionSignature] of pairs) {
      for (let i = 0; i < 8; i += 1) {
        state = recordRouteEdgeTraversal(state, {
          fromNode,
          toNode,
          actionSignature,
          contextKey: 'wilds_corridor',
          durationCost: 1,
          resourceLosses: [],
          outcome: 'clean',
        })
      }
      state = recordRouteEdgeTraversal(state, {
        fromNode,
        toNode,
        actionSignature,
        contextKey: 'wilds_corridor',
        durationCost: 4,
        resourceLosses: [{ channelId: 'unit_alpha:vital_channel', amount: 26 }],
        outcome: 'encounter',
      })
      state = recordRouteEdgeTraversal(state, {
        fromNode,
        toNode,
        actionSignature,
        contextKey: 'wilds_corridor',
        durationCost: 5,
        resourceLosses: [{ channelId: 'unit_alpha:vital_channel', amount: 26 }],
        outcome: 'defeat',
      })
    }

    const result = evaluateHomeostaticLogistics(state, {
      currentNode: 'wilds_b',
      stepIndex: 50,
      proposedAdvance: {
        optionId: 'push_ruins',
        fromNode: 'wilds_b',
        toNode: 'ruins_c',
        actionSignature: 'step_east',
        contextKey: 'wilds_corridor',
      },
    })

    expect(typeof result.decision.safetyMargin).toBe('number')
    expect(result.decision.safetyMargin as number).toBeLessThanOrEqual(0)
    expect(result.decision.mode).toBe('return_to_service')
    expect(result.decision.selectedAnchorId).toBe('anchor_outpost_a')

    for (let extra = 0; extra < 40; extra += 1) {
      state = recordRouteEdgeTraversal(state, {
        fromNode: 'wilds_b',
        toNode: 'ruins_c',
        actionSignature: 'step_east',
        contextKey: 'wilds_corridor',
        durationCost: 1,
        resourceLosses: [],
      })
    }
    const edgeRecord = Object.values(state.routeEdges).find(
      e => e.fromNode === 'wilds_b' && e.toNode === 'ruins_c',
    )!
    expect(edgeRecord.traversalCount).toBe(50)
    expect(edgeRecord.successfulArrivalCount).toBe(49)
    expect(edgeRecord.durationSamples.length).toBe(MAX_ROUTE_EDGE_SAMPLES)
    expect(edgeRecord.resourceLossSamples.length).toBe(MAX_ROUTE_EDGE_SAMPLES)
    expect(edgeRecord.outcomeSamples.length).toBe(MAX_ROUTE_EDGE_SAMPLES)
    expect(() => v.parse(RouteEdgeEvidenceSchema, edgeRecord)).not.toThrow()
  })

  it('scenario 3: enters conserve_and_seek_anchor on mid-dungeon cold-start with zero known service anchors (never halting)', () => {
    const state = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({
          current: 18,
          capacity: 100,
          safetyReserve: 10,
        }),
        {
          channelId: 'shared_bag:supply_pack_1',
          ownerKey: 'shared_bag',
          role: 'stock',
          unitKey: 'count',
          estimate: {
            lower: 2,
            upper: 2,
            capacity: 10,
            confidence: 1,
          },
          refreshScope: 'manual',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-bag-1'],
          lastObservedAt: 5,
        },
      ],
      fieldConversions: [
        {
          conversionId: 'conv_apply_supply_pack_1',
          consumes: [{ channelId: 'shared_bag:supply_pack_1', amount: 1 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
      anchors: [],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'zone_cavern_2',
          toNode: 'hazard_chamber',
          actionSignature: 'move_west',
          lossAmount: 25,
          contextKey: 'cavern_deep',
        }),
      ],
    })

    const evaluated = evaluateHomeostaticLogistics(state, {
      currentNode: 'zone_cavern_2',
      stepIndex: 12,
      proposedAdvance: {
        optionId: 'opt_hazard',
        fromNode: 'zone_cavern_2',
        toNode: 'hazard_chamber',
        actionSignature: 'move_west',
        contextKey: 'cavern_deep',
      },
      candidateUnexploredExits: [
        {
          actionSignature: 'move_east_unexplored',
          toNode: 'zone_cavern_exit_candidate',
          contextKey: 'cavern_light',
        },
      ],
    })

    expect(evaluated.decision.mode).toBe('conserve_and_seek_anchor')
    expect(evaluated.decision.preemptActiveObjective).toBe(true)
    expect(evaluated.decision.selectedAnchorId).toBeUndefined()
    expect(evaluated.decision.recommendedFieldConversionId).toBe('conv_apply_supply_pack_1')
    expect(evaluated.decision.conservationDirectives).toContain('use_field_stock_conversion')
    expect(evaluated.decision.conservationDirectives).toContain('avoid_high_loss_optional_edges')
    expect(evaluated.decision.conservationDirectives).toContain('explore_low_loss_high_info_exit')
    expect(evaluated.decision.recommendedExplorationEdge?.actionSignature).toBe('move_east_unexplored')
  })

  it('scenario 4: rejects interface_verified merchant anchor when currency stock is insufficient and never recommends empty run to it', () => {
    const vitalBefore = makeVitalChannel({ current: 22, capacity: 100, safetyReserve: 10 })
    const currencyLow: ResourceChannel = {
      channelId: 'shared_bag:currency_credits',
      ownerKey: 'shared_bag',
      role: 'stock',
      unitKey: 'credits',
      estimate: { lower: 35, upper: 35, confidence: 1 },
      refreshScope: 'persistent',
      depletionEffect: 'reduced_options',
      evidenceRefs: ['obs-wallet-1'],
      lastObservedAt: 10,
    }

    let state = createHomeostaticLogisticsState({
      channels: [vitalBefore, currencyLow],
      anchors: [
        {
          anchorId: 'anchor_market_1',
          verification: 'candidate',
          availability: 'repeatable',
          scope: { sceneKey: 'market_node_1' },
          interactionKey: 'open_trade_counter',
          preconditions: [],
          conversions: [],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-signpost'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'frontier_sector_1',
          toNode: 'market_node_1',
          actionSignature: 'move_south',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'market_node_1',
          toNode: 'frontier_sector_1',
          actionSignature: 'move_north',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'frontier_sector_1',
          toNode: 'frontier_sector_2',
          actionSignature: 'move_north',
          lossAmount: 16,
        }),
      ],
    })

    const adj = adjudicateServiceAnchorInteraction(state, {
      anchorId: 'anchor_market_1',
      interactionDispatched: true,
      interfaceOpened: true,
      observedConversions: [
        {
          conversionId: 'conv_buy_restore_service',
          consumes: [{ channelId: 'shared_bag:currency_credits', amount: 120 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 80 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
      beforeChannels: state.channels,
      afterChannels: state.channels,
      stepIndex: 11,
      evidenceRef: 'ev-shop-catalog',
    })

    state = adj.state
    expect(adj.anchor.verification).toBe('interface_verified')
    expect(
      isAnchorServiceableForDeficit(adj.anchor, state, ['unit_alpha:vital_channel']),
    ).toBe(false)

    const decisionWhilePoor = evaluateHomeostaticLogistics(state, {
      currentNode: 'frontier_sector_1',
      stepIndex: 14,
      proposedAdvance: {
        optionId: 'push_sector_2',
        fromNode: 'frontier_sector_1',
        toNode: 'frontier_sector_2',
        actionSignature: 'move_north',
      },
    })
    expect(decisionWhilePoor.decision.mode).toBe('conserve_and_seek_anchor')
    expect(decisionWhilePoor.decision.selectedAnchorId).toBeUndefined()
    expect(decisionWhilePoor.decision.recommendedExplorationEdge?.toNode).not.toBe('market_node_1')
    expect(decisionWhilePoor.decision.recommendedExplorationEdge?.toNode).toBe('frontier_sector_2')

    const richState = observeAndDecayResourceChannels(state, {
      stepIndex: 15,
      observations: [
        { channelId: 'unit_alpha:vital_channel', value: 22, capacity: 100 },
        { channelId: 'shared_bag:currency_credits', value: 150 },
      ],
    })
    expect(
      isAnchorServiceableForDeficit(
        richState.anchors.anchor_market_1!,
        richState,
        ['unit_alpha:vital_channel'],
      ),
    ).toBe(true)

    const decisionWhileRich = evaluateHomeostaticLogistics(richState, {
      currentNode: 'frontier_sector_1',
      stepIndex: 16,
      proposedAdvance: {
        optionId: 'push_sector_2',
        fromNode: 'frontier_sector_1',
        toNode: 'frontier_sector_2',
        actionSignature: 'move_north',
      },
    })
    expect(decisionWhileRich.decision.mode).toBe('return_to_service')
    expect(decisionWhileRich.decision.selectedAnchorId).toBe('anchor_market_1')
  })

  it('scenario 5: transitions single_use rest anchor immediately to exhausted after one verified recovery', () => {
    const beforeVital = makeVitalChannel({ current: 25, capacity: 100, safetyReserve: 10 })
    const afterVital = makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })

    const initialState = createHomeostaticLogisticsState({
      channels: [beforeVital],
      anchors: [
        {
          anchorId: 'anchor_single_basin',
          verification: 'interface_verified',
          availability: 'single_use',
          scope: { sceneKey: 'rest_alcove_1' },
          interactionKey: 'activate_single_basin',
          preconditions: [],
          conversions: [],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 2,
          evidenceRefs: ['ev-alcove'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'corridor_3',
          toNode: 'rest_alcove_1',
          actionSignature: 'move_west',
          lossAmount: 3,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'rest_alcove_1',
          toNode: 'corridor_3',
          actionSignature: 'move_east',
          lossAmount: 3,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'corridor_3',
          toNode: 'corridor_4',
          actionSignature: 'move_north',
          lossAmount: 20,
        }),
      ],
    })

    const adjudicated = adjudicateServiceAnchorInteraction(initialState, {
      anchorId: 'anchor_single_basin',
      interactionDispatched: true,
      beforeChannels: { 'unit_alpha:vital_channel': beforeVital },
      afterChannels: { 'unit_alpha:vital_channel': afterVital },
      stepIndex: 20,
      evidenceRef: 'ev-single-use-consumed',
    })

    expect(adjudicated.outcome).toBe('effect_verified_and_exhausted')
    expect(adjudicated.anchor.successfulUses).toBe(1)
    expect(adjudicated.anchor.verification).toBe('exhausted')
    expect(adjudicated.anchor.verifiedCoveredChannelIds).toContain('unit_alpha:vital_channel')
    expect(
      isAnchorServiceableForDeficit(adjudicated.anchor, adjudicated.state, ['unit_alpha:vital_channel']),
    ).toBe(false)

    const depletedAgain = observeAndDecayResourceChannels(adjudicated.state, {
      stepIndex: 28,
      observations: [{ channelId: 'unit_alpha:vital_channel', value: 20, capacity: 100 }],
    })
    const evalAfterExhaustion = evaluateHomeostaticLogistics(depletedAgain, {
      currentNode: 'corridor_3',
      stepIndex: 28,
      proposedAdvance: {
        optionId: 'push_corridor_4',
        fromNode: 'corridor_3',
        toNode: 'corridor_4',
        actionSignature: 'move_north',
      },
    })
    expect(evalAfterExhaustion.decision.selectedAnchorId).toBeUndefined()
    expect(evalAfterExhaustion.decision.mode).toBe('conserve_and_seek_anchor')
  })

  it('scenario 6: ignores refreshScope="turn" and "encounter" energy depletion for cross-map retreat while catching non-substitutable member depletion', () => {
    const stateTurnDepleted = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 90, capacity: 100, safetyReserve: 10, refreshScope: 'persistent' }),
        {
          channelId: 'unit_alpha:turn_energy',
          ownerKey: 'unit_alpha',
          role: 'action',
          unitKey: 'energy_pts',
          estimate: { lower: 0, upper: 0, capacity: 3, confidence: 1 },
          refreshScope: 'turn',
          depletionEffect: 'action_disabled',
          evidenceRefs: ['obs-turn-ap'],
          lastObservedAt: 8,
        },
        {
          channelId: 'unit_alpha:encounter_focus',
          ownerKey: 'unit_alpha',
          role: 'action',
          unitKey: 'focus_pts',
          estimate: { lower: 0, upper: 0, capacity: 5, confidence: 1 },
          refreshScope: 'encounter',
          depletionEffect: 'action_disabled',
          evidenceRefs: ['obs-enc-focus'],
          lastObservedAt: 8,
        },
      ],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'field_node_1',
          toNode: 'hub_alpha',
          actionSignature: 'move_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'field_node_1',
          toNode: 'field_node_2',
          actionSignature: 'move_north',
          lossAmount: 5,
        }),
        makeDeterministicEdge({
          fromNode: 'field_node_2',
          toNode: 'field_node_1',
          actionSignature: 'move_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
      ],
    })

    const turnRes = evaluateHomeostaticLogistics(stateTurnDepleted, {
      currentNode: 'field_node_1',
      stepIndex: 9,
      proposedAdvance: {
        optionId: 'push_field_2',
        fromNode: 'field_node_1',
        toNode: 'field_node_2',
        actionSignature: 'move_north',
      },
    })

    expect(turnRes.decision.mode).toBe('normal')
    expect(turnRes.decision.preemptActiveObjective).toBe(false)
    expect(turnRes.decision.safetyMargin as number).toBeGreaterThan(0.5)

    const stateNonSubstitutable = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_alpha:vital', ownerKey: 'unit_alpha', current: 100, capacity: 100 }),
        makeVitalChannel({ channelId: 'unit_beta:vital', ownerKey: 'unit_beta', current: 100, capacity: 100 }),
        makeVitalChannel({ channelId: 'unit_gamma:vital', ownerKey: 'unit_gamma', current: 100, capacity: 100 }),
        {
          channelId: 'unit_alpha:breach_charge',
          ownerKey: 'unit_alpha',
          role: 'action',
          unitKey: 'charges',
          estimate: { lower: 0, upper: 0, capacity: 6, confidence: 1 },
          refreshScope: 'service',
          depletionEffect: 'action_disabled',
          evidenceRefs: ['obs-breach'],
          lastObservedAt: 9,
        },
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha', 'effect_verified', [
          'unit_alpha:vital',
          'unit_alpha:breach_charge',
        ]),
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'field_node_1',
          actionSignature: 'move_north',
          vitalChannelId: 'unit_alpha:vital',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'field_node_1',
          toNode: 'hub_alpha',
          actionSignature: 'move_south',
          vitalChannelId: 'unit_alpha:vital',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'field_node_1',
          toNode: 'field_node_2',
          actionSignature: 'move_north',
          vitalChannelId: 'unit_alpha:vital',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'field_node_2',
          toNode: 'field_node_1',
          actionSignature: 'move_south',
          vitalChannelId: 'unit_alpha:vital',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
      ],
    })

    const breachRes = evaluateHomeostaticLogistics(stateNonSubstitutable, {
      currentNode: 'field_node_1',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'push_field_2',
        fromNode: 'field_node_1',
        toNode: 'field_node_2',
        actionSignature: 'move_north',
      },
    })

    expect(breachRes.decision.mode).toBe('return_to_service')
    expect(breachRes.decision.bottleneckChannelId).toBe('unit_alpha:breach_charge')
  })

  it('scenario 7: rejects battle-end passive regen & level-up confounding for anchor promotion, preserves full-capacity anchors, and decays hidden channels safely', () => {
    const beforeVital = makeVitalChannel({ current: 40, capacity: 100 })
    const afterPassiveRegen = makeVitalChannel({ current: 55, capacity: 100 })
    const afterFullVital = makeVitalChannel({ current: 100, capacity: 100 })

    const baseState = createHomeostaticLogisticsState({
      channels: [beforeVital],
      anchors: [
        {
          anchorId: 'candidate_floor_statue',
          verification: 'candidate',
          availability: 'unknown',
          scope: { sceneKey: 'hallway_node_4' },
          interactionKey: 'inspect_statue',
          preconditions: [],
          conversions: [],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-statue'],
        },
        makeRepeatableHealAnchor('verified_hub_terminal', 'hub_alpha', 'effect_verified'),
      ],
      initialStep: 10,
    })

    const passiveAdj = adjudicateServiceAnchorInteraction(baseState, {
      anchorId: 'candidate_floor_statue',
      interactionDispatched: true,
      beforeChannels: { 'unit_alpha:vital_channel': beforeVital },
      afterChannels: { 'unit_alpha:vital_channel': afterPassiveRegen },
      passiveDeltaByChannel: { 'unit_alpha:vital_channel': 15 },
      stepIndex: 11,
    })
    expect(passiveAdj.anchor.verification).not.toBe('effect_verified')
    expect(passiveAdj.netServiceDeltas['unit_alpha:vital_channel']).toBe(0)

    const confoundedAdj = adjudicateServiceAnchorInteraction(baseState, {
      anchorId: 'candidate_floor_statue',
      interactionDispatched: true,
      beforeChannels: { 'unit_alpha:vital_channel': beforeVital },
      afterChannels: { 'unit_alpha:vital_channel': afterFullVital },
      confoundingEvents: ['battle_end_regen', 'level_up'],
      stepIndex: 12,
    })
    expect(confoundedAdj.outcome).toBe('rejected_confounded')
    expect(confoundedAdj.anchor.verification).toBe('candidate')
    expect(confoundedAdj.anchor.successfulUses).toBe(0)

    const noDispatchAdj = adjudicateServiceAnchorInteraction(baseState, {
      anchorId: 'candidate_floor_statue',
      interactionDispatched: false,
      beforeChannels: { 'unit_alpha:vital_channel': beforeVital },
      afterChannels: { 'unit_alpha:vital_channel': afterFullVital },
      stepIndex: 12,
    })
    expect(noDispatchAdj.outcome).toBe('rejected_no_dispatch')

    const fullCapAdj = adjudicateServiceAnchorInteraction(baseState, {
      anchorId: 'verified_hub_terminal',
      interactionDispatched: true,
      beforeChannels: { 'unit_alpha:vital_channel': afterFullVital },
      afterChannels: { 'unit_alpha:vital_channel': afterFullVital },
      stepIndex: 13,
    })
    expect(fullCapAdj.outcome).toBe('inconclusive_at_full_capacity')
    expect(fullCapAdj.anchor.verification).toBe('effect_verified')
    expect(fullCapAdj.anchor.failedUses).toBe(0)

    const stateAtStep10 = observeAndDecayResourceChannels(baseState, {
      stepIndex: 10,
      observations: [
        {
          channelId: 'unit_alpha:skill_cap_1',
          ownerKey: 'unit_alpha',
          role: 'action',
          unitKey: 'uses',
          value: 12,
          capacity: 20,
          refreshScope: 'service',
          depletionEffect: 'action_disabled',
        },
      ],
    })
    const stateAfterMenuClosed = observeAndDecayResourceChannels(stateAtStep10, {
      stepIndex: 15,
      observations: [
        {
          channelId: 'unit_alpha:vital_channel',
          value: 80,
          capacity: 100,
        },
      ],
    })
    const hiddenEst = stateAfterMenuClosed.channels['unit_alpha:skill_cap_1']!.estimate!
    expect(hiddenEst.lower).toBeGreaterThan(0)
    expect(hiddenEst.lower).toBeLessThan(12)
    expect(hiddenEst.upper).toBeGreaterThan(12)
    expect(hiddenEst.confidence).toBeLessThan(1)
    expect(hiddenEst.confidence).toBeGreaterThanOrEqual(stateAfterMenuClosed.thresholds.minConfidenceFloor)
  })

  it('scenario 8: flags logisticsCycleInfeasible=true and reroutes when full capacity fails round-trip H or real state-machine cycle repeats >= 2 times', () => {
    const fullButUnderpoweredState = createHomeostaticLogisticsState({
      mode: 'service_interaction',
      channels: [
        makeVitalChannel({
          current: 40,
          capacity: 40,
          safetyReserve: 5,
        }),
      ],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      targetAnchorId: 'anchor_hub_alpha',
      activeBookmark: {
        bookmarkId: 'bm_deep_vault_1',
        campaignId: 'camp_01',
        timelineEpoch: 1,
        parentGoalId: 'goal_clear_vault',
        suspendedObjectiveId: 'obj_enter_boss_hall',
        linkedLeadIds: ['lead_vault'],
        frontierNodeId: 'deep_vault_gate',
        frontierFingerprint: 'fp_deep_vault_gate',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'deep_vault_gate' }],
        remainingActiveBudget: 16,
        progressEvidenceRefs: ['ev-gate'],
        suspendedAtStep: 40,
        reason: 'Low margin at gate',
      },
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'deep_vault_gate',
          actionSignature: 'march_north',
          lossAmount: 17,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'deep_vault_gate',
          toNode: 'hub_alpha',
          actionSignature: 'retreat_south',
          lossAmount: 17,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'deep_vault_gate',
          toNode: 'boss_hall',
          actionSignature: 'breach_door',
          lossAmount: 6,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'boss_hall',
          toNode: 'deep_vault_gate',
          actionSignature: 'withdraw_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
      ],
    })

    const infeasibleEval = evaluateHomeostaticLogistics(fullButUnderpoweredState, {
      currentNode: 'hub_alpha',
      stepIndex: 48,
      nextFrontierPush: {
        optionId: 'push_boss_hall',
        fromNode: 'deep_vault_gate',
        toNode: 'boss_hall',
        actionSignature: 'breach_door',
      },
    })

    expect(infeasibleEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(infeasibleEval.decision.resumedBookmark).toBeUndefined()
    expect(infeasibleEval.decision.roundTripMargin).toBeCloseTo(-0.25, 5)
    expect(infeasibleEval.decision.mode).toBe('conserve_and_seek_anchor')

    let repeatState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 18, capacity: 50, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'gate_node',
          actionSignature: 'go_north',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'hub_alpha',
          actionSignature: 'go_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'inner_node',
          actionSignature: 'go_east',
          lossAmount: 8,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'inner_node',
          toNode: 'gate_node',
          actionSignature: 'go_west',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'side_bypass',
          actionSignature: 'go_west_bypass',
          lossAmount: 2,
        }),
      ],
    })

    const cycle1Preempt = evaluateHomeostaticLogistics(repeatState, {
      currentNode: 'gate_node',
      stepIndex: 60,
      proposedAdvance: {
        optionId: 'push_inner',
        fromNode: 'gate_node',
        toNode: 'inner_node',
        actionSignature: 'go_east',
      },
    })
    expect(cycle1Preempt.decision.mode).toBe('return_to_service')
    expect(cycle1Preempt.decision.logisticsCycleInfeasible).toBeUndefined()

    repeatState = observeAndDecayResourceChannels(cycle1Preempt.state, {
      stepIndex: 62,
      observations: [{ channelId: 'unit_alpha:vital_channel', value: 50, capacity: 50 }],
    })
    const atHubHealed = evaluateHomeostaticLogistics(repeatState, {
      currentNode: 'hub_alpha',
      stepIndex: 62,
      nextFrontierPush: {
        optionId: 'push_inner',
        fromNode: 'gate_node',
        toNode: 'inner_node',
        actionSignature: 'go_east',
      },
    })
    expect(atHubHealed.decision.mode).toBe('resume_frontier')

    repeatState = observeAndDecayResourceChannels(atHubHealed.state, {
      stepIndex: 64,
      observations: [{ channelId: 'unit_alpha:vital_channel', value: 45, capacity: 50 }],
    })
    const backAtGate = evaluateHomeostaticLogistics(repeatState, {
      currentNode: 'gate_node',
      stepIndex: 64,
      nextFrontierPush: {
        optionId: 'push_inner',
        fromNode: 'gate_node',
        toNode: 'inner_node',
        actionSignature: 'go_east',
      },
    })
    expect(backAtGate.decision.mode).toBe('normal')
    expect(backAtGate.state.activeBookmark).toBeUndefined()

    repeatState = observeAndDecayResourceChannels(backAtGate.state, {
      stepIndex: 70,
      observations: [{ channelId: 'unit_alpha:vital_channel', value: 18, capacity: 50 }],
    })
    const cycle2Preempt = evaluateHomeostaticLogistics(repeatState, {
      currentNode: 'gate_node',
      stepIndex: 70,
      proposedAdvance: {
        optionId: 'push_inner',
        fromNode: 'gate_node',
        toNode: 'inner_node',
        actionSignature: 'go_east',
      },
    })
    expect(cycle2Preempt.decision.logisticsCycleInfeasible).toBe(true)
    expect(cycle2Preempt.decision.mode).toBe('conserve_and_seek_anchor')
    expect(cycle2Preempt.decision.selectedAnchorId).toBeUndefined()
    expect(cycle2Preempt.decision.plannedRoute).toBeUndefined()
    expect(cycle2Preempt.decision.recommendedExplorationEdge?.toNode).toBe('side_bypass')
    expect(() => v.parse(HomeostaticLogisticsStateSchema, cycle2Preempt.state)).not.toThrow()
  })

  it('r01 & p0-02: preempts below safety reserve facing fatal sink and never dispatches deterministically fatal retreat routes', () => {
    const state = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 5, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_node_a', 'node_a')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'sink_s',
          actionSignature: 'enter_sink',
          lossAmount: 6,
          reverseReachability: 'blocked',
        }),
      ],
    })

    const res = evaluateHomeostaticLogistics(state, {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'opt_sink',
        fromNode: 'node_a',
        toNode: 'sink_s',
        actionSignature: 'enter_sink',
      },
    })

    expect(res.decision.crossedIrreversibleBoundary).toBe(true)
    expect(res.decision.preemptActiveObjective).toBe(true)
    expect(res.decision.mode).toBe('service_interaction')
    expect(res.decision.selectedAnchorId).toBe('anchor_node_a')

    // P0-02 counterexample: 20/100 HP, reserve 10, sole route to anchor K costs 25 (arrival -5 <= 0).
    // Must NEVER dispatch A -> K as return_to_service plannedRoute or recommendedExplorationEdge!
    const fatalRetreatState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_k',
          actionSignature: 'march_through_hazard',
          lossAmount: 25,
        }),
      ],
    })

    const fatalRetreatRes = evaluateHomeostaticLogistics(fatalRetreatState, {
      currentNode: 'node_a',
      stepIndex: 12,
      proposedAdvance: {
        optionId: 'opt_k',
        fromNode: 'node_a',
        toNode: 'node_k',
        actionSignature: 'march_through_hazard',
      },
    })

    expect(fatalRetreatRes.decision.preemptActiveObjective).toBe(true)
    expect(fatalRetreatRes.decision.mode).toBe('conserve_and_seek_anchor')
    expect(fatalRetreatRes.decision.plannedRoute).toBeUndefined()
    expect(fatalRetreatRes.decision.recommendedExplorationEdge).toBeUndefined()

    // Emergency survival also refuses to attach a fatal retreat route
    const emergencyFatalState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 2, capacity: 100, safetyReserve: 25 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_k',
          actionSignature: 'march_through_hazard',
          lossAmount: 10,
        }),
      ],
    })
    const emergencyRes = evaluateHomeostaticLogistics(emergencyFatalState, {
      currentNode: 'node_a',
      stepIndex: 13,
    })
    expect(emergencyRes.decision.mode).toBe('emergency_survival')
    expect(emergencyRes.decision.plannedRoute).toBeUndefined()
  })

  it('r02: blocks fatal irreversible sink on both first and repeated activeBookmark evaluations even with safe sibling detour, and blocks insufficient_evidence across SCC', () => {
    // P0-01 Counterexample A: A -> S (loss 100, fatal) alongside safe detour A <-> B (loss 1).
    const state = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 95, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_node_a', 'node_a')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'fatal_sink_s',
          actionSignature: 'leap_fatal_chasm',
          lossAmount: 100,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'a_detour',
          lossAmount: 1,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_a',
          actionSignature: 'return_to_a',
          lossAmount: 1,
          reverseReachability: 'verified',
        }),
      ],
    })

    const firstEval = evaluateHomeostaticLogistics(state, {
      currentNode: 'node_a',
      stepIndex: 12,
      proposedAdvance: {
        optionId: 'opt_fatal_leap',
        fromNode: 'node_a',
        toNode: 'fatal_sink_s',
        actionSignature: 'leap_fatal_chasm',
      },
    })

    expect(firstEval.decision.preemptActiveObjective).toBe(true)
    expect(firstEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(firstEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(firstEval.decision.recommendedExplorationEdge?.toNode).toBe('node_b')

    // Second consecutive evaluation feeding back `firstEval.state` (with activeBookmark at node_a)
    // and proposing the SAME fatal `leap_fatal_chasm` MUST still block (never mode: 'normal'!).
    const secondEval = evaluateHomeostaticLogistics(firstEval.state, {
      currentNode: 'node_a',
      stepIndex: 13,
      proposedAdvance: {
        optionId: 'opt_fatal_leap',
        fromNode: 'node_a',
        toNode: 'fatal_sink_s',
        actionSignature: 'leap_fatal_chasm',
      },
    })

    expect(secondEval.decision.preemptActiveObjective).toBe(true)
    expect(secondEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(secondEval.decision.logisticsCycleInfeasible).toBe(true)

    // Even if nextFrontierPush points to safe `a_detour`, proposing `leap_fatal_chasm` as proposedAdvance is STILL blocked!
    const thirdEvalWithSafeNextHint = evaluateHomeostaticLogistics(firstEval.state, {
      currentNode: 'node_a',
      stepIndex: 14,
      nextFrontierPush: {
        optionId: 'hint_detour',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'a_detour',
      },
      proposedAdvance: {
        optionId: 'opt_fatal_leap',
        fromNode: 'node_a',
        toNode: 'fatal_sink_s',
        actionSignature: 'leap_fatal_chasm',
      },
    })
    expect(thirdEvalWithSafeNextHint.decision.preemptActiveObjective).toBe(true)
    expect(thirdEvalWithSafeNextHint.decision.mode).not.toBe('normal')

    // P0-01 Counterexample B & P2-03: Genuine cross-SCC edge (`node_mid -> node_a` and `node_mid -> node_unknown_ret -> node_a`,
    // with NO path back to `node_mid`, so `node_mid`, `node_unknown_ret`, and `node_a` occupy 3 distinct SCCs!)
    // where return topology exists without loss samples ('insufficient_evidence') must NOT enter one-way normal approval!
    const unmeasuredReturnState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_node_a', 'node_a')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_mid',
          toNode: 'node_a',
          actionSignature: 'retreat_to_a',
          lossAmount: 2,
          contextKey: 'ctx_safe',
        }),
        {
          fromNode: 'node_mid',
          toNode: 'node_unknown_ret',
          actionSignature: 'enter_unmeasured',
          contextKey: 'ctx_safe',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [[{ channelId: 'unit_alpha:vital_channel', amount: 2 }]],
          outcomeSamples: ['encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-1'],
        },
        {
          fromNode: 'node_unknown_ret',
          toNode: 'node_a',
          actionSignature: 'unmeasured_portal_back',
          contextKey: 'ctx_unmeasured_portal',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [],
          resourceLossSamples: [],
          outcomeSamples: [],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-2'],
        },
      ],
    })

    const unmeasuredRes = evaluateHomeostaticLogistics(unmeasuredReturnState, {
      currentNode: 'node_mid',
      stepIndex: 15,
      proposedAdvance: {
        optionId: 'opt_unmeasured',
        fromNode: 'node_mid',
        toNode: 'node_unknown_ret',
        actionSignature: 'enter_unmeasured',
        contextKey: 'ctx_safe',
      },
    })
    expect(unmeasuredRes.sccSummary.componentByNode.node_mid).not.toBe(
      unmeasuredRes.sccSummary.componentByNode.node_unknown_ret,
    )
    expect(unmeasuredRes.sccSummary.componentByNode.node_unknown_ret).not.toBe(
      unmeasuredRes.sccSummary.componentByNode.node_a,
    )
    expect(unmeasuredRes.decision.crossedIrreversibleBoundary).toBe(true)
    expect(unmeasuredRes.decision.safetyMargin).toBe('unknown')
    expect(unmeasuredRes.decision.mode).toBe('conserve_and_seek_anchor')
    expect(unmeasuredRes.decision.preemptActiveObjective).toBe(true)
  })

  it('r03: defeat-only reverse attempts (including 33-attempt sliding-window legacy history) never certify arrival or merge SCC, and synthesize terminal loss', () => {
    let state = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 40, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_node_a', 'node_a')],
      routeEdges: [
        {
          fromNode: 'node_legacy_from',
          toNode: 'node_a',
          actionSignature: 'cursed_bridge',
          contextKey: 'ctx_cursed',
          traversalCount: 33,
          durationSamples: Array.from({ length: 32 }, () => 2),
          resourceLossSamples: Array.from({ length: 32 }, () => []),
          outcomeSamples: Array.from({ length: 32 }, () => 'defeat' as const),
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-33-defeats'],
        },
      ],
    })

    const normalized33Defeats = Object.values(state.routeEdges).find(
      e => e.fromNode === 'node_legacy_from',
    )!
    expect(normalized33Defeats.traversalCount).toBe(33)
    expect(normalized33Defeats.successfulArrivalCount).toBe(0)
    expect(normalized33Defeats.resourceLossSamples[0]?.[0]?.amount).toBeGreaterThanOrEqual(100)

    state = recordRouteEdgeTraversal(state, {
      fromNode: 'node_a',
      toNode: 'node_b',
      actionSignature: 'step_forward',
      durationCost: 1,
      resourceLosses: [{ channelId: 'unit_alpha:vital_channel', amount: 5 }],
      outcome: 'encounter',
    })
    state = recordRouteEdgeTraversal(state, {
      fromNode: 'node_b',
      toNode: 'node_a',
      actionSignature: 'attempt_climb_back',
      durationCost: 2,
      resourceLosses: [],
      outcome: 'defeat',
    })

    const reverseEdge = Object.values(state.routeEdges).find(
      e => e.fromNode === 'node_b' && e.toNode === 'node_a',
    )!
    expect(reverseEdge.traversalCount).toBe(1)
    expect(reverseEdge.successfulArrivalCount).toBe(0)
    expect(reverseEdge.resourceLossSamples[0]?.[0]?.amount).toBeGreaterThanOrEqual(100)

    const scc = analyzeDirectedSccTopology(state)
    expect(scc.componentByNode.node_a).not.toBe(scc.componentByNode.node_b)

    const lowAtB = observeAndDecayResourceChannels(state, {
      stepIndex: 21,
      observations: [{ channelId: 'unit_alpha:vital_channel', value: 18, capacity: 100 }],
    })
    const evalLowAtB = evaluateHomeostaticLogistics(lowAtB, {
      currentNode: 'node_b',
      stepIndex: 21,
    })
    expect(evalLowAtB.decision.mode).toBe('conserve_and_seek_anchor')
    expect(evalLowAtB.decision.selectedAnchorId).toBeUndefined()
  })

  it('r04: excludes zero-traversal candidate edges and unverified conditional edges from verified SCC and return routes', () => {
    const state = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_node_a', 'node_a')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'go_east',
          lossAmount: 4,
        }),
        {
          fromNode: 'node_b',
          toNode: 'node_a',
          actionSignature: 'untried_shortcut_west',
          contextKey: 'region_default',
          traversalCount: 0,
          successfulArrivalCount: 0,
          durationSamples: [],
          resourceLossSamples: [],
          outcomeSamples: [],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-candidate-door'],
        },
        {
          ...makeDeterministicEdge({
            fromNode: 'node_b',
            toNode: 'node_a',
            actionSignature: 'conditional_lift_west',
            lossAmount: 0,
          }),
          prerequisites: [{ kind: 'entity_attr_equals', entityKey: 'lift_power', attr: 'active', expected: true }],
        },
      ],
    })

    const scc = analyzeDirectedSccTopology(state)
    expect(scc.componentByNode.node_a).not.toBe(scc.componentByNode.node_b)

    const res = evaluateHomeostaticLogistics(state, {
      currentNode: 'node_b',
      stepIndex: 15,
    })
    expect(res.decision.mode).toBe('conserve_and_seek_anchor')
    expect(res.decision.selectedAnchorId).toBeUndefined()
  })

  it('r05: decays confidence and widens interval even when consecutive metadata-only { channelId } observations arrive', () => {
    let state = createHomeostaticLogisticsState({
      initialStep: 10,
      channels: [
        {
          channelId: 'unit_alpha:skill_cap_1',
          ownerKey: 'unit_alpha',
          role: 'action',
          unitKey: 'uses',
          estimate: { lower: 12, upper: 12, capacity: 20, confidence: 1 },
          refreshScope: 'service',
          depletionEffect: 'action_disabled',
          evidenceRefs: ['obs-10'],
          lastObservedAt: 10,
        },
      ],
    })

    for (let step = 11; step <= 15; step += 1) {
      state = observeAndDecayResourceChannels(state, {
        stepIndex: step,
        observations: [{ channelId: 'unit_alpha:skill_cap_1', evidenceRef: `meta-ping-${step}` }],
      })
    }

    const est = state.channels['unit_alpha:skill_cap_1']!.estimate!
    expect(state.channels['unit_alpha:skill_cap_1']!.lastObservedAt).toBe(10)
    expect(est.confidence).toBeLessThan(0.8)
    expect(est.lower).toBeLessThan(12)
    expect(est.upper).toBeGreaterThan(12)
  })

  it('r06: shifts hidden channel lower bound downward on known_loss and encounter events without mutating historical edge samples, and invalidates on rollback', () => {
    const initial = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 10,
      channels: [
        {
          channelId: 'unit_alpha:vital_channel',
          ownerKey: 'unit_alpha',
          role: 'survival',
          unitKey: 'vital',
          estimate: { lower: 12, upper: 12, capacity: 20, confidence: 1 },
          refreshScope: 'service',
          depletionEffect: 'terminal_risk',
          evidenceRefs: ['obs-10'],
          lastObservedAt: 10,
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'n1',
          toNode: 'n2',
          actionSignature: 'walk',
          lossAmount: 2,
        }),
      ],
    })

    const afterKnownLoss = observeAndDecayResourceChannels(initial, {
      stepIndex: 11,
      observations: [],
      events: [{ kind: 'known_loss', channelId: 'unit_alpha:vital_channel', amount: 8 }],
    })

    const estLoss = afterKnownLoss.channels['unit_alpha:vital_channel']!.estimate!
    expect(estLoss.lower).toBeLessThanOrEqual(4)
    expect(afterKnownLoss.channels['unit_alpha:vital_channel']!.lastMutatedAtStep).toBe(11)
    expect(Object.values(afterKnownLoss.routeEdges)[0]!.resourceLossSamples).toHaveLength(3)

    // Encounter event without explicit amount conservatively widens survival lower bound downward
    const afterEncounter = observeAndDecayResourceChannels(initial, {
      stepIndex: 11,
      observations: [],
      events: [{ kind: 'encounter' }],
    })
    expect(afterEncounter.channels['unit_alpha:vital_channel']!.estimate!.lower).toBeLessThan(8)

    // Rolling back to step 10 without snapshot MUST invalidate the step-11 hidden deduction!
    const rolledTo10 = reconcileLogisticsTimelineEpoch(afterKnownLoss, {
      timelineEpoch: 1,
      restoredStep: 10,
    })
    expect(rolledTo10.channels['unit_alpha:vital_channel']?.estimate).toBeUndefined()
  })

  it('r07: preserves survival anchor at 100/100 despite depleted turn channel or unaffordable catalog items, and ignores out-of-scope turn regen', () => {
    const fullVital = makeVitalChannel({ current: 100, capacity: 100 })
    const emptyTurnAp: ResourceChannel = {
      channelId: 'unit_alpha:turn_ap',
      ownerKey: 'unit_alpha',
      role: 'action',
      unitKey: 'ap',
      estimate: { lower: 0, upper: 0, capacity: 3, confidence: 1 },
      refreshScope: 'turn',
      depletionEffect: 'action_disabled',
      evidenceRefs: ['obs-ap'],
      lastObservedAt: 5,
    }
    const refilledTurnAp: ResourceChannel = {
      ...emptyTurnAp,
      estimate: { lower: 3, upper: 3, capacity: 3, confidence: 1 },
    }
    const depletedUncoveredSkill: ResourceChannel = {
      channelId: 'unit_alpha:special_charge',
      ownerKey: 'unit_alpha',
      role: 'action',
      unitKey: 'charges',
      estimate: { lower: 0, upper: 0, capacity: 5, confidence: 1 },
      refreshScope: 'service',
      depletionEffect: 'action_disabled',
      evidenceRefs: ['obs-sc'],
      lastObservedAt: 5,
    }
    const zeroCoins: ResourceChannel = {
      channelId: 'bag:coins',
      ownerKey: 'bag',
      role: 'stock',
      unitKey: 'coins',
      estimate: { lower: 0, upper: 0, confidence: 1 },
      refreshScope: 'persistent',
      depletionEffect: 'reduced_options',
      evidenceRefs: ['obs-coins'],
      lastObservedAt: 5,
    }

    const beforeMap: Record<string, ResourceChannel> = {
      'unit_alpha:vital_channel': { ...fullVital, registrationOrder: 0 },
      'unit_alpha:turn_ap': { ...emptyTurnAp, registrationOrder: 1 },
      'unit_alpha:special_charge': { ...depletedUncoveredSkill, registrationOrder: 2 },
      'bag:coins': { ...zeroCoins, registrationOrder: 3 },
    }
    const afterMap: Record<string, ResourceChannel> = {
      ...beforeMap,
      'unit_alpha:turn_ap': { ...refilledTurnAp, registrationOrder: 1 },
    }

    const state = createHomeostaticLogisticsState({
      channels: beforeMap,
      anchors: [
        {
          anchorId: 'anchor_conditional_vital_fountain',
          verification: 'effect_verified',
          availability: 'conditional',
          scope: { sceneKey: 'hub_fountain' },
          interactionKey: 'drink_fountain',
          preconditions: [],
          conversions: [
            {
              conversionId: 'unaffordable_special_refill',
              consumes: [{ channelId: 'bag:coins', amount: 500 }],
              produces: [{ channelId: 'unit_alpha:special_charge', amount: 5 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          verifiedCoveredChannelIds: ['unit_alpha:vital_channel'],
          successfulUses: 2,
          failedUses: 0,
          lastVerifiedAt: 4,
          evidenceRefs: ['ev-fountain'],
        },
      ],
    })

    const adj = adjudicateServiceAnchorInteraction(state, {
      anchorId: 'anchor_conditional_vital_fountain',
      interactionDispatched: true,
      dispatchReceipt: {
        dispatchedActionKey: 'drink_fountain',
        receiptId: 'rcpt-101',
      },
      beforeChannels: beforeMap,
      afterChannels: afterMap,
      stepIndex: 9,
    })

    expect(adj.outcome).toBe('inconclusive_at_full_capacity')
    expect(adj.anchor.verification).toBe('effect_verified')
    expect(adj.anchor.failedUses).toBe(0)
    expect(adj.anchor.verifiedCoveredChannelIds).not.toContain('unit_alpha:turn_ap')
    expect(
      isAnchorServiceableForDeficit(adj.anchor, adj.state, ['unit_alpha:special_charge']),
    ).toBe(false)
  })

  it('r08: matches exact same-currency cost (1 token vs 2 tokens) for usedCount attribution and refuses arbitrary decrement on ambiguous ties', () => {
    const beforeSameCoin: Record<string, ResourceChannel> = {
      'unit_alpha:vital_channel': { ...makeVitalChannel({ current: 40, capacity: 100 }), registrationOrder: 0 },
      'bag:token': {
        channelId: 'bag:token',
        ownerKey: 'bag',
        role: 'stock',
        unitKey: 'count',
        estimate: { lower: 2, upper: 2, confidence: 1 },
        refreshScope: 'persistent',
        depletionEffect: 'reduced_options',
        evidenceRefs: ['obs-tok'],
        lastObservedAt: 5,
        registrationOrder: 1,
      },
    }
    const afterSpentTwo: Record<string, ResourceChannel> = {
      'unit_alpha:vital_channel': { ...makeVitalChannel({ current: 90, capacity: 100 }), registrationOrder: 0 },
      'bag:token': {
        ...beforeSameCoin['bag:token']!,
        estimate: { lower: 0, upper: 0, confidence: 1 },
        registrationOrder: 1,
      },
    }

    const state = createHomeostaticLogisticsState({
      channels: afterSpentTwo,
      anchors: [
        {
          anchorId: 'anchor_tiered_dispenser',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'station_1' },
          interactionKey: 'use_dispenser',
          preconditions: [],
          conversions: [
            {
              conversionId: 'a_conv_cost_1',
              consumes: [{ channelId: 'bag:token', amount: 1 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
            {
              conversionId: 'b_conv_cost_2',
              consumes: [{ channelId: 'bag:token', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-disp'],
        },
        {
          anchorId: 'anchor_ambiguous_twin',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'station_2' },
          interactionKey: 'use_twin',
          preconditions: [],
          conversions: [
            {
              conversionId: 'twin_1',
              consumes: [{ channelId: 'bag:token', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
            {
              conversionId: 'twin_2',
              consumes: [{ channelId: 'bag:token', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-twin'],
        },
      ],
    })

    const adjExact = adjudicateServiceAnchorInteraction(state, {
      anchorId: 'anchor_tiered_dispenser',
      interactionDispatched: true,
      beforeChannels: beforeSameCoin,
      afterChannels: afterSpentTwo,
      stepIndex: 8,
    })

    const conv1 = adjExact.anchor.conversions.find(c => c.conversionId === 'a_conv_cost_1')!
    const conv2 = adjExact.anchor.conversions.find(c => c.conversionId === 'b_conv_cost_2')!
    expect(conv1.usedCount).toBe(0)
    expect(conv2.usedCount).toBe(1)

    // Ambiguous identical twin conversions without conversionId receipt must NOT arbitrarily decrement twin_1
    const adjAmbiguous = adjudicateServiceAnchorInteraction(state, {
      anchorId: 'anchor_ambiguous_twin',
      interactionDispatched: true,
      beforeChannels: beforeSameCoin,
      afterChannels: afterSpentTwo,
      stepIndex: 9,
    })
    expect(adjAmbiguous.anchor.conversions[0]?.usedCount).toBe(0)
    expect(adjAmbiguous.anchor.conversions[1]?.usedCount).toBe(0)
  })

  it('r09: rejects duplicate currency overflow, missing co-reagent, unverified limited maxUses, zero net gain at full cap, and preserves usedCount on catalog refresh', () => {
    const state = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 20, capacity: 100 }),
        {
          channelId: 'bag:currency',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'credits',
          estimate: { lower: 60, upper: 60, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-c'],
          lastObservedAt: 5,
        },
        {
          channelId: 'bag:reagent_x',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'units',
          estimate: { lower: 0, upper: 0, confidence: 1 },
          refreshScope: 'manual',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-x'],
          lastObservedAt: 5,
        },
        {
          channelId: 'bag:reagent_y',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'units',
          estimate: { lower: 0, upper: 0, confidence: 1 },
          refreshScope: 'manual',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-y'],
          lastObservedAt: 5,
        },
        {
          channelId: 'bag:capped_pack',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'units',
          estimate: { lower: 3, upper: 3, capacity: 3, confidence: 1 },
          refreshScope: 'manual',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-cap'],
          lastObservedAt: 5,
        },
      ],
      fieldConversions: [
        {
          conversionId: 'craft_kit_from_x_and_y',
          consumes: [
            { channelId: 'bag:reagent_x', amount: 1 },
            { channelId: 'bag:reagent_y', amount: 1 },
          ],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 60 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
        {
          conversionId: 'use_capped_pack',
          consumes: [{ channelId: 'bag:capped_pack', amount: 1 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
      anchors: [
        {
          anchorId: 'shop_duplicate_cost',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'market_dup' },
          interactionKey: 'buy_dup',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_split_fee',
              consumes: [
                { channelId: 'bag:currency', amount: 40 },
                { channelId: 'bag:currency', amount: 40 },
              ],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 60 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-dup'],
        },
        {
          anchorId: 'shop_missing_co_reagent',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'market_reagent' },
          interactionKey: 'buy_x',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_buy_x_only',
              consumes: [{ channelId: 'bag:currency', amount: 30 }],
              produces: [{ channelId: 'bag:reagent_x', amount: 1 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-x'],
        },
        {
          anchorId: 'shop_unbounded_limited',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'market_lim' },
          interactionKey: 'buy_lim',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_missing_max_uses',
              consumes: [{ channelId: 'bag:currency', amount: 10 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-lim'],
        },
        {
          anchorId: 'shop_already_full_stock',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'market_cap' },
          interactionKey: 'buy_cap',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_buy_already_capped',
              consumes: [{ channelId: 'bag:currency', amount: 10 }],
              produces: [{ channelId: 'bag:capped_pack', amount: 1 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-cap'],
        },
      ],
    })

    expect(isAnchorServiceableForDeficit(state.anchors.shop_duplicate_cost!, state, ['unit_alpha:vital_channel'])).toBe(false)
    expect(isAnchorServiceableForDeficit(state.anchors.shop_missing_co_reagent!, state, ['unit_alpha:vital_channel'])).toBe(false)
    expect(isAnchorServiceableForDeficit(state.anchors.shop_unbounded_limited!, state, ['unit_alpha:vital_channel'])).toBe(false)
    expect(isAnchorServiceableForDeficit(state.anchors.shop_already_full_stock!, state, ['unit_alpha:vital_channel'])).toBe(false)

    // Catalog refresh must preserve existing worldline usedCount = 1!
    const exhaustedConvAnchor: VerifiedServiceAnchor = {
      anchorId: 'shop_finite_1',
      verification: 'effect_verified',
      availability: 'repeatable',
      scope: { sceneKey: 'market_f1' },
      interactionKey: 'open_f1',
      preconditions: [],
      conversions: [
        {
          conversionId: 'conv_once',
          consumes: [{ channelId: 'bag:currency', amount: 10 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 1,
          usedCount: 1,
        },
      ],
      successfulUses: 1,
      failedUses: 0,
      lastVerifiedAt: 6,
      evidenceRefs: ['ev-f1'],
    }
    const stateWithSpent = createHomeostaticLogisticsState({
      channels: state.channels,
      anchors: [exhaustedConvAnchor],
    })
    const refreshedCatalog = adjudicateServiceAnchorInteraction(stateWithSpent, {
      anchorId: 'shop_finite_1',
      interactionDispatched: true,
      interfaceOpened: true,
      observedConversions: [
        {
          conversionId: 'conv_once',
          consumes: [{ channelId: 'bag:currency', amount: 10 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 1,
        },
      ],
      beforeChannels: state.channels,
      afterChannels: state.channels,
      stepIndex: 10,
    })
    expect(refreshedCatalog.anchor.conversions[0]?.usedCount).toBe(1)
    expect(
      isAnchorServiceableForDeficit(refreshedCatalog.anchor, refreshedCatalog.state, ['unit_alpha:vital_channel']),
    ).toBe(false)
  })

  it('r10: rejects duplicate group channelIds at state construction, enforces 2-of-2 missing member, and keeps 1-of-2 with unobserved backup evaluable', () => {
    expect(() =>
      v.parse(CapabilityGroupRequirementSchema, {
        groupId: 'dup_group',
        channelIds: ['unit_a:cap', 'unit_a:cap'],
        minSatisfiedCount: 2,
      }),
    ).toThrow()

    expect(() =>
      createHomeostaticLogisticsState({
        channels: [makeVitalChannel({ channelId: 'unit_a:vital', current: 100, capacity: 100 })],
        capabilityRequirements: [
          {
            groupId: 'dup_runtime_group',
            channelIds: ['unit_a:vital', 'unit_a:vital'],
            minSatisfiedCount: 2,
          },
        ],
      }),
    ).toThrow()

    const state2of2Missing = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_a:vital', ownerKey: 'unit_a', current: 100, capacity: 100 }),
        makeVitalChannel({ channelId: 'unit_b:vital', ownerKey: 'unit_b', current: undefined, capacity: 100 }),
      ],
      capabilityRequirements: [
        {
          groupId: 'dual_escort_survival',
          channelIds: ['unit_a:vital', 'unit_b:vital'],
          minSatisfiedCount: 2,
        },
      ],
    })

    const res2of2 = evaluateHomeostaticLogistics(state2of2Missing, {
      currentNode: 'corridor_1',
      stepIndex: 7,
    })
    expect(res2of2.decision.mode).toBe('conserve_and_seek_anchor')
    expect(res2of2.decision.safetyMargin).toBe('unknown')

    // 1-of-2 with healthy observed member A and unobserved optional backup B must NOT downgrade to unknown!
    const state1of2PartialObs = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_a:vital', ownerKey: 'unit_a', current: 95, capacity: 100 }),
        {
          channelId: 'unit_a:strike',
          ownerKey: 'unit_a',
          role: 'action',
          unitKey: 'uses',
          estimate: { lower: 10, upper: 10, capacity: 10, confidence: 1 },
          refreshScope: 'service',
          depletionEffect: 'action_disabled',
          evidenceRefs: ['obs-a'],
          lastObservedAt: 5,
        },
        {
          channelId: 'unit_b:strike',
          ownerKey: 'unit_b',
          role: 'action',
          unitKey: 'uses',
          refreshScope: 'service',
          depletionEffect: 'action_disabled',
          evidenceRefs: ['obs-b-meta'],
          lastObservedAt: 1,
        },
      ],
      capabilityRequirements: [
        {
          groupId: 'any_one_striker',
          channelIds: ['unit_a:strike', 'unit_b:strike'],
          minSatisfiedCount: 1,
        },
      ],
    })

    const res1of2 = evaluateHomeostaticLogistics(state1of2PartialObs, {
      currentNode: 'corridor_1',
      stepIndex: 8,
    })
    expect(res1of2.decision.mode).toBe('normal')
    expect(typeof res1of2.decision.safetyMargin).toBe('number')
  })

  it('r11: hard-excludes dead-end unaffordable shops and filters lethal exits even when another critical channel lacks an observation estimate', () => {
    const statePartialMissingWithFatalExit = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_alpha:vital_channel', current: 18, capacity: 100, safetyReserve: 10 }),
        makeVitalChannel({ channelId: 'unit_beta:vital_unseen', ownerKey: 'unit_beta', current: undefined, capacity: 100 }),
        {
          channelId: 'bag:currency',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'credits',
          estimate: { lower: 10, upper: 10, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-c'],
          lastObservedAt: 4,
        },
      ],
      anchors: [
        {
          anchorId: 'unaffordable_dead_end_shop',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'expensive_shop_node' },
          interactionKey: 'trade',
          preconditions: [],
          conversions: [
            {
              conversionId: 'expensive_heal',
              consumes: [{ channelId: 'bag:currency', amount: 200 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 80 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 3,
          evidenceRefs: ['ev-shop'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'crossroads',
          toNode: 'expensive_shop_node',
          actionSignature: 'walk_to_shop',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'expensive_shop_node',
          toNode: 'crossroads',
          actionSignature: 'leave_shop',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'crossroads',
          toNode: 'lethal_trap_node',
          actionSignature: 'walk_into_trap',
          lossAmount: 30,
        }),
      ],
    })

    // Both `lethal_trap_node` (18 - 30 = -12 <= 0 on observed survival channel!) and
    // `expensive_shop_node` (visited dead-end unaffordable shop!) must be excluded!
    const resSole = evaluateHomeostaticLogistics(statePartialMissingWithFatalExit, {
      currentNode: 'crossroads',
      stepIndex: 10,
    })
    expect(resSole.decision.mode).toBe('conserve_and_seek_anchor')
    expect(resSole.decision.recommendedExplorationEdge).toBeUndefined()
  })

  it('r12: rejects unanchored post-push sinks, refuses to use retreat edge F->K as fake frontier push, and rejects disjoint nextFrontierPush', () => {
    const sinkAfterBookmarkState = createHomeostaticLogisticsState({
      mode: 'service_interaction',
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      targetAnchorId: 'anchor_hub_alpha',
      activeBookmark: {
        bookmarkId: 'bm_cliff_edge',
        campaignId: 'camp_01',
        timelineEpoch: 1,
        parentGoalId: 'g_1',
        suspendedObjectiveId: 'obj_cliff',
        linkedLeadIds: [],
        frontierNodeId: 'cliff_edge',
        frontierFingerprint: 'fp_cliff_edge',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'cliff_edge' }],
        remainingActiveBudget: 12,
        progressEvidenceRefs: [],
        suspendedAtStep: 10,
        reason: 'Pre-cliff resupply',
      },
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'cliff_edge',
          actionSignature: 'go_north',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'cliff_edge',
          toNode: 'hub_alpha',
          actionSignature: 'go_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
      ],
    })

    // Only K -> F and F -> K exist (zero forward edges beyond F): must NOT use F -> K as frontierPush!
    const noForwardPushRes = evaluateHomeostaticLogistics(sinkAfterBookmarkState, {
      currentNode: 'hub_alpha',
      stepIndex: 14,
    })
    expect(noForwardPushRes.decision.mode).not.toBe('resume_frontier')
    expect(noForwardPushRes.decision.resumedBookmark).toBeUndefined()

    // Disjoint nextFrontierPush (`fromNode !== bookmark.frontierNodeId`) must also be rejected!
    const disjointPushRes = evaluateHomeostaticLogistics(sinkAfterBookmarkState, {
      currentNode: 'hub_alpha',
      stepIndex: 15,
      nextFrontierPush: {
        optionId: 'disjoint',
        fromNode: 'other_unrelated_node',
        toNode: 'hub_alpha',
        actionSignature: 'teleport',
        estimatedLossSamples: [[]],
      },
    })
    expect(disjointPushRes.decision.mode).not.toBe('resume_frontier')
  })

  it('r13: keeps returning to service when mid-return full round-trip margin lies strictly between L and H (L < M_rt < H)', () => {
    const state = createHomeostaticLogisticsState({
      mode: 'return_to_service',
      channels: [makeVitalChannel({ current: 35, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      targetAnchorId: 'anchor_hub_alpha',
      activeBookmark: {
        bookmarkId: 'bm_frontier_a',
        campaignId: 'camp_01',
        timelineEpoch: 1,
        parentGoalId: 'g_1',
        suspendedObjectiveId: 'obj_a',
        linkedLeadIds: [],
        frontierNodeId: 'frontier_a',
        frontierFingerprint: 'fp_frontier_a',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'frontier_a' }],
        remainingActiveBudget: 12,
        progressEvidenceRefs: [],
        suspendedAtStep: 15,
        reason: 'Retreating',
      },
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'mid_way',
          toNode: 'hub_alpha',
          actionSignature: 'go_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'mid_way',
          actionSignature: 'go_north',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'mid_way',
          toNode: 'frontier_a',
          actionSignature: 'go_north',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'frontier_a',
          toNode: 'mid_way',
          actionSignature: 'go_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'frontier_a',
          toNode: 'frontier_b',
          actionSignature: 'push_north',
          lossAmount: 5,
        }),
        makeDeterministicEdge({
          fromNode: 'frontier_b',
          toNode: 'hub_alpha',
          actionSignature: 'glide_return',
          lossAmount: 5,
        }),
      ],
    })

    const res = evaluateHomeostaticLogistics(state, {
      currentNode: 'mid_way',
      stepIndex: 18,
      nextFrontierPush: {
        optionId: 'opt_b',
        fromNode: 'frontier_a',
        toNode: 'frontier_b',
        actionSignature: 'push_north',
      },
    })

    expect(res.decision.roundTripMargin).toBeCloseTo(0.10, 5)
    expect(res.decision.mode).toBe('return_to_service')
    expect(res.decision.preemptActiveObjective).toBe(true)
    expect(res.decision.selectedAnchorId).toBe('anchor_hub_alpha')
  })

  it('r14: keeps cycle counting idempotent across consecutive repeated evaluations within the same resupply trip', () => {
    const baseState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 18, capacity: 50, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'gate_node',
          actionSignature: 'go_north',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'hub_alpha',
          actionSignature: 'go_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'inner_node',
          actionSignature: 'go_east',
          lossAmount: 8,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'inner_node',
          toNode: 'gate_node',
          actionSignature: 'go_west',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
      ],
    })

    const eval1 = evaluateHomeostaticLogistics(baseState, {
      currentNode: 'gate_node',
      stepIndex: 20,
      proposedAdvance: {
        optionId: 'push_inner',
        fromNode: 'gate_node',
        toNode: 'inner_node',
        actionSignature: 'go_east',
      },
    })
    const eval2 = evaluateHomeostaticLogistics(eval1.state, {
      currentNode: 'gate_node',
      stepIndex: 21,
      proposedAdvance: {
        optionId: 'push_inner',
        fromNode: 'gate_node',
        toNode: 'inner_node',
        actionSignature: 'go_east',
      },
    })
    const eval3 = evaluateHomeostaticLogistics(eval2.state, {
      currentNode: 'gate_node',
      stepIndex: 22,
      proposedAdvance: {
        optionId: 'push_inner',
        fromNode: 'gate_node',
        toNode: 'inner_node',
        actionSignature: 'go_east',
      },
    })

    expect(eval3.decision.mode).toBe('return_to_service')
    expect(eval3.decision.logisticsCycleInfeasible).toBeUndefined()
    const sig = eval1.decision.cycleSignature!
    expect(eval3.state.cycleHistory[sig]?.count).toBe(1)
  })

  it('r15: invalidates stale cycle counts immediately when frontierProgressVersion advances', () => {
    const baseState = createHomeostaticLogisticsState({
      mode: 'service_interaction',
      frontierProgressVersion: 1,
      channels: [makeVitalChannel({ current: 50, capacity: 50, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      targetAnchorId: 'anchor_hub_alpha',
      activeBookmark: {
        bookmarkId: 'bm_gate',
        campaignId: 'camp_01',
        timelineEpoch: 0,
        parentGoalId: 'goal-root',
        suspendedObjectiveId: 'objective-active',
        linkedLeadIds: [],
        frontierNodeId: 'gate_node',
        frontierFingerprint: 'gate_node',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'gate_node' }],
        remainingActiveBudget: 16,
        progressEvidenceRefs: [],
        suspendedAtStep: 20,
        reason: 'Retreating',
      },
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'gate_node',
          actionSignature: 'go_north',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'hub_alpha',
          actionSignature: 'go_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'inner_node',
          actionSignature: 'go_east',
          lossAmount: 8,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'inner_node',
          toNode: 'gate_node',
          actionSignature: 'go_west',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
      ],
    })

    const sig = 'ep0|objective-active|gate_node|anchor_hub_alpha|unit_alpha:vital_channel|cap-v1|route-v1'
    const stateWithOldHistory = {
      ...baseState,
      cycleHistory: {
        [sig]: {
          signature: sig,
          count: 3,
          lastStep: 20,
          bestFrontierProgressVersion: 0,
          markedInfeasible: true,
          excludedStepKeys: ['gate_node::go_south::hub_alpha'],
        },
      },
    }

    const afterProgressEval = evaluateHomeostaticLogistics(stateWithOldHistory, {
      currentNode: 'hub_alpha',
      stepIndex: 30,
      nextFrontierPush: {
        optionId: 'push_inner',
        fromNode: 'gate_node',
        toNode: 'inner_node',
        actionSignature: 'go_east',
      },
    })
    expect(afterProgressEval.decision.logisticsCycleInfeasible).toBeUndefined()
    expect(afterProgressEval.decision.mode).toBe('resume_frontier')
  })

  it('r16: breaks out of unreachable-bookmark loops and permanently excludes both failed frontier push and tripped service return step across repeated evaluations', () => {
    const unreachableBmState = createHomeostaticLogisticsState({
      mode: 'service_interaction',
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      targetAnchorId: 'anchor_hub_alpha',
      activeBookmark: {
        bookmarkId: 'bm_isolated_island',
        campaignId: 'camp_01',
        timelineEpoch: 1,
        parentGoalId: 'g_1',
        suspendedObjectiveId: 'obj_island',
        linkedLeadIds: [],
        frontierNodeId: 'unreachable_island_node',
        frontierFingerprint: 'fp_island',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'unreachable_island_node' }],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 5,
        reason: 'Teleported back without forward link',
      },
      routeEdges: [],
    })

    const resUnreachable = evaluateHomeostaticLogistics(unreachableBmState, {
      currentNode: 'hub_alpha',
      stepIndex: 12,
    })
    expect(resUnreachable.decision.logisticsCycleInfeasible).toBe(true)
    expect(resUnreachable.decision.mode).toBe('conserve_and_seek_anchor')

    // P1-09 residual counterexample: activeBookmark at `gate_node` with cycle count = 2 must NOT
    // re-recommend `gate_node -> hub_alpha` (`go_south`) as recommendedExplorationEdge!
    const sig = 'ep0|objective-active|gate_node|anchor_hub_alpha|unit_alpha:vital_channel|cap-v1|route-v1'
    const trippedAtGateState = {
      ...createHomeostaticLogisticsState({
        mode: 'return_to_service',
        channels: [makeVitalChannel({ current: 18, capacity: 50, safetyReserve: 5 })],
        anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
        targetAnchorId: 'anchor_hub_alpha',
        activeBookmark: {
          bookmarkId: 'bm_gate',
          campaignId: 'camp-default',
          timelineEpoch: 0,
          parentGoalId: 'goal-root',
          suspendedObjectiveId: 'objective-active',
          linkedLeadIds: [],
          frontierNodeId: 'gate_node',
          frontierFingerprint: 'gate_node',
          triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
          activeCycleSignature: sig,
          resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'gate_node' }],
          remainingActiveBudget: 16,
          progressEvidenceRefs: [],
          suspendedAtStep: 20,
          reason: 'Retreating',
        },
        routeEdges: [
          makeDeterministicEdge({
            fromNode: 'hub_alpha',
            toNode: 'gate_node',
            actionSignature: 'go_north',
            lossAmount: 5,
            reverseReachability: 'verified',
          }),
          makeDeterministicEdge({
            fromNode: 'gate_node',
            toNode: 'hub_alpha',
            actionSignature: 'go_south',
            lossAmount: 5,
            reverseReachability: 'verified',
          }),
          makeDeterministicEdge({
            fromNode: 'gate_node',
            toNode: 'inner_node',
            actionSignature: 'go_east',
            lossAmount: 8,
            reverseReachability: 'verified',
          }),
          makeDeterministicEdge({
            fromNode: 'inner_node',
            toNode: 'gate_node',
            actionSignature: 'go_west',
            lossAmount: 5,
            reverseReachability: 'verified',
          }),
        ],
      }),
      cycleHistory: {
        [sig]: {
          signature: sig,
          count: 2,
          lastStep: 25,
          bestFrontierProgressVersion: 0,
        },
      },
    }

    const trippedEval1 = evaluateHomeostaticLogistics(trippedAtGateState, {
      currentNode: 'gate_node',
      stepIndex: 26,
    })
    expect(trippedEval1.decision.mode).toBe('conserve_and_seek_anchor')
    expect(trippedEval1.decision.logisticsCycleInfeasible).toBe(true)
    expect(trippedEval1.decision.recommendedExplorationEdge).toBeUndefined()

    const trippedEval2 = evaluateHomeostaticLogistics(trippedEval1.state, {
      currentNode: 'gate_node',
      stepIndex: 27,
    })
    expect(trippedEval2.decision.recommendedExplorationEdge).toBeUndefined()
  })

  it('r17: rolls back hidden deductions, partial finite conversion uses (1/2 -> 0), and authoritatively restores exhausted checkpoint snapshots', () => {
    const beforeToken: ResourceChannel = {
      channelId: 'bag:charge_token',
      ownerKey: 'bag',
      role: 'stock',
      unitKey: 'count',
      estimate: { lower: 2, upper: 2, confidence: 1 },
      refreshScope: 'persistent',
      depletionEffect: 'reduced_options',
      evidenceRefs: ['obs-t'],
      lastObservedAt: 10,
    }
    const afterOneToken: ResourceChannel = {
      ...beforeToken,
      estimate: { lower: 1, upper: 1, confidence: 1 },
    }

    let state = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 10,
      channels: [
        { ...makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 10 }), lastObservedAt: 10 },
        beforeToken,
      ],
      anchors: [
        {
          anchorId: 'anchor_already_spent_at_ckpt',
          verification: 'exhausted',
          availability: 'single_use',
          scope: { sceneKey: 'shrine_0' },
          interactionKey: 'pray_0',
          preconditions: [],
          conversions: [],
          verifiedCoveredChannelIds: ['unit_alpha:vital_channel'],
          consumedInTimelineEpoch: 1,
          consumedAtStep: 5,
          successfulUses: 1,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-0'],
        },
        {
          anchorId: 'anchor_two_charge_station',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'station_two' },
          interactionKey: 'use_station',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_two_uses',
              consumes: [{ channelId: 'bag:charge_token', amount: 1 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 40 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
          ],
          verifiedCoveredChannelIds: ['unit_alpha:vital_channel'],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 9,
          evidenceRefs: ['ev-st2'],
        },
      ],
    })

    state = captureLogisticsCheckpoint(state, { checkpointId: 'ckpt_10', stepIndex: 10 })

    // At step 15, consume 1 of 2 charges (`usedCount = 1/2`, anchor stays effect_verified, not exhausted!)
    const partialUsed = adjudicateServiceAnchorInteraction(state, {
      anchorId: 'anchor_two_charge_station',
      interactionDispatched: true,
      beforeChannels: state.channels,
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 60, capacity: 100, safetyReserve: 10 }),
        'bag:charge_token': afterOneToken,
      },
      stepIndex: 15,
    })
    expect(partialUsed.anchor.verification).toBe('effect_verified')
    expect(partialUsed.anchor.conversions[0]?.usedCount).toBe(1)

    // Snapshot-less rollback to step 10 MUST revert partial `usedCount = 1/2` back to `0`!
    const rolledNoSnap = reconcileLogisticsTimelineEpoch(partialUsed.state, {
      timelineEpoch: 1,
      restoredStep: 10,
    })
    expect(rolledNoSnap.anchors.anchor_two_charge_station?.conversions[0]?.usedCount).toBe(0)

    // Checkpoint restore MUST authoritatively keep `anchor_already_spent_at_ckpt` as `exhausted`,
    // even if current state mutated it to `effect_verified`!
    const tamperedCurrent: typeof partialUsed.state = {
      ...partialUsed.state,
      anchors: {
        ...partialUsed.state.anchors,
        anchor_already_spent_at_ckpt: {
          ...partialUsed.state.anchors.anchor_already_spent_at_ckpt!,
          verification: 'effect_verified',
        },
      },
    }
    const restoredFromCkpt = reconcileLogisticsTimelineEpoch(tamperedCurrent, {
      timelineEpoch: 2,
      checkpointId: 'ckpt_10',
    })
    expect(restoredFromCkpt.anchors.anchor_already_spent_at_ckpt?.verification).toBe('exhausted')
    expect(restoredFromCkpt.anchors.anchor_two_charge_station?.conversions[0]?.usedCount).toBe(0)
    expect(() => v.parse(HomeostaticLogisticsStateSchema, restoredFromCkpt)).not.toThrow()
  })

  it('r18: aligns outcomeSamples on legacy edges and preserves float-safe replication invariance for custom alpha (0.28 * 25 vs 0.28 * 125)', () => {
    const legacyEdge: RouteEdgeEvidenceInput = {
      fromNode: 'hall_a',
      toNode: 'hall_b',
      actionSignature: 'move_north',
      contextKey: 'dungeon_ctx',
      traversalCount: 3,
      durationSamples: [1, 1, 1],
      resourceLossSamples: [
        [{ channelId: 'unit_alpha:vital_channel', amount: 4 }],
        [{ channelId: 'unit_alpha:vital_channel', amount: 4 }],
        [{ channelId: 'unit_alpha:vital_channel', amount: 4 }],
      ],
      reverseReachability: 'unknown',
      prerequisites: [],
      evidenceRefs: ['ev-legacy'],
    }

    let state = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 50, capacity: 100 })],
      routeEdges: [legacyEdge],
    })

    state = recordRouteEdgeTraversal(state, {
      fromNode: 'hall_a',
      toNode: 'hall_b',
      actionSignature: 'move_north',
      contextKey: 'dungeon_ctx',
      durationCost: 3,
      resourceLosses: [{ channelId: 'unit_alpha:vital_channel', amount: 90 }],
      outcome: 'defeat',
    })

    const updatedEdge = Object.values(state.routeEdges)[0]!
    expect(updatedEdge.durationSamples).toHaveLength(4)
    expect(updatedEdge.resourceLossSamples).toHaveLength(4)
    expect(updatedEdge.outcomeSamples).toEqual(['unknown', 'unknown', 'unknown', 'defeat'])
    expect(() => v.parse(RouteEdgeEvidenceSchema, updatedEdge)).not.toThrow()

    expect(computeEmpiricalLowerQuantile([-0.1, 0.9, 0.9, 0.9], 0.2)).toBe(-0.1)

    // IEEE-754 float boundary: 0.28 * 25 === 7.000000000000001 in JS double precision!
    const dist25 = [
      ...Array.from({ length: 7 }, () => -0.1),
      ...Array.from({ length: 18 }, () => 0.9),
    ]
    const dist125 = [
      ...Array.from({ length: 35 }, () => -0.1),
      ...Array.from({ length: 90 }, () => 0.9),
    ]
    expect(computeEmpiricalLowerQuantile(dist25, 0.28)).toBe(-0.1)
    expect(computeEmpiricalLowerQuantile(dist125, 0.28)).toBe(-0.1)
  })

  it('preserves directed topology invariants across UnifiedStateGraph sync and supports shadowMode calibration', () => {
    let graph = createUnifiedStateGraph()
    graph = recordStateGraphTransition(graph, {
      fromSceneKey: 'node_upper',
      toSceneKey: 'node_lower',
      actionSig: 'drop_down',
      uiChanged: true,
      stepIndex: 3,
    })
    graph = recordStateGraphRestoreEdge(graph, {
      restoredToSceneKey: 'node_upper',
      fromSceneKey: 'node_lower',
      stepIndex: 4,
    })

    let syncedState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 50, capacity: 100 })],
    })
    syncedState = syncDirectedTopologyFromStateGraph(syncedState, graph)
    const edges = Object.values(syncedState.routeEdges)
    expect(edges).toHaveLength(1)
    expect(edges[0]?.fromNode).toBe('node_upper')
    expect(edges[0]?.toNode).toBe('node_lower')
    expect(edges[0]?.reverseReachability).toBe('unknown')

    const crisisShadowState = createHomeostaticLogisticsState({
      shadowMode: true,
      channels: [makeVitalChannel({ current: 2, capacity: 100, safetyReserve: 25 })],
    })
    const crisisEval = evaluateHomeostaticLogistics(crisisShadowState, {
      currentNode: 'hazard_zone',
      stepIndex: 20,
    })
    expect(crisisEval.decision.mode).toBe('emergency_survival')
    expect(crisisEval.decision.shadowOnly).toBe(true)
    expect(crisisEval.decision.preemptActiveObjective).toBe(false)
  })

  it('r4-p0: enforces unified decision-scoped live risk across mid-recovery resume_frontier, return_to_service, emergency_survival, and survival-safe field conversions', () => {
    // 1) R3 P0-01: At `hub_alpha` != `gate_node` (50/50 HP, historical `hub_alpha -> gate_node` loss = 5),
    // passing a live fatal `proposedAdvance` (`amount: 100`) on `hub_alpha -> gate_node` MUST NOT emit `resume_frontier` with `preemptActiveObjective: false`!
    const midRecoveryState = createHomeostaticLogisticsState({
      mode: 'service_interaction',
      channels: [makeVitalChannel({ current: 50, capacity: 50, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      targetAnchorId: 'anchor_hub_alpha',
      activeBookmark: {
        bookmarkId: 'bm_gate_r4',
        campaignId: 'camp_01',
        timelineEpoch: 0,
        parentGoalId: 'goal-root',
        suspendedObjectiveId: 'obj-push',
        linkedLeadIds: [],
        frontierNodeId: 'gate_node',
        frontierFingerprint: 'gate_node',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'gate_node' }],
        remainingActiveBudget: 14,
        progressEvidenceRefs: [],
        suspendedAtStep: 40,
        reason: 'Resupply',
      },
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'gate_node',
          actionSignature: 'go_north',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'hub_alpha',
          actionSignature: 'go_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'inner_node',
          actionSignature: 'go_east',
          lossAmount: 8,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'inner_node',
          toNode: 'gate_node',
          actionSignature: 'go_west',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
      ],
    })

    const fatalOutboundProposal = {
      optionId: 'live_fatal',
      fromNode: 'hub_alpha',
      toNode: 'gate_node',
      actionSignature: 'go_north',
      contextKey: 'region_default',
      estimatedLossSamples: [[{ channelId: 'unit_alpha:vital_channel', amount: 100 }]],
    }

    const midRes1 = evaluateHomeostaticLogistics(midRecoveryState, {
      currentNode: 'hub_alpha',
      stepIndex: 45,
      proposedAdvance: fatalOutboundProposal,
      nextFrontierPush: {
        optionId: 'push_inner',
        fromNode: 'gate_node',
        toNode: 'inner_node',
        actionSignature: 'go_east',
      },
    })
    expect(midRes1.decision.preemptActiveObjective).toBe(true)
    expect(midRes1.decision.mode).toBe('conserve_and_seek_anchor')

    const midRes2 = evaluateHomeostaticLogistics(midRes1.state, {
      currentNode: 'hub_alpha',
      stepIndex: 46,
      proposedAdvance: fatalOutboundProposal,
      nextFrontierPush: {
        optionId: 'push_inner',
        fromNode: 'gate_node',
        toNode: 'inner_node',
        actionSignature: 'go_east',
      },
    })
    expect(midRes2.decision.preemptActiveObjective).toBe(true)
    expect(midRes2.decision.mode).toBe('conserve_and_seek_anchor')

    // 2) R3 P0-02: Historical `node_a -> node_k` loss is 1, while live `proposedAdvance` on `node_a -> node_k` has deterministic loss 25 at 20/100 HP.
    // Must NEVER re-read historical loss 1 and dispatch `node_a -> node_k` as `return_to_service.plannedRoute` or `emergency_survival.plannedRoute`!
    const liveFatalOverrideState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_k',
          actionSignature: 'march_to_k',
          lossAmount: 1,
        }),
      ],
    })

    const liveOverrideRes = evaluateHomeostaticLogistics(liveFatalOverrideState, {
      currentNode: 'node_a',
      stepIndex: 18,
      proposedAdvance: {
        optionId: 'live_spike',
        fromNode: 'node_a',
        toNode: 'node_k',
        actionSignature: 'march_to_k',
        estimatedLossSamples: [[{ channelId: 'unit_alpha:vital_channel', amount: 25 }]],
      },
    })
    expect(liveOverrideRes.decision.preemptActiveObjective).toBe(true)
    expect(liveOverrideRes.decision.mode).toBe('conserve_and_seek_anchor')
    expect(liveOverrideRes.decision.plannedRoute).toBeUndefined()
    expect(liveOverrideRes.decision.recommendedExplorationEdge).toBeUndefined()

    // 3) R3 P0-03: Emergency field conversion that drains survival channel A (2/100 -> 0) to heal survival channel B (20/100 -> 60) must be rejected!
    const sacrificialEmergencyState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_a:vital', ownerKey: 'unit_a', current: 2, capacity: 100, safetyReserve: 25 }),
        makeVitalChannel({ channelId: 'unit_b:vital', ownerKey: 'unit_b', current: 20, capacity: 100, safetyReserve: 10 }),
      ],
      fieldConversions: [
        {
          conversionId: 'conv_lethal_transfer',
          consumes: [{ channelId: 'unit_a:vital', amount: 2 }],
          produces: [{ channelId: 'unit_b:vital', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
    })

    const sacRes = evaluateHomeostaticLogistics(sacrificialEmergencyState, {
      currentNode: 'zone_1',
      stepIndex: 10,
    })
    expect(sacRes.decision.mode).toBe('emergency_survival')
    expect(sacRes.decision.recommendedFieldConversionId).toBeUndefined()
    expect(sacRes.decision.conservationDirectives).not.toContain('use_field_stock_conversion')
  })

  it('r4-p1: closes defeat unregistered-loss penalty, hybrid service+shop coverage, exact output match, same-channel net gain, explicit retreat fake push, version invalidation, baseline rollback, and decay isolation', () => {
    // 1) R3 P1-02: Defeat sample with only an unregistered item loss OR empty `resourceLossSamples: []` with `outcomeSamples: ['defeat']`
    // MUST still synthesize full survival depletion!
    const defeatEdgeState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 50, capacity: 100 })],
      routeEdges: [
        {
          fromNode: 'n_start',
          toNode: 'n_ambush',
          actionSignature: 'enter_ambush',
          contextKey: 'ctx_1',
          traversalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [[{ channelId: 'unregistered_trinket', amount: 1 }]],
          outcomeSamples: ['defeat'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-d1'],
        },
        {
          fromNode: 'n_start',
          toNode: 'n_empty_losses',
          actionSignature: 'enter_empty_defeat',
          contextKey: 'ctx_2',
          traversalCount: 1,
          durationSamples: [],
          resourceLossSamples: [],
          outcomeSamples: ['defeat'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-d2'],
        },
      ],
    })
    for (const edge of Object.values(defeatEdgeState.routeEdges)) {
      expect(edge.successfulArrivalCount).toBe(0)
      const vitalLoss = edge.resourceLossSamples[0]?.find(x => x.channelId === 'unit_alpha:vital_channel')
      expect(vitalLoss?.amount).toBeGreaterThanOrEqual(100)
    }

    // 2) R3 P1-04 & P1-05:
    // - Hybrid `effect_verified` anchor with direct `verifiedCoveredChannelIds: ['unit_alpha:vital_channel']` PLUS an unaffordable skill catalog conversion STILL covers vital deficit!
    // - Paying 2 tokens for a `+50` conversion when vital only increases `40 -> 41` does NOT falsely match or decrement `usedCount`!
    // - Unmet-precondition free AP conversion cannot hijack turn regen!
    // - Same-channel `3/3 -> spend 1 -> gain 1 -> 3/3` swap has 0 net gain and is rejected!
    const hybridAndSwapState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 40, capacity: 100 }),
        {
          channelId: 'bag:token',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'count',
          estimate: { lower: 2, upper: 2, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-tok'],
          lastObservedAt: 5,
        },
        {
          channelId: 'bag:kit',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'count',
          estimate: { lower: 3, upper: 3, capacity: 3, confidence: 1 },
          refreshScope: 'manual',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-kit'],
          lastObservedAt: 5,
        },
        {
          channelId: 'unit_alpha:skill_x',
          ownerKey: 'unit_alpha',
          role: 'action',
          unitKey: 'uses',
          estimate: { lower: 0, upper: 0, capacity: 5, confidence: 1 },
          refreshScope: 'service',
          depletionEffect: 'action_disabled',
          evidenceRefs: ['obs-sk'],
          lastObservedAt: 5,
        },
      ],
      fieldConversions: [
        {
          conversionId: 'use_kit',
          consumes: [{ channelId: 'bag:kit', amount: 1 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
      anchors: [
        {
          anchorId: 'hybrid_fountain_with_expensive_skill_shop',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'fountain_plaza' },
          interactionKey: 'rest_or_buy',
          preconditions: [],
          verifiedCoveredChannelIds: ['unit_alpha:vital_channel'],
          conversions: [
            {
              conversionId: 'expensive_skill_refill',
              consumes: [{ channelId: 'bag:token', amount: 999 }],
              produces: [{ channelId: 'unit_alpha:skill_x', amount: 5 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 1,
          failedUses: 0,
          lastVerifiedAt: 3,
          evidenceRefs: ['ev-hyb'],
        },
        {
          anchorId: 'dispenser_mismatch_and_precond',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'disp_node' },
          interactionKey: 'dispense',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_2tok_for_50',
              consumes: [{ channelId: 'bag:token', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
            {
              conversionId: 'conv_gated_free_skill',
              consumes: [],
              produces: [{ channelId: 'unit_alpha:skill_x', amount: 3 }],
              requires: [{ kind: 'entity_attr_equals', entityKey: 'badge', attr: 'vip', expected: true }],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 3,
          evidenceRefs: ['ev-disp'],
        },
        {
          anchorId: 'shop_zero_net_swap',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'swap_shop' },
          interactionKey: 'swap',
          preconditions: [],
          conversions: [
            {
              conversionId: 'swap_1_kit_for_1_kit',
              consumes: [
                { channelId: 'bag:kit', amount: 1 },
                { channelId: 'bag:token', amount: 1 },
              ],
              produces: [{ channelId: 'bag:kit', amount: 1 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 3,
          evidenceRefs: ['ev-swap'],
        },
      ],
    })

    expect(
      isAnchorServiceableForDeficit(
        hybridAndSwapState.anchors.hybrid_fountain_with_expensive_skill_shop!,
        hybridAndSwapState,
        ['unit_alpha:vital_channel'],
      ),
    ).toBe(true)
    expect(
      isAnchorServiceableForDeficit(
        hybridAndSwapState.anchors.shop_zero_net_swap!,
        hybridAndSwapState,
        ['unit_alpha:vital_channel'],
      ),
    ).toBe(false)

    // Output mismatch (40 -> 41 instead of +50) and unmet-precondition skill refill (0 -> 3 without predicateCtx)
    const mismatchAfter: Record<string, ResourceChannel> = {
      ...hybridAndSwapState.channels,
      'unit_alpha:vital_channel': makeVitalChannel({ current: 41, capacity: 100 }),
      'bag:token': {
        ...hybridAndSwapState.channels['bag:token']!,
        estimate: { lower: 0, upper: 0, confidence: 1 },
      },
      'unit_alpha:skill_x': {
        ...hybridAndSwapState.channels['unit_alpha:skill_x']!,
        estimate: { lower: 3, upper: 3, capacity: 5, confidence: 1 },
      },
    }
    const mismatchAdj = adjudicateServiceAnchorInteraction(hybridAndSwapState, {
      anchorId: 'dispenser_mismatch_and_precond',
      interactionDispatched: true,
      beforeChannels: hybridAndSwapState.channels,
      afterChannels: mismatchAfter,
      stepIndex: 15,
    })
    expect(mismatchAdj.anchor.verification).not.toBe('effect_verified')
    expect(mismatchAdj.anchor.conversions[0]?.usedCount).toBe(0)
    expect(mismatchAdj.anchor.conversions[1]?.usedCount).toBe(0)

    // 3) R3 P1-07: Previously used `effect_verified` shop that is currently unaffordable is excluded,
    // and duplicate `candidateUnexploredExits` entry cannot mask historical fatal edge loss!
    const effectVerifiedPoorShopState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'bag:coins',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'coins',
          estimate: { lower: 5, upper: 5, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-c'],
          lastObservedAt: 4,
        },
      ],
      anchors: [
        {
          anchorId: 'formerly_used_now_unaffordable_shop',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'dead_end_shop' },
          interactionKey: 'trade',
          preconditions: [],
          verifiedCatalogCoveredChannelIds: ['unit_alpha:vital_channel'],
          conversions: [
            {
              conversionId: 'buy_med',
              consumes: [{ channelId: 'bag:coins', amount: 100 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 80 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 1,
          failedUses: 0,
          lastVerifiedAt: 2,
          evidenceRefs: ['ev-prev'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'fork_node',
          toNode: 'dead_end_shop',
          actionSignature: 'enter_shop',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'dead_end_shop',
          toNode: 'fork_node',
          actionSignature: 'exit_shop',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'fork_node',
          toNode: 'lethal_pit',
          actionSignature: 'step_pit',
          lossAmount: 25,
          contextKey: 'ctx_benign_pool',
        }),
        makeDeterministicEdge({
          fromNode: 'other_1',
          toNode: 'other_2',
          actionSignature: 'other_walk',
          lossAmount: 0,
          contextKey: 'ctx_benign_pool',
        }),
      ],
    })

    const r4p107Res = evaluateHomeostaticLogistics(effectVerifiedPoorShopState, {
      currentNode: 'fork_node',
      stepIndex: 10,
      candidateUnexploredExits: [
        {
          actionSignature: 'step_pit',
          toNode: 'lethal_pit',
          contextKey: 'ctx_benign_pool',
        },
      ],
    })
    expect(r4p107Res.decision.mode).toBe('conserve_and_seek_anchor')
    expect(r4p107Res.decision.recommendedExplorationEdge).toBeUndefined()

    // 4) R3 P1-08: Explicit `nextFrontierPush` pointing back to resupply anchor (`cliff_edge -> hub_alpha`) MUST be rejected!
    const fakeExplicitPushState = createHomeostaticLogisticsState({
      mode: 'service_interaction',
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub_alpha', 'hub_alpha')],
      targetAnchorId: 'anchor_hub_alpha',
      activeBookmark: {
        bookmarkId: 'bm_cliff',
        campaignId: 'camp_01',
        timelineEpoch: 1,
        parentGoalId: 'g1',
        suspendedObjectiveId: 'obj_cliff',
        linkedLeadIds: [],
        frontierNodeId: 'cliff_edge',
        frontierFingerprint: 'fp_cliff',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'cliff_edge' }],
        remainingActiveBudget: 12,
        progressEvidenceRefs: [],
        suspendedAtStep: 10,
        reason: 'Pre-cliff',
      },
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'cliff_edge',
          actionSignature: 'go_north',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'cliff_edge',
          toNode: 'hub_alpha',
          actionSignature: 'go_south',
          lossAmount: 5,
          reverseReachability: 'verified',
        }),
      ],
    })
    const fakePushRes = evaluateHomeostaticLogistics(fakeExplicitPushState, {
      currentNode: 'hub_alpha',
      stepIndex: 14,
      nextFrontierPush: {
        optionId: 'fake_forward',
        fromNode: 'cliff_edge',
        toNode: 'hub_alpha',
        actionSignature: 'go_south',
      },
    })
    expect(fakePushRes.decision.mode).not.toBe('resume_frontier')
    expect(fakePushRes.decision.resumedBookmark).toBeUndefined()

    // 5) R3 P1-09: First-time structural full-capacity infeasibility (`node_a -> fatal_sink` loss 100, while `node_a -> node_k` reaches anchor K)
    // persists exclusion of BOTH `node_a -> fatal_sink` AND `node_a -> node_k`, AND upgrading `routeConditionVersion` invalidates old `activeCycleSignature`!
    const structuralWithRemoteAnchorState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 95, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_k',
          actionSignature: 'retreat_to_k',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'return_to_a',
          lossAmount: 2,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'fatal_sink',
          actionSignature: 'fatal_jump',
          lossAmount: 100,
          reverseReachability: 'blocked',
        }),
      ],
    })

    const firstInfeasible = evaluateHomeostaticLogistics(structuralWithRemoteAnchorState, {
      currentNode: 'node_a',
      stepIndex: 20,
      proposedAdvance: {
        optionId: 'opt_fatal',
        fromNode: 'node_a',
        toNode: 'fatal_sink',
        actionSignature: 'fatal_jump',
      },
    })
    expect(firstInfeasible.decision.logisticsCycleInfeasible).toBe(true)
    expect(firstInfeasible.decision.recommendedExplorationEdge).toBeUndefined()

    // Changing routeConditionVersion invalidates the old bookmark's activeCycleSignature & exclusions!
    const upgradedVersionState = {
      ...firstInfeasible.state,
      routeConditionVersion: 'route-v2-shortcut-unlocked',
      channels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 }),
      },
      routeEdges: {
        ...firstInfeasible.state.routeEdges,
        [makeRouteEdgeKey('node_a', 'safe_bridge', 'node_goal', 'region_default')]: {
          ...makeDeterministicEdge({
            fromNode: 'node_a',
            toNode: 'node_goal',
            actionSignature: 'safe_bridge',
            lossAmount: 5,
          }),
          registrationOrder: 100,
        },
        [makeRouteEdgeKey('node_goal', 'return_bridge', 'node_a', 'region_default')]: {
          ...makeDeterministicEdge({
            fromNode: 'node_goal',
            toNode: 'node_a',
            actionSignature: 'return_bridge',
            lossAmount: 5,
          }),
          registrationOrder: 101,
        },
      },
    }
    const afterRouteUpgrade = evaluateHomeostaticLogistics(upgradedVersionState, {
      currentNode: 'node_k',
      stepIndex: 25,
      nextFrontierPush: {
        optionId: 'opt_bridge',
        fromNode: 'node_a',
        toNode: 'node_goal',
        actionSignature: 'safe_bridge',
      },
    })
    expect(afterRouteUpgrade.decision.logisticsCycleInfeasible).toBeUndefined()
    expect(afterRouteUpgrade.decision.mode).toBe('resume_frontier')

    // 6) R3 P1-10 & P1-11:
    // - Pre-log historical `usedCount = 1` (at step 10, `usageEvents: undefined`) + 1 new use at step 15 -> rollback to step 10 restores `usedCount = 1` (not 0)!
    // - Post-checkpoint newly discovered anchor with partial `usedCount = 1/2` rolls back to `0` on checkpoint restore!
    // - Unrelated service anchor adjudication at step 15 does NOT skip `10 -> 15` hidden channel decay!
    let baseStep10 = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 10,
      channels: [
        { ...makeVitalChannel({ current: 30, capacity: 100 }), lastObservedAt: 10 },
        {
          channelId: 'unit_alpha:hidden_skill',
          ownerKey: 'unit_alpha',
          role: 'action',
          unitKey: 'uses',
          estimate: { lower: 10, upper: 10, capacity: 20, confidence: 1 },
          refreshScope: 'service',
          depletionEffect: 'action_disabled',
          evidenceRefs: ['obs-10'],
          lastObservedAt: 10,
        },
        {
          channelId: 'bag:voucher',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'count',
          estimate: { lower: 2, upper: 2, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-v'],
          lastObservedAt: 10,
        },
      ],
      anchors: [
        {
          anchorId: 'legacy_3use_station',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'st_legacy' },
          interactionKey: 'use_st',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_3use',
              consumes: [{ channelId: 'bag:voucher', amount: 1 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 40 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              usedCount: 1,
            },
          ],
          successfulUses: 1,
          failedUses: 0,
          lastVerifiedAt: 9,
          evidenceRefs: ['ev-leg'],
        },
      ],
    })
    baseStep10 = captureLogisticsCheckpoint(baseStep10, { checkpointId: 'ckpt_base_10', stepIndex: 10 })

    // Interact at step 15 (`usedCount` becomes 2 with `usageEvents: [{ stepIndex: 15 }]`, `state.lastUpdatedAtStep` becomes 15)
    const afterStep15Use = adjudicateServiceAnchorInteraction(baseStep10, {
      anchorId: 'legacy_3use_station',
      interactionDispatched: true,
      beforeChannels: {
        'unit_alpha:vital_channel': baseStep10.channels['unit_alpha:vital_channel']!,
        'bag:voucher': baseStep10.channels['bag:voucher']!,
      },
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 70, capacity: 100 }),
        'bag:voucher': {
          ...baseStep10.channels['bag:voucher']!,
          estimate: { lower: 1, upper: 1, confidence: 1 },
        },
      },
      stepIndex: 15,
    })
    expect(afterStep15Use.anchor.conversions[0]?.usedCount).toBe(2)

    // P1-11: Calling observeAndDecayResourceChannels at step 15 MUST still decay `unit_alpha:hidden_skill` by 5 steps (10 -> 15)!
    const decayedAt15 = observeAndDecayResourceChannels(afterStep15Use.state, {
      stepIndex: 15,
      observations: [{ channelId: 'unit_alpha:vital_channel', value: 70, capacity: 100 }],
    })
    expect(decayedAt15.channels['unit_alpha:hidden_skill']!.estimate!.confidence).toBeLessThan(0.85)
    expect(decayedAt15.channels['unit_alpha:hidden_skill']!.estimate!.lower).toBeLessThan(10)

    // P1-10 A: Snapshot-less rollback to step 10 preserves pre-log baseline `usedCount = 1`!
    const rolledBaseline = reconcileLogisticsTimelineEpoch(afterStep15Use.state, {
      timelineEpoch: 1,
      restoredStep: 10,
    })
    expect(rolledBaseline.anchors.legacy_3use_station?.conversions[0]?.usedCount).toBe(1)

    // P1-10 B: Post-checkpoint newly discovered anchor with partial `usedCount = 1/2` rolls back to `0` on checkpoint restore!
    const stateWithPostCkptPartialAnchor: typeof afterStep15Use.state = {
      ...afterStep15Use.state,
      anchors: {
        ...afterStep15Use.state.anchors,
        newly_found_after_10: {
          anchorId: 'newly_found_after_10',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'new_room_16' },
          interactionKey: 'use_new',
          preconditions: [],
          conversions: [
            {
              conversionId: 'new_2use',
              consumes: [{ channelId: 'bag:voucher', amount: 1 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 1,
              usageEvents: [{ timelineEpoch: 1, stepIndex: 16 }],
              registrationOrder: 0,
            },
          ],
          successfulUses: 1,
          failedUses: 0,
          lastVerifiedAt: 16,
          evidenceRefs: ['ev-16'],
          registrationOrder: 10,
        },
      },
    }
    const restoredWithNewAnchor = reconcileLogisticsTimelineEpoch(stateWithPostCkptPartialAnchor, {
      timelineEpoch: 2,
      checkpointId: 'ckpt_base_10',
    })
    expect(restoredWithNewAnchor.anchors.newly_found_after_10?.conversions[0]?.usedCount).toBe(0)
    expect(restoredWithNewAnchor.anchors.legacy_3use_station?.conversions[0]?.usedCount).toBe(1)
  })

  it('r4-deep: enforces cross-context physical step risk overlay, live proposal precedence over nextFrontierPush at bookmark, untouched 0-balance group conversion safety, and single_use step-5 rollback retention', () => {
    // 1) Cross-context live fatal overlay: historical edge recorded under 'region_default' (loss 1),
    // live proposedAdvance tagged with 'storm_context' (loss 25 at 20 HP) -> physical action 'go_to_k' is blocked everywhere!
    const crossCtxState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_k',
          actionSignature: 'go_to_k',
          lossAmount: 1,
          contextKey: 'region_default',
        }),
      ],
    })
    const crossCtxEval = evaluateHomeostaticLogistics(crossCtxState, {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'live_storm',
        fromNode: 'node_a',
        toNode: 'node_k',
        actionSignature: 'go_to_k',
        contextKey: 'storm_context',
        estimatedLossSamples: [[{ channelId: 'unit_alpha:vital_channel', amount: 25 }]],
      },
    })
    expect(crossCtxEval.decision.preemptActiveObjective).toBe(true)
    expect(crossCtxEval.decision.plannedRoute).toBeUndefined()
    expect(crossCtxEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 2) At `currentNode === bookmark.frontierNodeId` (`cliff_edge`), `proposedAdvance` (`M_rt = 0.05 < H = 0.15`)
    // takes strict precedence over an easier `nextFrontierPush` (`M_rt = 0.40 >= H`), preventing premature hysteresis exit!
    const precedenceState = createHomeostaticLogisticsState({
      mode: 'resume_frontier',
      channels: [makeVitalChannel({ current: 60, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub', 'hub_alpha')],
      activeBookmark: {
        bookmarkId: 'bm_prec',
        campaignId: 'c1',
        timelineEpoch: 0,
        parentGoalId: 'g1',
        suspendedObjectiveId: 'obj1',
        linkedLeadIds: [],
        frontierNodeId: 'cliff_edge',
        frontierFingerprint: 'cliff_edge',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'cliff_edge' }],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 5,
        reason: 'resupply',
      },
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'cliff_edge',
          toNode: 'hub_alpha',
          actionSignature: 'retreat_hub',
          lossAmount: 5,
        }),
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'cliff_edge',
          actionSignature: 'advance_cliff',
          lossAmount: 5,
        }),
        makeDeterministicEdge({
          fromNode: 'cliff_edge',
          toNode: 'easy_room',
          actionSignature: 'step_easy',
          lossAmount: 5,
        }),
        makeDeterministicEdge({
          fromNode: 'easy_room',
          toNode: 'hub_alpha',
          actionSignature: 'easy_retreat',
          lossAmount: 5,
        }),
        makeDeterministicEdge({
          fromNode: 'cliff_edge',
          toNode: 'hard_room',
          actionSignature: 'step_hard',
          lossAmount: 35,
        }),
        makeDeterministicEdge({
          fromNode: 'hard_room',
          toNode: 'hub_alpha',
          actionSignature: 'hard_retreat',
          lossAmount: 10,
        }),
      ],
    })
    const precEval = evaluateHomeostaticLogistics(precedenceState, {
      currentNode: 'cliff_edge',
      stepIndex: 12,
      nextFrontierPush: {
        optionId: 'hint_easy',
        fromNode: 'cliff_edge',
        toNode: 'easy_room',
        actionSignature: 'step_easy',
      },
      proposedAdvance: {
        optionId: 'actual_hard',
        fromNode: 'cliff_edge',
        toNode: 'hard_room',
        actionSignature: 'step_hard',
      },
    })
    expect(precEval.decision.mode).toBe('return_to_service')
    expect(precEval.decision.preemptActiveObjective).toBe(true)
    expect(precEval.state.activeBookmark).toBeDefined()

    // 3) P2-04: Untouched 0/100 downed unit (`unit_beta:vital_channel`) alongside active `12/100` survivor (`unit_alpha:vital_channel`)
    // in a `1-of-2` group does NOT block healing the active survivor with a stock kit!
    const downedPartnerState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({
          channelId: 'unit_alpha:vital_channel',
          ownerKey: 'unit_alpha',
          current: 12,
          capacity: 100,
          safetyReserve: 10,
        }),
        makeVitalChannel({
          channelId: 'unit_beta:vital_channel',
          ownerKey: 'unit_beta',
          current: 0,
          capacity: 100,
          safetyReserve: 10,
        }),
        {
          channelId: 'bag:med_kit',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'count',
          estimate: { lower: 1, upper: 1, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-k'],
          lastObservedAt: 1,
        },
      ],
      capabilityRequirements: [
        {
          groupId: 'active_combatant_1_of_2',
          channelIds: ['unit_alpha:vital_channel', 'unit_beta:vital_channel'],
          minSatisfiedCount: 1,
        },
      ],
      fieldConversions: [
        {
          conversionId: 'use_kit_on_alpha',
          consumes: [{ channelId: 'bag:med_kit', amount: 1 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
    })
    const survivalChannelsInDownedTest = Object.values(downedPartnerState.channels).filter(
      ch => ch.role === 'survival',
    )
    expect(survivalChannelsInDownedTest).toHaveLength(2)
    expect(downedPartnerState.channels['unit_alpha:vital_channel']?.estimate?.lower).toBe(12)
    expect(downedPartnerState.channels['unit_beta:vital_channel']?.estimate?.lower).toBe(0)

    const downedPartnerEval = evaluateHomeostaticLogistics(downedPartnerState, {
      currentNode: 'isolated_zone',
      stepIndex: 8,
    })
    expect(downedPartnerEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(downedPartnerEval.decision.recommendedFieldConversionId).toBe('use_kit_on_alpha')

    // 4) Single-use anchor consumed at step 5 (<= restoredStep 10) stays exhausted even if it carries a repeatable conversion!
    const preConsumedSingleUseState = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 15,
      anchors: [
        {
          anchorId: 'shrine_consumed_at_5',
          verification: 'exhausted',
          availability: 'single_use',
          scope: { sceneKey: 'shrine_5' },
          interactionKey: 'pray',
          preconditions: [],
          conversions: [
            {
              conversionId: 'shrine_blessing',
              consumes: [],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 100 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 1,
          failedUses: 0,
          consumedInTimelineEpoch: 1,
          consumedAtStep: 5,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-5'],
        },
      ],
    })
    const rolledTo10 = reconcileLogisticsTimelineEpoch(preConsumedSingleUseState, {
      timelineEpoch: 1,
      restoredStep: 10,
    })
    expect(rolledTo10.anchors.shrine_consumed_at_5?.verification).toBe('exhausted')
  })

  it('r5-p0: sums duplicate channelIds inside each sample, preserves unmeasured loss on duration-only edges, prevents history double-merging & compression tail dilution, prevents cross-context weakening, and protects survival-only margin against depleted action channels', () => {
    // 1) R4 P0-01 A: Duplicate channelId entries in a single live sample (`26 + 26 = 52 > 50` HP) MUST be summed first!
    const dupSampleMidRecovery = createHomeostaticLogisticsState({
      mode: 'service_interaction',
      channels: [makeVitalChannel({ current: 50, capacity: 50, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub', 'hub_alpha')],
      activeBookmark: {
        bookmarkId: 'bm_dup',
        campaignId: 'c1',
        timelineEpoch: 0,
        parentGoalId: 'g1',
        suspendedObjectiveId: 'obj_dup',
        linkedLeadIds: [],
        frontierNodeId: 'gate_node',
        frontierFingerprint: 'gate_node',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'gate_node' }],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 5,
        reason: 'resupply',
      },
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'gate_node',
          actionSignature: 'go_north',
          lossAmount: 1,
          contextKey: 'region_default',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'hub_alpha',
          actionSignature: 'go_south',
          lossAmount: 1,
          contextKey: 'region_default',
        }),
        makeDeterministicEdge({
          fromNode: 'gate_node',
          toNode: 'deep_node',
          actionSignature: 'push_deep',
          lossAmount: 1,
          contextKey: 'region_default',
        }),
        makeDeterministicEdge({
          fromNode: 'deep_node',
          toNode: 'gate_node',
          actionSignature: 'ret_gate',
          lossAmount: 1,
          contextKey: 'region_default',
        }),
      ],
    })
    const dupEval = evaluateHomeostaticLogistics(dupSampleMidRecovery, {
      currentNode: 'hub_alpha',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'dup_loss_26_plus_26',
        fromNode: 'hub_alpha',
        toNode: 'gate_node',
        actionSignature: 'go_north',
        contextKey: 'region_default',
        estimatedLossSamples: [[
          { channelId: 'unit_alpha:vital_channel', amount: 26 },
          { channelId: 'unit_alpha:vital_channel', amount: 26 },
        ]],
      },
    })
    expect(dupEval.decision.mode).not.toBe('resume_frontier')
    expect(dupEval.decision.preemptActiveObjective).toBe(true)
    expect(dupEval.decision.plannedRoute).toBeUndefined()

    // 2) R4 P0-01 B: `durationSamples: [1], resourceLossSamples: [], outcomeSamples: []` MUST preserve unknown-loss semantics!
    const durationOnlyPortalState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_node_a', 'node_a')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_mid',
          toNode: 'node_a',
          actionSignature: 'retreat_to_a',
          lossAmount: 2,
          contextKey: 'ctx_safe',
        }),
        makeDeterministicEdge({
          fromNode: 'node_mid',
          toNode: 'node_unknown_ret',
          actionSignature: 'enter_unmeasured',
          lossAmount: 2,
          contextKey: 'ctx_safe',
        }),
        {
          fromNode: 'node_unknown_ret',
          toNode: 'node_a',
          actionSignature: 'duration_only_portal',
          contextKey: 'ctx_unmeasured_portal',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: [],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-dur-only'],
        },
      ],
    })
    expect(() =>
      v.parse(
        RouteEdgeEvidenceSchema,
        durationOnlyPortalState.routeEdges[
          makeRouteEdgeKey('node_unknown_ret', 'duration_only_portal', 'node_a', 'ctx_unmeasured_portal')
        ],
      ),
    ).not.toThrow()
    const durOnlyEval = evaluateHomeostaticLogistics(durationOnlyPortalState, {
      currentNode: 'node_mid',
      stepIndex: 12,
      proposedAdvance: {
        optionId: 'opt_dur_only',
        fromNode: 'node_mid',
        toNode: 'node_unknown_ret',
        actionSignature: 'enter_unmeasured',
        contextKey: 'ctx_safe',
      },
    })
    expect(durOnlyEval.decision.safetyMargin).toBe('unknown')
    expect(durOnlyEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(durOnlyEval.decision.preemptActiveObjective).toBe(true)

    // 3) R4 P0-02 A: Canonical 4-tuple deduplication & upper-tail-preserving compression:
    // Balance 20, historical `[1, 1, 1]`, live `[1, 1, 1, 1, 25]` at alpha = 0.2 (20% fatal tail) -> NEVER dispatched as plannedRoute!
    const tailBoundaryState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_k',
          actionSignature: 'go_to_k',
          contextKey: 'region_default',
          traversalCount: 3,
          successfulArrivalCount: 3,
          durationSamples: [1, 1, 1],
          resourceLossSamples: [
            [{ channelId: 'unit_alpha:vital_channel', amount: 1 }],
            [{ channelId: 'unit_alpha:vital_channel', amount: 1 }],
            [{ channelId: 'unit_alpha:vital_channel', amount: 1 }],
          ],
          outcomeSamples: ['encounter', 'encounter', 'encounter'],
          reverseReachability: 'verified',
          prerequisites: [],
          evidenceRefs: ['ev-3x1'],
        },
      ],
    })
    const tailBoundaryEval = evaluateHomeostaticLogistics(tailBoundaryState, {
      currentNode: 'node_a',
      stepIndex: 15,
      proposedAdvance: {
        optionId: 'tail_20pct_fatal',
        fromNode: 'node_a',
        toNode: 'node_k',
        actionSignature: 'go_to_k',
        contextKey: 'region_default',
        estimatedLossSamples: [
          [{ channelId: 'unit_alpha:vital_channel', amount: 1 }],
          [{ channelId: 'unit_alpha:vital_channel', amount: 1 }],
          [{ channelId: 'unit_alpha:vital_channel', amount: 1 }],
          [{ channelId: 'unit_alpha:vital_channel', amount: 1 }],
          [{ channelId: 'unit_alpha:vital_channel', amount: 25 }],
        ],
      },
    })
    expect(tailBoundaryEval.decision.preemptActiveObjective).toBe(true)
    expect(tailBoundaryEval.decision.plannedRoute).toBeUndefined()
    expect(tailBoundaryEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 4) R4 P0-02 B: Emergency survival (`2/100`, reserve `25`) where `A -> K @old` has fatal loss `10`,
    // `proposedAdvance = A -> K @new` has no live samples, and `X -> Y @new` has loss `1` -> `@new` NEVER weakens `A -> K @old`!
    const crossCtxNoWeakenState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 2, capacity: 100, safetyReserve: 25 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_k',
          actionSignature: 'go_to_k',
          lossAmount: 10,
          contextKey: 'ctx_old',
        }),
        makeDeterministicEdge({
          fromNode: 'node_x',
          toNode: 'node_y',
          actionSignature: 'walk_xy',
          lossAmount: 1,
          contextKey: 'ctx_new',
        }),
      ],
    })
    const emergencyNoWeaken = evaluateHomeostaticLogistics(crossCtxNoWeakenState, {
      currentNode: 'node_a',
      stepIndex: 16,
      proposedAdvance: {
        optionId: 'prop_new_ctx',
        fromNode: 'node_a',
        toNode: 'node_k',
        actionSignature: 'go_to_k',
        contextKey: 'ctx_new',
      },
    })
    expect(emergencyNoWeaken.decision.mode).toBe('emergency_survival')
    expect(emergencyNoWeaken.decision.plannedRoute).toBeUndefined()

    // 5) R4 P0-03: Depleted critical action channel `C = 0/100` MUST NOT mask survival margin degradation (`A: 30 -> 11`, `B: 25 -> 65`)!
    const actionMaskedSurvivalDegradeState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({
          channelId: 'unit_a:vital',
          ownerKey: 'unit_a',
          current: 30,
          capacity: 100,
          safetyReserve: 10,
        }),
        makeVitalChannel({
          channelId: 'unit_b:vital',
          ownerKey: 'unit_b',
          current: 25,
          capacity: 100,
          safetyReserve: 10,
        }),
        {
          channelId: 'unit_a:critical_action',
          ownerKey: 'unit_a',
          role: 'action',
          unitKey: 'charges',
          estimate: { lower: 0, upper: 0, capacity: 100, confidence: 1 },
          refreshScope: 'service',
          depletionEffect: 'action_disabled',
          safetyReserve: 0,
          evidenceRefs: ['obs-act-0'],
          lastObservedAt: 5,
        },
      ],
      fieldConversions: [
        {
          conversionId: 'degrade_surv_a_30_to_11',
          consumes: [{ channelId: 'unit_a:vital', amount: 19 }],
          produces: [{ channelId: 'unit_b:vital', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
    })
    const maskedEval = evaluateHomeostaticLogistics(actionMaskedSurvivalDegradeState, {
      currentNode: 'isolated_field',
      stepIndex: 18,
    })
    expect(maskedEval.decision.recommendedFieldConversionId).toBeUndefined()
  })

  it('r5-p1: enforces tight post-interval & anchor-precondition trade attribution, excludes unexplored dead-end unaffordable shops, reconstructs K<->M<->F corridor at F, flags first-time full-cap round-trip infeasibility immediately, and keeps repeat checkpoint restores idempotent', () => {
    // 1) R4 P1-04: Wide post-interval `40 -> [41, 90]` must NOT deduct `+50` limited conversion;
    // unmet `anchor.preconditions` must NOT deduct; same-channel input+output (`2 - 1 + 4 -> 5`) IS attributed!
    const p104State = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 40, capacity: 100 }),
        {
          channelId: 'bag:token',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 2, upper: 2, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-t'],
          lastObservedAt: 1,
        },
        {
          channelId: 'bag:charge_cell',
          ownerKey: 'bag',
          role: 'action',
          unitKey: 'cells',
          estimate: { lower: 2, upper: 2, capacity: 5, confidence: 1 },
          refreshScope: 'service',
          depletionEffect: 'action_disabled',
          evidenceRefs: ['obs-cell'],
          lastObservedAt: 1,
        },
      ],
      anchors: [
        {
          anchorId: 'wide_obs_vendor',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'v_room' },
          interactionKey: 'buy',
          preconditions: [],
          conversions: [
            {
              conversionId: 'heal_50_lim',
              consumes: [{ channelId: 'bag:token', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-v'],
        },
        {
          anchorId: 'gated_anchor_precond',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'g_room' },
          interactionKey: 'buy_gated',
          preconditions: [{ kind: 'entity_attr_equals', entityKey: 'gate', attr: 'unlocked', expected: true }],
          conversions: [
            {
              conversionId: 'gated_heal_50',
              consumes: [{ channelId: 'bag:token', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-g'],
        },
        {
          anchorId: 'recharger_same_ch',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'r_room' },
          interactionKey: 'recharge_swap',
          preconditions: [],
          conversions: [
            {
              conversionId: 'swap_1_cell_for_4_cells',
              consumes: [
                { channelId: 'bag:charge_cell', amount: 1 },
                { channelId: 'bag:token', amount: 2 },
              ],
              produces: [{ channelId: 'bag:charge_cell', amount: 4 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-r'],
        },
      ],
    })

    const wideAfter: Record<string, ResourceChannel> = {
      ...p104State.channels,
      'unit_alpha:vital_channel': {
        ...p104State.channels['unit_alpha:vital_channel']!,
        estimate: { lower: 41, upper: 90, capacity: 100, confidence: 0.6 },
      },
      'bag:token': {
        ...p104State.channels['bag:token']!,
        estimate: { lower: 0, upper: 0, confidence: 1 },
      },
    }
    const wideAdj = adjudicateServiceAnchorInteraction(p104State, {
      anchorId: 'wide_obs_vendor',
      interactionDispatched: true,
      beforeChannels: p104State.channels,
      afterChannels: wideAfter,
      stepIndex: 5,
    })
    expect(wideAdj.anchor.conversions[0]?.usedCount).toBe(0)

    const exact90After: Record<string, ResourceChannel> = {
      ...p104State.channels,
      'unit_alpha:vital_channel': makeVitalChannel({ current: 90, capacity: 100 }),
      'bag:token': {
        ...p104State.channels['bag:token']!,
        estimate: { lower: 0, upper: 0, confidence: 1 },
      },
    }
    const unmetAnchorPrecondAdj = adjudicateServiceAnchorInteraction(p104State, {
      anchorId: 'gated_anchor_precond',
      interactionDispatched: true,
      beforeChannels: p104State.channels,
      afterChannels: exact90After,
      stepIndex: 6,
    })
    expect(unmetAnchorPrecondAdj.anchor.conversions[0]?.usedCount).toBe(0)

    const sameChAfter: Record<string, ResourceChannel> = {
      ...p104State.channels,
      'bag:charge_cell': {
        ...p104State.channels['bag:charge_cell']!,
        estimate: { lower: 5, upper: 5, capacity: 5, confidence: 1 },
      },
      'bag:token': {
        ...p104State.channels['bag:token']!,
        estimate: { lower: 0, upper: 0, confidence: 1 },
      },
    }
    const sameChAdj = adjudicateServiceAnchorInteraction(p104State, {
      anchorId: 'recharger_same_ch',
      interactionDispatched: true,
      beforeChannels: p104State.channels,
      afterChannels: sameChAfter,
      stepIndex: 7,
    })
    expect(sameChAdj.anchor.verification).toBe('effect_verified')
    expect(sameChAdj.anchor.conversions[0]?.usedCount).toBe(1)

    // 2) R4 P1-07: Unexplored incoming candidate exit pointing into a known unaffordable dead-end shop is excluded!
    const unexploredDeadEndShopState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'bag:coins',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'coins',
          estimate: { lower: 0, upper: 0, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-0'],
          lastObservedAt: 1,
        },
      ],
      anchors: [
        {
          anchorId: 'unaffordable_dead_shop',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'dead_shop_node' },
          interactionKey: 'trade',
          preconditions: [],
          conversions: [
            {
              conversionId: 'expensive_heal',
              consumes: [{ channelId: 'bag:coins', amount: 50 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 80 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-shop'],
        },
      ],
    })
    const deadShopUnexploredEval = evaluateHomeostaticLogistics(unexploredDeadEndShopState, {
      currentNode: 'fork_start',
      stepIndex: 9,
      candidateUnexploredExits: [
        {
          actionSignature: 'unexplored_door_into_known_dead_shop',
          toNode: 'dead_shop_node',
        },
      ],
    })
    expect(deadShopUnexploredEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(deadShopUnexploredEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 3) R4 P1-08: `K <-> M <-> F` when `currentNode === F` MUST reject explicit `nextFrontierPush = F -> M`!
    const kmfCorridorState = createHomeostaticLogisticsState({
      mode: 'resume_frontier',
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      activeBookmark: {
        bookmarkId: 'bm_f',
        campaignId: 'c1',
        timelineEpoch: 0,
        parentGoalId: 'g1',
        suspendedObjectiveId: 'obj_f',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'node_f' }],
        remainingActiveBudget: 12,
        progressEvidenceRefs: [],
        suspendedAtStep: 4,
        reason: 'resupply',
      },
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_m',
          actionSignature: 'k_to_m',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_k',
          actionSignature: 'm_to_k',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_f',
          actionSignature: 'm_to_f',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_m',
          actionSignature: 'f_to_m',
          lossAmount: 2,
        }),
      ],
    })
    const kmfAtFEval = evaluateHomeostaticLogistics(kmfCorridorState, {
      currentNode: 'node_f',
      stepIndex: 11,
      nextFrontierPush: {
        optionId: 'fake_push_into_corridor_m',
        fromNode: 'node_f',
        toNode: 'node_m',
        actionSignature: 'f_to_m',
      },
    })
    expect(kmfAtFEval.decision.resumedBookmark).toBeUndefined()
    expect(kmfAtFEval.decision.mode).not.toBe('normal')

    // 4) R4 P1-09: First-time normal preemption with full-capacity round-trip structurally infeasible (`100/100`, `A -> B` 60, `B -> A` 45, `A <-> K` 2)
    // immediately marks `markedInfeasible: true`, flags `logisticsCycleInfeasible: true`, and excludes BOTH `A -> B` and `A -> K`!
    const firstTimeRoundTripInfeasibleState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'push_b',
          lossAmount: 60,
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_a',
          actionSignature: 'ret_a',
          lossAmount: 45,
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_k',
          actionSignature: 'go_k',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'back_a',
          lossAmount: 2,
        }),
      ],
    })
    const firstTimeRtEval = evaluateHomeostaticLogistics(firstTimeRoundTripInfeasibleState, {
      currentNode: 'node_a',
      stepIndex: 14,
      proposedAdvance: {
        optionId: 'push_60_45',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'push_b',
      },
    })
    expect(firstTimeRtEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(firstTimeRtEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(firstTimeRtEval.decision.recommendedExplorationEdge).toBeUndefined()
    const recordedSig = firstTimeRtEval.decision.cycleSignature!
    expect(firstTimeRtEval.state.cycleHistory[recordedSig]?.markedInfeasible).toBe(true)
    expect(firstTimeRtEval.state.cycleHistory[recordedSig]?.excludedStepKeys).toContain(
      makeStepTripletKey('node_a', 'push_b', 'node_b'),
    )
    expect(firstTimeRtEval.state.cycleHistory[recordedSig]?.excludedStepKeys).toContain(
      makeStepTripletKey('node_a', 'go_k', 'node_k'),
    )

    // 5) R4 P1-10: Repeated restore of the SAME checkpoint on a post-snapshot anchor with `usedCount = 2` and `usageEvents = [{ stepIndex: 16 }]`
    // is strictly idempotent (`2 -> 1 -> 1`, never `2 -> 1 -> 0`)!
    let snapBase10 = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 10,
      channels: [makeVitalChannel({ current: 80, capacity: 100 })],
    })
    snapBase10 = captureLogisticsCheckpoint(snapBase10, { checkpointId: 'ckpt_idem_10', stepIndex: 10 })
    const withPostSnapBaselineAnchor: typeof snapBase10 = {
      ...snapBase10,
      lastUpdatedAtStep: 16,
      anchors: {
        post_snap_baseline_anchor: {
          anchorId: 'post_snap_baseline_anchor',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'room_16' },
          interactionKey: 'dispense',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_base1_plus_ev16',
              consumes: [],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              usedCount: 2,
              usageEvents: [{ timelineEpoch: 1, stepIndex: 16 }],
            },
          ],
          successfulUses: 2,
          failedUses: 0,
          lastVerifiedAt: 16,
          evidenceRefs: ['ev-16'],
        },
      },
    }
    const firstRestore = reconcileLogisticsTimelineEpoch(withPostSnapBaselineAnchor, {
      timelineEpoch: 2,
      checkpointId: 'ckpt_idem_10',
    })
    expect(firstRestore.anchors.post_snap_baseline_anchor?.conversions[0]?.usedCount).toBe(1)

    const secondRestore = reconcileLogisticsTimelineEpoch(firstRestore, {
      timelineEpoch: 3,
      checkpointId: 'ckpt_idem_10',
    })
    expect(secondRestore.anchors.post_snap_baseline_anchor?.conversions[0]?.usedCount).toBe(1)
  })

  it('r6-p0: isolates unmeasured edges from pooledByContext 0-loss certification, enforces physical-triple cross-context fatal veto on explicit contextKey, preserves exact multi-channel route fatal tails without pre-compression dilution, and protects observed members of unconfirmed pure-survival groups', () => {
    // 1) R5 P0-01: Unmeasured edge `node_unknown_ret -> node_a` in `ctx_unmeasured_portal` WITH an unrelated `X -> Y` 0-loss edge
    // in `ctx_unmeasured_portal` MUST still evaluate as `safetyMargin: "unknown"` (`conserve_and_seek_anchor`), NEVER `normal`!
    const pooledZeroPortalState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_node_a', 'node_a')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_mid',
          toNode: 'node_a',
          actionSignature: 'retreat_to_a',
          lossAmount: 2,
          contextKey: 'ctx_safe',
        }),
        makeDeterministicEdge({
          fromNode: 'node_mid',
          toNode: 'node_unknown_ret',
          actionSignature: 'enter_unmeasured',
          lossAmount: 2,
          contextKey: 'ctx_safe',
        }),
        {
          fromNode: 'node_unknown_ret',
          toNode: 'node_a',
          actionSignature: 'duration_only_portal',
          contextKey: 'ctx_unmeasured_portal',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: [],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-dur-only'],
        },
        makeDeterministicEdge({
          fromNode: 'unrelated_x',
          toNode: 'unrelated_y',
          actionSignature: 'zero_loss_walk',
          lossAmount: 0,
          contextKey: 'ctx_unmeasured_portal',
        }),
      ],
    })
    const pooledZeroEval = evaluateHomeostaticLogistics(pooledZeroPortalState, {
      currentNode: 'node_mid',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'opt_portal',
        fromNode: 'node_mid',
        toNode: 'node_unknown_ret',
        actionSignature: 'enter_unmeasured',
        contextKey: 'ctx_safe',
      },
    })
    expect(pooledZeroEval.decision.safetyMargin).toBe('unknown')
    expect(pooledZeroEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(pooledZeroEval.decision.preemptActiveObjective).toBe(true)

    // 2) R5 P0-02 A: `20/100` HP (reserve 10), `K` is serviceable anchor, historical `A -> K @old` has fatal loss 25,
    // live `proposedAdvance = A -> K @new` has explicit `contextKey: "ctx_new"` and loss 1 -> MUST be vetoed (`mode !== "normal"`)!
    const explicitNewCtxAgainstFatalOldState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_k',
          actionSignature: 'go_to_k',
          lossAmount: 25,
          contextKey: 'ctx_old',
        }),
      ],
    })
    const explicitNewCtxEval = evaluateHomeostaticLogistics(explicitNewCtxAgainstFatalOldState, {
      currentNode: 'node_a',
      stepIndex: 11,
      proposedAdvance: {
        optionId: 'advance_new_ctx',
        fromNode: 'node_a',
        toNode: 'node_k',
        actionSignature: 'go_to_k',
        contextKey: 'ctx_new',
        estimatedLossSamples: [[{ channelId: 'unit_alpha:vital_channel', amount: 1 }]],
      },
    })
    expect(explicitNewCtxEval.decision.mode).not.toBe('normal')
    expect(explicitNewCtxEval.decision.preemptActiveObjective).toBe(true)
    expect(explicitNewCtxEval.decision.plannedRoute).toBeUndefined()

    // 3) R5 P0-02 B: Two survival channels `X = 20/20`, `Y = 20/20` (reserves 2):
    // `A -> B` historical 4x zero-loss, live `2x (X -10)` + `8x (Y -11)` (40 scenarios: 8/40 = 20% `X -10`),
    // followed by `B -> K` deterministic `X -10` -> 20% fatal on `X` MUST NOT be diluted to 6/32 = 18.75%!
    const twoChannelRouteDilutionState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({
          channelId: 'surv_x',
          ownerKey: 'unit_x',
          current: 20,
          capacity: 20,
          safetyReserve: 2,
        }),
        makeVitalChannel({
          channelId: 'surv_y',
          ownerKey: 'unit_y',
          current: 20,
          capacity: 20,
          safetyReserve: 2,
        }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['surv_x', 'surv_y']),
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'go_b',
          contextKey: 'ctx_ab',
          traversalCount: 4,
          successfulArrivalCount: 4,
          durationSamples: [1, 1, 1, 1],
          resourceLossSamples: [[], [], [], []],
          outcomeSamples: ['clean', 'clean', 'clean', 'clean'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-ab-0'],
        },
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_k',
          actionSignature: 'go_k',
          vitalChannelId: 'surv_x',
          lossAmount: 10,
          contextKey: 'ctx_bk',
        }),
      ],
    })
    const liveTwoChSamples = [
      [{ channelId: 'surv_x', amount: 10 }],
      [{ channelId: 'surv_x', amount: 10 }],
      ...Array.from({ length: 8 }, () => [{ channelId: 'surv_y', amount: 11 }]),
    ]
    const twoChEval = evaluateHomeostaticLogistics(twoChannelRouteDilutionState, {
      currentNode: 'node_a',
      stepIndex: 12,
      proposedAdvance: {
        optionId: 'push_ab_40_scenarios',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'go_b',
        contextKey: 'ctx_ab',
        estimatedLossSamples: liveTwoChSamples,
      },
    })
    expect(twoChEval.decision.mode).not.toBe('normal')
    expect(twoChEval.decision.preemptActiveObjective).toBe(true)

    // 4) R5 P0-03: Unconfirmed `2-of-2` pure survival group `['unit_a:vital', 'unit_d:vital']` (where `D` lacks estimate)
    // MUST still protect `unit_a:vital` individually (`30 -> 11` rejected even when `action C = 0`)!
    const unconfirmedSurvivalGroupDegradeState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({
          channelId: 'unit_a:vital',
          ownerKey: 'unit_a',
          current: 30,
          capacity: 100,
          safetyReserve: 10,
        }),
        makeVitalChannel({
          channelId: 'unit_b:vital',
          ownerKey: 'unit_b',
          current: 25,
          capacity: 100,
          safetyReserve: 10,
        }),
        makeVitalChannel({
          channelId: 'unit_d:vital',
          ownerKey: 'unit_d',
          capacity: 100,
          safetyReserve: 10,
        }),
        {
          channelId: 'unit_a:critical_action',
          ownerKey: 'unit_a',
          role: 'action',
          unitKey: 'charges',
          estimate: { lower: 0, upper: 0, capacity: 100, confidence: 1 },
          refreshScope: 'service',
          depletionEffect: 'action_disabled',
          safetyReserve: 0,
          evidenceRefs: ['obs-act-0'],
          lastObservedAt: 5,
        },
      ],
      capabilityRequirements: [
        {
          groupId: 'required_pair',
          channelIds: ['unit_a:vital', 'unit_d:vital'],
          minSatisfiedCount: 2,
        },
      ],
      fieldConversions: [
        {
          conversionId: 'degrade_a_under_unconfirmed_group',
          consumes: [{ channelId: 'unit_a:vital', amount: 19 }],
          produces: [{ channelId: 'unit_b:vital', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
    })
    const unconfirmedGroupEval = evaluateHomeostaticLogistics(unconfirmedSurvivalGroupDegradeState, {
      currentNode: 'field_x',
      stepIndex: 15,
    })
    expect(unconfirmedGroupEval.decision.recommendedFieldConversionId).toBeUndefined()
  })

  it('r6-p1-and-i2: penalizes terminal_risk action defeats, rejects wide pre-interval [2,10]->[2,8] attribution, rejects unverified/self-loop dead-shop transit, reconstructs cap-free corridor & excludes backtrack exploration, enforces H on first preemption, preserves post-snapshot new conversion baseline, and satisfies strict sigma-bijection equivariance', () => {
    // 1) R5 P1-02: `{ role: 'action', depletionEffect: 'terminal_risk', refreshScope: 'persistent' }` receives terminal defeat penalty!
    const terminalActionOnlyState = createHomeostaticLogisticsState({
      channels: [
        {
          channelId: 'core:command_seal',
          ownerKey: 'core',
          role: 'action',
          unitKey: 'seals',
          estimate: { lower: 20, upper: 20, capacity: 50, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'terminal_risk',
          safetyReserve: 5,
          evidenceRefs: ['obs-seal'],
          lastObservedAt: 1,
        },
      ],
      routeEdges: [
        {
          fromNode: 'room_1',
          toNode: 'room_2',
          actionSignature: 'step_trap',
          contextKey: 'default',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [[]],
          outcomeSamples: ['defeat'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-defeat'],
        },
      ],
    })
    const trapEdge = terminalActionOnlyState.routeEdges[
      makeRouteEdgeKey('room_1', 'step_trap', 'room_2', 'default')
    ]!
    expect(trapEdge.resourceLossSamples[0]).toEqual([
      { channelId: 'core:command_seal', amount: 50 },
    ])

    // 2) R5 P1-04: Wide pre-interval `token: [2, 10] -> [2, 8]` (cost 2) + `vital: 40 -> 90` (+50) MUST NOT deduct `usedCount`!
    const widePreIntervalState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 40, capacity: 100 }),
        {
          channelId: 'bag:token',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 2, upper: 10, confidence: 0.7 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-wide-pre'],
          lastObservedAt: 1,
        },
      ],
      anchors: [
        {
          anchorId: 'vendor_wide_pre',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'v_node' },
          interactionKey: 'buy',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_2tok_50hp',
              consumes: [{ channelId: 'bag:token', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-v'],
        },
      ],
    })
    const widePreAdj = adjudicateServiceAnchorInteraction(widePreIntervalState, {
      anchorId: 'vendor_wide_pre',
      interactionDispatched: true,
      beforeChannels: widePreIntervalState.channels,
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 90, capacity: 100 }),
        'bag:token': {
          ...widePreIntervalState.channels['bag:token']!,
          estimate: { lower: 2, upper: 8, confidence: 0.7 },
        },
      },
      stepIndex: 5,
    })
    expect(widePreAdj.anchor.conversions[0]?.usedCount).toBe(0)

    // 3) R5 P1-07: Known unaffordable shop with defeat-only outgoing edge (`successfulArrivalCount = 0`), self-loop, and pending conditional exit is STILL excluded!
    const deadShopWithBogusExitsState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'bag:coins',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'coins',
          estimate: { lower: 0, upper: 0, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['obs-0'],
          lastObservedAt: 1,
        },
      ],
      anchors: [
        {
          anchorId: 'dead_shop',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'dead_shop_node' },
          interactionKey: 'trade',
          preconditions: [],
          conversions: [
            {
              conversionId: 'expensive_heal',
              consumes: [{ channelId: 'bag:coins', amount: 50 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 80 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-s'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'fork_node',
          toNode: 'dead_shop_node',
          actionSignature: 'enter_shop',
          lossAmount: 1,
        }),
        {
          fromNode: 'dead_shop_node',
          toNode: 'beyond_node',
          actionSignature: 'defeat_only_door',
          contextKey: 'default',
          traversalCount: 2,
          successfulArrivalCount: 0,
          durationSamples: [1, 1],
          resourceLossSamples: [[], []],
          outcomeSamples: ['defeat', 'defeat'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-def'],
        },
        makeDeterministicEdge({
          fromNode: 'dead_shop_node',
          toNode: 'dead_shop_node',
          actionSignature: 'self_loop_browse',
          lossAmount: 0,
        }),
        {
          fromNode: 'dead_shop_node',
          toNode: 'locked_beyond',
          actionSignature: 'locked_door',
          contextKey: 'default',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [[]],
          outcomeSamples: ['clean'],
          reverseReachability: 'unknown',
          prerequisites: [{ kind: 'entity_attr_equals', entityKey: 'door', attr: 'open', expected: true }],
          evidenceRefs: ['ev-lock'],
        },
      ],
    })
    const deadShopBogusEval = evaluateHomeostaticLogistics(deadShopWithBogusExitsState, {
      currentNode: 'fork_node',
      stepIndex: 8,
    })
    expect(deadShopBogusEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 4) R5 P1-08: `K <-> M <-> F` PLUS 6 cheaper direct `K -> F` edges at `currentNode === F` with `nextFrontierPush = F -> M`
    // MUST still detect `M` in corridor, reject `F -> M`, AND NOT return `F -> M` as `recommendedExplorationEdge`!
    const kmfManyShortcutsState = createHomeostaticLogisticsState({
      mode: 'resume_frontier',
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      activeBookmark: {
        bookmarkId: 'bm_f6',
        campaignId: 'c1',
        timelineEpoch: 0,
        parentGoalId: 'g1',
        suspendedObjectiveId: 'obj_f6',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'node_f' }],
        remainingActiveBudget: 12,
        progressEvidenceRefs: [],
        suspendedAtStep: 4,
        reason: 'resupply',
      },
      routeEdges: [
        ...Array.from({ length: 6 }, (_, idx) =>
          makeDeterministicEdge({
            fromNode: 'node_k',
            toNode: 'node_f',
            actionSignature: `direct_shortcut_${idx}`,
            lossAmount: 0,
          })),
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_m',
          actionSignature: 'k_to_m',
          lossAmount: 5,
        }),
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_f',
          actionSignature: 'm_to_f',
          lossAmount: 5,
        }),
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_m',
          actionSignature: 'f_to_m',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_k',
          actionSignature: 'm_to_k',
          lossAmount: 2,
        }),
      ],
    })
    const kmfManyEval = evaluateHomeostaticLogistics(kmfManyShortcutsState, {
      currentNode: 'node_f',
      stepIndex: 11,
      nextFrontierPush: {
        optionId: 'fake_f_to_m',
        fromNode: 'node_f',
        toNode: 'node_m',
        actionSignature: 'f_to_m',
      },
    })
    expect(kmfManyEval.decision.resumedBookmark).toBeUndefined()
    expect(kmfManyEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 5) R5 P1-09: `30/50` HP (reserve 5, H = 0.15) facing `12 + 6 + 11 + 11 = 40` (`fullCapRt = 0.10 < H = 0.15`)
    // immediately flags `logisticsCycleInfeasible: true` on the VERY FIRST preemption instead of futile `return_to_service`!
    const subHFullCapState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 30, capacity: 50, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub', 'hub_alpha')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'hub_alpha',
          toNode: 'ridge_top',
          actionSignature: 'move_north',
          lossAmount: 12,
        }),
        makeDeterministicEdge({
          fromNode: 'ridge_top',
          toNode: 'hub_alpha',
          actionSignature: 'move_south',
          lossAmount: 12,
        }),
        makeDeterministicEdge({
          fromNode: 'ridge_top',
          toNode: 'canyon_floor',
          actionSignature: 'drop_cliff',
          lossAmount: 6,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'canyon_floor',
          toNode: 'cavern_pass',
          actionSignature: 'move_east',
          lossAmount: 11,
        }),
        makeDeterministicEdge({
          fromNode: 'cavern_pass',
          toNode: 'hub_alpha',
          actionSignature: 'move_west',
          lossAmount: 11,
        }),
      ],
    })
    const subHFirstEval = evaluateHomeostaticLogistics(subHFullCapState, {
      currentNode: 'ridge_top',
      stepIndex: 15,
      proposedAdvance: {
        optionId: 'drop_010_lt_h',
        fromNode: 'ridge_top',
        toNode: 'canyon_floor',
        actionSignature: 'drop_cliff',
      },
    })
    expect(subHFirstEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(subHFirstEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(subHFirstEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 6) R5 P1-10: Snapshotted anchor gaining a NEW conversion *after* snapshot (`usedCount = 2`, `usageEvents = [{ stepIndex: 16 }]`)
    // preserves `2 -> 1 -> 1` across repeated restores; and epoch-only switch without `usageEvents` preserves `baselineUsedCount = 1`!
    let existingAnchorSnap10 = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 10,
      channels: [makeVitalChannel({ current: 80, capacity: 100 })],
      anchors: [
        {
          anchorId: 'existing_vendor',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'v_hub' },
          interactionKey: 'trade',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_in_snap',
              consumes: [],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 20 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              usedCount: 1,
            },
          ],
          successfulUses: 1,
          failedUses: 0,
          lastVerifiedAt: 9,
          evidenceRefs: ['ev-9'],
        },
      ],
    })
    const epochOnlyRolled = reconcileLogisticsTimelineEpoch(existingAnchorSnap10, 2)
    expect(epochOnlyRolled.anchors.existing_vendor?.conversions[0]?.usedCount).toBe(1)

    existingAnchorSnap10 = captureLogisticsCheckpoint(existingAnchorSnap10, {
      checkpointId: 'ckpt_existing_10',
      stepIndex: 10,
    })
    const withNewConvOnExistingAnchor: typeof existingAnchorSnap10 = {
      ...existingAnchorSnap10,
      lastUpdatedAtStep: 16,
      anchors: {
        existing_vendor: {
          ...existingAnchorSnap10.anchors.existing_vendor!,
          conversions: [
            ...existingAnchorSnap10.anchors.existing_vendor!.conversions,
            {
              conversionId: 'conv_discovered_after_snap',
              consumes: [],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 40 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              usedCount: 2,
              usageEvents: [{ timelineEpoch: 1, stepIndex: 16 }],
            },
          ],
        },
      },
    }
    const r1 = reconcileLogisticsTimelineEpoch(withNewConvOnExistingAnchor, {
      timelineEpoch: 2,
      checkpointId: 'ckpt_existing_10',
    })
    const r2 = reconcileLogisticsTimelineEpoch(r1, {
      timelineEpoch: 3,
      checkpointId: 'ckpt_existing_10',
    })
    expect(r1.anchors.existing_vendor?.conversions[1]?.usedCount).toBe(1)
    expect(r2.anchors.existing_vendor?.conversions[1]?.usedCount).toBe(1)

    // 7) R5 I2 Strict sigma-Bijection Equivariance:
    // Swapping action names `{ 'a' <-> 'b' }` where safe edge has loss 1 and fatal edge has loss 100 (without explicit proposedAdvance),
    // AND using identifiers containing `'::'` and `'|'`, produces 100% isomorphic `mode: "normal"` decisions and collision-free keys!
    expect(makeRouteEdgeKey('zone::alpha|1', 'act', 'dest', 'ctx')).not.toBe(
      makeRouteEdgeKey('zone', 'alpha|1::act', 'dest', 'ctx'),
    )
    expect(makeStepTripletKey('zone::alpha', 'act', 'dest')).not.toBe(
      makeStepTripletKey('zone', 'alpha::act', 'dest'),
    )

    const buildDefaultChoiceWorld = (safeAct: string, fatalAct: string) =>
      createHomeostaticLogisticsState({
        channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
        anchors: [makeRepeatableHealAnchor('anchor::hub|0', 'hub::node|0')],
        routeEdges: [
          makeDeterministicEdge({
            fromNode: 'hub::node|0',
            toNode: 'safe::dest|1',
            actionSignature: safeAct,
            lossAmount: 1,
          }),
          makeDeterministicEdge({
            fromNode: 'safe::dest|1',
            toNode: 'hub::node|0',
            actionSignature: 'ret_safe',
            lossAmount: 1,
          }),
          makeDeterministicEdge({
            fromNode: 'hub::node|0',
            toNode: 'fatal::dest|2',
            actionSignature: fatalAct,
            lossAmount: 100,
          }),
        ],
      })

    const worldA = evaluateHomeostaticLogistics(buildDefaultChoiceWorld('a', 'b'), {
      currentNode: 'hub::node|0',
      stepIndex: 20,
    })
    const worldSwapped = evaluateHomeostaticLogistics(buildDefaultChoiceWorld('b', 'a'), {
      currentNode: 'hub::node|0',
      stepIndex: 20,
    })
    expect(worldA.decision.mode).toBe('normal')
    expect(worldSwapped.decision.mode).toBe('normal')
    expect(worldSwapped.decision.safetyMargin).toBe(worldA.decision.safetyMargin)
    expect(worldSwapped.decision.preemptActiveObjective).toBe(worldA.decision.preemptActiveObjective)
  })

  it('r7-p0: preserves exact 20% fatal tail across 2560+ multi-source combinations & uncompressed 1D convolutions, prevents wildcard live-source double merge, and enforces per-member survival non-degradation for unconfirmed groups', () => {
    // 1) R6 P0-02 Counterexample A:
    // Survival channels X = Y = 20/20, reserve = 2, alpha = 0.2.
    // `A -> B` historical: 32 zero-loss samples;
    // `A -> B` proposedAdvance live source: 16 `Y -1` samples;
    // `A -> B` second live source (same 4-tuple): `[X -10, 0, 0, 0, 0]` (20% X -10);
    // `B -> K`: deterministic `[X -10]` (so 512 / 2560 = 20% scenarios leave X = 0!).
    // Must NEVER dilute 20% down to ~13.34% and certify `mode: "normal"`!
    const zeroSamples32: ResourceAmount[][] = Array.from({ length: 32 }, () => [])
    const yMinusOne16: ResourceAmount[][] = Array.from(
      { length: 16 },
      () => [{ channelId: 'unit_x:vital', amount: 0 }, { channelId: 'unit_y:vital', amount: 1 }],
    )
    const xMinusTen1Of5: ResourceAmount[][] = [
      [{ channelId: 'unit_x:vital', amount: 10 }],
      [],
      [],
      [],
      [],
    ]

    const buildMultiSourceTailState = (
      histSamples: ResourceAmount[][],
      yLiveSamples: ResourceAmount[][],
      xLiveSamples: ResourceAmount[][] = xMinusTen1Of5,
    ) => {
      const base = createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 20, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 20, capacity: 20, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_z:vital', ownerKey: 'unit_z', current: 20, capacity: 20, safetyReserve: 2 }),
        ],
        anchors: [
          makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_x:vital', 'unit_y:vital', 'unit_z:vital']),
        ],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'step_ab',
            contextKey: 'default',
            traversalCount: histSamples.length,
            successfulArrivalCount: histSamples.length,
            durationSamples: Array.from({ length: histSamples.length }, () => 1),
            resourceLossSamples: histSamples,
            outcomeSamples: Array.from({ length: histSamples.length }, () => 'clean' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-ab'],
          },
          {
            fromNode: 'node_b',
            toNode: 'node_k',
            actionSignature: 'step_bk',
            contextKey: 'default',
            traversalCount: 4,
            successfulArrivalCount: 4,
            durationSamples: [1, 1, 1, 1],
            resourceLossSamples: [
              [{ channelId: 'unit_x:vital', amount: 10 }],
              [{ channelId: 'unit_x:vital', amount: 10 }],
              [{ channelId: 'unit_x:vital', amount: 10 }],
              [{ channelId: 'unit_x:vital', amount: 10 }],
            ],
            outcomeSamples: ['encounter', 'encounter', 'encounter', 'encounter'],
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-bk'],
          },
          makeDeterministicEdge({
            fromNode: 'node_k',
            toNode: 'node_a',
            actionSignature: 'step_ka',
            vitalChannelId: 'unit_x:vital',
            lossAmount: 0,
          }),
          makeDeterministicEdge({
            fromNode: 'node_a',
            toNode: 'node_k',
            actionSignature: 'step_ak_safe',
            vitalChannelId: 'unit_x:vital',
            lossAmount: 1,
          }),
        ],
      })
      return evaluateHomeostaticLogistics(base, {
        currentNode: 'node_a',
        stepIndex: 12,
        proposedAdvance: {
          optionId: 'prop_ab',
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'step_ab',
          contextKey: 'default',
          estimatedLossSamples: yLiveSamples,
        },
        candidateUnexploredExits: [
          {
            actionSignature: 'step_ab',
            toNode: 'node_b',
            contextKey: 'default',
            estimatedLossSamples: xLiveSamples,
          },
        ],
      })
    }

    const exactWeightedRes = buildMultiSourceTailState(zeroSamples32, yMinusOne16)
    expect(exactWeightedRes.decision.mode).not.toBe('normal')
    expect(exactWeightedRes.decision.preemptActiveObjective).toBe(true)

    // True `32 * 32 * 5 = 5120 > 4096` post-dedup outcomes across 3 distinct channels (`unit_z`, `unit_y`, `unit_x`)
    // so `exactJointOverflow === true` and the uncompressed 1D convolution branch is genuinely exercised!
    const distinct32Z: ResourceAmount[][] = Array.from(
      { length: 32 },
      (_, idx) => [{ channelId: 'unit_z:vital', amount: 0.01 * (idx + 1) }],
    )
    const distinct32Y: ResourceAmount[][] = Array.from(
      { length: 32 },
      (_, idx) => [{ channelId: 'unit_y:vital', amount: 1 + 0.001 * (idx + 1) }],
    )
    const distinct5X: ResourceAmount[][] = [
      [{ channelId: 'unit_x:vital', amount: 10 }],
      [{ channelId: 'unit_x:vital', amount: 0.1 }],
      [{ channelId: 'unit_x:vital', amount: 0.2 }],
      [{ channelId: 'unit_x:vital', amount: 0.3 }],
      [],
    ]
    const overflow5120Res = buildMultiSourceTailState(distinct32Z, distinct32Y, distinct5X)
    expect(overflow5120Res.decision.mode).not.toBe('normal')
    expect(overflow5120Res.decision.preemptActiveObjective).toBe(true)

    // 2) R6 P0-02 Counterexample B:
    // `candidateUnexploredExits` omitting `contextKey` (`1/8 = 12.5% < 0.20` fatal) must NOT be merged twice
    // into `1 - (7/8)^2 = 23.4375% >= 0.20`! Both omitted `contextKey` and explicit `contextKey: 'default'`
    // must yield the exact same recommendation (`recommendedExplorationEdge.toNode === 'probe_east'`).
    const oneInEightFatal: ResourceAmount[][] = [
      [{ channelId: 'unit_alpha:vital_channel', amount: 100 }],
      [],
      [],
      [],
      [],
      [],
      [],
      [],
    ]
    const conservationBase = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2 },
      channels: [makeVitalChannel({ current: 14, capacity: 100, safetyReserve: 10 })],
    })
    const evalOmittedCtx = evaluateHomeostaticLogistics(conservationBase, {
      currentNode: 'isolated_hub',
      stepIndex: 5,
      candidateUnexploredExits: [
        {
          actionSignature: 'go_east',
          toNode: 'probe_east',
          estimatedLossSamples: oneInEightFatal,
        },
      ],
    })
    const evalExplicitDefaultCtx = evaluateHomeostaticLogistics(conservationBase, {
      currentNode: 'isolated_hub',
      stepIndex: 5,
      candidateUnexploredExits: [
        {
          actionSignature: 'go_east',
          toNode: 'probe_east',
          contextKey: 'default',
          estimatedLossSamples: oneInEightFatal,
        },
      ],
    })
    expect(evalOmittedCtx.decision.mode).toBe('conserve_and_seek_anchor')
    expect(evalOmittedCtx.decision.recommendedExplorationEdge?.toNode).toBe('probe_east')
    expect(evalOmittedCtx.decision.recommendedExplorationEdge).toEqual({
      ...evalExplicitDefaultCtx.decision.recommendedExplorationEdge!,
      implicitContextKey: true,
    })

    // 3) R6 P0-03: Unconfirmed `2-of-2 [A, D]` (`A = 30 -> 11`, `D` unobserved, `B = 10 -> 50`, reserves = 10)
    // improves global min margin `0.00 -> 0.01`, AND even when `A` also sits in a satisfied `1-of-2 [A, B]` group,
    // `A`'s per-member degradation (`0.20 -> 0.01`) MUST be rejected across field conversions, shop purchases, and shop->field chains!
    const unconfirmedPrecedenceState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_a:vital', ownerKey: 'unit_a', current: 30, capacity: 100, safetyReserve: 10 }),
        makeVitalChannel({ channelId: 'unit_d:vital', ownerKey: 'unit_d', current: undefined, capacity: 100, safetyReserve: 10 }),
        makeVitalChannel({ channelId: 'unit_b:vital', ownerKey: 'unit_b', current: 10, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'bag:token',
          ownerKey: 'shared_bag',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 5, upper: 5, capacity: 20, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-tok'],
          lastObservedAt: 5,
        },
        {
          channelId: 'bag:catalyst',
          ownerKey: 'shared_bag',
          role: 'stock',
          unitKey: 'catalysts',
          estimate: { lower: 0, upper: 0, capacity: 10, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-cat'],
          lastObservedAt: 5,
        },
      ],
      capabilityRequirements: [
        {
          groupId: 'unconfirmed_required_pair',
          channelIds: ['unit_a:vital', 'unit_d:vital'],
          minSatisfiedCount: 2,
        },
        {
          groupId: 'overlapping_substitutable_pair',
          channelIds: ['unit_a:vital', 'unit_b:vital'],
          minSatisfiedCount: 1,
        },
      ],
      fieldConversions: [
        {
          conversionId: 'field_drain_a_30_to_11_for_b_10_to_50',
          consumes: [{ channelId: 'unit_a:vital', amount: 19 }],
          produces: [{ channelId: 'unit_b:vital', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
        {
          conversionId: 'chain_catalyst_plus_a_for_b',
          consumes: [
            { channelId: 'bag:catalyst', amount: 1 },
            { channelId: 'unit_a:vital', amount: 19 },
          ],
          produces: [{ channelId: 'unit_b:vital', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
      anchors: [
        {
          anchorId: 'shop_direct_drain_a',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop_1' },
          interactionKey: 'trade_1',
          preconditions: [],
          conversions: [
            {
              conversionId: 'buy_b_with_a',
              consumes: [{ channelId: 'unit_a:vital', amount: 19 }],
              produces: [{ channelId: 'unit_b:vital', amount: 40 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-s1'],
        },
        {
          anchorId: 'shop_chain_drain_a',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop_2' },
          interactionKey: 'trade_2',
          preconditions: [],
          conversions: [
            {
              conversionId: 'buy_catalyst_with_token',
              consumes: [{ channelId: 'bag:token', amount: 1 }],
              produces: [{ channelId: 'bag:catalyst', amount: 1 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-s2'],
        },
      ],
    })

    const p03Eval = evaluateHomeostaticLogistics(unconfirmedPrecedenceState, {
      currentNode: 'field_hub',
      stepIndex: 10,
    })
    expect(p03Eval.decision.recommendedFieldConversionId).toBeUndefined()
    expect(
      isAnchorServiceableForDeficit(
        unconfirmedPrecedenceState.anchors.shop_direct_drain_a!,
        unconfirmedPrecedenceState,
        ['unit_b:vital'],
      ),
    ).toBe(false)
    expect(
      isAnchorServiceableForDeficit(
        unconfirmedPrecedenceState.anchors.shop_chain_drain_a!,
        unconfirmedPrecedenceState,
        ['unit_b:vital'],
      ),
    ).toBe(false)
  })

  it('r7-p1-and-p2: enforces fractional-cost & dict-key trade attribution, post-entry shop transit veto, centralized conservation corridor exclusion, asymmetric missing-outbound preemption infeasibility, catalog-refresh baseline preservation, and finite roundTripMargin', () => {
    // 1) R6 P1-04: Fractional cost `0.5` with `epsilon = 0.5` and `[2, 3] -> [2, 2]` (0 spend possible!)
    // MUST NOT increment `usedCount`, and mismatched dictionary key vs `channel.channelId` MUST NOT increment `usedCount`;
    // exact `[2, 2] -> [1.5, 1.5]` DOES increment `usedCount = 1`.
    const makeFractionalWallet = (lower: number, upper: number, overrideId?: string, overrideOwner?: string): ResourceChannel => ({
      channelId: overrideId ?? 'shared_bag:frac_credit',
      ownerKey: overrideOwner ?? 'shared_bag',
      role: 'stock',
      unitKey: 'credits',
      estimate: { lower, upper, capacity: 20, confidence: 0.9 },
      refreshScope: 'persistent',
      depletionEffect: 'reduced_options',
      evidenceRefs: ['ev-frac'],
      lastObservedAt: 5,
    })
    const fracShopState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 40, capacity: 100 }),
        makeFractionalWallet(2, 3),
      ],
      anchors: [
        {
          anchorId: 'frac_vendor',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'frac_market' },
          interactionKey: 'buy_frac',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_half_credit',
              consumes: [{ channelId: 'shared_bag:frac_credit', amount: 0.5 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-fv'],
        },
      ],
    })

    const ambigFracAdj = adjudicateServiceAnchorInteraction(fracShopState, {
      anchorId: 'frac_vendor',
      interactionDispatched: true,
      beforeChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 40, capacity: 100 }),
        'shared_bag:frac_credit': makeFractionalWallet(2, 3),
      },
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 90, capacity: 100 }),
        'shared_bag:frac_credit': makeFractionalWallet(2, 2),
      },
      stepIndex: 6,
    })
    expect(ambigFracAdj.anchor.conversions[0]?.usedCount ?? 0).toBe(0)

    const badDictKeyAdj = adjudicateServiceAnchorInteraction(fracShopState, {
      anchorId: 'frac_vendor',
      interactionDispatched: true,
      beforeChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 40, capacity: 100 }),
        'shared_bag:frac_credit': makeFractionalWallet(2, 2, 'spoofed_other_id'),
      },
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 90, capacity: 100 }),
        'shared_bag:frac_credit': makeFractionalWallet(1.5, 1.5, 'spoofed_other_id'),
      },
      stepIndex: 7,
    })
    expect(badDictKeyAdj.anchor.conversions[0]?.usedCount ?? 0).toBe(0)

    const exactFracAdj = adjudicateServiceAnchorInteraction(fracShopState, {
      anchorId: 'frac_vendor',
      interactionDispatched: true,
      beforeChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 40, capacity: 100 }),
        'shared_bag:frac_credit': makeFractionalWallet(2, 2),
      },
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 90, capacity: 100 }),
        'shared_bag:frac_credit': makeFractionalWallet(1.5, 1.5),
      },
      stepIndex: 8,
    })
    expect(exactFracAdj.anchor.conversions[0]?.usedCount).toBe(1)

    // 2) R6 P1-07: Balance 18, unserviceable shop S1 entry costs 10 (post-entry balance = 8),
    // sole outgoing `S1 -> W1` has `@new` loss 1 (`18 - 10 - 1 = 7 > 0`) AND `@old` loss 9 (`8 - 9 = -1 <= 0` vetoed after entry!),
    // plus unserviceable shop S2 whose sole outgoing `S2 -> W2` has unmeasured loss (`durationSamples: [1], resourceLossSamples: []`).
    // Neither S1 nor S2 may be recommended!
    const postEntryVetoShopState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'bag:coins',
          ownerKey: 'shared_bag',
          role: 'stock',
          unitKey: 'coins',
          estimate: { lower: 0, upper: 0, capacity: 999, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-c0'],
          lastObservedAt: 5,
        },
      ],
      anchors: [
        {
          anchorId: 'unserviceable_shop_1',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'shop_s1' },
          interactionKey: 'trade_s1',
          preconditions: [],
          conversions: [
            {
              conversionId: 'expensive_s1',
              consumes: [{ channelId: 'bag:coins', amount: 100 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-s1'],
        },
        {
          anchorId: 'unserviceable_shop_2',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'shop_s2' },
          interactionKey: 'trade_s2',
          preconditions: [],
          conversions: [
            {
              conversionId: 'expensive_s2',
              consumes: [{ channelId: 'bag:coins', amount: 100 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-s2'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'start_n',
          toNode: 'shop_s1',
          actionSignature: 'enter_s1',
          contextKey: 'ctx_new',
          lossAmount: 10,
        }),
        makeDeterministicEdge({
          fromNode: 'shop_s1',
          toNode: 'beyond_w1',
          actionSignature: 'leave_s1',
          contextKey: 'ctx_new',
          lossAmount: 1,
        }),
        makeDeterministicEdge({
          fromNode: 'shop_s1',
          toNode: 'beyond_w1',
          actionSignature: 'leave_s1',
          contextKey: 'ctx_old',
          lossAmount: 9,
        }),
        makeDeterministicEdge({
          fromNode: 'start_n',
          toNode: 'shop_s2',
          actionSignature: 'enter_s2',
          contextKey: 'ctx_new',
          lossAmount: 2,
        }),
        {
          fromNode: 'shop_s2',
          toNode: 'beyond_w2',
          actionSignature: 'leave_s2_unmeasured',
          contextKey: 'ctx_new',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: ['clean'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-unm'],
        },
      ],
    })
    const postEntryShopEval = evaluateHomeostaticLogistics(postEntryVetoShopState, {
      currentNode: 'start_n',
      stepIndex: 10,
    })
    expect(postEntryShopEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(postEntryShopEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 3) R6 P1-08: Active bookmark at `node_f` with `K <-> M <-> F` corridor AND an unobserved required survival channel
    // (hitting the early unconfirmed-channel conservation path!) still excludes `node_f -> node_m`!
    const earlyUnconfirmedCorridorState = createHomeostaticLogisticsState({
      mode: 'resume_frontier',
      channels: [
        makeVitalChannel({ channelId: 'unit_a:vital', ownerKey: 'unit_a', current: 80, capacity: 100, safetyReserve: 10 }),
        makeVitalChannel({ channelId: 'unit_unobs:vital', ownerKey: 'unit_unobs', current: undefined, capacity: 100, safetyReserve: 10 }),
      ],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_a:vital'])],
      activeBookmark: {
        bookmarkId: 'bm-corridor-early',
        campaignId: 'camp-1',
        timelineEpoch: 0,
        parentGoalId: 'g-1',
        suspendedObjectiveId: 'obj-1',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        resumePredicates: [],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 4,
        reason: 'resupply',
      },
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_k', toNode: 'node_m', actionSignature: 'k_to_m', vitalChannelId: 'unit_a:vital', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'node_m', toNode: 'node_f', actionSignature: 'm_to_f', vitalChannelId: 'unit_a:vital', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_m', actionSignature: 'f_to_m', vitalChannelId: 'unit_a:vital', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'node_m', toNode: 'node_k', actionSignature: 'm_to_k', vitalChannelId: 'unit_a:vital', lossAmount: 2 }),
      ],
    })
    const earlyCorridorEval = evaluateHomeostaticLogistics(earlyUnconfirmedCorridorState, {
      currentNode: 'node_f',
      stepIndex: 12,
    })
    expect(earlyCorridorEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(earlyCorridorEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 4) R6 P1-09: Asymmetric topology (`30/50`, reserve 5, L = 0, H = 0.15, `F -> B: 20`, `B -> K: 20`, `F -> K: 2`, `K -> F` missing):
    // Optimistic full-cap upper bound `(50 - 20 - 20 - 5)/50 = 0.10 < H = 0.15` AND missing outbound `K -> F`
    // immediately trips `logisticsCycleInfeasible: true` and excludes both `F -> B` and `F -> K`!
    const asymmetricNoOutboundState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 30, capacity: 50, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_b', actionSignature: 'push_fb', lossAmount: 20 }),
        makeDeterministicEdge({ fromNode: 'node_b', toNode: 'node_k', actionSignature: 'ret_bk', lossAmount: 20 }),
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_k', actionSignature: 'ret_fk', lossAmount: 2, reverseReachability: 'blocked' }),
      ],
    })
    const asymEval = evaluateHomeostaticLogistics(asymmetricNoOutboundState, {
      currentNode: 'node_f',
      stepIndex: 14,
      proposedAdvance: {
        optionId: 'opt_fb',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'push_fb',
      },
    })
    expect(asymEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(asymEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(asymEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 5) R6 P1-10: Post-snapshot conversion (`usedCount: 2, baselineUsedCount: 1, usageEvents: [{ stepIndex: 16 }]`)
    // followed by a catalog refresh `{ usedCount: 2 }` (without `usageEvents`) MUST keep `usedCount = 2, baseline = 1`
    // (never `usedCount = 3, baseline = 2`), and restoring `ckpt_10` yields `usedCount = 1`!
    let snapRefreshState = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 10,
      channels: [makeVitalChannel({ current: 100, capacity: 100 })],
      anchors: [
        {
          anchorId: 'refresh_vendor',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'vendor_room' },
          interactionKey: 'open_menu',
          preconditions: [],
          conversions: [],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 9,
          evidenceRefs: ['ev-v0'],
        },
      ],
    })
    snapRefreshState = captureLogisticsCheckpoint(snapRefreshState, {
      checkpointId: 'ckpt_10',
      stepIndex: 10,
    })
    snapRefreshState = {
      ...snapRefreshState,
      lastUpdatedAtStep: 16,
      anchors: {
        refresh_vendor: {
          ...snapRefreshState.anchors.refresh_vendor!,
          conversions: [
            {
              conversionId: 'conv_post_snap',
              consumes: [],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              usedCount: 2,
              baselineUsedCount: 1,
              usageEvents: [{ timelineEpoch: 1, stepIndex: 16 }],
            },
          ],
        },
      },
    }
    const refreshedMenu = adjudicateServiceAnchorInteraction(snapRefreshState, {
      anchorId: 'refresh_vendor',
      interactionDispatched: true,
      interfaceOpened: true,
      observedConversions: [
        {
          conversionId: 'conv_post_snap',
          consumes: [],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          usedCount: 2,
        },
      ],
      beforeChannels: snapRefreshState.channels,
      afterChannels: snapRefreshState.channels,
      stepIndex: 17,
    })
    expect(refreshedMenu.anchor.conversions[0]?.usedCount).toBe(2)
    expect(refreshedMenu.anchor.conversions[0]?.baselineUsedCount).toBe(1)

    const restoredAfterRefresh = reconcileLogisticsTimelineEpoch(refreshedMenu.state, {
      timelineEpoch: 2,
      checkpointId: 'ckpt_10',
    })
    expect(restoredAfterRefresh.anchors.refresh_vendor?.conversions[0]?.usedCount).toBe(1)

    // 6) R6 P2-01: When all round-trip candidates hit physical fatal veto in `computeStrictRoundTrip`,
    // `decision.roundTripMargin` and `decision.safetyMargin` MUST be finite numbers or `'unknown'`, NEVER `-Infinity`!
    const vetoedRoundTripState = createHomeostaticLogisticsState({
      mode: 'service_interaction',
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [makeRepeatableHealAnchor('anchor_hub', 'hub_alpha')],
      activeBookmark: {
        bookmarkId: 'bm-veto-rt',
        campaignId: 'camp-1',
        timelineEpoch: 0,
        parentGoalId: 'g-1',
        suspendedObjectiveId: 'obj-1',
        linkedLeadIds: [],
        frontierNodeId: 'front_f',
        frontierFingerprint: 'front_f',
        resumePredicates: [],
        remainingActiveBudget: 8,
        progressEvidenceRefs: [],
        suspendedAtStep: 5,
        reason: 'resupply',
      },
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'hub_alpha', toNode: 'front_f', actionSignature: 'out_hf', contextKey: 'ctx_new', lossAmount: 5 }),
        makeDeterministicEdge({ fromNode: 'front_f', toNode: 'boss_z', actionSignature: 'push_fz', contextKey: 'ctx_new', lossAmount: 5 }),
        makeDeterministicEdge({ fromNode: 'front_f', toNode: 'boss_z', actionSignature: 'push_fz', contextKey: 'ctx_old', lossAmount: 150 }),
        makeDeterministicEdge({ fromNode: 'boss_z', toNode: 'hub_alpha', actionSignature: 'ret_zh', contextKey: 'ctx_new', lossAmount: 5 }),
      ],
    })
    const vetoedRtEval = evaluateHomeostaticLogistics(vetoedRoundTripState, {
      currentNode: 'hub_alpha',
      stepIndex: 20,
      nextFrontierPush: {
        optionId: 'push_fz_new',
        fromNode: 'front_f',
        toNode: 'boss_z',
        actionSignature: 'push_fz',
        contextKey: 'ctx_new',
      },
    })
    expect(vetoedRtEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(vetoedRtEval.decision.roundTripMargin).not.toBe(Number.NEGATIVE_INFINITY)
    expect(
      vetoedRtEval.decision.roundTripMargin === 'unknown'
      || Number.isFinite(vetoedRtEval.decision.roundTripMargin),
    ).toBe(true)
    expect(
      vetoedRtEval.decision.safetyMargin === 'unknown'
      || Number.isFinite(vetoedRtEval.decision.safetyMargin),
    ).toBe(true)
    const jsonRoundTripped = JSON.parse(JSON.stringify(vetoedRtEval.decision)) as Record<string, unknown>
    expect(jsonRoundTripped.roundTripMargin).not.toBeNull()
    expect(jsonRoundTripped.safetyMargin).not.toBeNull()
  })

  it('r7-i2: satisfies exact mathematical sigma-bijection equivariance across sentinel name "unanchored", ambiguous "::" / "->" composite keys, integer-string anchor order ("1" <-> "2"), and deep-mapped LogisticsDecision fields', () => {
    const mapStr = (s: string, sigma: ReadonlyMap<string, string>): string => sigma.get(s) ?? s
    const mapCycleSig = (sig: string | undefined, sigma: ReadonlyMap<string, string>): string | undefined => {
      if (!sig || !sig.startsWith('['))
        return sig
      const parsed = JSON.parse(sig) as [
        number,
        string,
        string,
        string | null,
        string[],
        string,
        string,
      ]
      return JSON.stringify([
        parsed[0],
        mapStr(parsed[1], sigma),
        mapStr(parsed[2], sigma),
        parsed[3] === null ? null : mapStr(parsed[3], sigma),
        parsed[4].map(ch => mapStr(ch, sigma)),
        mapStr(parsed[5], sigma),
        mapStr(parsed[6], sigma),
      ])
    }
    const projectStructuredDecision = (d: LogisticsDecision, sigma: ReadonlyMap<string, string>) => ({
      mode: d.mode,
      previousMode: d.previousMode,
      preemptActiveObjective: d.preemptActiveObjective,
      shadowOnly: d.shadowOnly,
      safetyMargin: d.safetyMargin,
      roundTripMargin: d.roundTripMargin,
      bottleneckChannelId: d.bottleneckChannelId ? mapStr(d.bottleneckChannelId, sigma) : undefined,
      selectedAnchorId: d.selectedAnchorId ? mapStr(d.selectedAnchorId, sigma) : undefined,
      plannedRoute: d.plannedRoute?.map(step => ({
        fromNode: mapStr(step.fromNode, sigma),
        toNode: mapStr(step.toNode, sigma),
        actionSignature: mapStr(step.actionSignature, sigma),
        contextKey: mapStr(step.contextKey, sigma),
      })),
      recommendedFieldConversionId: d.recommendedFieldConversionId
        ? mapStr(d.recommendedFieldConversionId, sigma)
        : undefined,
      recommendedExplorationEdge: d.recommendedExplorationEdge
        ? {
            fromNode: mapStr(d.recommendedExplorationEdge.fromNode, sigma),
            toNode: mapStr(d.recommendedExplorationEdge.toNode, sigma),
            actionSignature: mapStr(d.recommendedExplorationEdge.actionSignature, sigma),
            contextKey: mapStr(d.recommendedExplorationEdge.contextKey, sigma),
          }
        : undefined,
      conservationDirectives: d.conservationDirectives,
      bookmark: d.bookmark
        ? {
            campaignId: mapStr(d.bookmark.campaignId, sigma),
            timelineEpoch: d.bookmark.timelineEpoch,
            parentGoalId: mapStr(d.bookmark.parentGoalId, sigma),
            suspendedObjectiveId: mapStr(d.bookmark.suspendedObjectiveId, sigma),
            frontierNodeId: mapStr(d.bookmark.frontierNodeId, sigma),
            frontierFingerprint: mapStr(d.bookmark.frontierFingerprint, sigma),
            triggerDeficitChannelIds: d.bookmark.triggerDeficitChannelIds?.map(id => mapStr(id, sigma)),
            corridorNodeIds: d.bookmark.corridorNodeIds?.map(id => mapStr(id, sigma)),
            activeCycleSignature: mapCycleSig(d.bookmark.activeCycleSignature, sigma),
          }
        : undefined,
      crossedIrreversibleBoundary: d.crossedIrreversibleBoundary,
      logisticsCycleInfeasible: d.logisticsCycleInfeasible,
      cycleSignature: mapCycleSig(d.cycleSignature, sigma),
    })

    // 1) Sentinel collision test: renaming `anchor_hub` to `'unanchored'` preserves 100% identical behavior
    // (including excluding `ridge_top -> hub_alpha` from `recommendedExplorationEdge` after first-preemption trip!).
    const buildSentinelWorld = (anchorName: string) =>
      createHomeostaticLogisticsState({
        channels: [makeVitalChannel({ current: 30, capacity: 50, safetyReserve: 5 })],
        anchors: [makeRepeatableHealAnchor(anchorName, 'hub_alpha')],
        routeEdges: [
          makeDeterministicEdge({ fromNode: 'hub_alpha', toNode: 'ridge_top', actionSignature: 'move_north', lossAmount: 12 }),
          makeDeterministicEdge({ fromNode: 'ridge_top', toNode: 'hub_alpha', actionSignature: 'move_south', lossAmount: 12 }),
          makeDeterministicEdge({ fromNode: 'ridge_top', toNode: 'canyon_floor', actionSignature: 'drop_cliff', lossAmount: 6, reverseReachability: 'blocked' }),
          makeDeterministicEdge({ fromNode: 'canyon_floor', toNode: 'cavern_pass', actionSignature: 'move_east', lossAmount: 11 }),
          makeDeterministicEdge({ fromNode: 'cavern_pass', toNode: 'hub_alpha', actionSignature: 'move_west', lossAmount: 11 }),
        ],
      })

    const evalNormalName = evaluateHomeostaticLogistics(buildSentinelWorld('anchor_hub'), {
      currentNode: 'ridge_top',
      stepIndex: 15,
      proposedAdvance: {
        optionId: 'drop_1',
        fromNode: 'ridge_top',
        toNode: 'canyon_floor',
        actionSignature: 'drop_cliff',
      },
    })
    const evalUnanchoredName = evaluateHomeostaticLogistics(buildSentinelWorld('unanchored'), {
      currentNode: 'ridge_top',
      stepIndex: 15,
      proposedAdvance: {
        optionId: 'drop_1',
        fromNode: 'ridge_top',
        toNode: 'canyon_floor',
        actionSignature: 'drop_cliff',
      },
    })
    const sentinelSigma = new Map<string, string>([['anchor_hub', 'unanchored']])
    const identitySigma = new Map<string, string>()
    expect(evalUnanchoredName.decision.recommendedExplorationEdge).toBeUndefined()
    expect(projectStructuredDecision(evalNormalName.decision, sentinelSigma)).toEqual(
      projectStructuredDecision(evalUnanchoredName.decision, identitySigma),
    )

    // 2) Ambiguous composite key non-collision: `[F, 'a::b', M]` vs `[F, 'a', 'b::M']` AND `'->'` in topology sync!
    expect(makeStepTripletKey('F', 'a::b', 'M')).not.toBe(makeStepTripletKey('F', 'a', 'b::M'))

    let delimGraph = createUnifiedStateGraph()
    delimGraph = recordStateGraphTransition(delimGraph, {
      fromSceneKey: 'A',
      toSceneKey: 'B->C',
      actionSig: 'act_1',
      uiChanged: true,
      stepIndex: 1,
    })
    delimGraph = recordStateGraphTransition(delimGraph, {
      fromSceneKey: 'B',
      toSceneKey: 'C->A',
      actionSig: 'act_2',
      uiChanged: true,
      stepIndex: 2,
    })
    const syncedFromStateGraph = syncDirectedTopologyFromStateGraph(
      createHomeostaticLogisticsState(),
      delimGraph,
    )
    expect(Object.values(syncedFromStateGraph.routeEdges)).toHaveLength(2)
    for (const edge of Object.values(syncedFromStateGraph.routeEdges))
      expect(edge.reverseReachability).toBe('unknown')

    const visualMemory: GenericVisualPlaceMemory = {
      nextId: 4,
      anchors: [
        {
          placeId: 'A',
          perceptualHash: '0000000000000001',
          firstSeenStep: 1,
          lastSeenStep: 1,
          visitCount: 1,
          transitions: {
            step_1: {
              'B->C': { toPlaceId: 'B->C', count: 1, lastStep: 1, isLargeJump: false },
            },
          },
        },
        {
          placeId: 'B',
          perceptualHash: '0000000000000002',
          firstSeenStep: 2,
          lastSeenStep: 2,
          visitCount: 1,
          transitions: {
            step_2: {
              'C->A': { toPlaceId: 'C->A', count: 1, lastStep: 2, isLargeJump: false },
            },
          },
        },
      ],
    }
    const syncedFromVisual = syncDirectedTopologyFromVisualPlaceMemory(
      createHomeostaticLogisticsState(),
      visualMemory,
    )
    expect(Object.values(syncedFromVisual.routeEdges)).toHaveLength(2)
    for (const edge of Object.values(syncedFromVisual.routeEdges))
      expect(edge.reverseReachability).toBe('unknown')

    // Also verify ambiguous 4-part legacy `'F::a::b::M'` in cycleHistory never falsely blocks `[F, 'a::b', M]` or `[F, 'a', 'b::M']`,
    // whereas canonical `makeStepTripletKey('F', 'a::b', 'M')` blocks ONLY `[F, 'a::b', M]` and leaves `[F, 'a', 'b::M']` eligible!
    const canonicalTupleSig = JSON.stringify([0, 'objective-active', 'F', null, ['unit_alpha:vital_channel'], 'cap-v1', 'route-v1'])
    const tupleExclusionState: ReturnType<typeof createHomeostaticLogisticsState> = {
      ...createHomeostaticLogisticsState({
        channels: [makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 10 })],
        routeEdges: [
          makeDeterministicEdge({ fromNode: 'F', toNode: 'M', actionSignature: 'a::b', lossAmount: 2 }),
          makeDeterministicEdge({ fromNode: 'F', toNode: 'b::M', actionSignature: 'a', lossAmount: 2 }),
        ],
      }),
      cycleHistory: {
        [canonicalTupleSig]: {
          signature: canonicalTupleSig,
          count: 2,
          lastStep: 5,
          bestFrontierProgressVersion: 0,
          markedInfeasible: true,
          excludedStepKeys: [makeStepTripletKey('F', 'a::b', 'M'), 'F::a::b::M'],
        },
      },
    }
    const tupleExclEval = evaluateHomeostaticLogistics(tupleExclusionState, {
      currentNode: 'F',
      stepIndex: 8,
    })
    expect(tupleExclEval.decision.recommendedExplorationEdge).toEqual({
      fromNode: 'F',
      toNode: 'b::M',
      actionSignature: 'a',
      contextKey: 'region_default',
    })

    // 3) Integer-string anchor IDs (`"2"` registered BEFORE `"1"`, then swapped via bijection `{"2" <-> "1"}`):
    // V8 `Object.values` would enumerate `"1"` before `"2"` in BOTH worlds; `registrationOrder` guarantees exact equivariance!
    const buildTiedIntegerAnchorWorld = (firstAnchorId: string, secondAnchorId: string, firstNode: string, secondNode: string, chId: string) =>
      createHomeostaticLogisticsState({
        channels: [makeVitalChannel({ channelId: chId, ownerKey: 'owner::1->2', current: 22, capacity: 100, safetyReserve: 10 })],
        anchors: [
          makeRepeatableHealAnchor(firstAnchorId, firstNode, 'effect_verified', [chId]),
          makeRepeatableHealAnchor(secondAnchorId, secondNode, 'effect_verified', [chId]),
        ],
        routeEdges: [
          makeDeterministicEdge({ fromNode: 'origin::0->x', toNode: firstNode, actionSignature: `go::${firstAnchorId}`, vitalChannelId: chId, lossAmount: 2 }),
          makeDeterministicEdge({ fromNode: firstNode, toNode: 'origin::0->x', actionSignature: `back::${firstAnchorId}`, vitalChannelId: chId, lossAmount: 2 }),
          makeDeterministicEdge({ fromNode: 'origin::0->x', toNode: secondNode, actionSignature: `go::${secondAnchorId}`, vitalChannelId: chId, lossAmount: 2 }),
          makeDeterministicEdge({ fromNode: secondNode, toNode: 'origin::0->x', actionSignature: `back::${secondAnchorId}`, vitalChannelId: chId, lossAmount: 2 }),
          makeDeterministicEdge({ fromNode: 'origin::0->x', toNode: 'front::dest', actionSignature: 'push::front', vitalChannelId: chId, lossAmount: 15 }),
          makeDeterministicEdge({ fromNode: 'front::dest', toNode: 'origin::0->x', actionSignature: 'ret::front', vitalChannelId: chId, lossAmount: 2 }),
        ],
      })

    const tiedWorld2First = evaluateHomeostaticLogistics(
      buildTiedIntegerAnchorWorld('2', '1', 'hub::2->n', 'hub::1->n', '2'),
      {
        currentNode: 'origin::0->x',
        stepIndex: 10,
        proposedAdvance: {
          optionId: 'opt_push',
          fromNode: 'origin::0->x',
          toNode: 'front::dest',
          actionSignature: 'push::front',
        },
      },
    )
    const tiedWorld1First = evaluateHomeostaticLogistics(
      buildTiedIntegerAnchorWorld('1', '2', 'hub::1->n', 'hub::2->n', '1'),
      {
        currentNode: 'origin::0->x',
        stepIndex: 10,
        proposedAdvance: {
          optionId: 'opt_push',
          fromNode: 'origin::0->x',
          toNode: 'front::dest',
          actionSignature: 'push::front',
        },
      },
    )

    expect(tiedWorld2First.decision.mode).toBe('return_to_service')
    expect(tiedWorld2First.decision.selectedAnchorId).toBe('2')
    expect(tiedWorld1First.decision.selectedAnchorId).toBe('1')

    const swap12Sigma = new Map<string, string>([
      ['2', '1'],
      ['1', '2'],
      ['hub::2->n', 'hub::1->n'],
      ['hub::1->n', 'hub::2->n'],
      ['go::2', 'go::1'],
      ['go::1', 'go::2'],
      ['back::2', 'back::1'],
      ['back::1', 'back::2'],
    ])
    expect(projectStructuredDecision(tiedWorld2First.decision, swap12Sigma)).toEqual(
      projectStructuredDecision(tiedWorld1First.decision, identitySigma),
    )
  })

  it('r8-p0: enforces exact BigInt rational quantile (640/3200 = 0.2 and recurring 5/12 without float drift), order-invariant multiset live-source deduplication ([X:25, Y:1] vs [Y:1, X:25]), and scale-invariant (scale = 1e14) raw-balance protection', () => {
    // 1) R7 P0-02 Counterexample A:
    // `32 * 25 * 4 = 3200 <= 4096` distinct joint outcomes where 5/25 = 640/3200 = 20% are fatal on `unit_x:vital`.
    // In IEEE-754 float64, summing `1 / 3200` 640 times yields `0.19999999999998333 < 0.2` (exceeding `8 * EPSILON`),
    // which previously missed the 20% fatal tail! Exact `BigInt` rational `640n * 10n >= 2n * 3200n` catches it cleanly,
    // while `4 / 25 = 512 / 3200 = 16% < 20%` is NOT falsely flagged!
    const distinct32Y: ResourceAmount[][] = Array.from(
      { length: 32 },
      (_, idx) => [{ channelId: 'unit_y:vital', amount: 0.01 * (idx + 1) }],
    )
    const make25X = (fatalCount: number): ResourceAmount[][] =>
      Array.from({ length: 25 }, (_, idx) => [
        {
          channelId: 'unit_x:vital',
          amount: idx < fatalCount ? 10 + 0.01 * idx : 0.05 * (idx + 1),
        },
      ])
    const distinct4Z: ResourceAmount[][] = Array.from(
      { length: 4 },
      (_, idx) => [{ channelId: 'unit_z:vital', amount: 0.1 * (idx + 1) }],
    )

    const eval3200 = (fatalCountIn25: number) => {
      const st = createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 20, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 20, capacity: 20, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_z:vital', ownerKey: 'unit_z', current: 20, capacity: 20, safetyReserve: 2 }),
        ],
        anchors: [
          makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_x:vital', 'unit_y:vital', 'unit_z:vital']),
        ],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'step_ab',
            contextKey: 'default',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: distinct32Y,
            outcomeSamples: Array.from({ length: 32 }, () => 'clean' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-32'],
          },
          makeDeterministicEdge({
            fromNode: 'node_b',
            toNode: 'node_k',
            actionSignature: 'step_bk',
            vitalChannelId: 'unit_x:vital',
            lossAmount: 10,
          }),
          makeDeterministicEdge({
            fromNode: 'node_k',
            toNode: 'node_a',
            actionSignature: 'step_ka',
            vitalChannelId: 'unit_x:vital',
            lossAmount: 0,
          }),
          makeDeterministicEdge({
            fromNode: 'node_a',
            toNode: 'node_k',
            actionSignature: 'step_ak_safe',
            vitalChannelId: 'unit_x:vital',
            lossAmount: 1,
          }),
        ],
      })
      return evaluateHomeostaticLogistics(st, {
        currentNode: 'node_a',
        stepIndex: 10,
        proposedAdvance: {
          optionId: 'prop_ab',
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'step_ab',
          contextKey: 'default',
          estimatedLossSamples: make25X(fatalCountIn25),
        },
        candidateUnexploredExits: [
          {
            actionSignature: 'step_ab',
            toNode: 'node_b',
            contextKey: 'default',
            estimatedLossSamples: distinct4Z,
          },
        ],
      })
    }

    const exact640Of3200 = eval3200(5)
    expect(exact640Of3200.decision.mode).not.toBe('normal')
    expect(exact640Of3200.decision.preemptActiveObjective).toBe(true)

    const safe512Of3200 = eval3200(4)
    expect(safe512Of3200.decision.mode).toBe('normal')
    expect(safe512Of3200.decision.preemptActiveObjective).toBe(false)

    // Also verify recurring binary64 fraction `alpha = 5 / 12` (which rounds up to `0.4166666666666667` in IEEE-754)
    // still catches exact `5` fatal samples out of `12`!
    const twelveValues = [-0.5, -0.5, -0.5, -0.5, -0.5, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8]
    expect(computeEmpiricalLowerQuantile(twelveValues, 5 / 12)).toBe(-0.5)

    // 2) R7 P0-02 Counterexample B:
    // Order-invariant multiset equivalence: `[ { X: 25, Y: 1 }, 7x {} ]` on `proposedAdvance` (`contextKey: 'default'`)
    // and `[ {}, { Y: 1, X: 25 }, 6x {} ]` on `candidateUnexploredExits` (`contextKey: undefined`)
    // represent the EXACT SAME empirical distribution (`1/8 = 12.5% < 0.20` fatal) and MUST be merged only ONCE!
    const samplesOrderXY: ResourceAmount[][] = [
      [
        { channelId: 'unit_x:vital', amount: 25 },
        { channelId: 'unit_y:vital', amount: 1 },
      ],
      [],
      [],
      [],
      [],
      [],
      [],
      [],
    ]
    const samplesOrderYXPermuted: ResourceAmount[][] = [
      [],
      [
        { channelId: 'unit_y:vital', amount: 1 },
        { channelId: 'unit_x:vital', amount: 25 },
      ],
      [],
      [],
      [],
      [],
      [],
      [],
    ]
    const multisetDedupState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2 },
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 100, safetyReserve: 10 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 20, capacity: 100, safetyReserve: 10 }),
      ],
    })
    const multisetDedupEval = evaluateHomeostaticLogistics(multisetDedupState, {
      currentNode: 'hub_center',
      stepIndex: 7,
      nextFrontierPush: {
        optionId: 'prop_east',
        fromNode: 'hub_center',
        toNode: 'room_east',
        actionSignature: 'walk_east',
        contextKey: 'default',
        estimatedLossSamples: samplesOrderXY,
      },
      candidateUnexploredExits: [
        {
          actionSignature: 'walk_east',
          toNode: 'room_east',
          estimatedLossSamples: samplesOrderYXPermuted,
        },
      ],
    })
    expect(multisetDedupEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(multisetDedupEval.decision.recommendedExplorationEdge?.toNode).toBe('room_east')

    // 3) R7 P0-03: Scale-invariant raw-balance non-degradation (`scale = 1e14`):
    // Even with `unit_a:vital` configured with `scale: 1e14` (where `-19 / 1e14 = -1.9e-13 > -1e-12`),
    // draining `unit_a:vital` from `30 -> 11` to heal `unit_b:vital` (`10 -> 50`) MUST be rejected!
    const hugeScaleState = createHomeostaticLogisticsState({
      channels: [
        {
          ...makeVitalChannel({ channelId: 'unit_a:vital', ownerKey: 'unit_a', current: 30, capacity: 100, safetyReserve: 10 }),
          scale: 1e14,
        },
        makeVitalChannel({ channelId: 'unit_d:vital', ownerKey: 'unit_d', current: undefined, capacity: 100, safetyReserve: 10 }),
        makeVitalChannel({ channelId: 'unit_b:vital', ownerKey: 'unit_b', current: 10, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'bag:token',
          ownerKey: 'shared_bag',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 4, upper: 4, capacity: 20, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-tok'],
          lastObservedAt: 5,
        },
        {
          channelId: 'bag:reagent',
          ownerKey: 'shared_bag',
          role: 'stock',
          unitKey: 'reagents',
          estimate: { lower: 0, upper: 0, capacity: 10, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-reg'],
          lastObservedAt: 5,
        },
      ],
      capabilityRequirements: [
        { groupId: 'unconfirmed_2of2', channelIds: ['unit_a:vital', 'unit_d:vital'], minSatisfiedCount: 2 },
        { groupId: 'satisfied_1of2', channelIds: ['unit_a:vital', 'unit_b:vital'], minSatisfiedCount: 1 },
      ],
      fieldConversions: [
        {
          conversionId: 'huge_scale_field_drain_a',
          consumes: [{ channelId: 'unit_a:vital', amount: 19 }],
          produces: [{ channelId: 'unit_b:vital', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
        {
          conversionId: 'huge_scale_reagent_plus_a',
          consumes: [
            { channelId: 'bag:reagent', amount: 1 },
            { channelId: 'unit_a:vital', amount: 19 },
          ],
          produces: [{ channelId: 'unit_b:vital', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
      anchors: [
        {
          anchorId: 'shop_huge_scale_direct',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'shop_1' },
          interactionKey: 'buy_1',
          preconditions: [],
          conversions: [
            {
              conversionId: 'buy_b_drain_a',
              consumes: [{ channelId: 'unit_a:vital', amount: 19 }],
              produces: [{ channelId: 'unit_b:vital', amount: 40 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-1'],
        },
        {
          anchorId: 'shop_huge_scale_chain',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'shop_2' },
          interactionKey: 'buy_2',
          preconditions: [],
          conversions: [
            {
              conversionId: 'buy_reagent',
              consumes: [{ channelId: 'bag:token', amount: 1 }],
              produces: [{ channelId: 'bag:reagent', amount: 1 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-2'],
        },
      ],
    })

    const hugeScaleEval = evaluateHomeostaticLogistics(hugeScaleState, {
      currentNode: 'field_node',
      stepIndex: 9,
    })
    expect(hugeScaleEval.decision.recommendedFieldConversionId).toBeUndefined()
    expect(
      isAnchorServiceableForDeficit(
        getOwnRecordValue(hugeScaleState.anchors, 'shop_huge_scale_direct')!,
        hugeScaleState,
        ['unit_b:vital'],
      ),
    ).toBe(false)
    expect(
      isAnchorServiceableForDeficit(
        getOwnRecordValue(hugeScaleState.anchors, 'shop_huge_scale_chain')!,
        hugeScaleState,
        ['unit_b:vital'],
      ),
    ).toBe(false)
  })

  it('r8-p1: enforces net-cost trade attribution, sequential running-balance physical-triple veto, pre-early-return push-legality & self-loop rejection, one-way missing-outbound fuse + uncapped 5-parallel retreat exclusion, and reverse-order / same-step baseline reconciliation', () => {
    // 1) R7 P1-04: Net-cost `minCatalogCostByChannel`:
    // Paid rebate `{ consumes: [{ C: 2 }], produces: [{ C: 1.875 }, { X: 50 }] }` (net C spend = `0.125`)
    // alongside free `{ consumes: [], produces: [{ X: 50 }] }` on observed `C: 2 -> 1.875`, `X: 40 -> 90` (`epsilon = 0.5`):
    // Net spend `0.125` MUST exclude free heal and uniquely increment `usedCount = 1` on `conv_paid_rebate`!
    const makeExactCredit = (val: number): ResourceChannel => ({
      channelId: 'bag:credit_c',
      ownerKey: 'shared_bag',
      role: 'stock',
      unitKey: 'credits',
      estimate: { lower: val, upper: val, capacity: 20, confidence: 1 },
      refreshScope: 'persistent',
      depletionEffect: 'reduced_options',
      evidenceRefs: ['ev-c'],
      lastObservedAt: 5,
    })
    const rebateShopState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 40, capacity: 100 }),
        makeExactCredit(2),
      ],
      anchors: [
        {
          anchorId: 'rebate_vendor',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'rebate_hall' },
          interactionKey: 'trade_rebate',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_paid_rebate',
              consumes: [{ channelId: 'bag:credit_c', amount: 2 }],
              produces: [
                { channelId: 'bag:credit_c', amount: 1.875 },
                { channelId: 'unit_alpha:vital_channel', amount: 50 },
              ],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
            {
              conversionId: 'conv_free_alt',
              consumes: [],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-rv'],
        },
      ],
    })
    const rebateAdj = adjudicateServiceAnchorInteraction(rebateShopState, {
      anchorId: 'rebate_vendor',
      interactionDispatched: true,
      beforeChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 40, capacity: 100 }),
        'bag:credit_c': makeExactCredit(2),
      },
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 90, capacity: 100 }),
        'bag:credit_c': makeExactCredit(1.875),
      },
      stepIndex: 6,
    })
    expect(rebateAdj.outcome).toBe('effect_verified')
    expect(rebateAdj.anchor.conversions.find(c => c.conversionId === 'conv_paid_rebate')?.usedCount).toBe(1)
    expect(rebateAdj.anchor.conversions.find(c => c.conversionId === 'conv_free_alt')?.usedCount).toBe(0)

    // 2) R7 P1-07: Sequential running-balance physical-triple veto in `evaluateBestReturnFrom`:
    // `X = 18/100` (reserve 5), `A -> S (-10)` leaves running balance `8` at `S`.
    // `S -> K @new` has loss `1` (`8 - 1 = 7 > 5`, margin `+0.02 > L = 0`), while `S -> K @old` (same physical triple!)
    // has loss `9` (`18 - 9 = 9 > 0` at `A`, but `8 - 9 = -1 <= 0` at `S`!).
    // Running-balance physical veto MUST block `S -> K` after `A -> S` and preempt `A -> S`!
    const runningBalanceVetoState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'push_as',
          contextKey: 'ctx_new',
          lossAmount: 10,
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 'ret_sk',
          contextKey: 'ctx_new',
          lossAmount: 1,
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 'ret_sk',
          contextKey: 'ctx_old',
          lossAmount: 9,
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_k',
          actionSignature: 'direct_ak',
          contextKey: 'ctx_new',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'out_ka',
          contextKey: 'ctx_new',
          lossAmount: 2,
        }),
      ],
    })
    const runningVetoEval = evaluateHomeostaticLogistics(runningBalanceVetoState, {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'prop_as',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'push_as',
        contextKey: 'ctx_new',
      },
    })
    expect(runningVetoEval.decision.mode).not.toBe('normal')
    expect(runningVetoEval.decision.preemptActiveObjective).toBe(true)

    // 3) R7 P1-08: Pre-early-return push-legality & self-loop rejection when `currentNode = node_m !== frontierNodeId`:
    // With missing-estimate channel hitting early conservation return at `currentNode = node_m`,
    // `M -> M` self-loop (`nextFrontierPush` and `routeEdges`) MUST be excluded!
    const midCorridorSelfLoopState = createHomeostaticLogisticsState({
      mode: 'return_to_service',
      channels: [
        makeVitalChannel({ channelId: 'unit_a:vital', ownerKey: 'unit_a', current: 70, capacity: 100, safetyReserve: 10 }),
        makeVitalChannel({ channelId: 'unit_missing:vital', ownerKey: 'unit_missing', current: undefined, capacity: 100, safetyReserve: 10 }),
      ],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_a:vital'])],
      activeBookmark: {
        bookmarkId: 'bm-mid-selfloop',
        campaignId: 'camp-1',
        timelineEpoch: 0,
        parentGoalId: 'g-1',
        suspendedObjectiveId: 'obj-1',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        resumePredicates: [],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 3,
        reason: 'resupply',
      },
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_m', toNode: 'node_m', actionSignature: 'spin_in_place', vitalChannelId: 'unit_a:vital', lossAmount: 0 }),
      ],
    })
    const midSelfLoopEval = evaluateHomeostaticLogistics(midCorridorSelfLoopState, {
      currentNode: 'node_m',
      stepIndex: 8,
      nextFrontierPush: {
        optionId: 'bad_self_loop',
        fromNode: 'node_m',
        toNode: 'node_m',
        actionSignature: 'spin_in_place',
      },
      candidateUnexploredExits: [
        {
          actionSignature: 'unexplored_self_loop',
          toNode: 'node_m',
        },
      ],
    })
    expect(midSelfLoopEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(midSelfLoopEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 4) R7 P1-09 A & B:
    // One-way push `node_f -> sink_b` (`reverseReachability: 'blocked'`, loss `20` at `25/50` HP, reserve `5`, `oneWayEntryThreshold = 0.2`)
    // where anchor `anchor_k` at `node_k` has **5 parallel** `node_f -> node_k` retreat edges (`ret_1 .. ret_5`, loss `2`),
    // NO `node_k -> node_f` outbound return path, AND a bidirectional side bypass `node_f <-> side_bypass` (loss `2`)!
    // First call MUST immediately trip `logisticsCycleInfeasible: true` (never falling back to `pushOnlyFullCap`!),
    // exclude ALL 5 parallel `node_f -> node_k` retreat edges via uncapped reverse BFS, and recommend `side_bypass`!
    const fiveParallelRetreats = Array.from(
      { length: 5 },
      (_, idx) => makeDeterministicEdge({
        fromNode: 'node_f',
        toNode: 'node_k',
        actionSignature: `ret_parallel_${idx + 1}`,
        lossAmount: 2,
        reverseReachability: 'blocked',
      }),
    )
    const oneWayMissingOutbound5ParState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 25, capacity: 50, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'sink_b',
          actionSignature: 'jump_oneway',
          lossAmount: 20,
          reverseReachability: 'blocked',
        }),
        ...fiveParallelRetreats,
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'side_bypass',
          actionSignature: 'explore_side',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'side_bypass',
          toNode: 'node_f',
          actionSignature: 'return_from_side',
          lossAmount: 2,
        }),
      ],
    })
    const oneWay5ParEval = evaluateHomeostaticLogistics(oneWayMissingOutbound5ParState, {
      currentNode: 'node_f',
      stepIndex: 11,
      proposedAdvance: {
        optionId: 'opt_oneway',
        fromNode: 'node_f',
        toNode: 'sink_b',
        actionSignature: 'jump_oneway',
      },
    })
    expect(oneWay5ParEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(oneWay5ParEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(oneWay5ParEval.decision.recommendedExplorationEdge?.toNode).toBe('side_bypass')

    // 5) R7 P1-10: Reverse-order catalog arrival (`{ usedCount: 2 }` first, then `{ usedCount: 2, baselineUsedCount: 1, usageEvents: [e16] }`
    // or `{ usedCount: 2, usageEvents: [e16] }`) AND same-step catalog + causal attribution idempotence!
    let reverseOrderState = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 10,
      channels: [makeVitalChannel({ current: 40, capacity: 100 })],
      anchors: [
        {
          anchorId: 'late_event_vendor',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'vendor_1' },
          interactionKey: 'use_vendor',
          preconditions: [],
          conversions: [],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 9,
          evidenceRefs: ['ev-0'],
        },
      ],
    })
    reverseOrderState = captureLogisticsCheckpoint(reverseOrderState, {
      checkpointId: 'ckpt_10',
      stepIndex: 10,
    })

    // Step 15: Observe `{ usedCount: 2 }` with NO event log yet (inferred baseline = 2, baselineExplicit = false)
    const afterBareCount2 = adjudicateServiceAnchorInteraction(reverseOrderState, {
      anchorId: 'late_event_vendor',
      interactionDispatched: true,
      interfaceOpened: true,
      observedConversions: [
        {
          conversionId: 'conv_late_log',
          consumes: [],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          usedCount: 2,
        },
        {
          conversionId: 'conv_inferred_late_log',
          consumes: [],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 25 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          usedCount: 2,
        },
      ],
      beforeChannels: reverseOrderState.channels,
      afterChannels: reverseOrderState.channels,
      stepIndex: 15,
    })

    // Step 17: Event log arrives for step 16 (`usedCount: 2` still!) — MUST reconcile to `usedCount = 2, baseline = 1` (NOT `3`!)
    const afterLateEventsArrive = adjudicateServiceAnchorInteraction(afterBareCount2.state, {
      anchorId: 'late_event_vendor',
      interactionDispatched: true,
      interfaceOpened: true,
      observedConversions: [
        {
          conversionId: 'conv_late_log',
          consumes: [],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          usedCount: 2,
          baselineUsedCount: 1,
          usageEvents: [{ timelineEpoch: 1, stepIndex: 16 }],
        },
        {
          conversionId: 'conv_inferred_late_log',
          consumes: [],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 25 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          usedCount: 2,
          usageEvents: [{ timelineEpoch: 1, stepIndex: 16 }],
        },
      ],
      beforeChannels: afterBareCount2.state.channels,
      afterChannels: afterBareCount2.state.channels,
      stepIndex: 17,
    })
    const cExplicit = afterLateEventsArrive.anchor.conversions.find(c => c.conversionId === 'conv_late_log')!
    const cInferred = afterLateEventsArrive.anchor.conversions.find(c => c.conversionId === 'conv_inferred_late_log')!
    expect(cExplicit.usedCount).toBe(2)
    expect(cExplicit.baselineUsedCount).toBe(1)
    expect(cInferred.usedCount).toBe(2)
    expect(cInferred.baselineUsedCount).toBe(1)

    const restoredFromCkpt10 = reconcileLogisticsTimelineEpoch(afterLateEventsArrive.state, {
      timelineEpoch: 2,
      checkpointId: 'ckpt_10',
    })
    const restoredAnchor = getOwnRecordValue(restoredFromCkpt10.anchors, 'late_event_vendor')!
    expect(restoredAnchor.conversions.find(c => c.conversionId === 'conv_late_log')?.usedCount).toBe(1)
    expect(restoredAnchor.conversions.find(c => c.conversionId === 'conv_inferred_late_log')?.usedCount).toBe(1)

    // Same-step catalog + causal attribution idempotence at step 16:
    const sameStepVendorState = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 10,
      channels: [makeVitalChannel({ current: 40, capacity: 100 })],
      anchors: [
        {
          anchorId: 'same_step_vendor',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'vendor_same' },
          interactionKey: 'buy_same',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_same_step',
              consumes: [],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 10,
          evidenceRefs: ['ev-ss'],
        },
      ],
    })
    const sameStepAdj = adjudicateServiceAnchorInteraction(sameStepVendorState, {
      anchorId: 'same_step_vendor',
      interactionDispatched: true,
      observedConversions: [
        {
          conversionId: 'conv_same_step',
          consumes: [],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          usedCount: 1,
          usageEvents: [{ timelineEpoch: 1, stepIndex: 16 }],
        },
      ],
      beforeChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 40, capacity: 100 }),
      },
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 70, capacity: 100 }),
      },
      stepIndex: 16,
    })
    expect(sameStepAdj.anchor.conversions[0]?.usedCount).toBe(1)
    expect(sameStepAdj.anchor.conversions[0]?.usageEvents).toEqual([{ timelineEpoch: 1, stepIndex: 16 }])
  })

  it('r8-i2: guarantees null-prototype safety ("__proto__", "constructor", "toString"), fail-closed multi-entry Record integer-key ordering ("2" vs "1"), and 100% full recursive LogisticsDecision sigma-bijection isomorphism with ZERO stripped fields', () => {
    // 1) Multi-entry `Record` without explicit `registrationOrder` MUST fail closed (preventing V8's `"1"`-before-`"2"` key reordering!),
    // while `Record` with explicit `registrationOrder`, `Map`, and `Array` preserve exact `"2"`-before-`"1"` order!
    const ambiguousAnchorsRecord: Record<string, VerifiedServiceAnchor> = {
      2: makeRepeatableHealAnchor('2', 'node_2'),
      1: makeRepeatableHealAnchor('1', 'node_1'),
    }
    expect(() => createHomeostaticLogisticsState({ anchors: ambiguousAnchorsRecord })).toThrow(/registrationOrder/)

    const explicitRecordWorld2First = createHomeostaticLogisticsState({
      channels: {
        ['__proto__']: { ...makeVitalChannel({ channelId: '__proto__', ownerKey: 'constructor', current: 22, capacity: 100, safetyReserve: 10 }), registrationOrder: 0 },
      },
      anchors: {
        2: { ...makeRepeatableHealAnchor('2', 'node_2', 'effect_verified', ['__proto__']), registrationOrder: 0 },
        1: { ...makeRepeatableHealAnchor('1', 'node_1', 'effect_verified', ['__proto__']), registrationOrder: 1 },
      },
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'toString', toNode: 'node_2', actionSignature: 'go_2', vitalChannelId: '__proto__', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'node_2', toNode: 'toString', actionSignature: 'back_2', vitalChannelId: '__proto__', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'toString', toNode: 'node_1', actionSignature: 'go_1', vitalChannelId: '__proto__', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'node_1', toNode: 'toString', actionSignature: 'back_1', vitalChannelId: '__proto__', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'toString', toNode: 'valueOf', actionSignature: 'push_v', vitalChannelId: '__proto__', lossAmount: 15 }),
        makeDeterministicEdge({ fromNode: 'valueOf', toNode: 'toString', actionSignature: 'ret_v', vitalChannelId: '__proto__', lossAmount: 2 }),
      ],
    })

    // Verify null-prototype dictionaries and zero Object.prototype pollution!
    expect(Object.getPrototypeOf(explicitRecordWorld2First.channels)).toBeNull()
    expect(Object.getPrototypeOf(explicitRecordWorld2First.anchors)).toBeNull()
    expect(Object.getPrototypeOf(explicitRecordWorld2First.routeEdges)).toBeNull()
    expect(Object.getPrototypeOf(explicitRecordWorld2First.cycleHistory)).toBeNull()
    expect(getOwnRecordValue(explicitRecordWorld2First.channels, '__proto__')?.channelId).toBe('__proto__')
    expect(({} as Record<string, unknown>).channelId).toBeUndefined()
    const parsedProtoState = v.parse(HomeostaticLogisticsStateSchema, explicitRecordWorld2First)
    expect(Object.getPrototypeOf(parsedProtoState.channels)).toBeNull()
    expect(getOwnRecordValue(parsedProtoState.channels, '__proto__')?.channelId).toBe('__proto__')

    // Verify Map input ALSO preserves `"2"` before `"1"` and `"__proto__"`!
    const mapAnchors2First = new Map<string, VerifiedServiceAnchor>([
      ['2', makeRepeatableHealAnchor('2', 'node_2', 'effect_verified', ['__proto__'])],
      ['1', makeRepeatableHealAnchor('1', 'node_1', 'effect_verified', ['__proto__'])],
    ])
    const mapWorld2First = createHomeostaticLogisticsState({
      channels: new Map([
        ['__proto__', makeVitalChannel({ channelId: '__proto__', ownerKey: 'constructor', current: 22, capacity: 100, safetyReserve: 10 })],
      ]),
      anchors: mapAnchors2First,
      routeEdges: explicitRecordWorld2First.routeEdges,
    })

    const evalRecord2First = evaluateHomeostaticLogistics(explicitRecordWorld2First, {
      currentNode: 'toString',
      stepIndex: 12,
      proposedAdvance: {
        optionId: 'opt_p',
        fromNode: 'toString',
        toNode: 'valueOf',
        actionSignature: 'push_v',
      },
      frontierContext: {
        campaignId: 'camp::__proto__',
        timelineEpoch: 0,
        parentGoalId: 'goal::constructor',
        activeObjectiveId: 'obj::2->1',
        linkedLeadIds: ['lead::unanchored'],
        frontierFingerprint: 'fp::"quoted"',
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'toString' }],
        remainingActiveBudget: 12,
        progressEvidenceRefs: ['ref::1'],
      },
    })
    const evalMap2First = evaluateHomeostaticLogistics(mapWorld2First, {
      currentNode: 'toString',
      stepIndex: 12,
      proposedAdvance: {
        optionId: 'opt_p',
        fromNode: 'toString',
        toNode: 'valueOf',
        actionSignature: 'push_v',
      },
      frontierContext: {
        campaignId: 'camp::__proto__',
        timelineEpoch: 0,
        parentGoalId: 'goal::constructor',
        activeObjectiveId: 'obj::2->1',
        linkedLeadIds: ['lead::unanchored'],
        frontierFingerprint: 'fp::"quoted"',
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'toString' }],
        remainingActiveBudget: 12,
        progressEvidenceRefs: ['ref::1'],
      },
    })
    expect(evalRecord2First.decision).toEqual(evalMap2First.decision)
    expect(evalRecord2First.decision.selectedAnchorId).toBe('2')

    // 2) Full recursive `LogisticsDecision` sigma-bijection mapper (ZERO stripped fields — maps `reason`, `bookmarkId`, `bookmark.reason`,
    // `cycleSignature`, `plannedRoute`, `recommendedExplorationEdge`, `resumedBookmark`, and every nested string/array/object!).
    const deepApplyRenaming = (value: unknown, sigma: ReadonlyMap<string, string>): unknown => {
      if (typeof value === 'string') {
        if (sigma.has(value))
          return sigma.get(value)!

        const trimmed = value.trim()
        if (
          (trimmed.startsWith('[') && trimmed.endsWith(']'))
          || (trimmed.startsWith('{') && trimmed.endsWith('}'))
        ) {
          try {
            const parsedJson: unknown = JSON.parse(value)
            return JSON.stringify(deepApplyRenaming(parsedJson, sigma))
          }
          catch {
            // Fall through to embedded JSON-quoted token replacement in prose strings
          }
        }

        return value.replace(/"(?:\\.|[^"\\])*"/g, (quotedToken) => {
          try {
            const decoded: unknown = JSON.parse(quotedToken)
            if (typeof decoded === 'string') {
              const transformed = deepApplyRenaming(decoded, sigma)
              return JSON.stringify(transformed)
            }
          }
          catch {
            return quotedToken
          }
          return quotedToken
        })
      }

      if (Array.isArray(value))
        return value.map(item => deepApplyRenaming(item, sigma))

      if (typeof value === 'object' && value !== null) {
        const proto = Object.getPrototypeOf(value)
        const out = proto === null
          ? createNullProtoRecord<unknown>()
          : ({} as Record<string, unknown>)
        for (const [k, vItem] of entriesOwnRecord(value as Record<string, unknown>)) {
          const mappedKey = sigma.get(k) ?? k
          setOwnRecordValue(out, mappedKey, deepApplyRenaming(vItem, sigma))
        }
        return out
      }

      return value
    }

    // Adverse permutation swapping `"2" <-> "1"`, `"__proto__" <-> "constructor"`, `"toString" <-> "unanchored"`,
    // `"valueOf" <-> "a::b->c"`, plus embedded quotes, colons, and arrows!
    const adversePairs: ReadonlyArray<[string, string]> = [
      ['2', '1'],
      ['1', '2'],
      ['node_2', 'node_1'],
      ['node_1', 'node_2'],
      ['go_2', 'go_1'],
      ['go_1', 'go_2'],
      ['back_2', 'back_1'],
      ['back_1', 'back_2'],
      ['__proto__', 'constructor'],
      ['constructor', '__proto__'],
      ['toString', 'unanchored'],
      ['unanchored', 'toString'],
      ['valueOf', 'a::b->c'],
      ['a::b->c', 'valueOf'],
      ['push_v', 'act::"quoted"->1'],
      ['act::"quoted"->1', 'push_v'],
      ['ret_v', 'ret::2->unanchored'],
      ['ret::2->unanchored', 'ret_v'],
      ['camp::__proto__', 'camp::1->2'],
      ['camp::1->2', 'camp::__proto__'],
      ['goal::constructor', 'goal::unanchored'],
      ['goal::unanchored', 'goal::constructor'],
      ['obj::2->1', 'obj::__proto__'],
      ['obj::__proto__', 'obj::2->1'],
      ['lead::unanchored', 'lead::constructor'],
      ['lead::constructor', 'lead::unanchored'],
      ['fp::"quoted"', 'fp::a::b'],
      ['fp::a::b', 'fp::"quoted"'],
      ['ref::1', 'ref::2'],
      ['ref::2', 'ref::1'],
      ['cap-v1', 'cap::__proto__'],
      ['cap::__proto__', 'cap-v1'],
      ['route-v1', 'route::unanchored'],
      ['route::unanchored', 'route-v1'],
    ]
    const sigma = new Map<string, string>(adversePairs)
    const m = (id: string): string => sigma.get(id) ?? id

    // Build renamed World B (`sigma(S)`) where anchor `'1'` has `registrationOrder: 0` and `'2'` has `registrationOrder: 1`!
    const renamedWorld = createHomeostaticLogisticsState({
      capabilityVersion: m('cap-v1'),
      routeConditionVersion: m('route-v1'),
      channels: {
        [m('__proto__')]: {
          ...makeVitalChannel({
            channelId: m('__proto__'),
            ownerKey: m('constructor'),
            current: 22,
            capacity: 100,
            safetyReserve: 10,
          }),
          registrationOrder: 0,
        },
      },
      anchors: {
        [m('2')]: {
          ...makeRepeatableHealAnchor(m('2'), m('node_2'), 'effect_verified', [m('__proto__')]),
          registrationOrder: 0,
        },
        [m('1')]: {
          ...makeRepeatableHealAnchor(m('1'), m('node_1'), 'effect_verified', [m('__proto__')]),
          registrationOrder: 1,
        },
      },
      routeEdges: [
        makeDeterministicEdge({ fromNode: m('toString'), toNode: m('node_2'), actionSignature: m('go_2'), vitalChannelId: m('__proto__'), lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: m('node_2'), toNode: m('toString'), actionSignature: m('back_2'), vitalChannelId: m('__proto__'), lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: m('toString'), toNode: m('node_1'), actionSignature: m('go_1'), vitalChannelId: m('__proto__'), lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: m('node_1'), toNode: m('toString'), actionSignature: m('back_1'), vitalChannelId: m('__proto__'), lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: m('toString'), toNode: m('valueOf'), actionSignature: m('push_v'), vitalChannelId: m('__proto__'), lossAmount: 15 }),
        makeDeterministicEdge({ fromNode: m('valueOf'), toNode: m('toString'), actionSignature: m('ret_v'), vitalChannelId: m('__proto__'), lossAmount: 2 }),
      ],
    })

    const evalRenamed = evaluateHomeostaticLogistics(renamedWorld, {
      currentNode: m('toString'),
      stepIndex: 12,
      proposedAdvance: {
        optionId: 'opt_p',
        fromNode: m('toString'),
        toNode: m('valueOf'),
        actionSignature: m('push_v'),
      },
      frontierContext: {
        campaignId: m('camp::__proto__'),
        timelineEpoch: 0,
        parentGoalId: m('goal::constructor'),
        activeObjectiveId: m('obj::2->1'),
        linkedLeadIds: [m('lead::unanchored')],
        frontierFingerprint: m('fp::"quoted"'),
        resumePredicates: [{ kind: 'scene_matches', prefixOrExact: m('toString') }],
        remainingActiveBudget: 12,
        progressEvidenceRefs: [m('ref::1')],
      },
    })

    // FULL RECURSIVE `LogisticsDecision` equality — ZERO omitted fields (includes `reason`, `bookmark.bookmarkId`, `bookmark.reason`, etc.)!
    expect(evalRenamed.decision.selectedAnchorId).toBe('1')
    expect(deepApplyRenaming(evalRecord2First.decision, sigma)).toEqual(evalRenamed.decision)

    // Also test full recursive isomorphism across `resume_frontier` (after healing at the selected anchor)
    // AND `conserve_and_seek_anchor` (`logisticsCycleInfeasible: true` on fatal push)!
    const healedOrig = observeAndDecayResourceChannels(evalRecord2First.state, {
      stepIndex: 13,
      observations: [{ channelId: '__proto__', value: 100, capacity: 100 }],
    })
    const healedRenamed = observeAndDecayResourceChannels(evalRenamed.state, {
      stepIndex: 13,
      observations: [{ channelId: m('__proto__'), value: 100, capacity: 100 }],
    })
    const resumeOrig = evaluateHomeostaticLogistics(healedOrig, {
      currentNode: 'node_2',
      stepIndex: 14,
      nextFrontierPush: {
        optionId: 'opt_p',
        fromNode: 'toString',
        toNode: 'valueOf',
        actionSignature: 'push_v',
      },
    })
    const resumeRenamed = evaluateHomeostaticLogistics(healedRenamed, {
      currentNode: m('node_2'),
      stepIndex: 14,
      nextFrontierPush: {
        optionId: 'opt_p',
        fromNode: m('toString'),
        toNode: m('valueOf'),
        actionSignature: m('push_v'),
      },
    })
    expect(resumeOrig.decision.mode).toBe('resume_frontier')
    expect(deepApplyRenaming(resumeOrig.decision, sigma)).toEqual(resumeRenamed.decision)

    const infeasibleOrig = evaluateHomeostaticLogistics(explicitRecordWorld2First, {
      currentNode: 'toString',
      stepIndex: 15,
      proposedAdvance: {
        optionId: 'opt_fatal',
        fromNode: 'toString',
        toNode: 'valueOf',
        actionSignature: 'push_v',
        estimatedLossSamples: [[{ channelId: '__proto__', amount: 200 }]],
      },
    })
    const infeasibleRenamed = evaluateHomeostaticLogistics(renamedWorld, {
      currentNode: m('toString'),
      stepIndex: 15,
      proposedAdvance: {
        optionId: 'opt_fatal',
        fromNode: m('toString'),
        toNode: m('valueOf'),
        actionSignature: m('push_v'),
        estimatedLossSamples: [[{ channelId: m('__proto__'), amount: 200 }]],
      },
    })
    expect(infeasibleOrig.decision.logisticsCycleInfeasible).toBe(true)
    expect(deepApplyRenaming(infeasibleOrig.decision, sigma)).toEqual(infeasibleRenamed.decision)
  })

  it('r9-p0: enforces IEEE-754 binary64 half-ULP rational quantile boundaries (5/13, 5/12, 0.2 vs 0.2000000000000001), unified <= 4096 vs > 4096 survival group fatality, confirmed mandatory 2-of-2 group precedence, and terminal_risk stock critical evaluation', () => {
    // 1) P0-02 Counterexample A:
    // Exact IEEE-754 binary64 half-ULP lower boundary `f_low(fl(p / q))` catches `5 / 13` (`0.38461538461538464`),
    // `5 / 12`, and `640 / 3200 = 0.2`, while rejecting `4 / 13`, `4 / 12`, and `640 / 3200` at `0.2000000000000001`!
    const fiveOfThirteenValues = [
      ...Array.from({ length: 5 }, () => -0.5),
      ...Array.from({ length: 8 }, () => 0.8),
    ]
    const fourOfThirteenValues = [
      ...Array.from({ length: 4 }, () => -0.5),
      ...Array.from({ length: 9 }, () => 0.8),
    ]
    expect(computeEmpiricalLowerQuantile(fiveOfThirteenValues, 5 / 13)).toBe(-0.5)
    expect(computeEmpiricalLowerQuantile(fourOfThirteenValues, 5 / 13)).toBe(0.8)

    const fiveOfTwelveValues = [
      ...Array.from({ length: 5 }, () => -0.5),
      ...Array.from({ length: 7 }, () => 0.8),
    ]
    const fourOfTwelveValues = [
      ...Array.from({ length: 4 }, () => -0.5),
      ...Array.from({ length: 8 }, () => 0.8),
    ]
    expect(computeEmpiricalLowerQuantile(fiveOfTwelveValues, 5 / 12)).toBe(-0.5)
    expect(computeEmpiricalLowerQuantile(fourOfTwelveValues, 5 / 12)).toBe(0.8)

    const buildThirteenSampleState = (fatalCount: number, useExplicitRational = false) => {
      const samples: ResourceAmount[][] = Array.from(
        { length: 13 },
        (_, idx) => (idx < fatalCount ? [{ channelId: 'unit_alpha:vital_channel', amount: 100 }] : []),
      )
      const st = createHomeostaticLogisticsState({
        thresholds: {
          riskQuantileAlpha: useExplicitRational ? 0.39 : 5 / 13,
          ...(useExplicitRational
            ? { riskQuantileAlphaRational: { numerator: 5, denominator: 13 } }
            : {}),
        },
        channels: [makeVitalChannel({ current: 80, capacity: 100, safetyReserve: 10 })],
        anchors: [makeRepeatableHealAnchor('anchor_home', 'node_a')],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'push_13',
            contextKey: 'default',
            traversalCount: 13,
            successfulArrivalCount: 13,
            durationSamples: Array.from({ length: 13 }, () => 1),
            resourceLossSamples: samples,
            outcomeSamples: Array.from({ length: 13 }, () => 'encounter' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-13'],
          },
          makeDeterministicEdge({
            fromNode: 'node_b',
            toNode: 'node_a',
            actionSignature: 'ret_13',
            lossAmount: 1,
          }),
        ],
      })
      return evaluateHomeostaticLogistics(st, {
        currentNode: 'node_a',
        stepIndex: 10,
        proposedAdvance: {
          optionId: 'opt_13',
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'push_13',
          contextKey: 'default',
        },
      })
    }

    const res5of13 = buildThirteenSampleState(5)
    expect(res5of13.decision.mode).not.toBe('normal')
    expect(res5of13.decision.preemptActiveObjective).toBe(true)

    const res5of13Explicit = buildThirteenSampleState(5, true)
    expect(res5of13Explicit.decision.mode).not.toBe('normal')
    expect(res5of13Explicit.decision.preemptActiveObjective).toBe(true)

    const res4of13 = buildThirteenSampleState(4)
    expect(res4of13.decision.mode).toBe('normal')
    expect(res4of13.decision.preemptActiveObjective).toBe(false)

    // `640 / 3200 = 0.2` across `32 * 25 * 4 = 3200` outcomes: fatal at `0.2`, NOT fatal at `0.2000000000000001`!
    const build3200TailEval = (alphaVal: number) => {
      const src32: ResourceAmount[][] = Array.from(
        { length: 32 },
        (_, idx) => [{ channelId: 'unit_z:vital', amount: 0.001 * (idx + 1) }],
      )
      const src25: ResourceAmount[][] = Array.from(
        { length: 25 },
        (_, idx) => (idx < 5
          ? [{ channelId: 'unit_x:vital', amount: 50 }]
          : [{ channelId: 'unit_y:vital', amount: 0.001 * (idx + 1) }]),
      )
      const src4: ResourceAmount[][] = [
        [{ channelId: 'unit_y:vital', amount: 0.1 }],
        [{ channelId: 'unit_y:vital', amount: 0.2 }],
        [{ channelId: 'unit_y:vital', amount: 0.3 }],
        [],
      ]
      const st = createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: alphaVal },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 50, capacity: 100, safetyReserve: 5 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 90, capacity: 100, safetyReserve: 5 }),
          makeVitalChannel({ channelId: 'unit_z:vital', ownerKey: 'unit_z', current: 90, capacity: 100, safetyReserve: 5 }),
        ],
        anchors: [
          makeRepeatableHealAnchor('anchor_all', 'node_a', 'effect_verified', [
            'unit_x:vital',
            'unit_y:vital',
            'unit_z:vital',
          ]),
        ],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'step_3200',
            contextKey: 'default',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: src32,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-32'],
          },
          makeDeterministicEdge({
            fromNode: 'node_b',
            toNode: 'node_a',
            actionSignature: 'ret_b_a',
            vitalChannelId: 'unit_z:vital',
            lossAmount: 0,
          }),
        ],
      })
      return evaluateHomeostaticLogistics(st, {
        currentNode: 'node_a',
        stepIndex: 10,
        proposedAdvance: {
          optionId: 'prop_3200',
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'step_3200',
          contextKey: 'default',
          estimatedLossSamples: src25,
        },
        candidateUnexploredExits: [
          {
            actionSignature: 'step_3200',
            toNode: 'node_b',
            contextKey: 'default',
            estimatedLossSamples: src4,
          },
        ],
      })
    }

    const atExactPointTwo = build3200TailEval(0.2)
    expect(atExactPointTwo.decision.mode).not.toBe('normal')
    expect(atExactPointTwo.decision.preemptActiveObjective).toBe(true)

    const atSlightlyAbovePointTwo = build3200TailEval(0.2000000000000001)
    expect(atSlightlyAbovePointTwo.decision.mode).toBe('normal')
    expect(atSlightlyAbovePointTwo.decision.preemptActiveObjective).toBe(false)

    // 2) P0-02 Counterexample B:
    // Paired `<= 4096` (`20 * 20 * 5 = 2000` outcomes) vs `> 4096` (`32 * 32 * 5 = 5120` outcomes) with identical
    // survival risk on `1-of-2 [unit_x:vital, unit_y:vital]` (`X = 20`, Step 1 `20%` `-10`, Step 2 deterministic `-10`,
    // `Y = 100` always alive): BOTH MUST agree that depleting initially-positive `X` to `0` is fatal!
    const buildPairedOverflowVerdict = (fanoutCount: number) => {
      const fanoutZ: ResourceAmount[][] = Array.from(
        { length: fanoutCount },
        (_, idx) => [{ channelId: 'unit_z:vital', amount: 0.001 * (idx + 1) }],
      )
      const fanoutY: ResourceAmount[][] = Array.from(
        { length: fanoutCount },
        (_, idx) => [{ channelId: 'unit_y:vital', amount: 0.001 * (idx + 1) }],
      )
      const step1X: ResourceAmount[][] = [
        [{ channelId: 'unit_x:vital', amount: 10 }],
        [{ channelId: 'unit_x:vital', amount: 0.1 }],
        [{ channelId: 'unit_x:vital', amount: 0.2 }],
        [{ channelId: 'unit_x:vital', amount: 0.3 }],
        [],
      ]
      const st = createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 100, safetyReserve: 5 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 100, capacity: 100, safetyReserve: 5 }),
          makeVitalChannel({ channelId: 'unit_z:vital', ownerKey: 'unit_z', current: 100, capacity: 100, safetyReserve: 5 }),
        ],
        capabilityRequirements: [
          {
            groupId: 'pair_1_of_2_xy',
            channelIds: ['unit_x:vital', 'unit_y:vital'],
            minSatisfiedCount: 1,
          },
        ],
        anchors: [
          makeRepeatableHealAnchor('anchor_pair', 'node_a', 'effect_verified', [
            'unit_x:vital',
            'unit_y:vital',
            'unit_z:vital',
          ]),
        ],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'push_fanout',
            contextKey: 'default',
            traversalCount: fanoutCount,
            successfulArrivalCount: fanoutCount,
            durationSamples: Array.from({ length: fanoutCount }, () => 1),
            resourceLossSamples: fanoutZ,
            outcomeSamples: Array.from({ length: fanoutCount }, () => 'encounter' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-fz'],
          },
          makeDeterministicEdge({
            fromNode: 'node_b',
            toNode: 'node_a',
            actionSignature: 'ret_minus_10_x',
            vitalChannelId: 'unit_x:vital',
            lossAmount: 10,
          }),
        ],
      })
      return evaluateHomeostaticLogistics(st, {
        currentNode: 'node_a',
        stepIndex: 12,
        proposedAdvance: {
          optionId: 'opt_fanout',
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'push_fanout',
          contextKey: 'default',
          estimatedLossSamples: fanoutY,
        },
        candidateUnexploredExits: [
          {
            actionSignature: 'push_fanout',
            toNode: 'node_b',
            contextKey: 'default',
            estimatedLossSamples: step1X,
          },
        ],
      })
    }

    const under4096Res = buildPairedOverflowVerdict(20) // 20 * 20 * 5 = 2000 <= 4096
    const over4096Res = buildPairedOverflowVerdict(32) // 32 * 32 * 5 = 5120 > 4096
    expect(under4096Res.decision.mode).toBe(over4096Res.decision.mode)
    expect(under4096Res.decision.preemptActiveObjective).toBe(true)
    expect(over4096Res.decision.preemptActiveObjective).toBe(true)

    // 3) P0-03: Confirmed mandatory group `2-of-2 [A, D]` overlapping with substitutable `1-of-2 [A, B]`
    // (`A = 30 -> 11, B = 100 -> 100, D = 10 -> 50`): `A` MUST keep per-member protection across field, shop, and chain!
    const mandatoryOverlapState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_a:vital', ownerKey: 'unit_a', current: 30, capacity: 100, safetyReserve: 10 }),
        makeVitalChannel({ channelId: 'unit_b:vital', ownerKey: 'unit_b', current: 100, capacity: 100, safetyReserve: 10 }),
        makeVitalChannel({ channelId: 'unit_d:vital', ownerKey: 'unit_d', current: 10, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'bag:coin',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'coins',
          estimate: { lower: 5, upper: 5, capacity: 20, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-c'],
          lastObservedAt: 5,
        },
        {
          channelId: 'bag:herb',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'herbs',
          estimate: { lower: 0, upper: 0, capacity: 10, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-h'],
          lastObservedAt: 5,
        },
      ],
      capabilityRequirements: [
        { groupId: 'confirmed_mandatory_2of2', channelIds: ['unit_a:vital', 'unit_d:vital'], minSatisfiedCount: 2 },
        { groupId: 'substitutable_1of2', channelIds: ['unit_a:vital', 'unit_b:vital'], minSatisfiedCount: 1 },
      ],
      fieldConversions: [
        {
          conversionId: 'drain_a_for_d',
          consumes: [{ channelId: 'unit_a:vital', amount: 19 }],
          produces: [{ channelId: 'unit_d:vital', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
        {
          conversionId: 'herb_plus_a_for_d',
          consumes: [
            { channelId: 'bag:herb', amount: 1 },
            { channelId: 'unit_a:vital', amount: 19 },
          ],
          produces: [{ channelId: 'unit_d:vital', amount: 40 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
      anchors: [
        {
          anchorId: 'shop_direct_mandatory_drain',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'shop_m1' },
          interactionKey: 'trade_m1',
          preconditions: [],
          conversions: [
            {
              conversionId: 'buy_d_with_a',
              consumes: [{ channelId: 'unit_a:vital', amount: 19 }],
              produces: [{ channelId: 'unit_d:vital', amount: 40 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-m1'],
        },
        {
          anchorId: 'shop_chain_mandatory_drain',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'shop_m2' },
          interactionKey: 'trade_m2',
          preconditions: [],
          conversions: [
            {
              conversionId: 'buy_herb_with_coin',
              consumes: [{ channelId: 'bag:coin', amount: 1 }],
              produces: [{ channelId: 'bag:herb', amount: 1 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-m2'],
        },
      ],
    })

    const mandatoryOverlapEval = evaluateHomeostaticLogistics(mandatoryOverlapState, {
      currentNode: 'camp_node',
      stepIndex: 10,
    })
    expect(mandatoryOverlapEval.decision.recommendedFieldConversionId).toBeUndefined()
    expect(
      isAnchorServiceableForDeficit(
        getOwnRecordValue(mandatoryOverlapState.anchors, 'shop_direct_mandatory_drain')!,
        mandatoryOverlapState,
        ['unit_d:vital'],
      ),
    ).toBe(false)
    expect(
      isAnchorServiceableForDeficit(
        getOwnRecordValue(mandatoryOverlapState.anchors, 'shop_chain_mandatory_drain')!,
        mandatoryOverlapState,
        ['unit_d:vital'],
      ),
    ).toBe(false)

    // 4) Extra P0: Sole `{ role: 'stock', depletionEffect: 'terminal_risk', refreshScope: 'persistent' }` channel
    // at balance `1` facing deterministic `-1` push loss MUST NOT bypass safety evaluation with `mode: 'normal', safetyMargin: 1`!
    const terminalStockState = createHomeostaticLogisticsState({
      channels: [
        {
          channelId: 'supply:core_cell',
          ownerKey: 'rig_alpha',
          role: 'stock',
          unitKey: 'cells',
          estimate: { lower: 1, upper: 1, capacity: 10, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'terminal_risk',
          evidenceRefs: ['ev-cell'],
          lastObservedAt: 1,
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'station_a',
          toNode: 'void_b',
          actionSignature: 'burn_cell',
          vitalChannelId: 'supply:core_cell',
          lossAmount: 1,
        }),
      ],
    })
    const terminalStockEval = evaluateHomeostaticLogistics(terminalStockState, {
      currentNode: 'station_a',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'opt_burn',
        fromNode: 'station_a',
        toNode: 'void_b',
        actionSignature: 'burn_cell',
      },
    })
    expect(terminalStockEval.decision.mode).not.toBe('normal')
    expect(terminalStockEval.decision.preemptActiveObjective).toBe(true)
    expect(terminalStockEval.decision.safetyMargin).not.toBe(1)
  })

  it('r9-p1: enforces stochastic hop-by-hop runningBalances physical veto, universal entry self-loop & scoped corridor legality, pre-insufficient_evidence one-way missing-outbound fuse, explicit zero-baseline & duplicate-transaction idempotency, and safe-integer registrationOrder', () => {
    // 1) P1-07: Stochastic hop-by-hop `runningBalances` veto (`X = 18, reserve = 5, alpha = 0.2`,
    // `A -> S: [10, 0, 0, 0, 0]`, `S -> K @ctx_new: [1, 1, 1, 1, 1]`, `S -> K @ctx_old: [9, 1, 1, 1, 1]`):
    // Joint independent probability of `10 + 9 = 19` is `4% < 20%`, but hop-by-hop conservative balance
    // after `A -> S` is `18 - 10 = 8`, and `8 - 9 = -1 <= 0` on `S -> K @ctx_old` MUST veto the 2-hop retreat!
    const fiveSampleEdge = (
      fromNode: string,
      toNode: string,
      actionSignature: string,
      contextKey: string,
      losses: readonly number[],
    ): RouteEdgeEvidenceInput => ({
      fromNode,
      toNode,
      actionSignature,
      contextKey,
      traversalCount: 5,
      successfulArrivalCount: 5,
      durationSamples: [1, 1, 1, 1, 1],
      resourceLossSamples: losses.map(amt =>
        amt > 0 ? [{ channelId: 'unit_alpha:vital_channel', amount: amt }] : [],
      ),
      outcomeSamples: ['encounter', 'clean', 'clean', 'clean', 'clean'],
      reverseReachability: 'verified',
      prerequisites: [],
      evidenceRefs: [`ev-${fromNode}-${toNode}-${contextKey}`],
    })

    const stochasticMultiHopVetoState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2 },
      channels: [makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        fiveSampleEdge('node_a', 'node_s', 'step_as', 'ctx_new', [10, 0, 0, 0, 0]),
        fiveSampleEdge('node_s', 'node_k', 'step_sk', 'ctx_new', [1, 1, 1, 1, 1]),
        fiveSampleEdge('node_s', 'node_k', 'step_sk', 'ctx_old', [9, 1, 1, 1, 1]),
        fiveSampleEdge('node_k', 'node_a', 'step_ka', 'ctx_new', [0, 0, 0, 0, 0]),
        fiveSampleEdge('node_a', 'node_front', 'push_front', 'ctx_new', [15, 15, 15, 15, 15]),
        fiveSampleEdge('node_front', 'node_a', 'ret_front', 'ctx_new', [1, 1, 1, 1, 1]),
      ],
    })
    const stochasticVetoEval = evaluateHomeostaticLogistics(stochasticMultiHopVetoState, {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'opt_front',
        fromNode: 'node_a',
        toNode: 'node_front',
        actionSignature: 'push_front',
        contextKey: 'ctx_new',
      },
    })
    expect(stochasticVetoEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(stochasticVetoEval.decision.plannedRoute).toBeUndefined()

    // 2) P1-08:
    // (a) Unbookmarked, healthy (`100/100`), unanchored live self-loop `M -> M` with `0` loss MUST preempt (`mode !== 'normal'`, `crossedIrreversibleBoundary: false`)!
    const unbookmarkedSelfLoopState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_next',
          actionSignature: 'step_forward',
          lossAmount: 2,
        }),
      ],
    })
    const selfLoopEval = evaluateHomeostaticLogistics(unbookmarkedSelfLoopState, {
      currentNode: 'node_m',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'illegal_self_loop',
        fromNode: 'node_m',
        toNode: 'node_m',
        actionSignature: 'spin_in_place',
        estimatedLossSamples: [[]],
      },
    })
    expect(selfLoopEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(selfLoopEval.decision.preemptActiveObjective).toBe(true)
    expect(selfLoopEval.decision.crossedIrreversibleBoundary).toBe(false)
    expect(selfLoopEval.decision.recommendedExplorationEdge?.toNode).toBe('node_next')

    // (b) Emergency bookmark persists `originAnchorIds` & `originAnchorNodeIds` of a `single_use` anchor
    // so after it becomes `'exhausted'`, `node_f -> node_m` corridor backtrack is still excluded, while an
    // unrelated `interface_verified` shop beyond `node_f` (`node_f <-> forward_n2 <-> shop_2`) does NOT block `node_f -> forward_n2`!
    const emergencyOriginSeedState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 1, capacity: 100, safetyReserve: 25 }),
        {
          channelId: 'bag:gold',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'gold',
          estimate: { lower: 100, upper: 100, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-g'],
          lastObservedAt: 1,
        },
      ],
      anchors: [
        {
          anchorId: 'shrine_single_k',
          verification: 'effect_verified',
          availability: 'single_use',
          scope: { sceneKey: 'node_k' },
          interactionKey: 'use_shrine',
          preconditions: [],
          conversions: [],
          verifiedCoveredChannelIds: ['unit_alpha:vital_channel'],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-sh'],
        },
        {
          anchorId: 'unrelated_forward_shop',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'shop_2' },
          interactionKey: 'open_shop_2',
          preconditions: [],
          conversions: [
            {
              conversionId: 'buy_misc_gold',
              consumes: [{ channelId: 'bag:gold', amount: 10 }],
              produces: [{ channelId: 'bag:gold', amount: 15 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-s2'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_m', actionSignature: 'f_to_m', lossAmount: 0 }),
        makeDeterministicEdge({ fromNode: 'node_m', toNode: 'node_k', actionSignature: 'm_to_k', lossAmount: 0 }),
        makeDeterministicEdge({ fromNode: 'node_k', toNode: 'node_m', actionSignature: 'k_to_m', lossAmount: 0 }),
        makeDeterministicEdge({ fromNode: 'node_m', toNode: 'node_f', actionSignature: 'm_to_f', lossAmount: 0 }),
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'forward_n2', actionSignature: 'f_to_n2', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'forward_n2', toNode: 'node_f', actionSignature: 'n2_to_f', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'forward_n2', toNode: 'shop_2', actionSignature: 'n2_to_s2', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'shop_2', toNode: 'forward_n2', actionSignature: 's2_to_n2', lossAmount: 2 }),
      ],
    })
    const emergencyDecision = evaluateHomeostaticLogistics(emergencyOriginSeedState, {
      currentNode: 'node_f',
      stepIndex: 8,
    })
    expect(emergencyDecision.decision.mode).toBe('emergency_survival')
    expect(emergencyDecision.state.activeBookmark?.originAnchorIds).toEqual(['shrine_single_k'])
    expect(emergencyDecision.state.activeBookmark?.originAnchorNodeIds).toEqual(['node_k'])

    const afterSingleUseExhausted = adjudicateServiceAnchorInteraction(emergencyDecision.state, {
      anchorId: 'shrine_single_k',
      interactionDispatched: true,
      beforeChannels: emergencyDecision.state.channels,
      afterChannels: {
        ...emergencyDecision.state.channels,
        'unit_alpha:vital_channel': makeVitalChannel({ current: 35, capacity: 100, safetyReserve: 25 }),
      },
      stepIndex: 9,
    })
    expect(afterSingleUseExhausted.anchor.verification).toBe('exhausted')
    const partiallyRecoveredState = observeAndDecayResourceChannels(afterSingleUseExhausted.state, {
      stepIndex: 9,
      observations: [{ channelId: 'unit_alpha:vital_channel', value: 35, capacity: 100 }],
    })
    const atFrontierAfterExhaust = evaluateHomeostaticLogistics(partiallyRecoveredState, {
      currentNode: 'node_f',
      stepIndex: 10,
      nextFrontierPush: {
        optionId: 'opt_forward_n2',
        fromNode: 'node_f',
        toNode: 'forward_n2',
        actionSignature: 'f_to_n2',
      },
    })
    // Corridor `node_m` from exhausted `node_k` is still excluded, while genuine forward `forward_n2` (leading toward unrelated `shop_2`) is NOT misclassified as corridor!
    expect(atFrontierAfterExhaust.decision.recommendedExplorationEdge?.toNode).toBe('forward_n2')

    // 3) P1-09: Unmeasured one-way push `node_f -> sink_b` (`pushOnlyCurrent = insufficient_evidence`, `retAfterPush = unreachable`)
    // with 5 parallel `node_f -> node_k` retreat edges and missing `node_k -> node_f` MUST immediately trip `logisticsCycleInfeasible: true`,
    // keep `safetyMargin: 'unknown'`, exclude all 5 `node_f -> node_k` retreats, and recommend `side_bypass`!
    const fiveParallelDeadRetreats = Array.from(
      { length: 5 },
      (_, idx) => makeDeterministicEdge({
        fromNode: 'node_f',
        toNode: 'node_k',
        actionSignature: `dead_ret_${idx + 1}`,
        lossAmount: 1,
        reverseReachability: 'blocked',
      }),
    )
    const unmeasuredOneWayNoOutboundState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 25, capacity: 50, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        {
          fromNode: 'node_f',
          toNode: 'sink_b',
          actionSignature: 'unmeasured_jump',
          contextKey: 'region_default',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: ['clean'],
          reverseReachability: 'blocked',
          prerequisites: [],
          evidenceRefs: ['ev-unm-oneway'],
        },
        ...fiveParallelDeadRetreats,
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'side_bypass',
          actionSignature: 'go_side',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'side_bypass',
          toNode: 'node_f',
          actionSignature: 'back_side',
          lossAmount: 2,
        }),
      ],
    })
    const unmeasuredOneWayEval = evaluateHomeostaticLogistics(unmeasuredOneWayNoOutboundState, {
      currentNode: 'node_f',
      stepIndex: 11,
      proposedAdvance: {
        optionId: 'opt_unm_jump',
        fromNode: 'node_f',
        toNode: 'sink_b',
        actionSignature: 'unmeasured_jump',
        contextKey: 'region_default',
      },
    })
    expect(unmeasuredOneWayEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(unmeasuredOneWayEval.decision.safetyMargin).toBe('unknown')
    expect(unmeasuredOneWayEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(unmeasuredOneWayEval.decision.recommendedExplorationEdge?.toNode).toBe('side_bypass')

    // 4) P1-10 + Extra P1:
    // (a) Unsafe `registrationOrder = 2 ** 53` (and `Number.MAX_SAFE_INTEGER`) MUST fail closed immediately with zero infinite loop!
    expect(() =>
      createHomeostaticLogisticsState({
        channels: [
          { ...makeVitalChannel({ channelId: 'ch_big', current: 50 }), registrationOrder: 2 ** 53 },
          makeVitalChannel({ channelId: 'ch_next', current: 50 }),
        ],
      }),
    ).toThrow(/registrationOrder/)
    expect(() =>
      createHomeostaticLogisticsState({
        channels: {
          ch_single_unsafe: { ...makeVitalChannel({ channelId: 'ch_single_unsafe', current: 50 }), registrationOrder: 2 ** 53 },
        },
      }),
    ).toThrow(/registrationOrder/)

    // (b) Explicit zero baseline (`baselineUsedCount: 0, usedCount: 0`) + init duplicate event dedup + catalog refresh `{ usedCount: 1 }`
    // + late event `{ baselineUsedCount: 0, usedCount: 1, usageEvents: [e16] }` + duplicate transaction `successfulUses` idempotence + rollback to `0`!
    let zeroBaseState = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 10,
      channels: [makeVitalChannel({ current: 40, capacity: 100 })],
      fieldConversions: [
        {
          conversionId: 'init_dup_events_conv',
          consumes: [],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 10 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          baselineUsedCount: 0,
          usageEvents: [
            { timelineEpoch: 1, stepIndex: 9 },
            { timelineEpoch: 1, stepIndex: 9 },
          ],
        },
      ],
      anchors: [
        {
          anchorId: 'zero_base_vendor',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'vendor_z' },
          interactionKey: 'use_vendor_z',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_zero_explicit',
              consumes: [],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              baselineUsedCount: 0,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 10,
          evidenceRefs: ['ev-z0'],
        },
      ],
    })
    expect(getOwnRecordValue(zeroBaseState.fieldConversions, 'init_dup_events_conv')?.usageEvents).toHaveLength(1)
    expect(getOwnRecordValue(zeroBaseState.fieldConversions, 'init_dup_events_conv')?.usedCount).toBe(1)
    expect(getOwnRecordValue(zeroBaseState.anchors, 'zero_base_vendor')?.conversions[0]?.baselineUsedCount).toBe(0)

    zeroBaseState = captureLogisticsCheckpoint(zeroBaseState, {
      checkpointId: 'ckpt_zero_10',
      stepIndex: 10,
    })

    // Stage 2: Catalog refresh `{ usedCount: 1 }` with no events yet
    const stage2Refresh = adjudicateServiceAnchorInteraction(zeroBaseState, {
      anchorId: 'zero_base_vendor',
      interactionDispatched: true,
      interfaceOpened: true,
      observedConversions: [
        {
          conversionId: 'conv_zero_explicit',
          consumes: [],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          usedCount: 1,
        },
      ],
      beforeChannels: zeroBaseState.channels,
      afterChannels: zeroBaseState.channels,
      stepIndex: 15,
    })
    expect(stage2Refresh.anchor.conversions[0]?.baselineUsedCount).toBe(0)
    expect(stage2Refresh.anchor.conversions[0]?.usedCount).toBe(1)

    // Stage 3: Late event `{ baselineUsedCount: 0, usedCount: 1, usageEvents: [e16] }` AND causal transaction at step 16
    const stage3TxFirst = adjudicateServiceAnchorInteraction(stage2Refresh.state, {
      anchorId: 'zero_base_vendor',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'use_vendor_z', receiptId: 'rcpt-16' },
      observedConversions: [
        {
          conversionId: 'conv_zero_explicit',
          consumes: [],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          baselineUsedCount: 0,
          usedCount: 1,
          usageEvents: [{ timelineEpoch: 1, stepIndex: 16 }],
        },
      ],
      beforeChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 40, capacity: 100 }),
      },
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 70, capacity: 100 }),
      },
      stepIndex: 16,
    })
    expect(stage3TxFirst.anchor.conversions[0]?.baselineUsedCount).toBe(0)
    expect(stage3TxFirst.anchor.conversions[0]?.usedCount).toBe(1)
    expect(stage3TxFirst.anchor.successfulUses).toBe(1)

    // Duplicate causal submission of the exact same step-16 transaction MUST NOT inflate `successfulUses` to `2`!
    const stage3TxDup = adjudicateServiceAnchorInteraction(stage3TxFirst.state, {
      anchorId: 'zero_base_vendor',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'use_vendor_z', receiptId: 'rcpt-16' },
      beforeChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 40, capacity: 100 }),
      },
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 70, capacity: 100 }),
      },
      stepIndex: 16,
    })
    expect(stage3TxDup.anchor.successfulUses).toBe(1)
    expect(stage3TxDup.anchor.conversions[0]?.usedCount).toBe(1)

    // Stage 4: Both snapshot-less step rollback (`restoredStep: 12`) and checkpoint restore (`ckpt_zero_10`) restore `usedCount` to `0`!
    const rolledBefore16NoSnap = reconcileLogisticsTimelineEpoch(stage3TxDup.state, {
      timelineEpoch: 2,
      restoredStep: 12,
    })
    expect(getOwnRecordValue(rolledBefore16NoSnap.anchors, 'zero_base_vendor')?.conversions[0]?.usedCount).toBe(0)
    expect(getOwnRecordValue(rolledBefore16NoSnap.anchors, 'zero_base_vendor')?.conversions[0]?.baselineUsedCount).toBe(0)
    expect(getOwnRecordValue(rolledBefore16NoSnap.anchors, 'zero_base_vendor')?.successfulUses).toBe(0)

    const rolledBefore16Snap = reconcileLogisticsTimelineEpoch(stage3TxDup.state, {
      timelineEpoch: 2,
      checkpointId: 'ckpt_zero_10',
    })
    expect(getOwnRecordValue(rolledBefore16Snap.anchors, 'zero_base_vendor')?.conversions[0]?.usedCount).toBe(0)
    expect(getOwnRecordValue(rolledBefore16Snap.anchors, 'zero_base_vendor')?.conversions[0]?.baselineUsedCount).toBe(0)
    expect(getOwnRecordValue(rolledBefore16Snap.anchors, 'zero_base_vendor')?.successfulUses).toBe(0)
  })

  it('r9-i2: enforces order-safe topology sync (rejecting tied plain-Record integer-key ambiguity), discriminated unexplored destinations immune to synthetic nodeId collision, and recursive sigma-isomorphism when identifiers collide with fixed Decision property names', () => {
    // 1) I2-01 Counterexample A: Plain-Record `UnifiedStateGraph` and `GenericVisualPlaceMemory` with tied `lastStep`
    // (`"2" -> B` vs `"1" -> C`) MUST fail closed without explicit order, and preserve exact sigma-isomorphism when ordered!
    const buildTiedGraph = (actToB: string, actToC: string) => {
      let g = createUnifiedStateGraph()
      g = recordStateGraphTransition(g, {
        fromSceneKey: 'start_hub',
        toSceneKey: 'dest_b',
        actionSig: actToB,
        uiChanged: true,
        stepIndex: 5,
      })
      g = recordStateGraphTransition(g, {
        fromSceneKey: 'start_hub',
        toSceneKey: 'dest_c',
        actionSig: actToC,
        uiChanged: true,
        stepIndex: 5,
      })
      return g
    }

    const tiedGraphOrig = buildTiedGraph('2', '1')
    const baseLowState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 14, capacity: 100, safetyReserve: 10 })],
    })
    expect(() => syncDirectedTopologyFromStateGraph(baseLowState, tiedGraphOrig)).toThrow(/Ambiguous plain-Record transition tie/)

    const tiedVisualOrig: GenericVisualPlaceMemory = {
      nextId: 2,
      anchors: [
        {
          placeId: 'start_hub',
          perceptualHash: '0000000000000001',
          firstSeenStep: 1,
          lastSeenStep: 5,
          visitCount: 2,
          transitions: {
            2: { dest_b: { toPlaceId: 'dest_b', count: 1, lastStep: 5, isLargeJump: false } },
            1: { dest_c: { toPlaceId: 'dest_c', count: 1, lastStep: 5, isLargeJump: false } },
          },
        },
      ],
    }
    expect(() => syncDirectedTopologyFromVisualPlaceMemory(baseLowState, tiedVisualOrig)).toThrow(/Ambiguous plain-Record transition tie/)

    // With explicit `transitionOrderMap` (`B` registered at 0, `C` registered at 1), swapping `"2" <-> "1"` selects `dest_b` in BOTH worlds!
    const syncedOrig = syncDirectedTopologyFromStateGraph(baseLowState, tiedGraphOrig, 'default', {
      transitionOrderMap: new Map([
        [makeStepTripletKey('start_hub', '2', 'dest_b'), 0],
        [makeStepTripletKey('start_hub', '1', 'dest_c'), 1],
      ]),
    })
    const tiedGraphSwapped = buildTiedGraph('1', '2')
    const syncedSwapped = syncDirectedTopologyFromStateGraph(baseLowState, tiedGraphSwapped, 'default', {
      transitionOrderMap: new Map([
        [makeStepTripletKey('start_hub', '1', 'dest_b'), 0],
        [makeStepTripletKey('start_hub', '2', 'dest_c'), 1],
      ]),
    })
    const evalSyncedOrig = evaluateHomeostaticLogistics(syncedOrig, { currentNode: 'start_hub', stepIndex: 8 })
    const evalSyncedSwapped = evaluateHomeostaticLogistics(syncedSwapped, { currentNode: 'start_hub', stepIndex: 8 })
    expect(evalSyncedOrig.decision.recommendedExplorationEdge?.toNode).toBe('dest_b')
    expect(evalSyncedOrig.decision.recommendedExplorationEdge?.actionSignature).toBe('2')
    expect(evalSyncedSwapped.decision.recommendedExplorationEdge?.toNode).toBe('dest_b')
    expect(evalSyncedSwapped.decision.recommendedExplorationEdge?.actionSignature).toBe('1')

    // 2) I2-01 Counterexample B: Renaming an unrelated unserviceable shop's `sceneKey` to `JSON.stringify(['unexplored_dest', currentNode, action])`
    // OR `JSON.stringify([currentNode, action])` NEVER collides with an unexplored exit `{ actionSignature, toNode: undefined }`!
    const collidingNameA = JSON.stringify(['unexplored_dest', 'hub_origin', 'probe_unknown'])
    const collidingNameB = JSON.stringify(['hub_origin', 'probe_unknown'])
    const buildUnexploredShopCollisionState = (shopSceneKey: string) =>
      createHomeostaticLogisticsState({
        channels: [
          makeVitalChannel({ current: 15, capacity: 100, safetyReserve: 10 }),
          {
            channelId: 'bag:coin',
            ownerKey: 'bag',
            role: 'stock',
            unitKey: 'coins',
            estimate: { lower: 0, upper: 0, confidence: 1 },
            refreshScope: 'persistent',
            depletionEffect: 'reduced_options',
            evidenceRefs: ['ev-c'],
            lastObservedAt: 1,
          },
        ],
        anchors: [
          {
            anchorId: 'unaffordable_shop_collider',
            verification: 'interface_verified',
            availability: 'repeatable',
            scope: { sceneKey: shopSceneKey },
            interactionKey: 'buy_expensive',
            preconditions: [],
            conversions: [
              {
                conversionId: 'expensive_heal',
                consumes: [{ channelId: 'bag:coin', amount: 99 }],
                produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
                requires: [],
                durationCost: 1,
                repeatability: 'repeatable',
              },
            ],
            successfulUses: 0,
            failedUses: 0,
            lastVerifiedAt: 1,
            evidenceRefs: ['ev-sc'],
          },
        ],
      })

    for (const shopNodeName of ['plain_unrelated_shop', collidingNameA, collidingNameB]) {
      const st = buildUnexploredShopCollisionState(shopNodeName)
      const res = evaluateHomeostaticLogistics(st, {
        currentNode: 'hub_origin',
        stepIndex: 7,
        candidateUnexploredExits: [{ actionSignature: 'probe_unknown' }],
      })
      expect(res.decision.mode).toBe('conserve_and_seek_anchor')
      expect(res.decision.recommendedExplorationEdge?.actionSignature).toBe('probe_unknown')
      expect(res.decision.recommendedExplorationEdge?.unexploredDestination).toBe(true)
    }

    // 3) Recursive `LogisticsDecision` sigma-isomorphism when domain identifiers collide with fixed Decision property names
    // (`"mode"`, `"reason"`, `"bookmark"`, `"plannedRoute"`, `"fromNode"`, `"toNode"`, `"$bm"`, `collidingNameA`, `collidingNameB`)!
    const mapIdentStr = (str: string, sigma: ReadonlyMap<string, string>): string => {
      if (sigma.has(str))
        return sigma.get(str)!
      const trimmed = str.trim()
      if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
        try {
          const parsed: unknown = JSON.parse(str)
          if (Array.isArray(parsed)) {
            return JSON.stringify(
              parsed.map(it =>
                typeof it === 'string'
                  ? mapIdentStr(it, sigma)
                  : (Array.isArray(it)
                      ? it.map(sub => (typeof sub === 'string' ? mapIdentStr(sub, sigma) : sub))
                      : it),
              ),
            )
          }
        }
        catch {
          // Fall through
        }
      }
      return str.replace(/"(?:\\.|[^"\\])*"/g, (quotedToken) => {
        try {
          const decoded: unknown = JSON.parse(quotedToken)
          if (typeof decoded === 'string')
            return JSON.stringify(mapIdentStr(decoded, sigma))
        }
        catch {
          return quotedToken
        }
        return quotedToken
      })
    }

    const applySigmaToDecision = (dec: LogisticsDecision, sigma: ReadonlyMap<string, string>): LogisticsDecision => ({
      ...dec,
      ...(dec.bottleneckChannelId !== undefined ? { bottleneckChannelId: mapIdentStr(dec.bottleneckChannelId, sigma) } : {}),
      ...(dec.selectedAnchorId !== undefined ? { selectedAnchorId: mapIdentStr(dec.selectedAnchorId, sigma) } : {}),
      ...(dec.recommendedFieldConversionId !== undefined
        ? { recommendedFieldConversionId: mapIdentStr(dec.recommendedFieldConversionId, sigma) }
        : {}),
      ...(dec.plannedRoute
        ? {
            plannedRoute: dec.plannedRoute.map(step => ({
              ...step,
              fromNode: mapIdentStr(step.fromNode, sigma),
              toNode: mapIdentStr(step.toNode, sigma),
              actionSignature: mapIdentStr(step.actionSignature, sigma),
              contextKey: mapIdentStr(step.contextKey, sigma),
            })),
          }
        : {}),
      ...(dec.recommendedExplorationEdge
        ? {
            recommendedExplorationEdge: {
              ...dec.recommendedExplorationEdge,
              fromNode: mapIdentStr(dec.recommendedExplorationEdge.fromNode, sigma),
              toNode: mapIdentStr(dec.recommendedExplorationEdge.toNode, sigma),
              actionSignature: mapIdentStr(dec.recommendedExplorationEdge.actionSignature, sigma),
              contextKey: mapIdentStr(dec.recommendedExplorationEdge.contextKey, sigma),
            },
          }
        : {}),
      ...(dec.bookmark
        ? {
            bookmark: {
              ...dec.bookmark,
              bookmarkId: mapIdentStr(dec.bookmark.bookmarkId, sigma),
              campaignId: mapIdentStr(dec.bookmark.campaignId, sigma),
              parentGoalId: mapIdentStr(dec.bookmark.parentGoalId, sigma),
              suspendedObjectiveId: mapIdentStr(dec.bookmark.suspendedObjectiveId, sigma),
              linkedLeadIds: dec.bookmark.linkedLeadIds.map(id => mapIdentStr(id, sigma)),
              frontierNodeId: mapIdentStr(dec.bookmark.frontierNodeId, sigma),
              frontierFingerprint: mapIdentStr(dec.bookmark.frontierFingerprint, sigma),
              ...(dec.bookmark.triggerDeficitChannelIds
                ? { triggerDeficitChannelIds: dec.bookmark.triggerDeficitChannelIds.map(id => mapIdentStr(id, sigma)) }
                : {}),
              ...(dec.bookmark.activeCycleSignature
                ? { activeCycleSignature: mapIdentStr(dec.bookmark.activeCycleSignature, sigma) }
                : {}),
              ...(dec.bookmark.corridorNodeIds
                ? { corridorNodeIds: dec.bookmark.corridorNodeIds.map(id => mapIdentStr(id, sigma)) }
                : {}),
              ...(dec.bookmark.originAnchorIds
                ? { originAnchorIds: dec.bookmark.originAnchorIds.map(id => mapIdentStr(id, sigma)) }
                : {}),
              ...(dec.bookmark.originAnchorNodeIds
                ? { originAnchorNodeIds: dec.bookmark.originAnchorNodeIds.map(id => mapIdentStr(id, sigma)) }
                : {}),
              resumePredicates: dec.bookmark.resumePredicates.map(p =>
                p.kind === 'scene_matches'
                  ? { ...p, prefixOrExact: mapIdentStr(p.prefixOrExact, sigma) }
                  : p,
              ),
              progressEvidenceRefs: dec.bookmark.progressEvidenceRefs.map(r => mapIdentStr(r, sigma)),
              reason: mapIdentStr(dec.bookmark.reason, sigma),
            },
          }
        : {}),
      ...(dec.cycleSignature !== undefined ? { cycleSignature: mapIdentStr(dec.cycleSignature, sigma) } : {}),
      reason: mapIdentStr(dec.reason, sigma),
    })

    const propCollisionSigma = new Map<string, string>([
      ['orig_hub', 'mode'],
      ['mode', 'orig_hub'],
      ['orig_anchor', 'bookmark'],
      ['bookmark', 'orig_anchor'],
      ['orig_vital', 'reason'],
      ['reason', 'orig_vital'],
      ['orig_push_node', 'plannedRoute'],
      ['plannedRoute', 'orig_push_node'],
      ['orig_act', 'fromNode'],
      ['fromNode', 'orig_act'],
      ['orig_shop_node', JSON.stringify(['mode', 'fromNode'])],
      [JSON.stringify(['mode', 'fromNode']), 'orig_shop_node'],
      ['orig_camp', '$bm'],
      ['$bm', 'orig_camp'],
      ['orig_goal', 'toNode'],
      ['toNode', 'orig_goal'],
      ['orig_obj', 'safetyMargin'],
      ['safetyMargin', 'orig_obj'],
    ])
    const mp = (s: string): string => propCollisionSigma.get(s) ?? s

    const buildPropCollisionWorld = (fn: (s: string) => string) =>
      createHomeostaticLogisticsState({
        channels: [
          makeVitalChannel({ channelId: fn('orig_vital'), ownerKey: fn('orig_anchor'), current: 15, capacity: 100, safetyReserve: 10 }),
        ],
        anchors: [
          {
            anchorId: fn('orig_anchor'),
            verification: 'interface_verified',
            availability: 'repeatable',
            scope: { sceneKey: fn('orig_shop_node') },
            interactionKey: 'use_s',
            preconditions: [],
            conversions: [
              {
                conversionId: 'unaffordable_conv',
                consumes: [{ channelId: fn('orig_vital'), amount: 90 }],
                produces: [{ channelId: fn('orig_vital'), amount: 95 }],
                requires: [],
                durationCost: 1,
                repeatability: 'repeatable',
              },
            ],
            successfulUses: 0,
            failedUses: 0,
            lastVerifiedAt: 1,
            evidenceRefs: ['ev-1'],
          },
        ],
      })

    const worldId = buildPropCollisionWorld(s => s)
    const worldSigma = buildPropCollisionWorld(mp)

    const decId = evaluateHomeostaticLogistics(worldId, {
      currentNode: 'orig_hub',
      stepIndex: 11,
      candidateUnexploredExits: [{ actionSignature: 'orig_act' }],
      frontierContext: {
        campaignId: 'orig_camp',
        timelineEpoch: 0,
        parentGoalId: 'orig_goal',
        activeObjectiveId: 'orig_obj',
        remainingActiveBudget: 8,
      },
    })
    const decSigma = evaluateHomeostaticLogistics(worldSigma, {
      currentNode: mp('orig_hub'),
      stepIndex: 11,
      candidateUnexploredExits: [{ actionSignature: mp('orig_act') }],
      frontierContext: {
        campaignId: mp('orig_camp'),
        timelineEpoch: 0,
        parentGoalId: mp('orig_goal'),
        activeObjectiveId: mp('orig_obj'),
        remainingActiveBudget: 8,
      },
    })

    expect(decSigma.decision.recommendedExplorationEdge?.unexploredDestination).toBe(true)
    expect(applySigmaToDecision(decId.decision, propCollisionSigma)).toEqual(decSigma.decision)
  })

  it('r10-p0: enforces uncapped BigInt capability-group Frechet bounds (1-of-6 4096 vs 5120 parity), exact BigInt binned > 256 1D convolutions (5x32x26 = 4160 at 0.2 vs 0.2000000000000001), and already-downed 1-of-2 [X=0, Y=100] overflow parity', () => {
    // 1) P0-02 Residual A:
    // `1-of-6` pure survival capability group (`100/100`, reserve `10` each). Step 1 deterministically consumes `95`
    // on all 6 members (leaving `5/100` -> true margin `(5 - 10)/100 = -0.05 <= enterThresholdL (0)`).
    // Paired `32 x 32 x 4 = 4096` (`<= 4096` exact enumeration) vs `32 x 32 x 5 = 5120` (`> 4096` overflow branch)
    // via non-critical stock losses MUST produce identical `safetyMargin` (`-0.05`), `mode`, and `preemptActiveObjective: true`!
    const sixMemberIds = ['unit_1:vital', 'unit_2:vital', 'unit_3:vital', 'unit_4:vital', 'unit_5:vital', 'unit_6:vital']
    const build1Of6PairedEval = (thirdFanoutCount: number) => {
      const stockFanoutA: ResourceAmount[][] = Array.from(
        { length: 32 },
        (_, idx) => [{ channelId: 'bag:stock_a', amount: 0.01 * (idx + 1) }],
      )
      const stockFanoutB: ResourceAmount[][] = Array.from(
        { length: 32 },
        (_, idx) => [{ channelId: 'bag:stock_b', amount: 0.01 * (idx + 1) }],
      )
      const step1LossesWithStockC: ResourceAmount[][] = Array.from(
        { length: thirdFanoutCount },
        (_, idx) => [
          ...sixMemberIds.map(channelId => ({ channelId, amount: 95 })),
          { channelId: 'bag:stock_c', amount: 0.01 * (idx + 1) },
        ],
      )
      const st = createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [
          ...sixMemberIds.map(channelId =>
            makeVitalChannel({
              channelId,
              ownerKey: channelId.split(':')[0],
              current: 100,
              capacity: 100,
              safetyReserve: 10,
            }),
          ),
          {
            channelId: 'bag:stock_a',
            ownerKey: 'bag',
            role: 'stock',
            unitKey: 'supply',
            estimate: { lower: 100, upper: 100, capacity: 100, confidence: 1 },
            refreshScope: 'persistent',
            depletionEffect: 'reduced_options',
            evidenceRefs: ['ev-sa'],
            lastObservedAt: 1,
          },
          {
            channelId: 'bag:stock_b',
            ownerKey: 'bag',
            role: 'stock',
            unitKey: 'supply',
            estimate: { lower: 100, upper: 100, capacity: 100, confidence: 1 },
            refreshScope: 'persistent',
            depletionEffect: 'reduced_options',
            evidenceRefs: ['ev-sb'],
            lastObservedAt: 1,
          },
          {
            channelId: 'bag:stock_c',
            ownerKey: 'bag',
            role: 'stock',
            unitKey: 'supply',
            estimate: { lower: 100, upper: 100, capacity: 100, confidence: 1 },
            refreshScope: 'persistent',
            depletionEffect: 'reduced_options',
            evidenceRefs: ['ev-sc'],
            lastObservedAt: 1,
          },
        ],
        capabilityRequirements: [
          {
            groupId: 'squad_1_of_6',
            channelIds: sixMemberIds,
            minSatisfiedCount: 1,
          },
        ],
        anchors: [makeRepeatableHealAnchor('hub_heal_all', 'node_a', 'effect_verified', sixMemberIds)],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'push_heavy',
            contextKey: 'default',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: stockFanoutA,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-p1'],
          },
          {
            fromNode: 'node_b',
            toNode: 'node_a',
            actionSignature: 'ret_clean',
            contextKey: 'default',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: stockFanoutB,
            outcomeSamples: Array.from({ length: 32 }, () => 'clean' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-r1'],
          },
        ],
      })
      return evaluateHomeostaticLogistics(st, {
        currentNode: 'node_a',
        stepIndex: 10,
        proposedAdvance: {
          optionId: 'opt_1_of_6_push',
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'push_heavy',
          contextKey: 'default',
          estimatedLossSamples: step1LossesWithStockC,
        },
      })
    }

    const exact4096GroupEval = build1Of6PairedEval(4) // 32 * 4 * 32 = 4096 <= 4096
    const overflow5120GroupEval = build1Of6PairedEval(5) // 32 * 5 * 32 = 5120 > 4096
    expect(typeof exact4096GroupEval.decision.safetyMargin).toBe('number')
    expect(typeof overflow5120GroupEval.decision.safetyMargin).toBe('number')
    expect(exact4096GroupEval.decision.safetyMargin as number).toBeCloseTo(-0.05, 10)
    expect(overflow5120GroupEval.decision.safetyMargin as number).toBeCloseTo(-0.05, 10)
    expect(overflow5120GroupEval.decision.mode).toBe(exact4096GroupEval.decision.mode)
    expect(exact4096GroupEval.decision.mode).not.toBe('normal')
    expect(exact4096GroupEval.decision.preemptActiveObjective).toBe(true)
    expect(overflow5120GroupEval.decision.preemptActiveObjective).toBe(true)

    // 2) P0-02 Residual B:
    // Compressed 1D convolution (`> 256` distinct loss sums, `5 * 32 * 26 = 4160 > 4096` joint outcomes)
    // with exact fatal probability `1 / 5 = 0.2`:
    // - Initial balance `2000`, capacity `5000`, `safetyReserve: 0`.
    // - Step 1 (`node_a -> node_b`): `[5000, 0, 1, 2, 3]` (`5` samples).
    // - Step 2 (`node_b -> node_c`): `0..31` (`32` samples).
    // - Step 3 (`node_c -> node_a`): `0, 32, 64, ..., 800` (`26` samples).
    // MUST preempt as fatal at `alpha = 0.2`, and MUST NOT falsely smear into fatal at `alpha = 0.2000000000000001`!
    const build4160Compressed1DEval = (riskQuantileAlpha: number) => {
      const step1Five: ResourceAmount[][] = [5000, 0, 1, 2, 3].map(amt =>
        amt > 0 ? [{ channelId: 'unit_alpha:vital_channel', amount: amt }] : [],
      )
      const step2ThirtyTwo: ResourceAmount[][] = Array.from(
        { length: 32 },
        (_, idx) => (idx > 0 ? [{ channelId: 'unit_alpha:vital_channel', amount: idx }] : []),
      )
      const step3TwentySix: ResourceAmount[][] = Array.from(
        { length: 26 },
        (_, idx) => (idx > 0 ? [{ channelId: 'unit_alpha:vital_channel', amount: idx * 32 }] : []),
      )
      const st = createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha },
        channels: [
          {
            channelId: 'unit_alpha:vital_channel',
            ownerKey: 'unit_alpha',
            role: 'survival',
            unitKey: 'vital_pts',
            estimate: { lower: 2000, upper: 2000, capacity: 5000, confidence: 1 },
            refreshScope: 'persistent',
            depletionEffect: 'terminal_risk',
            safetyReserve: 0,
            scale: 5000,
            evidenceRefs: ['ev-v5000'],
            lastObservedAt: 1,
          },
        ],
        anchors: [makeRepeatableHealAnchor('anchor_4160', 'node_a')],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'hop_1',
            contextKey: 'default',
            traversalCount: 5,
            successfulArrivalCount: 5,
            durationSamples: Array.from({ length: 5 }, () => 1),
            resourceLossSamples: step1Five,
            outcomeSamples: Array.from({ length: 5 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-h1'],
          },
          {
            fromNode: 'node_b',
            toNode: 'node_c',
            actionSignature: 'hop_2',
            contextKey: 'default',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: step2ThirtyTwo,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-h2'],
          },
          {
            fromNode: 'node_c',
            toNode: 'node_a',
            actionSignature: 'hop_3',
            contextKey: 'default',
            traversalCount: 26,
            successfulArrivalCount: 26,
            durationSamples: Array.from({ length: 26 }, () => 1),
            resourceLossSamples: step3TwentySix,
            outcomeSamples: Array.from({ length: 26 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-h3'],
          },
        ],
      })
      return evaluateHomeostaticLogistics(st, {
        currentNode: 'node_a',
        stepIndex: 10,
        proposedAdvance: {
          optionId: 'opt_hop_1',
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'hop_1',
          contextKey: 'default',
        },
      })
    }

    const compressedAt02 = build4160Compressed1DEval(0.2)
    expect(compressedAt02.decision.mode).not.toBe('normal')
    expect(compressedAt02.decision.preemptActiveObjective).toBe(true)

    const compressedAbove02 = build4160Compressed1DEval(0.2000000000000001)
    expect(compressedAbove02.decision.mode).toBe('normal')
    expect(compressedAbove02.decision.preemptActiveObjective).toBe(false)
    expect(typeof compressedAbove02.decision.safetyMargin).toBe('number')

    // 3) P0-02 Residual C:
    // Already-downed substitutable member `1-of-2 [X = 0, Y = 100]` with zero loss on `X` and `Y`
    // MUST match identically across `<= 4096` (`4096`) and `> 4096` (`5120`) without false `insufficient_evidence`!
    const buildDownedSubstitutableEval = (thirdFanoutCount: number) => {
      const stock32A: ResourceAmount[][] = Array.from(
        { length: 32 },
        (_, idx) => [{ channelId: 'bag:stock_a', amount: 0.01 * (idx + 1) }],
      )
      const stock32B: ResourceAmount[][] = Array.from(
        { length: 32 },
        (_, idx) => [{ channelId: 'bag:stock_b', amount: 0.01 * (idx + 1) }],
      )
      const stockC: ResourceAmount[][] = Array.from(
        { length: thirdFanoutCount },
        (_, idx) => [{ channelId: 'bag:stock_c', amount: 0.01 * (idx + 1) }],
      )
      const st = createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 0, capacity: 100, safetyReserve: 10 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 100, capacity: 100, safetyReserve: 10 }),
          {
            channelId: 'bag:stock_a',
            ownerKey: 'bag',
            role: 'stock',
            unitKey: 'supply',
            estimate: { lower: 100, upper: 100, capacity: 100, confidence: 1 },
            refreshScope: 'persistent',
            depletionEffect: 'reduced_options',
            evidenceRefs: ['ev-sa'],
            lastObservedAt: 1,
          },
          {
            channelId: 'bag:stock_b',
            ownerKey: 'bag',
            role: 'stock',
            unitKey: 'supply',
            estimate: { lower: 100, upper: 100, capacity: 100, confidence: 1 },
            refreshScope: 'persistent',
            depletionEffect: 'reduced_options',
            evidenceRefs: ['ev-sb'],
            lastObservedAt: 1,
          },
          {
            channelId: 'bag:stock_c',
            ownerKey: 'bag',
            role: 'stock',
            unitKey: 'supply',
            estimate: { lower: 100, upper: 100, capacity: 100, confidence: 1 },
            refreshScope: 'persistent',
            depletionEffect: 'reduced_options',
            evidenceRefs: ['ev-sc'],
            lastObservedAt: 1,
          },
        ],
        capabilityRequirements: [
          {
            groupId: 'pair_1_of_2_downed_x',
            channelIds: ['unit_x:vital', 'unit_y:vital'],
            minSatisfiedCount: 1,
          },
        ],
        anchors: [makeRepeatableHealAnchor('anchor_xy', 'node_a', 'effect_verified', ['unit_x:vital', 'unit_y:vital'])],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'push_zero_xy',
            contextKey: 'default',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: stock32A,
            outcomeSamples: Array.from({ length: 32 }, () => 'clean' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-z1'],
          },
          {
            fromNode: 'node_b',
            toNode: 'node_a',
            actionSignature: 'ret_zero_xy',
            contextKey: 'default',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: stock32B,
            outcomeSamples: Array.from({ length: 32 }, () => 'clean' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-z2'],
          },
        ],
      })
      return evaluateHomeostaticLogistics(st, {
        currentNode: 'node_a',
        stepIndex: 10,
        proposedAdvance: {
          optionId: 'opt_zero_xy',
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'push_zero_xy',
          contextKey: 'default',
          estimatedLossSamples: stockC,
        },
      })
    }

    const downedUnder4096 = buildDownedSubstitutableEval(4)
    const downedOver4096 = buildDownedSubstitutableEval(5)
    expect(downedUnder4096.decision.mode).toBe('normal')
    expect(downedOver4096.decision.mode).toBe('normal')
    expect(downedUnder4096.decision.preemptActiveObjective).toBe(false)
    expect(downedOver4096.decision.preemptActiveObjective).toBe(false)
    expect(downedOver4096.decision.safetyMargin).toBeCloseTo(downedUnder4096.decision.safetyMargin as number, 10)
  })

  it('r10-p1: enforces physical-triple veto before insufficient_evidence skip, empty-channel self-loop & seedless bookmark shop isolation, pre-unconfirmed dead-end retreat exclusion, cross-step receipt dedup + final maxUses=1 co-arrival + legacy 0-baseline, and dynamic registrationOrder bounds', () => {
    // 1) P1-07: `X = 18/100 (reserve 5)`, `A -> S (-10)`, `S -> K @new (unmeasured)`, `S -> K @old (-9)`, `K -> A (0)`.
    // `18 - 10 = 8 < 9` physically vetoes `S -> K` even on the unmeasured `@new` candidate, so `A -> S` MUST NOT be
    // masked as `insufficient_evidence` or re-recommended in `conserve_and_seek_anchor`!
    const vetoBeforeUnmeasuredState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k')],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'step_as',
          contextKey: 'ctx_new',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        {
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 'step_sk',
          contextKey: 'ctx_new',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: ['clean'],
          reverseReachability: 'blocked',
          prerequisites: [],
          evidenceRefs: ['ev-sk-unm'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 'step_sk',
          contextKey: 'ctx_old',
          lossAmount: 9,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'step_ka',
          contextKey: 'ctx_new',
          lossAmount: 0,
        }),
      ],
    })
    const vetoUnmeasuredEval = evaluateHomeostaticLogistics(vetoBeforeUnmeasuredState, {
      currentNode: 'node_a',
      stepIndex: 9,
    })
    expect(vetoUnmeasuredEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(vetoUnmeasuredEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 2) P1-08:
    // (a) Empty-channel state (`channels: []`) with explicit `M -> M` self-loop MUST still preempt!
    const emptyChannelState = createHomeostaticLogisticsState({
      channels: [],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_n',
          actionSignature: 'step_mn',
          lossAmount: 0,
        }),
      ],
    })
    const emptyChannelSelfLoopEval = evaluateHomeostaticLogistics(emptyChannelState, {
      currentNode: 'node_m',
      stepIndex: 3,
      proposedAdvance: {
        optionId: 'self_loop_mm',
        fromNode: 'node_m',
        toNode: 'node_m',
        actionSignature: 'noop_self',
      },
    })
    expect(emptyChannelSelfLoopEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(emptyChannelSelfLoopEval.decision.preemptActiveObjective).toBe(true)
    expect(emptyChannelSelfLoopEval.decision.recommendedExplorationEdge?.toNode).toBe('node_n')

    // (b) Seedless manually-constructed bookmark at `node_f` MUST NOT add an unrelated/unaffordable `effect_verified` shop
    // (`shop_forward` behind `node_f <-> forward_branch <-> shop_forward`) to corridor seeds!
    const seedlessBmWithForwardVerifiedShop = createHomeostaticLogisticsState({
      mode: 'conserve_and_seek_anchor',
      channels: [
        makeVitalChannel({ channelId: 'unit_a:vital', ownerKey: 'unit_a', current: 80, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'bag:gold_token',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'token',
          estimate: { lower: 0, upper: 0, capacity: 999, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-g0'],
          lastObservedAt: 1,
        },
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k_Exhausted', 'node_k', 'exhausted', ['unit_a:vital']),
        {
          anchorId: 'unaffordable_effect_verified_shop',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'shop_forward' },
          interactionKey: 'trade_pack',
          preconditions: [],
          verifiedCatalogCoveredChannelIds: ['unit_a:vital'],
          conversions: [
            {
              conversionId: 'buy_vital_pack',
              consumes: [{ channelId: 'bag:gold_token', amount: 50 }],
              produces: [{ channelId: 'unit_a:vital', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 1,
          failedUses: 0,
          lastVerifiedAt: 2,
          evidenceRefs: ['ev-shop-fwd'],
        },
      ],
      activeBookmark: {
        bookmarkId: 'bm-seedless-fwd-shop',
        campaignId: 'camp-1',
        timelineEpoch: 0,
        parentGoalId: 'g-1',
        suspendedObjectiveId: 'obj-1',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        corridorNodeIds: ['node_m'],
        resumePredicates: [],
        remainingActiveBudget: 12,
        progressEvidenceRefs: [],
        suspendedAtStep: 4,
        reason: 'resupply',
      },
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_k', toNode: 'node_m', actionSignature: 'km', vitalChannelId: 'unit_a:vital', lossAmount: 1 }),
        makeDeterministicEdge({ fromNode: 'node_m', toNode: 'node_f', actionSignature: 'mf', vitalChannelId: 'unit_a:vital', lossAmount: 1 }),
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_m', actionSignature: 'fm', vitalChannelId: 'unit_a:vital', lossAmount: 1 }),
        makeDeterministicEdge({ fromNode: 'node_m', toNode: 'node_k', actionSignature: 'mk', vitalChannelId: 'unit_a:vital', lossAmount: 1 }),
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'forward_branch', actionSignature: 'go_fwd', vitalChannelId: 'unit_a:vital', lossAmount: 1 }),
        makeDeterministicEdge({ fromNode: 'forward_branch', toNode: 'node_f', actionSignature: 'back_fwd', vitalChannelId: 'unit_a:vital', lossAmount: 1 }),
        makeDeterministicEdge({ fromNode: 'forward_branch', toNode: 'shop_forward', actionSignature: 'to_shop', vitalChannelId: 'unit_a:vital', lossAmount: 1 }),
        makeDeterministicEdge({ fromNode: 'shop_forward', toNode: 'forward_branch', actionSignature: 'from_shop', vitalChannelId: 'unit_a:vital', lossAmount: 1 }),
      ],
    })
    const seedlessFwdEval = evaluateHomeostaticLogistics(seedlessBmWithForwardVerifiedShop, {
      currentNode: 'node_f',
      stepIndex: 10,
    })
    expect(seedlessFwdEval.decision.recommendedExplorationEdge?.toNode).toBe('forward_branch')

    // 3) P1-09: Unconfirmed critical channel (`unit_b:vital` missing estimate) hitting early `L6372` conservation return
    // with 5 parallel dead-end `node_f -> node_k` retreats (where `anchor_k` covers BOTH channels and lacks `node_k -> node_f`)
    // MUST still exclude all 5 `node_f -> node_k` edges, preserve `safetyMargin: 'unknown'`, and recommend `side_bypass`!
    const fiveDeadRetreatsUnconfirmed = Array.from(
      { length: 5 },
      (_, idx) => makeDeterministicEdge({
        fromNode: 'node_f',
        toNode: 'node_k',
        actionSignature: `dead_unconf_${idx + 1}`,
        lossAmount: 1,
        reverseReachability: 'blocked',
      }),
    )
    const unconfirmedOneWayDeadAnchorState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 25, capacity: 50, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_b:vital', ownerKey: 'unit_b', current: undefined, capacity: 50, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k_both', 'node_k', 'effect_verified', [
          'unit_alpha:vital_channel',
          'unit_b:vital',
        ]),
      ],
      routeEdges: [
        ...fiveDeadRetreatsUnconfirmed,
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'side_bypass',
          actionSignature: 'go_side',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'side_bypass',
          toNode: 'node_f',
          actionSignature: 'back_side',
          lossAmount: 2,
        }),
      ],
    })
    const unconfirmedDeadRetreatEval = evaluateHomeostaticLogistics(unconfirmedOneWayDeadAnchorState, {
      currentNode: 'node_f',
      stepIndex: 8,
    })
    expect(unconfirmedDeadRetreatEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(unconfirmedDeadRetreatEval.decision.safetyMargin).toBe('unknown')
    expect(unconfirmedDeadRetreatEval.decision.recommendedExplorationEdge?.toNode).toBe('side_bypass')

    // 4) P1-10:
    // (a) Cross-step duplicate `receiptId` replay (`step 16`, intervening `step 17` other receipt, then replay `step 16` receipt at `step 18`)
    // MUST NOT double-increment `usedCount` or corrupt `successfulUses` on rollback!
    const crossStepShopBefore: Record<string, ResourceChannel> = {
      'bag:token': {
        channelId: 'bag:token',
        ownerKey: 'bag',
        role: 'stock',
        unitKey: 'token',
        estimate: { lower: 100, upper: 100, capacity: 500, confidence: 1 },
        refreshScope: 'persistent',
        depletionEffect: 'reduced_options',
        evidenceRefs: ['ev-t'],
        lastObservedAt: 15,
      },
      'unit_alpha:vital_channel': makeVitalChannel({ current: 30, capacity: 100 }),
    }
    const crossStepShopAfter: Record<string, ResourceChannel> = {
      'bag:token': {
        ...crossStepShopBefore['bag:token']!,
        estimate: { lower: 80, upper: 80, capacity: 500, confidence: 1 },
      },
      'unit_alpha:vital_channel': makeVitalChannel({ current: 80, capacity: 100 }),
    }
    const shopMultiLimitedState = createHomeostaticLogisticsState({
      channels: Object.values(crossStepShopBefore),
      anchors: [
        {
          anchorId: 'shop_receipt_ledger',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'hub_shop' },
          interactionKey: 'buy_item',
          preconditions: [],
          conversions: [
            {
              conversionId: 'pack_lim_3',
              consumes: [{ channelId: 'bag:token', amount: 20 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 10,
          evidenceRefs: ['ev-init'],
        },
      ],
    })
    const step16Buy = adjudicateServiceAnchorInteraction(shopMultiLimitedState, {
      anchorId: 'shop_receipt_ledger',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_item', receiptId: 'rcpt-step-16', conversionId: 'pack_lim_3' },
      beforeChannels: crossStepShopBefore,
      afterChannels: crossStepShopAfter,
      stepIndex: 16,
    })
    expect(step16Buy.anchor.successfulUses).toBe(1)
    expect(step16Buy.anchor.conversions[0]!.usedCount).toBe(1)

    const step17OtherBuy = adjudicateServiceAnchorInteraction(step16Buy.state, {
      anchorId: 'shop_receipt_ledger',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_item', receiptId: 'rcpt-step-17', conversionId: 'pack_lim_3' },
      beforeChannels: crossStepShopBefore,
      afterChannels: crossStepShopAfter,
      stepIndex: 17,
    })
    expect(step17OtherBuy.anchor.successfulUses).toBe(2)
    expect(step17OtherBuy.anchor.conversions[0]!.usedCount).toBe(2)

    const step18ReplaySameReceipt = adjudicateServiceAnchorInteraction(step17OtherBuy.state, {
      anchorId: 'shop_receipt_ledger',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_item', receiptId: 'rcpt-step-16', conversionId: 'pack_lim_3' },
      beforeChannels: crossStepShopBefore,
      afterChannels: crossStepShopAfter,
      stepIndex: 18,
    })
    expect(step18ReplaySameReceipt.anchor.successfulUses).toBe(2)
    expect(step18ReplaySameReceipt.anchor.conversions[0]!.usedCount).toBe(2)
    expect(step18ReplaySameReceipt.anchor.lastSuccessfulUseStep).toBe(17)

    const rolledTo17 = reconcileLogisticsTimelineEpoch(step18ReplaySameReceipt.state, {
      timelineEpoch: 0,
      restoredStep: 17,
    })
    expect(rolledTo17.anchors.shop_receipt_ledger!.successfulUses).toBe(2)
    expect(rolledTo17.anchors.shop_receipt_ledger!.conversions[0]!.usedCount).toBe(2)

    const rolledTo16 = reconcileLogisticsTimelineEpoch(step18ReplaySameReceipt.state, {
      timelineEpoch: 0,
      restoredStep: 16,
    })
    expect(rolledTo16.anchors.shop_receipt_ledger!.successfulUses).toBe(1)
    expect(rolledTo16.anchors.shop_receipt_ledger!.conversions[0]!.usedCount).toBe(1)

    // (b) Final `maxUses = 1` purchase co-arriving with post-click catalog `observedConversions: [{ ..., maxUses: 1, usedCount: 1 }]`
    // MUST attribute the causal transaction (`successfulUses = 1, usedCount = 1, usageEvents = [16]`) and roll back to `0` at step 15!
    const finalUseShopState = createHomeostaticLogisticsState({
      channels: Object.values(crossStepShopBefore),
      anchors: [
        {
          anchorId: 'shop_final_use',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'hub_shop' },
          interactionKey: 'buy_final',
          preconditions: [],
          conversions: [
            {
              conversionId: 'pack_max_1',
              consumes: [{ channelId: 'bag:token', amount: 20 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 10,
          evidenceRefs: ['ev-fin'],
        },
      ],
    })
    const finalBuyCoArrival = adjudicateServiceAnchorInteraction(finalUseShopState, {
      anchorId: 'shop_final_use',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_final', receiptId: 'rcpt-fin-1', conversionId: 'pack_max_1' },
      observedConversions: [
        {
          conversionId: 'pack_max_1',
          consumes: [{ channelId: 'bag:token', amount: 20 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 1,
          usedCount: 1,
        },
      ],
      beforeChannels: crossStepShopBefore,
      afterChannels: crossStepShopAfter,
      stepIndex: 16,
    })
    expect(finalBuyCoArrival.outcome).toBe('effect_verified_and_exhausted')
    expect(finalBuyCoArrival.anchor.successfulUses).toBe(1)
    expect(finalBuyCoArrival.anchor.conversions[0]!.usedCount).toBe(1)
    expect(finalBuyCoArrival.anchor.conversions[0]!.usageEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 16, receiptId: 'rcpt-fin-1' },
    ])

    const rolledBeforeFinalBuy = reconcileLogisticsTimelineEpoch(finalBuyCoArrival.state, {
      timelineEpoch: 0,
      restoredStep: 15,
    })
    expect(rolledBeforeFinalBuy.anchors.shop_final_use!.conversions[0]!.usedCount).toBe(0)
    expect(rolledBeforeFinalBuy.anchors.shop_final_use!.verification).toBe('effect_verified')

    // (c) Compatible snapshot / conversion carrying `baselineUsedCount: 0` without `baselineExplicit` flag
    // preserves `baselineUsedCount === 0` across snapshot restore and snapshot-less rollback!
    const compatibleSnap: LogisticsWorldlineSnapshot = {
      checkpointId: 'cp-legacy-zero-base',
      timelineEpoch: 0,
      savedAtStep: 10,
      mode: 'normal',
      channels: createNullProtoRecord(),
      fieldConversions: createNullProtoRecord(),
      anchorUsage: {
        shop_final_use: {
          verification: 'interface_verified',
          successfulUses: 0,
          failedUses: 0,
          conversionUsedCounts: { pack_max_1: 0 },
          conversionBaselineUsedCounts: { pack_max_1: 0 },
        },
      },
      capabilityVersion: 'cap-v1',
      routeConditionVersion: 'route-v1',
      frontierProgressVersion: 0,
      cycleHistory: createNullProtoRecord(),
    }
    const restoredFromCompatSnap = reconcileLogisticsTimelineEpoch(finalBuyCoArrival.state, {
      timelineEpoch: 0,
      snapshot: compatibleSnap,
    })
    expect(restoredFromCompatSnap.anchors.shop_final_use!.conversions[0]!.baselineUsedCount).toBe(0)
    expect(restoredFromCompatSnap.anchors.shop_final_use!.conversions[0]!.baselineExplicit).toBe(true)
    expect(restoredFromCompatSnap.anchors.shop_final_use!.conversions[0]!.usedCount).toBe(0)

    // 5) Extra P1: Dynamic `registrationOrder` allocation bounds at `M - 1` and `M = MAX_VALID_REGISTRATION_ORDER`!
    const stateAtMMinusOne = createHomeostaticLogisticsState({
      channels: [
        {
          ...makeVitalChannel({ channelId: 'ch_m_minus_1', current: 50, capacity: 100 }),
          registrationOrder: MAX_VALID_REGISTRATION_ORDER - 1,
        },
      ],
    })
    // Adding 1 new channel reaches `M` cleanly; adding 2 new channels attempts `M + 1` and MUST throw immediately!
    const stateReachingM = observeAndDecayResourceChannels(stateAtMMinusOne, {
      stepIndex: 5,
      observations: [{ channelId: 'ch_at_m', value: 60, capacity: 100 }],
    })
    expect(stateReachingM.channels.ch_at_m!.registrationOrder).toBe(MAX_VALID_REGISTRATION_ORDER)
    expect(() =>
      observeAndDecayResourceChannels(stateAtMMinusOne, {
        stepIndex: 5,
        observations: [
          { channelId: 'ch_at_m', value: 60, capacity: 100 },
          { channelId: 'ch_overflow', value: 70, capacity: 100 },
        ],
      }),
    ).toThrow(/MAX_VALID_REGISTRATION_ORDER/)

    // Updating an existing channel when state already holds `registrationOrder = M` MUST succeed without eager throw!
    const updatedExistingAtM = observeAndDecayResourceChannels(stateReachingM, {
      stepIndex: 6,
      observations: [{ channelId: 'ch_at_m', value: 65, capacity: 100 }],
    })
    expect(updatedExistingAtM.channels.ch_at_m!.estimate?.lower).toBe(65)
    expect(v.safeParse(HomeostaticLogisticsStateSchema, updatedExistingAtM).success).toBe(true)

    // Same lazy update guarantee on `routeEdges` at `M` across `recordRouteEdgeTraversal` and both topology syncs!
    const stateWithEdgeAtM = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 80, capacity: 100 })],
      routeEdges: [
        {
          ...makeDeterministicEdge({
            fromNode: 'node_u',
            toNode: 'node_v',
            actionSignature: 'act_uv',
            contextKey: 'default',
            lossAmount: 1,
          }),
          registrationOrder: MAX_VALID_REGISTRATION_ORDER,
        },
      ],
    })
    const updatedEdgeAtM = recordRouteEdgeTraversal(stateWithEdgeAtM, {
      fromNode: 'node_u',
      toNode: 'node_v',
      actionSignature: 'act_uv',
      contextKey: 'default',
      durationCost: 1,
      resourceLosses: [],
    })
    expect(updatedEdgeAtM.routeEdges[makeRouteEdgeKey('node_u', 'act_uv', 'node_v', 'default')]!.traversalCount).toBe(4)
    expect(() =>
      recordRouteEdgeTraversal(stateWithEdgeAtM, {
        fromNode: 'node_u',
        toNode: 'node_w_overflow',
        actionSignature: 'act_uw',
        contextKey: 'default',
        durationCost: 1,
        resourceLosses: [],
      }),
    ).toThrow(/MAX_VALID_REGISTRATION_ORDER/)

    let sgExistingOnly = createUnifiedStateGraph()
    sgExistingOnly = recordStateGraphTransition(sgExistingOnly, {
      fromSceneKey: 'node_u',
      actionSig: 'act_uv',
      toSceneKey: 'node_v',
      uiChanged: true,
      stepIndex: 2,
    })
    const syncedExistingSg = syncDirectedTopologyFromStateGraph(stateWithEdgeAtM, sgExistingOnly, 'default')
    expect(syncedExistingSg.routeEdges[makeRouteEdgeKey('node_u', 'act_uv', 'node_v', 'default')]!.registrationOrder).toBe(
      MAX_VALID_REGISTRATION_ORDER,
    )

    const vmExistingOnly: GenericVisualPlaceMemory = {
      nextId: 2,
      anchors: [
        {
          placeId: 'node_u',
          perceptualHash: '0000000000000001',
          firstSeenStep: 1,
          lastSeenStep: 2,
          visitCount: 2,
          transitions: {
            act_uv: { node_v: { toPlaceId: 'node_v', count: 1, lastStep: 2, isLargeJump: false } },
          },
        },
      ],
    }
    const syncedExistingVm = syncDirectedTopologyFromVisualPlaceMemory(stateWithEdgeAtM, vmExistingOnly, 'default')
    expect(syncedExistingVm.routeEdges[makeRouteEdgeKey('node_u', 'act_uv', 'node_v', 'default')]!.registrationOrder).toBe(
      MAX_VALID_REGISTRATION_ORDER,
    )
  })

  it('r10-i2: enforces strictly transitive topology ordering (rejecting mixed explicit/implicit plain-Record cycles), zero return-path borrowing on unexplored destinations colliding with real nodes, and bidirectional (sigma / sigma^-1) full LogisticsDecision isomorphism across bookmark resume and all 14 SemanticPredicate variants', () => {
    // 1) I2-01 A: Astra's non-transitive triple `A(explicitOrder=0, lastStep=3), B(explicitOrder=1, lastStep=1), C(unnumbered, lastStep=2)`
    // MUST fail closed on unordered plain-Record StateGraph & VisualPlaceMemory, while `orderedTransitions` reserves `{0, 1}`
    // upfront and assigns `C -> 2` deterministically regardless of integer-key action names!
    let mixedGraph = createUnifiedStateGraph()
    mixedGraph = recordStateGraphTransition(mixedGraph, {
      fromSceneKey: 'hub_0',
      actionSig: '2',
      toSceneKey: 'dest_a',
      uiChanged: true,
      stepIndex: 3,
    })
    mixedGraph = recordStateGraphTransition(mixedGraph, {
      fromSceneKey: 'hub_0',
      actionSig: '10',
      toSceneKey: 'dest_b',
      uiChanged: true,
      stepIndex: 1,
    })
    mixedGraph = recordStateGraphTransition(mixedGraph, {
      fromSceneKey: 'hub_0',
      actionSig: '1',
      toSceneKey: 'dest_c',
      uiChanged: true,
      stepIndex: 2,
    })
    const partialOrderMap = new Map<string, number>([
      [makeStepTripletKey('hub_0', '2', 'dest_a'), 0],
      [makeStepTripletKey('hub_0', '10', 'dest_b'), 1],
    ])
    const emptyBase = createHomeostaticLogisticsState()
    expect(() =>
      syncDirectedTopologyFromStateGraph(emptyBase, mixedGraph, 'default', {
        transitionOrderMap: partialOrderMap,
      }),
    ).toThrow(/mixed explicit and implicit registrationOrder/)

    const mixedVisualMemory: GenericVisualPlaceMemory = {
      nextId: 2,
      anchors: [
        {
          placeId: 'hub_0',
          perceptualHash: '0000000000000001',
          firstSeenStep: 1,
          lastSeenStep: 3,
          visitCount: 3,
          transitions: {
            2: { dest_a: { toPlaceId: 'dest_a', count: 1, lastStep: 3, isLargeJump: false } },
            10: { dest_b: { toPlaceId: 'dest_b', count: 1, lastStep: 1, isLargeJump: false } },
            1: { dest_c: { toPlaceId: 'dest_c', count: 1, lastStep: 2, isLargeJump: false } },
          },
        },
      ],
    }
    expect(() =>
      syncDirectedTopologyFromVisualPlaceMemory(emptyBase, mixedVisualMemory, 'default', {
        transitionOrderMap: partialOrderMap,
      }),
    ).toThrow(/mixed explicit and implicit registrationOrder/)

    const syncedOrderedMixed = syncDirectedTopologyFromStateGraph(emptyBase, mixedGraph, 'default', {
      orderedTransitions: [
        { fromSceneKey: 'hub_0', actionSignature: '1', toSceneKey: 'dest_c', count: 1, lastStep: 2 },
        { fromSceneKey: 'hub_0', actionSignature: '2', toSceneKey: 'dest_a', count: 1, lastStep: 3, registrationOrder: 0 },
        { fromSceneKey: 'hub_0', actionSignature: '10', toSceneKey: 'dest_b', count: 1, lastStep: 1, registrationOrder: 1 },
      ],
    })
    expect(syncedOrderedMixed.routeEdges[makeRouteEdgeKey('hub_0', '2', 'dest_a', 'default')]!.registrationOrder).toBe(0)
    expect(syncedOrderedMixed.routeEdges[makeRouteEdgeKey('hub_0', '10', 'dest_b', 'default')]!.registrationOrder).toBe(1)
    expect(syncedOrderedMixed.routeEdges[makeRouteEdgeKey('hub_0', '1', 'dest_c', 'default')]!.registrationOrder).toBe(2)

    // 2) I2-01 B: Active bookmark at `F`, serviceable anchor `K`, unexplored push `probe` (`unexploredDestination: true`,
    // placeholder `toNode = JSON.stringify(['F', 'probe'])`, zero estimated loss), AND an unrelated real node `R` whose
    // ID is literally `JSON.stringify(['F', 'probe'])` with a safe route `R -> K`.
    // `computeStrictRoundTrip()` MUST NEVER borrow `R -> K` to pop the bookmark and return `mode: 'normal'`!
    const collidingRealNodeR = JSON.stringify(['F', 'probe'])
    const buildBookmarkUnexploredCollisionState = (realNodeName: string) =>
      createHomeostaticLogisticsState({
        mode: 'resume_frontier',
        channels: [makeVitalChannel({ current: 90, capacity: 100, safetyReserve: 10 })],
        anchors: [makeRepeatableHealAnchor('anchor_k', 'K')],
        activeBookmark: {
          bookmarkId: 'bm-f-probe',
          campaignId: 'camp-1',
          timelineEpoch: 0,
          parentGoalId: 'goal-1',
          suspendedObjectiveId: 'obj-1',
          linkedLeadIds: [],
          frontierNodeId: 'F',
          frontierFingerprint: 'F',
          originAnchorIds: ['anchor_k'],
          originAnchorNodeIds: ['K'],
          resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'F' }],
          remainingActiveBudget: 10,
          progressEvidenceRefs: [],
          suspendedAtStep: 4,
          reason: 'resupply',
        },
        routeEdges: [
          makeDeterministicEdge({ fromNode: 'K', toNode: 'F', actionSignature: 'kf', lossAmount: 2 }),
          makeDeterministicEdge({ fromNode: 'F', toNode: 'K', actionSignature: 'fk', lossAmount: 2 }),
          makeDeterministicEdge({ fromNode: realNodeName, toNode: 'K', actionSignature: 'rk_safe', lossAmount: 1 }),
        ],
      })

    const evalWithCollidingR = evaluateHomeostaticLogistics(
      buildBookmarkUnexploredCollisionState(collidingRealNodeR),
      {
        currentNode: 'F',
        stepIndex: 12,
        proposedAdvance: {
          optionId: 'opt_probe',
          fromNode: 'F',
          toNode: collidingRealNodeR,
          actionSignature: 'probe',
          unexploredDestination: true,
          estimatedLossSamples: [[]],
        },
        candidateUnexploredExits: [{ actionSignature: 'probe', estimatedLossSamples: [[]] }],
      },
    )
    const evalWithRenamedR = evaluateHomeostaticLogistics(
      buildBookmarkUnexploredCollisionState('unrelated_real_node_r'),
      {
        currentNode: 'F',
        stepIndex: 12,
        proposedAdvance: {
          optionId: 'opt_probe',
          fromNode: 'F',
          toNode: collidingRealNodeR,
          actionSignature: 'probe',
          unexploredDestination: true,
          estimatedLossSamples: [[]],
        },
        candidateUnexploredExits: [{ actionSignature: 'probe', estimatedLossSamples: [[]] }],
      },
    )
    expect(evalWithCollidingR.decision.mode).not.toBe('normal')
    expect(evalWithCollidingR.decision.preemptActiveObjective).toBe(true)
    expect(evalWithCollidingR.decision).toEqual(evalWithRenamedR.decision)

    // 3) I2-01 C: Type-directed structural decision functor covering `bookmark`, `resumedBookmark`, all 14 `SemanticPredicate`
    // variants, synthetic unexplored `toNode`, and bidirectional (`sigma` & `sigma^-1` non-involution 3-cycles!) isomorphism!
    const mapAtom = (atom: string, sigma: ReadonlyMap<string, string>): string => sigma.get(atom) ?? atom

    const mapProseReason = (prose: string, sigma: ReadonlyMap<string, string>): string =>
      prose.replace(/"(?:\\.|[^"\\])*"/g, (quotedToken) => {
        try {
          const decoded: unknown = JSON.parse(quotedToken)
          if (typeof decoded === 'string') {
            if (decoded.startsWith('[')) {
              const parsedSig: unknown = JSON.parse(decoded)
              if (Array.isArray(parsedSig) && parsedSig.length === 7)
                return JSON.stringify(mapCycleSignatureStructurally(decoded, sigma))
            }
            return JSON.stringify(mapAtom(decoded, sigma))
          }
        }
        catch {
          return quotedToken
        }
        return quotedToken
      })

    function mapCycleSignatureStructurally(sig: string, sigma: ReadonlyMap<string, string>): string {
      const parsed = JSON.parse(sig) as [
        number,
        string,
        string,
        string | null,
        string[],
        string,
        string,
      ]
      return JSON.stringify([
        parsed[0],
        mapAtom(parsed[1], sigma),
        mapAtom(parsed[2], sigma),
        parsed[3] === null ? null : mapAtom(parsed[3], sigma),
        parsed[4].map(id => mapAtom(id, sigma)),
        mapAtom(parsed[5], sigma),
        mapAtom(parsed[6], sigma),
      ])
    }

    function mapBookmarkIdStructurally(bmId: string, sigma: ReadonlyMap<string, string>): string {
      if (bmId.startsWith('[')) {
        try {
          const parsed: unknown = JSON.parse(bmId)
          if (Array.isArray(parsed) && parsed.length === 2 && typeof parsed[0] === 'string' && typeof parsed[1] === 'number')
            return JSON.stringify([mapAtom(parsed[0], sigma), parsed[1]])
          if (Array.isArray(parsed) && parsed.length === 3 && parsed[0] === '$bm' && typeof parsed[1] === 'string' && typeof parsed[2] === 'number')
            return JSON.stringify(['$bm', mapAtom(parsed[1], sigma), parsed[2]])
        }
        catch {
          // Fall through to atomic bookmark ID
        }
      }
      return mapAtom(bmId, sigma)
    }

    function mapPredicateStructurally(pred: SemanticPredicate, sigma: ReadonlyMap<string, string>): SemanticPredicate {
      switch (pred.kind) {
        case 'text_matches':
          return { ...pred, pattern: mapAtom(pred.pattern, sigma) }
        case 'element_present':
          return {
            ...pred,
            nameIncludes: mapAtom(pred.nameIncludes, sigma),
            ...(pred.role !== undefined ? { role: mapAtom(pred.role, sigma) } : {}),
          }
        case 'element_absent':
          return { ...pred, nameIncludes: mapAtom(pred.nameIncludes, sigma) }
        case 'scene_changed_from':
          return { ...pred, sceneKey: mapAtom(pred.sceneKey, sigma) }
        case 'scene_matches':
          return { ...pred, prefixOrExact: mapAtom(pred.prefixOrExact, sigma) }
        case 'no_active_dialog':
        case 'score_at_least':
        case 'score_increased':
        case 'canonical_progress':
          return { ...pred }
        case 'surface_changed':
          return {
            ...pred,
            ...(pred.baselineHash !== undefined ? { baselineHash: mapAtom(pred.baselineHash, sigma) } : {}),
          }
        case 'entity_attr_equals':
          return {
            ...pred,
            entityKey: mapAtom(pred.entityKey, sigma),
            attr: mapAtom(pred.attr, sigma),
            expected: typeof pred.expected === 'string' ? mapAtom(pred.expected, sigma) : pred.expected,
          }
        case 'entity_attr_increased':
          return {
            ...pred,
            entityKey: mapAtom(pred.entityKey, sigma),
            attr: mapAtom(pred.attr, sigma),
          }
        case 'all':
        case 'any':
          return {
            ...pred,
            predicates: pred.predicates.map(child => mapPredicateStructurally(child, sigma)),
          }
        default: {
          const exhaustive: never = pred
          return exhaustive
        }
      }
    }

    function mapRouteStepStructurally(step: LogisticsRouteStep, sigma: ReadonlyMap<string, string>): LogisticsRouteStep {
      const mappedFrom = mapAtom(step.fromNode, sigma)
      const mappedAction = mapAtom(step.actionSignature, sigma)
      const mappedTo = step.unexploredDestination
        ? JSON.stringify([mappedFrom, mappedAction])
        : mapAtom(step.toNode, sigma)
      return {
        ...step,
        fromNode: mappedFrom,
        toNode: mappedTo,
        actionSignature: mappedAction,
        contextKey: step.implicitContextKey ? step.contextKey : mapAtom(step.contextKey, sigma),
      }
    }

    function mapBookmarkStructurally(
      bm: SuspendedFrontierBookmark,
      sigma: ReadonlyMap<string, string>,
    ): SuspendedFrontierBookmark {
      return {
        ...bm,
        bookmarkId: mapBookmarkIdStructurally(bm.bookmarkId, sigma),
        campaignId: mapAtom(bm.campaignId, sigma),
        parentGoalId: mapAtom(bm.parentGoalId, sigma),
        suspendedObjectiveId: mapAtom(bm.suspendedObjectiveId, sigma),
        linkedLeadIds: bm.linkedLeadIds.map(id => mapAtom(id, sigma)),
        frontierNodeId: mapAtom(bm.frontierNodeId, sigma),
        frontierFingerprint: mapAtom(bm.frontierFingerprint, sigma),
        ...(bm.triggerDeficitChannelIds
          ? { triggerDeficitChannelIds: bm.triggerDeficitChannelIds.map(id => mapAtom(id, sigma)) }
          : {}),
        ...(bm.activeCycleSignature
          ? { activeCycleSignature: mapCycleSignatureStructurally(bm.activeCycleSignature, sigma) }
          : {}),
        ...(bm.corridorNodeIds
          ? { corridorNodeIds: bm.corridorNodeIds.map(id => mapAtom(id, sigma)) }
          : {}),
        ...(bm.originAnchorIds
          ? { originAnchorIds: bm.originAnchorIds.map(id => mapAtom(id, sigma)) }
          : {}),
        ...(bm.originAnchorNodeIds
          ? { originAnchorNodeIds: bm.originAnchorNodeIds.map(id => mapAtom(id, sigma)) }
          : {}),
        resumePredicates: bm.resumePredicates.map(p => mapPredicateStructurally(p, sigma)),
        progressEvidenceRefs: bm.progressEvidenceRefs.map(r => mapAtom(r, sigma)),
        reason: mapProseReason(bm.reason, sigma),
      }
    }

    function mapDecisionStructurally(dec: LogisticsDecision, sigma: ReadonlyMap<string, string>): LogisticsDecision {
      return {
        ...dec,
        ...(dec.bottleneckChannelId !== undefined ? { bottleneckChannelId: mapAtom(dec.bottleneckChannelId, sigma) } : {}),
        ...(dec.selectedAnchorId !== undefined ? { selectedAnchorId: mapAtom(dec.selectedAnchorId, sigma) } : {}),
        ...(dec.recommendedFieldConversionId !== undefined
          ? { recommendedFieldConversionId: mapAtom(dec.recommendedFieldConversionId, sigma) }
          : {}),
        ...(dec.plannedRoute
          ? { plannedRoute: dec.plannedRoute.map(s => mapRouteStepStructurally(s, sigma)) }
          : {}),
        ...(dec.recommendedExplorationEdge
          ? { recommendedExplorationEdge: mapRouteStepStructurally(dec.recommendedExplorationEdge, sigma) }
          : {}),
        ...(dec.bookmark ? { bookmark: mapBookmarkStructurally(dec.bookmark, sigma) } : {}),
        ...(dec.resumedBookmark ? { resumedBookmark: mapBookmarkStructurally(dec.resumedBookmark, sigma) } : {}),
        ...(dec.cycleSignature !== undefined
          ? { cycleSignature: mapCycleSignatureStructurally(dec.cycleSignature, sigma) }
          : {}),
        reason: mapProseReason(dec.reason, sigma),
      }
    }

    // Non-involution 3-cycles (`sigma != sigma^-1`!) including collision with synthetic `JSON.stringify(['node_f', 'act_probe'])`!
    const cycles: string[][] = [
      ['node_k', 'resumedBookmark', '2'],
      ['node_m', 'plannedRoute', '10'],
      ['node_f', JSON.stringify(['node_f', 'act_probe']), '1'],
      ['node_next', 'unanchored', '__proto__'],
      ['act_km', 'toNode', 'act_mf'],
      ['act_fm', 'fromNode', 'act_mk'],
      ['act_push', 'act_ret', 'act_probe'],
      ['anchor_main', 'selectedAnchorId', 'constructor'],
      ['unit_v:vital', 'bottleneckChannelId', 'valueOf'],
      ['ctx_main', 'contextKey', 'default_ctx'],
      ['bm_resume_all14', 'bookmarkId', 'resumed_id'],
      ['camp_alpha', '$bm', 'camp_beta'],
      ['goal_alpha', 'mode', 'goal_beta'],
      ['obj_alpha', 'reason', 'obj_beta'],
      ['lead_1', 'safetyMargin', 'lead_2'],
      ['pat_txt', 'elem_a', 'elem_b'],
      ['ent_key', 'attr_k', 'hash_0'],
    ]
    const sigmaFwd = new Map<string, string>()
    const sigmaInv = new Map<string, string>()
    for (const cyc of cycles) {
      for (let i = 0; i < cyc.length; i += 1) {
        const cur = cyc[i]!
        const nxt = cyc[(i + 1) % cyc.length]!
        sigmaFwd.set(cur, nxt)
        sigmaInv.set(nxt, cur)
      }
    }
    const f = (id: string): string => mapAtom(id, sigmaFwd)

    const buildAll14Predicates = (fn: (id: string) => string): SemanticPredicate[] => [
      {
        kind: 'all',
        predicates: [
          { kind: 'text_matches', pattern: fn('pat_txt') },
          { kind: 'element_present', nameIncludes: fn('elem_a'), role: fn('goal_alpha'), enabledOnly: true },
          { kind: 'element_absent', nameIncludes: fn('elem_b') },
          { kind: 'scene_changed_from', sceneKey: fn('node_k') },
          { kind: 'scene_matches', prefixOrExact: fn('node_f') },
          { kind: 'no_active_dialog', minStableFrames: 2 },
          { kind: 'score_at_least', minScore: 10 },
        ],
      },
      {
        kind: 'any',
        predicates: [
          { kind: 'score_increased', baselineScore: 5 },
          { kind: 'surface_changed', baselineHash: fn('hash_0') },
          { kind: 'canonical_progress' },
          { kind: 'entity_attr_equals', entityKey: fn('ent_key'), attr: fn('attr_k'), expected: fn('pat_txt') },
          { kind: 'entity_attr_increased', entityKey: fn('ent_key'), attr: fn('attr_k'), baselineValue: 1, minDelta: 1 },
        ],
      },
    ]

    const buildResumeWorld = (fn: (id: string) => string) =>
      createHomeostaticLogisticsState({
        mode: 'service_interaction',
        channels: [
          makeVitalChannel({ channelId: fn('unit_v:vital'), ownerKey: fn('anchor_main'), current: 100, capacity: 100, safetyReserve: 10 }),
        ],
        anchors: [
          makeRepeatableHealAnchor(fn('anchor_main'), fn('node_k'), 'effect_verified', [fn('unit_v:vital')]),
        ],
        activeBookmark: {
          bookmarkId: fn('bm_resume_all14'),
          campaignId: fn('camp_alpha'),
          timelineEpoch: 0,
          parentGoalId: fn('goal_alpha'),
          suspendedObjectiveId: fn('obj_alpha'),
          linkedLeadIds: [fn('lead_1')],
          frontierNodeId: fn('node_f'),
          frontierFingerprint: fn('node_f'),
          triggerDeficitChannelIds: [fn('unit_v:vital')],
          corridorNodeIds: [fn('node_m')],
          originAnchorIds: [fn('anchor_main')],
          originAnchorNodeIds: [fn('node_k')],
          resumePredicates: buildAll14Predicates(fn),
          remainingActiveBudget: 14,
          progressEvidenceRefs: [fn('lead_1')],
          suspendedAtStep: 5,
          reason: `Suspended at ${JSON.stringify(fn('node_f'))}`,
        },
        routeEdges: [
          makeDeterministicEdge({ fromNode: fn('node_k'), toNode: fn('node_m'), actionSignature: fn('act_km'), contextKey: fn('ctx_main'), vitalChannelId: fn('unit_v:vital'), lossAmount: 5 }),
          makeDeterministicEdge({ fromNode: fn('node_m'), toNode: fn('node_f'), actionSignature: fn('act_mf'), contextKey: fn('ctx_main'), vitalChannelId: fn('unit_v:vital'), lossAmount: 5 }),
          makeDeterministicEdge({ fromNode: fn('node_f'), toNode: fn('node_m'), actionSignature: fn('act_fm'), contextKey: fn('ctx_main'), vitalChannelId: fn('unit_v:vital'), lossAmount: 5 }),
          makeDeterministicEdge({ fromNode: fn('node_m'), toNode: fn('node_k'), actionSignature: fn('act_mk'), contextKey: fn('ctx_main'), vitalChannelId: fn('unit_v:vital'), lossAmount: 5 }),
          makeDeterministicEdge({ fromNode: fn('node_f'), toNode: fn('node_next'), actionSignature: fn('act_push'), contextKey: fn('ctx_main'), vitalChannelId: fn('unit_v:vital'), lossAmount: 10 }),
          makeDeterministicEdge({ fromNode: fn('node_next'), toNode: fn('node_f'), actionSignature: fn('act_ret'), contextKey: fn('ctx_main'), vitalChannelId: fn('unit_v:vital'), lossAmount: 10 }),
        ],
      })

    // (i) Mid-recovery `resume_frontier` decision with `resumedBookmark` populated
    const resumeId = evaluateHomeostaticLogistics(buildResumeWorld(s => s), {
      currentNode: 'node_k',
      stepIndex: 9,
    })
    const resumeSigma = evaluateHomeostaticLogistics(buildResumeWorld(f), {
      currentNode: f('node_k'),
      stepIndex: 9,
    })
    expect(resumeId.decision.mode).toBe('resume_frontier')
    expect(resumeId.decision.resumedBookmark).toBeDefined()
    expect(mapDecisionStructurally(resumeId.decision, sigmaFwd)).toEqual(resumeSigma.decision)
    expect(mapDecisionStructurally(resumeSigma.decision, sigmaInv)).toEqual(resumeId.decision)

    // (ii) Frontier arrival `normal` bookmark-pop decision with `resumedBookmark` populated
    const popId = evaluateHomeostaticLogistics(buildResumeWorld(s => s), {
      currentNode: 'node_f',
      stepIndex: 11,
    })
    const popSigma = evaluateHomeostaticLogistics(buildResumeWorld(f), {
      currentNode: f('node_f'),
      stepIndex: 11,
    })
    expect(popId.decision.mode).toBe('normal')
    expect(popId.decision.resumedBookmark).toBeDefined()
    expect(mapDecisionStructurally(popId.decision, sigmaFwd)).toEqual(popSigma.decision)
    expect(mapDecisionStructurally(popSigma.decision, sigmaInv)).toEqual(popId.decision)

    // (iii) Unexplored exit at bookmarked `node_f` when real node `JSON.stringify(['node_f', 'act_probe'])` is in the 3-cycle!
    const buildUnexploredCycleCollisionWorld = (fn: (id: string) => string) =>
      createHomeostaticLogisticsState({
        mode: 'conserve_and_seek_anchor',
        channels: [
          makeVitalChannel({ channelId: fn('unit_v:vital'), ownerKey: fn('anchor_main'), current: 14, capacity: 100, safetyReserve: 10 }),
        ],
        anchors: [
          makeRepeatableHealAnchor(fn('anchor_main'), fn(JSON.stringify(['node_f', 'act_probe'])), 'exhausted', [fn('unit_v:vital')]),
        ],
        routeEdges: [
          makeDeterministicEdge({
            fromNode: fn(JSON.stringify(['node_f', 'act_probe'])),
            toNode: fn('node_k'),
            actionSignature: fn('act_ret'),
            contextKey: fn('ctx_main'),
            vitalChannelId: fn('unit_v:vital'),
            lossAmount: 1,
          }),
        ],
      })

    const unexpCollId = evaluateHomeostaticLogistics(buildUnexploredCycleCollisionWorld(s => s), {
      currentNode: 'node_f',
      stepIndex: 14,
      candidateUnexploredExits: [{ actionSignature: 'act_probe', contextKey: 'ctx_main' }],
    })
    const unexpCollSigma = evaluateHomeostaticLogistics(buildUnexploredCycleCollisionWorld(f), {
      currentNode: f('node_f'),
      stepIndex: 14,
      candidateUnexploredExits: [{ actionSignature: f('act_probe'), contextKey: f('ctx_main') }],
    })
    expect(unexpCollId.decision.recommendedExplorationEdge?.unexploredDestination).toBe(true)
    expect(mapDecisionStructurally(unexpCollId.decision, sigmaFwd)).toEqual(unexpCollSigma.decision)
    expect(mapDecisionStructurally(unexpCollSigma.decision, sigmaInv)).toEqual(unexpCollId.decision)
  })

  it('r11-p0: preserves exact multi-channel joint survival fatality (15/64 > 0.2) across 4096 vs 5120 non-critical stock AND critical-channel combinations, and blocks lethal exploration recommendations', () => {
    // 1) Counterexample A (Non-critical stock S1, S2, S3 projection + physical-triple joint survival):
    // Survival X = 20/100 (reserve 2), Y = 20/100 (reserve 2), alpha = 0.2.
    // C1: 32 samples (4 with X: 20, each with distinct non-critical stock S1 loss) -> P(F_X) = 1/8 < 0.2.
    // C2: 32 samples (4 with Y: 20, each with distinct non-critical stock S2 loss) -> P(F_Y) = 1/8 < 0.2.
    // C3: 4 samples (32*32*4 = 4096) vs 5 samples (32*32*5 = 5120) with 0 survival loss and distinct S3 loss.
    // Joint fatal probability P(F_X U F_Y) = 1 - (7/8)^2 = 15/64 = 0.234375 > 0.2!
    const makeStockChannel = (id: string): ResourceChannel => ({
      channelId: id,
      ownerKey: 'bag',
      role: 'stock',
      unitKey: 'supply',
      estimate: { lower: 100, upper: 100, capacity: 100, confidence: 1 },
      refreshScope: 'persistent',
      depletionEffect: 'reduced_options',
      evidenceRefs: ['ev-s'],
      lastObservedAt: 1,
    })

    const buildCrossContextStockWorld = (c3SampleCount: number, withAnchorAtOrigin: boolean) => {
      const c1Samples: ResourceAmount[][] = Array.from({ length: 32 }, (_, i) => [
        { channelId: 'bag:s1', amount: i + 1 },
        ...(i < 4 ? [{ channelId: 'unit_x:vital', amount: 20 }] : []),
      ])
      const c2Samples: ResourceAmount[][] = Array.from({ length: 32 }, (_, i) => [
        { channelId: 'bag:s2', amount: i + 1 },
        ...(i < 4 ? [{ channelId: 'unit_y:vital', amount: 20 }] : []),
      ])
      const c3Samples: ResourceAmount[][] = Array.from({ length: c3SampleCount }, (_, i) => [
        { channelId: 'bag:s3', amount: i + 1 },
      ])
      return createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 100, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 20, capacity: 100, safetyReserve: 2 }),
          makeStockChannel('bag:s1'),
          makeStockChannel('bag:s2'),
          makeStockChannel('bag:s3'),
        ],
        anchors: withAnchorAtOrigin
          ? [makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', ['unit_x:vital', 'unit_y:vital'])]
          : [],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'act_ab',
            contextKey: 'ctx_c1',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: c1Samples,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-c1'],
          },
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'act_ab',
            contextKey: 'ctx_c2',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: c2Samples,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-c2'],
          },
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'act_ab',
            contextKey: 'ctx_c3',
            traversalCount: c3SampleCount,
            successfulArrivalCount: c3SampleCount,
            durationSamples: Array.from({ length: c3SampleCount }, () => 1),
            resourceLossSamples: c3Samples,
            outcomeSamples: Array.from({ length: c3SampleCount }, () => 'clean' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-c3'],
          },
          makeDeterministicEdge({
            fromNode: 'node_b',
            toNode: 'node_a',
            actionSignature: 'act_ba',
            contextKey: 'ctx_c3',
            vitalChannelId: 'unit_x:vital',
            lossAmount: 0,
          }),
          makeDeterministicEdge({
            fromNode: 'node_a',
            toNode: 'node_safe_alt',
            actionSignature: 'act_safe_alt',
            contextKey: 'ctx_c3',
            vitalChannelId: 'unit_x:vital',
            lossAmount: 0,
          }),
        ],
      })
    }

    const stockAnchored4096 = evaluateHomeostaticLogistics(buildCrossContextStockWorld(4, true), {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'push-c3',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'act_ab',
        contextKey: 'ctx_c3',
      },
    })
    const stockAnchored5120 = evaluateHomeostaticLogistics(buildCrossContextStockWorld(5, true), {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'push-c3',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'act_ab',
        contextKey: 'ctx_c3',
      },
    })
    expect(stockAnchored4096.decision.mode).not.toBe('normal')
    expect(stockAnchored4096.decision.preemptActiveObjective).toBe(true)
    expect(stockAnchored5120.decision.mode).toBe(stockAnchored4096.decision.mode)
    expect(stockAnchored5120.decision.preemptActiveObjective).toBe(true)
    expect(stockAnchored5120.decision.safetyMargin).toBe(stockAnchored4096.decision.safetyMargin)
    expect(stockAnchored5120.decision.recommendedExplorationEdge?.toNode).not.toBe('node_b')

    // 2) True post-projection > 4096 critical-channel outcomes (Z1, Z2, Z3 are critical survival channels too,
    // so projected outcomes genuinely span 32 * 32 * 5 = 5120 > 4096):
    // Closed-form single-step joint survival probability STILL catches 15/64 > 0.2 identically!
    const buildTrueCriticalOverflowWorld = (c3SampleCount: number) => {
      const c1Samples: ResourceAmount[][] = Array.from({ length: 32 }, (_, i) => [
        { channelId: 'unit_z1:vital', amount: (i + 1) * 0.1 },
        ...(i < 4 ? [{ channelId: 'unit_x:vital', amount: 20 }] : []),
      ])
      const c2Samples: ResourceAmount[][] = Array.from({ length: 32 }, (_, i) => [
        { channelId: 'unit_z2:vital', amount: (i + 1) * 0.1 },
        ...(i < 4 ? [{ channelId: 'unit_y:vital', amount: 20 }] : []),
      ])
      const c3Samples: ResourceAmount[][] = Array.from({ length: c3SampleCount }, (_, i) => [
        { channelId: 'unit_z3:vital', amount: (i + 1) * 0.1 },
      ])
      return createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 100, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 20, capacity: 100, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_z1:vital', ownerKey: 'unit_z1', current: 100, capacity: 100, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_z2:vital', ownerKey: 'unit_z2', current: 100, capacity: 100, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_z3:vital', ownerKey: 'unit_z3', current: 100, capacity: 100, safetyReserve: 2 }),
        ],
        anchors: [
          makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', [
            'unit_x:vital',
            'unit_y:vital',
            'unit_z1:vital',
            'unit_z2:vital',
            'unit_z3:vital',
          ]),
        ],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'act_ab',
            contextKey: 'ctx_c1',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: c1Samples,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-c1'],
          },
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'act_ab',
            contextKey: 'ctx_c2',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: c2Samples,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-c2'],
          },
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'act_ab',
            contextKey: 'ctx_c3',
            traversalCount: c3SampleCount,
            successfulArrivalCount: c3SampleCount,
            durationSamples: Array.from({ length: c3SampleCount }, () => 1),
            resourceLossSamples: c3Samples,
            outcomeSamples: Array.from({ length: c3SampleCount }, () => 'clean' as const),
            reverseReachability: 'verified',
            prerequisites: [],
            evidenceRefs: ['ev-c3'],
          },
          makeDeterministicEdge({
            fromNode: 'node_b',
            toNode: 'node_a',
            actionSignature: 'act_ba',
            contextKey: 'ctx_c3',
            vitalChannelId: 'unit_x:vital',
            lossAmount: 0,
          }),
        ],
      })
    }

    const crit4096 = evaluateHomeostaticLogistics(buildTrueCriticalOverflowWorld(4), {
      currentNode: 'node_a',
      stepIndex: 11,
      proposedAdvance: {
        optionId: 'push-c3',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'act_ab',
        contextKey: 'ctx_c3',
      },
    })
    const crit5120 = evaluateHomeostaticLogistics(buildTrueCriticalOverflowWorld(5), {
      currentNode: 'node_a',
      stepIndex: 11,
      proposedAdvance: {
        optionId: 'push-c3',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'act_ab',
        contextKey: 'ctx_c3',
      },
    })
    expect(crit4096.decision.mode).not.toBe('normal')
    expect(crit4096.decision.preemptActiveObjective).toBe(true)
    expect(crit5120.decision.mode).toBe(crit4096.decision.mode)
    expect(crit5120.decision.preemptActiveObjective).toBe(true)
    expect(crit5120.decision.recommendedExplorationEdge?.toNode).not.toBe('node_b')

    // 3) Counterexample B (Same-context historical + `proposedAdvance` + `candidateUnexploredExits` in conservation mode):
    // Neither 4096 nor 5120 may re-recommend the `15/64 > 0.2` jointly fatal `act_ab` as `recommendedExplorationEdge`!
    const runConservationJointPair = (thirdSourceLen: number) => {
      const histSamples: ResourceAmount[][] = Array.from({ length: 32 }, (_, i) => [
        { channelId: 'unit_z1:vital', amount: (i + 1) * 0.1 },
        ...(i < 4 ? [{ channelId: 'unit_x:vital', amount: 20 }] : []),
      ])
      const propSamples: ResourceAmount[][] = Array.from({ length: 32 }, (_, i) => [
        { channelId: 'unit_z2:vital', amount: (i + 1) * 0.1 },
        ...(i < 4 ? [{ channelId: 'unit_y:vital', amount: 20 }] : []),
      ])
      const candSamples: ResourceAmount[][] = Array.from({ length: thirdSourceLen }, (_, i) => [
        { channelId: 'unit_z3:vital', amount: (i + 1) * 0.1 },
      ])
      const unanchoredState = createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 100, safetyReserve: 10 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 20, capacity: 100, safetyReserve: 10 }),
          makeVitalChannel({ channelId: 'unit_z1:vital', ownerKey: 'unit_z1', current: 100, capacity: 100, safetyReserve: 10 }),
          makeVitalChannel({ channelId: 'unit_z2:vital', ownerKey: 'unit_z2', current: 100, capacity: 100, safetyReserve: 10 }),
          makeVitalChannel({ channelId: 'unit_z3:vital', ownerKey: 'unit_z3', current: 100, capacity: 100, safetyReserve: 10 }),
        ],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'act_ab',
            contextKey: 'ctx_same',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: histSamples,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-hist'],
          },
        ],
      })
      return evaluateHomeostaticLogistics(unanchoredState, {
        currentNode: 'node_a',
        stepIndex: 12,
        proposedAdvance: {
          optionId: 'prop-ab',
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'act_ab',
          contextKey: 'ctx_same',
          estimatedLossSamples: propSamples,
        },
        candidateUnexploredExits: [
          {
            actionSignature: 'act_ab',
            toNode: 'node_b',
            contextKey: 'ctx_same',
            estimatedLossSamples: candSamples,
          },
          {
            actionSignature: 'act_safe_escape',
            toNode: 'node_safe_escape',
            contextKey: 'ctx_same',
            estimatedLossSamples: [[]],
          },
        ],
      })
    }

    const cons4096 = runConservationJointPair(4)
    const cons5120 = runConservationJointPair(5)
    expect(cons4096.decision.mode).toBe('conserve_and_seek_anchor')
    expect(cons4096.decision.preemptActiveObjective).toBe(true)
    expect(cons4096.decision.recommendedExplorationEdge?.toNode).toBe('node_safe_escape')
    expect(cons5120.decision.mode).toBe('conserve_and_seek_anchor')
    expect(cons5120.decision.preemptActiveObjective).toBe(true)
    expect(cons5120.decision.recommendedExplorationEdge?.toNode).toBe('node_safe_escape')
  })

  it('r11-p1: preserves fatalFirstStepKeys on insufficient_evidence, isolates turn-only anchors on empty-deficit bookmarks, enforces 2-turn dead-end anchor exclusion, decouples 16-A catalog from 16-B receipt + failed-receipt dedup, and expands 1-entry unnumbered legacy snapshots cleanly', () => {
    // 1) P1-07: `A -> S -> K` (10 + 9 > 18 fatal) coexisting with `A -> T -> K` (12 + unmeasured = insufficient_evidence),
    // `K -> A` (0), explicit `proposedAdvance = A -> T`:
    // `A -> S` MUST still be excluded via `fatalFirstStepKeys` despite `standingReturn` returning `insufficient_evidence`
    // and despite `A -> S` having lower first-step loss (`10 < 12`), recommending `A -> T` (`node_t`)!
    const mixedFatalAndUnknownReturnState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2 },
      channels: [makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel'])],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'go_s',
          contextKey: 'ctx_new',
          lossAmount: 10,
        }),
        {
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 's_to_k',
          contextKey: 'ctx_new',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: ['clean'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sk-unm'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 's_to_k',
          contextKey: 'ctx_old',
          lossAmount: 9,
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_t',
          actionSignature: 'go_t',
          contextKey: 'ctx_new',
          lossAmount: 12,
        }),
        {
          fromNode: 'node_t',
          toNode: 'node_k',
          actionSignature: 't_to_k',
          contextKey: 'ctx_new',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: ['clean'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-tk-unm'],
        },
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'k_to_a',
          contextKey: 'ctx_new',
          lossAmount: 0,
        }),
      ],
    })
    const mixedFatalEval = evaluateHomeostaticLogistics(mixedFatalAndUnknownReturnState, {
      currentNode: 'node_a',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-t',
        fromNode: 'node_a',
        toNode: 'node_t',
        actionSignature: 'go_t',
        contextKey: 'ctx_new',
      },
    })
    expect(mixedFatalEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(mixedFatalEval.decision.recommendedExplorationEdge?.toNode).toBe('node_t')

    // 2) P1-08: `X = 100/100` persistent survival, `Y` `refreshScope: 'turn'` action, manual seedless bookmark at `node_f`,
    // `node_f <-> node_b <-> shop_turn_only` (`effect_verified` covering ONLY `Y` and an unregistered channel):
    // `shop_turn_only` MUST NOT become a bookmark corridor seed and MUST NOT exclude `node_f -> node_b`!
    const turnOnlyShopSeedlessBookmarkState = createHomeostaticLogisticsState({
      mode: 'resume_frontier',
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 100, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'unit_x:turn_ap',
          ownerKey: 'unit_x',
          role: 'action',
          unitKey: 'ap',
          estimate: { lower: 0, upper: 0, capacity: 3, confidence: 1 },
          refreshScope: 'turn',
          depletionEffect: 'action_disabled',
          evidenceRefs: ['ev-ap'],
          lastObservedAt: 5,
        },
      ],
      anchors: [
        makeRepeatableHealAnchor('shop_turn_only', 'node_shop_y', 'effect_verified', [
          'unit_x:turn_ap',
          'unregistered_channel_id',
        ]),
      ],
      activeBookmark: {
        bookmarkId: 'bm-turn-shop-test',
        campaignId: 'camp-1',
        timelineEpoch: 0,
        parentGoalId: 'goal-1',
        suspendedObjectiveId: 'obj-1',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        resumePredicates: [],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 3,
        reason: 'manual-bookmark',
      },
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_b', actionSignature: 'f_to_b', vitalChannelId: 'unit_x:vital', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'node_b', toNode: 'node_f', actionSignature: 'b_to_f', vitalChannelId: 'unit_x:vital', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'node_b', toNode: 'node_shop_y', actionSignature: 'b_to_shop', vitalChannelId: 'unit_x:vital', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'node_shop_y', toNode: 'node_b', actionSignature: 'shop_to_b', vitalChannelId: 'unit_x:vital', lossAmount: 2 }),
      ],
    })
    const turnShopSeedlessEval = evaluateHomeostaticLogistics(turnOnlyShopSeedlessBookmarkState, {
      currentNode: 'node_f',
      stepIndex: 9,
      proposedAdvance: {
        optionId: 'adv-b',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'f_to_b',
        contextKey: 'default',
      },
    })
    expect(turnShopSeedlessEval.decision.recommendedExplorationEdge?.toNode).toBe('node_b')

    // 3) P1-09: Sequential 2-turn dead-end one-way anchor test:
    // Turn 1: Unconfirmed `unit_b:vital` + unregistered `candidateUnexploredExits: [{ actionSignature: 'new_way_to_k', toNode: 'node_k' }]`
    // -> excludes `node_k` (no anchor bonus or recommendation!) and recommends `side_bypass`.
    // Turn 2: Observe `X = 10/50, Y = 25/50` on Turn 1's returned bookmarked state -> MUST NOT dispatch `return_to_service`
    // to dead-end `anchor_k_both` (which still has no `node_k -> node_f` return path)!
    const deadRetreats = Array.from(
      { length: 5 },
      (_, idx) => makeDeterministicEdge({
        fromNode: 'node_f',
        toNode: 'node_k',
        actionSignature: `dead_ret_${idx + 1}`,
        lossAmount: 1,
        reverseReachability: 'blocked',
      }),
    )
    const turn1InitialState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 25, capacity: 50, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_b:vital', ownerKey: 'unit_b', current: undefined, capacity: 50, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k_both', 'node_k', 'effect_verified', [
          'unit_alpha:vital_channel',
          'unit_b:vital',
        ]),
      ],
      routeEdges: [
        ...deadRetreats,
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'side_bypass',
          actionSignature: 'go_side',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'side_bypass',
          toNode: 'node_f',
          actionSignature: 'back_side',
          lossAmount: 2,
        }),
      ],
    })
    const turn1Decision = evaluateHomeostaticLogistics(turn1InitialState, {
      currentNode: 'node_f',
      stepIndex: 8,
      candidateUnexploredExits: [
        {
          actionSignature: 'new_way_to_k',
          toNode: 'node_k',
          estimatedLossSamples: [[]],
        },
      ],
    })
    expect(turn1Decision.decision.mode).toBe('conserve_and_seek_anchor')
    expect(turn1Decision.decision.recommendedExplorationEdge?.toNode).toBe('side_bypass')

    const turn2ObservedState = observeAndDecayResourceChannels(turn1Decision.state, {
      stepIndex: 9,
      observations: [
        { channelId: 'unit_alpha:vital_channel', value: 10, capacity: 50, safetyReserve: 5 },
        { channelId: 'unit_b:vital', value: 25, capacity: 50, safetyReserve: 5 },
      ],
    })
    const turn2Decision = evaluateHomeostaticLogistics(turn2ObservedState, {
      currentNode: 'node_f',
      stepIndex: 9,
    })
    expect(turn2Decision.decision.mode).toBe('conserve_and_seek_anchor')
    expect(turn2Decision.decision.selectedAnchorId).toBeUndefined()
    expect(turn2Decision.decision.recommendedExplorationEdge?.toNode).toBe('side_bypass')

    // 4) P1-10: Step 16-A catalog event (`usedCount: 1, usageEvents: [e16]`, interfaceOpened only) arriving BEFORE
    // Step 16-B causal transaction receipt `rcpt-16b` -> Step 16-B credits `successfulUses = 1`, keeps `usedCount = 1`,
    // logs `rcpt-16b`, and blocks Step 18 replay of `rcpt-16b` (`usedCount` stays `2` after Step 17 `rcpt-17`)!
    // Plus failed receipt replay deduplication & rollback!
    const shopBefore: Record<string, ResourceChannel> = {
      'bag:token': {
        channelId: 'bag:token',
        ownerKey: 'bag',
        role: 'stock',
        unitKey: 'token',
        estimate: { lower: 100, upper: 100, capacity: 500, confidence: 1 },
        refreshScope: 'persistent',
        depletionEffect: 'reduced_options',
        evidenceRefs: ['ev-tok'],
        lastObservedAt: 15,
      },
      'unit_alpha:vital_channel': makeVitalChannel({ current: 30, capacity: 100 }),
    }
    const shopAfter: Record<string, ResourceChannel> = {
      'bag:token': {
        ...shopBefore['bag:token']!,
        estimate: { lower: 80, upper: 80, capacity: 500, confidence: 1 },
      },
      'unit_alpha:vital_channel': makeVitalChannel({ current: 80, capacity: 100 }),
    }
    const catalogFirstShopState = createHomeostaticLogisticsState({
      channels: Object.values(shopBefore),
      anchors: [
        {
          anchorId: 'shop_catalog_before_receipt',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'hub_shop' },
          interactionKey: 'buy_pack',
          preconditions: [],
          conversions: [
            {
              conversionId: 'pack_lim_3',
              consumes: [{ channelId: 'bag:token', amount: 20 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 10,
          evidenceRefs: ['ev-init'],
        },
      ],
    })

    const step16ACatalogOpen = adjudicateServiceAnchorInteraction(catalogFirstShopState, {
      anchorId: 'shop_catalog_before_receipt',
      interactionDispatched: true,
      interfaceOpened: true,
      observedConversions: [
        {
          conversionId: 'pack_lim_3',
          consumes: [{ channelId: 'bag:token', amount: 20 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          usedCount: 1,
          usageEvents: [{ timelineEpoch: 0, stepIndex: 16 }],
        },
      ],
      beforeChannels: shopBefore,
      afterChannels: shopBefore,
      stepIndex: 16,
    })
    expect(step16ACatalogOpen.anchor.successfulUses).toBe(0)
    expect(step16ACatalogOpen.anchor.conversions[0]!.usedCount).toBe(1)

    const step16BCausalReceipt = adjudicateServiceAnchorInteraction(step16ACatalogOpen.state, {
      anchorId: 'shop_catalog_before_receipt',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_pack', receiptId: 'rcpt-16b', conversionId: 'pack_lim_3' },
      beforeChannels: shopBefore,
      afterChannels: shopAfter,
      stepIndex: 16,
    })
    expect(step16BCausalReceipt.anchor.successfulUses).toBe(1)
    expect(step16BCausalReceipt.anchor.conversions[0]!.usedCount).toBe(1)
    expect(step16BCausalReceipt.anchor.processedReceiptEvents?.map(e => e.receiptId)).toContain('rcpt-16b')

    const step17DistinctReceipt = adjudicateServiceAnchorInteraction(step16BCausalReceipt.state, {
      anchorId: 'shop_catalog_before_receipt',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_pack', receiptId: 'rcpt-17', conversionId: 'pack_lim_3' },
      beforeChannels: shopBefore,
      afterChannels: shopAfter,
      stepIndex: 17,
    })
    expect(step17DistinctReceipt.anchor.successfulUses).toBe(2)
    expect(step17DistinctReceipt.anchor.conversions[0]!.usedCount).toBe(2)

    const step18Replay16B = adjudicateServiceAnchorInteraction(step17DistinctReceipt.state, {
      anchorId: 'shop_catalog_before_receipt',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_pack', receiptId: 'rcpt-16b', conversionId: 'pack_lim_3' },
      beforeChannels: shopBefore,
      afterChannels: shopAfter,
      stepIndex: 18,
    })
    expect(step18Replay16B.anchor.successfulUses).toBe(2)
    expect(step18Replay16B.anchor.conversions[0]!.usedCount).toBe(2)

    // Failed receipt replay dedup + rollback
    const step20Fail = adjudicateServiceAnchorInteraction(step18Replay16B.state, {
      anchorId: 'shop_catalog_before_receipt',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_pack', receiptId: 'rcpt-fail-20', conversionId: 'pack_lim_3' },
      beforeChannels: shopBefore,
      afterChannels: shopBefore,
      stepIndex: 20,
    })
    expect(step20Fail.outcome).toBe('failed_no_recovery')
    expect(step20Fail.anchor.failedUses).toBe(1)
    expect(step20Fail.anchor.verification).toBe('effect_verified')

    const step21ReplayFail = adjudicateServiceAnchorInteraction(step20Fail.state, {
      anchorId: 'shop_catalog_before_receipt',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_pack', receiptId: 'rcpt-fail-20', conversionId: 'pack_lim_3' },
      beforeChannels: shopBefore,
      afterChannels: shopBefore,
      stepIndex: 21,
    })
    expect(step21ReplayFail.anchor.failedUses).toBe(1)
    expect(step21ReplayFail.anchor.verification).toBe('effect_verified')

    const rolledBeforeFail = reconcileLogisticsTimelineEpoch(step21ReplayFail.state, {
      timelineEpoch: 0,
      restoredStep: 19,
    })
    expect(rolledBeforeFail.anchors.shop_catalog_before_receipt!.failedUses).toBe(0)

    // 5) Dynamic Safe Registration Order: Valid 1-entry unnumbered legacy snapshot expanded with a 2nd entity
    const legacyBase = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 70, capacity: 100 })],
    })
    const unnumberedOnlyX = structuredClone(legacyBase.channels['unit_x:vital']!)
    delete unnumberedOnlyX.registrationOrder
    const legacySnapshot: LogisticsWorldlineSnapshot = {
      checkpointId: 'cp-legacy-1entry',
      timelineEpoch: 0,
      savedAtStep: 5,
      mode: 'normal',
      channels: { 'unit_x:vital': unnumberedOnlyX },
      fieldConversions: {},
      anchorUsage: {},
      capabilityVersion: 'cap-v1',
      routeConditionVersion: 'route-v1',
      frontierProgressVersion: 0,
      cycleHistory: {},
    }
    const restoredLegacy1 = reconcileLogisticsTimelineEpoch(legacyBase, {
      timelineEpoch: 0,
      snapshot: legacySnapshot,
    })
    const expandedToTwo = observeAndDecayResourceChannels(restoredLegacy1, {
      stepIndex: 6,
      observations: [
        { channelId: 'unit_y:vital', ownerKey: 'unit_y', role: 'survival', unitKey: 'hp', value: 80, capacity: 100 },
      ],
    })
    expect(expandedToTwo.channels['unit_x:vital']!.registrationOrder).toBe(0)
    expect(expandedToTwo.channels['unit_y:vital']!.registrationOrder).toBe(1)

    const unnumberedEdge = makeDeterministicEdge({
      fromNode: 'hub_0',
      toNode: 'hub_1',
      actionSignature: 'step_01',
      vitalChannelId: 'unit_x:vital',
      lossAmount: 2,
    })
    delete unnumberedEdge.registrationOrder
    const legacyOneEdgeKey = JSON.stringify(['hub_0', 'step_01', 'hub_1', 'default'])
    const withOneUnnumberedEdge = {
      ...expandedToTwo,
      routeEdges: { [legacyOneEdgeKey]: unnumberedEdge },
    }
    const expandedTwoEdges = recordRouteEdgeTraversal(withOneUnnumberedEdge, {
      fromNode: 'hub_1',
      toNode: 'hub_0',
      actionSignature: 'step_10',
      contextKey: 'default',
      durationCost: 1,
      resourceLosses: [{ channelId: 'unit_x:vital', amount: 1 }],
    })
    const allOrders = Object.values(expandedTwoEdges.routeEdges).map(e => e.registrationOrder)
    expect(allOrders.sort((a, b) => (a ?? -1) - (b ?? -1))).toEqual([0, 1])

    const evalAfterExpand = evaluateHomeostaticLogistics(expandedTwoEdges, {
      currentNode: 'hub_0',
      stepIndex: 6,
    })
    expect(evalAfterExpand.decision.mode).toBe('normal')
  })

  it('r11-i2: isolates omitted contextKey from explicit "default" historical priors and preserves exact bidirectional (sigma & sigma^-1) LogisticsDecision isomorphism under "ctx_a" <-> "default"', () => {
    const mapAtom = (id: string, sigma: ReadonlyMap<string, string>): string => sigma.get(id) ?? id

    const mapProseReason = (reason: string, sigma: ReadonlyMap<string, string>): string => {
      const entries = [...sigma.entries()].sort((a, b) => b[0].length - a[0].length)
      const tokenByIdx = new Map<string, string>()
      let working = reason
      entries.forEach(([from], idx) => {
        const quotedFrom = JSON.stringify(from)
        if (working.includes(quotedFrom)) {
          const tok = `\u0000__R11_Q_${idx}__\u0000`
          tokenByIdx.set(tok, JSON.stringify(sigma.get(from)!))
          working = working.split(quotedFrom).join(tok)
        }
      })
      for (const [tok, rep] of tokenByIdx.entries())
        working = working.split(tok).join(rep)
      return working
    }

    const mapBookmarkIdStructurally = (bmId: string, sigma: ReadonlyMap<string, string>): string => {
      try {
        const parsed: unknown = JSON.parse(bmId)
        if (Array.isArray(parsed)) {
          if (
            parsed.length === 4
            && parsed[0] === '$bm'
            && typeof parsed[1] === 'string'
          ) {
            return JSON.stringify(['$bm', mapAtom(parsed[1], sigma), parsed[2], parsed[3]])
          }
          if (
            parsed.length === 2
            && typeof parsed[0] === 'string'
            && typeof parsed[1] === 'number'
          ) {
            return JSON.stringify([mapAtom(parsed[0], sigma), parsed[1]])
          }
        }
      }
      catch {
        // atomic id
      }
      return mapAtom(bmId, sigma)
    }

    const mapPredicateSimple = (pred: SemanticPredicate, sigma: ReadonlyMap<string, string>): SemanticPredicate => {
      if (pred.kind === 'scene_matches')
        return { ...pred, prefixOrExact: mapAtom(pred.prefixOrExact, sigma) }
      if (pred.kind === 'scene_changed_from')
        return { ...pred, sceneKey: mapAtom(pred.sceneKey, sigma) }
      return pred
    }

    const mapRouteStepStructurally = (step: LogisticsRouteStep, sigma: ReadonlyMap<string, string>): LogisticsRouteStep => {
      const mappedFrom = mapAtom(step.fromNode, sigma)
      const mappedAction = mapAtom(step.actionSignature, sigma)
      const mappedTo = step.unexploredDestination
        ? JSON.stringify([mappedFrom, mappedAction])
        : mapAtom(step.toNode, sigma)
      return {
        ...step,
        fromNode: mappedFrom,
        toNode: mappedTo,
        actionSignature: mappedAction,
        contextKey: step.implicitContextKey ? step.contextKey : mapAtom(step.contextKey, sigma),
      }
    }

    const mapBookmarkStructurally = (
      bm: SuspendedFrontierBookmark,
      sigma: ReadonlyMap<string, string>,
    ): SuspendedFrontierBookmark => ({
      ...bm,
      bookmarkId: mapBookmarkIdStructurally(bm.bookmarkId, sigma),
      campaignId: mapAtom(bm.campaignId, sigma),
      parentGoalId: mapAtom(bm.parentGoalId, sigma),
      suspendedObjectiveId: mapAtom(bm.suspendedObjectiveId, sigma),
      linkedLeadIds: bm.linkedLeadIds.map(id => mapAtom(id, sigma)),
      frontierNodeId: mapAtom(bm.frontierNodeId, sigma),
      frontierFingerprint: mapAtom(bm.frontierFingerprint, sigma),
      ...(bm.triggerDeficitChannelIds
        ? { triggerDeficitChannelIds: bm.triggerDeficitChannelIds.map(id => mapAtom(id, sigma)) }
        : {}),
      ...(bm.corridorNodeIds
        ? { corridorNodeIds: bm.corridorNodeIds.map(id => mapAtom(id, sigma)) }
        : {}),
      ...(bm.originAnchorIds
        ? { originAnchorIds: bm.originAnchorIds.map(id => mapAtom(id, sigma)) }
        : {}),
      ...(bm.originAnchorNodeIds
        ? { originAnchorNodeIds: bm.originAnchorNodeIds.map(id => mapAtom(id, sigma)) }
        : {}),
      resumePredicates: bm.resumePredicates.map(p => mapPredicateSimple(p, sigma)),
      progressEvidenceRefs: bm.progressEvidenceRefs.map(r => mapAtom(r, sigma)),
      reason: mapProseReason(bm.reason, sigma),
    })

    const mapDecisionStructurally = (dec: LogisticsDecision, sigma: ReadonlyMap<string, string>): LogisticsDecision => ({
      ...dec,
      ...(dec.bottleneckChannelId !== undefined ? { bottleneckChannelId: mapAtom(dec.bottleneckChannelId, sigma) } : {}),
      ...(dec.selectedAnchorId !== undefined ? { selectedAnchorId: mapAtom(dec.selectedAnchorId, sigma) } : {}),
      ...(dec.recommendedFieldConversionId !== undefined
        ? { recommendedFieldConversionId: mapAtom(dec.recommendedFieldConversionId, sigma) }
        : {}),
      ...(dec.plannedRoute ? { plannedRoute: dec.plannedRoute.map(s => mapRouteStepStructurally(s, sigma)) } : {}),
      ...(dec.recommendedExplorationEdge
        ? { recommendedExplorationEdge: mapRouteStepStructurally(dec.recommendedExplorationEdge, sigma) }
        : {}),
      ...(dec.bookmark ? { bookmark: mapBookmarkStructurally(dec.bookmark, sigma) } : {}),
      ...(dec.resumedBookmark ? { resumedBookmark: mapBookmarkStructurally(dec.resumedBookmark, sigma) } : {}),
      reason: mapProseReason(dec.reason, sigma),
    })

    // Test both exact involution `ctx_a <-> default` AND non-involution 3-cycle `ctx_a -> default -> ctx_c -> ctx_a`!
    const permutationSuites: Array<string[][]> = [
      [
        ['ctx_a', 'default'],
        ['node_f', 'node_u'],
        ['act_a', 'act_b'],
      ],
      [
        ['ctx_a', 'default', 'ctx_c'],
        ['ctx_b', 'implicitContextKey', 'contextKey'],
        ['node_f', 'node_v', '2'],
        ['act_a', 'act_b', 'act_uv'],
        ['unit_f:vital', 'recommendedExplorationEdge', '1'],
      ],
    ]

    for (const cycles of permutationSuites) {
      const sigmaFwd = new Map<string, string>()
      const sigmaInv = new Map<string, string>()
      for (const cyc of cycles) {
        for (let i = 0; i < cyc.length; i += 1) {
          const cur = cyc[i]!
          const nxt = cyc[(i + 1) % cyc.length]!
          sigmaFwd.set(cur, nxt)
          sigmaInv.set(nxt, cur)
        }
      }
      const f = (id: string): string => mapAtom(id, sigmaFwd)

      const buildContextCollisionWorld = (fn: (id: string) => string) =>
        createHomeostaticLogisticsState({
          channels: [
            makeVitalChannel({
              channelId: fn('unit_f:vital'),
              ownerKey: fn('node_f'),
              current: 14,
              capacity: 100,
              safetyReserve: 10,
            }),
          ],
          routeEdges: [
            makeDeterministicEdge({
              fromNode: fn('node_u'),
              toNode: fn('node_v'),
              actionSignature: fn('act_uv'),
              contextKey: fn('ctx_a'),
              vitalChannelId: fn('unit_f:vital'),
              lossAmount: 50,
            }),
          ],
        })

      const origRes = evaluateHomeostaticLogistics(buildContextCollisionWorld(s => s), {
        currentNode: 'node_f',
        stepIndex: 7,
        candidateUnexploredExits: [
          { actionSignature: 'act_a' }, // omitted contextKey -> MUST NOT match `'default'` historical prior!
          { actionSignature: 'act_b', contextKey: 'ctx_b' },
        ],
      })
      const renamedRes = evaluateHomeostaticLogistics(buildContextCollisionWorld(f), {
        currentNode: f('node_f'),
        stepIndex: 7,
        candidateUnexploredExits: [
          { actionSignature: f('act_a') },
          { actionSignature: f('act_b'), contextKey: f('ctx_b') },
        ],
      })

      expect(origRes.decision.mode).toBe('conserve_and_seek_anchor')
      expect(origRes.decision.recommendedExplorationEdge?.actionSignature).toBe('act_a')
      expect(origRes.decision.recommendedExplorationEdge?.implicitContextKey).toBe(true)
      expect(renamedRes.decision.recommendedExplorationEdge?.actionSignature).toBe(f('act_a'))
      expect(renamedRes.decision.recommendedExplorationEdge?.implicitContextKey).toBe(true)
      expect(mapDecisionStructurally(origRes.decision, sigmaFwd)).toEqual(renamedRes.decision)
      expect(mapDecisionStructurally(renamedRes.decision, sigmaInv)).toEqual(origRes.decision)
    }
  })

  it('r12-p0: excludes multi-step ambiguous_overflow first steps (3-hop 4096 vs 5120 A->S->T->K parity) and enforces unified multi-hop physical cross-context safety across shop transit and anchorless lookahead', () => {
    // 1) P0-02-A: True 3-hop `A -> S -> T -> K` post-projection critical-channel overflow (`32 * 4 * 32 = 4096` vs `32 * 5 * 32 = 5120`):
    // X = Y = 20/100 (reserve 2), healthy critical Z = 100/100 (reserve 2), alpha = 0.2.
    // A -> S: 32 samples (4 with X: 20, distinct tiny Z losses).
    // S -> T: 4 or 5 samples (distinct tiny Z losses).
    // T -> K: 32 samples (4 with Y: 20, distinct tiny Z losses).
    // True joint fatality P(F_X U F_Y) = 15/64 = 0.234375 > 0.2.
    // In 5120, single-step A -> S risk is only 1/8 = 0.125 < 0.2, yet `A -> S` MUST still be excluded in conservation exploration!
    const buildThreeHopOverflowWorld = (midSampleCount: number) => {
      const asSamples: ResourceAmount[][] = Array.from(
        { length: 32 },
        (_, i) => [
          { channelId: 'unit_z:vital', amount: (i + 1) * 0.05 },
          ...(i < 4 ? [{ channelId: 'unit_x:vital', amount: 20 }] : []),
        ],
      )
      const stSamples: ResourceAmount[][] = Array.from(
        { length: midSampleCount },
        (_, i) => [{ channelId: 'unit_z:vital', amount: (i + 1) * 0.05 }],
      )
      const tkSamples: ResourceAmount[][] = Array.from(
        { length: 32 },
        (_, i) => [
          { channelId: 'unit_z:vital', amount: (i + 1) * 0.05 },
          ...(i < 4 ? [{ channelId: 'unit_y:vital', amount: 20 }] : []),
        ],
      )
      return createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 100, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 20, capacity: 100, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_z:vital', ownerKey: 'unit_z', current: 100, capacity: 100, safetyReserve: 2 }),
        ],
        anchors: [
          makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', [
            'unit_x:vital',
            'unit_y:vital',
            'unit_z:vital',
          ]),
        ],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_s',
            actionSignature: 'act_as',
            contextKey: 'ctx_main',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: asSamples,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-as'],
          },
          {
            fromNode: 'node_s',
            toNode: 'node_t',
            actionSignature: 'act_st',
            contextKey: 'ctx_main',
            traversalCount: midSampleCount,
            successfulArrivalCount: midSampleCount,
            durationSamples: Array.from({ length: midSampleCount }, () => 1),
            resourceLossSamples: stSamples,
            outcomeSamples: Array.from({ length: midSampleCount }, () => 'clean' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-st'],
          },
          {
            fromNode: 'node_t',
            toNode: 'node_k',
            actionSignature: 'act_tk',
            contextKey: 'ctx_main',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: tkSamples,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-tk'],
          },
          makeDeterministicEdge({
            fromNode: 'node_k',
            toNode: 'node_a',
            actionSignature: 'act_ka',
            contextKey: 'ctx_main',
            vitalChannelId: 'unit_x:vital',
            lossAmount: 0,
          }),
        ],
      })
    }

    const hop4096 = evaluateHomeostaticLogistics(buildThreeHopOverflowWorld(4), {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'push-as',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'act_as',
        contextKey: 'ctx_main',
      },
      candidateUnexploredExits: [
        {
          actionSignature: 'act_safe_probe',
          toNode: 'node_safe_probe',
          contextKey: 'ctx_main',
          estimatedLossSamples: [[]],
        },
      ],
    })
    const hop5120 = evaluateHomeostaticLogistics(buildThreeHopOverflowWorld(5), {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: {
        optionId: 'push-as',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'act_as',
        contextKey: 'ctx_main',
      },
      candidateUnexploredExits: [
        {
          actionSignature: 'act_safe_probe',
          toNode: 'node_safe_probe',
          contextKey: 'ctx_main',
          estimatedLossSamples: [[]],
        },
      ],
    })
    expect(hop4096.decision.mode).toBe('conserve_and_seek_anchor')
    expect(hop4096.decision.preemptActiveObjective).toBe(true)
    expect(hop4096.decision.recommendedExplorationEdge?.toNode).toBe('node_safe_probe')
    expect(hop5120.decision.mode).toBe('conserve_and_seek_anchor')
    expect(hop5120.decision.preemptActiveObjective).toBe(true)
    expect(hop5120.decision.recommendedExplorationEdge?.toNode).toBe('node_safe_probe')

    // Also verify when `proposedAdvance` is omitted (auto-selected defaultAdvance) and no alternative exit exists -> `recommendedExplorationEdge` is `undefined` (never `node_s`!)
    const hop5120OnlyS = evaluateHomeostaticLogistics(buildThreeHopOverflowWorld(5), {
      currentNode: 'node_a',
      stepIndex: 10,
    })
    expect(hop5120OnlyS.decision.mode).toBe('conserve_and_seek_anchor')
    expect(hop5120OnlyS.decision.recommendedExplorationEdge).toBeUndefined()

    // 2) P0-02-B (Non-serviceable shop cross-context 2-step joint fatality `A -> S -> W`):
    // X = 18/100 (reserve 10), alpha = 0.2.
    // A -> S: ctx_new 0 loss; ctx_old 1/8 prob loss 18.
    // S -> W: ctx_new 0 loss; ctx_old 1/8 prob loss 18.
    // Physical 2-step joint fatality = 1 - (7/8)^2 = 15/64 > 0.2 -> shop S MUST NOT be traversed/recommended!
    const oneInEight18: ResourceAmount[][] = Array.from(
      { length: 8 },
      (_, i) => (i === 0 ? [{ channelId: 'unit_alpha:vital_channel', amount: 18 }] : []),
    )
    const shopCrossCtxTransitState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2 },
      channels: [
        makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'bag:coin',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'coin',
          estimate: { lower: 0, upper: 0, capacity: 999, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-c0'],
          lastObservedAt: 1,
        },
      ],
      anchors: [
        {
          anchorId: 'unaffordable_shop_s',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_s' },
          interactionKey: 'trade_s',
          preconditions: [],
          conversions: [
            {
              conversionId: 'expensive_heal',
              consumes: [{ channelId: 'bag:coin', amount: 50 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 2,
          evidenceRefs: ['ev-shop-s'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_s',
          contextKey: 'ctx_new',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_s',
          contextKey: 'ctx_old',
          traversalCount: 8,
          successfulArrivalCount: 8,
          durationSamples: Array.from({ length: 8 }, () => 1),
          resourceLossSamples: oneInEight18,
          outcomeSamples: Array.from({ length: 8 }, () => 'encounter' as const),
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as-old'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'leave_s',
          contextKey: 'ctx_new',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'leave_s',
          contextKey: 'ctx_old',
          traversalCount: 8,
          successfulArrivalCount: 8,
          durationSamples: Array.from({ length: 8 }, () => 1),
          resourceLossSamples: oneInEight18,
          outcomeSamples: Array.from({ length: 8 }, () => 'encounter' as const),
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sw-old'],
        },
      ],
    })
    const shopCrossCtxEval = evaluateHomeostaticLogistics(shopCrossCtxTransitState, {
      currentNode: 'node_a',
      stepIndex: 9,
    })
    expect(shopCrossCtxEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(shopCrossCtxEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 3) P0-02-B (Anchorless local lookahead cross-context physical envelope):
    // X = 60/100 (reserve 10), standing margin = 0.50 > exitThresholdH (0.15), no anchors.
    // A -> B: ctx_new has 0 loss (would pass 1-step & local horizon on ctx_new alone!),
    // while ctx_old has 1/8 prob loss 60 (1-step 1/8 < 0.2, 2-step physical horizon 15/64 > 0.2!).
    // Must preempt into `conserve_and_seek_anchor` rather than approving `normal`!
    const oneInEight60: ResourceAmount[][] = Array.from(
      { length: 8 },
      (_, i) => (i === 0 ? [{ channelId: 'unit_alpha:vital_channel', amount: 60 }] : []),
    )
    const anchorlessCrossCtxHorizonState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2 },
      channels: [makeVitalChannel({ current: 60, capacity: 100, safetyReserve: 10 })],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'jump_ab',
          contextKey: 'ctx_new',
          lossAmount: 0,
          reverseReachability: 'blocked',
        }),
        {
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'jump_ab',
          contextKey: 'ctx_old',
          traversalCount: 8,
          successfulArrivalCount: 8,
          durationSamples: Array.from({ length: 8 }, () => 1),
          resourceLossSamples: oneInEight60,
          outcomeSamples: Array.from({ length: 8 }, () => 'encounter' as const),
          reverseReachability: 'blocked',
          prerequisites: [],
          evidenceRefs: ['ev-ab-old'],
        },
      ],
    })
    const anchorlessHorizonEval = evaluateHomeostaticLogistics(anchorlessCrossCtxHorizonState, {
      currentNode: 'node_a',
      stepIndex: 8,
      proposedAdvance: {
        optionId: 'prop-new',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'jump_ab',
        contextKey: 'ctx_new',
      },
    })
    expect(anchorlessHorizonEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(anchorlessHorizonEval.decision.preemptActiveObjective).toBe(true)
    expect(anchorlessHorizonEval.decision.recommendedExplorationEdge).toBeUndefined()
  })

  it('r12-p1: centrally enforces excludedFirstStepKeys across self-loop & reachable_evaluated returns, verifies 5+ parallel fatal first steps without visit-cap starvation, excludes trapped intermediate basin nodes (new_way_to_m), and decouples late same-step attribution / stale replay guard / event-backed anchor rollback', () => {
    // 1) P1-07-A Counterexample 1 (Illegal self-loop `A -> A` on mixed fatal `A -> S -> K` + insufficient `A -> T -> K`)
    // & Counterexample 2 (`reachable_evaluated` `A -> V -> K` `11 + 0` + fatal `A -> S -> K` `10 + 9` + insufficient `A -> T -> K` `12 + unmeasured`)
    const baseMixedEdges = [
      makeDeterministicEdge({
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'go_s',
        contextKey: 'ctx_new',
        lossAmount: 10,
      }),
      {
        fromNode: 'node_s',
        toNode: 'node_k',
        actionSignature: 's_to_k',
        contextKey: 'ctx_new',
        traversalCount: 1,
        successfulArrivalCount: 1,
        durationSamples: [1],
        resourceLossSamples: [],
        outcomeSamples: ['clean' as const],
        reverseReachability: 'unknown' as const,
        prerequisites: [],
        evidenceRefs: ['ev-sk-unm'],
      },
      makeDeterministicEdge({
        fromNode: 'node_s',
        toNode: 'node_k',
        actionSignature: 's_to_k',
        contextKey: 'ctx_old',
        lossAmount: 9,
      }),
      makeDeterministicEdge({
        fromNode: 'node_a',
        toNode: 'node_t',
        actionSignature: 'go_t',
        contextKey: 'ctx_new',
        lossAmount: 12,
      }),
      {
        fromNode: 'node_t',
        toNode: 'node_k',
        actionSignature: 't_to_k',
        contextKey: 'ctx_new',
        traversalCount: 1,
        successfulArrivalCount: 1,
        durationSamples: [1],
        resourceLossSamples: [],
        outcomeSamples: ['clean' as const],
        reverseReachability: 'unknown' as const,
        prerequisites: [],
        evidenceRefs: ['ev-tk-unm'],
      },
      makeDeterministicEdge({
        fromNode: 'node_k',
        toNode: 'node_a',
        actionSignature: 'k_to_a',
        contextKey: 'ctx_new',
        lossAmount: 0,
      }),
    ]

    const mixedSelfLoopState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2 },
      channels: [makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel'])],
      routeEdges: baseMixedEdges,
    })
    const selfLoopMixedEval = evaluateHomeostaticLogistics(mixedSelfLoopState, {
      currentNode: 'node_a',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'bad-self-loop',
        fromNode: 'node_a',
        toNode: 'node_a',
        actionSignature: 'stay_here',
        contextKey: 'ctx_new',
      },
    })
    expect(selfLoopMixedEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(selfLoopMixedEval.decision.recommendedExplorationEdge?.toNode).toBe('node_t')

    const reachablePlusFatalAndInsufficientState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2 },
      channels: [makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel'])],
      routeEdges: [
        ...baseMixedEdges,
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_v',
          actionSignature: 'go_v',
          contextKey: 'ctx_new',
          lossAmount: 11,
        }),
        makeDeterministicEdge({
          fromNode: 'node_v',
          toNode: 'node_k',
          actionSignature: 'v_to_k',
          contextKey: 'ctx_new',
          lossAmount: 0,
        }),
      ],
    })
    const reachableMixedEval = evaluateHomeostaticLogistics(reachablePlusFatalAndInsufficientState, {
      currentNode: 'node_a',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-t',
        fromNode: 'node_a',
        toNode: 'node_t',
        actionSignature: 'go_t',
        contextKey: 'ctx_new',
      },
    })
    expect(reachableMixedEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(reachableMixedEval.decision.recommendedExplorationEdge?.toNode).not.toBe('node_s')
    expect(reachableMixedEval.decision.recommendedExplorationEdge?.toNode).toBe('node_v')

    // 2) P1-07-B: 5 parallel fatal `A -> S` edges (`act_as_1 .. act_as_5`, each loss 10) + `S -> K` (loss 9) at balance 18,
    // plus `A -> T` (loss 12) + unmeasured `T -> K`: ALL 5 `A -> S` edges MUST be excluded (5th edge never truncated!), recommending `node_t`!
    const fiveParallelFatalToS = Array.from(
      { length: 5 },
      (_, idx) => makeDeterministicEdge({
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: `act_as_${idx + 1}`,
        contextKey: 'ctx_p',
        lossAmount: 10,
      }),
    )
    const fiveParallelFatalState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2 },
      channels: [makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel'])],
      routeEdges: [
        ...fiveParallelFatalToS,
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 's_to_k',
          contextKey: 'ctx_p',
          lossAmount: 9,
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_t',
          actionSignature: 'go_t',
          contextKey: 'ctx_p',
          lossAmount: 12,
        }),
        {
          fromNode: 'node_t',
          toNode: 'node_k',
          actionSignature: 't_to_k',
          contextKey: 'ctx_p',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: ['clean'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-tk'],
        },
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'k_to_a',
          contextKey: 'ctx_p',
          lossAmount: 0,
        }),
      ],
    })
    const fiveParallelEval = evaluateHomeostaticLogistics(fiveParallelFatalState, {
      currentNode: 'node_a',
      stepIndex: 7,
      proposedAdvance: {
        optionId: 'prop-t',
        fromNode: 'node_a',
        toNode: 'node_t',
        actionSignature: 'go_t',
        contextKey: 'ctx_p',
      },
    })
    expect(fiveParallelEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(fiveParallelEval.decision.recommendedExplorationEdge?.toNode).toBe('node_t')

    // 3) P1-09-A: Trapped intermediate node `node_m` in `node_f -> node_m -> node_k` (no return from `node_k` or `node_m` to `node_f`),
    // `node_f <-> node_b` safe bypass, AND `candidateUnexploredExits: [{ actionSignature: 'new_way_to_m', toNode: 'node_m', estimatedLossSamples: [[]] }]`
    // -> `node_m` is in `deadEndNonReturningNodes`, so `new_way_to_m` is excluded and `node_b` is recommended!
    const trappedIntermediateBasinState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 25, capacity: 50, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_b:vital', ownerKey: 'unit_b', current: undefined, capacity: 50, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k_dead', 'node_k', 'effect_verified', [
          'unit_alpha:vital_channel',
          'unit_b:vital',
        ]),
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_m',
          actionSignature: 'old_to_m',
          lossAmount: 1,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_k',
          actionSignature: 'm_to_k',
          lossAmount: 1,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'f_to_b',
          lossAmount: 2,
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_f',
          actionSignature: 'b_to_f',
          lossAmount: 2,
        }),
      ],
    })
    const trappedBasinEval = evaluateHomeostaticLogistics(trappedIntermediateBasinState, {
      currentNode: 'node_f',
      stepIndex: 8,
      candidateUnexploredExits: [
        {
          actionSignature: 'new_way_to_m',
          toNode: 'node_m',
          estimatedLossSamples: [[]],
        },
      ],
    })
    expect(trappedBasinEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(trappedBasinEval.decision.recommendedExplorationEdge?.toNode).toBe('node_b')

    // 4) P1-10-A: Late same-step explicit receipt refinement on ambiguous twin items (`twin_1`, `twin_2`, `maxUses = 1` each)
    const twinBefore: Record<string, ResourceChannel> = {
      'bag:token': {
        channelId: 'bag:token',
        ownerKey: 'bag',
        role: 'stock',
        unitKey: 'token',
        estimate: { lower: 100, upper: 100, capacity: 500, confidence: 1 },
        refreshScope: 'persistent',
        depletionEffect: 'reduced_options',
        evidenceRefs: ['ev-tok'],
        lastObservedAt: 8,
      },
      'unit_alpha:vital_channel': makeVitalChannel({ current: 30, capacity: 100 }),
    }
    const twinAfter: Record<string, ResourceChannel> = {
      'bag:token': {
        ...twinBefore['bag:token']!,
        estimate: { lower: 80, upper: 80, capacity: 500, confidence: 1 },
      },
      'unit_alpha:vital_channel': makeVitalChannel({ current: 80, capacity: 100 }),
    }
    const twinShopState = createHomeostaticLogisticsState({
      channels: Object.values(twinBefore),
      anchors: [
        {
          anchorId: 'shop_twins',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'hub_twins' },
          interactionKey: 'buy_twin',
          preconditions: [],
          conversions: [
            {
              conversionId: 'twin_1',
              consumes: [{ channelId: 'bag:token', amount: 20 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
            {
              conversionId: 'twin_2',
              consumes: [{ channelId: 'bag:token', amount: 20 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 5,
          evidenceRefs: ['ev-twins'],
        },
      ],
    })
    const step9Ambiguous = adjudicateServiceAnchorInteraction(twinShopState, {
      anchorId: 'shop_twins',
      interactionDispatched: true,
      beforeChannels: twinBefore,
      afterChannels: twinAfter,
      stepIndex: 9,
    })
    expect(step9Ambiguous.anchor.successfulUses).toBe(1)
    expect(step9Ambiguous.anchor.conversions.find(c => c.conversionId === 'twin_1')!.usedCount).toBe(0)
    expect(step9Ambiguous.anchor.conversions.find(c => c.conversionId === 'twin_2')!.usedCount).toBe(0)

    const step9LateExplicitReceipt = adjudicateServiceAnchorInteraction(step9Ambiguous.state, {
      anchorId: 'shop_twins',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_twin', receiptId: 'rcpt-step9-twin2', conversionId: 'twin_2' },
      beforeChannels: twinBefore,
      afterChannels: twinAfter,
      stepIndex: 9,
    })
    expect(step9LateExplicitReceipt.anchor.successfulUses).toBe(1)
    expect(step9LateExplicitReceipt.anchor.conversions.find(c => c.conversionId === 'twin_1')!.usedCount).toBe(0)
    expect(step9LateExplicitReceipt.anchor.conversions.find(c => c.conversionId === 'twin_2')!.usedCount).toBe(1)
    expect(step9LateExplicitReceipt.anchor.processedReceiptEvents?.map(e => e.receiptId)).toContain('rcpt-step9-twin2')

    // 5) P1-10-B: Old successful receipt replay on a `stale` anchor MUST NOT resurrect `verification` to `effect_verified`!
    const staleReplayShopInit = createHomeostaticLogisticsState({
      channels: Object.values(twinBefore),
      anchors: [
        {
          anchorId: 'shop_stale_replay',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'hub_stale' },
          interactionKey: 'buy_pack',
          preconditions: [],
          conversions: [
            {
              conversionId: 'pack_3',
              consumes: [{ channelId: 'bag:token', amount: 20 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 10,
          evidenceRefs: ['ev-init'],
        },
      ],
    })
    const s16 = adjudicateServiceAnchorInteraction(staleReplayShopInit, {
      anchorId: 'shop_stale_replay',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_pack', receiptId: 'rcpt-16', conversionId: 'pack_3' },
      beforeChannels: twinBefore,
      afterChannels: twinAfter,
      stepIndex: 16,
    })
    const s17 = adjudicateServiceAnchorInteraction(s16.state, {
      anchorId: 'shop_stale_replay',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_pack', receiptId: 'rcpt-17', conversionId: 'pack_3' },
      beforeChannels: twinBefore,
      afterChannels: twinAfter,
      stepIndex: 17,
    })
    const s20Fail = adjudicateServiceAnchorInteraction(s17.state, {
      anchorId: 'shop_stale_replay',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_pack', receiptId: 'rcpt-fail-20', conversionId: 'pack_3' },
      beforeChannels: twinBefore,
      afterChannels: twinBefore,
      stepIndex: 20,
    })
    const s21FailStale = adjudicateServiceAnchorInteraction(s20Fail.state, {
      anchorId: 'shop_stale_replay',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_pack', receiptId: 'rcpt-fail-21', conversionId: 'pack_3' },
      beforeChannels: twinBefore,
      afterChannels: twinBefore,
      stepIndex: 21,
    })
    expect(s21FailStale.anchor.verification).toBe('stale')
    expect(s21FailStale.anchor.failedUses).toBe(2)

    const s22ReplayOldSuccess = adjudicateServiceAnchorInteraction(s21FailStale.state, {
      anchorId: 'shop_stale_replay',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_pack', receiptId: 'rcpt-16', conversionId: 'pack_3' },
      beforeChannels: twinBefore,
      afterChannels: twinAfter,
      stepIndex: 22,
    })
    expect(s22ReplayOldSuccess.anchor.verification).toBe('stale')
    expect(s22ReplayOldSuccess.anchor.successfulUses).toBe(2)
    expect(s22ReplayOldSuccess.anchor.failedUses).toBe(2)
    expect(s22ReplayOldSuccess.anchor.conversions[0]!.usedCount).toBe(2)

    // 6) P1-10-C: Snapshot-less rollback from step 17 (catalog-only `e17`, `usedCount = 2`, `successfulUses = 1`)
    // to step 16 MUST preserve step 16's receipt-backed `anchor.successfulUses === 1`!
    const s17CatalogOnly = adjudicateServiceAnchorInteraction(s16.state, {
      anchorId: 'shop_stale_replay',
      interactionDispatched: true,
      interfaceOpened: true,
      observedConversions: [
        {
          conversionId: 'pack_3',
          consumes: [{ channelId: 'bag:token', amount: 20 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          usedCount: 2,
          usageEvents: [
            { timelineEpoch: 0, stepIndex: 16 },
            { timelineEpoch: 0, stepIndex: 17 },
          ],
        },
      ],
      beforeChannels: twinBefore,
      afterChannels: twinBefore,
      stepIndex: 17,
    })
    expect(s17CatalogOnly.anchor.conversions[0]!.usedCount).toBe(2)
    expect(s17CatalogOnly.anchor.successfulUses).toBe(1)

    const rolledBackTo16 = reconcileLogisticsTimelineEpoch(s17CatalogOnly.state, {
      timelineEpoch: 0,
      restoredStep: 16,
    })
    expect(rolledBackTo16.anchors.shop_stale_replay!.conversions[0]!.usedCount).toBe(1)
    expect(rolledBackTo16.anchors.shop_stale_replay!.successfulUses).toBe(1)

    const rolledBackTo15 = reconcileLogisticsTimelineEpoch(s17CatalogOnly.state, {
      timelineEpoch: 0,
      restoredStep: 15,
    })
    expect(rolledBackTo15.anchors.shop_stale_replay!.conversions[0]!.usedCount).toBe(0)
    expect(rolledBackTo15.anchors.shop_stale_replay!.successfulUses).toBe(0)
  })

  it('r12-p2: emits mathematically accurate physical-veto rationale strings when M(u) > L and verifies true post-projection 4096 vs 5120 critical-channel overflow parity for 1-of-6 and downed 1-of-2 capability groups', () => {
    // 1) P2-01: Cross-context physical joint fatality (`15/64 > 0.2`) when explicit `ctx_c3` has `M(u) = 0.180 > L (0)`
    // MUST report `Physical cross-context joint fatality risk veto` and NEVER emit the false inequality `0.180 <= L (0)`!
    const c1FatalX: ResourceAmount[][] = Array.from(
      { length: 8 },
      (_, i) => (i === 0 ? [{ channelId: 'unit_x:vital', amount: 20 }] : []),
    )
    const c2FatalY: ResourceAmount[][] = Array.from(
      { length: 8 },
      (_, i) => (i === 0 ? [{ channelId: 'unit_y:vital', amount: 20 }] : []),
    )
    const rationaleVetoState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2, enterThresholdL: 0 },
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 100, safetyReserve: 2 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 20, capacity: 100, safetyReserve: 2 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', ['unit_x:vital', 'unit_y:vital']),
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'act_ab',
          contextKey: 'ctx_c1',
          traversalCount: 8,
          successfulArrivalCount: 8,
          durationSamples: Array.from({ length: 8 }, () => 1),
          resourceLossSamples: c1FatalX,
          outcomeSamples: Array.from({ length: 8 }, () => 'encounter' as const),
          reverseReachability: 'verified',
          prerequisites: [],
          evidenceRefs: ['ev-1'],
        },
        {
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'act_ab',
          contextKey: 'ctx_c2',
          traversalCount: 8,
          successfulArrivalCount: 8,
          durationSamples: Array.from({ length: 8 }, () => 1),
          resourceLossSamples: c2FatalY,
          outcomeSamples: Array.from({ length: 8 }, () => 'encounter' as const),
          reverseReachability: 'verified',
          prerequisites: [],
          evidenceRefs: ['ev-2'],
        },
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'act_ab',
          contextKey: 'ctx_c3',
          vitalChannelId: 'unit_x:vital',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_a',
          actionSignature: 'act_ba',
          contextKey: 'ctx_c3',
          vitalChannelId: 'unit_x:vital',
          lossAmount: 0,
        }),
      ],
    })
    const rationaleVetoEval = evaluateHomeostaticLogistics(rationaleVetoState, {
      currentNode: 'node_a',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'prop-c3',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'act_ab',
        contextKey: 'ctx_c3',
      },
    })
    expect(rationaleVetoEval.decision.preemptActiveObjective).toBe(true)
    expect(rationaleVetoEval.decision.safetyMargin).toBeCloseTo(0.18, 6)
    expect(rationaleVetoEval.decision.reason).toContain('Physical cross-context joint fatality risk veto')
    expect(rationaleVetoEval.decision.reason).not.toContain('<= L')

    // 2) P2-02 (a): Genuine post-projection `4096 vs 5120` critical-channel overflow parity for `1-of-6` action capability group
    // using an independent healthy CRITICAL survival channel `unit_z:vital` (`100/100`, reserve `2`) with 32 x 32 x (4 vs 5) distinct losses!
    const buildTrueCriticalOneOfSixWorld = (thirdStepCount: number) => {
      const groupIds = Array.from({ length: 6 }, (_, idx) => `unit_g${idx + 1}:skill`)
      const step1Samples: ResourceAmount[][] = Array.from(
        { length: 32 },
        (_, i) => [
          { channelId: 'unit_z:vital', amount: (i + 1) * 0.05 },
          ...groupIds.map(id => ({ channelId: id, amount: 5 })),
        ],
      )
      const step2Samples: ResourceAmount[][] = Array.from(
        { length: 32 },
        (_, i) => [
          { channelId: 'unit_z:vital', amount: (i + 1) * 0.05 },
          ...groupIds.map(id => ({ channelId: id, amount: 5 })),
        ],
      )
      const step3Samples: ResourceAmount[][] = Array.from(
        { length: thirdStepCount },
        (_, i) => [
          { channelId: 'unit_z:vital', amount: (i + 1) * 0.05 },
          ...groupIds.map(id => ({ channelId: id, amount: 5 })),
        ],
      )
      return createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2, enterThresholdL: 0 },
        channels: [
          makeVitalChannel({ channelId: 'unit_z:vital', ownerKey: 'unit_z', current: 100, capacity: 100, safetyReserve: 2 }),
          ...groupIds.map((id, idx) => ({
            channelId: id,
            ownerKey: `unit_g${idx + 1}`,
            role: 'action' as const,
            unitKey: 'charge',
            estimate: { lower: 20, upper: 20, capacity: 100, confidence: 1 },
            refreshScope: 'service' as const,
            depletionEffect: 'action_disabled' as const,
            safetyReserve: 10,
            scale: 100,
            evidenceRefs: ['ev-g'],
            lastObservedAt: 1,
          })),
        ],
        capabilityRequirements: [
          {
            groupId: 'grp_1_of_6_crit_overflow',
            channelIds: groupIds,
            minSatisfiedCount: 1,
          },
        ],
        anchors: [
          makeRepeatableHealAnchor('anchor_origin', 'node_a', 'effect_verified', [
            'unit_z:vital',
            ...groupIds,
          ]),
        ],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'ab',
            contextKey: 'ctx_1',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: step1Samples,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-1'],
          },
          {
            fromNode: 'node_b',
            toNode: 'node_c',
            actionSignature: 'bc',
            contextKey: 'ctx_1',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: step2Samples,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-2'],
          },
          {
            fromNode: 'node_c',
            toNode: 'node_a',
            actionSignature: 'ca',
            contextKey: 'ctx_1',
            traversalCount: thirdStepCount,
            successfulArrivalCount: thirdStepCount,
            durationSamples: Array.from({ length: thirdStepCount }, () => 1),
            resourceLossSamples: step3Samples,
            outcomeSamples: Array.from({ length: thirdStepCount }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-3'],
          },
        ],
      })
    }

    const oneOfSix4096 = evaluateHomeostaticLogistics(buildTrueCriticalOneOfSixWorld(4), {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: { optionId: 'p1', fromNode: 'node_a', toNode: 'node_b', actionSignature: 'ab', contextKey: 'ctx_1' },
    })
    const oneOfSix5120 = evaluateHomeostaticLogistics(buildTrueCriticalOneOfSixWorld(5), {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: { optionId: 'p1', fromNode: 'node_a', toNode: 'node_b', actionSignature: 'ab', contextKey: 'ctx_1' },
    })
    expect(oneOfSix4096.decision.safetyMargin).toBeCloseTo(-0.05, 8)
    expect(oneOfSix5120.decision.safetyMargin).toBeCloseTo(-0.05, 8)
    expect(oneOfSix5120.decision.mode).toBe(oneOfSix4096.decision.mode)
    expect(oneOfSix5120.decision.preemptActiveObjective).toBe(oneOfSix4096.decision.preemptActiveObjective)
    expect(oneOfSix5120.decision.preemptActiveObjective).toBe(true)

    // 3) P2-02 (b): Genuine post-projection `4096 vs 5120` critical-channel overflow parity for already-downed `1-of-2 [X=0, Y=100]`
    // using an independent healthy CRITICAL survival channel `unit_z:vital` (`100/100`, reserve `2`) with 32 x 32 x (4 vs 5) distinct losses!
    const buildTrueCriticalDownedOneOfTwoWorld = (thirdStepCount: number) => {
      const mkZStep = (n: number): ResourceAmount[][] =>
        Array.from({ length: n }, (_, i) => [{ channelId: 'unit_z:vital', amount: (i + 1) * 0.05 }])
      return createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2, enterThresholdL: 0 },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 0, capacity: 100, safetyReserve: 10 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 100, capacity: 100, safetyReserve: 10 }),
          makeVitalChannel({ channelId: 'unit_z:vital', ownerKey: 'unit_z', current: 100, capacity: 100, safetyReserve: 2 }),
        ],
        capabilityRequirements: [
          {
            groupId: 'grp_downed_1_of_2_crit_overflow',
            channelIds: ['unit_x:vital', 'unit_y:vital'],
            minSatisfiedCount: 1,
          },
        ],
        anchors: [
          makeRepeatableHealAnchor('anchor_origin', 'node_a', 'effect_verified', [
            'unit_x:vital',
            'unit_y:vital',
            'unit_z:vital',
          ]),
        ],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_b',
            actionSignature: 'ab',
            contextKey: 'ctx_1',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: mkZStep(32),
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-1'],
          },
          {
            fromNode: 'node_b',
            toNode: 'node_c',
            actionSignature: 'bc',
            contextKey: 'ctx_1',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: mkZStep(32),
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-2'],
          },
          {
            fromNode: 'node_c',
            toNode: 'node_a',
            actionSignature: 'ca',
            contextKey: 'ctx_1',
            traversalCount: thirdStepCount,
            successfulArrivalCount: thirdStepCount,
            durationSamples: Array.from({ length: thirdStepCount }, () => 1),
            resourceLossSamples: mkZStep(thirdStepCount),
            outcomeSamples: Array.from({ length: thirdStepCount }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-3'],
          },
        ],
      })
    }

    const downed4096 = evaluateHomeostaticLogistics(buildTrueCriticalDownedOneOfTwoWorld(4), {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: { optionId: 'p1', fromNode: 'node_a', toNode: 'node_b', actionSignature: 'ab', contextKey: 'ctx_1' },
    })
    const downed5120 = evaluateHomeostaticLogistics(buildTrueCriticalDownedOneOfTwoWorld(5), {
      currentNode: 'node_a',
      stepIndex: 10,
      proposedAdvance: { optionId: 'p1', fromNode: 'node_a', toNode: 'node_b', actionSignature: 'ab', contextKey: 'ctx_1' },
    })
    expect(downed4096.decision.mode).toBe('normal')
    expect(downed5120.decision.mode).toBe('normal')
    expect(downed5120.decision.preemptActiveObjective).toBe(false)
    expect(downed4096.decision.safetyMargin).toBeCloseTo(0.9, 8)
    expect(downed5120.decision.safetyMargin).toBeCloseTo(0.9, 8)
  })

  it('r12-i2: preserves full-lifecycle (recordRouteEdgeTraversal -> topology sync -> JSON snapshot round-trip -> evaluateHomeostaticLogistics) bidirectional sigma-isomorphism under "ctx_a" <-> "default"', () => {
    const mapAtom = (id: string, sigma: ReadonlyMap<string, string>): string => sigma.get(id) ?? id

    const mapProseReason = (reason: string, sigma: ReadonlyMap<string, string>): string => {
      const entries = [...sigma.entries()].sort((a, b) => b[0].length - a[0].length)
      const tokenByIdx = new Map<string, string>()
      let working = reason
      entries.forEach(([from], idx) => {
        const quotedFrom = JSON.stringify(from)
        if (working.includes(quotedFrom)) {
          const tok = `\u0000__R12_Q_${idx}__\u0000`
          tokenByIdx.set(tok, JSON.stringify(sigma.get(from)!))
          working = working.split(quotedFrom).join(tok)
        }
      })
      for (const [tok, rep] of tokenByIdx.entries())
        working = working.split(tok).join(rep)
      return working
    }

    const mapBookmarkIdStructurally = (bmId: string, sigma: ReadonlyMap<string, string>): string => {
      try {
        const parsed: unknown = JSON.parse(bmId)
        if (Array.isArray(parsed)) {
          if (parsed.length === 4 && parsed[0] === '$bm' && typeof parsed[1] === 'string')
            return JSON.stringify(['$bm', mapAtom(parsed[1], sigma), parsed[2], parsed[3]])
          if (parsed.length === 2 && typeof parsed[0] === 'string' && typeof parsed[1] === 'number')
            return JSON.stringify([mapAtom(parsed[0], sigma), parsed[1]])
        }
      }
      catch {
        // atomic
      }
      return mapAtom(bmId, sigma)
    }

    const mapCycleSignatureStructurally = (sig: string, sigma: ReadonlyMap<string, string>): string => {
      const parsed: unknown = JSON.parse(sig)
      if (Array.isArray(parsed) && parsed.length === 7) {
        return JSON.stringify([
          parsed[0],
          mapAtom(String(parsed[1]), sigma),
          mapAtom(String(parsed[2]), sigma),
          parsed[3] === null ? null : mapAtom(String(parsed[3]), sigma),
          Array.isArray(parsed[4]) ? parsed[4].map(x => mapAtom(String(x), sigma)) : parsed[4],
          mapAtom(String(parsed[5]), sigma),
          mapAtom(String(parsed[6]), sigma),
        ])
      }
      return sig
    }

    const mapRouteStepStructurally = (step: LogisticsRouteStep, sigma: ReadonlyMap<string, string>): LogisticsRouteStep => {
      const mappedFrom = mapAtom(step.fromNode, sigma)
      const mappedAction = mapAtom(step.actionSignature, sigma)
      const mappedTo = step.unexploredDestination
        ? JSON.stringify([mappedFrom, mappedAction])
        : mapAtom(step.toNode, sigma)
      return {
        ...step,
        fromNode: mappedFrom,
        toNode: mappedTo,
        actionSignature: mappedAction,
        contextKey: step.implicitContextKey ? step.contextKey : mapAtom(step.contextKey, sigma),
      }
    }

    const mapBookmarkStructurally = (
      bm: SuspendedFrontierBookmark,
      sigma: ReadonlyMap<string, string>,
    ): SuspendedFrontierBookmark => ({
      ...bm,
      bookmarkId: mapBookmarkIdStructurally(bm.bookmarkId, sigma),
      campaignId: mapAtom(bm.campaignId, sigma),
      parentGoalId: mapAtom(bm.parentGoalId, sigma),
      suspendedObjectiveId: mapAtom(bm.suspendedObjectiveId, sigma),
      linkedLeadIds: bm.linkedLeadIds.map(id => mapAtom(id, sigma)),
      frontierNodeId: mapAtom(bm.frontierNodeId, sigma),
      frontierFingerprint: mapAtom(bm.frontierFingerprint, sigma),
      ...(bm.triggerDeficitChannelIds
        ? { triggerDeficitChannelIds: bm.triggerDeficitChannelIds.map(id => mapAtom(id, sigma)) }
        : {}),
      ...(bm.activeCycleSignature
        ? { activeCycleSignature: mapCycleSignatureStructurally(bm.activeCycleSignature, sigma) }
        : {}),
      ...(bm.corridorNodeIds
        ? { corridorNodeIds: bm.corridorNodeIds.map(id => mapAtom(id, sigma)) }
        : {}),
      ...(bm.originAnchorIds
        ? { originAnchorIds: bm.originAnchorIds.map(id => mapAtom(id, sigma)) }
        : {}),
      ...(bm.originAnchorNodeIds
        ? { originAnchorNodeIds: bm.originAnchorNodeIds.map(id => mapAtom(id, sigma)) }
        : {}),
      resumePredicates: bm.resumePredicates.map(p =>
        p.kind === 'scene_matches' ? { ...p, prefixOrExact: mapAtom(p.prefixOrExact, sigma) } : p,
      ),
      progressEvidenceRefs: bm.progressEvidenceRefs.map(r => mapAtom(r, sigma)),
      reason: mapProseReason(bm.reason, sigma),
    })

    const mapDecisionStructurally = (dec: LogisticsDecision, sigma: ReadonlyMap<string, string>): LogisticsDecision => ({
      ...dec,
      ...(dec.bottleneckChannelId !== undefined ? { bottleneckChannelId: mapAtom(dec.bottleneckChannelId, sigma) } : {}),
      ...(dec.selectedAnchorId !== undefined ? { selectedAnchorId: mapAtom(dec.selectedAnchorId, sigma) } : {}),
      ...(dec.recommendedFieldConversionId !== undefined
        ? { recommendedFieldConversionId: mapAtom(dec.recommendedFieldConversionId, sigma) }
        : {}),
      ...(dec.plannedRoute ? { plannedRoute: dec.plannedRoute.map(s => mapRouteStepStructurally(s, sigma)) } : {}),
      ...(dec.recommendedExplorationEdge
        ? { recommendedExplorationEdge: mapRouteStepStructurally(dec.recommendedExplorationEdge, sigma) }
        : {}),
      ...(dec.bookmark ? { bookmark: mapBookmarkStructurally(dec.bookmark, sigma) } : {}),
      ...(dec.resumedBookmark ? { resumedBookmark: mapBookmarkStructurally(dec.resumedBookmark, sigma) } : {}),
      ...(dec.cycleSignature !== undefined
        ? { cycleSignature: mapCycleSignatureStructurally(dec.cycleSignature, sigma) }
        : {}),
      reason: mapProseReason(dec.reason, sigma),
    })

    const lifecyclePermutations: Array<string[][]> = [
      [
        ['ctx_a', 'default'],
        ['node_a', 'node_b'],
        ['act_ab', 'act_ba'],
      ],
      [
        ['ctx_a', 'default', 'ctx_c'],
        ['node_a', 'node_b', '1'],
        ['act_ab', 'act_ba', 'implicitContextKey'],
        ['anchor_a', 'selectedAnchorId', '2'],
        ['unit_v:vital', 'bottleneckChannelId', '3'],
      ],
    ]

    for (const cycles of lifecyclePermutations) {
      const sigmaFwd = new Map<string, string>()
      const sigmaInv = new Map<string, string>()
      for (const cyc of cycles) {
        for (let i = 0; i < cyc.length; i += 1) {
          const cur = cyc[i]!
          const nxt = cyc[(i + 1) % cyc.length]!
          sigmaFwd.set(cur, nxt)
          sigmaInv.set(nxt, cur)
        }
      }
      const f = (id: string): string => mapAtom(id, sigmaFwd)

      const runFullLifecycleWorld = (fn: (id: string) => string) => {
        let st = createHomeostaticLogisticsState({
          thresholds: { riskQuantileAlpha: 0.2, enterThresholdL: 0 },
          channels: [
            makeVitalChannel({
              channelId: fn('unit_v:vital'),
              ownerKey: fn('anchor_a'),
              current: 20,
              capacity: 100,
              safetyReserve: 2,
            }),
          ],
          anchors: [
            makeRepeatableHealAnchor(fn('anchor_a'), fn('node_a'), 'effect_verified', [fn('unit_v:vital')]),
          ],
        })

        // 5 explicit `ctx_a` samples on `A -> B` (1 fatal loss 20, 4 zero-loss -> 1/5 = 0.20 fatal!)
        for (let i = 0; i < 5; i += 1) {
          st = recordRouteEdgeTraversal(st, {
            fromNode: fn('node_a'),
            toNode: fn('node_b'),
            actionSignature: fn('act_ab'),
            contextKey: fn('ctx_a'),
            durationCost: 1,
            resourceLosses: i === 0 ? [{ channelId: fn('unit_v:vital'), amount: 20 }] : [],
          })
        }

        // 1 omitted-context (`contextKey: undefined`) zero-loss sample on `A -> B` -> MUST NEVER merge with `default`!
        st = recordRouteEdgeTraversal(st, {
          fromNode: fn('node_a'),
          toNode: fn('node_b'),
          actionSignature: fn('act_ab'),
          durationCost: 1,
          resourceLosses: [],
        })

        // Verified 0-loss return `B -> A` with omitted contextKey + StateGraph & VisualPlaceMemory sync!
        st = recordRouteEdgeTraversal(st, {
          fromNode: fn('node_b'),
          toNode: fn('node_a'),
          actionSignature: fn('act_ba'),
          durationCost: 1,
          resourceLosses: [],
        })

        let sg = createUnifiedStateGraph()
        sg = recordStateGraphTransition(sg, {
          fromSceneKey: fn('node_a'),
          actionSig: fn('act_ab'),
          toSceneKey: fn('node_b'),
          uiChanged: true,
          stepIndex: 7,
        })
        sg = recordStateGraphTransition(sg, {
          fromSceneKey: fn('node_b'),
          actionSig: fn('act_ba'),
          toSceneKey: fn('node_a'),
          uiChanged: true,
          stepIndex: 8,
        })
        st = syncDirectedTopologyFromStateGraph(st, sg, undefined, {
          orderedTransitions: [
            { fromSceneKey: fn('node_a'), actionSignature: fn('act_ab'), toSceneKey: fn('node_b'), count: 6, lastStep: 7 },
            { fromSceneKey: fn('node_b'), actionSignature: fn('act_ba'), toSceneKey: fn('node_a'), count: 1, lastStep: 8 },
          ],
        })

        const vm: GenericVisualPlaceMemory = {
          nextId: 2,
          anchors: [
            {
              placeId: fn('node_a'),
              perceptualHash: '0000000000000001',
              firstSeenStep: 1,
              lastSeenStep: 7,
              visitCount: 6,
              transitions: {
                [fn('act_ab')]: { [fn('node_b')]: { toPlaceId: fn('node_b'), count: 6, lastStep: 7, isLargeJump: false } },
              },
            },
          ],
        }
        st = syncDirectedTopologyFromVisualPlaceMemory(st, vm, undefined, {
          orderedTransitions: [
            { fromPlaceId: fn('node_a'), actionKey: fn('act_ab'), toPlaceId: fn('node_b'), count: 6, lastStep: 7 },
          ],
        })

        // JSON serialize + worldline checkpoint round-trip to verify `implicitContextKey: true` survives deserialization!
        st = captureLogisticsCheckpoint(st, { checkpointId: 'cp-r12', stepIndex: 8 })
        const wireRoundTripped = JSON.parse(JSON.stringify(st)) as typeof st
        st = reconcileLogisticsTimelineEpoch(wireRoundTripped, {
          timelineEpoch: 0,
          checkpointId: 'cp-r12',
        })

        return evaluateHomeostaticLogistics(st, {
          currentNode: fn('node_a'),
          stepIndex: 9,
          proposedAdvance: {
            optionId: 'prop-ab',
            fromNode: fn('node_a'),
            toNode: fn('node_b'),
            actionSignature: fn('act_ab'),
            contextKey: fn('ctx_a'),
          },
        })
      }

      const origEval = runFullLifecycleWorld(s => s)
      const sigmaEval = runFullLifecycleWorld(f)

      expect(origEval.decision.mode).not.toBe('normal')
      expect(origEval.decision.preemptActiveObjective).toBe(true)
      expect(sigmaEval.decision.mode).toBe(origEval.decision.mode)
      expect(sigmaEval.decision.preemptActiveObjective).toBe(true)
      expect(mapDecisionStructurally(origEval.decision, sigmaFwd)).toEqual(sigmaEval.decision)
      expect(mapDecisionStructurally(sigmaEval.decision, sigmaInv)).toEqual(origEval.decision)
    }
  })

  it('r13-p0: propagates bookmark outbound RoundTripOutcome 4-class first-step exclusions across 4096/5120 overflow, enforces shared 2-step non-serviceable shop traversal in normal advance (61/256 > 0.2), and excludes vetoed anchorless horizon pushes from conservation exploration', () => {
    // 1) P0-02-A: Bookmark outbound `A -> S -> T -> F -> B -> A` (`4096` exact fatal vs `5120` overflow)
    // Standing at serviceable anchor `A` at full capacity (`X = Y = 20/20`, `Z = 100/100`), active bookmark `F`.
    // `A -> S`: 32 samples (4 kill X, 28 distinct tiny Z losses -> 32 projected outcomes).
    // `S -> T`: 4 vs 5 distinct tiny Z losses (`32 * 4 * 32 = 4096` vs `32 * 5 * 32 = 5120`).
    // `T -> F`: 32 samples (4 kill Y, 28 distinct tiny Z losses -> 32 projected outcomes).
    // `F -> B -> A`: 0 loss, plus safe alternative exploration exit `A -> U` (0 loss).
    // BOTH `4096` and `5120` MUST exclude `A -> S` and recommend `A -> U` (never `A -> S`)!
    const buildBookmarkOutboundWorld = (midSampleCount: number) => {
      const samplesAS: ResourceAmount[][] = Array.from({ length: 32 }, (_, idx) => (
        idx < 4
          ? [
              { channelId: 'unit_x:vital', amount: 20 },
              { channelId: 'unit_z:vital', amount: (idx + 1) * 0.001 },
            ]
          : [{ channelId: 'unit_z:vital', amount: (idx + 1) * 0.01 }]
      ))
      const samplesST: ResourceAmount[][] = Array.from({ length: midSampleCount }, (_, idx) => [
        { channelId: 'unit_z:vital', amount: (idx + 1) * 0.02 },
      ])
      const samplesTF: ResourceAmount[][] = Array.from({ length: 32 }, (_, idx) => (
        idx < 4
          ? [
              { channelId: 'unit_y:vital', amount: 20 },
              { channelId: 'unit_z:vital', amount: (idx + 1) * 0.0015 },
            ]
          : [{ channelId: 'unit_z:vital', amount: (idx + 1) * 0.015 }]
      ))

      const base = createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [
          makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 20, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 20, capacity: 20, safetyReserve: 2 }),
          makeVitalChannel({ channelId: 'unit_z:vital', ownerKey: 'unit_z', current: 100, capacity: 100, safetyReserve: 5 }),
        ],
        anchors: [
          makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', [
            'unit_x:vital',
            'unit_y:vital',
            'unit_z:vital',
          ]),
        ],
        routeEdges: [
          {
            fromNode: 'node_a',
            toNode: 'node_s',
            actionSignature: 'out_as',
            contextKey: 'ctx_1',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: samplesAS,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-as'],
          },
          {
            fromNode: 'node_s',
            toNode: 'node_t',
            actionSignature: 'out_st',
            contextKey: 'ctx_1',
            traversalCount: midSampleCount,
            successfulArrivalCount: midSampleCount,
            durationSamples: Array.from({ length: midSampleCount }, () => 1),
            resourceLossSamples: samplesST,
            outcomeSamples: Array.from({ length: midSampleCount }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-st'],
          },
          {
            fromNode: 'node_t',
            toNode: 'node_f',
            actionSignature: 'out_tf',
            contextKey: 'ctx_1',
            traversalCount: 32,
            successfulArrivalCount: 32,
            durationSamples: Array.from({ length: 32 }, () => 1),
            resourceLossSamples: samplesTF,
            outcomeSamples: Array.from({ length: 32 }, () => 'encounter' as const),
            reverseReachability: 'unknown',
            prerequisites: [],
            evidenceRefs: ['ev-tf'],
          },
          makeDeterministicEdge({
            fromNode: 'node_f',
            toNode: 'node_b',
            actionSignature: 'push_fb',
            contextKey: 'ctx_1',
            lossAmount: 0,
          }),
          makeDeterministicEdge({
            fromNode: 'node_b',
            toNode: 'node_a',
            actionSignature: 'ret_ba',
            contextKey: 'ctx_1',
            lossAmount: 0,
          }),
        ],
      })

      return {
        ...base,
        mode: 'service_interaction' as const,
        activeBookmark: {
          bookmarkId: 'bm-r13-outbound',
          campaignId: 'camp-r13',
          timelineEpoch: 0,
          parentGoalId: 'goal-r13',
          suspendedObjectiveId: 'obj-r13',
          linkedLeadIds: [],
          frontierNodeId: 'node_f',
          frontierFingerprint: 'node_f',
          triggerDeficitChannelIds: ['unit_x:vital'],
          originAnchorIds: ['anchor_a'],
          originAnchorNodeIds: ['node_a'],
          resumePredicates: [{ kind: 'scene_matches' as const, prefixOrExact: 'node_f' }],
          remainingActiveBudget: 12,
          progressEvidenceRefs: [],
          suspendedAtStep: 4,
          reason: 'Suspended at node_f for recovery.',
        },
      }
    }

    const bmOut4096 = evaluateHomeostaticLogistics(buildBookmarkOutboundWorld(4), {
      currentNode: 'node_a',
      stepIndex: 10,
      nextFrontierPush: {
        optionId: 'push-fb',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'push_fb',
        contextKey: 'ctx_1',
      },
      candidateUnexploredExits: [{ actionSignature: 'safe_bypass_u', toNode: 'node_u' }],
    })
    const bmOut5120 = evaluateHomeostaticLogistics(buildBookmarkOutboundWorld(5), {
      currentNode: 'node_a',
      stepIndex: 10,
      nextFrontierPush: {
        optionId: 'push-fb',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'push_fb',
        contextKey: 'ctx_1',
      },
      candidateUnexploredExits: [{ actionSignature: 'safe_bypass_u', toNode: 'node_u' }],
    })

    expect(bmOut4096.decision.mode).toBe('conserve_and_seek_anchor')
    expect(bmOut5120.decision.mode).toBe('conserve_and_seek_anchor')
    expect(bmOut4096.decision.logisticsCycleInfeasible).toBe(true)
    expect(bmOut5120.decision.logisticsCycleInfeasible).toBe(true)
    expect(bmOut4096.decision.recommendedExplorationEdge?.toNode).toBe('node_u')
    expect(bmOut5120.decision.recommendedExplorationEdge?.toNode).toBe('node_u')

    // Negative control (`P2-NEW-01`): without backup exit `node_u`, `recommendedExplorationEdge` MUST be `undefined`
    // across BOTH exact `32 * 4 * 32 = 4096` and overflow `32 * 5 * 32 = 5120` post-projection buckets!
    const bmOut4096NoBackup = evaluateHomeostaticLogistics(buildBookmarkOutboundWorld(4), {
      currentNode: 'node_a',
      stepIndex: 10,
      nextFrontierPush: {
        optionId: 'push-fb',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'push_fb',
        contextKey: 'ctx_1',
      },
    })
    const bmOut5120NoBackup = evaluateHomeostaticLogistics(buildBookmarkOutboundWorld(5), {
      currentNode: 'node_a',
      stepIndex: 10,
      nextFrontierPush: {
        optionId: 'push-fb',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'push_fb',
        contextKey: 'ctx_1',
      },
    })
    expect(bmOut4096NoBackup.decision.recommendedExplorationEdge).toBeUndefined()
    expect(bmOut5120NoBackup.decision.recommendedExplorationEdge).toBeUndefined()

    // 2) P0-02-B Residual Counterexample A: Normal advance into non-serviceable shop `A -> S -> W`
    // `X = 60/100 (reserve 10), alpha = 0.2`, no serviceable anchor.
    // `A -> S`: `@new = 0`, `@old = 1/16 loss 60`.
    // `S -> W`: `@new = 0`, `@old = 3/16 loss 60`.
    // True 2-step physical fatality = `1 - (15/16)*(13/16) = 61/256 = 0.23828125 >= 0.2`!
    // Must preempt `proposedAdvance = A -> S @new` into `conserve_and_seek_anchor` and NEVER recommend `A -> S`!
    const oneIn16Loss60: ResourceAmount[][] = Array.from(
      { length: 16 },
      (_, idx) => (idx === 0 ? [{ channelId: 'unit_alpha:vital_channel', amount: 60 }] : []),
    )
    const threeIn16Loss60: ResourceAmount[][] = Array.from(
      { length: 16 },
      (_, idx) => (idx < 3 ? [{ channelId: 'unit_alpha:vital_channel', amount: 60 }] : []),
    )
    const unserviceableShopNormalState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2 },
      channels: [
        makeVitalChannel({ current: 60, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'bag:credits',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'credits',
          estimate: { lower: 0, upper: 0, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-zero-credits'],
          lastObservedAt: 1,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_unaffordable_s',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_s' },
          interactionKey: 'talk_merchant',
          preconditions: [],
          conversions: [
            {
              conversionId: 'expensive_heal',
              consumes: [{ channelId: 'bag:credits', amount: 200 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 80 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 2,
          evidenceRefs: ['ev-shop-s'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_shop_s',
          contextKey: 'ctx_new',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_shop_s',
          contextKey: 'ctx_old',
          traversalCount: 16,
          successfulArrivalCount: 16,
          durationSamples: Array.from({ length: 16 }, () => 1),
          resourceLossSamples: oneIn16Loss60,
          outcomeSamples: Array.from({ length: 16 }, () => 'encounter' as const),
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as-old'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'exit_shop_w',
          contextKey: 'ctx_new',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'exit_shop_w',
          contextKey: 'ctx_old',
          traversalCount: 16,
          successfulArrivalCount: 16,
          durationSamples: Array.from({ length: 16 }, () => 1),
          resourceLossSamples: threeIn16Loss60,
          outcomeSamples: Array.from({ length: 16 }, () => 'encounter' as const),
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sw-old'],
        },
      ],
    })

    const shopNormalEval = evaluateHomeostaticLogistics(unserviceableShopNormalState, {
      currentNode: 'node_a',
      stepIndex: 8,
      proposedAdvance: {
        optionId: 'prop-shop-new',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'enter_shop_s',
        contextKey: 'ctx_new',
      },
    })
    expect(shopNormalEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(shopNormalEval.decision.preemptActiveObjective).toBe(true)
    expect(shopNormalEval.decision.recommendedExplorationEdge).toBeUndefined()
  })

  it('r13-p1: enforces observed-channel return exclusions before missing-channel early return, avoids 5-edge parallel S->M tail truncation & filters known-destination measured unexplored exits, preserves return-capable F<->B bypass alongside B->M->K, completes same-step unattributed R9 receipts, rollbacks same-step multi-receipts & legacy anchors without rebound, and projects live sources before dedup', () => {
    // 1) P1-07-A: `X = 18/100 (reserve 5)`, `Y = unobserved`, `A -> S (X -10) -> K (X -9) -> A (0)`
    // Missing `Y` triggers early conservation, yet `A -> S` (`18 - 10 - 9 = -1` fatal on `X`) MUST still be excluded!
    const missingYWithFatalXState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 18, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: undefined, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_x:vital', 'unit_y:vital']),
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'go_as',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 10 }], [{ channelId: 'unit_x:vital', amount: 10 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as'],
        },
        {
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 'go_sk',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 9 }], [{ channelId: 'unit_x:vital', amount: 9 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sk'],
        },
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'go_ka',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ],
    })
    const missingYEval = evaluateHomeostaticLogistics(missingYWithFatalXState, {
      currentNode: 'node_a',
      stepIndex: 5,
      candidateUnexploredExits: [{ actionSignature: 'probe_safe_u', toNode: 'node_u' }],
    })
    expect(missingYEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(missingYEval.decision.safetyMargin).toBe('unknown')
    expect(missingYEval.decision.recommendedExplorationEdge?.toNode).toBe('node_u')

    // 2) P1-07-B Counterexample A: `A -> S (X -10)`, `S -> M` having 4 actions with `X -9` (`sm_1..4`)
    // and 5th action `sm_5` with `Y -10` (`X = Y = 18/100`), `M -> K (0)`.
    // `sm_5` leaves `X = 8, Y = 8` (SAFE!) and MUST NOT be truncated by `sm_1..4`!
    const fiveParallelSmEdges = [
      ...[1, 2, 3, 4].map(idx => ({
        fromNode: 'node_s',
        toNode: 'node_m',
        actionSignature: `sm_x_${idx}`,
        contextKey: 'ctx_1',
        traversalCount: 2,
        successfulArrivalCount: 2,
        durationSamples: [1, 1],
        resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 9 }], [{ channelId: 'unit_x:vital', amount: 9 }]],
        outcomeSamples: ['encounter' as const, 'encounter' as const],
        reverseReachability: 'unknown' as const,
        prerequisites: [],
        evidenceRefs: [`ev-sm-${idx}`],
      })),
      {
        fromNode: 'node_s',
        toNode: 'node_m',
        actionSignature: 'sm_y_5_safe',
        contextKey: 'ctx_1',
        traversalCount: 2,
        successfulArrivalCount: 2,
        durationSamples: [1, 1],
        resourceLossSamples: [[{ channelId: 'unit_y:vital', amount: 10 }], [{ channelId: 'unit_y:vital', amount: 10 }]],
        outcomeSamples: ['encounter' as const, 'encounter' as const],
        reverseReachability: 'unknown' as const,
        prerequisites: [],
        evidenceRefs: ['ev-sm-5'],
      },
    ]
    const fiveParallelSmState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 18, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 18, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_x:vital', 'unit_y:vital']),
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'go_as',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 10 }], [{ channelId: 'unit_x:vital', amount: 10 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as'],
        },
        ...fiveParallelSmEdges,
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_k',
          actionSignature: 'go_mk',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'go_ka',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ],
    })
    const fiveSmEval = evaluateHomeostaticLogistics(fiveParallelSmState, {
      currentNode: 'node_a',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-as',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'go_as',
        contextKey: 'ctx_1',
      },
    })
    expect(fiveSmEval.decision.mode).toBe('normal')
    expect(fiveSmEval.decision.preemptActiveObjective).toBe(false)
    expect(fiveSmEval.decision.plannedRoute?.map(s => s.actionSignature)).toEqual(['sm_y_5_safe', 'go_mk'])

    // 3) P1-07-B Counterexample B: Known-destination + measured-loss `candidateUnexploredExits` (`act_as_6 -> node_s`, `X -10`)
    // facing `S -> K` (`X -9`) at `X = 18` MUST be excluded alongside historical `act_as_1..5`,
    // whereas genuinely unmeasured `act_as_unmeasured -> node_s` stays eligible!
    const fiveFatalAsState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 18, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_x:vital']),
      ],
      routeEdges: [
        ...[1, 2, 3, 4, 5].map(idx => ({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: `act_as_${idx}`,
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 10 }], [{ channelId: 'unit_x:vital', amount: 10 }]],
          outcomeSamples: ['encounter' as const, 'encounter' as const],
          reverseReachability: 'unknown' as const,
          prerequisites: [],
          evidenceRefs: [`ev-as-${idx}`],
        })),
        {
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 'go_sk',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 9 }], [{ channelId: 'unit_x:vital', amount: 9 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sk'],
        },
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'go_ka',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ],
    })
    const measuredCandAs6Eval = evaluateHomeostaticLogistics(fiveFatalAsState, {
      currentNode: 'node_a',
      stepIndex: 7,
      candidateUnexploredExits: [
        {
          actionSignature: 'act_as_6',
          toNode: 'node_s',
          estimatedLossSamples: [[{ channelId: 'unit_x:vital', amount: 10 }]],
        },
      ],
    })
    expect(measuredCandAs6Eval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(measuredCandAs6Eval.decision.recommendedExplorationEdge).toBeUndefined()

    const unmeasuredCandAsEval = evaluateHomeostaticLogistics(fiveFatalAsState, {
      currentNode: 'node_a',
      stepIndex: 7,
      candidateUnexploredExits: [
        {
          actionSignature: 'act_as_unmeasured',
          toNode: 'node_s',
        },
      ],
    })
    expect(unmeasuredCandAsEval.decision.recommendedExplorationEdge?.actionSignature).toBe('act_as_unmeasured')

    // 4) P1-09-A: `F <-> B`, `F -> M -> K` (dead-end non-returning anchor `K`), `B -> M`,
    // plus `candidateUnexploredExits: [{ actionSignature: 'new_way_to_m', toNode: 'node_m' }]`.
    // Must reject `F -> M`, reject `new_way_to_m`, AND still recommend return-capable bypass `F -> B`!
    const bypassWithSideDropToTrapState = createHomeostaticLogisticsState({
      thresholds: { enterThresholdL: 0.05, exitThresholdH: 0.2 },
      channels: [makeVitalChannel({ current: 10, capacity: 100, safetyReserve: 5 })],
      anchors: [
        makeRepeatableHealAnchor('anchor_dead_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel']),
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'go_fb',
          lossAmount: 1,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_f',
          actionSignature: 'go_bf',
          lossAmount: 1,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_m',
          actionSignature: 'go_fm_trap',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_m',
          actionSignature: 'drop_bm_trap',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_k',
          actionSignature: 'go_mk_trap',
          lossAmount: 0,
        }),
      ],
    })
    const bypassTrapEval = evaluateHomeostaticLogistics(bypassWithSideDropToTrapState, {
      currentNode: 'node_f',
      stepIndex: 8,
      candidateUnexploredExits: [{ actionSignature: 'new_way_to_m', toNode: 'node_m' }],
    })
    expect(bypassTrapEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(bypassTrapEval.decision.recommendedExplorationEdge?.actionSignature).toBe('go_fb')
    expect(bypassTrapEval.decision.recommendedExplorationEdge?.toNode).toBe('node_b')

    // 5) P1-10-A: Same-timeline, same-step (`step 9`), same-receipt (`R9`) unattributed->attributed completion:
    // Call 1 (`R9`, `conversionId: undefined` on twin catalog) -> `successfulUses = 1, twin_1 = 0, twin_2 = 0`.
    // Call 2 (`R9`, `conversionId: 'twin_2'`) -> `successfulUses` STAYS `1`, `twin_2.usedCount = 1`, `twin_1.usedCount = 0`.
    // Call 3 (duplicate unreceipted call on `step 9`) -> strict no-op (`successfulUses = 1, twin_2 = 1`).
    const twinReceiptState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 40, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'bag:coin',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'coin',
          estimate: { lower: 5, upper: 5, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-coin'],
          lastObservedAt: 1,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_twins',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop' },
          interactionKey: 'buy_twin',
          preconditions: [],
          conversions: [
            {
              conversionId: 'twin_1',
              consumes: [{ channelId: 'bag:coin', amount: 1 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
            {
              conversionId: 'twin_2',
              consumes: [{ channelId: 'bag:coin', amount: 1 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 1,
          evidenceRefs: ['ev-twins'],
        },
      ],
    })
    const postTwinChannels = observeAndDecayResourceChannels(twinReceiptState, {
      stepIndex: 9,
      observations: [
        { channelId: 'unit_alpha:vital_channel', value: 70, capacity: 100 },
        { channelId: 'bag:coin', value: 4 },
      ],
    }).channels

    const r9Call1 = adjudicateServiceAnchorInteraction(twinReceiptState, {
      anchorId: 'shop_twins',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_twin', receiptId: 'R9' },
      beforeChannels: twinReceiptState.channels,
      afterChannels: postTwinChannels,
      stepIndex: 9,
    })
    expect(r9Call1.anchor.successfulUses).toBe(1)
    expect(r9Call1.anchor.conversions.find(c => c.conversionId === 'twin_1')!.usedCount).toBe(0)
    expect(r9Call1.anchor.conversions.find(c => c.conversionId === 'twin_2')!.usedCount).toBe(0)

    const r9Call2 = adjudicateServiceAnchorInteraction(r9Call1.state, {
      anchorId: 'shop_twins',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_twin', receiptId: 'R9', conversionId: 'twin_2' },
      beforeChannels: twinReceiptState.channels,
      afterChannels: postTwinChannels,
      stepIndex: 9,
    })
    expect(r9Call2.anchor.successfulUses).toBe(1)
    expect(r9Call2.anchor.conversions.find(c => c.conversionId === 'twin_1')!.usedCount).toBe(0)
    expect(r9Call2.anchor.conversions.find(c => c.conversionId === 'twin_2')!.usedCount).toBe(1)

    const r9Call3UnreceiptedReplay = adjudicateServiceAnchorInteraction(r9Call2.state, {
      anchorId: 'shop_twins',
      interactionDispatched: true,
      beforeChannels: twinReceiptState.channels,
      afterChannels: postTwinChannels,
      stepIndex: 9,
    })
    expect(r9Call3UnreceiptedReplay.anchor.successfulUses).toBe(1)
    expect(r9Call3UnreceiptedReplay.anchor.conversions.find(c => c.conversionId === 'twin_2')!.usedCount).toBe(1)

    // 6) P1-10-C: (a) Two distinct receipts `R1, R2` on same step `16` -> `usedCount === 2, usageEvents.length === 2`
    // -> rollback to step `15` restores `usedCount === 0` (no phantom `baselineUsedCount = 1`)!
    // (b) Legacy unlogged anchor `{ successfulUses: 1, lastSuccessfulUseStep: 16 }` rolled back to step `15`
    // restores `successfulUses === 0` and NEVER rebounds to `1` on subsequent normalization!
    const r16Post1 = observeAndDecayResourceChannels(twinReceiptState, {
      stepIndex: 16,
      observations: [
        { channelId: 'unit_alpha:vital_channel', value: 70, capacity: 100 },
        { channelId: 'bag:coin', value: 4 },
      ],
    }).channels
    const r16Post2 = observeAndDecayResourceChannels(twinReceiptState, {
      stepIndex: 16,
      observations: [
        { channelId: 'unit_alpha:vital_channel', value: 100, capacity: 100 },
        { channelId: 'bag:coin', value: 3 },
      ],
    }).channels
    const tx16One = adjudicateServiceAnchorInteraction(twinReceiptState, {
      anchorId: 'shop_twins',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_twin', receiptId: 'R16_1', conversionId: 'twin_1' },
      beforeChannels: twinReceiptState.channels,
      afterChannels: r16Post1,
      stepIndex: 16,
    })
    const tx16Two = adjudicateServiceAnchorInteraction(tx16One.state, {
      anchorId: 'shop_twins',
      interactionDispatched: true,
      dispatchReceipt: { dispatchedActionKey: 'buy_twin', receiptId: 'R16_2', conversionId: 'twin_1' },
      beforeChannels: r16Post1,
      afterChannels: r16Post2,
      stepIndex: 16,
    })
    expect(tx16Two.anchor.successfulUses).toBe(2)
    expect(tx16Two.anchor.conversions.find(c => c.conversionId === 'twin_1')!.usedCount).toBe(2)
    expect(tx16Two.anchor.conversions.find(c => c.conversionId === 'twin_1')!.usageEvents).toHaveLength(2)

    const rolledFromSameStepTwoReceipts = reconcileLogisticsTimelineEpoch(tx16Two.state, {
      timelineEpoch: 0,
      restoredStep: 15,
    })
    expect(rolledFromSameStepTwoReceipts.anchors.shop_twins!.successfulUses).toBe(0)
    expect(
      rolledFromSameStepTwoReceipts.anchors.shop_twins!.conversions.find(c => c.conversionId === 'twin_1')!.usedCount,
    ).toBe(0)

    const legacyUnloggedAnchorState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 50, capacity: 100, safetyReserve: 5 })],
      anchors: [
        {
          ...makeRepeatableHealAnchor('legacy_shrine', 'node_a', 'effect_verified', ['unit_alpha:vital_channel']),
          successfulUses: 1,
          lastSuccessfulUseEpoch: 0,
          lastSuccessfulUseStep: 16,
        },
      ],
    })
    const rolledLegacy1 = reconcileLogisticsTimelineEpoch(legacyUnloggedAnchorState, {
      timelineEpoch: 0,
      restoredStep: 15,
    })
    expect(rolledLegacy1.anchors.legacy_shrine!.successfulUses).toBe(0)
    const rolledLegacy2 = reconcileLogisticsTimelineEpoch(rolledLegacy1, {
      timelineEpoch: 1,
      restoredStep: 15,
    })
    expect(rolledLegacy2.anchors.legacy_shrine!.successfulUses).toBe(0)

    // 7) P1-NEW: Critical-channel projection before live multi-source deduplication:
    // `proposedAdvance` (`1/8` fatal `X: 20`) and `candidateUnexploredExits` (`1/8` fatal `X: 20` + non-critical `bag:dust: 1`)
    // share the exact same critical-channel loss multiset (`12.5% < 20%`) and MUST NOT double-merge (`23.4375% >= 20%`)!
    const oneIn8CritOnly: ResourceAmount[][] = Array.from(
      { length: 8 },
      (_, idx) => (idx === 0 ? [{ channelId: 'unit_x:vital', amount: 20 }] : []),
    )
    const oneIn8CritPlusStock: ResourceAmount[][] = Array.from(
      { length: 8 },
      (_, idx) =>
        idx === 0
          ? [
              { channelId: 'unit_x:vital', amount: 20 },
              { channelId: 'bag:dust', amount: 1 },
            ]
          : [],
    )
    const projectedLiveDedupState = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2, enterThresholdL: 0 },
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 20, capacity: 20, safetyReserve: 2 }),
        {
          channelId: 'bag:dust',
          ownerKey: 'bag',
          role: 'stock',
          unitKey: 'dust',
          estimate: { lower: 10, upper: 10, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-dust'],
          lastObservedAt: 1,
        },
      ],
      anchors: [makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', ['unit_x:vital'])],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_a',
          actionSignature: 'ret_ba',
          contextKey: 'default',
          lossAmount: 0,
        }),
      ],
    })
    const projectedLiveDedupEval = evaluateHomeostaticLogistics(projectedLiveDedupState, {
      currentNode: 'node_a',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'prop-ab',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'go_ab',
        contextKey: 'default',
        estimatedLossSamples: oneIn8CritOnly,
      },
      candidateUnexploredExits: [
        {
          actionSignature: 'go_ab',
          toNode: 'node_b',
          estimatedLossSamples: oneIn8CritPlusStock,
        },
      ],
    })
    expect(projectedLiveDedupEval.decision.mode).toBe('normal')
    expect(projectedLiveDedupEval.decision.preemptActiveObjective).toBe(false)
  })

  it('r13-p2: emits structured bookmark round-trip physical-veto rationale (never claiming 0.800 < 0.15) and structured one-way resupply outbound+crossing margin shortfall rationale (never misattributing to physical fatality)', () => {
    // 1) Bookmark round-trip vetoed by cross-context physical joint fatality while context-local margin is `0.900 >= 0.15`:
    const oneIn8Fatal20: ResourceAmount[][] = Array.from(
      { length: 8 },
      (_, idx) => (idx === 0 ? [{ channelId: 'unit_alpha:vital_channel', amount: 20 }] : []),
    )
    const baseBmPhysVeto = createHomeostaticLogisticsState({
      thresholds: { riskQuantileAlpha: 0.2, exitThresholdH: 0.15 },
      channels: [makeVitalChannel({ current: 20, capacity: 20, safetyReserve: 2 })],
      anchors: [makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', ['unit_alpha:vital_channel'])],
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_a', toNode: 'node_f', actionSignature: 'out_af', contextKey: 'ctx_new', lossAmount: 0 }),
        {
          fromNode: 'node_a',
          toNode: 'node_f',
          actionSignature: 'out_af',
          contextKey: 'ctx_old',
          traversalCount: 8,
          successfulArrivalCount: 8,
          durationSamples: Array.from({ length: 8 }, () => 1),
          resourceLossSamples: oneIn8Fatal20,
          outcomeSamples: Array.from({ length: 8 }, () => 'encounter' as const),
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-af-old'],
        },
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_b', actionSignature: 'push_fb', contextKey: 'ctx_new', lossAmount: 0 }),
        {
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'push_fb',
          contextKey: 'ctx_old',
          traversalCount: 8,
          successfulArrivalCount: 8,
          durationSamples: Array.from({ length: 8 }, () => 1),
          resourceLossSamples: oneIn8Fatal20,
          outcomeSamples: Array.from({ length: 8 }, () => 'encounter' as const),
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-fb-old'],
        },
        makeDeterministicEdge({ fromNode: 'node_b', toNode: 'node_a', actionSignature: 'ret_ba', contextKey: 'ctx_new', lossAmount: 0 }),
      ],
    })
    const bmPhysVetoEval = evaluateHomeostaticLogistics(
      {
        ...baseBmPhysVeto,
        mode: 'service_interaction',
        activeBookmark: {
          bookmarkId: 'bm-phys-rationale',
          campaignId: 'camp-r13',
          timelineEpoch: 0,
          parentGoalId: 'goal-r13',
          suspendedObjectiveId: 'obj-r13',
          linkedLeadIds: [],
          frontierNodeId: 'node_f',
          frontierFingerprint: 'node_f',
          originAnchorIds: ['anchor_a'],
          originAnchorNodeIds: ['node_a'],
          resumePredicates: [{ kind: 'scene_matches', prefixOrExact: 'node_f' }],
          remainingActiveBudget: 10,
          progressEvidenceRefs: [],
          suspendedAtStep: 3,
          reason: 'Suspended.',
        },
      },
      {
        currentNode: 'node_a',
        stepIndex: 9,
        nextFrontierPush: {
          optionId: 'push-fb-new',
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'push_fb',
          contextKey: 'ctx_new',
        },
      },
    )
    expect(bmPhysVetoEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(bmPhysVetoEval.decision.reason).toContain('violates physical joint survival safety bounds')
    expect(bmPhysVetoEval.decision.reason).not.toContain('remains below exitThresholdH')

    // 2) One-way preparation outbound (`K -> A` loss `80`) + crossing (`A -> B` loss `10`) at `100` capacity (`reserve = 5`):
    // 1-step `pushOnlyFullCap = 0.85 >= 0.15`, while `K -> A -> B = 0.05 < 0.15` (`minSurvivalBalanceAfter = 10 > 0`).
    // Must report `fails oneWayEntryThreshold`, NEVER `violates physical joint survival safety`!
    const oneWayOutboundShortfallState = createHomeostaticLogisticsState({
      thresholds: { oneWayEntryThreshold: 0.15, exitThresholdH: 0.15, enterThresholdL: 0.05 },
      channels: [makeVitalChannel({ current: 18, capacity: 100, safetyReserve: 5 })],
      anchors: [makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel'])],
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_a', toNode: 'node_k', actionSignature: 'ret_ak', lossAmount: 2 }),
        makeDeterministicEdge({ fromNode: 'node_k', toNode: 'node_a', actionSignature: 'out_ka', lossAmount: 80 }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_b',
          actionSignature: 'jump_ab',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
      ],
    })
    const oneWayShortfallEval = evaluateHomeostaticLogistics(oneWayOutboundShortfallState, {
      currentNode: 'node_a',
      stepIndex: 11,
      proposedAdvance: {
        optionId: 'jump-ab',
        fromNode: 'node_a',
        toNode: 'node_b',
        actionSignature: 'jump_ab',
      },
    })
    expect(oneWayShortfallEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(oneWayShortfallEval.decision.reason).toContain('fails oneWayEntryThreshold')
    expect(oneWayShortfallEval.decision.reason).not.toContain('violates physical joint survival safety')
  })

  it('r13-i2: isolates explicit "default" from implicit topology sync (creating [A, act, B, null] without mutating [A, act, B, "default"]) and preserves bidirectional sigma-isomorphism across { ...recommendedExplorationEdge } write-back into recordRouteEdgeTraversal', () => {
    // 1) Explicit-only `[A, act, B, "default"]` (`traversalCount = 1`) + omitted-context StateGraph & VisualPlaceMemory sync (`count = 7`):
    // MUST leave `[A, act, B, "default"]` untouched at `traversalCount = 1` and create `[A, act, B, null]` with `implicitContextKey: true, traversalCount = 7`!
    let explicitDefaultOnly = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 50, capacity: 100, safetyReserve: 5 })],
    })
    explicitDefaultOnly = recordRouteEdgeTraversal(explicitDefaultOnly, {
      fromNode: 'node_a',
      toNode: 'node_b',
      actionSignature: 'act_ab',
      contextKey: 'default',
      durationCost: 1,
      resourceLosses: [{ channelId: 'unit_alpha:vital_channel', amount: 15 }],
    })

    let sgImplicit = createUnifiedStateGraph()
    for (let s = 1; s <= 7; s += 1) {
      sgImplicit = recordStateGraphTransition(sgImplicit, {
        fromSceneKey: 'node_a',
        actionSig: 'act_ab',
        toSceneKey: 'node_b',
        uiChanged: true,
        stepIndex: s,
      })
    }
    const afterSgImplicit = syncDirectedTopologyFromStateGraph(explicitDefaultOnly, sgImplicit)
    const explicitKey = makeRouteEdgeKey('node_a', 'act_ab', 'node_b', 'default', false)
    const implicitKey = makeRouteEdgeKey('node_a', 'act_ab', 'node_b', undefined, true)
    expect(afterSgImplicit.routeEdges[explicitKey]!.traversalCount).toBe(1)
    expect(afterSgImplicit.routeEdges[explicitKey]!.implicitContextKey).toBeUndefined()
    expect(afterSgImplicit.routeEdges[implicitKey]!.traversalCount).toBe(7)
    expect(afterSgImplicit.routeEdges[implicitKey]!.implicitContextKey).toBe(true)

    const vmImplicit: GenericVisualPlaceMemory = {
      nextId: 2,
      anchors: [
        {
          placeId: 'node_a',
          perceptualHash: '0000000000000001',
          firstSeenStep: 1,
          lastSeenStep: 9,
          visitCount: 9,
          transitions: {
            act_ab: { node_b: { toPlaceId: 'node_b', count: 9, lastStep: 9, isLargeJump: false } },
          },
        },
      ],
    }
    const afterVmImplicit = syncDirectedTopologyFromVisualPlaceMemory(explicitDefaultOnly, vmImplicit)
    expect(afterVmImplicit.routeEdges[explicitKey]!.traversalCount).toBe(1)
    expect(afterVmImplicit.routeEdges[implicitKey]!.traversalCount).toBe(9)
    expect(afterVmImplicit.routeEdges[implicitKey]!.implicitContextKey).toBe(true)

    // 2) Full write-back isomorphism (`recordRouteEdgeTraversal(state, { ...recommendedExplorationEdge, durationCost: 1, resourceLosses: [] })`)
    // under `"ctx_a" <-> "default"`!
    const sigmaFwd = new Map<string, string>([
      ['ctx_a', 'default'],
      ['default', 'ctx_a'],
      ['node_a', 'node_b'],
      ['node_b', 'node_a'],
    ])
    const sigmaInv = new Map<string, string>([
      ['default', 'ctx_a'],
      ['ctx_a', 'default'],
      ['node_b', 'node_a'],
      ['node_a', 'node_b'],
    ])
    const mapAtom = (id: string, m: ReadonlyMap<string, string>): string => m.get(id) ?? id

    const runWriteBackLifecycle = (fn: (id: string) => string) => {
      let st = createHomeostaticLogisticsState({
        thresholds: { riskQuantileAlpha: 0.2 },
        channels: [makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 10 })],
      })

      // Explicit `fn('ctx_a')` edge on `act_known` with 5 samples of 10 loss
      for (let i = 0; i < 5; i += 1) {
        st = recordRouteEdgeTraversal(st, {
          fromNode: fn('node_a'),
          toNode: fn('node_b'),
          actionSignature: 'act_known',
          contextKey: fn('ctx_a'),
          durationCost: 1,
          resourceLosses: [{ channelId: 'unit_alpha:vital_channel', amount: 10 }],
        })
      }

      // First decision recommends omitted-context `candidateUnexploredExits` (`act_probe`, `implicitContextKey: true, contextKey: 'default'`)!
      const firstEval = evaluateHomeostaticLogistics(st, {
        currentNode: fn('node_a'),
        stepIndex: 6,
        candidateUnexploredExits: [{ actionSignature: 'act_probe', toNode: fn('node_b') }],
      })
      const stepToExecute = firstEval.decision.recommendedExplorationEdge!
      expect(stepToExecute.actionSignature).toBe('act_probe')
      expect(stepToExecute.implicitContextKey).toBe(true)

      // Also record an explicit `fn('ctx_a')` (which maps to `'default'` under sigma!) high-loss sample on `act_probe`,
      // and then write `{ ...stepToExecute, durationCost: 1, resourceLosses: [] }` directly back into `recordRouteEdgeTraversal`!
      // MUST write into `[fn('node_a'), 'act_probe', fn('node_b'), null]`, NEVER polluting explicit `"default"` (`fn('ctx_a')` under sigma)!
      st = firstEval.state
      for (let i = 0; i < 5; i += 1) {
        st = recordRouteEdgeTraversal(st, {
          fromNode: fn('node_a'),
          toNode: fn('node_b'),
          actionSignature: 'act_probe',
          contextKey: fn('ctx_a'),
          durationCost: 1,
          resourceLosses: [{ channelId: 'unit_alpha:vital_channel', amount: 8 }],
        })
      }
      st = recordRouteEdgeTraversal(st, {
        ...stepToExecute,
        durationCost: 1,
        resourceLosses: [],
      })

      // Also sync omitted-context StateGraph when `[..., "default"]` exists under sigma!
      let sg = createUnifiedStateGraph()
      sg = recordStateGraphTransition(sg, {
        fromSceneKey: fn('node_a'),
        actionSig: 'act_probe',
        toSceneKey: fn('node_b'),
        uiChanged: true,
        stepIndex: 7,
      })
      st = syncDirectedTopologyFromStateGraph(st, sg)

      const explicitEdgeAfter = st.routeEdges[makeRouteEdgeKey(fn('node_a'), 'act_probe', fn('node_b'), fn('ctx_a'), false)]!
      const implicitEdgeAfter = st.routeEdges[makeRouteEdgeKey(fn('node_a'), 'act_probe', fn('node_b'), undefined, true)]!
      expect(explicitEdgeAfter.resourceLossSamples).toHaveLength(5)
      expect(implicitEdgeAfter.resourceLossSamples).toHaveLength(1)

      return evaluateHomeostaticLogistics(
        {
          ...st,
          mode: 'normal',
          activeBookmark: undefined,
        },
        {
          currentNode: fn('node_a'),
          stepIndex: 8,
        },
      )
    }

    const origWb = runWriteBackLifecycle(s => s)
    const sigmaWb = runWriteBackLifecycle(s => mapAtom(s, sigmaFwd))

    expect(origWb.decision.recommendedExplorationEdge?.implicitContextKey).toBe(true)
    expect(sigmaWb.decision.recommendedExplorationEdge?.implicitContextKey).toBe(true)
    expect({
      ...origWb.decision.recommendedExplorationEdge!,
      fromNode: mapAtom(origWb.decision.recommendedExplorationEdge!.fromNode, sigmaFwd),
      toNode: mapAtom(origWb.decision.recommendedExplorationEdge!.toNode, sigmaFwd),
    }).toEqual(sigmaWb.decision.recommendedExplorationEdge)
    expect({
      ...sigmaWb.decision.recommendedExplorationEdge!,
      fromNode: mapAtom(sigmaWb.decision.recommendedExplorationEdge!.fromNode, sigmaInv),
      toNode: mapAtom(sigmaWb.decision.recommendedExplorationEdge!.toNode, sigmaInv),
    }).toEqual(origWb.decision.recommendedExplorationEdge)
  })

  it('r14-p0: propagates currentRt.excludedFirstStepKeys into bookmark live-proposal veto (P0-02-A) and enforces shared real 2-step irreversible forward lookahead across all parallel conservation candidates (P0-02-B)', () => {
    // 1) P0-02-A: Dual outbound (`A -> F @ctx_old` safe 0-loss, `A -> S (X -40) -> F (X -60)` fatal on `X`),
    // `X = 100/100 (reserve 5)`, `Y = 60/100 (reserve 5)` (so ordinary `effectiveDeficitIds` only contains `Y`,
    // excluding `anchor_a` which covers `X` only, while bookmark trigger was `X`!), live `proposedAdvance = A -> F @ctx_new` (unmeasured).
    const dualOutboundBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 100, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 60, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', ['unit_x:vital']),
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_f',
          actionSignature: 'act_af',
          contextKey: 'ctx_old',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'act_as_trap',
          contextKey: 'ctx_old',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 40 }], [{ channelId: 'unit_x:vital', amount: 40 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as'],
        },
        {
          fromNode: 'node_s',
          toNode: 'node_f',
          actionSignature: 'act_sf_trap',
          contextKey: 'ctx_old',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 60 }], [{ channelId: 'unit_x:vital', amount: 60 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sf'],
        },
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'act_fb',
          contextKey: 'ctx_old',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_a',
          actionSignature: 'act_ba',
          contextKey: 'ctx_old',
          lossAmount: 0,
        }),
      ],
    })
    const dualOutboundBookmarkState = {
      ...dualOutboundBase,
      mode: 'service_interaction' as const,
      activeBookmark: {
        bookmarkId: 'bm-r14-dual-out',
        campaignId: 'camp-r14',
        timelineEpoch: 0,
        parentGoalId: 'goal-r14',
        suspendedObjectiveId: 'obj-r14',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_x:vital'],
        originAnchorIds: ['anchor_a'],
        originAnchorNodeIds: ['node_a'],
        resumePredicates: [{ kind: 'scene_matches' as const, prefixOrExact: 'node_f' }],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 3,
        reason: 'Suspended for X recovery.',
      },
    }

    const dualOutNoBackup = evaluateHomeostaticLogistics(dualOutboundBookmarkState, {
      currentNode: 'node_a',
      stepIndex: 8,
      proposedAdvance: {
        optionId: 'live-af-new',
        fromNode: 'node_a',
        toNode: 'node_f',
        actionSignature: 'act_af',
        contextKey: 'ctx_new',
      },
    })
    expect(dualOutNoBackup.decision.mode).toBe('conserve_and_seek_anchor')
    expect(dualOutNoBackup.decision.preemptActiveObjective).toBe(true)
    expect(dualOutNoBackup.decision.recommendedExplorationEdge).toBeUndefined()

    const dualOutWithSafeU = evaluateHomeostaticLogistics(dualOutboundBookmarkState, {
      currentNode: 'node_a',
      stepIndex: 8,
      proposedAdvance: {
        optionId: 'live-af-new',
        fromNode: 'node_a',
        toNode: 'node_f',
        actionSignature: 'act_af',
        contextKey: 'ctx_new',
      },
      candidateUnexploredExits: [{ actionSignature: 'probe_safe_u', toNode: 'node_u' }],
    })
    expect(dualOutWithSafeU.decision.recommendedExplorationEdge?.toNode).toBe('node_u')

    // 2) P0-02-B: Anchorless parallel irreversible actions `enter_1` and `enter_2` (`A -> S` loss 10 `blocked`),
    // sole forward exit `S -> W` (`loss 55`, `60 - 10 - 55 = -5 <= 0`), live `proposedAdvance = enter_1`.
    // Must preempt `enter_1` AND also exclude `enter_2` while keeping genuinely unknown exits eligible!
    const parallelIrreversibleState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 60, capacity: 100, safetyReserve: 10 })],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_1',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_2',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'forward',
          lossAmount: 55,
          reverseReachability: 'blocked',
        }),
      ],
    })

    const parallelNoAltEval = evaluateHomeostaticLogistics(parallelIrreversibleState, {
      currentNode: 'node_a',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'prop-enter-1',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'enter_1',
      },
    })
    expect(parallelNoAltEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(parallelNoAltEval.decision.preemptActiveObjective).toBe(true)
    expect(parallelNoAltEval.decision.recommendedExplorationEdge).toBeUndefined()

    const parallelWithUnknownExit = evaluateHomeostaticLogistics(parallelIrreversibleState, {
      currentNode: 'node_a',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'prop-enter-1',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'enter_1',
      },
      candidateUnexploredExits: [{ actionSignature: 'genuinely_unknown_exit' }],
    })
    expect(parallelWithUnknownExit.decision.recommendedExplorationEdge?.actionSignature).toBe('genuinely_unknown_exit')
    expect(parallelWithUnknownExit.decision.recommendedExplorationEdge?.unexploredDestination).toBe(true)
  })

  it('r14-p1: decouples physical fatality anchors from effectiveDeficitIds (P1-07-A), propagates search truncation & bounds 5^10 parallel expansions (P1-07-B/P1-NEW-02), preserves F<->B bypass with fatal B->M (P1-09-A), upgrades unreceipted conversions to R1 while enforcing maxUses on distinct R2 (P1-10-A/P1-NEW-01), and atomically trims snapshot+earlier restoredStep ledgers (P1-10-C)', () => {
    // 1) P1-07-A: `X = 30/100 (reserve 5)` (above H), `Y` unobserved, `K` covers `X` ONLY!
    // `A -> S (X -15) -> K (X -15) -> A (0)` (`30 - 15 - 15 = 0 <= 0` fatal on `X`).
    // Even without backup exit `U`, `A -> S` MUST be excluded (`recommendedExplorationEdge === undefined`)!
    const xOnlyAnchorFatalState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 30, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: undefined, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k_x_only', 'node_k', 'effect_verified', ['unit_x:vital']),
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'go_as_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as15'],
        },
        {
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 'go_sk_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sk15'],
        },
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'go_ka_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ],
    })
    const xOnlyNoBackupEval = evaluateHomeostaticLogistics(xOnlyAnchorFatalState, {
      currentNode: 'node_a',
      stepIndex: 4,
      candidateUnexploredExits: [
        {
          actionSignature: 'new_cand_as_15',
          toNode: 'node_s',
          estimatedLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }]],
        },
      ],
    })
    expect(xOnlyNoBackupEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(xOnlyNoBackupEval.decision.safetyMargin).toBe('unknown')
    expect(xOnlyNoBackupEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 2) P1-07-B: Full-capacity one-way prep truncation via `I1..I5 -> M -> F`
    // `X = 18/100 (reserve 5)`, `Y = 100/100 (reserve 5)`, `F -> K (X -2)`, `K` heals `X`, `K -> S (0)`,
    // `S -> I1..4 -> M -> F` each lose `X: 30` (fatal with `F -> B` `X -70`), while `S -> I5 -> M -> F` loses `Y: 40`
    // (`X = 30, Y = 60, M = 0.25 >= 0.20` viable!). Search truncation at `M` MUST NOT flag `logisticsCycleInfeasible: true`!
    const i1To5Edges = [
      ...[1, 2, 3, 4].flatMap(idx => [
        {
          fromNode: 'node_s',
          toNode: `node_i${idx}`,
          actionSignature: `go_s_i${idx}`,
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 30 }], [{ channelId: 'unit_x:vital', amount: 30 }]],
          outcomeSamples: ['encounter' as const, 'encounter' as const],
          reverseReachability: 'unknown' as const,
          prerequisites: [],
          evidenceRefs: [`ev-si${idx}`],
        },
        makeDeterministicEdge({
          fromNode: `node_i${idx}`,
          toNode: 'node_m',
          actionSignature: `go_i${idx}_m`,
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ]),
      {
        fromNode: 'node_s',
        toNode: 'node_i5',
        actionSignature: 'go_s_i5',
        contextKey: 'ctx_1',
        traversalCount: 2,
        successfulArrivalCount: 2,
        durationSamples: [1, 1],
        resourceLossSamples: [[{ channelId: 'unit_y:vital', amount: 40 }], [{ channelId: 'unit_y:vital', amount: 40 }]],
        outcomeSamples: ['encounter' as const, 'encounter' as const],
        reverseReachability: 'unknown' as const,
        prerequisites: [],
        evidenceRefs: ['ev-si5'],
      },
      makeDeterministicEdge({
        fromNode: 'node_i5',
        toNode: 'node_m',
        actionSignature: 'go_i5_m',
        contextKey: 'ctx_1',
        lossAmount: 0,
      }),
    ]
    const truncatedOneWayPrepState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 18, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 100, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_x:vital']),
      ],
      routeEdges: [
        {
          fromNode: 'node_f',
          toNode: 'node_k',
          actionSignature: 'retreat_fk',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 2 }], [{ channelId: 'unit_x:vital', amount: 2 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-fk'],
        },
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_s',
          actionSignature: 'out_ks',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        ...i1To5Edges,
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_f',
          actionSignature: 'out_mf',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'jump_fb',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 70 }], [{ channelId: 'unit_x:vital', amount: 70 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'blocked',
          prerequisites: [],
          evidenceRefs: ['ev-fb'],
        },
      ],
    })
    const truncOneWayEval = evaluateHomeostaticLogistics(truncatedOneWayPrepState, {
      currentNode: 'node_f',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-jump-fb',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'jump_fb',
        contextKey: 'ctx_1',
      },
    })
    expect(truncOneWayEval.decision.logisticsCycleInfeasible).toBeUndefined()
    expect(truncOneWayEval.decision.mode).toBe('return_to_service')
    expect(truncOneWayEval.decision.selectedAnchorId).toBe('anchor_k')

    // 3) P1-NEW-02: 10-layer x 5-parallel-edge unreachable graph (`5^10 = 9,765,625` naive action combinations)
    // Reverse-reachability pre-filter + parallel-edge risk dominance + expansion cap terminates instantaneously!
    const tenLayerParallelEdges: RouteEdgeEvidence[] = []
    for (let layer = 0; layer < 10; layer += 1) {
      for (let pIdx = 0; pIdx < 5; pIdx += 1) {
        tenLayerParallelEdges.push(makeDeterministicEdge({
          fromNode: `layer_${layer}`,
          toNode: `layer_${layer + 1}`,
          actionSignature: `par_${layer}_${pIdx}`,
          lossAmount: 1,
        }))
      }
    }
    const deepParallelUnreachableState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 15, capacity: 100, safetyReserve: 5 })],
      anchors: [
        makeRepeatableHealAnchor('anchor_isolated', 'node_unreachable_anchor', 'effect_verified', ['unit_alpha:vital_channel']),
      ],
      routeEdges: tenLayerParallelEdges,
    })
    const t0 = Date.now()
    const deepParallelEval = evaluateHomeostaticLogistics(deepParallelUnreachableState, {
      currentNode: 'layer_0',
      stepIndex: 3,
    })
    const elapsedMs = Date.now() - t0
    expect(elapsedMs).toBeLessThan(500)
    expect(deepParallelEval.decision.mode).toBe('conserve_and_seek_anchor')

    // 4) P1-09-A: `X = 10/100, reserve = 5, enterThresholdL = 0.05, exitThresholdH = 0.2`,
    // `F <-> B` (`loss 1` each -> `F -> B -> F` leaves `8 > 0` safe!), `F -> M -> K` (`loss 0`, dead-end `K`),
    // AND `B -> M` (`loss 10`, so `F -> B -> M -> K` is fatal `-1`).
    // Must STILL recommend `F -> B` (`go_fb`) while rejecting `F -> M` and `new_way_to_m`!
    const bypassFatalDropToTrapState = createHomeostaticLogisticsState({
      thresholds: { enterThresholdL: 0.05, exitThresholdH: 0.2 },
      channels: [makeVitalChannel({ current: 10, capacity: 100, safetyReserve: 5 })],
      anchors: [
        makeRepeatableHealAnchor('anchor_dead_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel']),
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'go_fb',
          lossAmount: 1,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_f',
          actionSignature: 'go_bf',
          lossAmount: 1,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_m',
          actionSignature: 'go_fm_trap',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_m',
          actionSignature: 'drop_bm_fatal_10',
          lossAmount: 10,
        }),
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_k',
          actionSignature: 'go_mk_trap',
          lossAmount: 0,
        }),
      ],
    })
    const bypassFatalDropEval = evaluateHomeostaticLogistics(bypassFatalDropToTrapState, {
      currentNode: 'node_f',
      stepIndex: 8,
      candidateUnexploredExits: [{ actionSignature: 'new_way_to_m', toNode: 'node_m' }],
    })
    expect(bypassFatalDropEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(bypassFatalDropEval.decision.recommendedExplorationEdge?.actionSignature).toBe('go_fb')
    expect(bypassFatalDropEval.decision.recommendedExplorationEdge?.toNode).toBe('node_b')

    // 5) P1-10-A: Call 1 (unreceipted, `executedConversionId: 'twin_1'`) -> Call 2 (`R1`, `twin_1` upgrades event in-place)
    // -> Call 3 (`R2`, `twin_1` records 2nd distinct transaction -> `usedCount = 2, successfulUses = 2`)!
    const upgradeThenSecondTxBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'party:token_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 10, upper: 10, capacity: 99, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['init'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_upgrade_tx',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop' },
          interactionKey: 'use_shop_upgrade',
          preconditions: [],
          conversions: [
            {
              conversionId: 'twin_1',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['shop-cat'],
        },
      ],
    })
    const beforeTx1 = upgradeThenSecondTxBase.channels
    const afterTx1State = observeAndDecayResourceChannels(upgradeThenSecondTxBase, {
      stepIndex: 12,
      observations: [
        { channelId: 'party:token_stock', value: 8 },
        { channelId: 'unit_alpha:vital_channel', value: 50 },
      ],
    })
    // Call 1: unreceipted attribution to `twin_1`
    const txStep1 = adjudicateServiceAnchorInteraction(afterTx1State, {
      anchorId: 'shop_upgrade_tx',
      stepIndex: 12,
      interactionDispatched: true,
      executedConversionId: 'twin_1',
      beforeChannels: beforeTx1,
      afterChannels: afterTx1State.channels,
      confoundingEvents: [],
    })
    expect(txStep1.anchor.successfulUses).toBe(1)
    expect(txStep1.anchor.conversions[0]!.usedCount).toBe(1)
    expect(txStep1.anchor.conversions[0]!.usageEvents?.[0]?.receiptId).toBeUndefined()

    // Call 2: late arrival of receipt `R1` for the SAME transaction
    const txStep2 = adjudicateServiceAnchorInteraction(txStep1.state, {
      anchorId: 'shop_upgrade_tx',
      stepIndex: 12,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R1',
        dispatchedActionKey: 'use_shop_upgrade',
        conversionId: 'twin_1',
      },
      beforeChannels: beforeTx1,
      afterChannels: afterTx1State.channels,
      confoundingEvents: [],
    })
    expect(txStep2.anchor.successfulUses).toBe(1)
    expect(txStep2.anchor.conversions[0]!.usedCount).toBe(1)
    expect(txStep2.anchor.conversions[0]!.usageEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 12, receiptId: 'R1' },
    ])

    // Call 3: distinct second purchase `R2` on the SAME step `12` (`8 -> 6`, `50 -> 80`)
    const afterTx2State = observeAndDecayResourceChannels(txStep2.state, {
      stepIndex: 12,
      observations: [
        { channelId: 'party:token_stock', value: 6 },
        { channelId: 'unit_alpha:vital_channel', value: 80 },
      ],
    })
    const txStep3 = adjudicateServiceAnchorInteraction(afterTx2State, {
      anchorId: 'shop_upgrade_tx',
      stepIndex: 12,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R2',
        dispatchedActionKey: 'use_shop_upgrade',
        conversionId: 'twin_1',
      },
      beforeChannels: afterTx1State.channels,
      afterChannels: afterTx2State.channels,
      confoundingEvents: [],
    })
    expect(txStep3.anchor.successfulUses).toBe(2)
    expect(txStep3.anchor.conversions[0]!.usedCount).toBe(2)
    expect(txStep3.anchor.conversions[0]!.usageEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 12, receiptId: 'R1' },
      { timelineEpoch: 0, stepIndex: 12, receiptId: 'R2' },
    ])

    // 6) P1-NEW-01: Same-step distinct receipt `R2 !== R1` MUST NOT bypass `maxUses = 1`!
    const singleCapShopBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'party:token_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 10, upper: 10, capacity: 99, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['init'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_max_one',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop_one' },
          interactionKey: 'buy_max_one',
          preconditions: [],
          conversions: [
            {
              conversionId: 'item_one',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['shop-one'],
        },
      ],
    })
    const postOneA = observeAndDecayResourceChannels(singleCapShopBase, {
      stepIndex: 14,
      observations: [
        { channelId: 'party:token_stock', value: 8 },
        { channelId: 'unit_alpha:vital_channel', value: 50 },
      ],
    })
    const adjOneR1 = adjudicateServiceAnchorInteraction(postOneA, {
      anchorId: 'shop_max_one',
      stepIndex: 14,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R1_ONE',
        dispatchedActionKey: 'buy_max_one',
        conversionId: 'item_one',
      },
      beforeChannels: singleCapShopBase.channels,
      afterChannels: postOneA.channels,
      confoundingEvents: [],
    })
    expect(adjOneR1.anchor.conversions[0]!.usedCount).toBe(1)
    expect(adjOneR1.anchor.successfulUses).toBe(1)

    const postOneB = observeAndDecayResourceChannels(adjOneR1.state, {
      stepIndex: 14,
      observations: [
        { channelId: 'party:token_stock', value: 6 },
        { channelId: 'unit_alpha:vital_channel', value: 80 },
      ],
    })
    const adjOneR2 = adjudicateServiceAnchorInteraction(postOneB, {
      anchorId: 'shop_max_one',
      stepIndex: 14,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R2_ONE_ILLEGAL',
        dispatchedActionKey: 'buy_max_one',
        conversionId: 'item_one',
      },
      beforeChannels: postOneA.channels,
      afterChannels: postOneB.channels,
      confoundingEvents: [],
    })
    expect(adjOneR2.anchor.conversions[0]!.usedCount).toBe(1)
    expect(adjOneR2.anchor.successfulUses).toBe(1)

    // 7) P1-10-C: Capture checkpoint snapshot at step `16` (after 2 same-step receipts `R16_1`, `R16_2`)
    // and restore with BOTH `checkpointId: 'cp_step_16'` AND `restoredStep: 15`!
    // Must atomically trim all 4 event logs and preserve `count === (baseline ?? 0) + events.length === 0`!
    const step16DoubleTxState = observeAndDecayResourceChannels(upgradeThenSecondTxBase, {
      stepIndex: 16,
      observations: [
        { channelId: 'party:token_stock', value: 8 },
        { channelId: 'unit_alpha:vital_channel', value: 50 },
      ],
    })
    const s16R1 = adjudicateServiceAnchorInteraction(step16DoubleTxState, {
      anchorId: 'shop_upgrade_tx',
      stepIndex: 16,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R16_1',
        dispatchedActionKey: 'use_shop_upgrade',
        conversionId: 'twin_1',
      },
      beforeChannels: upgradeThenSecondTxBase.channels,
      afterChannels: step16DoubleTxState.channels,
      confoundingEvents: [],
    })
    const step16SecondObs = observeAndDecayResourceChannels(s16R1.state, {
      stepIndex: 16,
      observations: [
        { channelId: 'party:token_stock', value: 6 },
        { channelId: 'unit_alpha:vital_channel', value: 80 },
      ],
    })
    const s16R2 = adjudicateServiceAnchorInteraction(step16SecondObs, {
      anchorId: 'shop_upgrade_tx',
      stepIndex: 16,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R16_2',
        dispatchedActionKey: 'use_shop_upgrade',
        conversionId: 'twin_1',
      },
      beforeChannels: step16DoubleTxState.channels,
      afterChannels: step16SecondObs.channels,
      confoundingEvents: [],
    })
    expect(s16R2.anchor.successfulUses).toBe(2)
    expect(s16R2.anchor.conversions[0]!.usedCount).toBe(2)

    const withCp16 = captureLogisticsCheckpoint(s16R2.state, {
      checkpointId: 'cp_step_16',
      stepIndex: 16,
    })
    const restoredTo15FromCp16 = reconcileLogisticsTimelineEpoch(withCp16, {
      timelineEpoch: 1,
      checkpointId: 'cp_step_16',
      restoredStep: 15,
    })
    const anchorAt15 = restoredTo15FromCp16.anchors.shop_upgrade_tx!
    expect(anchorAt15.successfulUses).toBe(0)
    expect(anchorAt15.baselineSuccessfulUses ?? 0).toBe(0)
    expect(anchorAt15.successfulUseEvents).toBeUndefined()
    expect(anchorAt15.successfulUses).toBe(
      (anchorAt15.baselineSuccessfulUses ?? 0) + (anchorAt15.successfulUseEvents?.length ?? 0),
    )
    expect(anchorAt15.processedReceiptEvents).toBeUndefined()
    expect(anchorAt15.lastDispatchedReceiptId).toBeUndefined()
    expect(anchorAt15.lastSuccessfulUseStep).toBeUndefined()
    expect(anchorAt15.verification).toBe('effect_verified')
    expect(anchorAt15.conversions[0]!.usedCount).toBe(0)
    expect(anchorAt15.conversions[0]!.baselineUsedCount).toBeUndefined()
    expect(anchorAt15.conversions[0]!.usageEvents).toBeUndefined()
  })

  it('r14-p2: classifies positive-balance sub-threshold non-serviceable anchor transit as margin shortfall rather than physical_joint_fatality across bookmark round-trip and one-way prep (P2-01)', () => {
    // Full capacity `100`, reserve `10`, entry `F -> S` loss `0`, sole exit `S -> W` loss `95`
    // -> final balance `5 > 0`, margin `(5 - 10) / 100 = -0.05` (sub-threshold, NOT physically fatal!).
    const unaffordableGoldStock: ResourceChannel = {
      channelId: 'party:gold_stock',
      ownerKey: 'party',
      role: 'stock',
      unitKey: 'gold',
      estimate: { lower: 10, upper: 10, capacity: 9999, confidence: 1 },
      refreshScope: 'persistent',
      depletionEffect: 'reduced_options',
      evidenceRefs: ['ev-gold'],
      lastObservedAt: 0,
    }
    const unserviceableShopAnchor: VerifiedServiceAnchor = {
      anchorId: 'shop_unaffordable_s',
      verification: 'interface_verified',
      availability: 'repeatable',
      scope: { sceneKey: 'node_s' },
      interactionKey: 'talk_shop_s',
      preconditions: [],
      conversions: [
        {
          conversionId: 'unaffordable_pack',
          consumes: [{ channelId: 'party:gold_stock', amount: 999 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
          requires: [],
          durationCost: 1,
          repeatability: 'repeatable',
        },
      ],
      successfulUses: 0,
      failedUses: 0,
      lastVerifiedAt: 0,
      evidenceRefs: ['ev-shop-s'],
    }

    // 1) Bookmark round-trip (`F -> S -> W -> F`)
    const bmSubThresholdShopBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 }),
        unaffordableGoldStock,
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_f', 'node_f', 'effect_verified', ['unit_alpha:vital_channel']),
        unserviceableShopAnchor,
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_s',
          actionSignature: 'enter_shop_s',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'exit_shop_sw',
          lossAmount: 95,
        }),
        makeDeterministicEdge({
          fromNode: 'node_w',
          toNode: 'node_f',
          actionSignature: 'ret_wf',
          lossAmount: 0,
        }),
      ],
    })
    const bmSubThresholdShopState = {
      ...bmSubThresholdShopBase,
      mode: 'service_interaction' as const,
      activeBookmark: {
        bookmarkId: 'bm-shop-subthresh',
        campaignId: 'camp-r14-p2',
        timelineEpoch: 0,
        parentGoalId: 'goal-r14-p2',
        suspendedObjectiveId: 'obj-r14-p2',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        originAnchorIds: ['anchor_f'],
        originAnchorNodeIds: ['node_f'],
        resumePredicates: [{ kind: 'scene_matches' as const, prefixOrExact: 'node_f' }],
        remainingActiveBudget: 8,
        progressEvidenceRefs: [],
        suspendedAtStep: 2,
        reason: 'Suspended at node_f.',
      },
    }
    const bmShopEval = evaluateHomeostaticLogistics(bmSubThresholdShopState, {
      currentNode: 'node_f',
      stepIndex: 5,
      nextFrontierPush: {
        optionId: 'push-fs',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'enter_shop_s',
      },
    })
    expect(bmShopEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(bmShopEval.decision.reason).toContain('remains below exitThresholdH')
    expect(bmShopEval.decision.reason).not.toContain('violates physical joint survival safety')

    // 2) One-way prep (`F -> S -> W` with no return from `W`)
    const oneWaySubThresholdShopState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 }),
        unaffordableGoldStock,
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_f', 'node_f', 'effect_verified', ['unit_alpha:vital_channel']),
        unserviceableShopAnchor,
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_s',
          actionSignature: 'enter_shop_s',
          lossAmount: 0,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'exit_shop_sw',
          lossAmount: 95,
          reverseReachability: 'blocked',
        }),
      ],
    })
    const oneWayShopEval = evaluateHomeostaticLogistics(oneWaySubThresholdShopState, {
      currentNode: 'node_f',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-fs-oneway',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'enter_shop_s',
      },
    })
    expect(oneWayShopEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(oneWayShopEval.decision.reason).toContain('fails oneWayEntryThreshold')
    expect(oneWayShopEval.decision.reason).not.toContain('violates physical joint survival safety')
  })

  it('r14-i2: preserves unexploredDestination across direct { ...recommendedExplorationEdge } write-back and maintains bidirectional sigma-isomorphism even when a real node collides with JSON.stringify([fromNode, actionSignature]) (I2-NEW-01)', () => {
    const collisionNodeName = JSON.stringify(['node_f', 'act_probe'])
    const sigmaFwd = new Map<string, string>([
      ['node_f', 'node_g'],
      ['node_g', 'node_f'],
      ['act_probe', 'act_alt'],
      ['act_alt', 'act_probe'],
      [collisionNodeName, 'regular_trap_node'],
      ['regular_trap_node', collisionNodeName],
      ['node_real_dest', 'node_real_dest_sigma'],
      ['node_real_dest_sigma', 'node_real_dest'],
      ['ctx_a', 'default'],
      ['default', 'ctx_a'],
    ])
    const sigmaInv = new Map<string, string>()
    for (const [k, v] of sigmaFwd.entries())
      sigmaInv.set(v, k)
    const mapAtom = (id: string, m: ReadonlyMap<string, string>): string => m.get(id) ?? id
    const mapStep = (step: LogisticsRouteStep, m: ReadonlyMap<string, string>): LogisticsRouteStep => {
      const mf = mapAtom(step.fromNode, m)
      const ma = mapAtom(step.actionSignature, m)
      return {
        ...step,
        fromNode: mf,
        toNode: step.unexploredDestination ? JSON.stringify([mf, ma]) : mapAtom(step.toNode, m),
        actionSignature: ma,
        contextKey: step.implicitContextKey ? step.contextKey : mapAtom(step.contextKey, m),
      }
    }

    const runCollisionLifecycle = (fn: (id: string) => string) => {
      // Real trap node named `fn(collisionNodeName)` has a fatal outgoing edge (`loss 90`),
      // which in the unmapped world collides literally with `JSON.stringify(['node_f', 'act_probe'])`!
      let st = createHomeostaticLogisticsState({
        channels: [makeVitalChannel({ current: 15, capacity: 100, safetyReserve: 5 })],
        anchors: [
          makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel']),
        ],
        routeEdges: [
          makeDeterministicEdge({
            fromNode: fn(collisionNodeName),
            toNode: 'node_k',
            actionSignature: 'trap_to_k',
            contextKey: fn('ctx_a'),
            lossAmount: 90,
          }),
          makeDeterministicEdge({
            fromNode: 'node_k',
            toNode: fn('node_f'),
            actionSignature: 'ret_kf',
            contextKey: fn('ctx_a'),
            lossAmount: 0,
          }),
        ],
      })

      // Phase 1: Recommend unknown-destination exploration exit `fn('act_probe')`
      const eval1 = evaluateHomeostaticLogistics(st, {
        currentNode: fn('node_f'),
        stepIndex: 4,
        candidateUnexploredExits: [{ actionSignature: fn('act_probe') }],
      })
      const rec1 = eval1.decision.recommendedExplorationEdge!
      expect(rec1.unexploredDestination).toBe(true)

      // Phase 2: Direct spread write-back BEFORE destination is known (`unexploredDestination: true` preserved!)
      // MUST NOT register a synthetic edge to `JSON.stringify([fn('node_f'), fn('act_probe')])` in `routeEdges`!
      st = recordRouteEdgeTraversal(eval1.state, {
        ...rec1,
        durationCost: 1,
        resourceLosses: [],
      })
      st = markReverseReachabilityBlocked(st, rec1)
      expect(Object.keys(st.routeEdges)).toHaveLength(2)

      const eval2 = evaluateHomeostaticLogistics(st, {
        currentNode: fn('node_f'),
        stepIndex: 5,
        candidateUnexploredExits: [{ actionSignature: fn('act_probe') }],
      })

      // Phase 3: Actual destination `fn('node_real_dest')` confirmed -> write real 4-tuple edge & re-plan!
      st = recordRouteEdgeTraversal(eval2.state, {
        fromNode: rec1.fromNode,
        actionSignature: rec1.actionSignature,
        toNode: fn('node_real_dest'),
        ...(rec1.implicitContextKey ? { implicitContextKey: true } : { contextKey: rec1.contextKey }),
        durationCost: 1,
        resourceLosses: [{ channelId: 'unit_alpha:vital_channel', amount: 1 }],
      })
      expect(Object.keys(st.routeEdges)).toHaveLength(3)

      const eval3 = evaluateHomeostaticLogistics(st, {
        currentNode: fn('node_f'),
        stepIndex: 6,
      })

      const eval4 = evaluateHomeostaticLogistics(
        {
          ...st,
          mode: 'normal',
          activeBookmark: undefined,
        },
        {
          currentNode: fn('node_f'),
          stepIndex: 7,
        },
      )

      return { eval1, eval2, eval3, eval4 }
    }

    const orig = runCollisionLifecycle(s => s)
    const perm = runCollisionLifecycle(s => mapAtom(s, sigmaFwd))

    expect(orig.eval3.decision.mode).toBe(perm.eval3.decision.mode)
    expect(orig.eval3.decision.logisticsCycleInfeasible).toBe(perm.eval3.decision.logisticsCycleInfeasible)
    expect(orig.eval3.decision.recommendedExplorationEdge).toBeUndefined()
    expect(perm.eval3.decision.recommendedExplorationEdge).toBeUndefined()

    for (const phase of ['eval1', 'eval2', 'eval4'] as const) {
      const dOrig = orig[phase].decision
      const dPerm = perm[phase].decision
      expect(dOrig.mode).toBe(dPerm.mode)
      expect(dOrig.safetyMargin).toBe(dPerm.safetyMargin)
      expect(dOrig.recommendedExplorationEdge).toBeDefined()
      expect(mapStep(dOrig.recommendedExplorationEdge!, sigmaFwd)).toEqual(dPerm.recommendedExplorationEdge)
      expect(mapStep(dPerm.recommendedExplorationEdge!, sigmaInv)).toEqual(dOrig.recommendedExplorationEdge)
    }
  })

  it('r15-p0: preserves full-round-trip currentRt exclusions against F->A frontier shortcuts (P0-02-A), enforces cross-context physical exit veto before unmeasured context early return (P0-02-B), and checks real irreversible 2-step survival even when standing on a repeatable anchor at full capacity (NEW P0-01)', () => {
    // 1) P0-02-A: `A -> F @ctx_old (0)`, `A -> S (X -40) -> F (0)`, `F -> B (X -60) -> A (0)`, PLUS `F -> A (0)`!
    // `X = 100/100 (reserve 5)`, `Y = 60/100 (reserve 5)`, bookmark frontier `F` triggered by `X`, live `A -> F @ctx_new` unmeasured.
    // `A -> S -> F -> B -> A` kills `X` (`100 - 40 - 60 = 0`), while `A -> S -> F -> A` cuts through frontier `F`.
    // Bypass filtering MUST NEVER cancel `currentRt.excludedFirstStepKeys` (`A -> S` MUST NOT be recommended)!
    const frontierShortcutRtBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 100, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 60, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', ['unit_x:vital']),
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_f',
          actionSignature: 'act_af',
          contextKey: 'ctx_old',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'act_as_40',
          contextKey: 'ctx_old',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 40 }], [{ channelId: 'unit_x:vital', amount: 40 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as40'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_f',
          actionSignature: 'act_sf_0',
          contextKey: 'ctx_old',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'act_fb_60',
          contextKey: 'ctx_old',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 60 }], [{ channelId: 'unit_x:vital', amount: 60 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-fb60'],
        },
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_a',
          actionSignature: 'act_ba_0',
          contextKey: 'ctx_old',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_a',
          actionSignature: 'act_fa_shortcut',
          contextKey: 'ctx_old',
          lossAmount: 0,
        }),
      ],
    })
    const frontierShortcutBmState = {
      ...frontierShortcutRtBase,
      mode: 'service_interaction' as const,
      activeBookmark: {
        bookmarkId: 'bm-r15-shortcut',
        campaignId: 'camp-r15',
        timelineEpoch: 0,
        parentGoalId: 'goal-r15',
        suspendedObjectiveId: 'obj-r15',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_x:vital'],
        originAnchorIds: ['anchor_a'],
        originAnchorNodeIds: ['node_a'],
        resumePredicates: [{ kind: 'scene_matches' as const, prefixOrExact: 'node_f' }],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 3,
        reason: 'Suspended at node_f.',
      },
    }
    const shortcutRtEval = evaluateHomeostaticLogistics(frontierShortcutBmState, {
      currentNode: 'node_a',
      stepIndex: 9,
      nextFrontierPush: {
        optionId: 'push-fb-60',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'act_fb_60',
        contextKey: 'ctx_old',
      },
      proposedAdvance: {
        optionId: 'live-af-new',
        fromNode: 'node_a',
        toNode: 'node_f',
        actionSignature: 'act_af',
        contextKey: 'ctx_new',
      },
    })
    expect(shortcutRtEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(shortcutRtEval.decision.preemptActiveObjective).toBe(true)
    expect(shortcutRtEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 2) P0-02-B: `A -> S` (`enter_1` loss 10, `enter_2` loss 10, `blocked`),
    // `S -> W` (`forward @ctx_old` loss 55) PLUS `S -> W` (`forward @ctx_new` unmeasured, arrived!).
    // Cross-context physical envelope proves `(S, forward, W)` lethal (`60 - 10 - 55 = -5`) -> `enter_2` MUST be rejected!
    const crossContextForwardUnmeasuredState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 60, capacity: 100, safetyReserve: 10 })],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_1',
          contextKey: 'ctx_base',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_2',
          contextKey: 'ctx_base',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'forward',
          contextKey: 'ctx_old',
          lossAmount: 55,
          reverseReachability: 'blocked',
        }),
        {
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'forward',
          contextKey: 'ctx_new',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: ['clean'],
          reverseReachability: 'blocked',
          prerequisites: [],
          evidenceRefs: ['ev-fwd-new-unmeasured'],
        },
      ],
    })
    const crossCtxForwardEval = evaluateHomeostaticLogistics(crossContextForwardUnmeasuredState, {
      currentNode: 'node_a',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-enter-1',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'enter_1',
        contextKey: 'ctx_base',
      },
    })
    expect(crossCtxForwardEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(crossCtxForwardEval.decision.preemptActiveObjective).toBe(true)
    expect(crossCtxForwardEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 3) NEW P0-01: Origin `A` HAS a verified repeatable service anchor (`X = 100/100, reserve = 10`),
    // `A -> S` loses `10` (irreversible `blocked`, 1-step margin `0.80 >= 0.20`), sole forward exit `S -> W` loses `95`
    // (`100 - 10 - 95 = -5 <= 0` lethal!). Must NEVER approve `mode: 'normal'`!
    const anchoredOriginLethalIrreversibleState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [
        makeRepeatableHealAnchor('anchor_origin_a', 'node_a', 'effect_verified', ['unit_alpha:vital_channel']),
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'jump_as_10',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'march_sw_95',
          lossAmount: 95,
          reverseReachability: 'blocked',
        }),
      ],
    })
    const anchoredLethalEval = evaluateHomeostaticLogistics(anchoredOriginLethalIrreversibleState, {
      currentNode: 'node_a',
      stepIndex: 7,
      proposedAdvance: {
        optionId: 'prop-jump-as',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'jump_as_10',
      },
    })
    expect(anchoredLethalEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(anchoredLethalEval.decision.preemptActiveObjective).toBe(true)
    expect(anchoredLethalEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(anchoredLethalEval.decision.recommendedExplorationEdge).toBeUndefined()
  })

  it('r15-p1: builds physicalSafetyAnchorsByNode without unobserved-only anchors (P1-07-A), preserves searchTruncated on reachable_evaluated (P1-07-B), preserves F<->B bypass without F->M (P1-09-A), inherits R1 on reverse-order attribution (P1-10-A), blocks simultaneous catalog R1 + receipt R2 maxUses overflow (P1-NEW-01), reconstructs legacy multi-receipts & preserves single_use consumedAtStep (P1-10-C), and prioritizes undecided forward exits over sub-threshold permanent infeasibility (NEW P1-01)', () => {
    // 1) P1-07-A: `X = 30/100 (reserve 5)`, `Y` unobserved, `K` covers `X` ONLY, `T` covers unobserved `Y` ONLY!
    // `A -> S (-15) -> K (-15) -> A (0)` AND `S -> T (0) -> K (-15)` -> BOTH paths to `K` kill `X` (`30 - 15 - 15 = 0`).
    // `T` MUST NOT enter `physicalSafetyAnchorsByNode` to stop `A -> S -> T` early (`A -> S` MUST be excluded)!
    const mixedXAndUnobservedYAnchorsState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 30, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: undefined, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k_x', 'node_k', 'effect_verified', ['unit_x:vital']),
        makeRepeatableHealAnchor('anchor_t_y', 'node_t', 'effect_verified', ['unit_y:vital']),
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'go_as_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as'],
        },
        {
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 'go_sk_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sk'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_t',
          actionSignature: 'go_st_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_t',
          toNode: 'node_k',
          actionSignature: 'go_tk_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-tk'],
        },
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'go_ka_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ],
    })
    const mixedAnchorsEval = evaluateHomeostaticLogistics(mixedXAndUnobservedYAnchorsState, {
      currentNode: 'node_a',
      stepIndex: 5,
    })
    expect(mixedAnchorsEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(mixedAnchorsEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 2) P1-07-B: Standing at full-capacity anchor `K` (`X = Y = 100/100, reserve = 5`), bookmark frontier `F`.
    // `S -> I1..4 -> M -> F` each lose `X: 20` (`F -> B` loses `X: 70`, `B -> K` loses `0` -> margin `0.05 < H = 0.15` reachable_evaluated!),
    // while `S -> I5 -> M -> F` loses `Y: 40` (margin `0.25 >= H = 0.15` truncated at `M`!).
    // `searchTruncated: true` on `reachable_evaluated` MUST block permanent `logisticsCycleInfeasible: true`!
    const subThresholdI1To5Edges = [
      ...[1, 2, 3, 4].flatMap(idx => [
        {
          fromNode: 'node_s',
          toNode: `node_i${idx}`,
          actionSignature: `go_s_i${idx}`,
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 20 }], [{ channelId: 'unit_x:vital', amount: 20 }]],
          outcomeSamples: ['encounter' as const, 'encounter' as const],
          reverseReachability: 'unknown' as const,
          prerequisites: [],
          evidenceRefs: [`ev-si20-${idx}`],
        },
        makeDeterministicEdge({
          fromNode: `node_i${idx}`,
          toNode: 'node_m',
          actionSignature: `go_i${idx}_m`,
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ]),
      {
        fromNode: 'node_s',
        toNode: 'node_i5',
        actionSignature: 'go_s_i5',
        contextKey: 'ctx_1',
        traversalCount: 2,
        successfulArrivalCount: 2,
        durationSamples: [1, 1],
        resourceLossSamples: [[{ channelId: 'unit_y:vital', amount: 40 }], [{ channelId: 'unit_y:vital', amount: 40 }]],
        outcomeSamples: ['encounter' as const, 'encounter' as const],
        reverseReachability: 'unknown' as const,
        prerequisites: [],
        evidenceRefs: ['ev-si40-5'],
      },
      makeDeterministicEdge({
        fromNode: 'node_i5',
        toNode: 'node_m',
        actionSignature: 'go_i5_m',
        contextKey: 'ctx_1',
        lossAmount: 0,
      }),
    ]
    const subThresholdTruncBmBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 100, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 100, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_x:vital', 'unit_y:vital']),
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_s',
          actionSignature: 'out_ks',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        ...subThresholdI1To5Edges,
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_f',
          actionSignature: 'out_mf',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'push_fb_70',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 70 }], [{ channelId: 'unit_x:vital', amount: 70 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-fb70'],
        },
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_k',
          actionSignature: 'ret_bk_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ],
    })
    const subThresholdTruncBmState = {
      ...subThresholdTruncBmBase,
      mode: 'service_interaction' as const,
      activeBookmark: {
        bookmarkId: 'bm-r15-subthresh-trunc',
        campaignId: 'camp-r15',
        timelineEpoch: 0,
        parentGoalId: 'goal-r15',
        suspendedObjectiveId: 'obj-r15',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_x:vital'],
        originAnchorIds: ['anchor_k'],
        originAnchorNodeIds: ['node_k'],
        resumePredicates: [{ kind: 'scene_matches' as const, prefixOrExact: 'node_f' }],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 3,
        reason: 'Suspended at node_f.',
      },
    }
    const subThreshTruncEval = evaluateHomeostaticLogistics(subThresholdTruncBmState, {
      currentNode: 'node_k',
      stepIndex: 8,
      nextFrontierPush: {
        optionId: 'push-fb-70',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'push_fb_70',
        contextKey: 'ctx_1',
      },
    })
    expect(subThreshTruncEval.decision.logisticsCycleInfeasible).toBeUndefined()

    // 3) P1-09-A: Remove `F -> M` so `F --1--> B --10--> M --0--> K` and `B --1--> F` (`X = 10/100, reserve = 5`).
    // `defaultAdvance` is `F -> B`, whose simple-path continuation to `K` (`B -> M -> K`) is all-fatal (`-1`),
    // while `F -> B -> F` leaves `8 > 0`! Terminal preemption branch MUST preserve `F -> B`!
    const soleBypassWithFatalDropState = createHomeostaticLogisticsState({
      thresholds: { enterThresholdL: 0.05, exitThresholdH: 0.2 },
      channels: [makeVitalChannel({ current: 10, capacity: 100, safetyReserve: 5 })],
      anchors: [
        makeRepeatableHealAnchor('anchor_dead_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel']),
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'go_fb',
          lossAmount: 1,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_f',
          actionSignature: 'go_bf',
          lossAmount: 1,
          reverseReachability: 'verified',
        }),
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_m',
          actionSignature: 'drop_bm_10',
          lossAmount: 10,
        }),
        makeDeterministicEdge({
          fromNode: 'node_m',
          toNode: 'node_k',
          actionSignature: 'go_mk_0',
          lossAmount: 0,
        }),
      ],
    })
    const soleBypassEval = evaluateHomeostaticLogistics(soleBypassWithFatalDropState, {
      currentNode: 'node_f',
      stepIndex: 8,
    })
    expect(soleBypassEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(soleBypassEval.decision.recommendedExplorationEdge?.actionSignature).toBe('go_fb')
    expect(soleBypassEval.decision.recommendedExplorationEdge?.toNode).toBe('node_b')

    // 4) P1-10-A: Reverse-order attribution (`Call 1: R1 ambiguous twin_1/twin_2 -> Call 2: unreceipted explicit twin_1 -> Call 3: R2 explicit twin_1`)
    // Call 2 MUST inherit `receiptId: 'R1'` onto `twin_1.usageEvents` & `processedReceiptEvents` so Call 3 appends `R2` (`usedCount = 2, successfulUses = 2`)!
    const reverseOrderTwinShop = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'party:token_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 10, upper: 10, capacity: 99, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['init'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_reverse_twins',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop_rev' },
          interactionKey: 'buy_rev_twin',
          preconditions: [],
          conversions: [
            {
              conversionId: 'twin_1',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
            {
              conversionId: 'twin_2',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['rev-cat'],
        },
      ],
    })
    const revPost1 = observeAndDecayResourceChannels(reverseOrderTwinShop, {
      stepIndex: 12,
      observations: [
        { channelId: 'party:token_stock', value: 8 },
        { channelId: 'unit_alpha:vital_channel', value: 50 },
      ],
    })
    const revCall1 = adjudicateServiceAnchorInteraction(revPost1, {
      anchorId: 'shop_reverse_twins',
      stepIndex: 12,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R1',
        dispatchedActionKey: 'buy_rev_twin',
      },
      beforeChannels: reverseOrderTwinShop.channels,
      afterChannels: revPost1.channels,
      confoundingEvents: [],
    })
    expect(revCall1.anchor.successfulUses).toBe(1)
    expect(revCall1.anchor.conversions[0]!.usedCount).toBe(0)

    const revCall2 = adjudicateServiceAnchorInteraction(revCall1.state, {
      anchorId: 'shop_reverse_twins',
      stepIndex: 12,
      interactionDispatched: true,
      executedConversionId: 'twin_1',
      beforeChannels: reverseOrderTwinShop.channels,
      afterChannels: revPost1.channels,
      confoundingEvents: [],
    })
    expect(revCall2.anchor.successfulUses).toBe(1)
    expect(revCall2.anchor.conversions[0]!.usedCount).toBe(1)
    expect(revCall2.anchor.conversions[0]!.usageEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 12, receiptId: 'R1' },
    ])
    expect(revCall2.anchor.processedReceiptEvents?.[0]?.attributedConversionId).toBe('twin_1')

    const revPost2 = observeAndDecayResourceChannels(revCall2.state, {
      stepIndex: 12,
      observations: [
        { channelId: 'party:token_stock', value: 6 },
        { channelId: 'unit_alpha:vital_channel', value: 80 },
      ],
    })
    const revCall3 = adjudicateServiceAnchorInteraction(revPost2, {
      anchorId: 'shop_reverse_twins',
      stepIndex: 12,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R2',
        dispatchedActionKey: 'buy_rev_twin',
        conversionId: 'twin_1',
      },
      beforeChannels: revPost1.channels,
      afterChannels: revPost2.channels,
      confoundingEvents: [],
    })
    expect(revCall3.anchor.successfulUses).toBe(2)
    expect(revCall3.anchor.conversions[0]!.usedCount).toBe(2)
    expect(revCall3.anchor.conversions[0]!.usageEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 12, receiptId: 'R1' },
      { timelineEpoch: 0, stepIndex: 12, receiptId: 'R2' },
    ])

    // 5) P1-NEW-01: Simultaneous `observedConversions` carrying `R1` (`usedCount: 1`) + `dispatchReceipt` carrying `R2`
    // on `maxUses = 1` (`prev.usedCount = 0`) MUST NOT produce `usedCount = 2`!
    const simMaxOneBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'party:token_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 10, upper: 10, capacity: 99, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['init'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_sim_one',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_sim_one' },
          interactionKey: 'buy_sim_one',
          preconditions: [],
          conversions: [
            {
              conversionId: 'item_sim_one',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['sim-one'],
        },
      ],
    })
    const simAfter = observeAndDecayResourceChannels(simMaxOneBase, {
      stepIndex: 14,
      observations: [
        { channelId: 'party:token_stock', value: 8 },
        { channelId: 'unit_alpha:vital_channel', value: 50 },
      ],
    })
    const simResult = adjudicateServiceAnchorInteraction(simAfter, {
      anchorId: 'shop_sim_one',
      stepIndex: 14,
      interactionDispatched: true,
      observedConversions: [
        {
          conversionId: 'item_sim_one',
          consumes: [{ channelId: 'party:token_stock', amount: 2 }],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 1,
          usedCount: 1,
          usageEvents: [{ timelineEpoch: 0, stepIndex: 14, receiptId: 'R1' }],
        },
      ],
      dispatchReceipt: {
        receiptId: 'R2',
        dispatchedActionKey: 'buy_sim_one',
        conversionId: 'item_sim_one',
      },
      beforeChannels: simMaxOneBase.channels,
      afterChannels: simAfter.channels,
      confoundingEvents: [],
    })
    expect(simResult.anchor.conversions[0]!.usedCount).toBe(1)
    expect(simResult.anchor.successfulUses).toBe(0)

    // 6) P1-10-C (a) & (b):
    // (a) Legacy multi-receipt snapshot lacking `successfulUseEvents` (`successfulUses: 2, lastSuccessfulUseStep: 16`,
    // `processedReceiptEvents: [R16_1, R16_2]`) restored at `restoredStep: 15` rolls back `2 -> 0` (zero phantom baseline 1)!
    const legacyMultiReceiptState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 80, capacity: 100, safetyReserve: 5 })],
      anchors: [
        makeRepeatableHealAnchor('anchor_legacy_multi', 'node_lm', 'effect_verified', ['unit_alpha:vital_channel']),
      ],
    })
    const legacySnapshot: LogisticsWorldlineSnapshot = {
      checkpointId: 'cp_legacy_16',
      timelineEpoch: 0,
      savedAtStep: 16,
      mode: 'normal',
      channels: legacyMultiReceiptState.channels,
      fieldConversions: createNullProtoRecord(),
      anchorUsage: {
        anchor_legacy_multi: {
          verification: 'effect_verified',
          successfulUses: 2,
          failedUses: 0,
          lastSuccessfulUseEpoch: 0,
          lastSuccessfulUseStep: 16,
          lastDispatchedReceiptId: 'R16_2',
          processedReceiptEvents: [
            { receiptId: 'R16_1', timelineEpoch: 0, stepIndex: 16, outcome: 'succeeded' },
            { receiptId: 'R16_2', timelineEpoch: 0, stepIndex: 16, outcome: 'succeeded' },
          ],
          conversionUsedCounts: createNullProtoRecord(),
        },
      },
      capabilityVersion: 'cap-v0',
      routeConditionVersion: 'cond-v0',
      frontierProgressVersion: 0,
      cycleHistory: createNullProtoRecord(),
    }
    const restoredLegacy15 = reconcileLogisticsTimelineEpoch(legacyMultiReceiptState, {
      timelineEpoch: 1,
      snapshot: legacySnapshot,
      restoredStep: 15,
    })
    expect(restoredLegacy15.anchors.anchor_legacy_multi!.successfulUses).toBe(0)
    expect(restoredLegacy15.anchors.anchor_legacy_multi!.baselineSuccessfulUses ?? 0).toBe(0)
    expect(restoredLegacy15.anchors.anchor_legacy_multi!.lastDispatchedReceiptId).toBeUndefined()

    // (b) `single_use` anchor consumed at step `14`, then failed interaction at step `16`, snapshot at `16`,
    // restored with `restoredStep: 15` -> `consumedAtStep` STAYS `14` and `verification` STAYS `'exhausted'`!
    const singleUseBase = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 30, capacity: 100, safetyReserve: 5 })],
      anchors: [
        {
          anchorId: 'shrine_once',
          verification: 'candidate',
          availability: 'single_use',
          scope: { sceneKey: 'node_shrine' },
          interactionKey: 'use_shrine',
          preconditions: [],
          conversions: [],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['ev-shrine'],
        },
      ],
    })
    const shrineHealedAt14 = observeAndDecayResourceChannels(singleUseBase, {
      stepIndex: 14,
      observations: [{ channelId: 'unit_alpha:vital_channel', value: 90 }],
    })
    const shrineUsed14 = adjudicateServiceAnchorInteraction(shrineHealedAt14, {
      anchorId: 'shrine_once',
      stepIndex: 14,
      interactionDispatched: true,
      beforeChannels: singleUseBase.channels,
      afterChannels: shrineHealedAt14.channels,
      confoundingEvents: [],
    })
    expect(shrineUsed14.anchor.verification).toBe('exhausted')
    expect(shrineUsed14.anchor.consumedAtStep).toBe(14)

    const shrineDamagedAt16 = observeAndDecayResourceChannels(shrineUsed14.state, {
      stepIndex: 16,
      observations: [{ channelId: 'unit_alpha:vital_channel', value: 40 }],
    })
    const shrineFailed16 = adjudicateServiceAnchorInteraction(shrineDamagedAt16, {
      anchorId: 'shrine_once',
      stepIndex: 16,
      interactionDispatched: true,
      beforeChannels: shrineDamagedAt16.channels,
      afterChannels: shrineDamagedAt16.channels,
      confoundingEvents: [],
    })
    expect(shrineFailed16.anchor.consumedAtStep).toBe(14)

    const shrineSnap16 = captureLogisticsCheckpoint(shrineFailed16.state, {
      checkpointId: 'cp_shrine_16',
      stepIndex: 16,
    })
    const shrineRestored15 = reconcileLogisticsTimelineEpoch(shrineSnap16, {
      timelineEpoch: 1,
      checkpointId: 'cp_shrine_16',
      restoredStep: 15,
    })
    expect(shrineRestored15.anchors.shrine_once!.verification).toBe('exhausted')
    expect(shrineRestored15.anchors.shrine_once!.successfulUses).toBe(1)
    expect(shrineRestored15.anchors.shrine_once!.failedUses).toBe(0)
    expect(shrineRestored15.anchors.shrine_once!.consumedAtStep).toBe(14)

    // 7) NEW P1-01: Non-serviceable shop `S` has measured sub-threshold exit `S -> W` (`loss 95`, margin `-0.05`)
    // PLUS arrived unmeasured exit `S -> V` (`durationSamples: [1], resourceLossSamples: []`).
    // Undecided `S -> V` MUST take precedence over `margin_below_threshold` (`logisticsCycleInfeasible !== true`)!
    const mixedShopExitsState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'party:gold_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'gold',
          estimate: { lower: 5, upper: 5, capacity: 999, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-gold'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_f', 'node_f', 'effect_verified', ['unit_alpha:vital_channel']),
        {
          anchorId: 'shop_mixed_s',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_s' },
          interactionKey: 'talk_shop_mixed',
          preconditions: [],
          conversions: [
            {
              conversionId: 'pricey_pack',
              consumes: [{ channelId: 'party:gold_stock', amount: 500 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['ev-shop-mixed'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_s',
          actionSignature: 'enter_shop_s',
          lossAmount: 0,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'exit_shop_sw_95',
          lossAmount: 95,
          reverseReachability: 'blocked',
        }),
        {
          fromNode: 'node_s',
          toNode: 'node_v',
          actionSignature: 'exit_shop_sv_unmeasured',
          contextKey: 'region_default',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: ['clean'],
          reverseReachability: 'blocked',
          prerequisites: [],
          evidenceRefs: ['ev-sv-unmeasured'],
        },
      ],
    })
    const mixedShopEval = evaluateHomeostaticLogistics(mixedShopExitsState, {
      currentNode: 'node_f',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-enter-mixed-s',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'enter_shop_s',
      },
    })
    expect(mixedShopEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(mixedShopEval.decision.logisticsCycleInfeasible).toBeUndefined()
  })

  it('r15-p2: ensures local sub-threshold shop transit never overrides full-route round-trip fatality when W->F completes depletion (100 - 95 - 5 = 0, P2-01)', () => {
    const fullRouteFatalShopBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'party:gold_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'gold',
          estimate: { lower: 5, upper: 5, capacity: 999, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-gold'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_f', 'node_f', 'effect_verified', ['unit_alpha:vital_channel']),
        {
          anchorId: 'shop_unaffordable_s',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_s' },
          interactionKey: 'talk_shop_s',
          preconditions: [],
          conversions: [
            {
              conversionId: 'unaffordable_pack',
              consumes: [{ channelId: 'party:gold_stock', amount: 999 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['ev-shop-s'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_s',
          actionSignature: 'enter_shop_s',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'exit_shop_sw_95',
          lossAmount: 95,
        }),
        makeDeterministicEdge({
          fromNode: 'node_w',
          toNode: 'node_f',
          actionSignature: 'ret_wf_5',
          lossAmount: 5,
        }),
      ],
    })
    const fullRouteFatalShopState = {
      ...fullRouteFatalShopBase,
      mode: 'service_interaction' as const,
      activeBookmark: {
        bookmarkId: 'bm-r15-p2-fatal',
        campaignId: 'camp-r15-p2',
        timelineEpoch: 0,
        parentGoalId: 'goal-r15-p2',
        suspendedObjectiveId: 'obj-r15-p2',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_alpha:vital_channel'],
        originAnchorIds: ['anchor_f'],
        originAnchorNodeIds: ['node_f'],
        resumePredicates: [{ kind: 'scene_matches' as const, prefixOrExact: 'node_f' }],
        remainingActiveBudget: 8,
        progressEvidenceRefs: [],
        suspendedAtStep: 2,
        reason: 'Suspended at node_f.',
      },
    }
    const fullFatalEval = evaluateHomeostaticLogistics(fullRouteFatalShopState, {
      currentNode: 'node_f',
      stepIndex: 5,
      nextFrontierPush: {
        optionId: 'push-fs',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'enter_shop_s',
      },
    })
    expect(fullFatalEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(fullFatalEval.decision.reason).toContain('violates physical joint survival safety')
    expect(fullFatalEval.decision.reason).not.toContain('remains below exitThresholdH')
  })

  it('r16-p0: computes active-bookmark physical round-trip exclusions before missing-channel early return (P0-02-A), enforces cross-context physical envelope for known-destination unmeasured entries (P0-02-B), and never lets unverified candidate anchors exempt lethal irreversible crossings (NEW P0-01)', () => {
    // 1) P0-02-A: `X = 100/100 (reserve 5)`, `Y = unobserved`, `A` covers `X` (repeatable),
    // `A -> S (-40) -> F (0) -> B (-60) -> A (0)` plus `F -> A (0)`, NO direct `A -> F`,
    // activeBookmark at `F`, explicit `nextFrontierPush: F -> B`.
    // Missing `Y` MUST keep `safetyMargin: 'unknown'` while STILL excluding proven-fatal `A -> S`!
    const missingYBookmarkBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 100, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: undefined, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', ['unit_x:vital']),
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'act_as_40',
          contextKey: 'ctx_old',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 40 }], [{ channelId: 'unit_x:vital', amount: 40 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-r16-as40'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_f',
          actionSignature: 'act_sf_0',
          contextKey: 'ctx_old',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'act_fb_60',
          contextKey: 'ctx_old',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 60 }], [{ channelId: 'unit_x:vital', amount: 60 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-r16-fb60'],
        },
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_a',
          actionSignature: 'act_ba_0',
          contextKey: 'ctx_old',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_a',
          actionSignature: 'act_fa_shortcut',
          contextKey: 'ctx_old',
          lossAmount: 0,
        }),
      ],
    })
    const missingYBookmarkState = {
      ...missingYBookmarkBase,
      mode: 'service_interaction' as const,
      activeBookmark: {
        bookmarkId: 'bm-r16-missing-y',
        campaignId: 'camp-r16',
        timelineEpoch: 0,
        parentGoalId: 'goal-r16',
        suspendedObjectiveId: 'obj-r16',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_x:vital'],
        originAnchorIds: ['anchor_a'],
        originAnchorNodeIds: ['node_a'],
        resumePredicates: [{ kind: 'scene_matches' as const, prefixOrExact: 'node_f' }],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 3,
        reason: 'Suspended at node_f.',
      },
    }
    const missingYBmEval = evaluateHomeostaticLogistics(missingYBookmarkState, {
      currentNode: 'node_a',
      stepIndex: 9,
      nextFrontierPush: {
        optionId: 'push-fb-60',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'act_fb_60',
        contextKey: 'ctx_old',
      },
    })
    expect(missingYBmEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(missingYBmEval.decision.safetyMargin).toBe('unknown')
    expect(missingYBmEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 2) P0-02-B: `X = 60, reserve = 10`, `A -> S` (`enter_1 @ctx_base` loss 10, `enter_2 @ctx_base` loss 10,
    // `enter_2 @ctx_new` arrived unmeasured!), `S -> W` (`forward @ctx_old` loss 55), all `blocked`.
    // Cross-context physical envelope (`60 - 10 - 55 = -5`) MUST veto `enter_2 @ctx_new`!
    const unmeasuredEntryEnvelopeState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 60, capacity: 100, safetyReserve: 10 })],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_1',
          contextKey: 'ctx_base',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_2',
          contextKey: 'ctx_base',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_2',
          contextKey: 'ctx_new',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: ['clean'],
          reverseReachability: 'blocked',
          prerequisites: [],
          evidenceRefs: ['ev-enter2-new-unmeasured'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'forward',
          contextKey: 'ctx_old',
          lossAmount: 55,
          reverseReachability: 'blocked',
        }),
      ],
    })
    const unmeasuredEntryEval = evaluateHomeostaticLogistics(unmeasuredEntryEnvelopeState, {
      currentNode: 'node_a',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-enter-1',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'enter_1',
        contextKey: 'ctx_base',
      },
    })
    expect(unmeasuredEntryEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(unmeasuredEntryEval.decision.preemptActiveObjective).toBe(true)
    expect(unmeasuredEntryEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 3) NEW P0-01: `X = 100/100, reserve = 10`, `A` has verified repeatable anchor,
    // `S` has ONLY an unverified `candidate` anchor!
    // `A -enter_1(-10)-> S -(-95)-> W` AND `A -enter_2(-10)-> S` (both irreversible `blocked`).
    // Unverified `candidate` anchor at `S` MUST NOT exempt `enter_2` from physical fatality veto (`-5 <= 0`)!
    const candidateAnchorLethalState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      anchors: [
        makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', ['unit_alpha:vital_channel']),
        {
          anchorId: 'cand_s',
          verification: 'candidate',
          availability: 'repeatable',
          scope: { sceneKey: 'node_s' },
          interactionKey: 'probe_cand_s',
          preconditions: [],
          conversions: [],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['ev-cand-s'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_1',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_2',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'march_sw_95',
          lossAmount: 95,
          reverseReachability: 'blocked',
        }),
      ],
    })
    const candAnchorLethalEval = evaluateHomeostaticLogistics(candidateAnchorLethalState, {
      currentNode: 'node_a',
      stepIndex: 7,
      proposedAdvance: {
        optionId: 'prop-enter-1',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'enter_1',
      },
    })
    expect(candAnchorLethalEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(candAnchorLethalEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(candAnchorLethalEval.decision.recommendedExplorationEdge).toBeUndefined()

    // Positive control: `candidate` anchor STILL keeps ranking bonus (`-0.5`) when forward topology is safe!
    const candidateAnchorSafeRankingState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 19, capacity: 100, safetyReserve: 5 })],
      anchors: [
        {
          anchorId: 'cand_s_safe',
          verification: 'candidate',
          availability: 'repeatable',
          scope: { sceneKey: 'node_s' },
          interactionKey: 'probe_cand_s',
          preconditions: [],
          conversions: [],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['ev-cand-s-safe'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_q',
          actionSignature: 'go_q_2',
          lossAmount: 2,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'go_s_2',
          lossAmount: 2,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'go_sw_2',
          lossAmount: 2,
          reverseReachability: 'blocked',
        }),
      ],
    })
    const candSafeRankEval = evaluateHomeostaticLogistics(candidateAnchorSafeRankingState, {
      currentNode: 'node_a',
      stepIndex: 8,
    })
    expect(candSafeRankEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(candSafeRankEval.decision.recommendedExplorationEdge?.toNode).toBe('node_s')
  })

  it('r16-p1-search-topology: excludes action_disabled anchors from physicalSafetyAnchorsByNode (P1-07-A), evaluates [outbound, entry, exit] jointly through unserviceable shops (P1-NEW-02), propagates return-leg searchTruncated on insufficient_evidence (P1-07-B), preserves safe F<->B bypass on structural infeasibility (P1-09-A), and avoids turn-2 permanent infeasibility for unmeasured shop exits (NEW P1-01)', () => {
    // 1) P1-07-A: `X = 30/100 (survival)`, `Y = unobserved (survival)`, `Z = 50/100 (action, action_disabled)`.
    // `K` covers `X`; `T` covers `Y` + `Z` (non-terminal!).
    // `A -15-> S -15-> K`, `S -0-> T -15-> K`, `K -0-> A`.
    // `T` MUST NOT enter `physicalSafetyAnchorsByNode` via `Z` -> `A -> S` MUST be excluded!
    const actionChannelTState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 30, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: undefined, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'unit_z:action_charges',
          ownerKey: 'unit_z',
          role: 'action',
          unitKey: 'charges',
          estimate: { lower: 50, upper: 50, capacity: 100, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'action_disabled',
          safetyReserve: 5,
          evidenceRefs: ['ev-z'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k_x', 'node_k', 'effect_verified', ['unit_x:vital']),
        makeRepeatableHealAnchor('anchor_t_yz', 'node_t', 'effect_verified', ['unit_y:vital', 'unit_z:action_charges']),
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'go_as_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as'],
        },
        {
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 'go_sk_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sk'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_t',
          actionSignature: 'go_st_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_t',
          toNode: 'node_k',
          actionSignature: 'go_tk_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-tk'],
        },
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'go_ka_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ],
    })
    const actionChannelTEval = evaluateHomeostaticLogistics(actionChannelTState, {
      currentNode: 'node_a',
      stepIndex: 5,
    })
    expect(actionChannelTEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(actionChannelTEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 2) P1-NEW-02: Remote-resupply preparation through unserviceable shop `S`:
    // `X = 50/100 (reserve 10)`, `K` repeatable heal, `S` unaffordable shop,
    // `F -1-> K`, `K -30-> F -10-> S -60-> W` (`F->S` & `S->W` blocked).
    // Local `F->S->W` at 100 is `30` (margin 0.20) and `K->F->S` at 100 is `60` (margin 0.50),
    // but joint `K -> F (-30) -> S (-10) -> W (-60) = 0` (margin `-0.10`)!
    // Must set `healingMakesCrossingViable = false`, NEVER dispatching futile `return_to_service` to `K`!
    const remoteResupplyShopFatalState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 50, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'party:gold_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'gold',
          estimate: { lower: 5, upper: 5, capacity: 999, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-gold'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel']),
        {
          anchorId: 'shop_unserviceable_s',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_s' },
          interactionKey: 'talk_shop_s',
          preconditions: [],
          conversions: [
            {
              conversionId: 'pricey_heal',
              consumes: [{ channelId: 'party:gold_stock', amount: 999 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['ev-shop-s'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_k', actionSignature: 'ret_fk_1', lossAmount: 1 }),
        makeDeterministicEdge({ fromNode: 'node_k', toNode: 'node_f', actionSignature: 'out_kf_30', lossAmount: 30 }),
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_s',
          actionSignature: 'enter_fs_10',
          lossAmount: 10,
          reverseReachability: 'blocked',
        }),
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'exit_sw_60',
          lossAmount: 60,
          reverseReachability: 'blocked',
        }),
      ],
    })
    const remoteResupplyShopEval = evaluateHomeostaticLogistics(remoteResupplyShopFatalState, {
      currentNode: 'node_f',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-fs',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'enter_fs_10',
      },
    })
    expect(remoteResupplyShopEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(remoteResupplyShopEval.decision.logisticsCycleInfeasible).toBe(true)
    expect(remoteResupplyShopEval.decision.reason).toContain('violates physical joint survival safety')

    // 3) P1-07-B: 5-way return-leg truncation (`K -> F -X70-> B -> S -> I1..5 -> M -> K`):
    // `I1..4` each lose `X: 30` (fatal: `100 - 70 - 30 = 0`), `I5` loses `Y: 40` (safe: `X=30, Y=60, margin=0.25`, truncated at `M`).
    // `evaluateBestReturnFrom` returns `insufficient_evidence` with `searchTruncated: true`.
    // Must propagate into `RoundTripOutcome` and BLOCK permanent `logisticsCycleInfeasible: true`!
    const returnLeg5WayEdges = [
      ...[1, 2, 3, 4].flatMap(idx => [
        {
          fromNode: 'node_s',
          toNode: `node_i${idx}`,
          actionSignature: `ret_s_i${idx}`,
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 30 }], [{ channelId: 'unit_x:vital', amount: 30 }]],
          outcomeSamples: ['encounter' as const, 'encounter' as const],
          reverseReachability: 'unknown' as const,
          prerequisites: [],
          evidenceRefs: [`ev-ret-si30-${idx}`],
        },
        makeDeterministicEdge({
          fromNode: `node_i${idx}`,
          toNode: 'node_m',
          actionSignature: `ret_i${idx}_m`,
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ]),
      {
        fromNode: 'node_s',
        toNode: 'node_i5',
        actionSignature: 'ret_s_i5',
        contextKey: 'ctx_1',
        traversalCount: 2,
        successfulArrivalCount: 2,
        durationSamples: [1, 1],
        resourceLossSamples: [[{ channelId: 'unit_y:vital', amount: 40 }], [{ channelId: 'unit_y:vital', amount: 40 }]],
        outcomeSamples: ['encounter' as const, 'encounter' as const],
        reverseReachability: 'unknown' as const,
        prerequisites: [],
        evidenceRefs: ['ev-ret-si40-5'],
      },
      makeDeterministicEdge({
        fromNode: 'node_i5',
        toNode: 'node_m',
        actionSignature: 'ret_i5_m',
        contextKey: 'ctx_1',
        lossAmount: 0,
      }),
    ]
    const returnTruncBmBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 100, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: 100, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_x:vital', 'unit_y:vital']),
      ],
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_k', toNode: 'node_f', actionSignature: 'out_kf_0', contextKey: 'ctx_1', lossAmount: 0 }),
        {
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'push_fb_70',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 70 }], [{ channelId: 'unit_x:vital', amount: 70 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-ret-fb70'],
        },
        makeDeterministicEdge({ fromNode: 'node_b', toNode: 'node_s', actionSignature: 'ret_bs_0', contextKey: 'ctx_1', lossAmount: 0 }),
        ...returnLeg5WayEdges,
        makeDeterministicEdge({ fromNode: 'node_m', toNode: 'node_k', actionSignature: 'ret_mk_0', contextKey: 'ctx_1', lossAmount: 0 }),
      ],
    })
    const returnTruncBmState = {
      ...returnTruncBmBase,
      mode: 'service_interaction' as const,
      activeBookmark: {
        bookmarkId: 'bm-r16-return-trunc',
        campaignId: 'camp-r16',
        timelineEpoch: 0,
        parentGoalId: 'goal-r16',
        suspendedObjectiveId: 'obj-r16',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_x:vital'],
        originAnchorIds: ['anchor_k'],
        originAnchorNodeIds: ['node_k'],
        resumePredicates: [{ kind: 'scene_matches' as const, prefixOrExact: 'node_f' }],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 3,
        reason: 'Suspended at node_f.',
      },
    }
    const returnTruncEval = evaluateHomeostaticLogistics(returnTruncBmState, {
      currentNode: 'node_k',
      stepIndex: 8,
      nextFrontierPush: {
        optionId: 'push-fb-70',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'push_fb_70',
        contextKey: 'ctx_1',
      },
    })
    expect(returnTruncEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(returnTruncEval.decision.logisticsCycleInfeasible).toBeUndefined()

    // 4) P1-09-A: `X = 10, reserve = 5, L = 0.05`, `F -1-> B -1-> F`, `F -8-> M -0-> K`, `B -10-> M`,
    // `K` cannot return to `F`, explicit `proposedAdvance = F -> B`.
    // Structural infeasibility (`missingVerifiedOutboundFromAnchor`) MUST exclude `F -> M` while
    // preserving proven safe origin bypass `F -> B` (`10 - 1 - 1 = 8 > 0`)!
    const structuralBypassPreserveState = createHomeostaticLogisticsState({
      thresholds: { enterThresholdL: 0.05, exitThresholdH: 0.2 },
      channels: [makeVitalChannel({ current: 10, capacity: 100, safetyReserve: 5 })],
      anchors: [
        makeRepeatableHealAnchor('anchor_dead_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel']),
      ],
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_b', actionSignature: 'go_fb_1', lossAmount: 1, reverseReachability: 'verified' }),
        makeDeterministicEdge({ fromNode: 'node_b', toNode: 'node_f', actionSignature: 'go_bf_1', lossAmount: 1, reverseReachability: 'verified' }),
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_m', actionSignature: 'go_fm_8', lossAmount: 8 }),
        makeDeterministicEdge({ fromNode: 'node_m', toNode: 'node_k', actionSignature: 'go_mk_0', lossAmount: 0 }),
        makeDeterministicEdge({ fromNode: 'node_b', toNode: 'node_m', actionSignature: 'drop_bm_10', lossAmount: 10 }),
      ],
    })
    const structBypassEval1 = evaluateHomeostaticLogistics(structuralBypassPreserveState, {
      currentNode: 'node_f',
      stepIndex: 8,
      proposedAdvance: {
        optionId: 'prop-fb',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'go_fb_1',
      },
    })
    expect(structBypassEval1.decision.mode).toBe('conserve_and_seek_anchor')
    expect(structBypassEval1.decision.logisticsCycleInfeasible).toBe(true)
    expect(structBypassEval1.decision.recommendedExplorationEdge?.actionSignature).toBe('go_fb_1')
    expect(structBypassEval1.decision.recommendedExplorationEdge?.toNode).toBe('node_b')

    const structBypassEval2 = evaluateHomeostaticLogistics(structBypassEval1.state, {
      currentNode: 'node_f',
      stepIndex: 9,
    })
    expect(structBypassEval2.decision.recommendedExplorationEdge?.actionSignature).toBe('go_fb_1')
    expect(structBypassEval2.decision.recommendedExplorationEdge?.toNode).toBe('node_b')

    // 5) NEW P1-01: 2-turn sequential test on full-capacity shop with measured sub-threshold `S -> W (-95)`
    // PLUS unmeasured `S -> V`: Turn 1 creates bookmark (`logisticsCycleInfeasible: undefined`), AND Turn 2
    // with `turn1.state` at full capacity MUST NOT flip to permanent `logisticsCycleInfeasible: true`!
    const twoTurnShopState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'party:gold_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'gold',
          estimate: { lower: 5, upper: 5, capacity: 999, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-gold'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_f', 'node_f', 'effect_verified', ['unit_alpha:vital_channel']),
        {
          anchorId: 'shop_two_turn_s',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_s' },
          interactionKey: 'talk_shop_two_turn',
          preconditions: [],
          conversions: [
            {
              conversionId: 'pricey_pack',
              consumes: [{ channelId: 'party:gold_stock', amount: 500 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 50 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['ev-shop-two-turn'],
        },
      ],
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_s', actionSignature: 'enter_shop_s', lossAmount: 0, reverseReachability: 'blocked' }),
        makeDeterministicEdge({ fromNode: 'node_s', toNode: 'node_w', actionSignature: 'exit_shop_sw_95', lossAmount: 95, reverseReachability: 'blocked' }),
        {
          fromNode: 'node_s',
          toNode: 'node_v',
          actionSignature: 'exit_shop_sv_unmeasured',
          contextKey: 'region_default',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [],
          outcomeSamples: ['clean'],
          reverseReachability: 'blocked',
          prerequisites: [],
          evidenceRefs: ['ev-sv-unmeasured'],
        },
      ],
    })
    const shopTurn1 = evaluateHomeostaticLogistics(twoTurnShopState, {
      currentNode: 'node_f',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-enter-s',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'enter_shop_s',
      },
    })
    expect(shopTurn1.decision.mode).toBe('conserve_and_seek_anchor')
    expect(shopTurn1.decision.logisticsCycleInfeasible).toBeUndefined()
    expect(shopTurn1.state.activeBookmark).toBeDefined()

    const shopTurn2 = evaluateHomeostaticLogistics(shopTurn1.state, {
      currentNode: 'node_f',
      stepIndex: 7,
      proposedAdvance: {
        optionId: 'prop-enter-s',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'enter_shop_s',
      },
    })
    expect(shopTurn2.decision.mode).toBe('conserve_and_seek_anchor')
    expect(shopTurn2.decision.logisticsCycleInfeasible).toBeUndefined()
    expect(Object.values(shopTurn2.state.cycleHistory).some(r => r.markedInfeasible)).toBe(false)

    // Once `S -> V` is measured as sub-threshold (`loss 95`), Turn 3 cleanly marks infeasible!
    const shopMeasuredV = recordRouteEdgeTraversal(shopTurn2.state, {
      fromNode: 'node_s',
      toNode: 'node_v',
      actionSignature: 'exit_shop_sv_unmeasured',
      contextKey: 'region_default',
      durationCost: 1,
      resourceLosses: [{ channelId: 'unit_alpha:vital_channel', amount: 95 }],
      outcome: 'encounter',
      reverseReachability: 'blocked',
    })
    const shopTurn3 = evaluateHomeostaticLogistics(shopMeasuredV, {
      currentNode: 'node_f',
      stepIndex: 8,
      proposedAdvance: {
        optionId: 'prop-enter-s',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'enter_shop_s',
      },
    })
    expect(shopTurn3.decision.logisticsCycleInfeasible).toBe(true)
  })

  it('r16-p1-ledger-worldline: keeps same-step twin transactions isolated & non-arbitrary (P1-10-A), enforces maxUses invariants inside mergeConversions and all commit exits (P1-NEW-01), migrates legacy receipts before factory baseline init and rolls back unlogged single_use consumedAtStep without fabrication (P1-10-C)', () => {
    // 1) P1-10-A: Same epoch/step twin-item independent transactions (`Call 1: unreceipted twin_1 -> Call 2: R2 twin_2`)
    const twinShopBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'party:token_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 10, upper: 10, capacity: 99, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['init'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_r16_twins',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop' },
          interactionKey: 'buy_twin_r16',
          preconditions: [],
          conversions: [
            {
              conversionId: 'twin_1',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
            {
              conversionId: 'twin_2',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['cat-twins'],
        },
      ],
    })
    const postTwin1 = observeAndDecayResourceChannels(twinShopBase, {
      stepIndex: 12,
      observations: [
        { channelId: 'party:token_stock', value: 8 },
        { channelId: 'unit_alpha:vital_channel', value: 50 },
      ],
    })
    const twinCall1 = adjudicateServiceAnchorInteraction(postTwin1, {
      anchorId: 'shop_r16_twins',
      stepIndex: 12,
      interactionDispatched: true,
      executedConversionId: 'twin_1',
      beforeChannels: twinShopBase.channels,
      afterChannels: postTwin1.channels,
      confoundingEvents: [],
    })
    expect(twinCall1.anchor.successfulUses).toBe(1)
    expect(twinCall1.anchor.conversions.find(c => c.conversionId === 'twin_1')!.usedCount).toBe(1)
    expect(twinCall1.anchor.conversions.find(c => c.conversionId === 'twin_2')!.usedCount).toBe(0)

    const postTwin2 = observeAndDecayResourceChannels(twinCall1.state, {
      stepIndex: 12,
      observations: [
        { channelId: 'party:token_stock', value: 6 },
        { channelId: 'unit_alpha:vital_channel', value: 80 },
      ],
    })
    const twinCall2 = adjudicateServiceAnchorInteraction(postTwin2, {
      anchorId: 'shop_r16_twins',
      stepIndex: 12,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R2',
        dispatchedActionKey: 'buy_twin_r16',
        conversionId: 'twin_2',
      },
      beforeChannels: postTwin1.channels,
      afterChannels: postTwin2.channels,
      confoundingEvents: [],
    })
    expect(twinCall2.anchor.successfulUses).toBe(2)
    expect(twinCall2.anchor.conversions.find(c => c.conversionId === 'twin_1')!.usedCount).toBe(1)
    expect(twinCall2.anchor.conversions.find(c => c.conversionId === 'twin_2')!.usedCount).toBe(1)
    expect(twinCall2.anchor.processedReceiptEvents).toEqual([
      { receiptId: 'R2', timelineEpoch: 0, stepIndex: 12, outcome: 'succeeded', attributedConversionId: 'twin_2' },
    ])
    expect(twinCall2.anchor.successfulUseEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 12, conversionId: 'twin_1' },
      { timelineEpoch: 0, stepIndex: 12, receiptId: 'R2', conversionId: 'twin_2' },
    ])

    // Ambiguous guard: two unattributed receipts `R1, R2` on step 12 + unreceipted explicit `twin_1` MUST NOT guess `R1`!
    const ambCall1 = adjudicateServiceAnchorInteraction(postTwin1, {
      anchorId: 'shop_r16_twins',
      stepIndex: 12,
      interactionDispatched: true,
      dispatchReceipt: { receiptId: 'R_AMB_1', dispatchedActionKey: 'buy_twin_r16' },
      beforeChannels: twinShopBase.channels,
      afterChannels: postTwin1.channels,
      confoundingEvents: [],
    })
    const ambPost2 = observeAndDecayResourceChannels(ambCall1.state, {
      stepIndex: 12,
      observations: [
        { channelId: 'party:token_stock', value: 6 },
        { channelId: 'unit_alpha:vital_channel', value: 80 },
      ],
    })
    const ambCall2 = adjudicateServiceAnchorInteraction(ambPost2, {
      anchorId: 'shop_r16_twins',
      stepIndex: 12,
      interactionDispatched: true,
      dispatchReceipt: { receiptId: 'R_AMB_2', dispatchedActionKey: 'buy_twin_r16' },
      beforeChannels: postTwin1.channels,
      afterChannels: ambPost2.channels,
      confoundingEvents: [],
    })
    const ambCall3 = adjudicateServiceAnchorInteraction(ambCall2.state, {
      anchorId: 'shop_r16_twins',
      stepIndex: 12,
      interactionDispatched: true,
      executedConversionId: 'twin_1',
      beforeChannels: twinShopBase.channels,
      afterChannels: postTwin1.channels,
      confoundingEvents: [],
    })
    expect(ambCall3.anchor.successfulUses).toBe(2)
    expect(ambCall3.anchor.conversions.find(c => c.conversionId === 'twin_1')!.usedCount).toBe(0)
    expect(ambCall3.anchor.processedReceiptEvents?.every(ev => ev.attributedConversionId === undefined)).toBe(true)

    // 2) P1-NEW-01: Existing ledger `[R1]` (`maxUses = 1, usedCount = 1`) + incoming catalog `[R2]` + `dispatchReceipt = R2`
    // MUST preserve last consistent ledger `[R1]` (`usedCount = 1 <= maxUses`) across ALL anchor commit exits!
    const conflictMaxOneBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'party:token_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 10, upper: 10, capacity: 99, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['init'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_conflict_one',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop_conflict' },
          interactionKey: 'buy_conflict_one',
          preconditions: [],
          conversions: [
            {
              conversionId: 'item_conflict_one',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
              usedCount: 1,
              usageEvents: [{ timelineEpoch: 0, stepIndex: 14, receiptId: 'R1' }],
            },
          ],
          successfulUses: 1,
          failedUses: 0,
          lastDispatchedReceiptId: 'R1',
          processedReceiptEvents: [
            { receiptId: 'R1', timelineEpoch: 0, stepIndex: 14, outcome: 'succeeded', attributedConversionId: 'item_conflict_one' },
          ],
          successfulUseEvents: [
            { timelineEpoch: 0, stepIndex: 14, receiptId: 'R1', conversionId: 'item_conflict_one' },
          ],
          lastVerifiedAt: 14,
          evidenceRefs: ['cat-conflict'],
        },
      ],
    })
    const conflictCatalogObs = [
      {
        conversionId: 'item_conflict_one',
        consumes: [{ channelId: 'party:token_stock', amount: 2 }],
        produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
        requires: [],
        durationCost: 1,
        repeatability: 'limited' as const,
        maxUses: 1,
        usedCount: 1,
        usageEvents: [{ timelineEpoch: 0, stepIndex: 14, receiptId: 'R2' }],
      },
    ]
    const conflictAfter = observeAndDecayResourceChannels(conflictMaxOneBase, {
      stepIndex: 14,
      observations: [
        { channelId: 'party:token_stock', value: 8 },
        { channelId: 'unit_alpha:vital_channel', value: 50 },
      ],
    })
    const conflictReceiptR2 = adjudicateServiceAnchorInteraction(conflictAfter, {
      anchorId: 'shop_conflict_one',
      stepIndex: 14,
      interactionDispatched: true,
      observedConversions: conflictCatalogObs,
      dispatchReceipt: { receiptId: 'R2', dispatchedActionKey: 'buy_conflict_one', conversionId: 'item_conflict_one' },
      beforeChannels: conflictMaxOneBase.channels,
      afterChannels: conflictAfter.channels,
      confoundingEvents: [],
    })
    expect(conflictReceiptR2.anchor.conversions[0]!.usedCount).toBe(1)
    expect(conflictReceiptR2.anchor.conversions[0]!.usageEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 14, receiptId: 'R1' },
    ])
    expect(conflictReceiptR2.anchor.successfulUses).toBe(1)

    // Interface-opened and duplicate-receipt exits MUST also enforce the same `maxUses` guard!
    const conflictInterfaceExit = adjudicateServiceAnchorInteraction(conflictMaxOneBase, {
      anchorId: 'shop_conflict_one',
      stepIndex: 15,
      interactionDispatched: true,
      interfaceOpened: true,
      observedConversions: conflictCatalogObs,
      beforeChannels: conflictMaxOneBase.channels,
      afterChannels: conflictMaxOneBase.channels,
      confoundingEvents: [],
    })
    expect(conflictInterfaceExit.anchor.conversions[0]!.usedCount).toBe(1)
    expect(conflictInterfaceExit.anchor.conversions[0]!.usageEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 14, receiptId: 'R1' },
    ])

    const conflictDupReplay = adjudicateServiceAnchorInteraction(conflictMaxOneBase, {
      anchorId: 'shop_conflict_one',
      stepIndex: 15,
      interactionDispatched: true,
      observedConversions: conflictCatalogObs,
      dispatchReceipt: { receiptId: 'R1', dispatchedActionKey: 'buy_conflict_one', conversionId: 'item_conflict_one' },
      beforeChannels: conflictMaxOneBase.channels,
      afterChannels: conflictMaxOneBase.channels,
      confoundingEvents: [],
    })
    expect(conflictDupReplay.anchor.conversions[0]!.usedCount).toBe(1)
    expect(conflictDupReplay.anchor.conversions[0]!.usageEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 14, receiptId: 'R1' },
    ])

    // 3) P1-10-C (A): Factory initialization migrates legacy `processedReceiptEvents` (`outcome === 'succeeded'` ONLY!)
    // BEFORE initial baseline derivation so checkpoint restore & snapshotless restore leave zero phantom baseline!
    const legacyFactoryInitState = createHomeostaticLogisticsState({
      initialStep: 16,
      channels: [makeVitalChannel({ current: 80, capacity: 100, safetyReserve: 5 })],
      anchors: [
        {
          anchorId: 'anchor_factory_legacy',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_fl' },
          interactionKey: 'use_fl',
          preconditions: [],
          conversions: [],
          verifiedCoveredChannelIds: ['unit_alpha:vital_channel'],
          successfulUses: 2,
          failedUses: 0,
          lastDispatchedReceiptId: 'R16_2',
          processedReceiptEvents: [
            { receiptId: 'R16_1', timelineEpoch: 0, stepIndex: 16, outcome: 'succeeded' },
            { receiptId: 'R16_2', timelineEpoch: 0, stepIndex: 16, outcome: 'succeeded' },
          ],
          lastVerifiedAt: 16,
          evidenceRefs: ['ev-fl'],
        },
        {
          anchorId: 'anchor_unconfirmed_receipt',
          verification: 'effect_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_ur' },
          interactionKey: 'use_ur',
          preconditions: [],
          conversions: [],
          verifiedCoveredChannelIds: ['unit_alpha:vital_channel'],
          successfulUses: 1,
          failedUses: 0,
          processedReceiptEvents: [
            { receiptId: 'R_NO_OUTCOME', timelineEpoch: 0, stepIndex: 16 },
          ],
          lastVerifiedAt: 16,
          evidenceRefs: ['ev-ur'],
        },
      ],
    })
    expect(legacyFactoryInitState.anchors.anchor_factory_legacy!.baselineSuccessfulUses).toBeUndefined()
    expect(legacyFactoryInitState.anchors.anchor_factory_legacy!.successfulUseEvents).toHaveLength(2)
    expect(legacyFactoryInitState.anchors.anchor_unconfirmed_receipt!.successfulUseEvents).toBeUndefined()

    const legacyFactoryCp16 = captureLogisticsCheckpoint(legacyFactoryInitState, {
      checkpointId: 'cp_factory_16',
      stepIndex: 16,
    })
    const restoredFactoryCp15 = reconcileLogisticsTimelineEpoch(legacyFactoryCp16, {
      timelineEpoch: 1,
      checkpointId: 'cp_factory_16',
      restoredStep: 15,
    })
    expect(restoredFactoryCp15.anchors.anchor_factory_legacy!.successfulUses).toBe(0)
    expect(restoredFactoryCp15.anchors.anchor_factory_legacy!.baselineSuccessfulUses).toBeUndefined()
    expect(restoredFactoryCp15.anchors.anchor_factory_legacy!.successfulUseEvents).toBeUndefined()

    const restoredFactoryNoSnap15 = reconcileLogisticsTimelineEpoch(legacyFactoryInitState, {
      timelineEpoch: 1,
      restoredStep: 15,
    })
    expect(restoredFactoryNoSnap15.anchors.anchor_factory_legacy!.successfulUses).toBe(0)
    expect(restoredFactoryNoSnap15.anchors.anchor_factory_legacy!.baselineSuccessfulUses).toBeUndefined()

    // 4) P1-10-C (B): Legacy unlogged `single_use` anchor with ONLY `consumedAtStep: 16`
    // (no `lastSuccessfulUseStep`, no event logs) rolls back cleanly to `successfulUses = 0` & `consumedAtStep = undefined`
    // across BOTH snapshotless & snapshot restore, and NEVER fabricates `consumedAtStep = restoredStep`!
    const legacySingleUseState = createHomeostaticLogisticsState({
      initialStep: 16,
      channels: [makeVitalChannel({ current: 80, capacity: 100, safetyReserve: 5 })],
      anchors: [
        {
          anchorId: 'shrine_legacy_consumed_only',
          verification: 'exhausted',
          availability: 'single_use',
          scope: { sceneKey: 'node_shrine_l' },
          interactionKey: 'use_shrine_l',
          preconditions: [],
          conversions: [],
          verifiedCoveredChannelIds: ['unit_alpha:vital_channel'],
          successfulUses: 1,
          failedUses: 0,
          consumedAtStep: 16,
          lastVerifiedAt: 16,
          evidenceRefs: ['ev-shrine-l'],
        },
        {
          anchorId: 'shrine_legacy_double_unlogged',
          verification: 'exhausted',
          availability: 'single_use',
          scope: { sceneKey: 'node_shrine_d' },
          interactionKey: 'use_shrine_d',
          preconditions: [],
          conversions: [],
          verifiedCoveredChannelIds: ['unit_alpha:vital_channel'],
          successfulUses: 2,
          failedUses: 0,
          consumedAtStep: 16,
          lastVerifiedAt: 16,
          evidenceRefs: ['ev-shrine-d'],
        },
      ],
    })
    const singleUseNoSnap15 = reconcileLogisticsTimelineEpoch(legacySingleUseState, {
      timelineEpoch: 0,
      restoredStep: 15,
    })
    expect(singleUseNoSnap15.anchors.shrine_legacy_consumed_only!.successfulUses).toBe(0)
    expect(singleUseNoSnap15.anchors.shrine_legacy_consumed_only!.verification).toBe('effect_verified')
    expect(singleUseNoSnap15.anchors.shrine_legacy_consumed_only!.consumedAtStep).toBeUndefined()
    expect(singleUseNoSnap15.anchors.shrine_legacy_double_unlogged!.consumedAtStep).toBeUndefined()

    const singleUseCp16 = captureLogisticsCheckpoint(legacySingleUseState, {
      checkpointId: 'cp_single_16',
      stepIndex: 16,
    })
    const singleUseSnap15 = reconcileLogisticsTimelineEpoch(singleUseCp16, {
      timelineEpoch: 0,
      checkpointId: 'cp_single_16',
      restoredStep: 15,
    })
    expect(singleUseSnap15.anchors.shrine_legacy_consumed_only!.successfulUses).toBe(0)
    expect(singleUseSnap15.anchors.shrine_legacy_consumed_only!.verification).toBe('effect_verified')
    expect(singleUseSnap15.anchors.shrine_legacy_consumed_only!.consumedAtStep).toBeUndefined()
    expect(singleUseSnap15.anchors.shrine_legacy_double_unlogged!.consumedAtStep).toBeUndefined()
  })

  it('r16-p2: distinguishes insufficient_evidence / unconfirmed_overflow / physical_joint_fatality on live outbound proposal preemption (P2-02) and preserves margin_below_threshold on anchorless forward horizon (P2-03)', () => {
    // 1) P2-02: Unmeasured `A -> F @ctx_new` with `A -> F @ctx_old (loss 0)` MUST report
    // `lacks sufficient loss evidence`, NEVER `is fatal under live evidence`!
    const liveProposalBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 100, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_a', 'node_a', 'effect_verified', ['unit_x:vital']),
      ],
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_a', toNode: 'node_f', actionSignature: 'act_af', contextKey: 'ctx_old', lossAmount: 0 }),
        makeDeterministicEdge({ fromNode: 'node_f', toNode: 'node_b', actionSignature: 'act_fb', contextKey: 'ctx_old', lossAmount: 10 }),
        makeDeterministicEdge({ fromNode: 'node_b', toNode: 'node_a', actionSignature: 'act_ba', contextKey: 'ctx_old', lossAmount: 0 }),
      ],
    })
    const liveProposalBmState = {
      ...liveProposalBase,
      mode: 'service_interaction' as const,
      activeBookmark: {
        bookmarkId: 'bm-r16-p2-02',
        campaignId: 'camp-r16',
        timelineEpoch: 0,
        parentGoalId: 'goal-r16',
        suspendedObjectiveId: 'obj-r16',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_x:vital'],
        originAnchorIds: ['anchor_a'],
        originAnchorNodeIds: ['node_a'],
        resumePredicates: [{ kind: 'scene_matches' as const, prefixOrExact: 'node_f' }],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 3,
        reason: 'Suspended at node_f.',
      },
    }
    const unmeasuredLivePropEval = evaluateHomeostaticLogistics(liveProposalBmState, {
      currentNode: 'node_a',
      stepIndex: 9,
      nextFrontierPush: {
        optionId: 'push-fb',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'act_fb',
        contextKey: 'ctx_old',
      },
      proposedAdvance: {
        optionId: 'live-af-new',
        fromNode: 'node_a',
        toNode: 'node_f',
        actionSignature: 'act_af',
        contextKey: 'ctx_new',
      },
    })
    expect(unmeasuredLivePropEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(unmeasuredLivePropEval.decision.preemptActiveObjective).toBe(true)
    expect(unmeasuredLivePropEval.decision.reason).toContain('lacks sufficient loss evidence')
    expect(unmeasuredLivePropEval.decision.reason).not.toContain('is fatal under live evidence')

    // Contrast: genuinely fatal live proposal reports physical joint survival safety violation (NOT insufficient evidence)!
    const fatalLivePropEval = evaluateHomeostaticLogistics(liveProposalBmState, {
      currentNode: 'node_a',
      stepIndex: 10,
      nextFrontierPush: {
        optionId: 'push-fb',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'act_fb',
        contextKey: 'ctx_old',
      },
      proposedAdvance: {
        optionId: 'live-af-fatal',
        fromNode: 'node_a',
        toNode: 'node_f',
        actionSignature: 'act_af',
        contextKey: 'ctx_fatal',
        estimatedLossSamples: [[{ channelId: 'unit_x:vital', amount: 100 }]],
      },
    })
    expect(fatalLivePropEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(fatalLivePropEval.decision.reason).toContain('violates physical joint survival safety')
    expect(fatalLivePropEval.decision.reason).not.toContain('lacks sufficient loss evidence')

    // 2) P2-03: Anchorless irreversible crossing `A -> S (-10) -> W (-85)` at `X = 100, reserve = 10`:
    // final balance `5 > 0`, margin `-0.05` (`margin_below_threshold`, NOT physically fatal!).
    const anchorlessLowMarginState = createHomeostaticLogisticsState({
      channels: [makeVitalChannel({ current: 100, capacity: 100, safetyReserve: 10 })],
      routeEdges: [
        makeDeterministicEdge({ fromNode: 'node_a', toNode: 'node_s', actionSignature: 'step_as_10', lossAmount: 10, reverseReachability: 'blocked' }),
        makeDeterministicEdge({ fromNode: 'node_s', toNode: 'node_w', actionSignature: 'step_sw_85', lossAmount: 85, reverseReachability: 'blocked' }),
      ],
    })
    const anchorlessLowMarginEval = evaluateHomeostaticLogistics(anchorlessLowMarginState, {
      currentNode: 'node_a',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'prop-as-10',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'step_as_10',
      },
    })
    expect(anchorlessLowMarginEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(anchorlessLowMarginEval.decision.safetyMargin).toBeCloseTo(-0.05, 5)
    expect(anchorlessLowMarginEval.decision.reason).toContain('fails conservation threshold')
    expect(anchorlessLowMarginEval.decision.reason).not.toContain('violates joint fatality bounds')
  })

  it('r16-i2: preserves unexploredDestination and implicitContextKey across recommend -> candidateUnexploredExits re-ingestion -> re-recommend -> direct write-back under bidirectional sigma-isomorphism (I2-NEW-02)', () => {
    const collisionNodeName = JSON.stringify(['node_f', 'act_probe'])
    const sigmaFwd = new Map<string, string>([
      ['node_f', 'node_g'],
      ['node_g', 'node_f'],
      ['act_probe', 'act_alt'],
      ['act_alt', 'act_probe'],
      [collisionNodeName, 'regular_trap_node'],
      ['regular_trap_node', collisionNodeName],
      ['node_real_dest', 'node_real_dest_sigma'],
      ['node_real_dest_sigma', 'node_real_dest'],
      ['ctx_a', 'default'],
      ['default', 'ctx_a'],
    ])
    const sigmaInv = new Map<string, string>()
    for (const [k, v] of sigmaFwd.entries())
      sigmaInv.set(v, k)
    const mapAtom = (id: string, m: ReadonlyMap<string, string>): string => m.get(id) ?? id
    const mapStep = (step: LogisticsRouteStep, m: ReadonlyMap<string, string>): LogisticsRouteStep => {
      const mf = mapAtom(step.fromNode, m)
      const ma = mapAtom(step.actionSignature, m)
      return {
        ...step,
        fromNode: mf,
        toNode: step.unexploredDestination ? JSON.stringify([mf, ma]) : mapAtom(step.toNode, m),
        actionSignature: ma,
        contextKey: step.implicitContextKey ? step.contextKey : mapAtom(step.contextKey, m),
      }
    }

    const runFourStageReIngest = (fn: (id: string) => string) => {
      let st = createHomeostaticLogisticsState({
        channels: [makeVitalChannel({ current: 15, capacity: 100, safetyReserve: 5 })],
        anchors: [
          makeRepeatableHealAnchor('anchor_k', 'node_k', 'effect_verified', ['unit_alpha:vital_channel']),
        ],
        routeEdges: [
          makeDeterministicEdge({
            fromNode: fn(collisionNodeName),
            toNode: 'node_k',
            actionSignature: 'trap_to_k',
            contextKey: fn('ctx_a'),
            lossAmount: 90,
          }),
          makeDeterministicEdge({
            fromNode: 'node_k',
            toNode: fn('node_f'),
            actionSignature: 'ret_kf',
            contextKey: fn('ctx_a'),
            lossAmount: 0,
          }),
        ],
      })

      // Stage 1: Initial recommendation (`unexploredDestination: true, implicitContextKey: true`)
      const eval1 = evaluateHomeostaticLogistics(st, {
        currentNode: fn('node_f'),
        stepIndex: 4,
        candidateUnexploredExits: [{ actionSignature: fn('act_probe') }],
      })
      const rec1 = eval1.decision.recommendedExplorationEdge!
      expect(rec1.unexploredDestination).toBe(true)
      expect(rec1.implicitContextKey).toBe(true)

      // Stage 2: Re-ingest `rec1` directly as `candidateUnexploredExits: [rec1]`!
      // MUST NOT reclassify synthetic `rec1.toNode` as known trap node or wire `'default'` as explicit `'default'`!
      const eval2 = evaluateHomeostaticLogistics(eval1.state, {
        currentNode: fn('node_f'),
        stepIndex: 5,
        candidateUnexploredExits: [rec1],
      })
      const rec2 = eval2.decision.recommendedExplorationEdge!
      expect(rec2.unexploredDestination).toBe(true)
      expect(rec2.implicitContextKey).toBe(true)

      // Stage 2b: Re-ingest `rec1` with live fatal `estimatedLossSamples` -> vetoed identically in both worlds!
      const eval2FatalLive = evaluateHomeostaticLogistics(eval1.state, {
        currentNode: fn('node_f'),
        stepIndex: 5,
        candidateUnexploredExits: [{
          ...rec1,
          estimatedLossSamples: [[{ channelId: 'unit_alpha:vital_channel', amount: 20 }]],
        }],
      })
      expect(eval2FatalLive.decision.recommendedExplorationEdge).toBeUndefined()

      // Stage 3: Direct write-back of `rec2` (`recordRouteEdgeTraversal` + `markReverseReachabilityBlocked`)
      // MUST still refuse synthetic write-back (`Object.keys(st.routeEdges).length === 2`)!
      st = recordRouteEdgeTraversal(eval2.state, {
        ...rec2,
        durationCost: 1,
        resourceLosses: [],
      })
      st = markReverseReachabilityBlocked(st, rec2)
      expect(Object.keys(st.routeEdges)).toHaveLength(2)

      // Stage 4: Confirm real destination `fn('node_real_dest')` and verify post-resolution re-plan
      st = recordRouteEdgeTraversal(st, {
        fromNode: rec2.fromNode,
        actionSignature: rec2.actionSignature,
        toNode: fn('node_real_dest'),
        ...(rec2.implicitContextKey ? { implicitContextKey: true } : { contextKey: rec2.contextKey }),
        durationCost: 1,
        resourceLosses: [{ channelId: 'unit_alpha:vital_channel', amount: 1 }],
      })
      expect(Object.keys(st.routeEdges)).toHaveLength(3)

      const eval4 = evaluateHomeostaticLogistics(
        {
          ...st,
          mode: 'normal',
          activeBookmark: undefined,
        },
        {
          currentNode: fn('node_f'),
          stepIndex: 6,
        },
      )

      return { eval1, eval2, eval4 }
    }

    const orig = runFourStageReIngest(s => s)
    const perm = runFourStageReIngest(s => mapAtom(s, sigmaFwd))

    for (const stage of ['eval1', 'eval2', 'eval4'] as const) {
      const dOrig = orig[stage].decision
      const dPerm = perm[stage].decision
      expect(dOrig.mode).toBe(dPerm.mode)
      expect(dOrig.safetyMargin).toBe(dPerm.safetyMargin)
      expect(dOrig.recommendedExplorationEdge).toBeDefined()
      expect(dPerm.recommendedExplorationEdge).toBeDefined()
      expect(mapStep(dOrig.recommendedExplorationEdge!, sigmaFwd)).toEqual(dPerm.recommendedExplorationEdge)
      expect(mapStep(dPerm.recommendedExplorationEdge!, sigmaInv)).toEqual(dOrig.recommendedExplorationEdge)
    }
  })

  it('final-p0-arrival-survival-safety: blocks unrelated action/unobserved anchors from truncating fatal survival returns across normal advance & bookmark pre-check (P0-01), re-verifies catalog shop affordability at arrival balances (P0-02), and retains reverse escape edges in unanchored survival adjudication (P0-03)', () => {
    // 1a) P0-01 (normal advance): X = 30/100 (reserve 5), Z = 50/100 (action_disabled), no unobserved Y.
    // K recovers X, T recovers ONLY Z. `A -15-> S -15-> K`, `S -0-> T -15-> K`, `K -0-> A`.
    // Normal planning MUST NOT let T certify `A -> S -> T` (`M = 0.10`) and return `normal`!
    const p01NormalState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 30, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'unit_z:action_charges',
          ownerKey: 'unit_z',
          role: 'action',
          unitKey: 'charges',
          estimate: { lower: 50, upper: 50, capacity: 100, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'action_disabled',
          safetyReserve: 5,
          evidenceRefs: ['ev-z'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_k_x', 'node_k', 'effect_verified', ['unit_x:vital']),
        makeRepeatableHealAnchor('anchor_t_z', 'node_t', 'effect_verified', ['unit_z:action_charges']),
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'go_as_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as'],
        },
        {
          fromNode: 'node_s',
          toNode: 'node_k',
          actionSignature: 'go_sk_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sk'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_t',
          actionSignature: 'go_st_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_t',
          toNode: 'node_k',
          actionSignature: 'go_tk_15',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 15 }], [{ channelId: 'unit_x:vital', amount: 15 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-tk'],
        },
        makeDeterministicEdge({
          fromNode: 'node_k',
          toNode: 'node_a',
          actionSignature: 'go_ka_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ],
    })
    const p01NormalEval = evaluateHomeostaticLogistics(p01NormalState, {
      currentNode: 'node_a',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'prop-as',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'go_as_15',
        contextKey: 'ctx_1',
      },
    })
    expect(p01NormalEval.decision.mode).not.toBe('normal')
    expect(p01NormalEval.decision.preemptActiveObjective).toBe(true)
    expect(p01NormalEval.decision.selectedAnchorId).not.toBe('anchor_t_z')
    expect(p01NormalEval.decision.recommendedExplorationEdge).toBeUndefined()

    // 1b) P0-01 (bookmark pre-check residual): Active bookmark with missing Y (`X = 100/100, reserve = 5`),
    // anchor `A` covers `X`, anchor `T` covers ONLY unobserved `Y`.
    // Fatal bookmark round-trip `A -40-> S -0-> F -0-> B -60-> A` with `B -0-> T` MUST NOT be truncated by `T`!
    const p01BmPreState = createHomeostaticLogisticsState({
      mode: 'resume_frontier',
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 100, capacity: 100, safetyReserve: 5 }),
        makeVitalChannel({ channelId: 'unit_y:vital', ownerKey: 'unit_y', current: undefined, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_a_x', 'node_a', 'effect_verified', ['unit_x:vital']),
        makeRepeatableHealAnchor('anchor_t_y_only', 'node_t', 'effect_verified', ['unit_y:vital']),
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'go_as_40',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 40 }], [{ channelId: 'unit_x:vital', amount: 40 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-as40'],
        },
        makeDeterministicEdge({
          fromNode: 'node_s',
          toNode: 'node_f',
          actionSignature: 'go_sf_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_b',
          actionSignature: 'go_fb_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_b',
          toNode: 'node_a',
          actionSignature: 'go_ba_60',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 60 }], [{ channelId: 'unit_x:vital', amount: 60 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-ba60'],
        },
        makeDeterministicEdge({
          fromNode: 'node_b',
          toNode: 'node_t',
          actionSignature: 'go_bt_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_a',
          toNode: 'node_d',
          actionSignature: 'go_ad_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        makeDeterministicEdge({
          fromNode: 'node_d',
          toNode: 'node_a',
          actionSignature: 'go_da_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ],
      activeBookmark: {
        bookmarkId: 'bm_p01_y_only_t',
        campaignId: 'camp-p01',
        timelineEpoch: 0,
        parentGoalId: 'goal-p01',
        suspendedObjectiveId: 'obj-p01',
        linkedLeadIds: [],
        frontierNodeId: 'node_f',
        frontierFingerprint: 'node_f',
        triggerDeficitChannelIds: ['unit_x:vital'],
        originAnchorIds: ['anchor_a_x'],
        originAnchorNodeIds: ['node_a'],
        resumePredicates: [{ kind: 'scene_matches' as const, prefixOrExact: 'node_f' }],
        remainingActiveBudget: 10,
        progressEvidenceRefs: [],
        suspendedAtStep: 2,
        reason: 'resupply',
      },
    })
    const p01BmPreEval = evaluateHomeostaticLogistics(p01BmPreState, {
      currentNode: 'node_a',
      stepIndex: 5,
      nextFrontierPush: {
        optionId: 'push-fb-0',
        fromNode: 'node_f',
        toNode: 'node_b',
        actionSignature: 'go_fb_0',
        contextKey: 'ctx_1',
      },
    })
    expect(p01BmPreEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(p01BmPreEval.decision.safetyMargin).toBe('unknown')
    expect(p01BmPreEval.decision.recommendedExplorationEdge?.toNode).toBe('node_d')
    expect(p01BmPreEval.decision.recommendedExplorationEdge?.toNode).not.toBe('node_s')

    // 2) P0-02: Toll corridor + paid catalog shop.
    // X = 60/100 (reserve 10), currency = 1, `A -blocked(X:10, currency:1)-> S` (shop: currency 1 -> X +30),
    // sole exit `S -55-> W`. Arriving at S leaves currency = 0 -> shop unaffordable -> `60 - 10 - 55 = -5` vetoed!
    const buildTollShopState = (initialCurrency: number) => createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 60, capacity: 100, safetyReserve: 10 }),
        {
          channelId: 'party:currency',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'coins',
          estimate: { lower: initialCurrency, upper: initialCurrency, capacity: 99, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['ev-coin'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_s_toll',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_s' },
          interactionKey: 'buy_heal_s',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_buy_heal_x',
              consumes: [{ channelId: 'party:currency', amount: 1 }],
              produces: [{ channelId: 'unit_x:vital', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'repeatable',
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['ev-shop-s'],
        },
      ],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'pay_toll_as',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [
            [{ channelId: 'unit_x:vital', amount: 10 }, { channelId: 'party:currency', amount: 1 }],
            [{ channelId: 'unit_x:vital', amount: 10 }, { channelId: 'party:currency', amount: 1 }],
          ],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'blocked',
          prerequisites: [],
          evidenceRefs: ['ev-toll-as'],
        },
        {
          fromNode: 'node_s',
          toNode: 'node_w',
          actionSignature: 'exit_sw_55',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [
            [{ channelId: 'unit_x:vital', amount: 55 }],
            [{ channelId: 'unit_x:vital', amount: 55 }],
          ],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sw-55'],
        },
      ],
    })
    const tollBrokeEval = evaluateHomeostaticLogistics(buildTollShopState(1), {
      currentNode: 'node_a',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'prop-toll-as',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'pay_toll_as',
        contextKey: 'ctx_1',
      },
    })
    expect(tollBrokeEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(tollBrokeEval.decision.preemptActiveObjective).toBe(true)
    expect(tollBrokeEval.decision.recommendedExplorationEdge).toBeUndefined()

    // Positive control: with currency = 2, arrival at S retains currency = 1 so shop IS genuinely affordable!
    const tollAffordEval = evaluateHomeostaticLogistics(buildTollShopState(2), {
      currentNode: 'node_a',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'prop-toll-as',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'pay_toll_as',
        contextKey: 'ctx_1',
      },
    })
    expect(tollAffordEval.decision.mode).toBe('normal')
    expect(tollAffordEval.decision.preemptActiveObjective).toBe(false)
    expect(tollAffordEval.decision.safetyMargin).toBeCloseTo(0.4, 5)

    // 3) P0-03: Unanchored 2-node asymmetric world (`X = 60/100, reserve = 10`, NO anchors):
    // `A -10-> S`, `S -55-> A`. Real escape balance `60 - 10 - 55 = -5` MUST be detected & rejected
    // (never falling back to symmetric `60 - 10 - 10 = 40` and returning `normal`)!
    const asymRoomState = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 60, capacity: 100, safetyReserve: 10 }),
      ],
      anchors: [],
      routeEdges: [
        {
          fromNode: 'node_a',
          toNode: 'node_s',
          actionSignature: 'enter_as_10',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 10 }], [{ channelId: 'unit_x:vital', amount: 10 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'verified',
          prerequisites: [],
          evidenceRefs: ['ev-as-10'],
        },
        {
          fromNode: 'node_s',
          toNode: 'node_a',
          actionSignature: 'escape_sa_55',
          contextKey: 'ctx_1',
          traversalCount: 2,
          successfulArrivalCount: 2,
          durationSamples: [1, 1],
          resourceLossSamples: [[{ channelId: 'unit_x:vital', amount: 55 }], [{ channelId: 'unit_x:vital', amount: 55 }]],
          outcomeSamples: ['encounter', 'encounter'],
          reverseReachability: 'verified',
          prerequisites: [],
          evidenceRefs: ['ev-sa-55'],
        },
      ],
    })
    const asymRoomEval = evaluateHomeostaticLogistics(asymRoomState, {
      currentNode: 'node_a',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'prop-enter-as',
        fromNode: 'node_a',
        toNode: 'node_s',
        actionSignature: 'enter_as_10',
        contextKey: 'ctx_1',
      },
    })
    expect(asymRoomEval.decision.mode).toBe('conserve_and_seek_anchor')
    expect(asymRoomEval.decision.preemptActiveObjective).toBe(true)
    expect(asymRoomEval.decision.safetyMargin).toBeCloseTo(-0.15, 5)
    expect(asymRoomEval.decision.recommendedExplorationEdge).toBeUndefined()
  })

  it('final-p1-return-missing-measurement: keeps normal return-leg missing measurements undecided across full-capacity turn-2 re-evaluation without permanent markedInfeasible and resumes cleanly once measured (P1-01)', () => {
    // F (repeatable anchor covering X = 100/100) -0-> S -unmeasured(verified arrival)-> V -0-> F
    const returnUnmeasuredBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ channelId: 'unit_x:vital', ownerKey: 'unit_x', current: 100, capacity: 100, safetyReserve: 5 }),
      ],
      anchors: [
        makeRepeatableHealAnchor('anchor_f_x', 'node_f', 'effect_verified', ['unit_x:vital']),
      ],
      routeEdges: [
        makeDeterministicEdge({
          fromNode: 'node_f',
          toNode: 'node_s',
          actionSignature: 'go_fs_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
        {
          fromNode: 'node_s',
          toNode: 'node_v',
          actionSignature: 'go_sv_unmeasured',
          contextKey: 'ctx_1',
          traversalCount: 1,
          successfulArrivalCount: 1,
          durationSamples: [1],
          resourceLossSamples: [[]],
          lossMeasuredFlags: [false],
          outcomeSamples: ['clean'],
          reverseReachability: 'unknown',
          prerequisites: [],
          evidenceRefs: ['ev-sv-unmeasured'],
        },
        makeDeterministicEdge({
          fromNode: 'node_v',
          toNode: 'node_f',
          actionSignature: 'go_vf_0',
          contextKey: 'ctx_1',
          lossAmount: 0,
        }),
      ],
    })

    const turn1 = evaluateHomeostaticLogistics(returnUnmeasuredBase, {
      currentNode: 'node_f',
      stepIndex: 5,
      proposedAdvance: {
        optionId: 'prop-fs',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'go_fs_0',
        contextKey: 'ctx_1',
      },
    })
    expect(turn1.decision.mode).toBe('conserve_and_seek_anchor')
    expect(turn1.decision.logisticsCycleInfeasible).toBeUndefined()
    expect(turn1.state.activeBookmark).toBeDefined()
    expect(Object.values(turn1.state.cycleHistory).some(r => r.markedInfeasible)).toBe(false)

    // Turn 2 reusing Turn 1 state at full capacity MUST NOT write permanent `markedInfeasible = true`!
    const turn2 = evaluateHomeostaticLogistics(turn1.state, {
      currentNode: 'node_f',
      stepIndex: 6,
      proposedAdvance: {
        optionId: 'prop-fs',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'go_fs_0',
        contextKey: 'ctx_1',
      },
    })
    expect(turn2.decision.mode).toBe('conserve_and_seek_anchor')
    expect(turn2.decision.logisticsCycleInfeasible).toBeUndefined()
    expect(Object.values(turn2.state.cycleHistory).some(r => r.markedInfeasible)).toBe(false)

    // Turn 3: Once `S -> V` is measured with loss 0, the planner resumes `normal` cleanly!
    const afterMeasuredSv = recordRouteEdgeTraversal(turn2.state, {
      fromNode: 'node_s',
      toNode: 'node_v',
      actionSignature: 'go_sv_unmeasured',
      contextKey: 'ctx_1',
      durationCost: 1,
      resourceLosses: [{ channelId: 'unit_x:vital', amount: 0 }],
      outcome: 'clean',
    })
    const turn3 = evaluateHomeostaticLogistics(afterMeasuredSv, {
      currentNode: 'node_f',
      stepIndex: 7,
      proposedAdvance: {
        optionId: 'prop-fs',
        fromNode: 'node_f',
        toNode: 'node_s',
        actionSignature: 'go_fs_0',
        contextKey: 'ctx_1',
      },
    })
    expect(turn3.decision.mode).toBe('normal')
    expect(turn3.decision.preemptActiveObjective).toBe(false)
    expect(turn3.decision.logisticsCycleInfeasible).toBeUndefined()
  })

  it('final-p1-ledger-snapshot-worldline: isolates consecutive same-step same-item purchases via transition evidence (P1-02), preserves monotone usedCount with explicit zero baseline + cumulative catalog count (P1-03), snapshots omitted-zero limited conversions (P1-04), and aligns cross-epoch rollback across all ledgers (P1-05)', () => {
    // 1) P1-02: Same-step consecutive purchases of the SAME `maxUses = 2` item (`twin_1`):
    // Call 1 unreceipted (`10 -> 8`, `20 -> 50`) -> Call 2 receipt `R2` (`8 -> 6`, `50 -> 80`)
    // MUST record `successfulUses === 2` and `usedCount === 2` (quota exhausted)!
    const consecShopBase = createHomeostaticLogisticsState({
      channels: [
        makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'party:token_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 10, upper: 10, capacity: 99, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['init'],
          lastObservedAt: 0,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_consec_same_item',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop_consec' },
          interactionKey: 'buy_consec_item',
          preconditions: [],
          conversions: [
            {
              conversionId: 'twin_1',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 0,
          evidenceRefs: ['cat-consec'],
        },
      ],
    })
    const consecPost1 = observeAndDecayResourceChannels(consecShopBase, {
      stepIndex: 14,
      observations: [
        { channelId: 'party:token_stock', value: 8 },
        { channelId: 'unit_alpha:vital_channel', value: 50 },
      ],
    })
    const consecCall1 = adjudicateServiceAnchorInteraction(consecPost1, {
      anchorId: 'shop_consec_same_item',
      stepIndex: 14,
      interactionDispatched: true,
      executedConversionId: 'twin_1',
      beforeChannels: consecShopBase.channels,
      afterChannels: consecPost1.channels,
      confoundingEvents: [],
    })
    expect(consecCall1.anchor.successfulUses).toBe(1)
    expect(consecCall1.anchor.conversions[0]!.usedCount).toBe(1)

    const consecPost2 = observeAndDecayResourceChannels(consecCall1.state, {
      stepIndex: 14,
      observations: [
        { channelId: 'party:token_stock', value: 6 },
        { channelId: 'unit_alpha:vital_channel', value: 80 },
      ],
    })
    const consecCall2 = adjudicateServiceAnchorInteraction(consecPost2, {
      anchorId: 'shop_consec_same_item',
      stepIndex: 14,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R2',
        dispatchedActionKey: 'buy_consec_item',
        conversionId: 'twin_1',
      },
      beforeChannels: consecPost1.channels,
      afterChannels: consecPost2.channels,
      confoundingEvents: [],
    })
    expect(consecCall2.anchor.successfulUses).toBe(2)
    expect(consecCall2.anchor.conversions[0]!.usedCount).toBe(2)
    expect(consecCall2.anchor.conversions[0]!.usageEvents).toHaveLength(2)
    expect(consecCall2.anchor.verification).toBe('exhausted')

    // 2) P1-03: Explicit zero baseline (`maxUses = 3, baselineUsedCount = 0, usedCount = 0`)
    // -> catalog refresh `{ usedCount: 2 }` -> next-step real purchase with independent receipt `R3`
    // MUST yield `usedCount === 3` (NEVER regressing `2 -> 1`)!
    const monoZeroBase = createHomeostaticLogisticsState({
      timelineEpoch: 1,
      initialStep: 10,
      channels: [makeVitalChannel({ current: 40, capacity: 100 })],
      anchors: [
        {
          anchorId: 'vendor_mono_zero',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'vendor_m' },
          interactionKey: 'use_vendor_m',
          preconditions: [],
          conversions: [
            {
              conversionId: 'conv_mono_zero',
              consumes: [],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 3,
              baselineUsedCount: 0,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 10,
          evidenceRefs: ['ev-m0'],
        },
      ],
    })
    const monoCatalog2 = adjudicateServiceAnchorInteraction(monoZeroBase, {
      anchorId: 'vendor_mono_zero',
      interactionDispatched: true,
      interfaceOpened: true,
      observedConversions: [
        {
          conversionId: 'conv_mono_zero',
          consumes: [],
          produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
          requires: [],
          durationCost: 1,
          repeatability: 'limited',
          maxUses: 3,
          usedCount: 2,
        },
      ],
      beforeChannels: monoZeroBase.channels,
      afterChannels: monoZeroBase.channels,
      stepIndex: 15,
    })
    expect(monoCatalog2.anchor.conversions[0]!.usedCount).toBe(2)
    expect(monoCatalog2.anchor.conversions[0]!.baselineUsedCount).toBe(0)

    const monoPurchase3 = adjudicateServiceAnchorInteraction(monoCatalog2.state, {
      anchorId: 'vendor_mono_zero',
      interactionDispatched: true,
      dispatchReceipt: {
        dispatchedActionKey: 'use_vendor_m',
        receiptId: 'R_MONO_3',
        conversionId: 'conv_mono_zero',
      },
      beforeChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 40, capacity: 100 }),
      },
      afterChannels: {
        'unit_alpha:vital_channel': makeVitalChannel({ current: 70, capacity: 100 }),
      },
      stepIndex: 16,
    })
    expect(monoPurchase3.outcome).toBe('effect_verified_and_exhausted')
    expect(monoPurchase3.anchor.conversions[0]!.usedCount).toBe(3)
    expect(monoPurchase3.anchor.verification).toBe('exhausted')

    // 3) P1-04: Known `maxUses = 1` limited item with omitted `usedCount` -> capture checkpoint at step 14
    // BEFORE purchase -> commit `R1` at step 14 -> restore checkpoint -> all counts strictly 0!
    const omittedZeroBase = createHomeostaticLogisticsState({
      timelineEpoch: 0,
      initialStep: 14,
      channels: [
        makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'party:token_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 10, upper: 10, capacity: 99, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['init'],
          lastObservedAt: 14,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_omitted_zero',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop_oz' },
          interactionKey: 'buy_oz',
          preconditions: [],
          conversions: [
            {
              conversionId: 'item_oz_1',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 1,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 14,
          evidenceRefs: ['ev-oz'],
        },
      ],
    })
    const omittedCp14 = captureLogisticsCheckpoint(omittedZeroBase, {
      checkpointId: 'cp_oz_14',
      stepIndex: 14,
    })
    const ozPost14 = observeAndDecayResourceChannels(omittedCp14, {
      stepIndex: 14,
      observations: [
        { channelId: 'party:token_stock', value: 8 },
        { channelId: 'unit_alpha:vital_channel', value: 50 },
      ],
    })
    const ozBought14 = adjudicateServiceAnchorInteraction(ozPost14, {
      anchorId: 'shop_omitted_zero',
      stepIndex: 14,
      interactionDispatched: true,
      dispatchReceipt: {
        receiptId: 'R1_OZ',
        dispatchedActionKey: 'buy_oz',
        conversionId: 'item_oz_1',
      },
      beforeChannels: omittedCp14.channels,
      afterChannels: ozPost14.channels,
      confoundingEvents: [],
    })
    expect(ozBought14.anchor.successfulUses).toBe(1)
    expect(ozBought14.anchor.conversions[0]!.usedCount).toBe(1)
    expect(ozBought14.anchor.verification).toBe('exhausted')

    const ozRestored14 = reconcileLogisticsTimelineEpoch(ozBought14.state, {
      timelineEpoch: 0,
      checkpointId: 'cp_oz_14',
    })
    const ozRestoredAnchor = ozRestored14.anchors.shop_omitted_zero!
    expect(ozRestoredAnchor.successfulUses).toBe(0)
    expect(ozRestoredAnchor.processedReceiptEvents).toBeUndefined()
    expect(ozRestoredAnchor.conversions[0]!.usedCount).toBe(0)
    expect(ozRestoredAnchor.conversions[0]!.usageEvents).toBeUndefined()
    expect(ozRestoredAnchor.verification).toBe('interface_verified')

    // 4) P1-05: Multi-epoch restore consistency (`Epoch 0 step 14 R1 -> Epoch 1 restoredStep=14 -> Epoch 2 epoch-only`)
    // Conversion `usageEvents`, anchor `successfulUseEvents`, `processedReceiptEvents`, and `verification`
    // MUST stay strictly synchronized (and Epoch-1 events rolled back together on Epoch-2 epoch-only restore)!
    const epoch1Restored = reconcileLogisticsTimelineEpoch(ozBought14.state, {
      timelineEpoch: 1,
      restoredStep: 14,
    })
    expect(epoch1Restored.anchors.shop_omitted_zero!.successfulUses).toBe(1)
    expect(epoch1Restored.anchors.shop_omitted_zero!.conversions[0]!.usedCount).toBe(1)

    const epoch2Restored = reconcileLogisticsTimelineEpoch(epoch1Restored, {
      timelineEpoch: 2,
    })
    const e2Anchor = epoch2Restored.anchors.shop_omitted_zero!
    expect(e2Anchor.successfulUses).toBe(1)
    expect(e2Anchor.processedReceiptEvents).toHaveLength(1)
    expect(e2Anchor.processedReceiptEvents?.[0]?.receiptId).toBe('R1_OZ')
    expect(e2Anchor.successfulUseEvents).toHaveLength(1)
    expect(e2Anchor.conversions[0]!.usedCount).toBe(1)
    expect(e2Anchor.conversions[0]!.usageEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 14, receiptId: 'R1_OZ' },
    ])
    expect(e2Anchor.verification).toBe('exhausted')

    // Verify Epoch-1 purchase IS rolled back across all ledgers together on Epoch-2 epoch-only restore
    // while Epoch-0 purchase survives across all ledgers together!
    const multiEpochShopBase = createHomeostaticLogisticsState({
      timelineEpoch: 0,
      initialStep: 14,
      channels: [
        makeVitalChannel({ current: 20, capacity: 100, safetyReserve: 5 }),
        {
          channelId: 'party:token_stock',
          ownerKey: 'party',
          role: 'stock',
          unitKey: 'tokens',
          estimate: { lower: 10, upper: 10, capacity: 99, confidence: 1 },
          refreshScope: 'persistent',
          depletionEffect: 'reduced_options',
          evidenceRefs: ['init'],
          lastObservedAt: 14,
        },
      ],
      anchors: [
        {
          anchorId: 'shop_multi_epoch',
          verification: 'interface_verified',
          availability: 'repeatable',
          scope: { sceneKey: 'node_shop_me' },
          interactionKey: 'buy_me',
          preconditions: [],
          conversions: [
            {
              conversionId: 'item_me_2',
              consumes: [{ channelId: 'party:token_stock', amount: 2 }],
              produces: [{ channelId: 'unit_alpha:vital_channel', amount: 30 }],
              requires: [],
              durationCost: 1,
              repeatability: 'limited',
              maxUses: 2,
              usedCount: 0,
            },
          ],
          successfulUses: 0,
          failedUses: 0,
          lastVerifiedAt: 14,
          evidenceRefs: ['ev-me'],
        },
      ],
    })
    const mePost0 = observeAndDecayResourceChannels(multiEpochShopBase, {
      stepIndex: 14,
      observations: [
        { channelId: 'party:token_stock', value: 8 },
        { channelId: 'unit_alpha:vital_channel', value: 50 },
      ],
    })
    const meBuy0 = adjudicateServiceAnchorInteraction(mePost0, {
      anchorId: 'shop_multi_epoch',
      stepIndex: 14,
      interactionDispatched: true,
      dispatchReceipt: { receiptId: 'R_E0', dispatchedActionKey: 'buy_me', conversionId: 'item_me_2' },
      beforeChannels: multiEpochShopBase.channels,
      afterChannels: mePost0.channels,
      confoundingEvents: [],
    })
    const meEpoch1 = reconcileLogisticsTimelineEpoch(meBuy0.state, {
      timelineEpoch: 1,
      restoredStep: 14,
    })
    const mePost1 = observeAndDecayResourceChannels(meEpoch1, {
      stepIndex: 15,
      observations: [
        { channelId: 'party:token_stock', value: 6 },
        { channelId: 'unit_alpha:vital_channel', value: 80 },
      ],
    })
    const meBuy1 = adjudicateServiceAnchorInteraction(mePost1, {
      anchorId: 'shop_multi_epoch',
      stepIndex: 15,
      interactionDispatched: true,
      dispatchReceipt: { receiptId: 'R_E1', dispatchedActionKey: 'buy_me', conversionId: 'item_me_2' },
      beforeChannels: meEpoch1.channels,
      afterChannels: mePost1.channels,
      confoundingEvents: [],
    })
    expect(meBuy1.anchor.successfulUses).toBe(2)
    expect(meBuy1.anchor.conversions[0]!.usedCount).toBe(2)
    expect(meBuy1.anchor.verification).toBe('exhausted')

    const meEpoch2 = reconcileLogisticsTimelineEpoch(meBuy1.state, {
      timelineEpoch: 2,
    })
    const meE2Anchor = meEpoch2.anchors.shop_multi_epoch!
    expect(meE2Anchor.successfulUses).toBe(1)
    expect(meE2Anchor.processedReceiptEvents?.map(e => e.receiptId)).toEqual(['R_E0'])
    expect(meE2Anchor.successfulUseEvents?.map(e => e.receiptId)).toEqual(['R_E0'])
    expect(meE2Anchor.conversions[0]!.usedCount).toBe(1)
    expect(meE2Anchor.conversions[0]!.usageEvents).toEqual([
      { timelineEpoch: 0, stepIndex: 14, receiptId: 'R_E0' },
    ])
    expect(meE2Anchor.verification).toBe('effect_verified')
  })
})
