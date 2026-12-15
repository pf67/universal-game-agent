import type {
  ArbitrationCandidateProposal,
  CampaignCoordinatorState,
  ObjectiveArbitrationLayer,
} from '../campaign/campaign-coordinator'
import type { RunPolicy } from '../contracts/knowledge-pack'
import type {
  AtomicSurfaceObservation,
  AtomicUiAction,
  OfflineEvaluatedState,
} from '../contracts/surface'
import type { AtomicDecisionPayload } from '../contracts/trace'
import type { PromptRenderMode } from '../contracts/tuning'
import type {
  EpistemicEscalationPermit,
  EpistemicHypothesis,
  EpistemicImpasseCategory,
  ObservableSignal as EpistemicObservableSignal,
  EpistemicProbeActionOp,
  EpistemicRequest,
  EpistemicCapability as EpistemicSandboxCapability,
  EpistemicPolicy as EpistemicSandboxPolicy,
  OpaqueEpistemicToolReceipt,
  RegisteredObstacleAffordance,
} from '../epistemic/epistemic-contracts'
import type {
  AuthoritativeObservationSnapshot,
  CandidateGroundedQueryTerm,
  EpistemicSupervisor,
  TrustedObservedEvidenceRecord,
} from '../epistemic/epistemic-supervisor'
import type {
  AdjudicateServiceInteractionParams,
  AdjudicateServiceInteractionResult,
  ResourceChannelObservationInput,
} from '../logistics/homeostatic-logistics-planner'
import type {
  HomeostaticLogisticsState,
  LogisticsDecision,
  ResourceAmount,
  ServiceAdjudicationConfoundingEvent,
  StepResourceEventInput,
  VerifiedServiceAnchor,
} from '../logistics/logistics-contracts'
import type { GenericEntityTableState } from '../memory/entity-table'
import type { UnifiedStateGraph } from '../memory/state-graph'
import type { GenericVisualPlaceMemory } from '../memory/visual-place-memory'
import type { ObjectiveNode } from '../objectives/objective-tree'
import type { SemanticPredicate, SemanticPredicateContext } from '../objectives/predicates'
import type {
  AgentPreparedToolCall,
  AgentToolAdapterRegistration,
  AgentToolDispatchReceipt,
} from '../registry/tool-contract'

import { resolveEpistemicPolicy } from '../contracts/knowledge-pack'
import { isPromptModeV32OrNewer } from '../contracts/tuning'
import {
  isStrongObservableSignal as isStrongEpistemicObservableSignal,
  resolveEpistemicPolicy as resolveEpistemicSandboxPolicy,
} from '../epistemic/epistemic-contracts'
import {
  createTrustedObservedEvidenceFromSurface,
  isBlankCaptureObservation,
} from '../epistemic/epistemic-supervisor'
import {
  adjudicateServiceAnchorInteraction,
  evaluateHomeostaticLogistics,
  getAnchorNodeId,
  observeAndDecayResourceChannels,
  recordRouteEdgeTraversal,
  syncDirectedTopologyFromStateGraph,
  syncDirectedTopologyFromVisualPlaceMemory,
} from '../logistics/homeostatic-logistics-planner'
import {
  buildHudResourceChannelObservations,
  resolveGenericHudResourceMetadata,
} from '../logistics/hud-resource-projector'
import {
  entriesOwnRecord,
  getOwnRecordValue,
  valuesOwnRecord,
} from '../logistics/logistics-contracts'
import { normalizeEntityKey } from '../memory/entity-table'
import { agentToolCapability } from '../registry/tool-contract'

/**
 * Pure structural interface satisfied by host autonomous web-search adapters
 * without introducing Node runtime imports in Core (`I3 = 0`).
 */
export interface EpistemicSearchToolAdapter {
  readonly componentId?: string
  search: (
    params: {
      permit: EpistemicEscalationPermit
      request: EpistemicRequest
      currentStep?: number
      responseTimelineId?: string
      responseTimelineEpoch?: number
    },
    signal?: AbortSignal,
  ) => Promise<{
    readonly receipt: OpaqueEpistemicToolReceipt
    readonly telemetry?: unknown
  }>
}

/**
 * Pure structural interface satisfied by host online mentor adapters
 * without introducing Node runtime imports in Core (`I3 = 0`).
 */
export interface EpistemicMentorToolAdapter {
  readonly componentId?: string
  readonly model?: string
  consult: (params: {
    permit: EpistemicEscalationPermit
    request: EpistemicRequest
    currentStep?: number
    responseTimelineId?: string
    responseTimelineEpoch?: number
    visualEvidence?: unknown
    signal?: AbortSignal
  }) => Promise<{
    readonly receipt: OpaqueEpistemicToolReceipt
    readonly skippedReason?: string
  }>
}

export interface LogisticsResourceObservationBundle {
  observations?: readonly ResourceChannelObservationInput[]
  events?: readonly StepResourceEventInput[]
  serviceInteraction?: Omit<AdjudicateServiceInteractionParams, 'beforeChannels' | 'afterChannels' | 'stepIndex'>
}

export type LogisticsResourceObserver = (info: {
  observation: AtomicSurfaceObservation
  entityTable: GenericEntityTableState
  currentSceneKey?: string
  stepIndex: number
  phase: 'before' | 'after' | 'micro_step'
  logisticsState: HomeostaticLogisticsState
}) => LogisticsResourceObservationBundle | undefined

export type EpistemicVisualEvidenceProvider = (info: {
  observation: AtomicSurfaceObservation
  request: EpistemicRequest
  stepIndex: number
}) => Promise<unknown> | unknown

const LOGISTICS_PREEMPTING_MODES = new Set<LogisticsDecision['mode']>([
  'emergency_survival',
  'return_to_service',
  'service_interaction',
  'conserve_and_seek_anchor',
])

export function isLogisticsDecisionPreempting(decision: LogisticsDecision | undefined): boolean {
  if (!decision || decision.shadowOnly)
    return false
  return decision.preemptActiveObjective || LOGISTICS_PREEMPTING_MODES.has(decision.mode)
}

/**
 * Single authoritative bypass-blocking guard (`M13-Int` §2):
 * Returns `true` whenever terminal recovery, emergency survival risk, or locked resupply /
 * conserve-and-seek preemption is active — unconditionally blocking Short-Circuit, Auto-Skill,
 * and Fast-Path reflex bypasses in Stage 3 & Stage 4.
 */
export function isHomeostaticOrTerminalBypassBlocked(params: {
  activeLayer?: ObjectiveArbitrationLayer
  pendingPostDefeatReorg?: boolean
  pendingCampaignRecoveryFailureEvidence?: boolean
  lastLogisticsDecision?: LogisticsDecision
  entityTable?: GenericEntityTableState
}): boolean {
  if (params.pendingPostDefeatReorg || params.pendingCampaignRecoveryFailureEvidence)
    return true
  if (
    params.activeLayer === 'terminal_recovery'
    || params.activeLayer === 'emergency_survival'
    || params.activeLayer === 'locked_logistics'
  ) {
    return true
  }
  if (isLogisticsDecisionPreempting(params.lastLogisticsDecision))
    return true

  if (params.entityTable) {
    for (const rec of Object.values(params.entityTable.entities)) {
      const worldBag = rec.worldObservedAttrs ?? (rec.inferredAttrs === undefined ? rec.attrs : undefined)
      if (!worldBag)
        continue
      const hpRatio = worldBag.hpRatio ?? worldBag.hpratio
      const hp = worldBag.hp ?? worldBag.currentValue ?? worldBag.currentvalue
      const required = worldBag.requiredForSurvival ?? worldBag.requiredforsurvival
      const supplyCount = worldBag.supplyCount ?? worldBag.supplycount
      if (
        (typeof hpRatio === 'number' && Number.isFinite(hpRatio) && hpRatio <= 0.25)
        || (typeof hp === 'number' && Number.isFinite(hp) && hp <= 0 && required === true)
        || (typeof supplyCount === 'number' && Number.isFinite(supplyCount) && supplyCount <= 0 && required === true)
      ) {
        return true
      }
    }
  }
  return false
}

/**
 * Extracts generic, game-agnostic numeric resource channel observations from `entityTable`,
 * `campaignState.resources`, and an optional caller-supplied `logisticsResourceObserver`.
 */
export function extractGenericResourceObservationsFromRuntime(params: {
  observation: AtomicSurfaceObservation
  entityTable: GenericEntityTableState
  campaignState: CampaignCoordinatorState
  logisticsState: HomeostaticLogisticsState
  currentSceneKey?: string
  stepIndex: number
  phase: 'before' | 'after' | 'micro_step'
  campaignEnabled?: boolean
  requireFreshObservation?: boolean
  observer?: LogisticsResourceObserver
}): {
  observations: ResourceChannelObservationInput[]
  events: StepResourceEventInput[]
  serviceInteraction?: Omit<AdjudicateServiceInteractionParams, 'beforeChannels' | 'afterChannels' | 'stepIndex'>
} {
  const obsByChannel = new Map<string, ResourceChannelObservationInput>()
  const events: StepResourceEventInput[] = []
  const evidenceRef = `obs:${params.observation.surfaceHash}:s${params.stepIndex}:${params.phase}`
  const requireFresh = params.requireFreshObservation === true || params.phase === 'micro_step'
  const semantic = params.observation.layerV2?.semantic

  // 1. Directly parse fresh world semantic probes on `params.observation.layerV2?.semantic`
  //    so micro-steps and live campaign frames NEVER reuse stale cached values with forged evidence refs (`P0-02` + `P1-01`).
  const directResourceProbes = new Map<string, { current?: number, lower?: number, upper?: number, capacity?: number }>()
  const directEntityProbes = new Map<string, Record<string, number | boolean>>()
  if (semantic) {
    for (const [rawKey, rawVal] of Object.entries(semantic)) {
      const key = rawKey.trim()
      if (!key)
        continue
      const resMatch = key.match(/^resource:([\w-]+)(?:\.(current|upper|lower|capacity))?$/i)
      if (resMatch && typeof rawVal === 'number' && Number.isFinite(rawVal)) {
        const cid = resMatch[1]!.toLowerCase()
        const field = (resMatch[2] ?? 'current').toLowerCase() as 'current' | 'upper' | 'lower' | 'capacity'
        const bucket = directResourceProbes.get(cid) ?? {}
        bucket[field] = rawVal
        directResourceProbes.set(cid, bucket)
        continue
      }
      const entMatch = key.match(/^entity:([^.@]+)(?:@[^.]+)?\.(\w+)$/i)
      if (entMatch && (typeof rawVal === 'number' || typeof rawVal === 'boolean')) {
        if (typeof rawVal === 'number' && !Number.isFinite(rawVal))
          continue
        const ek = normalizeEntityKey(entMatch[1]!)
        const attr = entMatch[2]!.trim().toLowerCase()
        const bucket = directEntityProbes.get(ek) ?? {}
        bucket[attr] = rawVal
        directEntityProbes.set(ek, bucket)
      }
    }
  }

  for (const [cid, probe] of directResourceProbes.entries()) {
    const existing = getOwnRecordValue(params.logisticsState.channels, cid)
    const coordCh = params.campaignState.resources.find(ch => ch.channelId.trim().toLowerCase() === cid)
    const genericMeta = resolveGenericHudResourceMetadata(cid)
    const hasVal = probe.current !== undefined || probe.lower !== undefined || probe.upper !== undefined
    if (!hasVal)
      continue
    const low = probe.lower ?? probe.current ?? probe.upper!
    const high = probe.upper ?? probe.current ?? probe.lower!
    const cap = probe.capacity ?? existing?.estimate?.capacity ?? coordCh?.estimate?.capacity
    obsByChannel.set(existing?.channelId ?? coordCh?.channelId ?? cid, {
      channelId: existing?.channelId ?? coordCh?.channelId ?? cid,
      ownerKey: existing?.ownerKey ?? coordCh?.ownerKey ?? cid,
      role: existing?.role ?? coordCh?.role ?? genericMeta?.role ?? 'survival',
      lower: Math.min(low, high),
      upper: Math.max(low, high),
      ...(cap !== undefined ? { capacity: cap } : {}),
      confidence: 1,
      refreshScope: existing?.refreshScope ?? coordCh?.refreshScope ?? genericMeta?.refreshScope ?? 'service',
      depletionEffect: existing?.depletionEffect ?? coordCh?.depletionEffect ?? genericMeta?.depletionEffect ?? 'terminal_risk',
      evidenceRef,
    })
  }

  if (!requireFresh) {
    for (const ch of params.campaignState.resources) {
      if (!ch.estimate || obsByChannel.has(ch.channelId))
        continue
      const existing = getOwnRecordValue(params.logisticsState.channels, ch.channelId)
      const chObservedNow = ch.lastObservedAt === params.stepIndex
      obsByChannel.set(ch.channelId, {
        channelId: ch.channelId,
        ownerKey: existing?.ownerKey ?? ch.ownerKey,
        role: existing?.role ?? ch.role,
        lower: ch.estimate.lower,
        upper: ch.estimate.upper,
        ...(ch.estimate.capacity !== undefined ? { capacity: ch.estimate.capacity } : {}),
        confidence: ch.estimate.confidence,
        refreshScope: existing?.refreshScope ?? ch.refreshScope,
        depletionEffect: existing?.depletionEffect ?? ch.depletionEffect,
        ...(chObservedNow ? { evidenceRef } : {}),
      })
    }
  }

  const hasConfiguredLogisticsModel = valuesOwnRecord(params.logisticsState.channels).length > 0
    || valuesOwnRecord(params.logisticsState.anchors).length > 0
    || valuesOwnRecord(params.logisticsState.fieldConversions).length > 0
    || Boolean(params.observer)
    || params.campaignEnabled === true

  const ingestEntityBag = (rawKey: string, bag: Record<string, unknown>, isFreshNow: boolean) => {
    const getNum = (k: string): number | undefined => {
      const val = bag[k] ?? bag[k.toLowerCase()]
      return typeof val === 'number' && Number.isFinite(val) ? val : undefined
    }
    const hp = getNum('hp')
    const maxHp = getNum('maxHp') ?? getNum('capacity')
    const hpRatio = getNum('hpRatio')
    const currentValue = getNum('currentValue')
    const energy = getNum('energy') ?? getNum('stamina')
    const maxEnergy = getNum('maxEnergy') ?? getNum('maxStamina') ?? getNum('capacity')
    const supplyCount = getNum('supplyCount')

    const normalizedKey = normalizeEntityKey(rawKey)
    const directExisting = getOwnRecordValue(params.logisticsState.channels, rawKey)
      ?? getOwnRecordValue(params.logisticsState.channels, normalizedKey)
      ?? getOwnRecordValue(params.logisticsState.channels, `${normalizedKey}:survival`)
      ?? (normalizedKey.startsWith('resource_channel_')
        ? getOwnRecordValue(params.logisticsState.channels, normalizedKey.slice('resource_channel_'.length))
        : undefined)

    if (hp !== undefined || hpRatio !== undefined) {
      const hasKnownBound = maxHp !== undefined || hpRatio !== undefined || directExisting?.estimate?.capacity !== undefined
      if (directExisting || (hasConfiguredLogisticsModel && hasKnownBound)) {
        const channelId = directExisting?.channelId ?? `${normalizedKey}:survival`
        const resolvedCap = maxHp ?? directExisting?.estimate?.capacity ?? (hpRatio !== undefined ? 100 : undefined)
        const resolvedVal = hp !== undefined
          ? hp
          : Math.max(0, Math.round((hpRatio ?? 0) * (resolvedCap ?? 100) * 100) / 100)
        if (!obsByChannel.has(channelId)) {
          obsByChannel.set(channelId, {
            channelId,
            ownerKey: directExisting?.ownerKey ?? normalizedKey,
            role: directExisting?.role ?? 'survival',
            value: resolvedVal,
            ...(resolvedCap !== undefined ? { capacity: resolvedCap } : {}),
            refreshScope: directExisting?.refreshScope ?? 'service',
            depletionEffect: directExisting?.depletionEffect ?? 'terminal_risk',
            ...(isFreshNow ? { evidenceRef } : {}),
          })
        }
      }
    }
    else if (energy !== undefined && (directExisting || (hasConfiguredLogisticsModel && maxEnergy !== undefined))) {
      const channelId = directExisting?.channelId ?? `${normalizedKey}:action_budget`
      const resolvedCap = maxEnergy ?? directExisting?.estimate?.capacity
      if (!obsByChannel.has(channelId)) {
        obsByChannel.set(channelId, {
          channelId,
          ownerKey: directExisting?.ownerKey ?? normalizedKey,
          role: directExisting?.role ?? 'action',
          value: energy,
          ...(resolvedCap !== undefined ? { capacity: resolvedCap } : {}),
          refreshScope: directExisting?.refreshScope ?? 'service',
          depletionEffect: directExisting?.depletionEffect ?? 'action_disabled',
          ...(isFreshNow ? { evidenceRef } : {}),
        })
      }
    }
    else if (currentValue !== undefined && directExisting) {
      const channelId = directExisting.channelId
      const resolvedCap = maxHp ?? directExisting.estimate?.capacity
      if (!obsByChannel.has(channelId)) {
        obsByChannel.set(channelId, {
          channelId,
          ownerKey: directExisting.ownerKey ?? normalizedKey,
          role: directExisting.role,
          value: currentValue,
          ...(resolvedCap !== undefined ? { capacity: resolvedCap } : {}),
          refreshScope: directExisting.refreshScope,
          depletionEffect: directExisting.depletionEffect,
          ...(isFreshNow ? { evidenceRef } : {}),
        })
      }
    }
    else if (supplyCount !== undefined && directExisting) {
      const channelId = directExisting.channelId
      const resolvedCap = maxHp ?? directExisting.estimate?.capacity
      if (!obsByChannel.has(channelId)) {
        obsByChannel.set(channelId, {
          channelId,
          ownerKey: directExisting.ownerKey ?? normalizedKey,
          role: directExisting.role,
          value: supplyCount,
          ...(resolvedCap !== undefined ? { capacity: resolvedCap } : {}),
          refreshScope: directExisting.refreshScope,
          depletionEffect: directExisting.depletionEffect,
          ...(isFreshNow ? { evidenceRef } : {}),
        })
      }
    }
  }

  for (const [ek, bag] of directEntityProbes.entries()) {
    ingestEntityBag(ek, bag, true)
  }

  for (const rec of Object.values(params.entityTable.entities)) {
    const worldBag = rec.worldObservedAttrs ?? (rec.inferredAttrs === undefined ? rec.attrs : undefined)
    if (!worldBag)
      continue
    const isFreshRecord = rec.updatedAtStep === params.stepIndex
      && Object.values(rec.worldObservedMeta ?? rec.attributeMeta ?? {}).some(
        m => m.origin === 'world_observed'
          && m.observedAtStep === params.stepIndex
          && (params.phase !== 'micro_step' || m.observedPhase === 'after'),
      )
    if (requireFresh && !isFreshRecord)
      continue
    ingestEntityBag(rec.entityKey, worldBag, isFreshRecord)
  }

  // `M14-1A`: Generic HUD numeric resource projection from `visibleTextBlocks`, OCR blocks,
  // and non-navigation UI elements — works seamlessly in Stage 2, Stage 6, AND live micro-step
  // interruption checks even when the driver emits no explicit `layerV2.semantic` probes!
  const hudProjected = buildHudResourceChannelObservations({
    observation: params.observation,
    stepIndex: params.stepIndex,
    phase: params.phase,
    existingChannels: params.logisticsState.channels,
  })
  const hasExplicitEntitySurvival = directEntityProbes.size > 0
    && [...obsByChannel.values()].some(ch => ch.role === 'survival' || ch.depletionEffect === 'terminal_risk')
  for (const hudObs of hudProjected) {
    if (obsByChannel.has(hudObs.channelId))
      continue
    // Avoid duplicating generic bare `hp` when an explicit `entity:*` survival probe already tracks HP on the same frame
    if (hudObs.channelId === 'hp' && hasExplicitEntitySurvival)
      continue
    obsByChannel.set(hudObs.channelId, hudObs)
  }

  let serviceInteraction: LogisticsResourceObservationBundle['serviceInteraction']
  if (params.observer) {
    const custom = params.observer({
      observation: params.observation,
      entityTable: params.entityTable,
      currentSceneKey: params.currentSceneKey,
      stepIndex: params.stepIndex,
      phase: params.phase,
      logisticsState: params.logisticsState,
    })
    if (custom?.observations) {
      for (const item of custom.observations)
        obsByChannel.set(item.channelId, item)
    }
    if (custom?.events)
      events.push(...custom.events)
    if (custom?.serviceInteraction)
      serviceInteraction = custom.serviceInteraction
  }

  return {
    observations: [...obsByChannel.values()],
    events,
    serviceInteraction,
  }
}

export function syncAndEvaluateRuntimeLogistics(params: {
  logisticsState: HomeostaticLogisticsState
  stateGraph: UnifiedStateGraph
  placeMemory: GenericVisualPlaceMemory
  observation: AtomicSurfaceObservation
  entityTable: GenericEntityTableState
  campaignState: CampaignCoordinatorState
  activeObjective?: ObjectiveNode
  currentNode?: string
  stepIndex: number
  predicateCtx?: SemanticPredicateContext
  observer?: LogisticsResourceObserver
}): {
  state: HomeostaticLogisticsState
  decision: LogisticsDecision
} {
  let working = params.logisticsState
  const orderedGraphTransitions: Array<{
    fromSceneKey: string
    actionSignature: string
    toSceneKey: string
    count: number
    lastStep: number
  }> = []
  for (const [fromSceneKey, node] of Object.entries(params.stateGraph.nodes)) {
    for (const [actionSignature, destMap] of Object.entries(node.transitions)) {
      for (const edge of Object.values(destMap)) {
        if (edge.count > 0 && edge.toSceneKey && edge.toSceneKey !== fromSceneKey) {
          orderedGraphTransitions.push({
            fromSceneKey,
            actionSignature,
            toSceneKey: edge.toSceneKey,
            count: edge.count,
            lastStep: edge.lastStep,
          })
        }
      }
    }
  }
  orderedGraphTransitions.sort((a, b) =>
    (a.lastStep - b.lastStep)
    || a.fromSceneKey.localeCompare(b.fromSceneKey)
    || a.actionSignature.localeCompare(b.actionSignature)
    || a.toSceneKey.localeCompare(b.toSceneKey),
  )
  if (orderedGraphTransitions.length > 0) {
    working = syncDirectedTopologyFromStateGraph(working, params.stateGraph, undefined, {
      orderedTransitions: orderedGraphTransitions,
    })
  }

  const orderedVisualTransitions: Array<{
    fromPlaceId: string
    actionKey: string
    toPlaceId: string
    count: number
    lastStep: number
  }> = []
  for (const anchor of params.placeMemory.anchors) {
    for (const [actionKey, destMap] of Object.entries(anchor.transitions ?? {})) {
      for (const edge of Object.values(destMap)) {
        if (edge.count > 0 && anchor.placeId && edge.toPlaceId && edge.toPlaceId !== anchor.placeId) {
          orderedVisualTransitions.push({
            fromPlaceId: anchor.placeId,
            actionKey,
            toPlaceId: edge.toPlaceId,
            count: edge.count,
            lastStep: edge.lastStep,
          })
        }
      }
    }
  }
  orderedVisualTransitions.sort((a, b) =>
    (a.lastStep - b.lastStep)
    || a.fromPlaceId.localeCompare(b.fromPlaceId)
    || a.actionKey.localeCompare(b.actionKey)
    || a.toPlaceId.localeCompare(b.toPlaceId),
  )
  if (orderedVisualTransitions.length > 0) {
    working = syncDirectedTopologyFromVisualPlaceMemory(working, params.placeMemory, undefined, {
      orderedTransitions: orderedVisualTransitions,
    })
  }

  const extracted = extractGenericResourceObservationsFromRuntime({
    observation: params.observation,
    entityTable: params.entityTable,
    campaignState: params.campaignState,
    logisticsState: working,
    currentSceneKey: params.currentNode,
    stepIndex: params.stepIndex,
    phase: 'before',
    campaignEnabled: true,
    observer: params.observer,
  })

  if (extracted.observations.length > 0 || extracted.events.length > 0 || valuesOwnRecord(working.channels).length > 0) {
    working = observeAndDecayResourceChannels(working, {
      stepIndex: params.stepIndex,
      observations: extracted.observations,
      ...(extracted.events.length > 0 ? { events: extracted.events } : {}),
    })
  }

  const currentNode = params.currentNode?.trim() || params.observation.layerV2?.sceneKey?.trim() || 'node:unknown'
  const activeObj = params.activeObjective
  const isMaintenanceObj = activeObj?.goalRole === 'maintenance'
    || Boolean(activeObj?.objectiveId.startsWith('logistics-homeostatic-'))
    || Boolean(activeObj?.objectiveId.startsWith('survival-'))

  const frontierContext = activeObj && !isMaintenanceObj
    ? {
        campaignId: params.campaignState.campaignId,
        timelineEpoch: params.campaignState.timelineEpoch,
        parentGoalId: `campaign-root:${params.campaignState.campaignId}`,
        activeObjectiveId: activeObj.objectiveId,
        frontierFingerprint: currentNode,
        resumePredicates: activeObj.resumePredicates ?? [],
        remainingActiveBudget: Math.max(1, activeObj.maxStepsBudget - activeObj.stepsSpent),
        progressEvidenceRefs: [`step:${params.stepIndex}`],
      }
    : undefined

  const evaluated = evaluateHomeostaticLogistics(working, {
    currentNode,
    stepIndex: params.stepIndex,
    ...(frontierContext ? { frontierContext } : {}),
    ...(params.predicateCtx ? { predicateCtx: params.predicateCtx } : {}),
  })

  return {
    state: evaluated.state,
    decision: evaluated.decision,
  }
}

/**
 * Translates a live `HomeostaticLogisticsPlanner` `LogisticsDecision` into unified
 * 7-level `ArbitrationCandidateProposal`s (Layer 3 `emergency_survival` or Layer 4 `locked_logistics`).
 */
export function deriveLogisticsArbitrationProposals(params: {
  decision: LogisticsDecision | undefined
  logisticsState: HomeostaticLogisticsState
  entityTable: GenericEntityTableState
  campaignState: CampaignCoordinatorState
  stepIndex: number
}): ArbitrationCandidateProposal[] {
  const { decision, logisticsState, entityTable, campaignState, stepIndex } = params
  if (!decision || decision.shadowOnly)
    return []

  const isEmergency = decision.mode === 'emergency_survival'
  const isLockedResupply = !isEmergency && decision.preemptActiveObjective && (
    decision.mode === 'return_to_service'
    || decision.mode === 'service_interaction'
    || decision.mode === 'conserve_and_seek_anchor'
  )
  if (!isEmergency && !isLockedResupply)
    return []

  // `M13-Int-FINAL P1-01`: When auto-registered survival channels exist without any discovered
  // service anchors yet, do NOT lock healthy (`> 25%` and above reserve) exploration into
  // `conserve_and_seek_anchor`; only preempt once survival actually drops below reserve/threshold
  // (or once an anchor/route model is known).
  if (
    decision.mode === 'conserve_and_seek_anchor'
    && valuesOwnRecord(logisticsState.anchors).length === 0
  ) {
    const survivalChannels = valuesOwnRecord(logisticsState.channels).filter(
      ch => ch.role === 'survival' || ch.depletionEffect === 'terminal_risk',
    )
    const anySurvivalCriticalOrUnknown = survivalChannels.some((ch) => {
      if (!ch.estimate)
        return true
      const reserve = ch.safetyReserve ?? 0
      const cap = ch.estimate.capacity
      const ratio = cap && cap > 0 ? ch.estimate.lower / cap : undefined
      return ch.estimate.lower <= reserve || (ratio !== undefined && ratio <= 0.25)
    })
    if (survivalChannels.length > 0 && !anySurvivalCriticalOrUnknown)
      return []
  }

  const layer: ObjectiveArbitrationLayer = isEmergency ? 'emergency_survival' : 'locked_logistics'
  const targetAnchor: VerifiedServiceAnchor | undefined = decision.selectedAnchorId
    ? getOwnRecordValue(logisticsState.anchors, decision.selectedAnchorId)
    : undefined
  const targetAnchorNode = targetAnchor ? getAnchorNodeId(targetAnchor) : undefined
  const bottleneckId = decision.bottleneckChannelId
  const bottleneckCh = bottleneckId ? getOwnRecordValue(logisticsState.channels, bottleneckId) : undefined

  const goalId = (isEmergency
    ? `logistics-homeostatic-emergency-${(bottleneckId ?? targetAnchor?.anchorId ?? 'survival').slice(0, 18)}`
    : `logistics-homeostatic-resupply-${(targetAnchor?.anchorId ?? bottleneckId ?? decision.mode).slice(0, 18)}`).slice(0, 48)
  const existingGoal = campaignState.goals[goalId]
  const activeBookmarkPreemptorInst = campaignState.bookmarks.find(
    b => b.preemptingObjectiveId === goalId
      && b.timelineEpoch === campaignState.timelineEpoch
      && !b.invalidated,
  )?.preemptingInstanceId
  const preemptionInstanceId = (
    existingGoal?.status === 'active' && existingGoal.preemptionInstanceId
      ? existingGoal.preemptionInstanceId
      : activeBookmarkPreemptorInst
  ) ?? `pinst:${goalId}:e${campaignState.timelineEpoch}:s${stepIndex}`

  const matchingEntityKey = bottleneckId
    ? Object.keys(entityTable.entities).find((k) => {
        const norm = normalizeEntityKey(k)
        return k === bottleneckId
          || norm === normalizeEntityKey(bottleneckId)
          || norm === normalizeEntityKey(`resource_channel_${bottleneckId}`)
          || (bottleneckCh?.ownerKey && norm === normalizeEntityKey(bottleneckCh.ownerKey))
      })
    : undefined

  let advanceWhen: SemanticPredicate
  if (matchingEntityKey && bottleneckCh?.estimate) {
    const rec = entityTable.entities[matchingEntityKey]!
    const worldBag = rec.worldObservedAttrs ?? rec.attrs
    const attrName = typeof worldBag.hp === 'number'
      ? 'hp'
      : (typeof worldBag.hpRatio === 'number'
          ? 'hpRatio'
          : (typeof worldBag.currentValue === 'number' ? 'currentValue' : 'supplyCount'))
    const baseline = typeof worldBag[attrName] === 'number'
      ? (worldBag[attrName] as number)
      : bottleneckCh.estimate.upper
    const minDelta = attrName === 'hpRatio'
      ? 0.1
      : Math.max(1e-3, Math.min(1, (bottleneckCh.estimate.capacity ?? 10) * 0.1))
    advanceWhen = {
      kind: 'entity_attr_increased',
      entityKey: matchingEntityKey,
      attr: attrName,
      baselineValue: baseline,
      minDelta,
    }
  }
  else {
    advanceWhen = {
      kind: 'entity_attr_equals',
      entityKey: 'homeostatic_logistics_state',
      attr: 'resupplyCompleted',
      expected: true,
    }
  }

  const title = isEmergency
    ? `Emergency homeostatic survival (${bottleneckId ?? decision.mode})`.slice(0, 175)
    : `Homeostatic logistics ${decision.mode}${targetAnchorNode ? ` -> ${targetAnchorNode}` : ''}`.slice(0, 175)

  return [{
    layer,
    goalId,
    preemptionInstanceId,
    title,
    reason: `homeostatic_logistics:${decision.mode}`,
    ...(decision.bookmark ? { frontierFingerprint: decision.bookmark.frontierNodeId } : {}),
    objectiveSpec: {
      objectiveId: goalId,
      preemptionInstanceId,
      title,
      advanceWhen,
      maxStepsBudget: isEmergency ? 16 : 24,
      goalRole: 'maintenance',
      ...(targetAnchorNode ? { targetSceneKey: targetAnchorNode } : {}),
    },
  }]
}

/**
 * Evaluates live homeostatic survival state between micro-steps of a multi-step macro or
 * closed-loop skill. Immediately interrupts remaining micro-steps if survival margin breaches
 * threshold or emergency/resupply preemption triggers (`M13-Int` §2).
 */
export function evaluateMicroStepHomeostaticInterrupt(params: {
  logisticsState: HomeostaticLogisticsState
  previousDecision?: LogisticsDecision
  observation: AtomicSurfaceObservation
  entityTable: GenericEntityTableState
  campaignState: CampaignCoordinatorState
  currentNode?: string
  stepIndex: number
  currentlyExecutingSurvivalOrLogistics: boolean
  observer?: LogisticsResourceObserver
}): {
  interrupt: boolean
  reason?: string
  effectTag?: string
  logisticsState: HomeostaticLogisticsState
  decision: LogisticsDecision
} {
  let working = params.logisticsState
  const extracted = extractGenericResourceObservationsFromRuntime({
    observation: params.observation,
    entityTable: params.entityTable,
    campaignState: params.campaignState,
    logisticsState: working,
    currentSceneKey: params.currentNode,
    stepIndex: params.stepIndex,
    phase: 'micro_step',
    campaignEnabled: true,
    requireFreshObservation: true,
    observer: params.observer,
  })

  if (extracted.observations.length > 0 || extracted.events.length > 0) {
    working = observeAndDecayResourceChannels(working, {
      stepIndex: params.stepIndex,
      observations: extracted.observations,
      ...(extracted.events.length > 0 ? { events: extracted.events } : {}),
    })
  }

  // `M13-Int-FINAL P0-02`: Immediately detect live survival drop on freshly observed channels
  // (even when no service anchors have been discovered yet!).
  const freshSurvivalBreach = extracted.observations.find((obsCh) => {
    const existing = getOwnRecordValue(working.channels, obsCh.channelId)
    const role = obsCh.role ?? existing?.role ?? 'survival'
    const dep = obsCh.depletionEffect ?? existing?.depletionEffect ?? 'unknown'
    if (role !== 'survival' && dep !== 'terminal_risk')
      return false
    const val = obsCh.value ?? obsCh.lower
    if (val === undefined || !Number.isFinite(val))
      return false
    const cap = obsCh.capacity ?? existing?.estimate?.capacity
    const reserve = obsCh.safetyReserve ?? existing?.safetyReserve ?? 0
    return val <= 0 || val <= reserve || (cap !== undefined && cap > 0 && val / cap <= 0.25)
  })

  const currentNode = params.currentNode?.trim() || params.observation.layerV2?.sceneKey?.trim() || 'node:unknown'
  const evaluated = evaluateHomeostaticLogistics(working, {
    currentNode,
    stepIndex: params.stepIndex,
  })
  const dec = evaluated.decision
  const margin = dec.safetyMargin
  const marginBreachedEmergency = typeof margin === 'number' && margin <= evaluated.state.thresholds.emergencyThreshold
  const marginBreachedEnter = typeof margin === 'number' && margin <= evaluated.state.thresholds.enterThresholdL
  const triggeredEmergency = !dec.shadowOnly && (dec.mode === 'emergency_survival' || marginBreachedEmergency || Boolean(freshSurvivalBreach))
  const newlyTriggeredPreemption = !dec.shadowOnly
    && !params.currentlyExecutingSurvivalOrLogistics
    && (dec.preemptActiveObjective || marginBreachedEnter)
    && !isLogisticsDecisionPreempting(params.previousDecision)

  // Return `working` (updated channel observations only) rather than `evaluated.state` so
  // mid-macro micro-step probes NEVER mint a synthetic bookmark or double-count `cycleHistory`
  // before the next step's Stage 2 runs with authoritative `frontierContext`!
  if (triggeredEmergency) {
    return {
      interrupt: true,
      reason: freshSurvivalBreach
        ? `Live micro-step survival breach on channel "${freshSurvivalBreach.channelId}" (val=${String(freshSurvivalBreach.value ?? freshSurvivalBreach.lower)}).`
        : `Homeostatic emergency survival threshold breached during micro-step (mode=${dec.mode}, margin=${String(margin)}).`,
      effectTag: 'macro_stopped_homeostatic_survival',
      logisticsState: working,
      decision: dec,
    }
  }

  if (newlyTriggeredPreemption) {
    return {
      interrupt: true,
      reason: `Homeostatic logistics preemption triggered during micro-step (mode=${dec.mode}, margin=${String(margin)}).`,
      effectTag: 'macro_stopped_homeostatic_survival',
      logisticsState: working,
      decision: dec,
    }
  }

  return {
    interrupt: false,
    logisticsState: working,
    decision: dec,
  }
}

/**
 * Post-action Stage 6 homeostatic logistics update:
 * 1. Observes post-action resource levels,
 * 2. Records directed route edge loss samples on spatial transitions,
 * 3. Adjudicates genuine causal service anchor interactions (rejecting confounded events),
 * 4. Re-evaluates `evaluateHomeostaticLogistics` to detect resupply completion & bookmark resume.
 */
export function processPostActionLogisticsStep(params: {
  logisticsStateBefore: HomeostaticLogisticsState
  currentLogisticsState: HomeostaticLogisticsState
  previousDecision?: LogisticsDecision
  beforeNode?: string
  afterNode?: string
  actionSignature: string
  dispatched: boolean
  commitTransactionId?: string
  afterObservation: AtomicSurfaceObservation
  entityTable: GenericEntityTableState
  campaignState: CampaignCoordinatorState
  isDefeat: boolean
  wasSaveRestore: boolean
  stepIndex: number
  predicateCtx?: SemanticPredicateContext
  observer?: LogisticsResourceObserver
}): {
  logisticsState: HomeostaticLogisticsState
  decision: LogisticsDecision
  adjudication?: AdjudicateServiceInteractionResult
  resupplyCompleted: boolean
} {
  let working = params.currentLogisticsState
  const extracted = extractGenericResourceObservationsFromRuntime({
    observation: params.afterObservation,
    entityTable: params.entityTable,
    campaignState: params.campaignState,
    logisticsState: working,
    currentSceneKey: params.afterNode,
    stepIndex: params.stepIndex,
    phase: 'after',
    campaignEnabled: true,
    observer: params.observer,
  })

  if (extracted.observations.length > 0 || extracted.events.length > 0 || valuesOwnRecord(working.channels).length > 0) {
    working = observeAndDecayResourceChannels(working, {
      stepIndex: params.stepIndex,
      observations: extracted.observations,
      ...(extracted.events.length > 0 ? { events: extracted.events } : {}),
    })
  }

  const fromNode = params.beforeNode?.trim()
  const toNode = params.afterNode?.trim()
  if (params.dispatched && fromNode && toNode && fromNode !== toNode) {
    const resourceLosses: ResourceAmount[] = []
    for (const [chId, beforeCh] of entriesOwnRecord(params.logisticsStateBefore.channels)) {
      const afterCh = getOwnRecordValue(working.channels, chId)
      if (!beforeCh.estimate || !afterCh?.estimate)
        continue
      const loss = beforeCh.estimate.lower - afterCh.estimate.lower
      if (loss > 0)
        resourceLosses.push({ channelId: chId, amount: loss })
    }
    working = recordRouteEdgeTraversal(working, {
      fromNode,
      toNode,
      actionSignature: params.actionSignature,
      durationCost: 1,
      resourceLosses,
      outcome: params.isDefeat ? 'defeat' : 'clean',
      evidenceRef: params.commitTransactionId ?? `step:${params.stepIndex}`,
    })
  }

  const confoundingEvents: ServiceAdjudicationConfoundingEvent[] = []
  if (params.isDefeat)
    confoundingEvents.push('respawn_after_defeat')
  if (params.wasSaveRestore)
    confoundingEvents.push('save_restore')

  let adjudication: AdjudicateServiceInteractionResult | undefined
  if (extracted.serviceInteraction) {
    const mergedConfounding = [
      ...new Set([
        ...(extracted.serviceInteraction.confoundingEvents ?? []),
        ...confoundingEvents,
      ]),
    ]
    adjudication = adjudicateServiceAnchorInteraction(working, {
      ...extracted.serviceInteraction,
      ...(mergedConfounding.length > 0 ? { confoundingEvents: mergedConfounding } : {}),
      beforeChannels: params.logisticsStateBefore.channels,
      afterChannels: working.channels,
      stepIndex: params.stepIndex,
      ...(params.predicateCtx ? { predicateCtx: params.predicateCtx } : {}),
    })
    working = adjudication.state
  }
  else if (params.dispatched && toNode && confoundingEvents.length === 0) {
    const anchorAtNode = valuesOwnRecord(working.anchors).find(
      a => getAnchorNodeId(a) === toNode,
    )
    if (anchorAtNode) {
      let hasPositiveGain = false
      for (const [chId, afterCh] of entriesOwnRecord(working.channels)) {
        const beforeCh = getOwnRecordValue(params.logisticsStateBefore.channels, chId)
        if (beforeCh?.estimate && afterCh.estimate && afterCh.estimate.lower - beforeCh.estimate.lower > working.thresholds.causalVerificationEpsilon) {
          hasPositiveGain = true
          break
        }
      }
      if (hasPositiveGain) {
        adjudication = adjudicateServiceAnchorInteraction(working, {
          anchorId: anchorAtNode.anchorId,
          interactionDispatched: true,
          dispatchReceipt: {
            dispatchedActionKey: params.actionSignature,
            receiptId: params.commitTransactionId ?? `svc:${anchorAtNode.anchorId}:s${params.stepIndex}`,
          },
          beforeChannels: params.logisticsStateBefore.channels,
          afterChannels: working.channels,
          stepIndex: params.stepIndex,
          evidenceRef: params.commitTransactionId ?? `step:${params.stepIndex}`,
          ...(params.predicateCtx ? { predicateCtx: params.predicateCtx } : {}),
        })
        working = adjudication.state
      }
    }
  }

  const wasPreempted = isLogisticsDecisionPreempting(params.previousDecision)
  const verifiedAnchorResupply = adjudication?.outcome === 'effect_verified'
    || adjudication?.outcome === 'effect_verified_and_exhausted'

  // Only commit `evaluateHomeostaticLogistics` state transitions in Stage 6 when checking exit
  // from an active preemption or after a verified service anchor resupply; otherwise keep
  // `working` (updated channels + directed route edges + anchor stats) so Stage 2 of the next step
  // evaluates the state machine ONCE with authoritative `frontierContext` and never double-counts `cycleHistory`!
  let decision: LogisticsDecision = params.previousDecision ?? {
    mode: working.mode,
    previousMode: working.mode,
    preemptActiveObjective: false,
    shadowOnly: working.shadowMode,
    safetyMargin: 'unknown',
    conservationDirectives: [],
    crossedIrreversibleBoundary: false,
    reason: 'Post-action resource and route telemetry recorded; awaiting next Stage 2 evaluation.',
  }
  let resupplyCompleted = false

  if (wasPreempted || verifiedAnchorResupply) {
    const evalAfter = evaluateHomeostaticLogistics(working, {
      currentNode: toNode || fromNode || 'node:unknown',
      stepIndex: params.stepIndex,
      ...(params.predicateCtx ? { predicateCtx: params.predicateCtx } : {}),
    })
    decision = evalAfter.decision
    const exitedPreemption = wasPreempted && !isLogisticsDecisionPreempting(evalAfter.decision)
    resupplyCompleted = Boolean(
      !params.isDefeat
      && !params.wasSaveRestore
      && (
        evalAfter.decision.mode === 'resume_frontier'
        || Boolean(evalAfter.decision.resumedBookmark)
        || (exitedPreemption && (verifiedAnchorResupply || (typeof evalAfter.decision.safetyMargin === 'number' && evalAfter.decision.safetyMargin >= working.thresholds.exitThresholdH)))
        || (verifiedAnchorResupply && !isLogisticsDecisionPreempting(evalAfter.decision))
      ),
    )
    if (resupplyCompleted) {
      working = evalAfter.state
    }
  }

  return {
    logisticsState: working,
    decision,
    ...(adjudication ? { adjudication } : {}),
    resupplyCompleted,
  }
}

export type PreCommitDecisionOrigin
  = | 'model'
    | 'heuristic_fallback'
    | 'state_local_nudge'
    | 'reflection_override'
    | 'skill'
    | 'short_circuit'

function normalizeMatchActionToken(raw: string): string {
  return raw.trim().toLowerCase().replace(/\s+/g, ' ')
}

function buildActionSignatureCandidates(
  payload: AtomicDecisionPayload,
  observation: AtomicSurfaceObservation,
): string[] {
  const out: string[] = []
  if (payload.summary)
    out.push(normalizeMatchActionToken(payload.summary))
  if (payload.targetKey)
    out.push(normalizeMatchActionToken(payload.targetKey))
  if (payload.kind === 'act') {
    const act = payload.action
    if (act.op === 'click') {
      if (act.ref) {
        out.push(`click:${act.ref.toLowerCase()}`)
        const matched = observation.elements.find(el => el.ref === act.ref)
        if (matched?.name?.trim())
          out.push(`click:${normalizeMatchActionToken(matched.name)}`)
      }
    }
    else if (act.op === 'press_key') {
      out.push(`press_key:${act.key.trim().toLowerCase()}`)
    }
  }
  return [...new Set(out.filter(Boolean))]
}

function resolvePlannedSafeActionOnObservation(
  signature: string | undefined,
  observation: AtomicSurfaceObservation,
): AtomicDecisionPayload | undefined {
  const raw = signature?.trim()
  if (!raw)
    return undefined
  const colonIdx = raw.indexOf(':')
  const opHint = colonIdx > 0 ? raw.slice(0, colonIdx).trim().toLowerCase() : ''
  const targetHint = (colonIdx > 0 ? raw.slice(colonIdx + 1) : raw).trim().toLowerCase()
  if (!targetHint)
    return undefined

  if (opHint === 'press_key') {
    const allowed = observation.availableKeys ?? []
    const matchedKey = allowed.find(k => k.trim().toLowerCase() === targetHint)
    if (matchedKey) {
      return {
        kind: 'act',
        action: { op: 'press_key', key: matchedKey, repeat: 1 },
        targetKey: matchedKey,
        summary: `press_key ${matchedKey}`,
      }
    }
    return undefined
  }

  const matchedEl = observation.elements.find(
    el => !el.disabled
      && !el.inNavigation
      && (el.ref.trim().toLowerCase() === targetHint || normalizeMatchActionToken(el.name) === targetHint),
  )
  if (matchedEl) {
    return {
      kind: 'act',
      action: { op: 'click', ref: matchedEl.ref },
      targetKey: matchedEl.name || matchedEl.ref,
      summary: `click ${matchedEl.name || matchedEl.ref}`,
    }
  }
  return undefined
}

/**
 * Unbypassable Stage 5 pre-commit homeostatic & terminal survival guard (`M13-Int-FINAL P0-01`):
 * Covers model actions, `buildFallbackPayload` heuristic fallbacks, state-local nudges,
 * macros/skills, and reflection overrides immediately before physical driver commit.
 * - Under `terminal_recovery`, `emergency_survival`, or `locked_logistics`, forbids blind
 *   heuristic/fallback/nudge/macro forward actions and explicitly vetoed or fatal route edges;
 * - Redirects to the verified planned safe retreat/service action if available on screen,
 *   otherwise degrades conservatively to `{ op: 'wait', ms: 600 }` re-observation.
 */
export function enforcePreCommitHomeostaticSurvivalGuard(params: {
  payload: AtomicDecisionPayload
  decisionOrigin: PreCommitDecisionOrigin
  observation: AtomicSurfaceObservation
  activeLayer?: ObjectiveArbitrationLayer
  pendingPostDefeatReorg?: boolean
  pendingCampaignRecoveryFailureEvidence?: boolean
  logisticsState?: HomeostaticLogisticsState
  lastLogisticsDecision?: LogisticsDecision
  entityTable?: GenericEntityTableState
  currentNode?: string
}): {
  guarded: boolean
  payload: AtomicDecisionPayload
  reason?: string
} {
  const underPreemption = isHomeostaticOrTerminalBypassBlocked({
    activeLayer: params.activeLayer,
    pendingPostDefeatReorg: params.pendingPostDefeatReorg,
    pendingCampaignRecoveryFailureEvidence: params.pendingCampaignRecoveryFailureEvidence,
    lastLogisticsDecision: params.lastLogisticsDecision,
    entityTable: params.entityTable,
  })
  if (!underPreemption)
    return { guarded: false, payload: params.payload }

  // Conservative wait/re-observe is always safe under preemption
  if (params.payload.kind === 'act' && params.payload.action.op === 'wait')
    return { guarded: false, payload: params.payload }

  const plannedSig = params.lastLogisticsDecision?.plannedRoute?.[0]?.actionSignature
  const selectedAnchor = params.lastLogisticsDecision?.selectedAnchorId && params.logisticsState
    ? getOwnRecordValue(params.logisticsState.anchors, params.lastLogisticsDecision.selectedAnchorId)
    : undefined
  const atSelectedAnchorNode = Boolean(
    selectedAnchor && params.currentNode && getAnchorNodeId(selectedAnchor) === params.currentNode,
  )
  const verifiedSafeSig = atSelectedAnchorNode
    ? selectedAnchor?.interactionKey
    : (plannedSig ?? selectedAnchor?.interactionKey)
  const safePlannedPayload = resolvePlannedSafeActionOnObservation(verifiedSafeSig, params.observation)
  const conservativeWaitPayload: AtomicDecisionPayload = {
    kind: 'act',
    action: { op: 'wait', ms: 600 },
    targetKey: 'wait',
    summary: 'wait 600ms (survival guard re-observe)',
  }

  const candidateSigs = buildActionSignatureCandidates(params.payload, params.observation)
  const matchesSafePlanned = Boolean(
    verifiedSafeSig
    && candidateSigs.some(sig => sig === normalizeMatchActionToken(verifiedSafeSig) || sig.includes(normalizeMatchActionToken(verifiedSafeSig.replace(/^[^:]+:/, '')))),
  )

  const homeostaticSurvivalOrLogisticsActive = params.activeLayer === 'emergency_survival'
    || params.activeLayer === 'locked_logistics'
    || isLogisticsDecisionPreempting(params.lastLogisticsDecision)
    || Boolean(params.logisticsState && Object.values(params.logisticsState.channels).some(ch =>
      (ch.role === 'survival' || ch.depletionEffect === 'terminal_risk')
      && ch.estimate
      && ch.estimate.capacity
      && ch.estimate.capacity > 0
      && (ch.estimate.lower / ch.estimate.capacity) <= 0.25,
    ))

  // 1. Multi-step macros/skills are strictly forbidden under homeostatic survival/resupply preemption
  //    (and any non-model auto-skill is always forbidden under terminal recovery as well).
  if (params.payload.kind === 'run_macro' && (homeostaticSurvivalOrLogisticsActive || params.decisionOrigin !== 'model')) {
    return {
      guarded: true,
      payload: safePlannedPayload ?? conservativeWaitPayload,
      reason: 'precommit_survival_guard_blocked_macro_under_preemption',
    }
  }

  // 2. Non-model fallback / heuristic / nudge / reflection overrides MUST NEVER blindly dispatch
  //    unverified forward/encounter actions under survival/resupply/terminal preemption!
  if (params.decisionOrigin !== 'model') {
    if (matchesSafePlanned)
      return { guarded: false, payload: params.payload }
    return {
      guarded: true,
      payload: safePlannedPayload ?? conservativeWaitPayload,
      reason: `precommit_survival_guard_blocked_${params.decisionOrigin}`,
    }
  }

  // 3. Even for conscious model actions under preemption, reject known-fatal outgoing route edges
  //    when a safer recovery/wait option exists.
  if (params.logisticsState && params.currentNode && !matchesSafePlanned) {
    const survivalBalances = new Map<string, number>()
    for (const ch of valuesOwnRecord(params.logisticsState.channels)) {
      if ((ch.role === 'survival' || ch.depletionEffect === 'terminal_risk') && ch.estimate)
        survivalBalances.set(ch.channelId, ch.estimate.lower)
    }
    if (survivalBalances.size > 0) {
      for (const edge of valuesOwnRecord(params.logisticsState.routeEdges)) {
        if (edge.fromNode !== params.currentNode)
          continue
        const normEdgeSig = normalizeMatchActionToken(edge.actionSignature)
        const edgeMatchesCandidate = candidateSigs.some(
          sig => sig === normEdgeSig || sig === normEdgeSig.replace(/^[^:]+:/, ''),
        )
        if (!edgeMatchesCandidate)
          continue
        const maxLossDepletesSurvival = edge.resourceLossSamples.some(sample =>
          sample.some((loss) => {
            const bal = survivalBalances.get(loss.channelId)
            return bal !== undefined && loss.amount >= bal
          }),
        )
        const isDefeatOutcomeEdge = edge.outcomeSamples.includes('defeat')
        if (maxLossDepletesSurvival || isDefeatOutcomeEdge) {
          return {
            guarded: true,
            payload: safePlannedPayload ?? conservativeWaitPayload,
            reason: 'precommit_survival_guard_blocked_fatal_route_edge',
          }
        }
      }
    }
  }

  return { guarded: false, payload: params.payload }
}

export function formatHomeostaticLogisticsPromptBlock(
  decision: LogisticsDecision | undefined,
  state: HomeostaticLogisticsState,
): string | undefined {
  if (!decision)
    return undefined
  const channels = valuesOwnRecord(state.channels)
  if (decision.mode === 'normal' && channels.length === 0)
    return undefined
  const parts: string[] = [
    `mode=${decision.mode}`,
    `margin=${typeof decision.safetyMargin === 'number' ? decision.safetyMargin.toFixed(2) : decision.safetyMargin}`,
  ]
  if (decision.bottleneckChannelId)
    parts.push(`bottleneck=${decision.bottleneckChannelId}`)
  if (decision.selectedAnchorId) {
    const anchor = getOwnRecordValue(state.anchors, decision.selectedAnchorId)
    parts.push(`anchor=${decision.selectedAnchorId}${anchor ? `@${getAnchorNodeId(anchor)}` : ''}`)
  }
  if (decision.plannedRoute && decision.plannedRoute.length > 0) {
    const first = decision.plannedRoute[0]!
    parts.push(`nextStep=${first.actionSignature}->${first.toNode}`)
  }
  if (decision.conservationDirectives.length > 0)
    parts.push(`directives=${decision.conservationDirectives.join(',')}`)
  return `[Homeostatic Logistics]: ${parts.join(' | ')}`
}

export function mapRunPolicyToEpistemicSandboxPolicy(params: {
  runPolicy: RunPolicy
  hasSearchAdapter: boolean
  hasMentorAdapter: boolean
}): EpistemicSandboxPolicy {
  const rp = resolveEpistemicPolicy(params.runPolicy)
  const caps: EpistemicSandboxCapability[] = []
  if (params.hasSearchAdapter && rp.capabilities.includes('epistemic.search'))
    caps.push('epistemic.search')
  if (params.hasMentorAdapter && rp.capabilities.includes('epistemic.consult'))
    caps.push('epistemic.consult')
  return resolveEpistemicSandboxPolicy({
    mode: rp.mode === 'off' ? 'off' : 'on_impasse',
    capabilities: caps,
    maxConcurrentRequests: Math.max(1, Math.min(8, Math.trunc(rp.maxConcurrentRequests))),
    maxRequestsPerCampaign: Math.max(0, Math.min(512, Math.trunc(rp.maxRequestsPerCampaign ?? 16))),
    ...(rp.maxCampaignCost !== undefined ? { maxCampaignCost: rp.maxCampaignCost } : {}),
    escalationCooldownSteps: Math.max(1, Math.min(256, Math.trunc(rp.escalationCooldownSteps ?? 8))),
    permitTtlSteps: Math.max(1, Math.min(64, Math.trunc(rp.permitTtlSteps ?? 4))),
    ...(rp.blankCaptureCircuitThreshold !== undefined
      ? { blankCaptureCircuitThreshold: Math.max(0, Math.min(64, Math.trunc(rp.blankCaptureCircuitThreshold))) }
      : {}),
    allowVisualEvidence: rp.allowVisualEvidence,
    persistVerifiedKnowledge: rp.persistVerifiedKnowledge,
  })
}

const MAX_SANDBOX_OBSERVATION_ELEMENTS = 192
const MAX_SANDBOX_TEXT_BLOCKS = 64
const MAX_SANDBOX_OCR_BLOCKS = 64
const MAX_SANDBOX_DIFF_ITEMS = 32
const MAX_SANDBOX_EVIDENCE_REFS = 64
const MAX_SANDBOX_AVAILABLE_KEYS = 32
const MAX_SANDBOX_SEMANTIC_KEYS = 128
const MAX_SANDBOX_PERCEPTION_TRACE = 16
const MAX_SANDBOX_ENTITY_TABLE_ENTRIES = 180

/**
 * Projects a raw `AtomicSurfaceObservation` into a bounded, plain-data copy guaranteed to
 * stay strictly below `EpistemicSupervisor`'s `materializePlainOrRethrow` ceilings
 * (`maxArrayLength <= 512`, `maxObjectKeys <= 256`, `maxTotalNodes <= 8192`) even on rich
 * web game boards with 700+ DOM elements (`M14-2 Bug #2`).
 * Preserves enabled interactive controls, HUD/status text, `surfaceHash`, `title`, `url`,
 * `viewport`, and `layerV2.semantic` (prioritizing `resource:*` and `entity:*` probes).
 */
export function projectBoundedObservationForEpistemicSandbox(
  observation: AtomicSurfaceObservation,
  evidenceId: string,
): AtomicSurfaceObservation {
  const rawElements = Array.isArray(observation.elements) ? observation.elements : []
  const enabledNonNav = rawElements.filter(el => !el.disabled && !el.inNavigation)
  const enabledNav = rawElements.filter(el => !el.disabled && el.inNavigation)
  const disabledEls = rawElements.filter(el => el.disabled)
  const prioritizedElements = [...enabledNonNav, ...enabledNav, ...disabledEls]
    .slice(0, MAX_SANDBOX_OBSERVATION_ELEMENTS)
    .map(el => ({
      ref: el.ref,
      ...(el.source !== undefined ? { source: el.source } : {}),
      role: el.role,
      tag: el.tag,
      name: typeof el.name === 'string' ? el.name.slice(0, 160) : '',
      ...(typeof el.description === 'string' && el.description.length > 0
        ? { description: el.description.slice(0, 160) }
        : {}),
      disabled: Boolean(el.disabled),
      ...(el.inDialog !== undefined ? { inDialog: el.inDialog } : {}),
      ...(el.inNavigation !== undefined ? { inNavigation: el.inNavigation } : {}),
      ...(el.highlighted !== undefined ? { highlighted: el.highlighted } : {}),
      ...(el.checked !== undefined ? { checked: el.checked } : {}),
      ...(el.pressed !== undefined ? { pressed: el.pressed } : {}),
      ...(el.expanded !== undefined ? { expanded: el.expanded } : {}),
      ...(el.value !== undefined ? { value: String(el.value).slice(0, 120) } : {}),
      ...(el.zone !== undefined ? { zone: el.zone } : {}),
      ...(el.regionHint !== undefined ? { regionHint: el.regionHint.slice(0, 64) } : {}),
      ...(el.options && el.options.length > 0 ? { options: el.options.slice(0, 24).map(o => String(o).slice(0, 64)) } : {}),
      ...(el.containerBadgeDelta && el.containerBadgeDelta.length > 0
        ? { containerBadgeDelta: el.containerBadgeDelta.slice(0, 8).map(b => String(b).slice(0, 48)) }
        : {}),
      bbox: {
        x: el.bbox.x,
        y: el.bbox.y,
        width: el.bbox.width,
        height: el.bbox.height,
      },
    }))

  const rawTextBlocks = Array.isArray(observation.visibleTextBlocks) ? observation.visibleTextBlocks : []
  const hudTextBlocks = rawTextBlocks.filter(b => /hud|header|status|top|bar|stat|dialog/i.test(b.region))
  const otherTextBlocks = rawTextBlocks.filter(b => !/hud|header|status|top|bar|stat|dialog/i.test(b.region))
  const boundedTextBlocks = [...hudTextBlocks, ...otherTextBlocks]
    .slice(0, MAX_SANDBOX_TEXT_BLOCKS)
    .map(b => ({
      region: String(b.region).slice(0, 64),
      text: String(b.text).slice(0, 400),
    }))

  const boundedEvidenceRefs = (Array.isArray(observation.evidenceRefs) ? observation.evidenceRefs : [])
    .slice(-MAX_SANDBOX_EVIDENCE_REFS)
    .map(r => String(r).slice(0, 160))

  const boundedAvailableKeys = Array.isArray(observation.availableKeys)
    ? observation.availableKeys.slice(0, MAX_SANDBOX_AVAILABLE_KEYS).map(k => String(k).slice(0, 48))
    : undefined

  const boundedDiff = observation.diffFromPrevious
    ? {
        changed: Boolean(observation.diffFromPrevious.changed),
        ...(observation.diffFromPrevious.pixelDiffRatio !== undefined
          ? { pixelDiffRatio: observation.diffFromPrevious.pixelDiffRatio }
          : {}),
        addedElements: (observation.diffFromPrevious.addedElements ?? []).slice(0, MAX_SANDBOX_DIFF_ITEMS).map(s => String(s).slice(0, 120)),
        removedElements: (observation.diffFromPrevious.removedElements ?? []).slice(0, MAX_SANDBOX_DIFF_ITEMS).map(s => String(s).slice(0, 120)),
        changedElements: (observation.diffFromPrevious.changedElements ?? []).slice(0, MAX_SANDBOX_DIFF_ITEMS).map(s => String(s).slice(0, 120)),
        addedTextSnippets: (observation.diffFromPrevious.addedTextSnippets ?? []).slice(0, MAX_SANDBOX_DIFF_ITEMS).map(s => String(s).slice(0, 160)),
        removedTextSnippets: (observation.diffFromPrevious.removedTextSnippets ?? []).slice(0, MAX_SANDBOX_DIFF_ITEMS).map(s => String(s).slice(0, 160)),
      }
    : undefined

  let boundedLayerV2: AtomicSurfaceObservation['layerV2']
  if (observation.layerV2) {
    const rawSem = observation.layerV2.semantic
    let boundedSemantic: Record<string, string | number | boolean> | undefined
    if (rawSem && typeof rawSem === 'object') {
      const entries = Object.entries(rawSem)
      const priorityEntries = entries.filter(([k]) => k.startsWith('resource:') || k.startsWith('entity:'))
      const otherEntries = entries.filter(([k]) => !k.startsWith('resource:') && !k.startsWith('entity:'))
      boundedSemantic = {}
      for (const [k, val] of [...priorityEntries, ...otherEntries].slice(0, MAX_SANDBOX_SEMANTIC_KEYS)) {
        if (typeof val === 'string' || typeof val === 'number' || typeof val === 'boolean')
          boundedSemantic[k] = typeof val === 'string' ? val.slice(0, 200) : val
      }
    }
    const rawOcr = observation.layerV2.ocrBlocks
    const boundedOcr = Array.isArray(rawOcr)
      ? rawOcr.slice(0, MAX_SANDBOX_OCR_BLOCKS).map((b, idx) => ({
          blockId: typeof b.blockId === 'string' && b.blockId.length > 0 ? b.blockId.slice(0, 64) : `ocr-${idx}`,
          text: String(b.text).slice(0, 240),
          isNew: Boolean(b.isNew),
          ...(b.confidence !== undefined ? { confidence: b.confidence } : {}),
          ...(b.zone !== undefined ? { zone: b.zone } : {}),
          ...(b.bbox ? { bbox: [b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]] as [number, number, number, number] } : {}),
        }))
      : undefined
    const rawTrace = observation.layerV2.perceptionTrace
    const boundedTrace = Array.isArray(rawTrace)
      ? rawTrace.slice(0, MAX_SANDBOX_PERCEPTION_TRACE).map(t => ({
          providerId: t.providerId,
          executed: t.executed,
          latencyMs: t.latencyMs,
          producedLayers: (t.producedLayers ?? []).slice(0, 8),
          ...(t.cacheHit !== undefined ? { cacheHit: t.cacheHit } : {}),
        }))
      : undefined

    boundedLayerV2 = {
      ...(observation.layerV2.sceneKey !== undefined ? { sceneKey: observation.layerV2.sceneKey } : {}),
      ...(observation.layerV2.narrativeDelta !== undefined ? { narrativeDelta: observation.layerV2.narrativeDelta.slice(0, 400) } : {}),
      ...(observation.layerV2.focus ? { focus: { ...observation.layerV2.focus } } : {}),
      ...(boundedSemantic ? { semantic: boundedSemantic } : {}),
      ...(boundedOcr ? { ocrBlocks: boundedOcr } : {}),
      ...(boundedTrace ? { perceptionTrace: boundedTrace } : {}),
    }
  }

  return {
    observationId: evidenceId,
    surfaceHash: observation.surfaceHash,
    ...(observation.surfaceMode !== undefined ? { surfaceMode: observation.surfaceMode } : {}),
    ...(observation.url !== undefined ? { url: observation.url } : {}),
    ...(observation.title !== undefined ? { title: observation.title.slice(0, 200) } : {}),
    viewport: {
      width: observation.viewport.width,
      height: observation.viewport.height,
    },
    hasCanvas: Boolean(observation.hasCanvas),
    hasActiveDialog: Boolean(observation.hasActiveDialog),
    ...(observation.frameMetrics ? { frameMetrics: { ...observation.frameMetrics } } : {}),
    visibleTextBlocks: boundedTextBlocks,
    elements: prioritizedElements,
    ...(boundedAvailableKeys ? { availableKeys: boundedAvailableKeys } : {}),
    ...(boundedDiff ? { diffFromPrevious: boundedDiff } : {}),
    ...(observation.screenshotPath !== undefined ? { screenshotPath: observation.screenshotPath } : {}),
    capturedAt: typeof observation.capturedAt === 'string'
      ? observation.capturedAt
      : new Date().toISOString(),
    evidenceRefs: boundedEvidenceRefs,
    ...(boundedLayerV2 ? { layerV2: boundedLayerV2 } : {}),
  }
}

function projectBoundedEntityTableForEpistemicSandbox(
  entityTable: GenericEntityTableState | undefined,
): GenericEntityTableState | undefined {
  if (!entityTable)
    return undefined
  const entries = Object.entries(entityTable.entities)
  if (entries.length <= MAX_SANDBOX_ENTITY_TABLE_ENTRIES)
    return entityTable
  const trimmed = entries
    .sort((a, b) => (b[1].updatedAtStep ?? 0) - (a[1].updatedAtStep ?? 0))
    .slice(0, MAX_SANDBOX_ENTITY_TABLE_ENTRIES)
  return {
    ...entityTable,
    entities: Object.fromEntries(trimmed),
  }
}

export function buildAuthoritativeObservationSnapshot(params: {
  observation: AtomicSurfaceObservation
  evalState?: OfflineEvaluatedState
  entityTable?: GenericEntityTableState
  currentSceneKey?: string
  timelineId: string
  timelineEpoch: number
  stepIndex: number
  evidenceId?: string
}): AuthoritativeObservationSnapshot {
  const evidenceId = (params.evidenceId ?? `obs:${params.observation.surfaceHash}:s${params.stepIndex}`).trim()
  const evidenceRefs = [evidenceId]
  const resolvedSceneKey = params.currentSceneKey ?? params.observation.layerV2?.sceneKey
  const boundedObservation = projectBoundedObservationForEpistemicSandbox(params.observation, evidenceId)
  const boundedEntityTable = projectBoundedEntityTableForEpistemicSandbox(params.entityTable)
  return {
    observationId: evidenceId,
    timelineId: params.timelineId,
    timelineEpoch: params.timelineEpoch,
    stepIndex: params.stepIndex,
    observation: boundedObservation,
    evidenceRefs,
    ...(resolvedSceneKey ? { currentSceneKey: resolvedSceneKey } : {}),
    ...(params.evalState ? { evalState: params.evalState } : {}),
    ...(boundedEntityTable ? { entityTable: boundedEntityTable } : {}),
  }
}

export function buildRegisteredAffordancesFromObservation(params: {
  observation: AtomicSurfaceObservation
  blockedGoalId: string
  evidenceRef: string
  activeGoalPredicate?: SemanticPredicate
}): RegisteredObstacleAffordance[] {
  const out: RegisteredObstacleAffordance[] = []
  const expectedSignal: EpistemicObservableSignal = params.activeGoalPredicate
    ? { kind: 'predicate_became_true', predicate: structuredClone(params.activeGoalPredicate) }
    : { kind: 'predicate_became_true', predicate: { kind: 'scene_changed_from', sceneKey: params.observation.layerV2?.sceneKey ?? 'unknown' } }
  const fallbackFalsify: EpistemicObservableSignal = {
    kind: 'predicate_became_true',
    predicate: { kind: 'text_matches', pattern: 'NO_EFFECT|BLOCKED|FAILED' },
  }

  for (const el of params.observation.elements) {
    if (el.disabled || out.length >= 8)
      continue
    const cleanRef = el.ref.trim()
    const cleanName = el.name.trim()
    if (!cleanRef && !cleanName)
      continue
    const isInput = el.role === 'textbox' || el.tag === 'input' || el.tag === 'textarea'
    const actionOp: EpistemicProbeActionOp = isInput ? 'type' : 'click'
    const aff: RegisteredObstacleAffordance = {
      affordanceId: `aff:${cleanRef || out.length + 1}`,
      blockedGoalId: params.blockedGoalId,
      probeContract: {
        actionOp,
        ...(cleanRef ? { targetRef: cleanRef } : {}),
        ...(cleanName ? { targetNameIncludes: cleanName.slice(0, 64) } : {}),
      },
      preconditions: [],
      expectedObservableSignal: [expectedSignal],
      falsificationSignals: [fallbackFalsify],
    }
    if (isStrongEpistemicObservableSignal(expectedSignal) && isStrongEpistemicObservableSignal(fallbackFalsify))
      out.push(aff)
  }

  for (const key of params.observation.availableKeys ?? []) {
    if (out.length >= 8)
      break
    const cleanKey = key.trim()
    if (!cleanKey)
      continue
    if (isStrongEpistemicObservableSignal(expectedSignal) && isStrongEpistemicObservableSignal(fallbackFalsify)) {
      out.push({
        affordanceId: `aff:key:${cleanKey}`,
        blockedGoalId: params.blockedGoalId,
        probeContract: {
          actionOp: 'press_key',
          key: cleanKey,
        },
        preconditions: [],
        expectedObservableSignal: [expectedSignal],
        falsificationSignals: [fallbackFalsify],
      })
    }
  }
  return out
}

export function extractGroundedCandidateTermsFromObservation(params: {
  record: TrustedObservedEvidenceRecord
  rawInput?: Record<string, unknown>
}): CandidateGroundedQueryTerm[] {
  const terms: CandidateGroundedQueryTerm[] = []
  const seen = new Set<string>()
  const pushTerm = (text: string, origin: CandidateGroundedQueryTerm['origin'], confidence = 0.85) => {
    const clean = text.replace(/\s+/g, ' ').trim().slice(0, 48)
    if (clean.length < 2)
      return
    const norm = clean.toLowerCase()
    if (seen.has(norm) || terms.length >= 8)
      return
    seen.add(norm)
    terms.push({
      text: clean,
      origin,
      evidenceRefs: [params.record.evidenceId],
      confidence,
    })
  }

  if (params.record.title)
    pushTerm(params.record.title, 'observed_title', 0.95)

  const requestedTokens: string[] = []
  if (typeof params.rawInput?.query === 'string')
    requestedTokens.push(...params.rawInput.query.split(/[\s,;|]+/))
  if (Array.isArray(params.rawInput?.keywords)) {
    for (const kw of params.rawInput.keywords) {
      if (typeof kw === 'string')
        requestedTokens.push(kw)
    }
  }
  const obsHaystack = [
    params.record.title ?? '',
    ...params.record.visibleTexts,
    ...params.record.uiElementLabels,
  ].join(' ').toLowerCase()

  for (const tok of requestedTokens) {
    const clean = tok.trim()
    if (clean.length >= 3 && obsHaystack.includes(clean.toLowerCase()))
      pushTerm(clean, 'observed_ui', 0.9)
  }

  for (const txt of params.record.visibleTexts.slice(0, 4))
    pushTerm(txt, 'observed_dialogue', 0.85)
  for (const lbl of params.record.uiElementLabels.slice(0, 4))
    pushTerm(lbl, 'observed_ui', 0.8)

  return terms
}

export function deriveEpistemicSandboxHypothesisProposals(params: {
  supervisor: EpistemicSupervisor
  timelineId: string
  timelineEpoch: number
  existingStagedOriginalIds: ReadonlySet<string>
}): ArbitrationCandidateProposal[] {
  const proposals: ArbitrationCandidateProposal[] = []
  for (const hyp of params.supervisor.sandbox.listWorldlineHypotheses()) {
    if (hyp.timelineId !== params.timelineId || hyp.timelineEpoch !== params.timelineEpoch)
      continue
    if (hyp.status !== 'quarantined' && hyp.status !== 'testing')
      continue
    if (params.existingStagedOriginalIds.has(hyp.hypothesisId))
      continue

    const primaryPredSignal = hyp.expectedObservableSignal.find(
      (sig): sig is Extract<EpistemicObservableSignal, { kind: 'predicate_became_true' }> =>
        sig.kind === 'predicate_became_true',
    )
    if (!primaryPredSignal)
      continue

    const goalId = `verify-${hyp.hypothesisId}`.slice(0, 48)
    const opaqueSafeTitle = `Verify hypothesis ${hyp.hypothesisId}`.slice(0, 175)
    proposals.push({
      layer: 'hypothesis_verification',
      goalId,
      title: opaqueSafeTitle,
      reason: `epistemic_hypothesis_verification:${hyp.hypothesisId}`,
      objectiveSpec: {
        objectiveId: goalId,
        title: opaqueSafeTitle,
        advanceWhen: structuredClone(primaryPredSignal.predicate),
        maxStepsBudget: Math.max(4, Math.min(16, hyp.maximumProbes * 3)),
        goalRole: 'maintenance',
      },
    })
  }
  return proposals
}

export function formatEpistemicSandboxPromptBlock(
  supervisor: EpistemicSupervisor | undefined,
  timelineId: string,
  timelineEpoch: number,
): string | undefined {
  if (!supervisor)
    return undefined
  const active = supervisor.sandbox.listWorldlineHypotheses().filter(
    h => h.timelineId === timelineId
      && h.timelineEpoch === timelineEpoch
      && (h.status === 'quarantined' || h.status === 'testing'),
  )
  if (active.length === 0)
    return undefined
  // Zero-spoiler rule: emit ONLY opaque ID, status, and probeContract action hint — NEVER raw external prose!
  const lines = active.slice(0, 4).map((h) => {
    const target = h.probeContract.targetRef
      ? `ref=${h.probeContract.targetRef}`
      : (h.probeContract.targetNameIncludes
          ? `name~="${h.probeContract.targetNameIncludes.slice(0, 32)}"`
          : (h.probeContract.key ? `key=${h.probeContract.key}` : 'probe'))
    return `  - ${h.hypothesisId} [${h.status}] op=${h.probeContract.actionOp}(${target}) maxProbes=${h.maximumProbes}`
  })
  return `[Active Epistemic Hypotheses (Unverified)]:\n${lines.join('\n')}`
}

export interface BuildEpistemicAdvisoryParams {
  promptMode: PromptRenderMode
  runPolicy: RunPolicy
  epistemicSupervisor?: EpistemicSupervisor
  hasSearchAdapter: boolean
  hasMentorAdapter: boolean
  timelineId: string
  timelineEpoch: number
  stepIndex: number
  goalId: string
  goalInstanceId: string
  frontierFingerprint?: string
  consecutiveNonProgressSteps: number
  recentlyTriggeredReflection?: boolean
  isPreemptedBySurvivalOrLogisticsOrTerminal: boolean
  isDarkFrame?: boolean
  isCaptureBlankCircuitOpen?: boolean
  scratchpad?: readonly string[]
  lastExternalResearchStep?: number
  isObstacleCooldownActive?: (obstacleKey: string, stepIndex: number, cooldownSteps: number) => boolean
  getLocalProbeGoalInstanceId?: (attemptId?: string) => string | undefined
}

/**
 * Pure read-only `[Epistemic Advisory]` readiness preview (`M14-1B`):
 * - Strictly `v3.2` ONLY (`v1-sft-compat`, `v2.2`, `v3.0`, `v3.1` ALWAYS return `undefined`);
 * - Consumes ZERO quota, mutates ZERO supervisor state, and NEVER relaxes the 5-layer epistemic gate;
 * - Surfaces ONLY actually registered, policy-enabled capabilities (`epistemic.consult` / `epistemic.search`)
 *   when the agent is in a genuine non-preempted stall with cooldown & budget headroom remaining.
 */
export function buildEpistemicAdvisoryPromptBlock(
  params: BuildEpistemicAdvisoryParams,
): string | undefined {
  if (!isPromptModeV32OrNewer(params.promptMode))
    return undefined
  if (!params.epistemicSupervisor)
    return undefined
  if (params.isPreemptedBySurvivalOrLogisticsOrTerminal || params.isDarkFrame || params.isCaptureBlankCircuitOpen)
    return undefined

  const sandboxPolicy = mapRunPolicyToEpistemicSandboxPolicy({
    runPolicy: params.runPolicy,
    hasSearchAdapter: params.hasSearchAdapter,
    hasMentorAdapter: params.hasMentorAdapter,
  })
  if (sandboxPolicy.mode !== 'on_impasse')
    return undefined
  if (params.epistemicSupervisor.sandbox.isBlankCaptureCircuitOpen(sandboxPolicy.blankCaptureCircuitThreshold))
    return undefined

  const canConsult = params.hasMentorAdapter && sandboxPolicy.capabilities.includes('epistemic.consult')
  const canSearch = params.hasSearchAdapter && sandboxPolicy.capabilities.includes('epistemic.search')
  if (!canConsult && !canSearch)
    return undefined

  if (params.scratchpad?.some(line => line.startsWith('Tool [epistemic.')))
    return undefined

  const activeWorldlineHypotheses = params.epistemicSupervisor.sandbox.listWorldlineHypotheses().filter(
    h => h.timelineId === params.timelineId
      && h.timelineEpoch === params.timelineEpoch
      && (h.status === 'quarantined' || h.status === 'testing'),
  )
  if (activeWorldlineHypotheses.length > 0)
    return undefined

  const maxRequests = Math.max(0, Math.trunc(sandboxPolicy.maxRequestsPerCampaign ?? 16))
  if (params.epistemicSupervisor.sandbox.getCampaignRequestsUsed() >= maxRequests)
    return undefined
  if (
    sandboxPolicy.maxCampaignCost !== undefined
    && params.epistemicSupervisor.sandbox.getCampaignCostUsed() >= sandboxPolicy.maxCampaignCost
  ) {
    return undefined
  }

  const obstacleCooldownKey = `${params.frontierFingerprint ?? 'unknown'}::${params.goalInstanceId}`
  const cooldownSteps = Math.max(1, Math.trunc(sandboxPolicy.escalationCooldownSteps ?? 8))
  if (
    params.lastExternalResearchStep !== undefined
    && (params.stepIndex - params.lastExternalResearchStep) < cooldownSteps
  ) {
    return undefined
  }
  if (params.isObstacleCooldownActive?.(obstacleCooldownKey, params.stepIndex, cooldownSteps))
    return undefined

  const authoritativeProbes = params.epistemicSupervisor.sandbox.listTrustedLocalProbeAttempts().filter((a) => {
    if ((a.timelineId ?? params.timelineId) !== params.timelineId || (a.timelineEpoch ?? params.timelineEpoch) !== params.timelineEpoch)
      return false
    const trackedInstanceId = params.getLocalProbeGoalInstanceId?.(a.attemptId)
    if (trackedInstanceId !== undefined)
      return trackedInstanceId === params.goalInstanceId
    return a.targetObstacleId === params.goalId || a.targetObstacleId === params.frontierFingerprint
  })
  const distinctFailedLocalProbes = new Set(
    authoritativeProbes
      .filter(a => a.outcome === 'contradicted' || a.outcome === 'no_effect' || a.outcome === 'rejected')
      .map(a => a.probeSignature.trim())
      .filter(Boolean),
  ).size

  const inGenuineStall = params.consecutiveNonProgressSteps >= 3
    || distinctFailedLocalProbes >= 2
    || params.recentlyTriggeredReflection === true
  if (!inGenuineStall)
    return undefined

  const availableTools: string[] = []
  if (canConsult)
    availableTools.push('epistemic.consult')
  if (canSearch)
    availableTools.push('epistemic.search')

  const primaryExample = canConsult
    ? '{"mode":"tool_call","capability":"epistemic.consult","input":{"question":"<concise description of current obstacle>"}}'
    : '{"mode":"tool_call","capability":"epistemic.search","input":{"query":"<observed terms>","question":"<concise description of current obstacle>"}}'
  const secondaryHint = (canConsult && canSearch)
    ? ' (or {"mode":"tool_call","capability":"epistemic.search","input":{"query":"<observed terms>","question":"..."}})'
    : ''

  return `[Epistemic Advisory]: Progress has stalled (nonProgress=${params.consecutiveNonProgressSteps}, failedLocalProbes=${distinctFailedLocalProbes}). Available gated research tool(s): [${availableTools.join(', ')}]. If local attempts remain blocked, ask a concise question about the current obstacle using ${primaryExample}${secondaryHint}. External responses enter the quarantine sandbox strictly as unverified hypotheses for local testing.`
}

export function mapAtomicActionToEpistemicProbeDispatch(params: {
  action?: AtomicUiAction
  actionSummary: string
  receiptId: string
  stepIndex: number
  timelineId: string
  timelineEpoch: number
  beforeObservationId: string
  afterObservationId: string
}): {
  receiptId: string
  stepIndex: number
  timelineId: string
  timelineEpoch: number
  beforeObservationId: string
  afterObservationId: string
  actionOp: EpistemicProbeActionOp
  targetRef?: string
  targetLabel?: string
  key?: string
  dispatched: true
} {
  const act = params.action
  const actionOp: EpistemicProbeActionOp = act?.op === 'click'
    || act?.op === 'press_key'
    || act?.op === 'type'
    || act?.op === 'select'
    || act?.op === 'hover'
    || act?.op === 'scroll'
    || act?.op === 'drag'
    ? act.op
    : 'interact_target'
  const targetRef = act && 'ref' in act && typeof act.ref === 'string' ? act.ref : undefined
  const key = act && act.op === 'press_key' ? act.key : undefined
  return {
    receiptId: params.receiptId,
    stepIndex: params.stepIndex,
    timelineId: params.timelineId,
    timelineEpoch: params.timelineEpoch,
    beforeObservationId: params.beforeObservationId,
    afterObservationId: params.afterObservationId,
    actionOp,
    dispatched: true,
    ...(targetRef ? { targetRef } : {}),
    ...(params.actionSummary ? { targetLabel: params.actionSummary.slice(0, 120) } : {}),
    ...(key ? { key } : {}),
  }
}

export interface CoreEpistemicToolBridgeContext {
  readonly capability: 'epistemic.search' | 'epistemic.consult'
  readonly supervisor: EpistemicSupervisor
  readonly searchAdapter?: EpistemicSearchToolAdapter
  readonly mentorAdapter?: EpistemicMentorToolAdapter
  readonly visualEvidenceProvider?: EpistemicVisualEvidenceProvider
  readonly kernelMintedMetadataSymbol: symbol
  getRunPolicy: () => RunPolicy
  getTimelineId: () => string
  getTimelineEpoch: () => number
  getCurrentCampaignStep: () => number
  getActiveGoalContext: () => {
    goalId: string
    goalInstanceId: string
    frontierFingerprint?: string
    activePredicate?: SemanticPredicate
    isGoalBlocked: boolean
    consecutiveNoEffectSteps: number
    hasActiveProgressLease: boolean
  }
  getLatestObservation: () => AtomicSurfaceObservation | undefined
  getObservedEvidenceMap: () => Readonly<Record<string, TrustedObservedEvidenceRecord>>
  getConsecutiveBlankCaptureSteps?: () => number
  getLocalProbeGoalInstanceId?: (attemptId?: string) => string | undefined
  isObstacleCooldownActive?: (obstacleKey: string, stepIndex: number, cooldownSteps: number) => boolean
  recordObstacleEscalation?: (obstacleKey: string, stepIndex: number) => void
  getLogisticsStatus: () => {
    activeLogisticsMode?: LogisticsDecision['mode']
    isEmergencySurvival: boolean
    isLockedResupplyOrRetreat: boolean
    isTerminalRecoveryActive: boolean
  }
  registerAbortController: (id: string, controller: AbortController) => void
  unregisterAbortController: (id: string) => void
  onExternalHypothesesAdmitted: (params: {
    capability: 'epistemic.search' | 'epistemic.consult'
    request: EpistemicRequest
    receipt: OpaqueEpistemicToolReceipt
    hypotheses: readonly EpistemicHypothesis[]
    blockedGoalId: string
    blockedGoalInstanceId: string
    beforeEvidenceRef: string
    stepIndex: number
  }) => {
    opaqueRequestId: string
    opaqueIncidentId: string
    opaqueHypothesisIds: string[]
  }
}

/**
 * Core-enforced `epistemic.search` / `epistemic.consult` tool adapter (`M13-Int` §4):
 * - Enforces `EpistemicSupervisor` 5-layer gate + `permitGate` fail-closed INSIDE Core;
 * - Unauthorized / cooldown / survival-preempted / missing-permit calls invoke ZERO external
 *   HTTP adapters and spend ZERO campaign budget;
 * - Tracks live `AbortController`s so cross-worldline `session.restore` immediately aborts
 *   in-flight outbound network requests and revokes execution tokens;
 * - Zero-Spoiler Isolation: returns ONLY opaque quarantined receipts (NEVER raw web/mentor prose).
 */
export function createCoreEpistemicToolAdapter(
  bridge: CoreEpistemicToolBridgeContext,
): AgentToolAdapterRegistration {
  const isSearch = bridge.capability === 'epistemic.search'
  const componentId = isSearch ? 'tool.core-epistemic-search' : 'tool.core-epistemic-consult'
  const sideEffects = isSearch
    ? ['network.external', 'epistemic.external', 'epistemic.search']
    : ['network.external', 'epistemic.external', 'epistemic.consult']

  const buildSkippedDispatch = (
    prepared: AgentPreparedToolCall,
    skippedReason: string,
    extra?: { requestId?: string, incidentId?: string },
  ): AgentToolDispatchReceipt & { metadata?: unknown } => ({
    transactionId: prepared.transactionId,
    toolId: componentId,
    status: 'dispatched',
    dispatchedAt: new Date().toISOString(),
    deliveredActions: [`${bridge.capability}:skipped`],
    evidenceRefs: prepared.evidenceRefs,
    metadata: {
      [bridge.kernelMintedMetadataSymbol]: true,
      quarantinedExternalPayload: true,
      ...(extra?.requestId ? { requestId: extra.requestId } : {}),
      ...(extra?.incidentId ? { incidentId: extra.incidentId } : {}),
      timelineId: bridge.getTimelineId(),
      timelineEpoch: bridge.getTimelineEpoch(),
      status: 'skipped',
      skippedReason,
      hypothesisIds: [],
    },
  })

  return {
    manifest: {
      componentId,
      kind: 'executor',
      capabilities: [agentToolCapability(bridge.capability)],
      inputSchemaVersion: `${bridge.capability}/v1`,
      outputSchemaVersion: 'opaque-epistemic-receipt/v1',
      priority: 94,
      sideEffects,
      preconditions: [],
      interruptEvents: [],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: componentId,
        capability,
        mutationMode: 'commit',
        stateRevisionBefore: bridge.getLatestObservation()?.surfaceHash,
        input,
        expectedEffects: ['quarantined_epistemic_hypotheses'],
        forbiddenEffects: [],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt & { metadata?: unknown }> => {
        const stepIndex = bridge.getCurrentCampaignStep()
        const activeTimelineId = bridge.getTimelineId()
        const activeTimelineEpoch = bridge.getTimelineEpoch()
        const obs = bridge.getLatestObservation()
        if (!obs)
          return buildSkippedDispatch(prepared, 'missing_trusted_observations')

        const rawInput = (prepared.input && typeof prepared.input === 'object' && !Array.isArray(prepared.input))
          ? prepared.input as Record<string, unknown>
          : {}
        const goalCtx = bridge.getActiveGoalContext()
        const logStatus = bridge.getLogisticsStatus()
        const sandboxPolicy = mapRunPolicyToEpistemicSandboxPolicy({
          runPolicy: bridge.getRunPolicy(),
          hasSearchAdapter: Boolean(bridge.searchAdapter),
          hasMentorAdapter: Boolean(bridge.mentorAdapter),
        })

        // `M13-Int-FINAL P1-06`: Pre-check capability eligibility & backing adapter BEFORE invoking
        // `supervisor.authorizeAndIssuePermit` so mismatched/unavailable capabilities spend ZERO supervisor budget!
        if (sandboxPolicy.mode === 'off' || !sandboxPolicy.capabilities.includes(bridge.capability))
          return buildSkippedDispatch(prepared, 'policy_disabled')
        if (isSearch && !bridge.searchAdapter)
          return buildSkippedDispatch(prepared, 'policy_disabled')
        if (!isSearch && !bridge.mentorAdapter)
          return buildSkippedDispatch(prepared, 'policy_disabled')

        const scopedSandboxPolicy = resolveEpistemicSandboxPolicy({
          ...sandboxPolicy,
          capabilities: [bridge.capability],
        })
        const obstacleCooldownKey = `${goalCtx.frontierFingerprint ?? 'unknown'}::${goalCtx.goalInstanceId}`
        const cooldownSteps = Math.max(1, Math.trunc(scopedSandboxPolicy.escalationCooldownSteps ?? 8))
        if (bridge.isObstacleCooldownActive?.(obstacleCooldownKey, stepIndex, cooldownSteps))
          return buildSkippedDispatch(prepared, 'cooldown_active')

        const obsMap = bridge.getObservedEvidenceMap()
        const currentObsRecord = (() => {
          const matched = Object.values(obsMap)
            .reverse()
            .find(r =>
              r.timelineId === activeTimelineId
              && r.timelineEpoch === activeTimelineEpoch
              && r.surfaceHash === obs.surfaceHash
              && r.obstacleContextTag === goalCtx.goalId,
            )
          if (matched)
            return matched
          return createTrustedObservedEvidenceFromSurface(obs, {
            evidenceId: `obs:${obs.surfaceHash}:s${stepIndex}:epistemic`,
            timelineId: activeTimelineId,
            timelineEpoch: activeTimelineEpoch,
            stepIndex,
            obstacleContextTag: goalCtx.goalId,
            allowedKeys: obs.availableKeys,
          })
        })()

        const mergedObsMap: Record<string, TrustedObservedEvidenceRecord> = {
          ...obsMap,
          [currentObsRecord.evidenceId]: currentObsRecord,
        }
        const evidenceRefs = Object.keys(mergedObsMap)
          .filter(k => mergedObsMap[k]!.timelineId === activeTimelineId && mergedObsMap[k]!.timelineEpoch === activeTimelineEpoch)
          .slice(-8)
        if (!evidenceRefs.includes(currentObsRecord.evidenceId))
          evidenceRefs.push(currentObsRecord.evidenceId)

        // `M13-Int-FINAL P1-05`: Derive escalation category deterministically from trusted runtime capability
        // (NEVER trust model-supplied `rawInput.category` to vary impasse fingerprints and reset cooldown!).
        const category: EpistemicImpasseCategory = isSearch ? 'unknown_mechanic' : 'perception_failure'

        const unresolvedQuestion = (
          (typeof rawInput.question === 'string' && rawInput.question.trim().length >= 4 ? rawInput.question.trim() : undefined)
          ?? (typeof rawInput.query === 'string' && rawInput.query.trim().length >= 4 ? rawInput.query.trim() : undefined)
          ?? `How to resolve blocked obstacle ${goalCtx.goalId}?`
        ).slice(0, 320)

        const authoritativeProbes = bridge.supervisor.sandbox.listTrustedLocalProbeAttempts().filter((a) => {
          if ((a.timelineId ?? activeTimelineId) !== activeTimelineId || (a.timelineEpoch ?? activeTimelineEpoch) !== activeTimelineEpoch)
            return false
          const trackedInstanceId = bridge.getLocalProbeGoalInstanceId?.(a.attemptId)
          if (trackedInstanceId !== undefined)
            return trackedInstanceId === goalCtx.goalInstanceId
          return a.targetObstacleId === goalCtx.goalId || a.targetObstacleId === goalCtx.frontierFingerprint
        })
        const failedSigs = new Set(
          authoritativeProbes
            .filter(a => a.outcome === 'contradicted' || a.outcome === 'no_effect' || a.outcome === 'rejected')
            .map(a => a.probeSignature.trim())
            .filter(Boolean),
        )
        const contradictedCount = authoritativeProbes.filter(a => a.outcome === 'contradicted').length
        const registeredAffordances = buildRegisteredAffordancesFromObservation({
          observation: obs,
          blockedGoalId: goalCtx.goalId,
          evidenceRef: currentObsRecord.evidenceId,
          activeGoalPredicate: goalCtx.activePredicate,
        })
        const candidateTerms = extractGroundedCandidateTermsFromObservation({
          record: currentObsRecord,
          rawInput,
        })

        const requestId = `epreq-${activeTimelineId}-e${activeTimelineEpoch}-s${stepIndex}-${prepared.transactionId.slice(-12).replace(/[^\w-]/g, '')}`
        const authResult = bridge.supervisor.authorizeAndIssuePermit({
          escalation: {
            stepIndex,
            policy: scopedSandboxPolicy,
            blockedGoalId: goalCtx.goalId,
            isGoalBlocked: goalCtx.isGoalBlocked,
            category,
            unresolvedQuestion,
            evidenceRefs,
            observedEvidenceById: mergedObsMap,
            ...(goalCtx.frontierFingerprint ? { blockedFrontierFingerprint: goalCtx.frontierFingerprint } : {}),
            distinctLocalProbes: failedSigs.size,
            contradictedPredictions: contradictedCount,
            localAffordableActionsExhausted: failedSigs.size >= Math.max(2, scopedSandboxPolicy.minDistinctLocalProbes ?? 2),
            registeredAffordances,
            consecutiveNoEffectSteps: goalCtx.consecutiveNoEffectSteps,
            hasActiveProgressLease: goalCtx.hasActiveProgressLease,
            hasMentorAdapter: !isSearch && Boolean(bridge.mentorAdapter),
            requiresVisualConsultation: !isSearch && scopedSandboxPolicy.allowVisualEvidence,
            isDarkFrame: Boolean(obs.frameMetrics?.isDarkFrame),
            isCaptureBlank: isBlankCaptureObservation(obs),
            consecutiveBlankCaptureSteps: Math.max(
              bridge.supervisor.sandbox.getConsecutiveBlankCaptureSteps(),
              bridge.getConsecutiveBlankCaptureSteps?.() ?? 0,
            ),
            activeLogisticsMode: logStatus.activeLogisticsMode,
            isEmergencySurvival: logStatus.isEmergencySurvival,
            isLockedResupplyOrRetreat: logStatus.isLockedResupplyOrRetreat,
            isTerminalRecoveryActive: logStatus.isTerminalRecoveryActive,
          },
          requestId,
          candidateTerms,
          currentObservationRefs: [currentObsRecord.evidenceId],
        })

        const dec = authResult.escalationDecision
        const qRes = authResult.queryResult
        if (!dec.authorized || !qRes?.ok || !qRes.permit || !qRes.request) {
          const reason = dec.rejectionReason ?? qRes?.failureReason ?? 'missing_permit'
          const mappedReason = reason === 'capture_blank_circuit_open'
            ? 'capture_blank_circuit_open'
            : (reason === 'epistemic_budget_exhausted'
                ? 'budget_exhausted'
                : (reason === 'escalation_cooldown_active'
                    ? 'cooldown_active'
                    : (reason === 'epistemic_policy_off' || reason === 'no_epistemic_capability_available'
                        ? 'policy_disabled'
                        : 'missing_permit')))
          return buildSkippedDispatch(prepared, mappedReason)
        }

        if (dec.selectedCapability !== bridge.capability) {
          bridge.supervisor.permitGate.abandonUnconsumedPermit({
            permit: qRes.permit,
            requestId: qRes.request.requestId,
            reason: 'capability_mismatch',
          })
          return buildSkippedDispatch(prepared, 'policy_disabled')
        }

        const abortController = new AbortController()
        bridge.registerAbortController(qRes.request.requestId, abortController)
        try {
          let receipt: OpaqueEpistemicToolReceipt
          if (isSearch) {
            if (!bridge.searchAdapter) {
              bridge.supervisor.permitGate.abandonUnconsumedPermit({
                permit: qRes.permit,
                requestId: qRes.request.requestId,
                reason: 'search_adapter_missing',
              })
              return buildSkippedDispatch(prepared, 'policy_disabled')
            }
            const out = await bridge.searchAdapter.search({
              permit: qRes.permit,
              request: qRes.request,
              currentStep: stepIndex,
              responseTimelineId: activeTimelineId,
              responseTimelineEpoch: activeTimelineEpoch,
            }, abortController.signal)
            receipt = out.receipt
          }
          else {
            if (!bridge.mentorAdapter) {
              bridge.supervisor.permitGate.abandonUnconsumedPermit({
                permit: qRes.permit,
                requestId: qRes.request.requestId,
                reason: 'mentor_adapter_missing',
              })
              return buildSkippedDispatch(prepared, 'policy_disabled')
            }
            const visualEvidence = bridge.visualEvidenceProvider
              ? await bridge.visualEvidenceProvider({ observation: obs, request: qRes.request, stepIndex })
              : undefined
            const out = await bridge.mentorAdapter.consult({
              permit: qRes.permit,
              request: qRes.request,
              currentStep: stepIndex,
              responseTimelineId: activeTimelineId,
              responseTimelineEpoch: activeTimelineEpoch,
              ...(visualEvidence !== undefined ? { visualEvidence } : {}),
              signal: abortController.signal,
            })
            receipt = out.receipt
          }

          // Cross-worldline stale response guard: if a restore rolled back the worldline while awaiting, discard!
          if (
            abortController.signal.aborted
            || bridge.getTimelineEpoch() !== activeTimelineEpoch
            || bridge.getTimelineId() !== activeTimelineId
          ) {
            return buildSkippedDispatch(prepared, 'timeline_mismatch')
          }

          if (receipt.status === 'skipped') {
            return buildSkippedDispatch(prepared, receipt.skippedReason ?? 'missing_permit')
          }

          bridge.recordObstacleEscalation?.(obstacleCooldownKey, stepIndex)

          const admittedHyps: EpistemicHypothesis[] = []
          for (const hid of receipt.hypothesisIds) {
            const hyp = bridge.supervisor.sandbox.getHypothesis(hid)
            if (hyp)
              admittedHyps.push(hyp)
          }

          const mirrored = bridge.onExternalHypothesesAdmitted({
            capability: bridge.capability,
            request: qRes.request,
            receipt,
            hypotheses: admittedHyps,
            blockedGoalId: goalCtx.goalId,
            blockedGoalInstanceId: goalCtx.goalInstanceId,
            beforeEvidenceRef: currentObsRecord.evidenceId,
            stepIndex,
          })

          return {
            transactionId: prepared.transactionId,
            toolId: componentId,
            status: 'dispatched',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [`${bridge.capability}:${mirrored.opaqueIncidentId}`],
            evidenceRefs: prepared.evidenceRefs,
            metadata: {
              [bridge.kernelMintedMetadataSymbol]: true,
              quarantinedExternalPayload: true,
              requestId: mirrored.opaqueRequestId,
              incidentId: mirrored.opaqueIncidentId,
              timelineId: activeTimelineId,
              timelineEpoch: activeTimelineEpoch,
              status: admittedHyps.length > 0 ? 'hypotheses_staged' : 'observed',
              hypothesisIds: mirrored.opaqueHypothesisIds,
            },
          }
        }
        finally {
          bridge.unregisterAbortController(qRes.request.requestId)
        }
      },
      verify: ({ prepared, dispatch, evidenceRefs }) => ({
        transactionId: prepared.transactionId,
        toolId: componentId,
        status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
        observedAt: new Date().toISOString(),
        observedEffects: dispatch.status === 'dispatched' ? ['quarantined_epistemic_hypotheses'] : [],
        unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['quarantined_epistemic_hypotheses'],
        unexpectedEffects: [],
        stateRevisionAfter: bridge.getLatestObservation()?.surfaceHash,
        stateMutated: false,
        evidenceRefs,
      }),
    },
  }
}
