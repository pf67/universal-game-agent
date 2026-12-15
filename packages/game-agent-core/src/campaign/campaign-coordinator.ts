import type { UnifiedStateGraph } from '../memory/state-graph'
import type { GenericVisualPlaceMemory } from '../memory/visual-place-memory'
import type { ObjectiveNode, ObjectiveNodeSpec } from '../objectives/objective-tree'
import type { SemanticPredicate } from '../objectives/predicates'
import type {
  ActiveObjectiveBudgetState,
  CampaignBudgetState,
  CampaignGoalNode,
  CampaignOutcome,
  CampaignResourceChannelSnapshot,
  MilestoneTombstone,
  ProgressLeaseState,
  SuspendedFrontierBookmark,
} from './campaign-contracts'
import type { ProgressRatchetState } from './progress-ratchet'

import {
  computeCanonicalObjectiveLeaseScopeKey,
  evaluateMergedObjectiveScopeLeaseEligibility,
  resolveCanonicalObjectiveSpecScopeKey,
} from '../objectives/objective-tree'
import { evaluateSemanticPredicate } from '../objectives/predicates'
import { createCampaignBudgetState } from './campaign-contracts'
import { DEFAULT_PREREQ_STATE_VERSION } from './milestone-tombstone'
import { createProgressRatchetState } from './progress-ratchet'

let nextKernelPreemptionInstanceSeq = 0

/**
 * Monotonic kernel preemption instance generator (`M13-1-R8 P1-03`):
 * every genuine preemption receives a brand-new kernel-minted instance ID, ignoring any
 * candidate/caller-supplied `preemptionInstanceId` so verified historical IDs can never be replayed!
 */
export function mintKernelPreemptionInstanceId(
  goalId: string,
  timelineEpoch: number,
  stepIndex: number,
): string {
  nextKernelPreemptionInstanceSeq += 1
  return `kpinst:${goalId}:e${timelineEpoch}:s${stepIndex}:${nextKernelPreemptionInstanceSeq}`
}

export type ObjectiveArbitrationLayer
  = | 'terminal_recovery'
    | 'emergency_survival'
    | 'locked_logistics'
    | 'hypothesis_verification'
    | 'resume_bookmark'
    | 'standard_p0_p1_p2'

const ARBITRATION_PRIORITY_RANK: Readonly<Record<ObjectiveArbitrationLayer, number>> = {
  terminal_recovery: 600,
  emergency_survival: 500,
  locked_logistics: 400,
  hypothesis_verification: 300,
  resume_bookmark: 200,
  standard_p0_p1_p2: 100,
}

export function getArbitrationPriorityRank(layer: ObjectiveArbitrationLayer): number {
  return ARBITRATION_PRIORITY_RANK[layer]
}

export interface ArbitrationCandidateProposal {
  layer: ObjectiveArbitrationLayer
  goalId: string
  objectiveInstanceId?: string
  preemptionInstanceId?: string
  parentGoalId?: string
  title: string
  objectiveSpec: ObjectiveNodeSpec
  taskSemanticKey?: string
  prereqStateVersion?: string
  targetFingerprint?: string
  linkedLeadIds?: string[]
  originalPriority?: number
  frontierFingerprint?: string
  requireReturnToFrontier?: boolean
  resumePredicates?: SemanticPredicate[]
  reason: string
}

export interface ScopedProgressLeaseRecord {
  leaseScopeKey: string
  bestRemainingDistance?: number
  cumulativeActiveSteps: number
  stepsSinceLastRenewal: number
  leaseHorizonSteps?: number
  leaseExtensionsCount: number
  effectiveMaxActiveSteps?: number
  stalled: boolean
}

export function computeProgressLeaseScopeKey(params: {
  taskSemanticKey?: string
  targetFingerprint: string
  prereqStateVersion?: string
  worldlineMilestoneCount?: number
}): string {
  return computeCanonicalObjectiveLeaseScopeKey({
    taskSemanticKey: params.taskSemanticKey,
    targetFingerprint: params.targetFingerprint,
    prereqStateVersion: params.prereqStateVersion ?? DEFAULT_PREREQ_STATE_VERSION,
    worldlineMilestoneCount: params.worldlineMilestoneCount,
  })
}

export interface CampaignCoordinatorState {
  campaignId: string
  rootIntent: string
  timelineEpoch: number
  activeGoalId?: string
  activeLayer?: ObjectiveArbitrationLayer
  goals: Record<string, CampaignGoalNode>
  campaignBudget: CampaignBudgetState
  activeObjectiveBudgets: Record<string, ActiveObjectiveBudgetState>
  progressLeases: Record<string, ProgressLeaseState>
  leaseLedgerByScopeKey: Record<string, ScopedProgressLeaseRecord>
  tombstones: MilestoneTombstone[]
  bookmarks: SuspendedFrontierBookmark[]
  ratchet: ProgressRatchetState
  resources: CampaignResourceChannelSnapshot[]
  knownSafeAnchorKeys: string[]
  verifiedPreemptorInstanceIds?: string[]
  pendingPostDefeatReorg: boolean
  pendingClearCandidate: boolean
  lastOutcome: CampaignOutcome
}

export function createCampaignCoordinatorState(params: {
  campaignId: string
  rootIntent: string
  maxCampaignActions?: number
  timelineEpoch?: number
}): CampaignCoordinatorState {
  const epoch = params.timelineEpoch ?? 0
  const rootGoalId = `campaign-root:${params.campaignId}`
  const rootNode: CampaignGoalNode = {
    goalId: rootGoalId,
    level: 'campaign',
    title: params.rootIntent.trim(),
    status: 'active',
    prerequisiteGoalIds: [],
    successSignals: [],
    falsificationSignals: [],
    evidenceRefs: [],
    activeStepsSpent: 0,
    lastVerifiedProgressStep: 0,
  }
  return {
    campaignId: params.campaignId,
    rootIntent: params.rootIntent.trim(),
    timelineEpoch: epoch,
    goals: {
      [rootGoalId]: rootNode,
    },
    campaignBudget: createCampaignBudgetState(params.maxCampaignActions ?? 10_000),
    activeObjectiveBudgets: {},
    progressLeases: {},
    leaseLedgerByScopeKey: {},
    tombstones: [],
    bookmarks: [],
    ratchet: createProgressRatchetState(epoch),
    resources: [],
    knownSafeAnchorKeys: [],
    verifiedPreemptorInstanceIds: [],
    pendingPostDefeatReorg: false,
    pendingClearCandidate: false,
    lastOutcome: 'in_progress',
  }
}

/**
 * Computes strictly DIRECTED shortest-path hop distance `d_t` from `fromNodeKey` to
 * `targetNodeKey` across `UnifiedStateGraph` and/or `GenericVisualPlaceMemory` (`M13-1` §4.3).
 *
 * Invariant: NEVER invents an unverified reverse edge `B -> A` from `A -> B`, and NEVER
 * treats `restoredFrom` checkpoint history as a spatial movement edge.
 */
export function computeVerifiedDirectedRemainingDistance(params: {
  fromNodeKey?: string
  targetNodeKey?: string
  stateGraph?: UnifiedStateGraph
  placeMemory?: GenericVisualPlaceMemory
}): number | undefined {
  const fromKey = params.fromNodeKey?.trim()
  const targetKey = params.targetNodeKey?.trim()
  if (!fromKey || !targetKey)
    return undefined
  if (fromKey === targetKey)
    return 0

  const adjacency = new Map<string, Set<string>>()
  const addDirectedEdge = (u: string, v: string) => {
    if (!u || !v || u === v)
      return
    let neighbors = adjacency.get(u)
    if (!neighbors) {
      neighbors = new Set<string>()
      adjacency.set(u, neighbors)
    }
    neighbors.add(v)
  }

  if (params.stateGraph) {
    for (const [src, node] of Object.entries(params.stateGraph.nodes)) {
      for (const destMap of Object.values(node.transitions)) {
        for (const edge of Object.values(destMap)) {
          if (edge.count > 0)
            addDirectedEdge(src, edge.toSceneKey)
        }
      }
    }
  }

  if (params.placeMemory) {
    for (const anchor of params.placeMemory.anchors) {
      for (const destMap of Object.values(anchor.transitions ?? {})) {
        for (const edge of Object.values(destMap)) {
          if (edge.count > 0 && anchor.placeId && edge.toPlaceId)
            addDirectedEdge(anchor.placeId, edge.toPlaceId)
        }
      }
    }
  }

  const visited = new Set<string>([fromKey])
  const queue: Array<{ key: string, dist: number }> = [{ key: fromKey, dist: 0 }]
  while (queue.length > 0) {
    const curr = queue.shift()!
    const neighbors = adjacency.get(curr.key)
    if (!neighbors)
      continue
    for (const nxt of neighbors) {
      if (nxt === targetKey)
        return curr.dist + 1
      if (!visited.has(nxt)) {
        visited.add(nxt)
        queue.push({ key: nxt, dist: curr.dist + 1 })
      }
    }
  }

  return undefined
}

export function createProgressLeaseState(params: {
  objectiveId: string
  targetFingerprint: string
  leaseScopeKey?: string
  initialRemainingDistance?: number
  leaseHorizonSteps?: number
  leaseExtensionSteps?: number
  stepIndex: number
  inheritedBestDistance?: number
}): ProgressLeaseState {
  const initialBest = (
    params.inheritedBestDistance !== undefined && params.initialRemainingDistance !== undefined
      ? Math.min(params.inheritedBestDistance, params.initialRemainingDistance)
      : (params.inheritedBestDistance ?? params.initialRemainingDistance)
  )
  return {
    objectiveId: params.objectiveId,
    targetFingerprint: params.targetFingerprint.trim().toLowerCase(),
    ...(params.leaseScopeKey ? { leaseScopeKey: params.leaseScopeKey } : {}),
    leaseHorizonSteps: Math.max(2, Math.trunc(params.leaseHorizonSteps ?? 16)),
    leaseExtensionSteps: Math.max(2, Math.trunc(params.leaseExtensionSteps ?? 12)),
    stepsSinceLastRenewal: 0,
    ...(initialBest !== undefined ? { bestRemainingDistance: initialBest } : {}),
    verifiedWaypointKeys: [],
    lastRenewedAtStep: params.stepIndex,
    stalled: false,
  }
}

export interface ProgressLeaseStepInput {
  lease: ProgressLeaseState
  budget: ActiveObjectiveBudgetState
  stepIndex: number
  currentNodeKey?: string
  remainingDirectedDistance?: number
  dispatched: boolean
  uiChanged: boolean
  /** True ONLY when independent spatial displacement evidence confirms real topological traversal (`M13-1-R4 P1-04`). */
  hasIndependentSpatialDisplacement?: boolean
  /** True when the step merely opened/closed a menu, inventory, or modal overlay (`M13-1` §4.3 anti-cheat). */
  isMenuOrModalToggle?: boolean
  /** True when `remainingDirectedDistance` changed solely due to planner re-estimation without physical movement. */
  isReplanEstimateOnly?: boolean
  /** True when an explicit prerequisite / locked obstacle on the goal was newly verified this step. */
  prerequisiteNewlySatisfied?: boolean
}

export interface ProgressLeaseEvaluationResult {
  lease: ProgressLeaseState
  budget: ActiveObjectiveBudgetState
  renewed: boolean
  enteredStalled: boolean
  renewalReason?: 'directed_distance_decreased' | 'prerequisite_satisfied'
}

/**
 * Evaluates and renews `ProgressLeaseState` + `ActiveObjectiveBudgetState` on an `'active'` step (`M13-1` §4.3 & `F3`):
 * - Renews tactical execution budget whenever verified directed remaining cost strictly drops (`d_t < d_best`)
 *   across a settled physical transition, allowing 60+ step multi-map navigation to run to completion
 *   without false step-18 `dead_end` truncation.
 * - Strictly rejects renewal on menu/modal toggles, back-and-forth `A <-> B` loops, unrelated `sceneKey` changes
 *   where `d_t` is `undefined` or `>= d_best`, and pure replanning estimate shifts without physical traversal.
 */
export function evaluateAndRenewProgressLeaseOnActiveStep(
  input: ProgressLeaseStepInput,
): ProgressLeaseEvaluationResult {
  const nextBudget: ActiveObjectiveBudgetState = {
    ...input.budget,
    activeStepsSpent: input.budget.activeStepsSpent + 1,
  }
  const nextLease: ProgressLeaseState = {
    ...structuredClone(input.lease),
    stepsSinceLastRenewal: input.lease.stepsSinceLastRenewal + 1,
  }

  let renewed = false
  let renewalReason: ProgressLeaseEvaluationResult['renewalReason']

  const physicallyTraversed = input.hasIndependentSpatialDisplacement !== undefined
    ? Boolean(input.hasIndependentSpatialDisplacement)
    : (input.dispatched && input.uiChanged && !input.isMenuOrModalToggle && !input.isReplanEstimateOnly)

  if (input.prerequisiteNewlySatisfied && input.dispatched && !input.isMenuOrModalToggle) {
    renewed = true
    renewalReason = 'prerequisite_satisfied'
  }
  else if (
    physicallyTraversed
    && input.remainingDirectedDistance !== undefined
    && Number.isFinite(input.remainingDirectedDistance)
  ) {
    if (nextLease.bestRemainingDistance === undefined) {
      // Establish baseline without granting a free extension unless already at target (`0`).
      nextLease.bestRemainingDistance = input.remainingDirectedDistance
    }
    else if (input.remainingDirectedDistance < nextLease.bestRemainingDistance) {
      nextLease.bestRemainingDistance = input.remainingDirectedDistance
      if (input.currentNodeKey && !nextLease.verifiedWaypointKeys.includes(input.currentNodeKey)) {
        nextLease.verifiedWaypointKeys = [...nextLease.verifiedWaypointKeys, input.currentNodeKey].slice(-256)
      }
      renewed = true
      renewalReason = 'directed_distance_decreased'
    }
  }

  if (renewed) {
    nextLease.stepsSinceLastRenewal = 0
    nextLease.lastRenewedAtStep = input.stepIndex
    nextLease.stalled = false
    nextBudget.leaseExtensionsCount += 1
    nextBudget.effectiveMaxActiveSteps = Math.max(
      nextBudget.effectiveMaxActiveSteps,
      nextBudget.activeStepsSpent + nextLease.leaseExtensionSteps,
    )
    return {
      lease: nextLease,
      budget: nextBudget,
      renewed: true,
      enteredStalled: false,
      renewalReason,
    }
  }

  const budgetReached = nextBudget.activeStepsSpent >= nextBudget.effectiveMaxActiveSteps
  const leaseExpired = nextLease.stepsSinceLastRenewal >= nextLease.leaseHorizonSteps
  const enteredStalled = budgetReached || leaseExpired
  if (enteredStalled)
    nextLease.stalled = true

  return {
    lease: nextLease,
    budget: nextBudget,
    renewed: false,
    enteredStalled,
  }
}

/**
 * Arbitrates incoming candidate goals across the 6-tier M13 priority hierarchy (`M13-1` §2 & `F2`):
 * `terminal_recovery (600) > emergency_survival (500) > locked_logistics (400) > hypothesis_verification (300) > resume_bookmark (200) > standard_p0_p1_p2 (100)`.
 *
 * When a higher-priority candidate preempts an `'active'` objective:
 * 1. Marks the previous objective `'suspended'` (freezing `activeStepsSpent` — zero budget burned while suspended!);
 * 2. Saves a `SuspendedFrontierBookmark` recording `remainingActiveBudget` and `linkedLeadIds`;
 * 3. Activates the preempting objective (inheriting `bestRemainingDistance` if an objective with the
 *    same `targetFingerprint` existed previously so goal renaming can never reset distance leases!).
 */
export function arbitrateCampaignObjectives(params: {
  state: CampaignCoordinatorState
  candidates: readonly ArbitrationCandidateProposal[]
  currentFrontierFingerprint: string
  currentTimelineId?: string
  initialRemainingDistance?: number
  verifiedPreemptorGoalIds?: ReadonlySet<string>
  verifiedPreemptorInstanceIds?: ReadonlySet<string>
  existingObjectiveNodes?: readonly ObjectiveNode[]
  validateCandidateForActivation?: (candidate: ArbitrationCandidateProposal) => boolean
  predicateContext?: Parameters<typeof evaluateSemanticPredicate>[1]
  stepIndex: number
}): {
  state: CampaignCoordinatorState
  preemptedGoalId?: string
  createdBookmark?: SuspendedFrontierBookmark
  activatedGoalId?: string
  activatedPreemptionInstanceId?: string
  resumedBookmarkId?: string
  winningCandidate?: ArbitrationCandidateProposal
} {
  if (params.candidates.length === 0)
    return { state: params.state }

  const bookmarkByGoalId = new Map<string, SuspendedFrontierBookmark>()
  for (const bm of params.state.bookmarks)
    bookmarkByGoalId.set(bm.suspendedObjectiveId, bm)

  // `M13-1-R5 P1-02`: Deterministic 6-layer tie-breaking by:
  // (1) layer rank, (2) for `resume_bookmark`, suspendedLayer rank, (3) `originalPriority`, (4) original candidate order!
  const indexed = params.candidates.map((c, idx) => ({ c, idx }))
  indexed.sort((a, b) => {
    const rankDiff = getArbitrationPriorityRank(b.c.layer) - getArbitrationPriorityRank(a.c.layer)
    if (rankDiff !== 0)
      return rankDiff
    if (a.c.layer === 'resume_bookmark' && b.c.layer === 'resume_bookmark') {
      const bmA = bookmarkByGoalId.get(a.c.goalId)
      const bmB = bookmarkByGoalId.get(b.c.goalId)
      const suspRankA = getArbitrationPriorityRank(bmA?.suspendedLayer ?? 'standard_p0_p1_p2')
      const suspRankB = getArbitrationPriorityRank(bmB?.suspendedLayer ?? 'standard_p0_p1_p2')
      if (suspRankB !== suspRankA)
        return suspRankB - suspRankA
    }
    const prioDiff = (b.c.originalPriority ?? 0) - (a.c.originalPriority ?? 0)
    if (prioDiff !== 0)
      return prioDiff
    return a.idx - b.idx
  })

  const worldlineMilestoneCountForGate = Object.keys(params.state.ratchet.worldlineProgress).length
  const verifiedInstances = new Set<string>([
    ...(params.state.verifiedPreemptorInstanceIds ?? []),
    ...(params.verifiedPreemptorInstanceIds ?? []),
  ])

  const isScopeExhaustedOrStalled = (
    scopeKey: string,
    defaultMaxBudget: number,
    extra?: {
      fallbackSpent?: number
      fallbackHorizon?: number
      fallbackSinceRenewal?: number
      fallbackStalled?: boolean
      savedLease?: SuspendedFrontierBookmark['savedLease']
    },
  ): boolean => {
    const verdict = evaluateMergedObjectiveScopeLeaseEligibility({
      scopeKey,
      defaultMaxBudget,
      fallbackSpent: extra?.fallbackSpent,
      fallbackHorizon: extra?.fallbackHorizon,
      fallbackSinceRenewal: extra?.fallbackSinceRenewal,
      fallbackStalled: extra?.fallbackStalled,
      savedLease: extra?.savedLease,
      priorLease: params.state.leaseLedgerByScopeKey[scopeKey],
      existingNodesForScope: params.existingObjectiveNodes,
    })
    return !verdict.eligible
  }

  const isCandidateEligibleToActivate = (cand: ArbitrationCandidateProposal): boolean => {
    if (cand.layer === 'resume_bookmark') {
      const matchingBookmark = params.state.bookmarks.find(b => b.suspendedObjectiveId === cand.goalId)
      const suspendedGoal = params.state.goals[cand.goalId]
      if (!matchingBookmark || !suspendedGoal || suspendedGoal.status !== 'suspended')
        return false
      if (
        matchingBookmark.invalidated
        || matchingBookmark.requiresRelocalization
        || matchingBookmark.timelineEpoch !== params.state.timelineEpoch
        || (params.currentTimelineId && matchingBookmark.timelineId && matchingBookmark.timelineId !== params.currentTimelineId)
        || !matchingBookmark.preemptingObjectiveId?.trim()
      ) {
        return false
      }
      const preemptorId = matchingBookmark.preemptingObjectiveId.trim()
      const preemptorGoal = params.state.goals[preemptorId]
      const requiredInst = matchingBookmark.preemptingInstanceId?.trim()
      // `M13-1-R7/R8 P1-03`: Mandatory `preemptingInstanceId` + timeline ownership — zero goalId-only fallback!
      if (!requiredInst)
        return false
      const preemptorVerified = Boolean(
        verifiedInstances.has(requiredInst)
        || (preemptorGoal && preemptorGoal.status === 'verified' && preemptorGoal.preemptionInstanceId === requiredInst),
      )
      if (!preemptorVerified)
        return false
      if (
        matchingBookmark.requireReturnToFrontier
        && matchingBookmark.frontierFingerprint
        && matchingBookmark.frontierFingerprint !== 'frontier-unknown'
        && params.currentFrontierFingerprint !== matchingBookmark.frontierFingerprint
      ) {
        return false
      }
      if (matchingBookmark.resumePredicates.length > 0) {
        if (!params.predicateContext)
          return false
        for (const pred of matchingBookmark.resumePredicates) {
          if (!evaluateSemanticPredicate(pred, params.predicateContext).satisfied)
            return false
        }
      }
      // `M13-1-R8 P1-05`: Unified scope lease verdict merging savedLease, active progressLease,
      // historical tree nodes, AND leaseLedgerByScopeKey (catches exhausted horizon even when ledger is empty!).
      const effectiveSpec = suspendedGoal.objectiveSpec ?? cand.objectiveSpec
      const defaultCap = suspendedGoal.maxActiveStepsBudget ?? effectiveSpec.maxStepsBudget
      const existingProgressLease = params.state.progressLeases[suspendedGoal.goalId]
      const canonicalResumeScopeKey = resolveCanonicalObjectiveSpecScopeKey({
        spec: effectiveSpec,
        taskSemanticKey: cand.taskSemanticKey,
        targetFingerprint: cand.targetFingerprint ?? effectiveSpec.targetSceneKey ?? effectiveSpec.title,
        prereqStateVersion: cand.prereqStateVersion,
        worldlineMilestoneCount: worldlineMilestoneCountForGate,
      })
      const savedLeaseScopeKey = matchingBookmark.savedLease?.leaseScopeKey
        ?? existingProgressLease?.leaseScopeKey
      const resumeExtra = {
        fallbackSpent: suspendedGoal.activeStepsSpent,
        fallbackHorizon: matchingBookmark.savedLease?.leaseHorizonSteps ?? existingProgressLease?.leaseHorizonSteps,
        fallbackSinceRenewal: Math.max(
          matchingBookmark.savedLease?.stepsSinceLastRenewal ?? 0,
          existingProgressLease?.stepsSinceLastRenewal ?? 0,
        ),
        fallbackStalled: Boolean(matchingBookmark.savedLease?.stalled || existingProgressLease?.stalled),
        savedLease: matchingBookmark.savedLease,
      }
      if (isScopeExhaustedOrStalled(canonicalResumeScopeKey, defaultCap, resumeExtra))
        return false
      if (
        savedLeaseScopeKey
        && savedLeaseScopeKey !== canonicalResumeScopeKey
        && isScopeExhaustedOrStalled(savedLeaseScopeKey, defaultCap, resumeExtra)
      ) {
        return false
      }
      return true
    }

    // `M13-1-R6..R8 P1-05`: Reject activation of any candidate whose canonical scope lease is ALREADY stalled or exhausted!
    const scopeKey = resolveCanonicalObjectiveSpecScopeKey({
      spec: cand.objectiveSpec,
      taskSemanticKey: cand.taskSemanticKey,
      targetFingerprint: cand.targetFingerprint,
      prereqStateVersion: cand.prereqStateVersion,
      worldlineMilestoneCount: worldlineMilestoneCountForGate,
    })
    return !isScopeExhaustedOrStalled(scopeKey, cand.objectiveSpec.maxStepsBudget)
  }

  const eligibleEntry = indexed.find(item =>
    isCandidateEligibleToActivate(item.c)
    && (!params.validateCandidateForActivation || params.validateCandidateForActivation(item.c)),
  )
  if (!eligibleEntry)
    return { state: params.state }
  const winner = eligibleEntry.c
  const winnerRank = getArbitrationPriorityRank(winner.layer)

  const nextState: CampaignCoordinatorState = structuredClone(params.state)
  const currentActiveId = nextState.activeGoalId
  const currentActiveGoal = currentActiveId ? nextState.goals[currentActiveId] : undefined
  const currentActiveLayer = nextState.activeLayer ?? 'standard_p0_p1_p2'
  const currentRank = currentActiveGoal && currentActiveGoal.status === 'active'
    ? getArbitrationPriorityRank(currentActiveLayer)
    : -1

  // Do NOT preempt an active goal unless the incoming candidate strictly outranks it!
  if (currentActiveGoal && currentActiveGoal.status === 'active' && winnerRank <= currentRank) {
    return { state: nextState }
  }

  let preemptedGoalId: string | undefined
  let createdBookmark: SuspendedFrontierBookmark | undefined
  let resumedBookmarkId: string | undefined
  const willPreemptActiveGoal = Boolean(
    currentActiveGoal && currentActiveGoal.status === 'active' && currentActiveGoal.goalId !== winner.goalId,
  )
  // `M13-1-R8 P1-03`: Kernel ALWAYS mints a brand-new unique `preemptionInstanceId` for every genuine
  // preemption or non-standard activation — IGNORING any candidate/caller-supplied `preemptionInstanceId`!
  const resolvedPreemptionInstanceId = (
    willPreemptActiveGoal
    || (winner.layer !== 'resume_bookmark' && winner.layer !== 'standard_p0_p1_p2')
  )
    ? mintKernelPreemptionInstanceId(winner.goalId, nextState.timelineEpoch, params.stepIndex)
    : undefined

  if (currentActiveGoal && currentActiveGoal.status === 'active' && currentActiveGoal.goalId !== winner.goalId) {
    preemptedGoalId = currentActiveGoal.goalId
    currentActiveGoal.status = 'suspended'
    const activeBudget = nextState.activeObjectiveBudgets[currentActiveGoal.goalId]
    const currentLease = nextState.progressLeases[currentActiveGoal.goalId]
    const remainingBudget = activeBudget
      ? Math.max(1, activeBudget.effectiveMaxActiveSteps - activeBudget.activeStepsSpent)
      : Math.max(1, (currentActiveGoal.maxActiveStepsBudget ?? 16) - currentActiveGoal.activeStepsSpent)

    // `M13-1-R2/R7/R8 P1-03`: Extract ALL bookmark metadata strictly from `currentActiveGoal` (the preempted
    // objective) + `currentFrontierFingerprint`, and bind mandatory kernel-minted `preemptingInstanceId` + `timelineId`!
    const wantReturnToFrontier = Boolean(currentActiveGoal.requireReturnToFrontier ?? currentActiveGoal.objectiveSpec?.requireReturnToFrontier)
    const savedResumePreds = currentActiveGoal.resumePredicates && currentActiveGoal.resumePredicates.length > 0
      ? currentActiveGoal.resumePredicates
      : (currentActiveGoal.objectiveSpec?.resumePredicates ?? [])
    createdBookmark = {
      bookmarkId: `bm:${currentActiveGoal.goalId}:s${params.stepIndex}`,
      campaignId: nextState.campaignId,
      ...(params.currentTimelineId ? { timelineId: params.currentTimelineId } : {}),
      timelineEpoch: nextState.timelineEpoch,
      parentGoalId: currentActiveGoal.parentId ?? `campaign-root:${nextState.campaignId}`,
      suspendedObjectiveId: currentActiveGoal.goalId,
      suspendedLayer: currentActiveLayer,
      preemptingObjectiveId: winner.goalId,
      preemptingInstanceId: resolvedPreemptionInstanceId!,
      linkedLeadIds: [...(currentActiveGoal.linkedLeadIds ?? [])],
      ...(currentActiveGoal.originalPriority !== undefined ? { originalPriority: currentActiveGoal.originalPriority } : {}),
      frontierFingerprint: params.currentFrontierFingerprint || currentActiveGoal.frontierFingerprint || 'frontier-unknown',
      ...(wantReturnToFrontier ? { requireReturnToFrontier: true } : {}),
      resumePredicates: structuredClone(savedResumePreds),
      remainingActiveBudget: remainingBudget,
      ...(currentLease ? { savedLease: structuredClone(currentLease) } : {}),
      progressEvidenceRefs: [...currentActiveGoal.evidenceRefs],
      suspendedAtStep: params.stepIndex,
      reason: winner.reason,
    }
    nextState.bookmarks = [...nextState.bookmarks.filter(b => b.suspendedObjectiveId !== currentActiveGoal.goalId), createdBookmark]
  }

  if (winner.layer === 'resume_bookmark') {
    const matchingBookmark = nextState.bookmarks.find(b => b.suspendedObjectiveId === winner.goalId)!
    const suspendedGoal = nextState.goals[winner.goalId]!
    suspendedGoal.status = 'active'
    if (resolvedPreemptionInstanceId) {
      suspendedGoal.preemptionInstanceId = resolvedPreemptionInstanceId
      if (suspendedGoal.objectiveSpec)
        suspendedGoal.objectiveSpec.preemptionInstanceId = resolvedPreemptionInstanceId
    }
    const resumedSpec = suspendedGoal.objectiveSpec ?? winner.objectiveSpec
    const resumedScopeKey = matchingBookmark.savedLease?.leaseScopeKey
      ?? nextState.progressLeases[suspendedGoal.goalId]?.leaseScopeKey
      ?? resolveCanonicalObjectiveSpecScopeKey({
        spec: resumedSpec,
        taskSemanticKey: winner.taskSemanticKey,
        targetFingerprint: winner.targetFingerprint ?? resumedSpec.targetSceneKey ?? resumedSpec.title,
        prereqStateVersion: winner.prereqStateVersion,
        worldlineMilestoneCount: worldlineMilestoneCountForGate,
      })
    const priorLeaseRec = nextState.leaseLedgerByScopeKey[resumedScopeKey]
    const existingProgLease = nextState.progressLeases[suspendedGoal.goalId]
    const mergedResumeVerdict = evaluateMergedObjectiveScopeLeaseEligibility({
      scopeKey: resumedScopeKey,
      defaultMaxBudget: suspendedGoal.maxActiveStepsBudget ?? resumedSpec.maxStepsBudget,
      fallbackSpent: suspendedGoal.activeStepsSpent,
      fallbackHorizon: matchingBookmark.savedLease?.leaseHorizonSteps ?? existingProgLease?.leaseHorizonSteps,
      fallbackSinceRenewal: Math.max(
        matchingBookmark.savedLease?.stepsSinceLastRenewal ?? 0,
        existingProgLease?.stepsSinceLastRenewal ?? 0,
      ),
      fallbackStalled: Boolean(matchingBookmark.savedLease?.stalled || existingProgLease?.stalled),
      savedLease: matchingBookmark.savedLease,
      priorLease: priorLeaseRec,
      existingNodesForScope: params.existingObjectiveNodes,
    })
    suspendedGoal.activeStepsSpent = mergedResumeVerdict.effectiveSpent
    suspendedGoal.maxActiveStepsBudget = mergedResumeVerdict.effectiveMaxBudget
    nextState.activeObjectiveBudgets[suspendedGoal.goalId] = {
      objectiveId: suspendedGoal.goalId,
      baseMaxActiveSteps: nextState.activeObjectiveBudgets[suspendedGoal.goalId]?.baseMaxActiveSteps ?? resumedSpec.maxStepsBudget,
      effectiveMaxActiveSteps: mergedResumeVerdict.effectiveMaxBudget,
      activeStepsSpent: mergedResumeVerdict.effectiveSpent,
      leaseExtensionsCount: mergedResumeVerdict.effectiveExtensions,
    }
    const baseResumedLease = matchingBookmark.savedLease ?? existingProgLease
    if (baseResumedLease) {
      nextState.progressLeases[suspendedGoal.goalId] = {
        ...structuredClone(baseResumedLease),
        leaseScopeKey: resumedScopeKey,
        stepsSinceLastRenewal: mergedResumeVerdict.effectiveSinceRenewal,
        leaseHorizonSteps: mergedResumeVerdict.effectiveHorizon,
        ...(mergedResumeVerdict.bestRemainingDistance !== undefined
          ? { bestRemainingDistance: mergedResumeVerdict.bestRemainingDistance }
          : {}),
        stalled: mergedResumeVerdict.stalled,
      }
    }
    nextState.leaseLedgerByScopeKey[resumedScopeKey] = {
      leaseScopeKey: resumedScopeKey,
      ...(mergedResumeVerdict.bestRemainingDistance !== undefined
        ? { bestRemainingDistance: mergedResumeVerdict.bestRemainingDistance }
        : {}),
      cumulativeActiveSteps: mergedResumeVerdict.effectiveSpent,
      stepsSinceLastRenewal: mergedResumeVerdict.effectiveSinceRenewal,
      leaseHorizonSteps: mergedResumeVerdict.effectiveHorizon,
      leaseExtensionsCount: mergedResumeVerdict.effectiveExtensions,
      effectiveMaxActiveSteps: mergedResumeVerdict.effectiveMaxBudget,
      stalled: mergedResumeVerdict.stalled,
    }
    nextState.activeGoalId = suspendedGoal.goalId
    nextState.activeLayer = matchingBookmark.suspendedLayer ?? 'standard_p0_p1_p2'
    resumedBookmarkId = matchingBookmark.bookmarkId
    nextState.bookmarks = nextState.bookmarks.filter(b => b.bookmarkId !== matchingBookmark.bookmarkId)
    const winningResumeCandidate: ArbitrationCandidateProposal = {
      ...structuredClone(winner),
      ...(resolvedPreemptionInstanceId ? { preemptionInstanceId: resolvedPreemptionInstanceId } : {}),
      objectiveSpec: {
        ...structuredClone(resumedSpec),
        ...(resolvedPreemptionInstanceId ? { preemptionInstanceId: resolvedPreemptionInstanceId } : {}),
      },
    }
    return {
      state: nextState,
      ...(preemptedGoalId ? { preemptedGoalId } : {}),
      ...(createdBookmark ? { createdBookmark } : {}),
      activatedGoalId: suspendedGoal.goalId,
      ...(resolvedPreemptionInstanceId ? { activatedPreemptionInstanceId: resolvedPreemptionInstanceId } : {}),
      resumedBookmarkId,
      winningCandidate: winningResumeCandidate,
    }
  }

  // `M13-1-R2/R6 P1-05`: Strictly inherit `effectiveMaxActiveSteps` and `leaseHorizonSteps` from `leaseLedgerByScopeKey`
  // (NEVER `Math.max(baseMaxSteps, priorScopedRecord.effectiveMaxActiveSteps)`!).
  const targetFp = (winner.targetFingerprint ?? winner.objectiveSpec.targetSceneKey ?? winner.objectiveSpec.title).trim().toLowerCase()
  const worldlineMilestoneCount = Object.keys(nextState.ratchet.worldlineProgress).length
  const leaseScopeKey = resolveCanonicalObjectiveSpecScopeKey({
    spec: winner.objectiveSpec,
    taskSemanticKey: winner.taskSemanticKey,
    targetFingerprint: winner.targetFingerprint,
    prereqStateVersion: winner.prereqStateVersion,
    worldlineMilestoneCount,
  })
  const priorScopedRecord = nextState.leaseLedgerByScopeKey[leaseScopeKey]
  const inheritedBestDistance = priorScopedRecord?.bestRemainingDistance
  const inheritedStepsSpent = priorScopedRecord?.cumulativeActiveSteps ?? 0
  const inheritedStepsSinceRenewal = priorScopedRecord?.stepsSinceLastRenewal ?? 0

  const existingGoal = nextState.goals[winner.goalId]
  const baseMaxSteps = winner.objectiveSpec.maxStepsBudget
  const inheritedEffectiveMax = priorScopedRecord?.effectiveMaxActiveSteps !== undefined
    ? priorScopedRecord.effectiveMaxActiveSteps
    : baseMaxSteps
  const inheritedHorizon = priorScopedRecord?.leaseHorizonSteps ?? Math.min(baseMaxSteps, inheritedEffectiveMax)
  const stampedObjectiveSpec: ObjectiveNodeSpec = {
    ...structuredClone(winner.objectiveSpec),
    maxStepsBudget: Math.min(80, Math.max(2, inheritedEffectiveMax)),
    ...(resolvedPreemptionInstanceId ? { preemptionInstanceId: resolvedPreemptionInstanceId } : {}),
  }
  const isNewPreemptionInstance = Boolean(
    resolvedPreemptionInstanceId
    && existingGoal?.preemptionInstanceId !== resolvedPreemptionInstanceId,
  )
  const goalNode: CampaignGoalNode = existingGoal
    ? {
        ...existingGoal,
        ...(resolvedPreemptionInstanceId ? { preemptionInstanceId: resolvedPreemptionInstanceId } : {}),
        status: 'active',
        objectiveSpec: stampedObjectiveSpec,
        ...(isNewPreemptionInstance ? { activeStepsSpent: inheritedStepsSpent, maxActiveStepsBudget: inheritedEffectiveMax } : {}),
        linkedLeadIds: [...(winner.linkedLeadIds ?? existingGoal.linkedLeadIds ?? [])],
        ...(winner.originalPriority !== undefined
          ? { originalPriority: winner.originalPriority }
          : (existingGoal.originalPriority !== undefined ? { originalPriority: existingGoal.originalPriority } : {})),
        frontierFingerprint: winner.frontierFingerprint ?? existingGoal.frontierFingerprint ?? params.currentFrontierFingerprint,
        ...((winner.requireReturnToFrontier ?? existingGoal.requireReturnToFrontier ?? winner.objectiveSpec.requireReturnToFrontier)
          ? { requireReturnToFrontier: true }
          : {}),
        resumePredicates: structuredClone(winner.resumePredicates ?? existingGoal.resumePredicates ?? winner.objectiveSpec.resumePredicates ?? []),
      }
    : {
        goalId: winner.goalId,
        ...(resolvedPreemptionInstanceId ? { preemptionInstanceId: resolvedPreemptionInstanceId } : {}),
        parentId: winner.parentGoalId ?? `campaign-root:${nextState.campaignId}`,
        level: 'tactical',
        title: winner.title,
        status: 'active',
        objectiveSpec: stampedObjectiveSpec,
        linkedLeadIds: [...(winner.linkedLeadIds ?? [])],
        ...(winner.originalPriority !== undefined ? { originalPriority: winner.originalPriority } : {}),
        frontierFingerprint: winner.frontierFingerprint ?? params.currentFrontierFingerprint,
        ...((winner.requireReturnToFrontier ?? winner.objectiveSpec.requireReturnToFrontier)
          ? { requireReturnToFrontier: true }
          : {}),
        resumePredicates: structuredClone(winner.resumePredicates ?? winner.objectiveSpec.resumePredicates ?? []),
        prerequisiteGoalIds: [],
        successSignals: [],
        falsificationSignals: [],
        evidenceRefs: [],
        activeStepsSpent: inheritedStepsSpent,
        maxActiveStepsBudget: inheritedEffectiveMax,
        lastVerifiedProgressStep: params.stepIndex,
      }

  nextState.goals[winner.goalId] = goalNode
  const existingLeaseForWinner = nextState.progressLeases[winner.goalId]
  const leaseScopeChanged = Boolean(
    isNewPreemptionInstance
    || (existingLeaseForWinner?.leaseScopeKey && existingLeaseForWinner.leaseScopeKey !== leaseScopeKey),
  )
  if (leaseScopeChanged) {
    goalNode.activeStepsSpent = inheritedStepsSpent
  }
  if (!nextState.activeObjectiveBudgets[winner.goalId] || leaseScopeChanged) {
    nextState.activeObjectiveBudgets[winner.goalId] = {
      objectiveId: winner.goalId,
      baseMaxActiveSteps: baseMaxSteps,
      effectiveMaxActiveSteps: inheritedEffectiveMax,
      activeStepsSpent: goalNode.activeStepsSpent,
      leaseExtensionsCount: priorScopedRecord?.leaseExtensionsCount ?? 0,
    }
  }
  if (!existingLeaseForWinner || leaseScopeChanged) {
    const freshLease = createProgressLeaseState({
      objectiveId: winner.goalId,
      targetFingerprint: targetFp,
      leaseScopeKey,
      initialRemainingDistance: params.initialRemainingDistance,
      inheritedBestDistance,
      leaseHorizonSteps: inheritedHorizon,
      leaseExtensionSteps: Math.max(8, Math.round(baseMaxSteps * 0.75)),
      stepIndex: params.stepIndex,
    })
    freshLease.stepsSinceLastRenewal = inheritedStepsSinceRenewal
    freshLease.stalled = Boolean(priorScopedRecord?.stalled)
    nextState.progressLeases[winner.goalId] = freshLease
    nextState.leaseLedgerByScopeKey[leaseScopeKey] = {
      leaseScopeKey,
      ...(freshLease.bestRemainingDistance !== undefined ? { bestRemainingDistance: freshLease.bestRemainingDistance } : {}),
      cumulativeActiveSteps: goalNode.activeStepsSpent,
      stepsSinceLastRenewal: freshLease.stepsSinceLastRenewal,
      leaseHorizonSteps: freshLease.leaseHorizonSteps,
      leaseExtensionsCount: priorScopedRecord?.leaseExtensionsCount ?? 0,
      effectiveMaxActiveSteps: inheritedEffectiveMax,
      stalled: freshLease.stalled,
    }
  }

  nextState.activeGoalId = winner.goalId
  nextState.activeLayer = winner.layer

  const winningCandidate: ArbitrationCandidateProposal = {
    ...structuredClone(winner),
    ...(resolvedPreemptionInstanceId ? { preemptionInstanceId: resolvedPreemptionInstanceId } : {}),
    objectiveSpec: stampedObjectiveSpec,
  }

  return {
    state: nextState,
    ...(preemptedGoalId ? { preemptedGoalId } : {}),
    ...(createdBookmark ? { createdBookmark } : {}),
    activatedGoalId: winner.goalId,
    ...(resolvedPreemptionInstanceId ? { activatedPreemptionInstanceId: resolvedPreemptionInstanceId } : {}),
    winningCandidate,
  }
}
