import type { PredicateProofNode, SemanticPredicate, SemanticPredicateContext } from './predicates'

import * as v from 'valibot'

import { computeGenericTextDigest } from '../contracts/surface'
import { evaluateSemanticPredicate, SemanticPredicateSchema } from './predicates'

export type ObjectiveNodeStatus = 'pending' | 'active' | 'suspended' | 'completed' | 'abandoned'
export type ObjectiveGoalRole = 'progress' | 'maintenance'

export interface HydratedLeaseLedgerEntryLike {
  leaseScopeKey?: string
  scopeKey?: string
  bestRemainingDistance?: number
  cumulativeActiveSteps?: number
  stepsSpent?: number
  stepsSinceLastRenewal?: number
  leaseHorizonSteps?: number
  leaseExtensionsCount?: number
  effectiveMaxActiveSteps?: number
  stalled?: boolean
}

export interface ObjectiveNodeSpec {
  objectiveId: string
  title: string
  advanceWhen: SemanticPredicate
  maxStepsBudget: number
  preemptionInstanceId?: string
  goalRole?: ObjectiveGoalRole
  targetSceneKey?: string
  requireReturnToFrontier?: boolean
  resumePredicates?: SemanticPredicate[]
}

export const ObjectiveNodeSpecSchema = v.object({
  objectiveId: v.pipe(v.string(), v.minLength(1), v.maxLength(48)),
  title: v.pipe(v.string(), v.minLength(2), v.maxLength(180)),
  advanceWhen: SemanticPredicateSchema,
  maxStepsBudget: v.pipe(v.number(), v.integer(), v.minValue(2), v.maxValue(80)),
  preemptionInstanceId: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(96))),
  goalRole: v.optional(v.picklist(['progress', 'maintenance'])),
  targetSceneKey: v.optional(v.pipe(v.string(), v.maxLength(160), v.minLength(1))),
  requireReturnToFrontier: v.optional(v.boolean()),
  resumePredicates: v.optional(v.pipe(v.array(SemanticPredicateSchema), v.maxLength(16))),
})

export interface ObjectiveNode extends ObjectiveNodeSpec {
  objectiveInstanceId?: string
  status: ObjectiveNodeStatus
  stepsSpent: number
  activatedAtStep?: number
  suspendedAtStep?: number
  suspendReason?: string
  resumedFromBookmark?: boolean
  completedAtStep?: number
  completionEvidence?: string
  completionProof?: PredicateProofNode
  leaseScopeKey?: string
  bestRemainingDistance?: number
  stepsSinceLastRenewal?: number
  leaseHorizonSteps?: number
  leaseExtensionsCount?: number
  stalled?: boolean
}

let nextObjectiveNodeInstanceSeq = 0

export function mintObjectiveNodeInstanceId(objectiveId: string, stepIndex?: number): string {
  nextObjectiveNodeInstanceSeq += 1
  return `objinst:${objectiveId}:s${stepIndex ?? 0}:${nextObjectiveNodeInstanceSeq}`
}

/**
 * Guarantees every node in an `ObjectiveTreeState` carries a unique, non-empty `objectiveInstanceId`
 * (`M13-1-R8 P0-01 ④`) BEFORE Stage 2 consumes reflection trackers or evaluates active objectives.
 */
export function ensureHydratedObjectiveTreeInstances(
  tree: ObjectiveTreeState,
  stepIndex = 0,
): ObjectiveTreeState {
  const seen = new Set<string>()
  let mutated = false
  const subgoals = tree.subgoals.map((node) => {
    const cleanId = node.objectiveInstanceId?.trim()
    if (cleanId && !seen.has(cleanId)) {
      seen.add(cleanId)
      return structuredClone(node)
    }
    mutated = true
    const minted = mintObjectiveNodeInstanceId(node.objectiveId, stepIndex)
    seen.add(minted)
    return {
      ...structuredClone(node),
      objectiveInstanceId: minted,
    }
  })
  return mutated
    ? { ...tree, subgoals }
    : { ...tree, subgoals }
}

export function isMaintenanceObjectiveNode(node: Pick<ObjectiveNodeSpec, 'objectiveId' | 'goalRole'>): boolean {
  if (node.goalRole === 'maintenance')
    return true
  if (node.goalRole === 'progress')
    return false
  return node.objectiveId.startsWith('survival-')
    || node.objectiveId.startsWith('reorg-post-defeat-')
    || node.objectiveId.startsWith('auto-return-')
}

export function computeCanonicalObjectiveLeaseScopeKey(params: {
  taskSemanticKey?: string
  targetFingerprint: string
  prereqStateVersion?: string
  worldlineMilestoneCount?: number
}): string {
  const task = (params.taskSemanticKey ?? 'default-task').trim().toLowerCase()
  const target = params.targetFingerprint.trim().toLowerCase()
  const prereq = (params.prereqStateVersion ?? 'prereq-v0').trim().toLowerCase()
  const msCount = Math.max(0, Math.trunc(params.worldlineMilestoneCount ?? 0))
  return `lease:${computeGenericTextDigest(`${task}|${target}|${prereq}|ms=${msCount}`).replace(/^rev-/, '')}`
}

export function resolveCanonicalObjectiveSpecScopeKey(params: {
  spec: Pick<ObjectiveNodeSpec, 'title' | 'targetSceneKey' | 'advanceWhen'>
  taskSemanticKey?: string
  targetFingerprint?: string
  prereqStateVersion?: string
  worldlineMilestoneCount?: number
}): string {
  const spatialTarget = params.spec.targetSceneKey?.trim().toLowerCase()
  const targetFp = (params.targetFingerprint ?? spatialTarget ?? params.spec.title).trim().toLowerCase()
  // `M13-1-R5 P1-05`: Single canonical scope key across Coordinator, Directed Preemption, Autonomous Preemption,
  // Planner rebuilds, and ObjectiveTree! Any spatial goal targeting `targetSceneKey` shares `target:<targetSceneKey>`
  // regardless of `objectiveId`, `title`, or preemption vs planner vs lead entrypoint!
  const canonicalTaskKey = spatialTarget
    ? `target:${spatialTarget}`
    : (params.taskSemanticKey ?? `pred:${JSON.stringify(params.spec.advanceWhen)}`)
  return computeCanonicalObjectiveLeaseScopeKey({
    taskSemanticKey: canonicalTaskKey,
    targetFingerprint: spatialTarget ?? targetFp,
    prereqStateVersion: params.prereqStateVersion,
    worldlineMilestoneCount: params.worldlineMilestoneCount,
  })
}

export interface MergedObjectiveScopeLeaseVerdict {
  readonly eligible: boolean
  readonly stalled: boolean
  readonly effectiveMaxBudget: number
  readonly effectiveHorizon: number
  readonly effectiveSpent: number
  readonly effectiveSinceRenewal: number
  readonly effectiveExtensions: number
  readonly bestRemainingDistance?: number
}

/**
 * Single authoritative scope-lease eligibility evaluator (`M13-1-R8 P1-05`) shared identically by
 * `arbitrateCampaignObjectives`, `isBookmarkReadyToResume`, `resumeSuspendedSubgoal`, and
 * `createLeaseHydratedObjectiveNode`.
 * Merges `savedLease`, `priorLease` (`leaseLedgerByScopeKey`), historical `existingNodesForScope`,
 * and fallback goal/node counters so missing ledger entries can NEVER approve an expired or stalled lease!
 */
export function evaluateMergedObjectiveScopeLeaseEligibility(params: {
  scopeKey: string
  defaultMaxBudget: number
  fallbackSpent?: number
  fallbackHorizon?: number
  fallbackSinceRenewal?: number
  fallbackExtensions?: number
  fallbackStalled?: boolean
  initialDistance?: number
  savedLease?: {
    bestRemainingDistance?: number
    stepsSinceLastRenewal?: number
    leaseHorizonSteps?: number
    stalled?: boolean
  }
  priorLease?: HydratedLeaseLedgerEntryLike
  existingNodesForScope?: readonly ObjectiveNode[]
}): MergedObjectiveScopeLeaseVerdict {
  const { priorLease, savedLease } = params
  let bestDist = params.initialDistance
  if (savedLease?.bestRemainingDistance !== undefined) {
    bestDist = bestDist !== undefined
      ? Math.min(bestDist, savedLease.bestRemainingDistance)
      : savedLease.bestRemainingDistance
  }
  if (priorLease?.bestRemainingDistance !== undefined) {
    bestDist = bestDist !== undefined
      ? Math.min(bestDist, priorLease.bestRemainingDistance)
      : priorLease.bestRemainingDistance
  }

  let effectiveSpent = Math.max(
    params.fallbackSpent ?? 0,
    priorLease?.cumulativeActiveSteps ?? priorLease?.stepsSpent ?? 0,
  )
  let effectiveSinceRenewal = Math.max(
    params.fallbackSinceRenewal ?? 0,
    savedLease?.stepsSinceLastRenewal ?? 0,
    priorLease?.stepsSinceLastRenewal ?? 0,
  )
  let effectiveExtensions = Math.max(
    params.fallbackExtensions ?? 0,
    priorLease?.leaseExtensionsCount ?? 0,
  )
  let hasPriorScopeBudget = priorLease?.effectiveMaxActiveSteps !== undefined
  let effectiveMaxBudget = priorLease?.effectiveMaxActiveSteps !== undefined
    ? priorLease.effectiveMaxActiveSteps
    : params.defaultMaxBudget
  // `M13-1-FINAL P1-05`: Strictly tighten merged `effectiveHorizon` (`Math.min`) across ALL present lease bounds
  // (`effectiveMaxBudget`, `priorLease.leaseHorizonSteps`, `savedLease.leaseHorizonSteps`, `fallbackHorizon`) so a
  // looser scope ledger can NEVER relax and reactivate an already-exhausted `savedLease` while preserving legitimate extensions!
  const candidateHorizons: number[] = [effectiveMaxBudget]
  if (priorLease?.leaseHorizonSteps !== undefined)
    candidateHorizons.push(priorLease.leaseHorizonSteps)
  if (savedLease?.leaseHorizonSteps !== undefined)
    candidateHorizons.push(savedLease.leaseHorizonSteps)
  if (params.fallbackHorizon !== undefined)
    candidateHorizons.push(params.fallbackHorizon)
  if (
    priorLease?.leaseHorizonSteps === undefined
    && savedLease?.leaseHorizonSteps === undefined
    && params.fallbackHorizon === undefined
    && priorLease?.effectiveMaxActiveSteps !== undefined
  ) {
    candidateHorizons.push(params.defaultMaxBudget)
  }
  let effectiveHorizon = Math.min(...candidateHorizons)
  let stalled = Boolean(params.fallbackStalled || savedLease?.stalled || priorLease?.stalled)

  for (const prev of params.existingNodesForScope ?? []) {
    if (prev.leaseScopeKey !== params.scopeKey)
      continue
    if (prev.bestRemainingDistance !== undefined) {
      bestDist = bestDist !== undefined
        ? Math.min(bestDist, prev.bestRemainingDistance)
        : prev.bestRemainingDistance
    }
    effectiveSpent = Math.max(effectiveSpent, prev.stepsSpent)
    effectiveSinceRenewal = Math.max(effectiveSinceRenewal, prev.stepsSinceLastRenewal ?? 0)
    effectiveExtensions = Math.max(effectiveExtensions, prev.leaseExtensionsCount ?? 0)
    if (!hasPriorScopeBudget) {
      effectiveMaxBudget = Math.min(effectiveMaxBudget, prev.maxStepsBudget)
      effectiveHorizon = Math.min(effectiveHorizon, prev.leaseHorizonSteps ?? prev.maxStepsBudget)
      hasPriorScopeBudget = true
    }
    else if (prev.leaseHorizonSteps !== undefined) {
      effectiveHorizon = Math.min(effectiveHorizon, prev.leaseHorizonSteps)
    }
    if (prev.stalled || prev.status === 'abandoned')
      stalled = true
  }

  if (effectiveSpent >= effectiveMaxBudget || effectiveSinceRenewal >= effectiveHorizon)
    stalled = true

  return {
    eligible: !stalled,
    stalled,
    effectiveMaxBudget,
    effectiveHorizon,
    effectiveSpent,
    effectiveSinceRenewal,
    effectiveExtensions,
    ...(bestDist !== undefined ? { bestRemainingDistance: bestDist } : {}),
  }
}

/**
 * Unified `ObjectiveNode` factory (`M13-1-R5..R8 P1-05`) shared across initial subgoals,
 * Planner subgoals, autonomous synthesis, preemption activation, and `pending -> active` promotion.
 * Never re-inflates `maxStepsBudget` via `inheritedSpent + extensionSteps` on re-creation; instead
 * delegates strictly to `evaluateMergedObjectiveScopeLeaseEligibility`.
 */
export function createLeaseHydratedObjectiveNode(params: {
  spec: ObjectiveNodeSpec
  status: ObjectiveNodeStatus
  stepIndex?: number
  objectiveInstanceId?: string
  taskSemanticKey?: string
  targetFingerprint?: string
  prereqStateVersion?: string
  worldlineMilestoneCount?: number
  initialDistance?: number
  leaseScopeKey?: string
  leaseLedgerByScopeKey?: Readonly<Record<string, HydratedLeaseLedgerEntryLike>>
  existingNodesForScope?: readonly ObjectiveNode[]
}): ObjectiveNode {
  const scopeKey = params.leaseScopeKey ?? resolveCanonicalObjectiveSpecScopeKey({
    spec: params.spec,
    taskSemanticKey: params.taskSemanticKey,
    targetFingerprint: params.targetFingerprint,
    prereqStateVersion: params.prereqStateVersion,
    worldlineMilestoneCount: params.worldlineMilestoneCount,
  })
  const priorLease = params.leaseLedgerByScopeKey?.[scopeKey]
  const verdict = evaluateMergedObjectiveScopeLeaseEligibility({
    scopeKey,
    defaultMaxBudget: params.spec.maxStepsBudget,
    initialDistance: params.initialDistance,
    priorLease,
    existingNodesForScope: params.existingNodesForScope,
  })
  const resolvedStatus: ObjectiveNodeStatus = (params.status === 'active' && !verdict.eligible)
    ? 'abandoned'
    : params.status
  const preservedInstanceId = params.objectiveInstanceId
    ?? (params.spec as Partial<ObjectiveNode>).objectiveInstanceId
    ?? mintObjectiveNodeInstanceId(params.spec.objectiveId, params.stepIndex)

  return {
    ...structuredClone(params.spec),
    objectiveInstanceId: preservedInstanceId,
    maxStepsBudget: verdict.effectiveMaxBudget,
    status: resolvedStatus,
    stepsSpent: verdict.effectiveSpent,
    stepsSinceLastRenewal: verdict.effectiveSinceRenewal,
    leaseHorizonSteps: verdict.effectiveHorizon,
    ...(verdict.effectiveExtensions > 0 ? { leaseExtensionsCount: verdict.effectiveExtensions } : {}),
    ...(verdict.stalled ? { stalled: true } : {}),
    leaseScopeKey: scopeKey,
    ...(verdict.bestRemainingDistance !== undefined ? { bestRemainingDistance: verdict.bestRemainingDistance } : {}),
    ...(resolvedStatus === 'active' && params.stepIndex !== undefined ? { activatedAtStep: params.stepIndex } : {}),
  }
}

export interface ObjectiveTreeState {
  rootGoal: string
  revision: number
  subgoals: ObjectiveNode[]
}

export function createObjectiveTreeState(params: {
  rootGoal: string
  initialSubgoals?: readonly ObjectiveNodeSpec[]
  leaseLedgerByScopeKey?: Readonly<Record<string, HydratedLeaseLedgerEntryLike>>
  worldlineMilestoneCount?: number
  prereqStateVersion?: string
}): ObjectiveTreeState {
  const specs = (params.initialSubgoals ?? []).map(spec => v.parse(ObjectiveNodeSpecSchema, spec))
  const subgoals: ObjectiveNode[] = specs.map((spec, idx) =>
    createLeaseHydratedObjectiveNode({
      spec,
      status: idx === 0 ? 'active' : 'pending',
      stepIndex: 1,
      prereqStateVersion: params.prereqStateVersion,
      worldlineMilestoneCount: params.worldlineMilestoneCount,
      leaseLedgerByScopeKey: params.leaseLedgerByScopeKey,
    }),
  )
  return {
    rootGoal: params.rootGoal,
    revision: 1,
    subgoals,
  }
}

export function getActiveSubgoal(tree: ObjectiveTreeState): ObjectiveNode | undefined {
  return tree.subgoals.find(node => node.status === 'active')
}

export function getSuspendedSubgoals(tree: ObjectiveTreeState): ObjectiveNode[] {
  return tree.subgoals.filter(node => node.status === 'suspended')
}

/**
 * Suspends the currently `'active'` subgoal (`M13-1 F2`), freezing `stepsSpent` so
 * survival/logistics preemptions burn zero active budget on the suspended goal.
 */
export function suspendActiveSubgoal(
  tree: ObjectiveTreeState,
  params: {
    stepIndex: number
    reason: string
  },
): {
  tree: ObjectiveTreeState
  suspendedNode?: ObjectiveNode
} {
  const activeIdx = tree.subgoals.findIndex(node => node.status === 'active')
  if (activeIdx < 0)
    return { tree }

  const nextSubgoals = tree.subgoals.map(node => structuredClone(node))
  const target = nextSubgoals[activeIdx]!
  target.status = 'suspended'
  target.suspendedAtStep = params.stepIndex
  target.suspendReason = params.reason.trim() || 'preempted'

  return {
    tree: {
      ...tree,
      revision: tree.revision + 1,
      subgoals: nextSubgoals,
    },
    suspendedNode: structuredClone(target),
  }
}

/**
 * Resumes a `'suspended'` subgoal back to `'active'` when no other subgoal currently holds focus,
 * preserving its exact frozen `stepsSpent` and `bestRemainingDistance` (`M13-1 F2`).
 */
export function resumeSuspendedSubgoal(
  tree: ObjectiveTreeState,
  params: {
    objectiveId?: string
    stepIndex: number
    savedLease?: {
      bestRemainingDistance?: number
      stepsSinceLastRenewal?: number
      leaseHorizonSteps?: number
      stalled?: boolean
    }
    leaseLedgerByScopeKey?: Readonly<Record<string, HydratedLeaseLedgerEntryLike>>
    worldlineMilestoneCount?: number
    prereqStateVersion?: string
  },
): {
  tree: ObjectiveTreeState
  resumedNode?: ObjectiveNode
  abandonedObjectiveId?: string
} {
  if (getActiveSubgoal(tree))
    return { tree }

  let targetIdx = -1
  if (params.objectiveId) {
    targetIdx = tree.subgoals.findIndex(
      node => node.status === 'suspended' && node.objectiveId === params.objectiveId,
    )
  }
  else {
    for (let i = tree.subgoals.length - 1; i >= 0; i--) {
      if (tree.subgoals[i]!.status === 'suspended') {
        targetIdx = i
        break
      }
    }
  }

  if (targetIdx < 0)
    return { tree }

  const nextSubgoals = tree.subgoals.map(node => structuredClone(node))
  const resumed = nextSubgoals[targetIdx]!
  const scopeKey = resumed.leaseScopeKey ?? resolveCanonicalObjectiveSpecScopeKey({
    spec: resumed,
    prereqStateVersion: params.prereqStateVersion,
    worldlineMilestoneCount: params.worldlineMilestoneCount,
  })
  const priorLease = params.leaseLedgerByScopeKey?.[scopeKey]
  const verdict = evaluateMergedObjectiveScopeLeaseEligibility({
    scopeKey,
    defaultMaxBudget: resumed.maxStepsBudget,
    fallbackSpent: resumed.stepsSpent,
    fallbackHorizon: resumed.leaseHorizonSteps,
    fallbackSinceRenewal: resumed.stepsSinceLastRenewal,
    fallbackExtensions: resumed.leaseExtensionsCount,
    fallbackStalled: resumed.stalled,
    initialDistance: resumed.bestRemainingDistance,
    savedLease: params.savedLease,
    priorLease,
    existingNodesForScope: nextSubgoals.filter((_, idx) => idx !== targetIdx),
  })

  resumed.leaseScopeKey = scopeKey
  resumed.maxStepsBudget = verdict.effectiveMaxBudget
  resumed.leaseHorizonSteps = verdict.effectiveHorizon
  resumed.stepsSpent = verdict.effectiveSpent
  resumed.stepsSinceLastRenewal = verdict.effectiveSinceRenewal
  if (verdict.effectiveExtensions > 0)
    resumed.leaseExtensionsCount = verdict.effectiveExtensions
  if (verdict.bestRemainingDistance !== undefined)
    resumed.bestRemainingDistance = verdict.bestRemainingDistance
  if (!resumed.objectiveInstanceId)
    resumed.objectiveInstanceId = mintObjectiveNodeInstanceId(resumed.objectiveId, params.stepIndex)

  if (!verdict.eligible) {
    resumed.status = 'abandoned'
    resumed.stalled = true
    return {
      tree: {
        ...tree,
        revision: tree.revision + 1,
        subgoals: nextSubgoals,
      },
      abandonedObjectiveId: resumed.objectiveId,
    }
  }

  resumed.status = 'active'
  resumed.activatedAtStep = params.stepIndex
  resumed.resumedFromBookmark = true

  return {
    tree: {
      ...tree,
      revision: tree.revision + 1,
      subgoals: nextSubgoals,
    },
    resumedNode: structuredClone(resumed),
  }
}

export interface AdvanceObjectiveTreeOptions {
  remainingDirectedDistance?: number
  leaseExtensionSteps?: number
  dispatched?: boolean
  uiChanged?: boolean
  hasIndependentSpatialDisplacement?: boolean
  isMenuOrModalToggle?: boolean
  isReplanEstimateOnly?: boolean
  beforeEvalCtx?: SemanticPredicateContext
  leaseLedgerByScopeKey?: Readonly<Record<string, HydratedLeaseLedgerEntryLike>>
  worldlineMilestoneCount?: number
  prereqStateVersion?: string
}

/**
 * Guardrail 5: Advances the active sub-objective ONLY when its runtime `advanceWhen`
 * `SemanticPredicate` is deterministically satisfied against observed state (never on
 * model self-claim). Never increments `stepsSpent` on `'suspended'` objectives (`F2`),
 * and supports verified directed-distance `ProgressLease` renewal (`F3`).
 */
export function advanceObjectiveTreeOnStep(
  tree: ObjectiveTreeState,
  evalCtx: SemanticPredicateContext,
  stepIndex: number,
  options?: AdvanceObjectiveTreeOptions,
): {
  tree: ObjectiveTreeState
  advancedObjectiveIds: string[]
  completedNodesThisStep: ObjectiveNode[]
  budgetExpiredObjectiveId?: string
  leaseRenewedObjectiveId?: string
} {
  if (tree.subgoals.length === 0) {
    return {
      tree,
      advancedObjectiveIds: [],
      completedNodesThisStep: [],
    }
  }

  const nextSubgoals = tree.subgoals.map(node => structuredClone(node))
  const advancedObjectiveIds: string[] = []
  const completedNodesThisStep: ObjectiveNode[] = []
  let budgetExpiredObjectiveId: string | undefined
  let leaseRenewedObjectiveId: string | undefined

  const activeIdx = nextSubgoals.findIndex(node => node.status === 'active')
  if (activeIdx < 0) {
    return {
      tree,
      advancedObjectiveIds: [],
      completedNodesThisStep: [],
    }
  }

  const activeNode = nextSubgoals[activeIdx]!
  if (!activeNode.objectiveInstanceId)
    activeNode.objectiveInstanceId = mintObjectiveNodeInstanceId(activeNode.objectiveId, stepIndex)
  activeNode.stepsSpent += 1
  activeNode.stepsSinceLastRenewal = (activeNode.stepsSinceLastRenewal ?? 0) + 1

  const check = evaluateSemanticPredicate(activeNode.advanceWhen, evalCtx, options?.beforeEvalCtx)
  // `M13-1-R4/R6/FINAL P0-01`: Require `options?.beforeEvalCtx`, valid `afterObservationValid`, dispatched action,
  // UI change, and `newlySatisfied === true` across ALL objective completions so stale cached attributes NEVER
  // prematurely complete and evict an active objective!
  const allowLiveStepCompletion = Boolean(
    options?.beforeEvalCtx
    && options?.dispatched !== false
    && options?.uiChanged !== false
    && check.proof?.newlySatisfied === true
    && check.proof?.afterObservationValid !== false,
  )
  if (check.satisfied && allowLiveStepCompletion) {
    activeNode.status = 'completed'
    activeNode.completedAtStep = stepIndex
    activeNode.completionEvidence = check.evidence ?? 'predicate_satisfied'
    activeNode.completionProof = check.proof
    advancedObjectiveIds.push(activeNode.objectiveId)
    completedNodesThisStep.push(structuredClone(activeNode))

    // `M13-1-R2 P1-03` & `R6 P1-05`: Ordinary `pending` nodes MUST NOT jump ahead of `'suspended'` bookmarks,
    // and any `pending` candidate whose inherited scope lease is already stalled/exhausted downgrades to `'abandoned'`!
    const hasSuspendedBookmark = nextSubgoals.some(node => node.status === 'suspended')
    if (!hasSuspendedBookmark) {
      const orderedPendingIndices = [
        ...nextSubgoals.map((_, idx) => idx).filter(idx => idx > activeIdx && nextSubgoals[idx]!.status === 'pending'),
        ...nextSubgoals.map((_, idx) => idx).filter(idx => idx <= activeIdx && nextSubgoals[idx]!.status === 'pending'),
      ]
      for (const pendingIdx of orderedPendingIndices) {
        const pendingCandidate = nextSubgoals[pendingIdx]!
        const hydrated = createLeaseHydratedObjectiveNode({
          spec: pendingCandidate,
          status: 'active',
          stepIndex,
          objectiveInstanceId: pendingCandidate.objectiveInstanceId,
          leaseScopeKey: pendingCandidate.leaseScopeKey,
          prereqStateVersion: options?.prereqStateVersion,
          worldlineMilestoneCount: options?.worldlineMilestoneCount,
          leaseLedgerByScopeKey: options?.leaseLedgerByScopeKey,
          existingNodesForScope: nextSubgoals,
        })
        nextSubgoals[pendingIdx] = hydrated
        if (hydrated.status === 'active')
          break
      }
    }
  }
  else {
    // `M13-1-R5 P1-04`: On all live runtime steps (`options?.beforeEvalCtx` present), lease renewal
    // STRICTLY requires `options.hasIndependentSpatialDisplacement === true` — NEVER `dispatched && uiChanged`!
    const physicallyTraversed = options?.hasIndependentSpatialDisplacement !== undefined
      ? Boolean(options.hasIndependentSpatialDisplacement)
      : (
          !options?.beforeEvalCtx
          && (options?.dispatched === true)
          && (options?.uiChanged === true)
          && !options?.isMenuOrModalToggle
          && !options?.isReplanEstimateOnly
        )
    const dist = options?.remainingDirectedDistance
    if (physicallyTraversed && dist !== undefined && Number.isFinite(dist)) {
      if (activeNode.bestRemainingDistance === undefined) {
        activeNode.bestRemainingDistance = dist
      }
      else if (dist < activeNode.bestRemainingDistance) {
        const extension = Math.max(2, Math.trunc(options?.leaseExtensionSteps ?? 12))
        activeNode.bestRemainingDistance = dist
        activeNode.stepsSinceLastRenewal = 0
        activeNode.leaseExtensionsCount = (activeNode.leaseExtensionsCount ?? 0) + 1
        activeNode.maxStepsBudget = Math.max(
          activeNode.maxStepsBudget,
          activeNode.stepsSpent + extension,
        )
        leaseRenewedObjectiveId = activeNode.objectiveId
      }
    }

    const horizonExpired = activeNode.leaseHorizonSteps !== undefined
      && (activeNode.stepsSinceLastRenewal ?? 0) >= activeNode.leaseHorizonSteps
    if (activeNode.stepsSpent >= activeNode.maxStepsBudget || horizonExpired) {
      budgetExpiredObjectiveId = activeNode.objectiveId
    }
  }

  return {
    tree: {
      ...tree,
      revision: (advancedObjectiveIds.length > 0 || Boolean(leaseRenewedObjectiveId)) ? tree.revision + 1 : tree.revision,
      subgoals: nextSubgoals,
    },
    advancedObjectiveIds,
    completedNodesThisStep,
    ...(budgetExpiredObjectiveId ? { budgetExpiredObjectiveId } : {}),
    ...(leaseRenewedObjectiveId ? { leaseRenewedObjectiveId } : {}),
  }
}

/**
 * Replaces unfinished (`active` / `pending`) subgoals with a newly validated Planner
 * decomposition while preserving already-`completed` and `'suspended'` subgoal history.
 */
export function applyPlannerSubgoals(
  tree: ObjectiveTreeState,
  specs: readonly ObjectiveNodeSpec[],
  stepIndex: number,
  options?: {
    leaseLedgerByScopeKey?: Readonly<Record<string, HydratedLeaseLedgerEntryLike>>
    worldlineMilestoneCount?: number
    prereqStateVersion?: string
  },
): ObjectiveTreeState {
  const validated = specs.map(spec => v.parse(ObjectiveNodeSpecSchema, spec))
  if (validated.length === 0)
    return tree

  const retainedPrefix = tree.subgoals
    .filter(node => node.status === 'completed' || node.status === 'suspended')
    .map(node => structuredClone(node))
  const retainedIds = new Set(retainedPrefix.map(node => node.objectiveId))

  const freshSpecs = validated.filter(spec => !retainedIds.has(spec.objectiveId))
  if (freshSpecs.length === 0)
    return tree

  const hasSuspendedBookmark = retainedPrefix.some(node => node.status === 'suspended')
  let activatedOne = hasSuspendedBookmark
  const freshNodes: ObjectiveNode[] = []
  for (const spec of freshSpecs) {
    const hydrated = createLeaseHydratedObjectiveNode({
      spec,
      status: !activatedOne ? 'active' : 'pending',
      stepIndex,
      prereqStateVersion: options?.prereqStateVersion,
      worldlineMilestoneCount: options?.worldlineMilestoneCount,
      leaseLedgerByScopeKey: options?.leaseLedgerByScopeKey,
      existingNodesForScope: [...tree.subgoals, ...freshNodes],
    })
    if (hydrated.status === 'active')
      activatedOne = true
    freshNodes.push(hydrated)
  }

  return {
    ...tree,
    revision: tree.revision + 1,
    subgoals: [...retainedPrefix, ...freshNodes],
  }
}

/**
 * Guardrail 1: Formats active objective decomposition compactly inside `Working Memory:`
 * (zero top-level section skew, and returns `''` when no subgoals are active).
 */
export function formatObjectiveTreeInSlot(tree: ObjectiveTreeState): string {
  if (tree.subgoals.length === 0)
    return ''
  const parts = tree.subgoals.map((node) => {
    if (node.status === 'completed')
      return `✓ ${node.objectiveId}: ${node.title}`
    if (node.status === 'active')
      return `▶ ACTIVE ${node.objectiveId} (${node.stepsSpent}/${node.maxStepsBudget} steps): ${node.title}`
    if (node.status === 'suspended')
      return `⏸ SUSPENDED ${node.objectiveId} (${node.stepsSpent}/${node.maxStepsBudget} steps): ${node.title}`
    if (node.status === 'abandoned')
      return `✕ ${node.objectiveId}: ${node.title}`
    return `○ ${node.objectiveId}: ${node.title}`
  })
  return `[Objectives]: ${parts.join(' -> ')}`
}
