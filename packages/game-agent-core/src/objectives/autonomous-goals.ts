import type { MilestoneTombstone, SuspendedFrontierBookmark } from '../campaign/campaign-contracts'
import type { ScopedProgressLeaseRecord } from '../campaign/campaign-coordinator'
import type { AtomicSurfaceObservation, GoalMode } from '../contracts/surface'
import type { PromptRenderMode } from '../contracts/tuning'
import type { GenericEntityTableState } from '../memory/entity-table'
import type { LeadLedgerState, LeadRecord } from '../memory/memory-scopes'
import type { UnifiedStateGraph } from '../memory/state-graph'
import type { GenericVisualPlaceMemory } from '../memory/visual-place-memory'
import type { ObjectiveNode, ObjectiveNodeSpec, ObjectiveTreeState } from './objective-tree'
import type { PredicateProofNode, SemanticPredicate, SemanticPredicateContext } from './predicates'

import {
  computeProgressLeaseScopeKey,
  computeVerifiedDirectedRemainingDistance,
  mintKernelPreemptionInstanceId,
} from '../campaign/campaign-coordinator'
import {
  canonicalEntityMatchesPrerequisite,
  computeCanonicalInteractionTombstoneIdentity,
  computeCanonicalLeadTombstoneIdentity,
  computeCanonicalPredicateEffectId,
  computePrerequisiteStateVersion,
  DEFAULT_PREREQ_STATE_VERSION,
  evaluateMilestoneTombstoneSuppression,
  normalizeSemanticSubjectSlug,
} from '../campaign/milestone-tombstone'
import { isPromptModeV32OrNewer } from '../contracts/tuning'
import { isCertifiedStrongSubgoalCompletion } from '../diagnostics/reflection/heartbeat'
import {
  normalizeCanonicalGraphActionBindingKey,
  queryUnifiedStateGraphTopology,
  resolveStateGraphActionBinding,
} from '../memory/state-graph'
import { queryVisualPlaceTopology } from '../memory/visual-place-memory'
import {
  createLeaseHydratedObjectiveNode,
  evaluateMergedObjectiveScopeLeaseEligibility,
  getActiveSubgoal,
  resolveCanonicalObjectiveSpecScopeKey,
  resumeSuspendedSubgoal,
  suspendActiveSubgoal,
} from './objective-tree'
import { evaluateSemanticPredicate } from './predicates'

export type { GoalMode }

const LEGACY_PROMPT_MODES_FORBIDDEN_FOR_AUTONOMOUS = new Set<PromptRenderMode>([
  'v1-sft-compat',
  'v2-structured',
  'v2.1',
  'v2.2',
  'v3.0',
])

/**
 * Guardrail `G3-B`: Fail-fast startup validation enforcing that `goalMode: 'autonomous'`
 * cannot run with legacy prompt modes (`v1-sft-compat | v2-structured | v2.1 | v2.2 | v3.0`)
 * where `[Leads]` slots and `memory.search_narrative` are intentionally frozen out.
 */
export function assertValidGoalModeAndPromptMode(
  goalMode: GoalMode | undefined,
  promptMode: PromptRenderMode,
): void {
  const effectiveGoalMode = goalMode ?? 'directed'
  if (
    effectiveGoalMode === 'autonomous'
    && LEGACY_PROMPT_MODES_FORBIDDEN_FOR_AUTONOMOUS.has(promptMode)
  ) {
    throw new Error(
      `Configuration conflict (G3-B): goalMode="autonomous" requires promptMode="v3.1" or "v3.2" (received promptMode="${promptMode}"). `
      + `Legacy prompt modes freeze out LeadLedger slots and memory.search_narrative.`,
    )
  }
}

/**
 * Canonical task semantic key for a `LeadRecord` (`M13-1-R3 P1-05` & `M13-1-R7 P1-07`):
 * Derived strictly from `(kind, subjectId || targetSceneHint || title, requiredPrerequisite)` using full
 * order-preserving Unicode slugification — NEVER `lead.leadId` and NEVER dropping Kana/Hangul/Cyrillic scripts!
 */
export function computeCanonicalLeadTaskSemanticKey(
  lead: Pick<LeadRecord, 'kind' | 'title' | 'subjectId' | 'targetSceneHint' | 'requiredPrerequisite'>,
): string {
  const targetOrTitle = normalizeSemanticSubjectSlug(lead.subjectId?.trim() || lead.targetSceneHint?.trim() || lead.title)
  const prereq = lead.requiredPrerequisite ? normalizeSemanticSubjectSlug(lead.requiredPrerequisite) : 'none'
  return `lead_sem:${lead.kind}:${targetOrTitle}:${prereq}`
}

function collectNewlySatisfiedStrongProofLeaves(node?: PredicateProofNode): PredicateProofNode[] {
  if (!node || !node.satisfied || !node.strongProof || node.newlySatisfied === false)
    return []
  if (node.matchedChildren.length === 0)
    return [node]
  const out: PredicateProofNode[] = []
  for (const child of node.matchedChildren)
    out.push(...collectNewlySatisfiedStrongProofLeaves(child))
  return out
}

/**
 * Single authoritative kernel gate for marking a `LeadRecord` `'resolved'` (`M13-1-R4 P1-01`):
 * - `frontier_exit` leads resolve when their bound subgoal completes;
 * - ALL subject-bearing leads (`npc_quest`, `locked_obstacle`, `item_clue`, `narrative_mystery`) require:
 *   1. Bound `lead.objectiveId === sub.objectiveId`;
 *   2. `isCertifiedStrongSubgoalCompletion(sub)`;
 *   3. Direct inspection of ONLY the actual newly-satisfied (`false -> true`) strong leaf `PredicateProofNode`s
 *      against the lead's immutable subject identity (`subjectId` / `targetSceneHint` / `requiredPrerequisite`) —
 *      NEVER `JSON.stringify(sub.advanceWhen)`, NEVER goal substring matching, and NEVER missing-hint pass-through!
 */
export function canResolveLeadWithCertifiedSubgoal(
  lead: LeadRecord,
  sub: ObjectiveNode,
): boolean {
  if (sub.status !== 'completed' || lead.objectiveId !== sub.objectiveId)
    return false
  if (lead.kind === 'frontier_exit')
    return true
  if (!isCertifiedStrongSubgoalCompletion(sub))
    return false

  const strongLeaves = collectNewlySatisfiedStrongProofLeaves(sub.completionProof)
  if (strongLeaves.length === 0)
    return false

  const targetHint = lead.targetSceneHint?.trim()
  if (targetHint) {
    const normHint = normalizeSemanticSubjectSlug(targetHint)
    const leafMatchesTargetHint = strongLeaves.some((leaf) => {
      if (!leaf.subjectValue)
        return false
      if (leaf.kind === 'scene_matches')
        return normalizeSemanticSubjectSlug(leaf.subjectValue) === normHint
      return canonicalEntityMatchesPrerequisite(targetHint, leaf.subjectValue, leaf.subjectKey)
        || (lead.requiredPrerequisite ? canonicalEntityMatchesPrerequisite(lead.requiredPrerequisite, leaf.subjectValue, leaf.subjectKey) : false)
    })
    if (leafMatchesTargetHint)
      return true
  }

  // `M13-1-R5 P1-01`: NEVER include mutable `lead.title` in lead resolution anchors!
  // Only kernel-locked immutable anchors (`lead.subjectId`, `lead.requiredPrerequisite`, `lead.targetSceneHint`)
  // can certify completion of a subject-bearing lead.
  const immutableAnchors = [
    lead.subjectId?.trim() ?? '',
    lead.requiredPrerequisite?.trim() ?? '',
    targetHint ?? '',
  ].filter(s => s.length >= 1)
  if (immutableAnchors.length === 0)
    return false

  return strongLeaves.some((leaf) => {
    const leafSubject = leaf.subjectValue?.trim() || leaf.subjectKey?.trim()
    if (!leafSubject)
      return false
    return immutableAnchors.some(anchor =>
      normalizeSemanticSubjectSlug(anchor) === normalizeSemanticSubjectSlug(leafSubject)
      || canonicalEntityMatchesPrerequisite(anchor, leafSubject, leaf.subjectKey),
    )
  })
}

export interface LeadTombstoneFilterOptions {
  tombstones?: readonly MilestoneTombstone[]
  entityTable?: GenericEntityTableState
  currentSceneKey?: string
  currentSubjectEntityId?: string
  prereqStateVersion?: string
  currentOptionSignatures?: readonly string[]
  currentOptionsBySubjectEntityId?: Readonly<Record<string, readonly string[]>>
  effectStillPresentByLeadId?: Readonly<Record<string, boolean>>
  effectFingerprintByLeadId?: Readonly<Record<string, string>>
  p2ActionBindingsBySignature?: Readonly<Record<string, { subjectEntityId?: string, effectFingerprint?: string }>>
  signalContext?: {
    predicateContext?: SemanticPredicateContext
    unlockedCapabilities?: ReadonlySet<string>
    resourceDeltas?: Readonly<Record<string, number>>
    verifiedTransitionFingerprints?: ReadonlySet<string>
  }
}

function isSubjectSuppressedByTombstone(
  candidateSubjects: readonly string[],
  effectFingerprint: string | undefined,
  causalPrereqVersion: string,
  effectStillPresent: boolean | undefined,
  options?: LeadTombstoneFilterOptions,
  explicitSubjectEntityId?: string,
): boolean {
  if (!options?.tombstones || options.tombstones.length === 0)
    return false
  for (const subjectFingerprint of candidateSubjects) {
    if (!subjectFingerprint.trim())
      continue
    const check = evaluateMilestoneTombstoneSuppression({
      tombstones: options.tombstones,
      subjectFingerprint,
      effectFingerprint,
      currentSceneKey: options.currentSceneKey,
      currentSubjectEntityId: explicitSubjectEntityId ?? options.currentSubjectEntityId,
      prereqStateVersion: causalPrereqVersion,
      currentOptionSignatures: options.currentOptionSignatures,
      currentOptionsBySubjectEntityId: options.currentOptionsBySubjectEntityId,
      effectStillPresent,
      signalContext: options.signalContext,
    })
    if (check.suppressed)
      return true
  }
  return false
}

function resolveP2ActionSemanticBinding(params: {
  sceneKey: string
  actionSig: string
  stateGraph?: UnifiedStateGraph
  tombstoneOptions?: LeadTombstoneFilterOptions
}): { subjectEntityId?: string, effectFingerprint?: string } | undefined {
  const cleanScene = params.sceneKey.trim()
  const lowerScene = cleanScene.toLowerCase()
  const cleanAct = params.actionSig.trim()
  const lowerAct = cleanAct.toLowerCase()
  const canonAct = normalizeCanonicalGraphActionBindingKey(cleanAct)
  const map = params.tombstoneOptions?.p2ActionBindingsBySignature
  if (map) {
    const scoped = map[`${cleanScene}::${cleanAct}`]
      ?? map[`${lowerScene}::${lowerAct}`]
      ?? (canonAct ? map[`${cleanScene}::${canonAct}`] ?? map[`${lowerScene}::${canonAct}`] : undefined)
    if (scoped)
      return scoped
    const isCurrentScene = !params.tombstoneOptions?.currentSceneKey
      || params.tombstoneOptions.currentSceneKey.trim().toLowerCase() === lowerScene
    if (isCurrentScene) {
      const local = map[cleanAct] ?? map[lowerAct] ?? (canonAct ? map[canonAct] : undefined)
      if (local)
        return local
    }
  }
  const graphBound = resolveStateGraphActionBinding(params.stateGraph, cleanScene, canonAct || cleanAct)
  if (graphBound) {
    return {
      ...(graphBound.subjectEntityId ? { subjectEntityId: graphBound.subjectEntityId } : {}),
      ...(graphBound.effectFingerprint ? { effectFingerprint: graphBound.effectFingerprint } : {}),
    }
  }
  return undefined
}

function isP2ActionSuppressedByTombstone(params: {
  sceneKey: string
  actionSig: string
  stateGraph?: UnifiedStateGraph
  tombstoneOptions?: LeadTombstoneFilterOptions
}): boolean {
  const { sceneKey, actionSig, stateGraph, tombstoneOptions } = params
  if (!tombstoneOptions?.tombstones || tombstoneOptions.tombstones.length === 0)
    return false
  const canonActionKey = normalizeCanonicalGraphActionBindingKey(actionSig) || actionSig
  const scopedOptions: LeadTombstoneFilterOptions = {
    ...tombstoneOptions,
    currentSceneKey: sceneKey,
  }
  if (isSubjectSuppressedByTombstone(
    [`scene_exhausted:${sceneKey}`, sceneKey],
    `scene_exhausted:${sceneKey}`,
    DEFAULT_PREREQ_STATE_VERSION,
    undefined,
    scopedOptions,
  )) {
    return true
  }
  const binding = resolveP2ActionSemanticBinding({
    sceneKey,
    actionSig: canonActionKey,
    stateGraph,
    tombstoneOptions,
  })
  const canonAct = computeCanonicalInteractionTombstoneIdentity(sceneKey, canonActionKey, {
    subjectEntityId: binding?.subjectEntityId,
    effectId: binding?.effectFingerprint,
  })
  if (binding?.effectFingerprint) {
    return isSubjectSuppressedByTombstone(
      [canonAct.subjectFingerprint],
      canonAct.effectFingerprint,
      DEFAULT_PREREQ_STATE_VERSION,
      undefined,
      scopedOptions,
      canonAct.subjectEntityId,
    )
  }
  const normAct = canonAct.normalizedActionSignature
  const normScene = sceneKey.trim().toLowerCase()
  const indexedTombstones = tombstoneOptions.tombstones.filter(t =>
    (!t.subjectSceneKey || t.subjectSceneKey === normScene)
    && (t.associatedActionSignatures ?? []).some(sig =>
      sig === normAct || normalizeCanonicalGraphActionBindingKey(sig) === canonActionKey,
    ),
  )
  for (const idxTomb of indexedTombstones) {
    if (isSubjectSuppressedByTombstone(
      [idxTomb.subjectFingerprint],
      idxTomb.effectFingerprint,
      DEFAULT_PREREQ_STATE_VERSION,
      undefined,
      scopedOptions,
      idxTomb.subjectEntityId,
    )) {
      return true
    }
  }
  return isSubjectSuppressedByTombstone(
    [canonAct.subjectFingerprint, canonActionKey, actionSig, `${sceneKey}:${canonActionKey}`, `${sceneKey}:${actionSig}`],
    canonAct.effectFingerprint,
    DEFAULT_PREREQ_STATE_VERSION,
    undefined,
    scopedOptions,
    canonAct.subjectEntityId,
  ) || isSubjectSuppressedByTombstone(
    [canonAct.subjectFingerprint, canonActionKey, actionSig, `${sceneKey}:${canonActionKey}`, `${sceneKey}:${actionSig}`],
    canonActionKey,
    DEFAULT_PREREQ_STATE_VERSION,
    undefined,
    scopedOptions,
    canonAct.subjectEntityId,
  )
}

function isLeadSuppressedByTombstone(
  lead: LeadRecord,
  options?: LeadTombstoneFilterOptions,
): boolean {
  if (!options?.tombstones || options.tombstones.length === 0)
    return false
  const effectStillPresent = options.effectStillPresentByLeadId?.[lead.leadId]
  const canonicalIdentity = computeCanonicalLeadTombstoneIdentity(lead)
  const defaultLeadEffect = computeCanonicalPredicateEffectId(buildLeadAdvancePredicate(lead))
  const effectFingerprint = options.effectFingerprintByLeadId?.[lead.leadId] ?? defaultLeadEffect
  const causalPrereqVersion = options.prereqStateVersion
    ?? computePrerequisiteStateVersion(
      options.entityTable,
      lead.requiredPrerequisite ? [lead.requiredPrerequisite] : undefined,
    )
  const candidateSubjects = [
    canonicalIdentity.subjectFingerprint,
    lead.leadId,
    lead.targetSceneHint ? `${lead.leadId}@${lead.targetSceneHint}` : '',
    ...(lead.subjectId && options.currentSceneKey
      ? [computeCanonicalInteractionTombstoneIdentity(options.currentSceneKey, lead.subjectId).subjectFingerprint]
      : []),
  ].filter(s => s.trim().length > 0)

  // `M13-1-R5/R6 P1-06`: Always query with an explicit `(subjectEntityId, effectFingerprint)`!
  return isSubjectSuppressedByTombstone(
    candidateSubjects,
    effectFingerprint,
    causalPrereqVersion,
    effectStillPresent,
    options,
    canonicalIdentity.subjectEntityId,
  )
}

/**
 * 0-LLM Deterministic Key-Lock Prerequisite Wakeup:
 * Whenever `EntityTable` holds an active/acquired item, flag, or resource matching a
 * `blocked` `LeadRecord.requiredPrerequisite`, flips that lead to `status: 'actionable', priority: 10`
 * unless suppressed by an active `MilestoneTombstone` (`M13-1 F2`).
 */
export function wakeupBlockedLeadsFromEntities(
  leadLedger: LeadLedgerState,
  entityTable: GenericEntityTableState,
  stepIndex: number,
  tombstoneOptions?: LeadTombstoneFilterOptions,
): {
  leadLedger: LeadLedgerState
  awakenedLeadIds: string[]
  suppressedLeadIds: string[]
} {
  const activeEntities = Object.values(entityTable.entities).filter((rec) => {
    if (rec.attrs.held === false || rec.attrs.unlocked === false || rec.attrs.active === false)
      return false
    return true
  })
  if (activeEntities.length === 0)
    return { leadLedger, awakenedLeadIds: [], suppressedLeadIds: [] }

  const awakenedLeadIds: string[] = []
  const suppressedLeadIds: string[] = []
  const nextLeads: Record<string, LeadRecord> = { ...leadLedger.leads }

  for (const [leadId, lead] of Object.entries(leadLedger.leads)) {
    if (lead.status !== 'blocked' || !lead.requiredPrerequisite)
      continue
    if (activeEntities.some(rec => canonicalEntityMatchesPrerequisite(lead.requiredPrerequisite!, rec.entityKey, rec.label))) {
      if (isLeadSuppressedByTombstone(lead, tombstoneOptions)) {
        suppressedLeadIds.push(leadId)
        continue
      }
      nextLeads[leadId] = {
        ...lead,
        status: 'actionable',
        priority: 10,
        updatedAtStep: stepIndex,
      }
      awakenedLeadIds.push(leadId)
    }
  }

  if (awakenedLeadIds.length === 0)
    return { leadLedger, awakenedLeadIds: [], suppressedLeadIds }

  return {
    leadLedger: {
      revision: leadLedger.revision + 1,
      leads: nextLeads,
    },
    awakenedLeadIds,
    suppressedLeadIds,
  }
}

function buildLeadAdvancePredicate(
  lead: LeadRecord,
  currentSceneKey?: string,
): SemanticPredicate {
  if (lead.targetSceneHint && lead.targetSceneHint.trim().length >= 2) {
    const cleanHint = lead.targetSceneHint.trim()
    if (!currentSceneKey || !currentSceneKey.toLowerCase().includes(cleanHint.toLowerCase())) {
      // `M13-1-R2 P1-01`: Require actual arrival at `targetSceneHint` (`scene_matches`), NEVER `text_matches(cleanHint)`
      // (which falsely completed leads whenever dialogue merely warned that `targetSceneHint` was still locked/sealed!)
      // and NEVER `scene_changed_from(currentSceneKey)`!
      return { kind: 'scene_matches', prefixOrExact: cleanHint }
    }
  }
  if (lead.kind === 'frontier_exit' && currentSceneKey) {
    return { kind: 'scene_changed_from', sceneKey: currentSceneKey }
  }
  // `M13-1-R2 P1-01`: Subject-bearing leads without an unreached `targetSceneHint` probe via `canonical_progress`,
  // which has `strongProof === false` so Step A NEVER marks the subject-bearing `LeadRecord` `'resolved'` on weak churn!
  return { kind: 'canonical_progress' }
}

function appendSynthesizedSubgoal(
  tree: ObjectiveTreeState,
  spec: ObjectiveNodeSpec,
  stepIndex: number,
  options?: {
    initialDistance?: number
    leaseScopeKey?: string
    priorScopedLease?: ScopedProgressLeaseRecord
    leaseLedgerByScopeKey?: Readonly<Record<string, ScopedProgressLeaseRecord>>
    prereqStateVersion?: string
    worldlineMilestoneCount?: number
  },
): ObjectiveTreeState {
  const effectiveLedger: Record<string, ScopedProgressLeaseRecord> = {
    ...options?.leaseLedgerByScopeKey,
    ...(options?.leaseScopeKey && options.priorScopedLease
      ? { [options.leaseScopeKey]: options.priorScopedLease }
      : {}),
  }
  const node = createLeaseHydratedObjectiveNode({
    spec,
    status: 'active',
    stepIndex,
    initialDistance: options?.initialDistance,
    leaseScopeKey: options?.leaseScopeKey,
    prereqStateVersion: options?.prereqStateVersion,
    worldlineMilestoneCount: options?.worldlineMilestoneCount,
    leaseLedgerByScopeKey: effectiveLedger,
    existingNodesForScope: tree.subgoals,
  })

  // `M13-1-R2 P1-03`: Protect ALL `'suspended'` subgoals from history pruning!
  const suspendedNodes = tree.subgoals.filter(n => n.status === 'suspended')
  const nonSuspendedNodes = tree.subgoals.filter(n => n.status !== 'suspended')
  const retainedHistory = [...suspendedNodes, ...nonSuspendedNodes.slice(-15)]

  return {
    ...tree,
    revision: tree.revision + 1,
    subgoals: [...retainedHistory, node],
  }
}

export interface AutonomousPreemptionRequest {
  spec: ObjectiveNodeSpec
  reason: string
  kernelMintedPreemptionInstanceId?: string
  requireReturnToFrontier?: boolean
  resumePredicates?: readonly SemanticPredicate[]
}

function isBookmarkReadyToResume(params: {
  candidate: ObjectiveNode
  tree: ObjectiveTreeState
  bookmarks?: readonly SuspendedFrontierBookmark[]
  verifiedPreemptorGoalIds?: ReadonlySet<string>
  verifiedPreemptorInstanceIds?: ReadonlySet<string>
  currentTimelineId?: string
  currentTimelineEpoch?: number
  currentSceneKey?: string
  predicateContext?: SemanticPredicateContext
  leaseLedgerByScopeKey?: Readonly<Record<string, ScopedProgressLeaseRecord>>
  prereqStateVersion?: string
  worldlineMilestoneCount?: number
}): boolean {
  // `M13-1-R4/R7/R8 P1-03`: Fail-closed when bookmark metadata, non-empty `preemptingObjectiveId`,
  // timeline ownership, or mandatory `preemptingInstanceId` completion proof is missing!
  const bookmark = params.bookmarks?.find(b => b.suspendedObjectiveId === params.candidate.objectiveId)
  if (!bookmark)
    return false

  if (bookmark.invalidated || bookmark.requiresRelocalization)
    return false
  if (params.currentTimelineEpoch !== undefined && bookmark.timelineEpoch !== params.currentTimelineEpoch)
    return false
  if (params.currentTimelineId && bookmark.timelineId && bookmark.timelineId !== params.currentTimelineId)
    return false
  if (!bookmark.preemptingObjectiveId?.trim())
    return false

  const preemptorId = bookmark.preemptingObjectiveId.trim()
  const requiredInst = bookmark.preemptingInstanceId?.trim()
  if (!requiredInst)
    return false
  const matchingPreemptorNodes = params.tree.subgoals.filter(n => n.objectiveId === preemptorId)
  const preemptorCompleted = Boolean(
    params.verifiedPreemptorInstanceIds?.has(requiredInst)
    || matchingPreemptorNodes.some(
      n => n.status === 'completed'
        && n.preemptionInstanceId === requiredInst
        && isCertifiedStrongSubgoalCompletion(n),
    ),
  )
  if (!preemptorCompleted)
    return false

  if (
    bookmark.requireReturnToFrontier
    && bookmark.frontierFingerprint
    && bookmark.frontierFingerprint !== 'frontier-unknown'
    && params.currentSceneKey !== bookmark.frontierFingerprint
  ) {
    return false
  }

  if (bookmark.resumePredicates.length > 0) {
    if (!params.predicateContext)
      return false
    for (const pred of bookmark.resumePredicates) {
      if (!evaluateSemanticPredicate(pred, params.predicateContext).satisfied)
        return false
    }
  }

  // `M13-1-R8 P1-05`: Unified scope lease verdict merging savedLease, candidate node, historical nodes,
  // and `leaseLedgerByScopeKey`!
  const scopeKey = params.candidate.leaseScopeKey
    ?? bookmark.savedLease?.leaseScopeKey
    ?? resolveCanonicalObjectiveSpecScopeKey({
      spec: params.candidate,
      prereqStateVersion: params.prereqStateVersion,
      worldlineMilestoneCount: params.worldlineMilestoneCount,
    })
  const verdict = evaluateMergedObjectiveScopeLeaseEligibility({
    scopeKey,
    defaultMaxBudget: params.candidate.maxStepsBudget,
    fallbackSpent: params.candidate.stepsSpent,
    fallbackHorizon: params.candidate.leaseHorizonSteps,
    fallbackSinceRenewal: params.candidate.stepsSinceLastRenewal,
    fallbackStalled: params.candidate.stalled,
    initialDistance: params.candidate.bestRemainingDistance,
    savedLease: bookmark.savedLease,
    priorLease: params.leaseLedgerByScopeKey?.[scopeKey],
    existingNodesForScope: params.tree.subgoals.filter(n => n.objectiveInstanceId !== params.candidate.objectiveInstanceId),
  })
  return verdict.eligible
}

/**
 * Endogenous Objective Synthesizer (`goalMode === 'autonomous'`):
 * 1. Reconciles completed or budget-expired active objectives back into `LeadLedger`
 *    (rejecting weak escape completions on subject-bearing leads per `F1`, and renewing
 *    navigation budgets via verified directed-distance `ProgressLease` before abandoning per `F3`);
 * 2. Supports non-destructive survival/logistics preemption (`status: 'suspended'`, 0 budget burn,
 *    0 `attempts` penalty) and automatic bookmark resumption when idle (`F2`);
 * 3. Suppresses tombstoned milestones across resupply roundtrips unless reactivated (`F2`);
 * 4. When no active subgoal exists, synthesizes a predicate-gated `ObjectiveNode` in priority order:
 *    - **P0**: Newly unlocked backtrack leads (`status === 'actionable' && priority >= 10 && requiredPrerequisite`)
 *    - **P1**: Highest-priority `actionable` NPC / item / mystery leads
 *    - **P2**: `UnifiedStateGraph` / `VisualPlaceMemory` unexplored frontier BFS
 */
export function synthesizeAutonomousObjectiveIfNeeded(params: {
  objectiveTree: ObjectiveTreeState
  leadLedger: LeadLedgerState
  stateGraph: UnifiedStateGraph
  placeMemory?: GenericVisualPlaceMemory
  entityTable?: GenericEntityTableState
  observation: AtomicSurfaceObservation
  isPixelObs?: boolean
  currentSceneKey?: string
  promptMode?: PromptRenderMode
  stepIndex: number
  preemption?: AutonomousPreemptionRequest
  resumeSuspendedWhenIdle?: boolean
  bookmarks?: readonly SuspendedFrontierBookmark[]
  currentTimelineId?: string
  currentTimelineEpoch?: number
  predicateContext?: SemanticPredicateContext
  worldlineMilestoneCount?: number
  leaseLedgerByScopeKey?: Readonly<Record<string, ScopedProgressLeaseRecord>>
  tombstones?: readonly MilestoneTombstone[]
  prereqStateVersion?: string
  currentOptionSignatures?: readonly string[]
  currentOptionsBySubjectEntityId?: Readonly<Record<string, readonly string[]>>
  verifiedPreemptorGoalIds?: ReadonlySet<string>
  verifiedPreemptorInstanceIds?: ReadonlySet<string>
  effectStillPresentByLeadId?: Readonly<Record<string, boolean>>
  effectFingerprintByLeadId?: Readonly<Record<string, string>>
  p2ActionBindingsBySignature?: LeadTombstoneFilterOptions['p2ActionBindingsBySignature']
  signalContext?: LeadTombstoneFilterOptions['signalContext']
}): {
  objectiveTree: ObjectiveTreeState
  leadLedger: LeadLedgerState
  synthesizedObjectiveId?: string
  synthesisTier?: 'preemption_override' | 'resumed_bookmark' | 'P0_unlocked_backtrack' | 'P1_actionable_lead' | 'P2_topology_frontier'
  expiredObjectiveId?: string
  suspendedObjectiveId?: string
  resumedObjectiveId?: string
  suppressedLeadIds?: string[]
  createdBookmark?: SuspendedFrontierBookmark
} {
  let nextTree = structuredClone(params.objectiveTree)
  const nextLeads: Record<string, LeadRecord> = structuredClone(params.leadLedger.leads)
  let leadsRevision = params.leadLedger.revision
  let expiredObjectiveId: string | undefined
  let suspendedObjectiveId: string | undefined
  let createdBookmark: SuspendedFrontierBookmark | undefined
  const suppressedLeadIds: string[] = []

  const effectivePredicateContext: SemanticPredicateContext = params.predicateContext ?? {
    observation: params.observation,
    currentSceneKey: params.currentSceneKey,
    entityTable: params.entityTable,
    stateGraph: params.stateGraph,
  }

  const tombstoneOptions: LeadTombstoneFilterOptions = {
    tombstones: params.tombstones,
    entityTable: params.entityTable,
    currentSceneKey: params.currentSceneKey,
    prereqStateVersion: params.prereqStateVersion,
    currentOptionSignatures: params.currentOptionSignatures,
    currentOptionsBySubjectEntityId: params.currentOptionsBySubjectEntityId,
    effectStillPresentByLeadId: params.effectStillPresentByLeadId,
    effectFingerprintByLeadId: params.effectFingerprintByLeadId,
    p2ActionBindingsBySignature: params.p2ActionBindingsBySignature,
    signalContext: params.signalContext ?? {
      predicateContext: effectivePredicateContext,
    },
  }

  // Step A: Reconcile completed objectives -> mark linked leads `resolved`
  // (`M13-1-R3 P1-01`: single authoritative `canResolveLeadWithCertifiedSubgoal` gate verifying
  // structured strong completion AND subject/target alignment!)
  for (const sub of nextTree.subgoals) {
    if (sub.status === 'completed') {
      for (const [id, lead] of Object.entries(nextLeads)) {
        if (lead.objectiveId === sub.objectiveId && lead.status === 'active') {
          if (!canResolveLeadWithCertifiedSubgoal(lead, sub)) {
            nextLeads[id] = {
              ...lead,
              status: 'actionable',
              objectiveId: undefined,
              updatedAtStep: params.stepIndex,
            }
            leadsRevision += 1
          }
          else {
            nextLeads[id] = {
              ...lead,
              status: 'resolved',
              updatedAtStep: params.stepIndex,
            }
            leadsRevision += 1
          }
        }
      }
    }
  }

  // Step A.5 (`M13-1 F2` + `M13-1-R2 P1-03`): Higher-priority survival/logistics preemption suspends
  // the active goal with zero budget loss, zero `attempts` penalty, and extracts `SuspendedFrontierBookmark`
  // metadata strictly from the PREEMPTED goal (`currentActive` + its linked leads)!
  if (params.preemption) {
    const currentActive = getActiveSubgoal(nextTree)
    const isExactSameActivePreemption = Boolean(
      currentActive
      && currentActive.objectiveId === params.preemption.spec.objectiveId
      && (
        (
          Boolean(params.preemption.kernelMintedPreemptionInstanceId)
          && currentActive.preemptionInstanceId === params.preemption.kernelMintedPreemptionInstanceId
        )
        || (
          !params.preemption.kernelMintedPreemptionInstanceId
          && currentActive.title === params.preemption.spec.title
          && currentActive.goalRole === params.preemption.spec.goalRole
          && JSON.stringify(currentActive.advanceWhen) === JSON.stringify(params.preemption.spec.advanceWhen)
        )
      ),
    )
    if (isExactSameActivePreemption) {
      return {
        objectiveTree: nextTree,
        leadLedger: { revision: leadsRevision, leads: nextLeads },
      }
    }
    // `M13-1-R8 P1-03`: Never trust caller-provided `spec.preemptionInstanceId`; use only a coordinator-minted
    // `kernelMintedPreemptionInstanceId` or mint a fresh kernel instance ID right here!
    const resolvedPreemptInstId = params.preemption.kernelMintedPreemptionInstanceId?.trim()
      || mintKernelPreemptionInstanceId(
        params.preemption.spec.objectiveId,
        params.currentTimelineEpoch ?? 0,
        params.stepIndex,
      )
    const stampedPreemptSpec: ObjectiveNodeSpec = {
      ...structuredClone(params.preemption.spec),
      preemptionInstanceId: resolvedPreemptInstId,
    }
    if (currentActive) {
      const preemptedLeadIds: string[] = []
      let preemptedPriority: number | undefined
      const suspended = suspendActiveSubgoal(nextTree, {
        stepIndex: params.stepIndex,
        reason: params.preemption.reason,
      })
      nextTree = suspended.tree
      suspendedObjectiveId = suspended.suspendedNode?.objectiveId
      if (suspendedObjectiveId) {
        for (const [id, lead] of Object.entries(nextLeads)) {
          if (lead.objectiveId === suspendedObjectiveId && (lead.status === 'active' || lead.status === 'actionable')) {
            preemptedLeadIds.push(id)
            if (preemptedPriority === undefined || lead.priority > preemptedPriority)
              preemptedPriority = lead.priority
            nextLeads[id] = {
              ...lead,
              status: 'actionable',
              updatedAtStep: params.stepIndex,
            }
            leadsRevision += 1
          }
        }
        const wantReturn = Boolean(currentActive.requireReturnToFrontier)
        const savedResumePredicates = currentActive.resumePredicates && currentActive.resumePredicates.length > 0
          ? [...currentActive.resumePredicates]
          : []
        createdBookmark = {
          bookmarkId: `bm:${suspendedObjectiveId}:s${params.stepIndex}`,
          campaignId: 'session',
          ...(params.currentTimelineId ? { timelineId: params.currentTimelineId } : {}),
          timelineEpoch: params.currentTimelineEpoch ?? 0,
          parentGoalId: 'root',
          suspendedObjectiveId,
          preemptingObjectiveId: stampedPreemptSpec.objectiveId,
          preemptingInstanceId: resolvedPreemptInstId,
          linkedLeadIds: preemptedLeadIds,
          ...(preemptedPriority !== undefined ? { originalPriority: preemptedPriority } : {}),
          frontierFingerprint: params.currentSceneKey ?? 'frontier-unknown',
          ...(wantReturn ? { requireReturnToFrontier: true } : {}),
          resumePredicates: structuredClone(savedResumePredicates),
          remainingActiveBudget: Math.max(1, currentActive.maxStepsBudget - currentActive.stepsSpent),
          progressEvidenceRefs: [],
          suspendedAtStep: params.stepIndex,
          reason: params.preemption.reason,
        }
      }
    }
    const initDist = computeVerifiedDirectedRemainingDistance({
      fromNodeKey: params.currentSceneKey,
      targetNodeKey: stampedPreemptSpec.targetSceneKey,
      stateGraph: params.stateGraph,
      placeMemory: params.placeMemory,
    })
    const preemptLeaseScopeKey = resolveCanonicalObjectiveSpecScopeKey({
      spec: stampedPreemptSpec,
      prereqStateVersion: params.prereqStateVersion ?? DEFAULT_PREREQ_STATE_VERSION,
      worldlineMilestoneCount: params.worldlineMilestoneCount,
    })
    nextTree = appendSynthesizedSubgoal(nextTree, stampedPreemptSpec, params.stepIndex, {
      initialDistance: initDist,
      leaseScopeKey: preemptLeaseScopeKey,
      priorScopedLease: params.leaseLedgerByScopeKey?.[preemptLeaseScopeKey],
      leaseLedgerByScopeKey: params.leaseLedgerByScopeKey,
      prereqStateVersion: params.prereqStateVersion ?? DEFAULT_PREREQ_STATE_VERSION,
      worldlineMilestoneCount: params.worldlineMilestoneCount,
    })
    return {
      objectiveTree: nextTree,
      leadLedger: { revision: leadsRevision, leads: nextLeads },
      synthesizedObjectiveId: stampedPreemptSpec.objectiveId,
      synthesisTier: 'preemption_override',
      ...(suspendedObjectiveId ? { suspendedObjectiveId } : {}),
      ...(createdBookmark ? { createdBookmark } : {}),
    }
  }

  // Step B (`M13-1-R2 P1-04`): Stage 2 ONLY evaluates objective budget / horizon expiration!
  // Lease distance renewal happens exclusively in Stage 6 on real `dispatched && physicalProgress` receipts.
  const activeIdx = nextTree.subgoals.findIndex(n => n.status === 'active')
  if (activeIdx >= 0) {
    const refreshedActive = nextTree.subgoals[activeIdx]!
    const horizonExpired = refreshedActive.leaseHorizonSteps !== undefined
      && (refreshedActive.stepsSinceLastRenewal ?? 0) >= refreshedActive.leaseHorizonSteps
    if (refreshedActive.stepsSpent >= refreshedActive.maxStepsBudget || horizonExpired) {
      expiredObjectiveId = refreshedActive.objectiveId
      nextTree.subgoals[activeIdx] = {
        ...refreshedActive,
        status: 'abandoned',
      }
      nextTree.revision += 1

      for (const [id, lead] of Object.entries(nextLeads)) {
        if (lead.objectiveId === refreshedActive.objectiveId && (lead.status === 'active' || lead.status === 'actionable')) {
          const nextAttempts = lead.attempts + 1
          nextLeads[id] = {
            ...lead,
            attempts: nextAttempts,
            status: nextAttempts >= 2 ? 'dead_end' : 'blocked',
            priority: Math.max(1, lead.priority - 3),
            updatedAtStep: params.stepIndex,
          }
          leadsRevision += 1
        }
      }
    }
  }

  if (getActiveSubgoal(nextTree)) {
    return {
      objectiveTree: nextTree,
      leadLedger: { revision: leadsRevision, leads: nextLeads },
      ...(expiredObjectiveId ? { expiredObjectiveId } : {}),
    }
  }

  // Step B.5 (`M13-1-R2/R6 P1-02 & P1-03`): Always scan `'suspended'` subgoals to detect unready bookmarks
  // EVEN when `resumeSuspendedWhenIdle === false` (Stage 2 read-only preview!), so unready suspended bookmarks
  // NEVER let ordinary P0/P1/P2 standard candidates jump ahead into the active slot!
  let hasUnreadySuspendedBookmark = false
  for (let i = nextTree.subgoals.length - 1; i >= 0; i--) {
    const candidate = nextTree.subgoals[i]!
    if (candidate.status !== 'suspended')
      continue
    const linkedLeadEntry = Object.entries(nextLeads).find(([, l]) => l.objectiveId === candidate.objectiveId)
    if (linkedLeadEntry && isLeadSuppressedByTombstone(linkedLeadEntry[1], tombstoneOptions)) {
      suppressedLeadIds.push(linkedLeadEntry[0])
      continue
    }
    const matchingBm = params.bookmarks?.find(b => b.suspendedObjectiveId === candidate.objectiveId)
    const ready = isBookmarkReadyToResume({
      candidate,
      tree: nextTree,
      bookmarks: params.bookmarks,
      verifiedPreemptorGoalIds: params.verifiedPreemptorGoalIds,
      verifiedPreemptorInstanceIds: params.verifiedPreemptorInstanceIds,
      currentTimelineId: params.currentTimelineId,
      currentTimelineEpoch: params.currentTimelineEpoch,
      currentSceneKey: params.currentSceneKey,
      predicateContext: effectivePredicateContext,
      leaseLedgerByScopeKey: params.leaseLedgerByScopeKey,
      prereqStateVersion: params.prereqStateVersion,
      worldlineMilestoneCount: params.worldlineMilestoneCount,
    })
    if (!ready) {
      // If bookmark failed ONLY because its canonical scope lease is already exhausted/stalled (`P1-05`),
      // mark it abandoned rather than blocking lower-layer progress forever!
      const candidateScopeKey = candidate.leaseScopeKey
        ?? matchingBm?.savedLease?.leaseScopeKey
        ?? resolveCanonicalObjectiveSpecScopeKey({
          spec: candidate,
          prereqStateVersion: params.prereqStateVersion,
          worldlineMilestoneCount: params.worldlineMilestoneCount,
        })
      const candidateVerdict = evaluateMergedObjectiveScopeLeaseEligibility({
        scopeKey: candidateScopeKey,
        defaultMaxBudget: candidate.maxStepsBudget,
        fallbackSpent: candidate.stepsSpent,
        fallbackHorizon: candidate.leaseHorizonSteps,
        fallbackSinceRenewal: candidate.stepsSinceLastRenewal,
        fallbackStalled: candidate.stalled,
        initialDistance: candidate.bestRemainingDistance,
        savedLease: matchingBm?.savedLease,
        priorLease: params.leaseLedgerByScopeKey?.[candidateScopeKey],
        existingNodesForScope: nextTree.subgoals.filter(n => n.objectiveInstanceId !== candidate.objectiveInstanceId),
      })
      if (!candidateVerdict.eligible) {
        nextTree.subgoals[i] = {
          ...candidate,
          status: 'abandoned',
          stalled: true,
          stepsSpent: candidateVerdict.effectiveSpent,
          stepsSinceLastRenewal: candidateVerdict.effectiveSinceRenewal,
          maxStepsBudget: candidateVerdict.effectiveMaxBudget,
          leaseHorizonSteps: candidateVerdict.effectiveHorizon,
          leaseScopeKey: candidateScopeKey,
        }
        nextTree.revision += 1
        continue
      }
      hasUnreadySuspendedBookmark = true
      continue
    }
    if (params.resumeSuspendedWhenIdle === false)
      continue
    const resumed = resumeSuspendedSubgoal(nextTree, {
      objectiveId: candidate.objectiveId,
      stepIndex: params.stepIndex,
      savedLease: matchingBm?.savedLease,
      leaseLedgerByScopeKey: params.leaseLedgerByScopeKey,
      prereqStateVersion: params.prereqStateVersion,
      worldlineMilestoneCount: params.worldlineMilestoneCount,
    })
    if (resumed.resumedNode) {
      nextTree = resumed.tree
      if (linkedLeadEntry && linkedLeadEntry[1].status === 'actionable') {
        nextLeads[linkedLeadEntry[0]] = {
          ...linkedLeadEntry[1],
          status: 'active',
          updatedAtStep: params.stepIndex,
        }
        leadsRevision += 1
      }
      return {
        objectiveTree: nextTree,
        leadLedger: { revision: leadsRevision, leads: nextLeads },
        resumedObjectiveId: resumed.resumedNode.objectiveId,
        synthesisTier: 'resumed_bookmark',
        ...(expiredObjectiveId ? { expiredObjectiveId } : {}),
        ...(suppressedLeadIds.length > 0 ? { suppressedLeadIds } : {}),
      }
    }
  }

  // If a suspended bookmark is waiting on its return-to-frontier / resume condition (`R04`),
  // keep the suspended goal frozen and do NOT let ordinary `pending` or P1/P2 overwrite its lead!
  if (hasUnreadySuspendedBookmark) {
    const waitingBookmark = [...(params.bookmarks ?? [])]
      .reverse()
      .find(b => !b.invalidated && !b.requiresRelocalization && nextTree.subgoals.some(n => n.status === 'suspended' && n.objectiveId === b.suspendedObjectiveId))
    if (
      waitingBookmark?.requireReturnToFrontier
      && waitingBookmark.frontierFingerprint
      && waitingBookmark.frontierFingerprint !== 'frontier-unknown'
      && params.currentSceneKey !== waitingBookmark.frontierFingerprint
    ) {
      const returnObjId = `auto-return-${waitingBookmark.suspendedObjectiveId.slice(0, 20)}-s${params.stepIndex}`
      const returnSpec: ObjectiveNodeSpec = {
        objectiveId: returnObjId,
        title: `Return to suspended frontier ${waitingBookmark.frontierFingerprint}`,
        advanceWhen: { kind: 'scene_matches', prefixOrExact: waitingBookmark.frontierFingerprint },
        maxStepsBudget: 16,
        goalRole: 'maintenance',
        targetSceneKey: waitingBookmark.frontierFingerprint,
      }
      const returnDist = computeVerifiedDirectedRemainingDistance({
        fromNodeKey: params.currentSceneKey,
        targetNodeKey: waitingBookmark.frontierFingerprint,
        stateGraph: params.stateGraph,
        placeMemory: params.placeMemory,
      })
      const returnScopeKey = resolveCanonicalObjectiveSpecScopeKey({
        spec: returnSpec,
        prereqStateVersion: params.prereqStateVersion ?? DEFAULT_PREREQ_STATE_VERSION,
        worldlineMilestoneCount: params.worldlineMilestoneCount,
      })
      const priorReturnLease = params.leaseLedgerByScopeKey?.[returnScopeKey]
      const returnAlreadyStalled = Boolean(priorReturnLease?.stalled)
        || nextTree.subgoals.some(prev => prev.leaseScopeKey === returnScopeKey && prev.status === 'abandoned')
      if (!returnAlreadyStalled) {
        nextTree = appendSynthesizedSubgoal(nextTree, returnSpec, params.stepIndex, {
          initialDistance: returnDist,
          leaseScopeKey: returnScopeKey,
          priorScopedLease: priorReturnLease,
        })
        return {
          objectiveTree: nextTree,
          leadLedger: { revision: leadsRevision, leads: nextLeads },
          synthesizedObjectiveId: returnObjId,
          synthesisTier: 'P2_topology_frontier',
          ...(expiredObjectiveId ? { expiredObjectiveId } : {}),
        }
      }
    }
    return {
      objectiveTree: nextTree,
      leadLedger: { revision: leadsRevision, leads: nextLeads },
      ...(expiredObjectiveId ? { expiredObjectiveId } : {}),
    }
  }

  // Filter out leads tied to still-suspended objectives or suppressed by `MilestoneTombstone` (`F2`)
  const suspendedObjectiveIds = new Set(
    nextTree.subgoals.filter(n => n.status === 'suspended').map(n => n.objectiveId),
  )

  // Step C: P0 (unlocked backtrack lead) -> P1 (highest priority actionable lead)
  const actionableLeads = Object.values(nextLeads)
    .filter((l) => {
      if (l.status !== 'actionable')
        return false
      if (l.objectiveId && suspendedObjectiveIds.has(l.objectiveId))
        return false
      if (isLeadSuppressedByTombstone(l, tombstoneOptions)) {
        suppressedLeadIds.push(l.leadId)
        return false
      }
      return true
    })
    .sort((a, b) => {
      const aUnlocked = a.priority >= 10 && Boolean(a.requiredPrerequisite) ? 1 : 0
      const bUnlocked = b.priority >= 10 && Boolean(b.requiredPrerequisite) ? 1 : 0
      if (aUnlocked !== bUnlocked)
        return bUnlocked - aUnlocked
      if (b.priority !== a.priority)
        return b.priority - a.priority
      return a.createdAtStep - b.createdAtStep
    })

  for (const chosen of actionableLeads) {
    const isP0 = chosen.priority >= 10 && Boolean(chosen.requiredPrerequisite)
    const objId = `auto-${isP0 ? 'p0' : 'p1'}-${chosen.leadId.slice(0, 24)}-s${params.stepIndex}`
    const targetSceneKey = chosen.targetSceneHint?.trim() || undefined
    const leadPrereqVer = computePrerequisiteStateVersion(
      params.entityTable,
      chosen.requiredPrerequisite ? [chosen.requiredPrerequisite] : undefined,
    )
    const canonicalLeadTaskKey = computeCanonicalLeadTaskSemanticKey(chosen)
    const spec: ObjectiveNodeSpec = {
      objectiveId: objId,
      title: isP0
        ? `[Backtrack Unlocked] ${chosen.title}${chosen.targetSceneHint ? ` (@${chosen.targetSceneHint})` : ''}`
        : chosen.title,
      advanceWhen: buildLeadAdvancePredicate(chosen, params.currentSceneKey),
      maxStepsBudget: isP0 ? 18 : 16,
      ...(targetSceneKey ? { targetSceneKey } : {}),
    }
    const leaseScopeKey = resolveCanonicalObjectiveSpecScopeKey({
      spec,
      taskSemanticKey: canonicalLeadTaskKey,
      targetFingerprint: targetSceneKey ?? canonicalLeadTaskKey,
      prereqStateVersion: leadPrereqVer,
      worldlineMilestoneCount: params.worldlineMilestoneCount,
    })
    const initDist = computeVerifiedDirectedRemainingDistance({
      fromNodeKey: params.currentSceneKey,
      targetNodeKey: targetSceneKey,
      stateGraph: params.stateGraph,
      placeMemory: params.placeMemory,
    })
    const candidateTree = appendSynthesizedSubgoal(nextTree, spec, params.stepIndex, {
      initialDistance: initDist,
      leaseScopeKey,
      priorScopedLease: params.leaseLedgerByScopeKey?.[leaseScopeKey],
      leaseLedgerByScopeKey: params.leaseLedgerByScopeKey,
      prereqStateVersion: leadPrereqVer,
      worldlineMilestoneCount: params.worldlineMilestoneCount,
    })
    if (!getActiveSubgoal(candidateTree)) {
      // Scope lease is already exhausted or stalled (`P1-05`) — try next actionable lead!
      continue
    }
    nextTree = candidateTree
    nextLeads[chosen.leadId] = {
      ...chosen,
      status: 'active',
      objectiveId: objId,
      updatedAtStep: params.stepIndex,
    }
    leadsRevision += 1
    return {
      objectiveTree: nextTree,
      leadLedger: { revision: leadsRevision, leads: nextLeads },
      synthesizedObjectiveId: objId,
      synthesisTier: isP0 ? 'P0_unlocked_backtrack' : 'P1_actionable_lead',
      ...(expiredObjectiveId ? { expiredObjectiveId } : {}),
      ...(suppressedLeadIds.length > 0 ? { suppressedLeadIds } : {}),
    }
  }

  // Step D: P2 Topology Frontier BFS (`UnifiedStateGraph`, plus `VisualPlaceMemory` on pixel surfaces)
  const useCanonicalProgress = isPromptModeV32OrNewer(params.promptMode ?? 'v3.1')
  const fallbackProgressPredicate: SemanticPredicate = useCanonicalProgress
    ? { kind: 'canonical_progress' }
    : { kind: 'surface_changed' }
  const graphTopo = queryUnifiedStateGraphTopology(params.stateGraph, params.currentSceneKey)
  const localSceneFp = params.currentSceneKey ?? 'current-scene'
  const untombstonedLocalActions = graphTopo.unexploredActions.filter(actSig =>
    !isP2ActionSuppressedByTombstone({
      sceneKey: localSceneFp,
      actionSig: actSig,
      stateGraph: params.stateGraph,
      tombstoneOptions,
    }),
  )
  if (untombstonedLocalActions.length > 0) {
    const p2LocalScopeKey = computeProgressLeaseScopeKey({
      taskSemanticKey: `p2_local:${localSceneFp}`,
      targetFingerprint: localSceneFp,
      prereqStateVersion: DEFAULT_PREREQ_STATE_VERSION,
      worldlineMilestoneCount: params.worldlineMilestoneCount,
    })
    const priorLocalLease = params.leaseLedgerByScopeKey?.[p2LocalScopeKey]
    const alreadyStalledLocal = nextTree.subgoals.some(
      prev => prev.leaseScopeKey === p2LocalScopeKey && prev.status === 'abandoned',
    )
    if (!priorLocalLease?.stalled && !alreadyStalledLocal) {
      const sampleActs = untombstonedLocalActions.slice(0, 3).join(', ')
      const objId = `auto-p2-local-s${params.stepIndex}`
      const spec: ObjectiveNodeSpec = {
        objectiveId: objId,
        title: `Explore untested interactions/exits in current scene (${sampleActs})`.slice(0, 175),
        advanceWhen: useCanonicalProgress
          ? { kind: 'canonical_progress' }
          : (params.currentSceneKey
              ? {
                  kind: 'any',
                  predicates: [
                    { kind: 'scene_changed_from', sceneKey: params.currentSceneKey },
                    fallbackProgressPredicate,
                  ],
                }
              : fallbackProgressPredicate),
        maxStepsBudget: 10,
      }
      nextTree = appendSynthesizedSubgoal(nextTree, spec, params.stepIndex, {
        leaseScopeKey: p2LocalScopeKey,
        priorScopedLease: priorLocalLease,
      })
      return {
        objectiveTree: nextTree,
        leadLedger: { revision: leadsRevision, leads: nextLeads },
        synthesizedObjectiveId: objId,
        synthesisTier: 'P2_topology_frontier',
        ...(expiredObjectiveId ? { expiredObjectiveId } : {}),
        ...(suppressedLeadIds.length > 0 ? { suppressedLeadIds } : {}),
      }
    }
  }

  if (graphTopo.nearestFrontier) {
    const nf = graphTopo.nearestFrontier
    const untombstonedFrontierActions = nf.unexploredActions.filter(actSig =>
      !isP2ActionSuppressedByTombstone({
        sceneKey: nf.targetSceneKey,
        actionSig: actSig,
        stateGraph: params.stateGraph,
        tombstoneOptions,
      }),
    )
    const frontierSubjectSuppressed = isSubjectSuppressedByTombstone(
      [`scene_exhausted:${nf.targetSceneKey}`, nf.targetSceneKey],
      `scene_exhausted:${nf.targetSceneKey}`,
      DEFAULT_PREREQ_STATE_VERSION,
      undefined,
      tombstoneOptions,
    )
    if (!frontierSubjectSuppressed && (nf.unexploredActions.length === 0 || untombstonedFrontierActions.length > 0)) {
      const p2ScopeKey = computeProgressLeaseScopeKey({
        taskSemanticKey: `p2_bfs:${nf.targetSceneKey}`,
        targetFingerprint: nf.targetSceneKey,
        prereqStateVersion: DEFAULT_PREREQ_STATE_VERSION,
        worldlineMilestoneCount: params.worldlineMilestoneCount,
      })
      const priorP2Lease = params.leaseLedgerByScopeKey?.[p2ScopeKey]
      const alreadyStalledInTree = nextTree.subgoals.some(
        prev => prev.leaseScopeKey === p2ScopeKey && prev.status === 'abandoned',
      )
      // `M13-1-R2 P1-05`: Never allow an expired/stalled P2 frontier target at the exact same worldline
      // milestone state to reset `stepsSpent` to 0 by merely rotating its `-s<step>` objective ID!
      if (!priorP2Lease?.stalled && !alreadyStalledInTree) {
        const firstStep = nf.path[0]?.actionSig ?? 'known exit'
        const objId = `auto-p2-bfs-s${params.stepIndex}`
        const maxStepsBudget = Math.min(24, Math.max(8, nf.path.length * 4 + 4))
        const spec: ObjectiveNodeSpec = {
          objectiveId: objId,
          title: `Navigate toward frontier ${nf.targetSceneKey} (start via ${firstStep}) to test ${untombstonedFrontierActions[0] ?? 'exit'}`.slice(0, 175),
          advanceWhen: {
            kind: 'scene_matches',
            prefixOrExact: nf.targetSceneKey,
          },
          maxStepsBudget,
          targetSceneKey: nf.targetSceneKey,
        }
        nextTree = appendSynthesizedSubgoal(nextTree, spec, params.stepIndex, {
          initialDistance: nf.path.length,
          leaseScopeKey: p2ScopeKey,
          priorScopedLease: priorP2Lease,
        })
        return {
          objectiveTree: nextTree,
          leadLedger: { revision: leadsRevision, leads: nextLeads },
          synthesizedObjectiveId: objId,
          synthesisTier: 'P2_topology_frontier',
          ...(expiredObjectiveId ? { expiredObjectiveId } : {}),
          ...(suppressedLeadIds.length > 0 ? { suppressedLeadIds } : {}),
        }
      }
    }
  }

  if (params.isPixelObs && params.placeMemory) {
    const pixelTopo = queryVisualPlaceTopology(params.placeMemory, {
      currentPlaceId: params.currentSceneKey,
      availableKeys: params.observation.availableKeys,
    })
    const pixSceneFp = params.currentSceneKey ?? 'pixel-current'
    const untombstonedPixelDirs = pixelTopo.unexploredActions.filter(dir =>
      !isP2ActionSuppressedByTombstone({
        sceneKey: pixSceneFp,
        actionSig: dir,
        stateGraph: params.stateGraph,
        tombstoneOptions,
      }),
    )
    if (untombstonedPixelDirs.length > 0) {
      const p2PixScopeKey = computeProgressLeaseScopeKey({
        taskSemanticKey: `p2_pixdir:${pixSceneFp}`,
        targetFingerprint: pixSceneFp,
        prereqStateVersion: DEFAULT_PREREQ_STATE_VERSION,
        worldlineMilestoneCount: params.worldlineMilestoneCount,
      })
      const priorPixLease = params.leaseLedgerByScopeKey?.[p2PixScopeKey]
      const alreadyStalledPix = nextTree.subgoals.some(
        prev => prev.leaseScopeKey === p2PixScopeKey && prev.status === 'abandoned',
      )
      if (!priorPixLease?.stalled && !alreadyStalledPix) {
        const dirs = untombstonedPixelDirs.slice(0, 3).join(', ')
        const objId = `auto-p2-pixdir-s${params.stepIndex}`
        const spec: ObjectiveNodeSpec = {
          objectiveId: objId,
          title: `Probe unexplored directions/interactions (${dirs}) from ${params.currentSceneKey ?? 'current area'}`,
          advanceWhen: params.currentSceneKey
            ? { kind: 'scene_changed_from', sceneKey: params.currentSceneKey }
            : fallbackProgressPredicate,
          maxStepsBudget: 12,
        }
        nextTree = appendSynthesizedSubgoal(nextTree, spec, params.stepIndex, {
          leaseScopeKey: p2PixScopeKey,
          priorScopedLease: priorPixLease,
        })
        return {
          objectiveTree: nextTree,
          leadLedger: { revision: leadsRevision, leads: nextLeads },
          synthesizedObjectiveId: objId,
          synthesisTier: 'P2_topology_frontier',
          ...(expiredObjectiveId ? { expiredObjectiveId } : {}),
        }
      }
    }
  }

  return {
    objectiveTree: nextTree,
    leadLedger: { revision: leadsRevision, leads: nextLeads },
    ...(expiredObjectiveId ? { expiredObjectiveId } : {}),
  }
}

export function formatLeadLedgerInSlot(
  leadLedger: LeadLedgerState,
  maxLeads = 6,
): string {
  const visible = Object.values(leadLedger.leads)
    .filter(l => l.status === 'active' || l.status === 'actionable' || l.status === 'blocked')
    .sort((a, b) => {
      const rank = (s: LeadRecord['status']) => (s === 'active' ? 3 : (s === 'actionable' ? 2 : 1))
      const rDiff = rank(b.status) - rank(a.status)
      if (rDiff !== 0)
        return rDiff
      return b.priority - a.priority
    })
    .slice(0, maxLeads)

  if (visible.length === 0)
    return ''

  const items = visible.map((l) => {
    if (l.status === 'active')
      return `★ACTIVE ${l.leadId}: ${l.title}`
    if (l.status === 'actionable')
      return `▶ACTIONABLE(p=${l.priority}) ${l.leadId}: ${l.title}${l.targetSceneHint ? ` [@${l.targetSceneHint}]` : ''}`
    return `🔒BLOCKED ${l.leadId}: ${l.title}${l.requiredPrerequisite ? ` (needs: ${l.requiredPrerequisite})` : ''}`
  })
  return `[Leads]: ${items.join(' | ')}`.slice(0, 460)
}
