import type { AtomicUiElement, GoalMode } from '../../contracts/surface'
import type { AtomicAgentArmId } from '../../contracts/trace'
import type { PromptRenderMode } from '../../contracts/tuning'

import * as v from 'valibot'

import { isPromptModeV32OrNewer } from '../../contracts/tuning'

export type ReflectionMode = 'off' | 'shadow' | 'active'

export type HeartbeatMode = 'strict-heartbeat' | 'certified-progress'

export interface ReflectionPolicy {
  windows: readonly [number, number, number]
  ringCapacity: number
  maxLoopPeriod: number
  fastDecay: number
  slowDecay: number
  fastTrigger: number
  slowTrigger: number
  releaseThreshold: number
  heartbeatSteps: number
  slowProgressHeartbeatSteps: number
  minReflectorIntervalSteps: number
  initialPressureMinStep: number
  recoveryTtlSteps: number
  coolingTtlSteps: number
  maxReflectionsPerSession: number
  inFlightTimeoutMs: number
  beliefDedupSimilarityThreshold: number
  quarantineDefaultTtlSteps: number
}

export const DEFAULT_REFLECTION_POLICY: ReflectionPolicy = {
  windows: [12, 24, 48],
  ringCapacity: 48,
  maxLoopPeriod: 8,
  fastDecay: 0.85,
  slowDecay: 0.96,
  fastTrigger: 0.65,
  slowTrigger: 0.50,
  releaseThreshold: 0.30,
  heartbeatSteps: 24,
  slowProgressHeartbeatSteps: 30,
  minReflectorIntervalSteps: 18,
  initialPressureMinStep: 6,
  recoveryTtlSteps: 6,
  coolingTtlSteps: 4,
  maxReflectionsPerSession: 48,
  inFlightTimeoutMs: 90_000,
  beliefDedupSimilarityThreshold: 0.62,
  quarantineDefaultTtlSteps: 36,
}

export function resolveReflectionPolicy(overrides?: Partial<ReflectionPolicy>): ReflectionPolicy {
  if (!overrides)
    return { ...DEFAULT_REFLECTION_POLICY }
  return {
    ...DEFAULT_REFLECTION_POLICY,
    ...overrides,
    windows: overrides.windows ?? DEFAULT_REFLECTION_POLICY.windows,
  }
}

/**
 * Guardrail: All legacy prompt modes (`< v3.2`) and diagnostic-disabled arms
 * (`bare-think`, `airi-tiered-no-diag`, `heuristic-smoke`) force `reflectionMode = 'off'`
 * so existing golden snapshots experience zero byte drift.
 */
export function resolveReflectionMode(params: {
  promptMode: PromptRenderMode
  arm: AtomicAgentArmId
  enableDiagnostics: boolean
  explicitMode?: ReflectionMode
}): ReflectionMode {
  if (!isPromptModeV32OrNewer(params.promptMode))
    return 'off'
  if (!params.enableDiagnostics)
    return 'off'
  if (params.arm !== 'airi-tiered-full')
    return 'off'
  return params.explicitMode ?? 'active'
}

export function resolveHeartbeatMode(params: {
  goalMode: GoalMode
  explicitHeartbeatMode?: HeartbeatMode
}): HeartbeatMode {
  if (params.explicitHeartbeatMode)
    return params.explicitHeartbeatMode
  return params.goalMode === 'autonomous' ? 'strict-heartbeat' : 'certified-progress'
}

export type InteractionRole
  = | 'decision_hub'
    | 'modal_prompt'
    | 'dialogue_advance'
    | 'navigation'
    | 'form_input'
    | 'canvas_playfield'
    | 'unknown'

export interface SemanticObservationSketch {
  stepIndex: number
  timelineEpoch: number
  sceneKey?: string
  placeId?: string
  visualClusterKey: string
  pHash?: string
  isDarkFrame: boolean
  interactionRole: InteractionRole
  focusedTarget?: string
  optionLabels: string[]
  affordanceSignature: string
  decisionHubId: string
  narrativeText: string
  reliableText: string
  numericTokens: string[]
  textConfidence: number
  hasModalOrPrompt: boolean
  enabledControlCount: number
  availableKeys: string[]
  objectiveScore?: number
  frameRef?: string
}

export type ActionExpectationIntent
  = | 'branch_selection'
    | 'dismiss_feedback'
    | 'spatial_move'
    | 'state_wait'
    | 'form_commit'
    | 'exploratory_act'

export interface ActionExpectation {
  intent: ActionExpectationIntent
  actionSignature: string
  actionOp: string
  targetKey?: string
  key?: string
  fromHubId: string
  fromInteractionRole: InteractionRole
  fromFocusedTarget?: string
  fromVisualCluster: string
  expectedMaxReturnSteps: number
}

export type ExpectationStatus = 'satisfied' | 'contradicted' | 'inconclusive' | 'pending'

export type SemanticOutcomeTag
  = | 'accepted'
    | 'rejected'
    | 'dismissed'
    | 'returned_to_hub'
    | 'pending'
    | 'no_effect'
    | 'advanced'

export interface SemanticActionOutcome {
  expectationStatus: ExpectationStatus
  outcomeTag: SemanticOutcomeTag
  netProgress: 'verified' | 'none' | 'unknown'
  summaryTag: string
}

export type BeliefPolarity = 'positive' | 'negative' | 'neutral'

export interface StrategyWriteAttemptRecord {
  stepIndex: number
  timelineEpoch: number
  key: string
  scope: string
  polarity: BeliefPolarity
  clusterId: string
  factPreview: string
  deduplicatedIntoKey?: string
  blockedByQuarantineId?: string
}

export interface MetaStepEvidence {
  stepIndex: number
  timelineEpoch: number
  before: SemanticObservationSketch
  after: SemanticObservationSketch
  beforeElements?: AtomicUiElement[]
  beforeViewport?: { width: number, height: number }
  expectation: ActionExpectation
  outcome: SemanticActionOutcome
  textNovelty: number
  numericNovelty: boolean
  uiChanged: boolean
  canonicalProgress: boolean
  certifiedMilestone?: string
  strategyWriteClusters: string[]
}

export interface WindowStagnationMetrics {
  windowSize: number
  sampleCount: number
  textGain: number
  effectiveVisualClusters: number
  combinedGain: number
  edgeRecurrence: number
  detectedPeriod?: number
  cycleHubStep?: number
  cycleFeedbackStep?: number
  cycleReturnStep?: number
  dominantActionRatio: number
  beliefConcentration: number
  falsificationRate: number
  windowScore: number
}

export interface StagnationPressureSnapshot {
  stepScore: number
  fastPressure: number
  slowPressure: number
  windows: WindowStagnationMetrics[]
  dominantPeriod?: number
  topRepeatedActionSignature?: string
  topDominantBeliefClusterId?: string
  causalLoopFrames?: {
    hubStep: number
    feedbackStep: number
    returnStep: number
    currentStep: number
  }
}

export type ReflectionTriggerReason
  = | 'pressure_fast'
    | 'pressure_slow'
    | 'strict_heartbeat'
    | 'certified_heartbeat'
    | 'certified_hard_ceiling'

export const MetaReflectionClassificationSchema = v.picklist([
  'healthy_progress',
  'genuine_slow_progress',
  'belief_trap_loop',
  'affordance_misgrounding',
  'navigation_oscillation',
  'resource_or_rule_deadlock',
  'insufficient_evidence',
])

export type MetaReflectionClassification = v.InferOutput<typeof MetaReflectionClassificationSchema>

export const CounterBeliefRuleDraftSchema = v.object({
  title: v.pipe(v.string(), v.minLength(1), v.maxLength(120)),
  summary: v.pipe(v.string(), v.minLength(1), v.maxLength(320)),
  scope: v.optional(v.pipe(
    v.nullable(v.string()),
    v.transform(val => (typeof val === 'string' && val.trim().length > 0 ? val.trim().slice(0, 64) : undefined)),
  )),
})

export const CooledTargetHintSchema = v.object({
  focusedTarget: v.optional(v.pipe(
    v.nullable(v.string()),
    v.transform(val => (typeof val === 'string' && val.trim().length > 0 ? val.trim().slice(0, 120) : undefined)),
  )),
  actionSignature: v.optional(v.pipe(
    v.nullable(v.string()),
    v.transform(val => (typeof val === 'string' && val.trim().length > 0 ? val.trim().slice(0, 160) : undefined)),
  )),
})

export const RecommendedActionHintSchema = v.object({
  kind: v.picklist(['press_key', 'click_element', 'click_pixel', 'click_norm1000']),
  key: v.optional(v.pipe(
    v.nullable(v.string()),
    v.transform(s => (typeof s === 'string' && s.trim().length > 0 ? s.trim().slice(0, 40) : undefined)),
  )),
  label: v.optional(v.pipe(
    v.nullable(v.string()),
    v.transform(s => (typeof s === 'string' && s.trim().length > 0 ? s.trim().slice(0, 120) : undefined)),
  )),
  x: v.optional(v.pipe(
    v.nullable(v.number()),
    v.transform(n => (typeof n === 'number' && Number.isFinite(n) ? n : undefined)),
  )),
  y: v.optional(v.pipe(
    v.nullable(v.number()),
    v.transform(n => (typeof n === 'number' && Number.isFinite(n) ? n : undefined)),
  )),
})

export type RecommendedActionHint = v.InferOutput<typeof RecommendedActionHintSchema>

export const MetaReflectionVerdictSchema = v.object({
  classification: MetaReflectionClassificationSchema,
  confidence: v.pipe(v.number(), v.minValue(0), v.maxValue(1)),
  diagnosisSummary: v.pipe(v.string(), v.minLength(1), v.maxLength(600)),
  falsifiedBeliefSummary: v.optional(v.pipe(
    v.nullable(v.string()),
    v.transform(val => (typeof val === 'string' && val.trim().length > 0 ? val.trim().slice(0, 400) : undefined)),
  )),
  retractMemoryKeys: v.optional(
    v.pipe(
      v.nullable(v.array(v.nullable(v.string()))),
      v.transform(arr => (arr ?? [])
        .filter((item): item is string => typeof item === 'string' && item.trim().length > 0)
        .map(item => item.trim().slice(0, 120))),
    ),
    [],
  ),
  counterBeliefRule: v.optional(v.pipe(
    v.nullable(CounterBeliefRuleDraftSchema),
    v.transform(val => val ?? undefined),
  )),
  cooledTargetHint: v.optional(v.pipe(
    v.nullable(CooledTargetHintSchema),
    v.transform((val) => {
      if (!val || (!val.focusedTarget && !val.actionSignature))
        return undefined
      return val
    }),
  )),
  recommendedActionHint: v.optional(v.pipe(
    v.nullable(RecommendedActionHintSchema),
    v.transform(val => val ?? undefined),
  )),
  selectedPlanId: v.optional(v.pipe(
    v.nullable(v.string()),
    v.transform(val => (typeof val === 'string' && val.trim().length > 0 ? val.trim().slice(0, 80) : undefined)),
  )),
  recoveryHypothesis: v.optional(v.pipe(
    v.nullable(v.string()),
    v.transform(val => (typeof val === 'string' && val.trim().length > 0 ? val.trim().slice(0, 400) : undefined)),
  )),
  evidenceStepIndices: v.optional(
    v.pipe(
      v.nullable(v.array(v.number())),
      v.transform(arr => arr ?? []),
    ),
    [],
  ),
})

export type MetaReflectionVerdict = v.InferOutput<typeof MetaReflectionVerdictSchema>

export type RecoveryPlanKind
  = | 'shift_focus_direction'
    | 'select_alternative_control'
    | 'inspect_or_backtrack'
    | 'replan_objective'
    | 'restore_checkpoint'

export interface RecoveryCandidatePlan {
  planId: string
  kind: RecoveryPlanKind
  label: string
  description: string
  suggestedActions: string[]
}

export type RecoveryPredicate
  = | { kind: 'focus_moved_from', previousFocus: string, hubId: string }
    | { kind: 'exited_decision_hub', hubId: string }
    | { kind: 'entered_distinct_visual_cluster', excludedClusters: string[] }
    | { kind: 'verified_milestone_delta', baselineScore?: number }

export type RecoveryOverlayStage = 'probing' | 'probe_succeeded' | 'alternative_branch_entered' | 'recovered' | 'expired' | 'invalidated'

export interface RecoveryOverlay {
  overlayId: string
  createdAtStep: number
  expiresAtStep: number
  timelineEpoch: number
  classification: MetaReflectionClassification
  planId: string
  planKind: RecoveryPlanKind
  hypothesis: string
  originHubId: string
  originFocusedTarget?: string
  originVisualClusters: string[]
  probePredicate?: RecoveryPredicate
  recoveryPredicate: RecoveryPredicate
  stage: RecoveryOverlayStage
  retractedMemoryKeys: string[]
  counterRuleId?: string
}

export interface ActionCoolingRule {
  ruleId: string
  createdAtStep: number
  expiresAtStep: number
  timelineEpoch: number
  decisionHubId: string
  hubSceneKey?: string
  hubPlaceId?: string
  hubOptionLabels?: string[]
  hubAffordanceSignature?: string
  hubVisualClusterKey?: string
  hubPhash?: string
  interactionRole: InteractionRole
  focusedTarget?: string
  actionSignature: string
  reason: string
  triggerCount: number
  cursorShiftedSinceLastConfirm?: boolean
}

export interface PresentedMemoryEntrySnapshot {
  kind: 'fact' | 'rule'
  key: string
  scope: string
  sceneKey?: string
  text: string
  versionTag: string
}

export interface QuarantinedMemory {
  quarantineId: string
  entryKind?: 'fact' | 'rule'
  originalKey: string
  scope: string
  sceneKey?: string
  polarity: BeliefPolarity
  factText: string
  ruleSummary?: string
  clusterId: string
  quarantinedAtStep: number
  expiresAtStep: number
  timelineEpoch: number
  reason: string
  blockedReinsertCount: number
}

export interface StrategyBeliefIndexEntry {
  clusterId: string
  canonicalKey: string
  scope: string
  polarity: BeliefPolarity
  representativeText: string
  firstSeenStep: number
  lastSeenStep: number
  writeAttempts: number
}

export interface RecoveryIncident {
  incidentId: string
  hubId: string
  focusedTarget?: string
  timelineEpoch: number
  firstStep: number
  lastStep: number
  escalationLevel: number
  classifications: MetaReflectionClassification[]
  outcomes: MetaRecoveryOutcomeGrade[]
}

export type MetaRecoveryOutcomeGrade = 'R0' | 'R1' | 'R2' | 'R3'

export type RecoveryInterventionKind = 'none' | 'shadow_logged' | 'advisory_only' | 'redirect'

export interface AtomicRawTurnMetaReflection {
  mode: Exclude<ReflectionMode, 'off'>
  heartbeatMode: HeartbeatMode
  timelineEpoch: number
  fastPressure: number
  slowPressure: number
  stepStagnationScore: number
  dominantPeriod?: number
  semanticOutcomeTag?: SemanticOutcomeTag
  canonicalActionSignature?: string
  actionSignatureVersion?: 'mrs.v1'
  activeEventIdAtDecision?: string
  overlayIdAtDecision?: string
  activeDirectiveLine?: string
  triggeredThisStep?: ReflectionTriggerReason
  consumedVerdict?: {
    requestId: string
    requestedAtStep: number
    classification: MetaReflectionClassification
    confidence: number
    selectedPlanId?: string
    retractedMemoryKeys: string[]
  }
  activeOverlay?: {
    overlayId: string
    planId: string
    stage: RecoveryOverlayStage
    remainingSteps: number
  }
  arbitration?: {
    intervention: RecoveryInterventionKind
    originalActionSummary?: string
    redirectedActionSummary?: string
    coolingRuleId?: string
    discardedMemoryNotesCount: number
  }
}

export interface MetaRecoveryTrainingEvent {
  schemaVersion: 'meta_recovery_event.v1'
  eventId: string
  sessionId: string
  gameId: string
  timelineEpoch: number
  triggerStep: number
  appliedStep: number
  evaluatedAtStep: number
  triggerReason: ReflectionTriggerReason
  classification: MetaReflectionClassification
  confidence: number
  diagnosisSummary: string
  falsifiedBeliefSummary?: string
  retractedMemoryKeys: string[]
  counterRuleSummary?: string
  selectedPlanId?: string
  cooledActionSignature?: string
  redirectCount: number
  dismissExemptCount: number
  pressureAtTrigger: { fast: number, slow: number }
  pressureAtEvaluation: { fast: number, slow: number }
  filmstripSteps: number[]
  outcomeGrade: MetaRecoveryOutcomeGrade
  outcomeReason: string
}
