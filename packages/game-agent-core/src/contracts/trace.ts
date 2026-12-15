import type {
  CampaignBudgetState,
  CampaignOutcome,
  CertifiedKnowledgeKind,
  ImmutableKernelRequestRecord,
  KnowledgeProvenance,
  KnowledgeVerificationProof,
  ObservableSignal,
} from '../campaign/campaign-contracts'
import type { CampaignCoordinatorState } from '../campaign/campaign-coordinator'
import type { DeliberationMode } from '../deliberation/tactical-deliberation'
import type {
  CanonicalProgressClassification,
  CanonicalProgressState,
} from '../diagnostics/canonical-progress'
import type { HeartbeatTrackerState } from '../diagnostics/reflection/heartbeat'
import type {
  ActionCoolingRule,
  AtomicRawTurnMetaReflection,
  MetaRecoveryTrainingEvent,
  QuarantinedMemory,
} from '../diagnostics/reflection/reflection-contracts'
import type { TacticalTempoMode } from '../kernel/tempo-pacing'
import type { HomeostaticLogisticsState, LogisticsDecision } from '../logistics/logistics-contracts'
import type { CrossEpisodePriorLedger } from '../memory/cross-episode-priors'
import type { GenericEntityTableState } from '../memory/entity-table'
import type { CuratorExecutionReceipt, CuratorRuntimeState } from '../memory/memory-curator'
import type { GenericMemoryLedgerState, MemoryLifetime } from '../memory/memory-ledger-tool'
import type {
  LeadLedgerState,
  MetaBranchMemoryState,
  TimelineCheckpointSnapshot,
  TimelineMemoryState,
} from '../memory/memory-scopes'
import type { UnifiedStateGraph } from '../memory/state-graph'
import type { GenericVisualPlaceMemory } from '../memory/visual-place-memory'
import type { ObjectiveTreeState } from '../objectives/objective-tree'
import type { PlannerExecutionReceipt } from '../objectives/planner-stage'
import type { SemanticPredicate } from '../objectives/predicates'
import type {
  DomainActionProposalBase,
  DomainStepReceiptBase,
} from '../routing/tiered-domain-orchestrator'
import type { SkillRegistryState } from '../skills/skill-runner'
import type { SessionCheckpointRecord } from '../tools/surface-tools'
import type {
  AgentDecisionAudit,
  AgentDiagnosticAssessment,
} from './diagnostics'
import type { RunPolicy } from './knowledge-pack'
import type { PerceptionProviderTrace } from './observation-v2'
import type {
  AtomicRefReboundReceipt,
  AtomicSurfaceObservation,
  AtomicUiAction,
  GoalMode,
  OfflineEvaluatedState,
  SuccessCriteriaConfig,
} from './surface'
import type { PromptRenderMode } from './tuning'

export type CompletionVerdictStatus = 'achieved' | 'not_achieved' | 'unverified'

export type CompletionSource = 'evaluator' | 'success_criteria' | 'critic' | 'verifier_detected'

export interface CompletionFrameInput {
  base64?: string
  path?: string
}

export interface NarrativeEvidenceEntry {
  stepIndex: number
  source: 'visible_text' | 'ocr_bottom' | 'ocr_tool'
  text: string
}

export interface CompletionCriticRequest {
  sessionId: string
  gameId: string
  goal: string
  stepIndex: number
  trigger: 'model_claim' | 'proactive_candidate' | 'pending_clear_candidate' | 'rescore'
  /**
   * Retained for telemetry only; omitted from `critic-goal-verifier.v2` prompts for blind verification.
   */
  modelClaimedGoalStatus?: 'in_progress' | 'achieved' | 'need_long_horizon'
  narrativeEvidence?: readonly NarrativeEvidenceEntry[]
  narrativeCollectionEnabled?: boolean
  startFrame?: CompletionFrameInput
  previousFrame?: CompletionFrameInput
  currentFrame: CompletionFrameInput
}

export interface CompletionCriticResponse {
  verdict: CompletionVerdictStatus
  evidence: string
  model: string
  promptTemplateVersion?: string
  calibrationRunId?: string
  provisionalCalibration?: boolean
  fallbackFromModel?: string
  fallbackReason?: string
  latencyMs: number
  estimatedCostUsd?: number
  inputTokens?: number
  outputTokens?: number
}

export interface CompletionCriticConfigSummary {
  model: string
  promptTemplateVersion: string
  calibrationRunId?: string
  provisionalCalibration?: boolean
  calibratedFallbackModels?: string[]
  maxOutputTokens?: number
}

export interface CompletionCriticAdapter {
  readonly metadata?: CompletionCriticConfigSummary
  verifyCompletion: (request: CompletionCriticRequest, signal?: AbortSignal) => Promise<CompletionCriticResponse>
}

export interface CriticCalibrationModelMetrics {
  model: string
  totalCases: number
  positiveCases?: number
  negativeCases?: number
  falseAcceptCount: number
  falseRejectCount: number
  unverifiedCount: number
  falseAcceptRate: number
  falseRejectRate: number
  unverifiedRate: number
  passedGate: boolean
}

export interface CriticCalibrationLockManifest {
  calibrationRunId: string
  promptTemplateVersion: string
  maxFalseAcceptRate?: number
  maxFalseRejectRate?: number
  primaryModel?: string
  calibratedModels?: string[]
  calibratedFallbackModels?: string[]
  models?: Record<string, CriticCalibrationModelMetrics> | CriticCalibrationModelMetrics[]
}

export interface CompletionVerificationRecord {
  stepIndex: number
  trigger: 'model_claim' | 'proactive_candidate' | 'pending_clear_candidate' | 'evaluator' | 'rescore'
  verdict: CompletionVerdictStatus
  evidence: string
  verifier: {
    kind: 'evaluator' | 'success_criteria' | 'pixel_precondition' | 'critic' | 'fallback_unverified'
    model?: string
    promptTemplateVersion?: string
    calibrationRunId?: string
    provisionalCalibration?: boolean
    fallbackFromModel?: string
    fallbackReason?: string
    latencyMs?: number
    estimatedCostUsd?: number
    inputTokens?: number
    outputTokens?: number
  }
  completionSource?: CompletionSource
}

export interface AgentModelIdentity {
  baseUrl: string
  modelAlias: string
  weightsPath?: string
  weightsSha256Prefix?: string
  serverConfigHash?: string
  provider?: string
}

export type AtomicAgentArmId
  = | 'heuristic-smoke'
    | 'bare-think'
    | 'airi-tiered-no-diag'
    | 'airi-tiered-full'

export type GenericToolArmId = AtomicAgentArmId

export interface AtomicAgentArmConfig {
  armId: AtomicAgentArmId
  useModel: boolean
  enableShortCircuit: boolean
  alwaysThink: boolean
  enableMemory: boolean
  enableDiagnostics: boolean
  maxToolCallsPerTurn: number
}

export type AtomicAgentDecisionAudit = AgentDecisionAudit

export interface AtomicAgentMemoryNote {
  key: string
  scope: string
  fact: string
  hidden?: boolean
  lifetime?: MemoryLifetime
  sceneKey?: string
}

export type AtomicModelDecision
  = | {
    mode: 'tool_call'
    capability: string
    input: Record<string, unknown>
    rationale: string
  }
  | {
    mode: 'act'
    action: AtomicUiAction
    goalStatus: 'in_progress' | 'achieved' | 'need_long_horizon'
    rationale: string
    memoryNotes: AtomicAgentMemoryNote[]
    decisionAudit?: AtomicAgentDecisionAudit
  }
  | {
    mode: 'run_macro'
    macroId: string
    goalStatus: 'in_progress' | 'achieved' | 'need_long_horizon'
    rationale: string
    memoryNotes: AtomicAgentMemoryNote[]
    decisionAudit?: AtomicAgentDecisionAudit
  }

export interface AtomicParsedModelResponse {
  ok: boolean
  decision?: AtomicModelDecision
  thought: string
  parseMode: 'strict' | 'extracted' | 'error'
  error?: string
}

export type AtomicDecisionPayload
  = | { kind: 'act', action: AtomicUiAction, targetKey?: string, summary: string }
    | { kind: 'run_macro', macroId: string, targetKey: string, summary: string }

export interface AtomicProposal extends DomainActionProposalBase<AtomicDecisionPayload> {}

export interface AtomicReceipt extends DomainStepReceiptBase {
  dispatched: boolean
  unexpectedEffects: string[]
  transientAsyncAdvance?: boolean
}

export interface AtomicTierMemory {
  lastActionLabel?: string
  consecutiveNoChange: number
}

export interface AtomicAgentStepTrace {
  stepIndex: number
  executedTier: 'short_circuit' | 'specialized' | 'tier1_direct' | 'tier2_escalated' | 'tier3_planner'
  enableThinking: boolean
  deliberationMode?: DeliberationMode
  tacticalTempoMode?: TacticalTempoMode
  escalationKind?: string
  escalationMode?: 'reactive' | 'proactive'
  enabledElementCount: number
  actionOp: string
  actionSummary: string
  selectedTargetKey?: string
  macroId?: string
  rationale: string
  thought: string
  llmCalls: number
  dynamicToolCalls: string[]
  toolReceiptClosed: boolean
  inspectMutated: boolean
  uiChanged: boolean
  physicalUiChanged?: boolean
  canonicalProgress?: boolean
  progressClassification?: CanonicalProgressClassification
  surfaceHashBefore: string
  surfaceHashAfter: string
  objectiveScoreBefore?: number
  objectiveScoreAfter?: number
  opponentObjectiveScoreAfter?: number
  diagnosticTriggerKind?: string
  auditRejectedCount: number
  unexpectedEffects: string[]
  dispatched: boolean
  refRebound?: AtomicRefReboundReceipt
  latencyMs: number
  screenshotPath?: string
  perceptionTrace?: PerceptionProviderTrace[]
  usedKnowledgeRuleIds?: string[]
  activeObjectiveId?: string
  advancedObjectiveIds?: string[]
  synthesizedObjectiveId?: string
  synthesisTier?: 'preemption_override' | 'resumed_bookmark' | 'P0_unlocked_backtrack' | 'P1_actionable_lead' | 'P2_topology_frontier'
  awakenedLeadIds?: string[]
  plannerReceipt?: PlannerExecutionReceipt
  curatorReceipt?: CuratorExecutionReceipt
  completionVerification?: CompletionVerificationRecord
}

export type GenericToolStepTrace = AtomicAgentStepTrace

export type AtomicRawObservationSnapshot = Omit<AtomicSurfaceObservation, 'screenshotBase64'> & {
  elementsNormalizedCenters?: Record<string, [number, number]>
}

export interface AtomicRawLlmAttempt {
  attemptIndex: number
  phase: 'tool_call' | 'tool_blocked' | 'parse_failed' | 'audit_rejected' | 'accepted_act' | 'accepted_macro'
  enableThinking: boolean
  systemPrompt: string
  userPrompt: string
  rawOutput: string
  attachedImageCount?: number
  zoomImagesAttached?: number
  scratchpadLineCount?: number
  promptSha256?: string
  parsedMode?: string
  parsedDecision?: Record<string, unknown>
  rejectionReasons?: string[]
  error?: string
  toolCapability?: string
  toolInput?: Record<string, unknown>
  toolOutputSummary?: string
  latencyMs?: number
}

export interface AtomicRawTurnRecord {
  schemaVersion: 'atomic_raw_turn.v1'
  promptFormatVersion?: PromptRenderMode
  tuningHash?: string
  kernelCommit?: string
  modelIdentity?: AgentModelIdentity
  criticConfig?: CompletionCriticConfigSummary
  runPolicy?: RunPolicy
  goalMode?: GoalMode
  effectiveGoal?: string
  knowledgePackId?: string
  usedKnowledgeRuleIds?: string[]
  assistedByRestore?: boolean
  successCriteria?: SuccessCriteriaConfig
  sessionId: string
  gameId: string
  armId: AtomicAgentArmId
  stepIndex: number
  executedTier: AtomicAgentStepTrace['executedTier']
  enableThinking: boolean
  deliberationMode?: DeliberationMode
  tacticalTempoMode?: TacticalTempoMode
  escalationKind?: string
  escalationMode?: 'reactive' | 'proactive'
  beforeScreenshotPath?: string
  preRestoreBeforeScreenshotPath?: string
  afterScreenshotPath?: string
  observationBefore: AtomicRawObservationSnapshot
  observationAfter: AtomicRawObservationSnapshot
  workingMemoryDigest: string
  recentActions: GenericMemoryLedgerState['recentActions']
  toolScratchpad: string[]
  registeredMacros: Array<{ macroId: string, name: string, description: string, stepCount: number }>
  openDiagnosisBefore?: AgentDiagnosticAssessment
  openDiagnosisAfter?: AgentDiagnosticAssessment
  llmAttempts: AtomicRawLlmAttempt[]
  chosenPayload: AtomicDecisionPayload
  normalizedAction?: Record<string, unknown>
  chosenRationale: string
  chosenThought: string
  chosenGoalStatus: AtomicProposal['goalStatus']
  memoryNotesWritten: AtomicAgentMemoryNote[]
  evalBefore: OfflineEvaluatedState
  evalAfter: OfflineEvaluatedState
  uiChanged: boolean
  physicalUiChanged?: boolean
  canonicalProgress?: boolean
  progressClassification?: CanonicalProgressClassification
  dispatched: boolean
  refRebound?: AtomicRefReboundReceipt
  receiptClosed: boolean
  auditRejectedCount: number
  unexpectedEffects: string[]
  latencyMs: number
  narrativeEvidence?: NarrativeEvidenceEntry[]
  completionVerification?: CompletionVerificationRecord
  metaReflection?: AtomicRawTurnMetaReflection
}

export interface AtomicAgentSessionResult {
  sessionId: string
  armId: AtomicAgentArmId
  gameId: string
  goalMode?: GoalMode
  promptFormatVersion?: PromptRenderMode
  tuningHash?: string
  kernelCommit?: string
  modelIdentity?: AgentModelIdentity
  criticConfig?: CompletionCriticConfigSummary
  runPolicy?: RunPolicy
  effectiveGoal?: string
  knowledgePackId?: string
  usedKnowledgeRuleIds?: string[]
  assistedByRestore?: boolean
  checkpointsSaved?: number
  restoresUsed?: number
  outcome: 'win' | 'loss' | 'draw' | 'completed' | 'completed_provisional' | 'max_steps' | 'capture_blank_unsupported'
  abortReason?: string
  completionSource?: CompletionSource
  criticCalls?: number
  criticTotalLatencyMs?: number
  criticEstimatedCostUsd?: number
  objectiveScore?: number
  opponentObjectiveScore?: number
  steps: number
  llmCalls: number
  dynamicToolCalls: number
  shortCircuitCount: number
  tier1Count: number
  tier2Count: number
  thinkingCalls: number
  parseFailures: number
  auditRejections: number
  illegalActionLoops: number
  stateDesyncs: number
  receiptClosureRate: number
  meanStepLatencyMs: number
  totalLatencyMs: number
  diagnosticTriggers: string[]
  memoryDigest: string
  macroCount: number
  plannerCalls?: number
  plannerFallbacks?: number
  curatorCalls?: number
  curatorFailures?: number
  curatorFallbackBeats?: number
  reflectorCalls?: number
  reflectorParseFailures?: number
  reflectorTimeouts?: number
  reflectorTransportFailures?: number
  reflectorTotalLatencyMs?: number
  metaRecoveryEvents?: MetaRecoveryTrainingEvent[]
  memoryLedgerSnapshot?: GenericMemoryLedgerState
  placeMemorySnapshot?: GenericVisualPlaceMemory
  stateGraphSnapshot?: UnifiedStateGraph
  entityTableSnapshot?: GenericEntityTableState
  objectiveTreeSnapshot?: ObjectiveTreeState
  skillRegistrySnapshot?: SkillRegistryState
  timelineMemorySnapshot?: TimelineMemoryState
  metaBranchMemorySnapshot?: MetaBranchMemoryState
  leadLedgerSnapshot?: LeadLedgerState
  crossEpisodePriorsSnapshot?: CrossEpisodePriorLedger
  persistentRuleCandidates?: Array<{ ruleId: string, title?: string, summary: string, provenance?: KnowledgeProvenance }>
  verificationProofs?: Record<string, KnowledgeVerificationProof>
  historicalVerificationProofs?: Record<string, KnowledgeVerificationProof>
  sessionVerificationProofs?: Record<string, KnowledgeVerificationProof>
  unverifiedHypothesisIds?: string[]
  knownExternalHypothesisIds?: string[]
  revokedHypothesisIds?: string[]
  revokedProofIds?: string[]
  revokedTimelineEpochs?: number[]
  trustedDispatchReceiptRefs?: string[]
  trustedObservationEvidenceRefs?: string[]
  trustedRequestIds?: string[]
  resolvedObjectiveIds?: string[]
  registeredLocalProvenanceIds?: string[]
  timelineId?: string
  campaignOutcome?: CampaignOutcome
  campaignBudgetSnapshot?: CampaignBudgetState
  campaignStateSnapshot?: CampaignCoordinatorState
  logisticsStateSnapshot?: HomeostaticLogisticsState
  lastLogisticsDecision?: LogisticsDecision
  observedLogisticsChannelIds?: string[]
  logisticsDegradedReason?: string
  recoveryCapabilityDegradedReason?: string
  epistemicSupervisorMetrics?: {
    campaignRequestsUsed: number
    campaignCostUsed: number
    activeHypothesesCount: number
    verifiedProofsCount: number
    layerBFalsifiedCount: number
  }
  campaignContinuationState?: CampaignContinuationSnapshot
  trace: AtomicAgentStepTrace[]
}

export interface ContinuationStagedExternalHypothesis {
  opaqueHypothesisId: string
  originalExternalId?: string
  incidentId: string
  requestId: string
  blockedGoalId: string
  blockedGoalInstanceId?: string
  timelineId?: string
  targetPredicate?: SemanticPredicate
  expectedActionSignature?: string
  stagedAtStep: number
  stagedMutationSeq?: number
  timelineEpoch: number
  beforeEvidenceRef: string
  status: 'unverified' | 'verified' | 'revoked' | 'falsified'
  certifiedProofId?: string
  auxiliaryVerification?: {
    predicate: SemanticPredicate
    dispatchReceiptRef: string
    afterEvidenceRef: string
    verifiedAtStep: number
    timelineEpoch: number
  }
  verifiedExecutionEvidence?: {
    requestId: string
    incidentId: string
    blockedGoalId: string
    blockedGoalInstanceId?: string
    timelineId: string
    timelineEpoch: number
    verifiedAtStep: number
    dispatchReceiptRefs: string[]
    beforeEvidenceRefs: string[]
    afterEvidenceRefs: string[]
    matchedSignals: ObservableSignal[]
    canonicalProgressRef?: string
    recoveryEventId?: string
    verifiedMilestoneId?: string
    frozenCertifiableArtifacts?: Array<{
      knowledgeKind: CertifiedKnowledgeKind
      stableKey: string
      contentVersion: number
      contentSemanticDigest: string
      writeSeq: number
    }>
  }
}

export interface CampaignContinuationSnapshot {
  resumable: boolean
  reason: 'session_step_slice_reached'
  remainingCampaignActions: number
  campaignState: CampaignCoordinatorState
  logisticsState?: HomeostaticLogisticsState
  memoryLedger: GenericMemoryLedgerState
  placeMemory: GenericVisualPlaceMemory
  stateGraph: UnifiedStateGraph
  entityTable: GenericEntityTableState
  objectiveTree: ObjectiveTreeState
  skillRegistry: SkillRegistryState
  timelineMemory: TimelineMemoryState
  metaBranchMemory: MetaBranchMemoryState
  checkpoints?: SessionCheckpointRecord[]
  checkpointsSaved?: number
  restoresUsed?: number
  assistedByRestore?: boolean
  timelineSnapshotsBySlotId?: Record<string, TimelineCheckpointSnapshot>
  opaqueNamespace?: string
  nextOpaqueHandleSeq?: { incident: number, request: number, hypothesis: number }
  issuedKernelOpaqueHandles?: {
    incident: string[]
    request: string[]
    hypothesis: string[]
  }
  allocatedRequestHandles?: string[]
  opaqueHandleByExternalKey?: Record<string, string>
  kernelRequestRegistry?: ImmutableKernelRequestRecord[]
  worldlineMutationSeq?: number
  knowledgeWriteSeq?: number
  stagedExternalHypotheses?: ContinuationStagedExternalHypothesis[]
  activeExternalHypothesisIds?: string[]
  revokedHypothesisIds?: string[]
  verificationProofs?: Record<string, KnowledgeVerificationProof>
  historicalVerificationProofs?: Record<string, KnowledgeVerificationProof>
  sessionVerificationProofs?: Record<string, KnowledgeVerificationProof>
  unverifiedHypothesisIds?: string[]
  knownExternalHypothesisIds?: string[]
  revokedProofIds?: string[]
  revokedTimelineEpochs?: number[]
  trustedDispatchReceiptRefs?: string[]
  trustedObservationEvidenceRefs?: string[]
  trustedRequestIds?: string[]
  resolvedObjectiveIds?: string[]
  verifiedPreemptorGoalIds?: string[]
  verifiedPreemptorInstanceIds?: string[]
  registeredLocalProvenanceIds?: string[]
  timelineId?: string
  domainId?: string
  campaignStepOffset?: number
  lastExternalResearchStep?: number
  epistemicContinuation?: {
    campaignRequestsUsed: number
    campaignCostMicros: number
    cooldownByObstacleKey?: Record<string, number>
    sandboxToOpaqueHypId?: Record<string, string>
    localProbeGoalInstances?: Record<string, string>
  }
  goalScopedStallCounters?: Record<string, {
    consecutiveNoChange: number
    consecutiveNonProgress: number
    contradictedSteps: number
  }>
  openImpasseIncident?: {
    goalId: string
    goalInstanceId: string
    timelineEpoch: number
    incidentId: string
    openedAtStep: number
    permitIssued?: boolean
    permitExpiresAtStep?: number
  }
  activeImpassePermit?: {
    blockedGoalId: string
    blockedGoalInstanceId?: string
    incidentId: string
    timelineEpoch: number
    issuedAtStep: number
    expiresAtStep: number
  }
  reflectionSnapshot?: {
    timelineEpoch: number
    quarantinedMemories: QuarantinedMemory[]
    coolingRules: ActionCoolingRule[]
    heartbeat: HeartbeatTrackerState
    fastPressure?: number
    slowPressure?: number
    lastReflectionStep?: number
    reflectionsUsed?: number
  }
  executionClocks?: {
    plannerCalls: number
    plannerFallbacks: number
    lastPlannerStep?: number
    criticCalls: number
    proactiveCriticCalls: number
    curatorState: CuratorRuntimeState
    canonicalProgress: CanonicalProgressState
  }
}

export type GenericToolAgentSessionResult = AtomicAgentSessionResult
