import type {
  ImmutableKernelRequestRecord,
  KnowledgeProvenance,
  KnowledgeVerificationProof,
} from '../campaign/campaign-contracts'
import type {
  ArbitrationCandidateProposal,
  CampaignCoordinatorState,
} from '../campaign/campaign-coordinator'
import type { SessionKernelProofAuthority } from '../campaign/proof-seal'
import type {
  ConsequenceCommitPolicy,
  ConsequenceLexicon,
} from '../contracts/consequence-policy'
import type {
  AgentDiagnosticAssessment,
  AgentDiagnosticTrigger,
} from '../contracts/diagnostics'
import type {
  GameKnowledgePack,
  RunPolicy,
} from '../contracts/knowledge-pack'
import type { PerceptionProviderTrace } from '../contracts/observation-v2'
import type {
  AtomicRefReboundReceipt,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiAction,
  AtomicUiElement,
  GameValidationProfile,
  GoalMode,
  OfflineEvaluatedState,
} from '../contracts/surface'
import type {
  AgentModelIdentity,
  AtomicAgentArmConfig,
  AtomicAgentArmId,
  AtomicAgentMemoryNote,
  AtomicAgentStepTrace,
  AtomicDecisionPayload,
  AtomicProposal,
  AtomicRawLlmAttempt,
  AtomicRawTurnRecord,
  AtomicReceipt,
  AtomicTierMemory,
  CompletionCriticAdapter,
  CompletionCriticConfigSummary,
  CompletionFrameInput,
  CompletionSource,
  ContinuationStagedExternalHypothesis,
  NarrativeEvidenceEntry,
} from '../contracts/trace'
import type { RuntimeTuning } from '../contracts/tuning'
import type { DeliberationMode } from '../deliberation/tactical-deliberation'
import type { CanonicalProgressState } from '../diagnostics/canonical-progress'
import type {
  AgentProgressObservation,
  DomainDiagnosticDetector,
} from '../diagnostics/progress-diagnostics'
import type { MetaRecoveryTrainingEvent } from '../diagnostics/reflection/reflection-contracts'
import type { ReflectionSupervisorState } from '../diagnostics/reflection/reflection-supervisor'
import type {
  EpistemicSupervisor,
  TrustedObservedEvidenceRecord,
} from '../epistemic/epistemic-supervisor'
import type {
  HomeostaticLogisticsState,
  LogisticsDecision,
} from '../logistics/logistics-contracts'
import type {
  CrossEpisodeMemoryMode,
  CrossEpisodePositiveTransition,
  CrossEpisodePriorCandidate,
  CrossEpisodePriorLedger,
} from '../memory/cross-episode-priors'
import type { GenericEntityTableState } from '../memory/entity-table'
import type {
  CuratorExecutionReceipt,
  CuratorRuntimeState,
} from '../memory/memory-curator'
import type {
  GenericMemoryLedgerState,
  MemoryWriteSanitizeContext,
} from '../memory/memory-ledger-tool'
import type {
  MetaBranchMemoryState,
  TimelineCheckpointSnapshot,
  TimelineMemoryState,
} from '../memory/memory-scopes'
import type { UnifiedStateGraph } from '../memory/state-graph'
import type {
  GenericVisualPlaceMemory,
  VisualPlaceLocationResult,
} from '../memory/visual-place-memory'
import type {
  ObjectiveNode,
  ObjectiveTreeState,
} from '../objectives/objective-tree'
import type { PlannerExecutionReceipt } from '../objectives/planner-stage'
import type {
  SemanticPredicate,
  SemanticPredicateContext,
} from '../objectives/predicates'
import type { PerceptionSessionCache } from '../perception/pipeline'
import type { AgentModelAdapterRegistry } from '../registry/model-registry'
import type {
  AgentToolAdapterRegistration,
  AgentToolAdapterRegistry,
  AgentToolDispatchReceipt,
  AgentToolVerificationReceipt,
} from '../registry/tool-contract'
import type {
  DomainTieredOrchestratorState,
  DomainTierRoutingDecision,
  GenericDecisionComplexitySignals,
  TieredDomainAdapter,
} from '../routing/tiered-domain-orchestrator'
import type {
  RegisteredSkillEntry,
  SkillRegistryState,
} from '../skills/skill-runner'
import type { SessionCheckpointRecord } from '../tools/surface-tools'
import type { LogisticsResourceObserver } from './m13-runtime-bridge'
import type { TacticalTempoMode } from './tempo-pacing'

import {
  computeCanonicalFactSemanticDigest,
  computeCanonicalMacroSemanticDigest,
  computeCanonicalRuleSemanticDigest,
  computeCanonicalSkillSemanticDigest,
  isValidKnowledgeVerificationProof,
  recordCampaignBudgetExpenditure,
} from '../campaign/campaign-contracts'
import {
  arbitrateCampaignObjectives,
  computeVerifiedDirectedRemainingDistance,
} from '../campaign/campaign-coordinator'
import {
  computeCanonicalInteractionTombstoneIdentity,
  computeCanonicalLeadTombstoneIdentity,
  computeCanonicalPredicateEffectId,
  computePrerequisiteStateVersion,
  createMilestoneTombstone,
  normalizeSemanticSubjectSlug,
  upsertMilestoneTombstone,
} from '../campaign/milestone-tombstone'
import { advanceProgressRatchet } from '../campaign/progress-ratchet'
import {
  EPISTEMIC_PERMIT_ACQUIRED_SYMBOL,
  KERNEL_MINTED_OPAQUE_METADATA_SYMBOL,
} from '../campaign/proof-seal'
import {
  classifyCampaignTerminalTransition,
  surfaceRetainsLiveGameplayControls,
} from '../campaign/terminal-classifier'
import {
  checkActionConsequenceViolation,
  findScopedSoleActionButton,
  getEnabledActionButtons,
  isSafeFallbackDomElement,
  normalizeSingletonLabel,
} from '../contracts/consequence-policy'
import {
  resolveEffectiveSessionGoal,
  retrieveRelevantKnowledgeRules,
} from '../contracts/knowledge-pack'
import {
  actionMatchesForbiddenPattern,
  evaluateOfflineGameState,
  findForbiddenPatternMatch,
  resolveActionTargets,
} from '../contracts/surface'
import {
  isPromptModeV3OrNewer,
  isPromptModeV31OrNewer,
  isPromptModeV32OrNewer,
} from '../contracts/tuning'
import {
  buildAtomicGameAgentPrompt,
  selectHeuristicAtomicAction,
} from '../deliberation/prompt-composer'
import {
  buildAtomicApproachSignatures,
  describeAtomicActionTarget,
  normalizeAtomicActionTo1000,
  parseAtomicAgentResponse,
  stripObservationForRawTrace,
} from '../deliberation/response-parser'
import {
  hasPriorStepNarrativeHistory,
  hasRecentNarrativeSearchExecution,
  resolveDeliberationMode,
  shouldTriggerEvidenceCrossCheck,
} from '../deliberation/tactical-deliberation'
import {
  DEFAULT_CANVAS_KEYBOARD_EXPLORATION_KEYS,
  evaluateAndRecordCanonicalProgress,
  formatCanonicalProgressAdvisory,
  getExhaustedActionsForObservation,
  isPureCanvasSurfaceObservation,
} from '../diagnostics/canonical-progress'
import { detectGenericModalPanelState } from '../diagnostics/modal-state'
import {
  createStateGraphCycleDetector,
  domToggleOscillationDetector,
  pixelKeyOscillationDetector,
} from '../diagnostics/oscillation-detectors'
import {
  advanceDiagnosticRecovery,
  computeDomSceneScopeKey,
  createDeterministicDiagnosticAssessment,
  describeSemanticContextScope,
  detectAgentDiagnosticTrigger,
  diagnosticRecoveryMadeProgress,
  evaluateDiagnosticDecisionAudit,
  formatCausalResolutionRule,
  isDirectionalMovementDiagnosis,
  isOutsideDiagnosisSurfaceScope,
} from '../diagnostics/progress-diagnostics'
import {
  computeSemanticSubgoalMilestoneKey,
  isCertifiedStrongSubgoalCompletion,
} from '../diagnostics/reflection/heartbeat'
import {
  arbitrateProposalWithSupervisor,
  consumeReflectionMailboxAtStage2,
  getReadableLedgerForSupervisor,
  recordStepAndMaybeScheduleReflection,
} from '../diagnostics/reflection/reflection-supervisor'
import { buildSemanticObservationSketch } from '../diagnostics/reflection/temporal-evidence'
import {
  createTrustedObservedEvidenceFromSurface,
  isBlankCaptureObservation,
} from '../epistemic/epistemic-supervisor'
import {
  deriveStructuralPriorActionFromStep,
  queryCrossEpisodePriorsForPrompt,
  resolveRuntimePriorSceneSignature,
} from '../memory/cross-episode-priors'
import {
  formatEntityTableDigest,
  ingestMemoryNoteIntoEntityTable,
  normalizeEntityKey,
  upsertEntityRecord,
} from '../memory/entity-table'
import {
  detectCuratorTrigger,
  extractObservationNarrativeLines,
  formatTimelineNarrativeInSlot,
  runMemoryCuratorAtBoundary,
} from '../memory/memory-curator'
import {
  buildActiveMemoryKeywords,
  foldSceneFactsOnTransition,
  queryMemoryDigest,
  recordMacroOutcome,
  recordMemoryAction,
  sanitizeMemoryNoteForObservation,
  upsertLearnedRule,
} from '../memory/memory-ledger-tool'
import {
  appendNarrativeLinesToTimeline,
  formatMetaBranchMemoryInSlot,
  parseSpeakerAndDialogue,
  syncTimelineMemoryFromSession,
} from '../memory/memory-scopes'
import {
  buildCanonicalStateGraphActionSignature,
  collectStateGraphActionBindingsMap,
  normalizeCanonicalGraphActionBindingKey,
  recordStateGraphActionBinding,
  recordStateGraphScene,
  recordStateGraphTransition,
} from '../memory/state-graph'
import {
  formatPassiveVisualPlaceTopology,
  formatVisualPlaceAffordances,
  isDirectionalNavigationKey,
  locateVisualPlace,
  observationHasDialogueOverlay,
  recordVisualPlace,
  recordVisualPlaceActionOutcome,
  recordVisualPlaceTransition,
} from '../memory/visual-place-memory'
import {
  canResolveLeadWithCertifiedSubgoal,
  computeCanonicalLeadTaskSemanticKey,
  formatLeadLedgerInSlot,
  synthesizeAutonomousObjectiveIfNeeded,
  wakeupBlockedLeadsFromEntities,
} from '../objectives/autonomous-goals'
import {
  advanceObjectiveTreeOnStep,
  createLeaseHydratedObjectiveNode,
  ensureHydratedObjectiveTreeInstances,
  formatObjectiveTreeInSlot,
  getActiveSubgoal,
  isMaintenanceObjectiveNode,
  resolveCanonicalObjectiveSpecScopeKey,
  resumeSuspendedSubgoal,
  suspendActiveSubgoal,
} from '../objectives/objective-tree'
import { runDebouncedPlannerStage } from '../objectives/planner-stage'
import { evaluateSemanticPredicate } from '../objectives/predicates'
import { formatRecoveryOverlayInSlot } from '../objectives/recovery-overlay'
import { runPerceptionPipeline } from '../perception/pipeline'
import { computeUnifiedSceneKey } from '../perception/scene-key'
import { verifyToolTransactionWithMutationGuard } from '../registry/tool-contract'
import {
  recordDomainTierStep,
  selectDomainExecutionTier,
} from '../routing/tiered-domain-orchestrator'
import {
  findEligibleAutoSkill,
  recordSkillOutcome,
} from '../skills/skill-runner'
import {
  DISALLOWED_DYNAMIC_TOOL_CAPABILITIES,
  KERNEL_TRUSTED_OBSERVATION_SYMBOL,
  resolveImplicitSoleTextboxAction,
} from '../tools/surface-tools'
import {
  appendNarrativeEvidence,
  formatCompletionRejectionScratchpad,
  isObservationFrameStable,
  selectBudgetedNarrativeEvidence,
  verifyStepCompletion,
} from '../verification/completion-verifier'
import {
  buildAuthoritativeObservationSnapshot,
  buildEpistemicAdvisoryPromptBlock,
  deriveEpistemicSandboxHypothesisProposals,
  deriveLogisticsArbitrationProposals,
  enforcePreCommitHomeostaticSurvivalGuard,
  formatEpistemicSandboxPromptBlock,
  formatHomeostaticLogisticsPromptBlock,
  isHomeostaticOrTerminalBypassBlocked,
  isLogisticsDecisionPreempting,
  mapAtomicActionToEpistemicProbeDispatch,
  processPostActionLogisticsStep,
  syncAndEvaluateRuntimeLogistics,
} from './m13-runtime-bridge'
import {
  isTempoToggleControlElement,
  resolveObservationTacticalTempo,
} from './tempo-pacing'

export interface StagedExternalHypothesisRecord {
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
  verifiedExecutionEvidence?: ContinuationStagedExternalHypothesis['verifiedExecutionEvidence']
}

export interface PendingMicroStepFailureRecord {
  lossDetected: boolean
  defeatRespawnDetected: boolean
  unknownTerminalDetected?: boolean
  microObservation: AtomicSurfaceObservation
  microSceneKey?: string
  microSpatialKey?: string
}

export interface PendingSkillOutcomeBufferEntry {
  skillId: string
  res: {
    dispatched: boolean
    stopReason: string
    terminationSatisfied: boolean
    unexpectedEffects?: string[]
    afterObservation: AtomicSurfaceObservation
  }
}

export interface AtomicSessionObs {
  observation: AtomicSurfaceObservation
  signals: GenericDecisionComplexitySignals
  soleActionButton?: AtomicUiElement
  matchedSkill?: RegisteredSkillEntry
}

export interface AtomicSessionRuntimeContext {
  sessionId: string
  timelineId: string
  arm: AtomicAgentArmId
  maxSteps: number
  config: AtomicAgentArmConfig
  profile: GameValidationProfile
  driver: AtomicSurfaceDriver
  criticAdapter?: CompletionCriticAdapter
  tuning: RuntimeTuning
  tuningHash: string
  runPolicy: RunPolicy
  goalMode: GoalMode
  knowledgePack?: GameKnowledgePack
  effectiveGoal: string
  usedKnowledgeRuleIdsSet: Set<string>
  kernelCommit?: string
  modelIdentity?: AgentModelIdentity
  criticConfig?: CompletionCriticConfigSummary
  consequenceLexicon: ConsequenceLexicon
  consequencePolicy?: ConsequenceCommitPolicy
  modelRegistry: AgentModelAdapterRegistry
  toolRegistry: AgentToolAdapterRegistry
  observeTool: AgentToolAdapterRegistration
  domainAdapter: TieredDomainAdapter<
    AtomicSessionObs,
    AtomicDecisionPayload,
    AtomicProposal,
    AtomicReceipt,
    AtomicTierMemory
  >
  domainDetectors?: readonly DomainDiagnosticDetector[]
  enableModelGoalCompletion?: boolean
  customEvaluator?: (observation: AtomicSurfaceObservation) => OfflineEvaluatedState
  wantRawTrace: boolean
  onStepCompleted?: (trace: AtomicAgentStepTrace) => Promise<void> | void
  onRawTurn?: (turn: AtomicRawTurnRecord) => Promise<void> | void
  onRecoveryEvent?: (event: MetaRecoveryTrainingEvent) => Promise<void> | void
  awaitReflectorInFlight?: boolean
  reflectionState: ReflectionSupervisorState
  lastCertifiedBeatCount: number
  campaignEnabled: boolean
  campaignState: CampaignCoordinatorState
  logisticsEnabled: boolean
  logisticsState: HomeostaticLogisticsState
  lastLogisticsDecision?: LogisticsDecision
  observedLogisticsChannelIds: Set<string>
  logisticsStateBeforeCommit?: HomeostaticLogisticsState
  logisticsResourceObserver?: LogisticsResourceObserver
  epistemicSupervisor?: EpistemicSupervisor
  hasEpistemicSearchAdapter?: boolean
  hasEpistemicMentorAdapter?: boolean
  activeEpistemicAbortControllers: Map<string, AbortController>
  epistemicStepObservedRecords: Record<string, TrustedObservedEvidenceRecord>
  epistemicBeforeObsId?: string
  epistemicSandboxToOpaqueHypId: Map<string, string>
  epistemicOpaqueToSandboxHypId: Map<string, string>
  epistemicCooldownByObstacleKey: Map<string, number>
  epistemicLocalProbeGoalInstances: Map<string, string>
  campaignPreemptionEvaluator?: (info: {
    observation: AtomicSurfaceObservation
    entityTable: GenericEntityTableState
    currentSceneKey?: string
    stepIndex: number
    campaignState: CampaignCoordinatorState
  }) => ArbitrationCandidateProposal[]
  campaignDefeatRespawnDetector?: (info: {
    beforeObservation: AtomicSurfaceObservation
    afterObservation: AtomicSurfaceObservation
    beforeSceneKey?: string
    afterSceneKey?: string
    evalAfter: OfflineEvaluatedState
    campaignState: CampaignCoordinatorState
  }) => boolean
  pendingCampaignRecoveryFailureEvidence: boolean
  persistentDomainId: string
  activeExternalHypothesisIds: Set<string>
  unverifiedHypothesisIds: Set<string>
  revokedHypothesisIds: Set<string>
  knownExternalHypothesisIds: Set<string>
  verificationProofs: Record<string, KnowledgeVerificationProof>
  historicalVerificationProofs: Record<string, KnowledgeVerificationProof>
  sessionVerificationProofs: Record<string, KnowledgeVerificationProof>
  revokedProofIds: Set<string>
  revokedTimelineEpochs: Set<number>
  opaqueNamespace: string
  registeredIncidentIds: Set<string>
  registeredRequestIds: Set<string>
  allocatedRequestHandles: Set<string>
  issuedKernelHypothesisHandles: Set<string>
  opaqueHandleByExternalKey: Map<string, string>
  nextOpaqueHandleSeq: { incident: number, request: number, hypothesis: number }
  kernelRequestRegistry: Map<string, ImmutableKernelRequestRecord>
  worldlineMutationSeq: number
  knowledgeWriteSeq: number
  leadObservedEffectByLeadId: Map<string, string>
  stagedExternalHypotheses: Map<string, StagedExternalHypothesisRecord>
  trustedDispatchReceiptRefs: Set<string>
  trustedObservationEvidenceRefs: Set<string>
  resolvedObjectiveIds: Set<string>
  verifiedPreemptorGoalIds: Set<string>
  verifiedPreemptorInstanceIds: Set<string>
  registeredLocalProvenanceIds: Set<string>
  campaignStepOffset: number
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
  goalScopedStallCounters: Map<string, {
    consecutiveNoChange: number
    consecutiveNonProgress: number
    contradictedSteps: number
  }>
  activeDiagnosisScopedObjectiveId?: string
  activeDiagnosisScopedObjectiveInstanceId?: string
  lastImpasseMeasuredObjectiveId?: string
  lastImpasseMeasuredObjectiveInstanceId?: string
  currentStepLockedMaintenance?: boolean
  proofAuthority: SessionKernelProofAuthority
  pendingSkillOutcomes: PendingSkillOutcomeBufferEntry[]
  pendingMicroStepFailure?: PendingMicroStepFailureRecord
  lastMicroStepObservation?: AtomicSurfaceObservation
  lastExternalResearchStep?: number
  resolveAuthoritativeOpenIncidentId?: () => string | undefined
  syncOpenImpasseAtStepEnd?: () => void
  certifyEligibleSessionExternalKnowledge?: () => void
  allocateOpaqueHandle: (kind: 'incident' | 'request' | 'hypothesis', rawExternalId: string, instanceScopeKey?: string) => string
  evaluateEpistemicExecutionGate: (capability: string, stepNo: number, rawInput?: Record<string, unknown>) => { allowed: boolean, skippedReason?: string }
  tryAcquireEpistemicDispatchPermit: (capability: string, stepNo: number, rawInput?: Record<string, unknown>) => {
    allowed: boolean
    skippedReason?: string
    releaseIfSkipped?: () => void
  }
  entityTableBeforeStep?: GenericEntityTableState

  memoryLedger: GenericMemoryLedgerState
  placeMemory: GenericVisualPlaceMemory
  stateGraph: UnifiedStateGraph
  entityTable: GenericEntityTableState
  objectiveTree: ObjectiveTreeState
  skillRegistry: SkillRegistryState
  timelineMemory: TimelineMemoryState
  timelineSnapshotsBySlotId: Map<string, TimelineCheckpointSnapshot>
  metaBranchMemory: MetaBranchMemoryState
  crossEpisodeMemoryMode: CrossEpisodeMemoryMode
  crossEpisodePriors?: CrossEpisodePriorLedger
  episodePriorCandidates: CrossEpisodePriorCandidate[]
  episodePositiveTransitions: CrossEpisodePositiveTransition[]
  affordanceConfirmCounts: Map<string, number>
  consecutiveTempoToggleSteps: number
  persistentRuleCandidates: Array<{ ruleId: string, title?: string, summary: string, provenance?: KnowledgeProvenance }>
  curatorState: CuratorRuntimeState
  prevCuratorSceneKey?: string
  prevStage2SpatialKey?: string
  prevCuratorHadDialog?: boolean
  checkpoints: SessionCheckpointRecord[]
  checkpointsSaved: number
  restoresUsed: number
  assistedByRestore: boolean
  plannerCalls: number
  plannerFallbacks: number
  lastPlannerStep?: number
  currentSceneKey?: string
  tieredState: DomainTieredOrchestratorState<AtomicProposal, AtomicReceipt, AtomicTierMemory>
  verifiedSingletonLabels: Set<string>
  trace: AtomicAgentStepTrace[]
  canonicalProgress: CanonicalProgressState
  diagnosticHistory: AgentProgressObservation[]
  diagnosticTriggers: string[]
  activeDiagnosis?: AgentDiagnosticAssessment
  verificationStepsOnDiagnosis: number
  lastStepParseFailed: boolean
  lastStepAgentVerifiedProgress: boolean
  pendingUnexpectedEffects: string[]
  pendingScratchpadNotes: string[]
  activeSanitizeContext?: MemoryWriteSanitizeContext
  consecutiveNoChange: number
  lastActionCategory?: string
  lastCommittedActionSummary?: string

  totalLlmCalls: number
  totalDynamicToolCalls: number
  thinkingCalls: number
  parseFailures: number
  auditRejections: number
  illegalActionLoops: number
  stateDesyncs: number
  closedReceipts: number
  finalOutcome: 'win' | 'loss' | 'draw' | 'completed' | 'completed_provisional' | 'max_steps' | 'capture_blank_unsupported'
  abortReason?: string
  maxConsecutiveBlankFrames: number
  consecutiveBlankCaptureSteps: number
  lastBlankCaptureStep?: number
  totalRealUiChanges: number
  completionSource?: CompletionSource
  criticCalls: number
  proactiveCriticCalls: number
  criticTotalLatencyMs: number
  criticEstimatedCostUsd: number
  initialFrame?: CompletionFrameInput
  initialSceneKey?: string
  consecutiveStableFrames: number
  pendingPostTransitionCheck: boolean
  proactiveCheckedScenes: Set<string>
  prevStepHadBottomDialogText: boolean
  lastDialogCloseCheckedNarrativeLen: number
  lastSpatialMilestoneCheckedNarrativeLen: number
  narrativeLog: NarrativeEvidenceEntry[]
  lastScore?: number
  lastOpponentScore?: number
  lastSurfaceMode?: AtomicSurfaceObservation['surfaceMode']
  lastPixelDiffRatio?: number
  lastPlaceRecordedObsId?: string
  currentPlaceResult?: VisualPlaceLocationResult
  lastAfterObs?: AtomicSurfaceObservation
  previousFrameScreenshotBase64?: string
  previousFrameWasDark: boolean
  prevHadRichBoard: boolean
  prevDialogSignature?: string
  pendingRawTurn?: AtomicRawTurnRecord
  perceptionCache: PerceptionSessionCache
  prevPerceivedObservation?: AtomicSurfaceObservation
  latestPerceivedObservation?: AtomicSurfaceObservation
}

export interface PerceivedStepBundle {
  stepStartedAt: number
  observation: AtomicSurfaceObservation
  isPixelObs: boolean
  inspectMutated: boolean
  beforeScreenshotPath?: string
  preRestoreBeforeScreenshotPath?: string
  hasRecordedPreRestoreBeforeShot?: boolean
  beforePlaceId?: string
  beforeSpatialKey?: string
  currentStableScope?: string
  dynamicToolsThisStep: string[]
  perceptionTrace?: PerceptionProviderTrace[]
}

export interface EvaluatedStepBundle {
  evalState: OfflineEvaluatedState
  terminatedEarly: boolean
  activeKeywords: string[]
  workingMemoryDigestBefore: string
  inSlotAppendices?: string
  knowledgePackBlock?: string
  usedKnowledgeRuleIds?: string[]
  plannerReceipt?: PlannerExecutionReceipt
  curatorReceipt?: CuratorExecutionReceipt
  synthesizedObjectiveId?: string
  synthesisTier?: 'preemption_override' | 'resumed_bookmark' | 'P0_unlocked_backtrack' | 'P1_actionable_lead' | 'P2_topology_frontier'
  awakenedLeadIds?: string[]
  openDiagnosisBefore?: AgentDiagnosticAssessment
}

export interface RoutedStepBundle {
  enabledAll: AtomicUiElement[]
  enabledActionButtons: AtomicUiElement[]
  soleActionButton?: AtomicUiElement
  matchedSkill?: RegisteredSkillEntry
  dialogSig?: string
  pixelWaitOnDark: boolean
  obsBundle: AtomicSessionObs
  routing: DomainTierRoutingDecision<AtomicProposal>
  effectiveTier: AtomicAgentStepTrace['executedTier']
  deliberationMode: DeliberationMode
  tacticalTempoMode?: TacticalTempoMode
  tacticalTempoAdvisory?: string
}

export interface DecidedStepBundle {
  chosenPayload: AtomicDecisionPayload
  chosenRationale: string
  chosenGoalStatus: AtomicProposal['goalStatus']
  chosenThought: string
  stepLlmCalls: number
  stepExternalRequests: number
  stepAuditRejections: number
  stepMemoryNotes: AtomicAgentMemoryNote[]
  parsedOk: boolean
  scratchpad: string[]
  stepLlmAttempts: AtomicRawLlmAttempt[]
  recentActionsBefore: GenericMemoryLedgerState['recentActions']
  registeredMacrosBefore: Array<{ macroId: string, name: string, description: string, stepCount: number }>
  deliberationMode: DeliberationMode
  tacticalTempoMode?: TacticalTempoMode
  decisionOrigin?: 'model' | 'heuristic_fallback' | 'state_local_nudge' | 'reflection_override' | 'skill' | 'short_circuit'
}

export interface CommittedStepBundle {
  dispatched: boolean
  commitTransactionId?: string
  attemptedCommitTransactionId?: string
  receiptClosed: boolean
  commitVerificationStatus?: string
  commitUnexpectedEffects: string[]
  refRebound?: AtomicRefReboundReceipt
  afterObs: AtomicSurfaceObservation
  acceptedMemoryNotes: AtomicAgentMemoryNote[]
  entityTableBeforeCommit: GenericEntityTableState
  maintenanceLockedBeforeCommit: boolean
  activeObjectiveBeforeCommit?: ObjectiveNode
  activePreemptionInstanceIdBeforeCommit?: string
  survivalGuardReason?: string
}

export function buildMemorySanitizeContext(params: {
  observation: AtomicSurfaceObservation
  placeMemory: GenericVisualPlaceMemory
  currentStableScope?: string
}): MemoryWriteSanitizeContext {
  const knownPlaces = new Map<string, string>()
  for (const anchor of params.placeMemory.anchors)
    knownPlaces.set(anchor.placeId.toLowerCase(), anchor.label ?? '')
  const currentSurfaceHashes = new Set<string>()
  if (params.observation.surfaceHash)
    currentSurfaceHashes.add(params.observation.surfaceHash.toLowerCase())
  if (params.currentStableScope)
    currentSurfaceHashes.add(params.currentStableScope.toLowerCase())
  return {
    elements: params.observation.elements,
    knownPlaces,
    currentSurfaceHashes,
    semanticSceneLabel: describeSemanticContextScope(params.observation),
  }
}

function buildReadToolDedupKey(capability: string, input: Record<string, unknown>): string {
  const rawRegion = input.region
  let normalizedInput: Record<string, unknown> = input
  if (Array.isArray(rawRegion) && rawRegion.length === 4 && rawRegion.every(v => typeof v === 'number' && Number.isFinite(v))) {
    normalizedInput = {
      ...input,
      region: rawRegion.map(v => Number(v.toFixed(2))),
    }
  }
  const sortedKeys = Object.keys(normalizedInput).sort()
  const canonical: Record<string, unknown> = {}
  for (const key of sortedKeys)
    canonical[key] = normalizedInput[key]
  return `${capability}:${JSON.stringify(canonical)}`
}

const SHA256_K = new Uint32Array([
  0x428A2F98,
  0x71374491,
  0xB5C0FBCF,
  0xE9B5DBA5,
  0x3956C25B,
  0x59F111F1,
  0x923F82A4,
  0xAB1C5ED5,
  0xD807AA98,
  0x12835B01,
  0x243185BE,
  0x550C7DC3,
  0x72BE5D74,
  0x80DEB1FE,
  0x9BDC06A7,
  0xC19BF174,
  0xE49B69C1,
  0xEFBE4786,
  0x0FC19DC6,
  0x240CA1CC,
  0x2DE92C6F,
  0x4A7484AA,
  0x5CB0A9DC,
  0x76F988DA,
  0x983E5152,
  0xA831C66D,
  0xB00327C8,
  0xBF597FC7,
  0xC6E00BF3,
  0xD5A79147,
  0x06CA6351,
  0x14292967,
  0x27B70A85,
  0x2E1B2138,
  0x4D2C6DFC,
  0x53380D13,
  0x650A7354,
  0x766A0ABB,
  0x81C2C92E,
  0x92722C85,
  0xA2BFE8A1,
  0xA81A664B,
  0xC24B8B70,
  0xC76C51A3,
  0xD192E819,
  0xD6990624,
  0xF40E3585,
  0x106AA070,
  0x19A4C116,
  0x1E376C08,
  0x2748774C,
  0x34B0BCB5,
  0x391C0CB3,
  0x4ED8AA4A,
  0x5B9CCA4F,
  0x682E6FF3,
  0x748F82EE,
  0x78A5636F,
  0x84C87814,
  0x8CC70208,
  0x90BEFFFA,
  0xA4506CEB,
  0xBEF9A3F7,
  0xC67178F2,
])

function sha256HexUtf8(text: string): string {
  const bytes = new TextEncoder().encode(text)
  const bitLenHi = Math.floor((bytes.length * 8) / 0x100000000)
  const bitLenLo = (bytes.length * 8) >>> 0
  const paddedLen = (((bytes.length + 9 + 63) >> 6) << 6)
  const buf = new Uint8Array(paddedLen)
  buf.set(bytes)
  buf[bytes.length] = 0x80
  const view = new DataView(buf.buffer)
  view.setUint32(paddedLen - 8, bitLenHi, false)
  view.setUint32(paddedLen - 4, bitLenLo, false)

  let h0 = 0x6A09E667
  let h1 = 0xBB67AE85
  let h2 = 0x3C6EF372
  let h3 = 0xA54FF53A
  let h4 = 0x510E527F
  let h5 = 0x9B05688C
  let h6 = 0x1F83D9AB
  let h7 = 0x5BE0CD19
  const w = new Uint32Array(64)

  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++)
      w[i] = view.getUint32(offset + i * 4, false)
    for (let i = 16; i < 64; i++) {
      const x15 = w[i - 15]!
      const x2 = w[i - 2]!
      const s0 = ((x15 >>> 7) | (x15 << 25)) ^ ((x15 >>> 18) | (x15 << 14)) ^ (x15 >>> 3)
      const s1 = ((x2 >>> 17) | (x2 << 15)) ^ ((x2 >>> 19) | (x2 << 13)) ^ (x2 >>> 10)
      w[i] = (w[i - 16]! + s0 + w[i - 7]! + s1) >>> 0
    }
    let a = h0
    let b = h1
    let c = h2
    let d = h3
    let e = h4
    let f = h5
    let g = h6
    let h = h7
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7))
      const ch = (e & f) ^ ((~e) & g)
      const temp1 = (h + S1 + ch + SHA256_K[i]! + w[i]!) >>> 0
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10))
      const maj = (a & b) ^ (a & c) ^ (b & c)
      const temp2 = (S0 + maj) >>> 0
      h = g
      g = f
      f = e
      e = (d + temp1) >>> 0
      d = c
      c = b
      b = a
      a = (temp1 + temp2) >>> 0
    }
    h0 = (h0 + a) >>> 0
    h1 = (h1 + b) >>> 0
    h2 = (h2 + c) >>> 0
    h3 = (h3 + d) >>> 0
    h4 = (h4 + e) >>> 0
    h5 = (h5 + f) >>> 0
    h6 = (h6 + g) >>> 0
    h7 = (h7 + h) >>> 0
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map(v => (v >>> 0).toString(16).padStart(8, '0'))
    .join('')
}

function buildAttemptContextTraceFields(params: {
  prompt: { system: string, user: string, imagesBase64?: string[] }
  enableThinking: boolean
  zoomImagesCount: number
  scratchpadLineCount: number
}): Pick<AtomicRawLlmAttempt, 'attachedImageCount' | 'zoomImagesAttached' | 'scratchpadLineCount' | 'promptSha256'> {
  const images = params.prompt.imagesBase64 ?? []
  const imageSha256s = images.map(img => sha256HexUtf8(img))
  const promptSha256 = sha256HexUtf8(JSON.stringify({
    enableThinking: params.enableThinking,
    system: params.prompt.system,
    user: params.prompt.user,
    imageSha256s,
  }))
  return {
    attachedImageCount: images.length,
    zoomImagesAttached: params.zoomImagesCount,
    scratchpadLineCount: params.scratchpadLineCount,
    promptSha256,
  }
}

const KERNEL_OPAQUE_HANDLE_ID_RE = /^[\w.:-]{1,64}$/
const MAX_QUARANTINED_HYPOTHESIS_IDS = 3
const ALLOWED_OPAQUE_HANDLE_STATUSES = new Set([
  'hypothesis_available',
  'hypotheses_staged',
  'no_actionable_hypothesis',
  'skipped',
  'observed',
  'confirmed',
  'contradicted',
  'failed',
])
const ALLOWED_OPAQUE_SKIPPED_REASONS = new Set([
  'cooldown_active',
  'budget_exhausted',
  'policy_disabled',
  'missing_permit',
  'capture_blank_circuit_open',
  'ungrounded_query',
  'provider_unavailable',
  'timeout',
  'duplicate_impasse',
  'validation_failed',
  'unknown',
])

function hasExternalSideEffectDeclaration(sideEffects?: readonly string[]): boolean {
  if (!sideEffects || sideEffects.length === 0)
    return false
  return sideEffects.some(
    s => s === 'network.external' || s === 'external.knowledge' || s.startsWith('epistemic.'),
  )
}

function sanitizeOpaqueKernelId(raw: unknown): string | undefined {
  if (typeof raw !== 'string')
    return undefined
  const trimmed = raw.trim()
  return KERNEL_OPAQUE_HANDLE_ID_RE.test(trimmed) ? trimmed : undefined
}

export interface DynamicToolQuarantineObserver {
  registeredIncidentIds?: ReadonlySet<string>
  registeredHypothesisIds?: ReadonlySet<string>
  registeredRequestIds?: ReadonlySet<string>
  allocatedRequestHandles?: ReadonlySet<string>
  activeTimelineId?: string
  resolveOpenIncidentId?: () => string | undefined
  allocateOpaqueHandle?: (kind: 'incident' | 'request' | 'hypothesis', rawExternalId: string, instanceScopeKey?: string) => string
  evaluateEpistemicExecutionGate?: (capability: string, stepNo: number, rawInput?: Record<string, unknown>) => { allowed: boolean, skippedReason?: string }
  tryAcquireEpistemicDispatchPermit?: (capability: string, stepNo: number, rawInput?: Record<string, unknown>) => {
    allowed: boolean
    skippedReason?: string
    releaseIfSkipped?: () => void
  }
  onExternalResearchDispatched?: (stepNo: number) => void
  onExternalToolInvoked?: (info: {
    capability: string
    incidentId: string
    requestId?: string
    status: string
    hypothesisIds: string[]
    rawHypothesisAliases: Array<{ opaqueId: string, rawExternalId: string }>
  }) => void
}

/**
 * Enforces `M13-1 F5` + `M13-1-R3 P1-09` strict scratchpad quarantine on external epistemic tools
 * (`epistemic.*`, `quarantinedExternalPayload: true`, or any tool manifest declaring `network.external`
 * / `external.knowledge` side effects): remaps any non-kernel external IDs (`incidentId`, `requestId`,
 * `hypothesisIds`) to kernel-minted opaque handles (`opaque-inc-N`, `opaque-req-N`, `opaque-hyp-N`),
 * enforces `activeTimelineId` ownership, and restricts prefix + `status` / `skippedReason` to closed enums.
 */
export function sanitizeDynamicToolOutputForScratchpad(params: {
  capability: string
  verifyStatus: string
  rawData?: unknown
  fallbackText?: string
  transactionId?: string
  manifestSideEffects?: readonly string[]
  observer?: DynamicToolQuarantineObserver
}): string {
  const dataObj = (params.rawData && typeof params.rawData === 'object' && !Array.isArray(params.rawData))
    ? params.rawData as Record<string, unknown>
    : undefined
  const isQuarantined = params.capability.startsWith('epistemic.')
    || dataObj?.quarantinedExternalPayload === true
    || hasExternalSideEffectDeclaration(params.manifestSideEffects)

  if (isQuarantined) {
    const isKernelMintedMetadata = Boolean(
      dataObj && (dataObj as unknown as Record<symbol, unknown>)[KERNEL_MINTED_OPAQUE_METADATA_SYMBOL] === true,
    )
    const safePrefixStatus = ALLOWED_OPAQUE_HANDLE_STATUSES.has(params.verifyStatus)
      ? params.verifyStatus
      : 'observed'

    const rawIncidentId = sanitizeOpaqueKernelId(dataObj?.incidentId)
    const kernelOpenIncidentId = params.observer?.resolveOpenIncidentId?.()
    let incidentValid: string
    if (
      isKernelMintedMetadata
      && rawIncidentId
      && /^opaque-inc-(?:[a-z0-9]{4,12}-)?\d+$/.test(rawIncidentId)
      && (!params.observer?.registeredIncidentIds || params.observer.registeredIncidentIds.has(rawIncidentId))
    ) {
      incidentValid = rawIncidentId
    }
    else if (kernelOpenIncidentId) {
      incidentValid = kernelOpenIncidentId
    }
    else if (params.observer?.allocateOpaqueHandle) {
      incidentValid = params.observer.allocateOpaqueHandle(
        'incident',
        rawIncidentId ?? sanitizeOpaqueKernelId(params.transactionId) ?? 'inc-quarantined',
      )
    }
    else if (
      rawIncidentId
      && /^opaque-inc-(?:[a-z0-9]{4,12}-)?\d+$/.test(rawIncidentId)
      && (!params.observer?.registeredIncidentIds || params.observer.registeredIncidentIds.has(rawIncidentId))
    ) {
      incidentValid = rawIncidentId
    }
    else {
      incidentValid = 'opaque-inc-0'
    }

    const rawRequestId = sanitizeOpaqueKernelId(dataObj?.requestId)
    const isKnownAllocatedRequest = (id: string) => Boolean(
      params.observer?.registeredRequestIds?.has(id)
      || params.observer?.allocatedRequestHandles?.has(id),
    )
    const hasRequestRegistry = Boolean(params.observer?.registeredRequestIds || params.observer?.allocatedRequestHandles)
    let requestId: string | undefined
    if (
      isKernelMintedMetadata
      && rawRequestId
      && /^opaque-req-(?:[a-z0-9]{4,12}-)?\d+$/.test(rawRequestId)
      && (!hasRequestRegistry || isKnownAllocatedRequest(rawRequestId))
    ) {
      requestId = rawRequestId
    }
    else if ((rawRequestId || params.transactionId) && params.observer?.allocateOpaqueHandle) {
      requestId = params.observer.allocateOpaqueHandle(
        'request',
        rawRequestId ?? sanitizeOpaqueKernelId(params.transactionId) ?? 'req-quarantined',
      )
    }
    else if (rawRequestId) {
      if (
        /^opaque-req-(?:[a-z0-9]{4,12}-)?\d+$/.test(rawRequestId)
        && (!hasRequestRegistry || isKnownAllocatedRequest(rawRequestId))
      ) {
        requestId = rawRequestId
      }
      else if (!hasRequestRegistry) {
        requestId = 'opaque-req-0'
      }
    }

    const rawTimelineId = sanitizeOpaqueKernelId(dataObj?.timelineId)
    const timelineId = params.observer?.activeTimelineId
      ? (rawTimelineId ? params.observer.activeTimelineId : undefined)
      : (rawTimelineId && /^opaque-tl-[\w-]+$/.test(rawTimelineId) ? rawTimelineId : undefined)

    const rawHypArray = Array.isArray(dataObj?.hypothesisIds)
      ? dataObj.hypothesisIds
      : (Array.isArray(dataObj?.hypotheses)
          ? (dataObj.hypotheses as Array<{ hypothesisId?: unknown }>).map(h => h?.hypothesisId)
          : [])
    const hypothesisIds: string[] = []
    const rawHypothesisAliases: Array<{ opaqueId: string, rawExternalId: string }> = []
    for (const item of rawHypArray) {
      if (hypothesisIds.length >= MAX_QUARANTINED_HYPOTHESIS_IDS)
        break
      const cleanId = sanitizeOpaqueKernelId(item)
      if (!cleanId)
        continue
      let resolvedHypId: string | undefined
      if (
        isKernelMintedMetadata
        && /^opaque-hyp-(?:[a-z0-9]{4,12}-)?\d+$/.test(cleanId)
        && (!params.observer?.registeredHypothesisIds || params.observer.registeredHypothesisIds.has(cleanId))
      ) {
        resolvedHypId = cleanId
      }
      else if (params.observer?.allocateOpaqueHandle) {
        resolvedHypId = params.observer.allocateOpaqueHandle(
          'hypothesis',
          cleanId,
          `${requestId ?? params.transactionId ?? 'tx'}:${incidentValid}:#${hypothesisIds.length}`,
        )
      }
      else if (params.observer?.registeredHypothesisIds) {
        if (params.observer.registeredHypothesisIds.has(cleanId))
          resolvedHypId = cleanId
      }
      else {
        resolvedHypId = /^opaque-hyp-(?:[a-z0-9]{4,12}-)?\d+$/.test(cleanId) ? cleanId : `opaque-hyp-${hypothesisIds.length + 1}`
      }
      if (resolvedHypId && !hypothesisIds.includes(resolvedHypId)) {
        hypothesisIds.push(resolvedHypId)
        rawHypothesisAliases.push({ opaqueId: resolvedHypId, rawExternalId: cleanId })
      }
    }

    const candidateStatus = typeof dataObj?.status === 'string' ? dataObj.status.trim() : ''
    const handleStatus = ALLOWED_OPAQUE_HANDLE_STATUSES.has(candidateStatus)
      ? candidateStatus
      : safePrefixStatus
    const timelineEpoch = typeof dataObj?.timelineEpoch === 'number'
      && Number.isInteger(dataObj.timelineEpoch)
      && dataObj.timelineEpoch >= 0
      ? dataObj.timelineEpoch
      : undefined
    const candidateReason = typeof dataObj?.skippedReason === 'string' ? dataObj.skippedReason.trim() : ''
    const skippedReason = candidateReason
      ? (ALLOWED_OPAQUE_SKIPPED_REASONS.has(candidateReason) ? candidateReason : 'validation_failed')
      : undefined

    params.observer?.onExternalToolInvoked?.({
      capability: params.capability,
      incidentId: incidentValid,
      ...(requestId ? { requestId } : {}),
      status: handleStatus,
      hypothesisIds,
      rawHypothesisAliases,
    })

    return `${safePrefixStatus}: ${JSON.stringify({
      capability: params.capability,
      quarantined: true,
      ...(requestId ? { requestId } : {}),
      incidentId: incidentValid,
      ...(timelineId ? { timelineId } : {}),
      ...(timelineEpoch !== undefined ? { timelineEpoch } : {}),
      status: handleStatus,
      hypothesisIds,
      ...(skippedReason ? { skippedReason } : {}),
    })}`
  }

  return params.fallbackText ?? `${params.verifyStatus}: ${params.capability}`
}

export async function invokeDynamicAtomicTool(
  toolRegistry: AgentToolAdapterRegistry,
  capability: string,
  input: Record<string, unknown>,
  txId: string,
  currentObs: AtomicSurfaceObservation,
  turnZoomImages?: string[],
  trustedStepIndex?: number,
  quarantineObserver?: DynamicToolQuarantineObserver,
): Promise<string> {
  if (DISALLOWED_DYNAMIC_TOOL_CAPABILITIES.has(capability))
    return `blocked: commit_tool_disallowed_in_tool_call (${capability})`

  const inspectEntry = toolRegistry.resolveInspectCapability(capability)[0]
  if (inspectEntry?.implementation.inspect) {
    const isExternalInspect = capability.startsWith('epistemic.') || hasExternalSideEffectDeclaration(inspectEntry.manifest.sideEffects)
    let releaseReservedInspectPermit: (() => void) | undefined
    if (isExternalInspect) {
      const gate: { allowed: boolean, skippedReason?: string, releaseIfSkipped?: () => void }
        = quarantineObserver?.tryAcquireEpistemicDispatchPermit
          ? quarantineObserver.tryAcquireEpistemicDispatchPermit(capability, trustedStepIndex ?? 1, input)
          : (quarantineObserver?.evaluateEpistemicExecutionGate
              ? quarantineObserver.evaluateEpistemicExecutionGate(capability, trustedStepIndex ?? 1, input)
              : { allowed: true })
      if (!gate.allowed) {
        return sanitizeDynamicToolOutputForScratchpad({
          capability,
          verifyStatus: 'observed',
          rawData: {
            quarantinedExternalPayload: true,
            status: 'skipped',
            skippedReason: gate.skippedReason ?? 'missing_permit',
            hypothesisIds: [],
          },
          transactionId: txId,
          manifestSideEffects: inspectEntry.manifest.sideEffects,
          observer: quarantineObserver,
        })
      }
      releaseReservedInspectPermit = gate.releaseIfSkipped
      if (!quarantineObserver?.tryAcquireEpistemicDispatchPermit)
        quarantineObserver?.onExternalResearchDispatched?.(trustedStepIndex ?? 1)
    }
    const prepared = inspectEntry.implementation.prepare({
      transactionId: txId,
      capability,
      input,
      evidenceRefs: [txId],
    })
    const res = await inspectEntry.implementation.inspect({
      requestId: txId,
      capability,
      input,
      evidenceRefs: [txId],
    })
    if (
      releaseReservedInspectPermit
      && res.data
      && typeof res.data === 'object'
      && (res.data as { status?: unknown }).status === 'skipped'
    ) {
      releaseReservedInspectPermit()
    }
    const dispatch = {
      transactionId: txId,
      toolId: inspectEntry.manifest.componentId,
      status: 'dispatched' as const,
      dispatchedAt: new Date().toISOString(),
      deliveredActions: [capability],
      evidenceRefs: res.evidenceRefs,
    }
    const verify: AgentToolVerificationReceipt = verifyToolTransactionWithMutationGuard({
      prepared,
      dispatch,
      verification: inspectEntry.implementation.verify({
        prepared,
        dispatch,
        observation: res.data,
        evidenceRefs: res.evidenceRefs,
      }),
    })
    if (capability === 'ui.screenshot') {
      const data = res.data as { path?: string, base64?: string, region?: [number, number, number, number] }
      if (data.region && data.base64 && turnZoomImages) {
        turnZoomImages.push(data.base64)
      }
      else {
        if (data.base64)
          currentObs.screenshotBase64 = data.base64
        if (data.path)
          currentObs.screenshotPath = data.path
      }
      return JSON.stringify({
        status: verify.status,
        screenshotCaptured: Boolean(data.path || data.base64),
        path: data.path,
        region: data.region,
      })
    }
    let unquarantinedText: string
    if (
      res.data
      && typeof res.data === 'object'
      && 'formattedSummary' in res.data
      && typeof (res.data as { formattedSummary?: unknown }).formattedSummary === 'string'
    ) {
      unquarantinedText = `${verify.status}: ${((res.data as { formattedSummary: string }).formattedSummary).slice(0, 2400)}`
    }
    else {
      const maxOutChars = capability === 'ui.inspect_zone' || capability === 'memory.search_narrative'
        ? 2400
        : 600
      unquarantinedText = `${verify.status}: ${typeof res.data === 'string' ? res.data.slice(0, maxOutChars) : JSON.stringify(res.data).slice(0, maxOutChars)}`
    }
    return sanitizeDynamicToolOutputForScratchpad({
      capability,
      verifyStatus: verify.status,
      rawData: res.data,
      fallbackText: unquarantinedText,
      transactionId: txId,
      manifestSideEffects: inspectEntry.manifest.sideEffects,
      observer: quarantineObserver,
    })
  }

  const execEntry = toolRegistry.resolveCapability(capability)[0]
  if (!execEntry)
    return `Tool "${capability}" is not registered.`
  if (capability !== 'session.restore' && execEntry.manifest.sideEffects?.includes('surface.input'))
    return `blocked: commit_tool_disallowed_in_tool_call (${capability})`

  // `M13-1-R5 P1-NEW-02`: ALL external executor tools (ZERO `componentId` exemptions!) pass through
  // ONE atomic pre-reservation gate before `execute()` — skipped requests never dispatch and never charge quota!
  const isExternalExec = capability.startsWith('epistemic.') || hasExternalSideEffectDeclaration(execEntry.manifest.sideEffects)
  let releaseReservedExecPermit: (() => void) | undefined
  if (isExternalExec) {
    const gate: { allowed: boolean, skippedReason?: string, releaseIfSkipped?: () => void }
      = quarantineObserver?.tryAcquireEpistemicDispatchPermit
        ? quarantineObserver.tryAcquireEpistemicDispatchPermit(capability, trustedStepIndex ?? 1, input)
        : (quarantineObserver?.evaluateEpistemicExecutionGate
            ? quarantineObserver.evaluateEpistemicExecutionGate(capability, trustedStepIndex ?? 1, input)
            : { allowed: true })
    if (!gate.allowed) {
      return sanitizeDynamicToolOutputForScratchpad({
        capability,
        verifyStatus: 'observed',
        rawData: {
          quarantinedExternalPayload: true,
          status: 'skipped',
          skippedReason: gate.skippedReason ?? 'missing_permit',
          hypothesisIds: [],
        },
        transactionId: txId,
        manifestSideEffects: execEntry.manifest.sideEffects,
        observer: quarantineObserver,
      })
    }
    releaseReservedExecPermit = gate.releaseIfSkipped
    if (!quarantineObserver?.tryAcquireEpistemicDispatchPermit)
      quarantineObserver?.onExternalResearchDispatched?.(trustedStepIndex ?? 1)
  }

  const trustedInput = (trustedStepIndex !== undefined && (capability === 'memory.write' || capability === 'memory.record_rule'))
    ? { ...input, stepIndex: trustedStepIndex }
    : input
  const prepared = execEntry.implementation.prepare({
    transactionId: txId,
    capability,
    input: trustedInput,
    evidenceRefs: [txId],
  })
  if (isExternalExec && quarantineObserver?.tryAcquireEpistemicDispatchPermit) {
    ;(prepared as unknown as Record<symbol, unknown>)[EPISTEMIC_PERMIT_ACQUIRED_SYMBOL] = true
  }
  const dispatch = await execEntry.implementation.execute(prepared)
  const rawExecMetadata = (dispatch as { metadata?: unknown }).metadata
  if (
    releaseReservedExecPermit
    && rawExecMetadata
    && typeof rawExecMetadata === 'object'
    && (rawExecMetadata as { status?: unknown }).status === 'skipped'
  ) {
    releaseReservedExecPermit()
  }
  const verify = verifyToolTransactionWithMutationGuard({
    prepared,
    dispatch,
    verification: execEntry.implementation.verify({
      prepared,
      dispatch,
      observation: undefined,
      evidenceRefs: dispatch.evidenceRefs,
    }),
  })
  return sanitizeDynamicToolOutputForScratchpad({
    capability,
    verifyStatus: verify.status,
    rawData: (dispatch as { metadata?: unknown }).metadata,
    fallbackText: `${verify.status}: ${dispatch.deliveredActions.join(', ') || dispatch.message || capability}`,
    transactionId: txId,
    manifestSideEffects: execEntry.manifest.sideEffects,
    observer: quarantineObserver,
  })
}

/**
 * Extracts ONLY active dialogue / choice-list options (`M13-1-R3 P1-07`) — NEVER generic
 * non-dialog HUD, shop, or navigation buttons — so visiting an unrelated room/shop cannot
 * lift a `MilestoneTombstone` via `novel_dialogue_option`.
 */
function extractCurrentOptionSignatures(observation: AtomicSurfaceObservation): string[] {
  return observation.elements
    .filter(el =>
      !el.disabled
      && !el.inNavigation
      && el.tag !== 'canvas'
      && (
        el.inDialog === true
        || el.zone === 'choices'
        || el.role === 'option'
        || el.role === 'menuitem'
        || el.role === 'radio'
      ),
    )
    .map(el => el.name.trim())
    .filter(Boolean)
    .slice(0, 24)
}

/**
 * Groups observed active dialogue options strictly by their observed subject entity ID (`M13-1-R5 P1-07`)
 * from element metadata (`entityId`, `containerId`, `landmark`) or a single unambiguous active dialogue speaker.
 * Unattributed options are NOT assigned to any entity bucket, preventing unrelated options in the same room
 * from lifting an entity-scoped NPC tombstone!
 */
export function extractObservedDialogueEnumeration(observation: AtomicSurfaceObservation): {
  optionsBySubject: Record<string, string[]>
  enumeratedSubjects: Set<string>
} {
  const buckets: Record<string, string[]> = {}
  const enumeratedSubjects = new Set<string>()
  const markEnumeratedSubject = (rawSubject: string) => {
    const rawKey = rawSubject.trim().toLowerCase()
    const slugKey = normalizeSemanticSubjectSlug(rawSubject)
    if (rawKey)
      enumeratedSubjects.add(rawKey)
    if (slugKey)
      enumeratedSubjects.add(slugKey)
  }

  const semanticSpeakerRaw = observation.layerV2?.semantic?.['dialogue:speakerEntityId']
    ?? observation.layerV2?.semantic?.['dialogue:subjectEntityId']
  let inferredSingleSpeaker: string | undefined
    = typeof semanticSpeakerRaw === 'string' && semanticSpeakerRaw.trim()
      ? semanticSpeakerRaw.trim()
      : undefined
  if (!inferredSingleSpeaker && observation.hasActiveDialog) {
    const detectedSpeakers = new Set<string>()
    for (const block of observation.visibleTextBlocks) {
      const reg = block.region.trim().toLowerCase()
      if (reg !== 'dialog' && reg !== 'dialogue' && reg !== 'bottom_dialog' && reg !== 'modal')
        continue
      const parsed = parseSpeakerAndDialogue(block.text)
      if (parsed.speaker?.trim())
        detectedSpeakers.add(parsed.speaker.trim())
    }
    for (const ocr of observation.layerV2?.ocrBlocks ?? []) {
      if (ocr.zone !== 'bottom_dialog')
        continue
      const parsed = parseSpeakerAndDialogue(ocr.text)
      if (parsed.speaker?.trim())
        detectedSpeakers.add(parsed.speaker.trim())
    }
    if (detectedSpeakers.size === 1)
      inferredSingleSpeaker = [...detectedSpeakers][0]
  }

  // `M13-1-R8/FINAL P1-07`: Only set `baselineOptionsKnown: true` for an empty option set when actual dialogue/option-channel
  // enumeration occurred (`dialogueOptionsEnumerated === true` OR at least one interactive non-disabled, non-navigation,
  // non-canvas element lives inside `inDialog`/`choices`) — never from disabled/nav/canvas controls alone!
  const hasObservedDialogueOptionChannel = Boolean(
    observation.layerV2?.semantic?.dialogueOptionsEnumerated === true
    || observation.elements.some(
      el => !el.disabled && !el.inNavigation && el.tag !== 'canvas' && (el.inDialog === true || el.zone === 'choices'),
    ),
  )
  if (inferredSingleSpeaker && observation.hasActiveDialog && hasObservedDialogueOptionChannel) {
    markEnumeratedSubject(inferredSingleSpeaker)
    const rawKey = inferredSingleSpeaker.trim().toLowerCase()
    const slugKey = normalizeSemanticSubjectSlug(inferredSingleSpeaker)
    for (const key of new Set([rawKey, slugKey].filter(Boolean))) {
      if (!buckets[key])
        buckets[key] = []
    }
  }

  const addOptionForSubject = (rawSubject: string, optLabel: string) => {
    const cleanOpt = optLabel.trim()
    if (!cleanOpt)
      return
    markEnumeratedSubject(rawSubject)
    const rawKey = rawSubject.trim().toLowerCase()
    const slugKey = normalizeSemanticSubjectSlug(rawSubject)
    for (const key of new Set([rawKey, slugKey].filter(Boolean))) {
      const arr = buckets[key] ?? []
      if (!arr.includes(cleanOpt) && arr.length < 24)
        arr.push(cleanOpt)
      buckets[key] = arr
    }
  }

  for (const el of observation.elements) {
    const isDialogueChoice = el.inDialog === true
      || el.zone === 'choices'
      || el.role === 'option'
      || el.role === 'menuitem'
      || el.role === 'radio'
    if (el.disabled || el.inNavigation || el.tag === 'canvas' || !isDialogueChoice)
      continue
    // `M13-1-R7/R8 P1-07`: Require explicit `speakerEntityId` OR verifiable dialogue/choices container membership
    // for ALL dialogue options (out-of-dialogue `menuitem` / `radio` / `option` in non-generic HUD/bag containers are excluded!).
    const explicitPerOptionSpeaker = (el as { speakerEntityId?: string }).speakerEntityId?.trim()
    const isInsideDialogContainer = el.inDialog === true
      || el.zone === 'choices'
      || /^(?:dialog|dialogue|choices|choice[-_]?list|dialog[-_]?options)$/i.test(el.containerId?.trim() ?? '')
      || /^(?:dialog|dialogue|choices)$/i.test(el.landmark?.trim() ?? '')
    const nonGenericContainer = el.containerId?.trim() && !/^(?:dialog|dialogue|modal|choices|menu|panel|root|main|toolbar|header|sidebar|hud)$/i.test(el.containerId.trim())
      ? el.containerId.trim()
      : (el.landmark?.trim() && !/^(?:dialog|dialogue|modal|choices|menu|panel|root|main|toolbar|header|sidebar|hud)$/i.test(el.landmark.trim())
          ? el.landmark.trim()
          : undefined)
    const nonAutoButtonEntityId = el.entityId?.trim()
      && !/^ent[-_]/i.test(el.entityId.trim())
      && !/^(?:opt|option|choice|btn|button|menu|radio)[-_]/i.test(el.entityId.trim())
      ? el.entityId.trim()
      : undefined
    const activeDialogSpeaker = isInsideDialogContainer
      ? inferredSingleSpeaker
      : undefined
    const resolvedSubject = explicitPerOptionSpeaker
      || activeDialogSpeaker
      || (isInsideDialogContainer ? (nonGenericContainer || nonAutoButtonEntityId) : undefined)
    if (resolvedSubject)
      addOptionForSubject(resolvedSubject, el.name)
  }
  return {
    optionsBySubject: buckets,
    enumeratedSubjects,
  }
}

export function extractObservedOptionsBySubject(observation: AtomicSurfaceObservation): Record<string, string[]> {
  return extractObservedDialogueEnumeration(observation).optionsBySubject
}

function extractDomLocationHeadingFingerprint(observation: AtomicSurfaceObservation): string | undefined {
  const headings = observation.visibleTextBlocks
    .filter((b) => {
      const r = b.region.trim().toLowerCase()
      return r === 'h1' || r === 'location' || r === 'room_header' || r === 'scene_title'
    })
    .map(b => b.text.trim().toLowerCase())
    .filter(Boolean)
  return headings.length > 0 ? headings.join('|') : undefined
}

function computeDialogStrippedDomSceneKey(observation: AtomicSurfaceObservation): string {
  return computeDomSceneScopeKey({
    ...observation,
    hasActiveDialog: false,
    elements: observation.elements.filter(el => !el.inDialog),
  })
}

/**
 * Unified canonical spatial identity across micro-steps, Stage 2, and Stage 6 (`M13-1-R7 P1-10 A`):
 * - On pixel surfaces: uses `placeId` exclusively (never raw `layerV2.sceneKey`), returning `undefined` on dark/ambiguous frames;
 * - On DOM/Canvas surfaces: uses explicit non-ephemeral `layerV2.sceneKey`, or `(url + heading)` / dialog-stripped DOM scope key
 *   so in-place dialogue/menu toggles never masquerade as spatial relocation.
 */
export function resolveCanonicalSpatialLocationIdentity(params: {
  observation: AtomicSurfaceObservation
  placeMemory?: GenericVisualPlaceMemory
  knownPlaceId?: string
  knownPlaceAmbiguous?: boolean
  tuning: RuntimeTuning
}): string | undefined {
  const { observation, placeMemory, knownPlaceId, knownPlaceAmbiguous, tuning } = params
  const isDark = Boolean(observation.frameMetrics?.isDarkFrame)
    || (
      observation.frameMetrics?.meanLuminance !== undefined
      && observation.frameMetrics.meanLuminance < tuning.perception.darkFrameLuminance
    )
  if (observation.surfaceMode === 'pixel') {
    if (isDark || knownPlaceAmbiguous)
      return undefined
    if (knownPlaceId)
      return knownPlaceId
    if (observation.frameMetrics && placeMemory) {
      const located = locateVisualPlace(placeMemory, observation.frameMetrics, {
        matchThreshold: tuning.perception.placeMatchThreshold,
        ambiguityMargin: tuning.perception.placeAmbiguityMargin,
        darkFrameLuminance: tuning.perception.darkFrameLuminance,
      })
      if (located.status === 'ambiguous' || located.status === 'transitioning' || located.status === 'unavailable')
        return undefined
      if (located.status === 'matched' && located.placeId)
        return located.placeId
    }
    const rawScene = observation.layerV2?.sceneKey?.trim()
    if (rawScene && rawScene.startsWith('place-'))
      return rawScene
    return undefined
  }

  const explicitScene = observation.layerV2?.sceneKey?.trim()
  if (explicitScene && !explicitScene.startsWith('domscope-') && !explicitScene.startsWith('canvas-choice:'))
    return explicitScene
  return computeDialogStrippedDomSceneKey(observation)
}

/**
 * Strictly domain-agnostic (`I2 = 0`), world-observed safe-anchor verification (`M13-1-R4/R7 P1-10A`):
 * - ZERO scene-text regexes (`SAFE_ANCHOR_TEXT_RE` deleted);
 * - NEVER trusts metadata-less `rec.attrs` or record-level `rec.sceneKey` after an entity moves to another scene;
 * - Verifies per-attribute `worldObservedMeta[attr]` (`origin === 'world_observed'` AND `observedSceneKey === sceneKey`)!
 */
function evaluateWorldObservedSafeAnchorStatus(
  observation: AtomicSurfaceObservation,
  entityTable: GenericEntityTableState,
  sceneKey?: string,
): 'safe' | 'explicitly_unsafe' | 'unknown' {
  if (!sceneKey || observation.frameMetrics?.isDarkFrame)
    return 'unknown'
  const normScene = sceneKey.trim().toLowerCase()
  const SAFE_ANCHOR_ATTR_KEYS = ['issafeanchor', 'safeanchor', 'healingstation', 'respawnanchor', 'sanctuary'] as const
  let sawExplicitFalse = false
  for (const rec of Object.values(entityTable.entities)) {
    const worldBag = rec.worldObservedAttrs
    if (!worldBag)
      continue
    for (const attrKey of SAFE_ANCHOR_ATTR_KEYS) {
      // `M13-1-R8/FINAL P1-10A`: Read ONLY under the canonical normalized key shared atomically by value & meta!
      const val = worldBag[attrKey]
      if (val !== true && val !== false)
        continue
      const meta = rec.worldObservedMeta?.[attrKey]
      if (
        meta
        && meta.origin === 'world_observed'
        && meta.observedSceneKey?.trim().toLowerCase() === normScene
      ) {
        if (val === true)
          return 'safe'
        sawExplicitFalse = true
      }
    }
  }
  return sawExplicitFalse ? 'explicitly_unsafe' : 'unknown'
}

export function hasVerifiedSafeAnchorEvidence(
  observation: AtomicSurfaceObservation,
  entityTable: GenericEntityTableState,
  sceneKey?: string,
): boolean {
  return evaluateWorldObservedSafeAnchorStatus(observation, entityTable, sceneKey) === 'safe'
}

function syncKnownSafeAnchorCacheForScene(
  knownSafeAnchorKeys: string[],
  sceneKey: string | undefined,
  status: 'safe' | 'explicitly_unsafe' | 'unknown',
  allowAddition: boolean,
): string[] {
  if (!sceneKey)
    return knownSafeAnchorKeys
  const normScene = sceneKey.trim().toLowerCase()
  if (status === 'explicitly_unsafe') {
    return knownSafeAnchorKeys.filter(k => k.trim().toLowerCase() !== normScene)
  }
  if (status === 'safe' && allowAddition && !knownSafeAnchorKeys.some(k => k.trim().toLowerCase() === normScene)) {
    const next = [...knownSafeAnchorKeys, sceneKey]
    return next.length > 64 ? next.slice(-64) : next
  }
  return knownSafeAnchorKeys
}

type ResourceProbeField = 'current' | 'upper' | 'lower' | 'capacity'

function projectCampaignResourcesIntoEntityTable(
  entityTable: GenericEntityTableState,
  resources: readonly CampaignCoordinatorState['resources'][number][],
  stepIndex: number,
  observedPhase?: 'before' | 'after',
  freshlyObservedChannelFields?: ReadonlyMap<string, ReadonlySet<ResourceProbeField>>,
): GenericEntityTableState {
  if (resources.length === 0)
    return entityTable
  let next = entityTable
  for (const ch of resources) {
    if (!ch.estimate?.capacity || ch.estimate.capacity <= 0)
      continue
    const normChannelId = ch.channelId.trim().toLowerCase()
    // `M13-1-FINAL P0-01 ②`: Use the exact `normalizeEntityKey` from `entity-table.ts` so hyphenated channel IDs
    // (e.g. `fuel-main` -> `resource_channel_fuel_main`) read back their exact stored `worldObservedMeta`!
    const entityKey = normalizeEntityKey(`resource_channel_${normChannelId}`)
    const existing = next.entities[entityKey]
    const freshFields = freshlyObservedChannelFields?.get(normChannelId)

    // `M13-1-R8 P0-01 ③`: Per-attribute freshness! Only the exact probed field(s) receive the current
    // `(stepIndex, observedPhase)` timestamp; derived attributes (`ratio`, `depleted`, `recovered`) inherit
    // `min(upperMeta.observedAtStep, capacityMeta.observedAtStep)` and ONLY get fresh `(stepIndex, observedPhase)`
    // when BOTH `upper` and `capacity` were freshly observed at that exact step & phase!
    if (!freshlyObservedChannelFields) {
      if (existing?.worldObservedAttrs)
        continue
      const ratio = ch.estimate.upper / ch.estimate.capacity
      next = upsertEntityRecord(next, {
        entityKey,
        kind: 'resource',
        label: `Resource Channel ${ch.channelId}`,
        attributeOrigin: 'world_observed',
        sceneScoped: false,
        attrs: {
          currentValue: ch.estimate.upper,
          lowerValue: ch.estimate.lower,
          capacity: ch.estimate.capacity,
          ratio,
          depleted: ratio <= 0.25,
          recovered: ratio > 0.35,
        },
        stepIndex: 0,
      })
      continue
    }
    if (!freshFields || freshFields.size === 0)
      continue

    const probedUpper = freshFields.has('current') || freshFields.has('upper')
    const probedLower = freshFields.has('current') || freshFields.has('lower')
    const probedCapacity = freshFields.has('capacity')

    const freshAttrs: Record<string, string | number | boolean> = {}
    if (probedUpper)
      freshAttrs.currentValue = ch.estimate.upper
    if (probedLower)
      freshAttrs.lowerValue = ch.estimate.lower
    if (probedCapacity)
      freshAttrs.capacity = ch.estimate.capacity

    if (Object.keys(freshAttrs).length > 0) {
      next = upsertEntityRecord(next, {
        entityKey,
        kind: 'resource',
        label: `Resource Channel ${ch.channelId}`,
        attributeOrigin: 'world_observed',
        sceneScoped: false,
        ...(observedPhase ? { observedPhase } : {}),
        attrs: freshAttrs,
        stepIndex,
      })
    }

    if (probedUpper || probedCapacity) {
      const updatedRec = next.entities[entityKey]
      const upperMeta = updatedRec?.worldObservedMeta?.currentvalue
      const capMeta = updatedRec?.worldObservedMeta?.capacity
      const upperStep = upperMeta?.observedAtStep ?? 0
      const capStep = capMeta?.observedAtStep ?? 0
      const derivedStep = Math.min(upperStep, capStep)
      const bothFreshAtSamePhase = Boolean(
        observedPhase
        && upperMeta?.observedAtStep === stepIndex
        && capMeta?.observedAtStep === stepIndex
        && upperMeta?.observedPhase === observedPhase
        && capMeta?.observedPhase === observedPhase,
      )
      const ratio = ch.estimate.upper / ch.estimate.capacity
      next = upsertEntityRecord(next, {
        entityKey,
        kind: 'resource',
        label: `Resource Channel ${ch.channelId}`,
        attributeOrigin: 'world_observed',
        sceneScoped: false,
        ...(bothFreshAtSamePhase && observedPhase ? { observedPhase } : {}),
        attrs: {
          ratio,
          depleted: ratio <= 0.25,
          recovered: ratio > 0.35,
        },
        stepIndex: derivedStep,
      })
    }
  }
  return next
}

/**
 * Projects strictly world-observed `observation.layerV2?.semantic` probe values
 * (emitted exclusively by the surface driver or perception pipeline — NEVER by model
 * `memoryNotes`, `memory.write`, or `MemoryCurator`) into `ctx.entityTable`
 * (`attributeOrigin: 'world_observed'`) and `ctx.campaignState.resources`.
 *
 * Supported domain-agnostic probe namespaces:
 * - `entity:<entityKey>.<attr>` or `entity:<entityKey>@<sceneKey>.<attr>`
 * - `resource:<channelId>` or `resource:<channelId>.<current|upper|lower|capacity>`
 */
export function ingestObservedSemanticProbesIntoWorldState(
  ctx: AtomicSessionRuntimeContext,
  observation: AtomicSurfaceObservation,
  currentSceneKey: string | undefined,
  stepIndex: number,
  observedPhase?: 'before' | 'after',
  entitySceneKey?: string,
): void {
  const semantic = observation.layerV2?.semantic
  if (!semantic)
    return
  const freshlyObservedChannelFields = new Map<string, Set<ResourceProbeField>>()
  // `M13-1-FINAL P1-06`: Group all `affordance:` probes per `(targetScene, canonActionKey)` in this observation
  // and commit each `(subjectEntityId, effectFingerprint)` pair atomically with `observedPhase`, eliminating
  // `Object.entries()` key-order sensitivity!
  const groupedAffordanceProbes = new Map<string, {
    sceneKey: string
    actionSig: string
    subjectEntityId?: string
    effectFingerprint?: string
  }>()
  const markChannelFieldFresh = (channelId: string, field: ResourceProbeField) => {
    let set = freshlyObservedChannelFields.get(channelId)
    if (!set) {
      set = new Set<ResourceProbeField>()
      freshlyObservedChannelFields.set(channelId, set)
    }
    set.add(field)
  }
  for (const [rawKey, rawVal] of Object.entries(semantic)) {
    const key = rawKey.trim()
    if (!key)
      continue
    const affordanceMatch = key.match(/^affordance:(?:([^:]+)::)?([^.]+)\.(subjectEntityId|effectId)$/i)
    if (affordanceMatch && typeof rawVal === 'string' && rawVal.trim()) {
      const targetScene = (affordanceMatch[1]?.trim() || currentSceneKey || '').trim()
      const actionSig = affordanceMatch[2]!.trim()
      const field = affordanceMatch[3]!.toLowerCase()
      if (targetScene && actionSig) {
        const canonAct = normalizeCanonicalGraphActionBindingKey(actionSig) || actionSig.toLowerCase()
        const groupKey = `${targetScene}::${canonAct}`
        const existingGroup = groupedAffordanceProbes.get(groupKey) ?? { sceneKey: targetScene, actionSig }
        if (field === 'subjectentityid')
          existingGroup.subjectEntityId = rawVal.trim()
        else
          existingGroup.effectFingerprint = rawVal.trim()
        groupedAffordanceProbes.set(groupKey, existingGroup)
      }
      continue
    }
    const resourceMatch = key.match(/^resource:([\w-]+)(?:\.(current|upper|lower|capacity))?$/i)
    if (resourceMatch && typeof rawVal === 'number' && Number.isFinite(rawVal)) {
      const channelId = resourceMatch[1]!.toLowerCase()
      const field = (resourceMatch[2] ?? 'current').toLowerCase() as ResourceProbeField
      const target = ctx.campaignState.resources.find(ch => ch.channelId.trim().toLowerCase() === channelId)
      if (target) {
        const prev = target.estimate ?? { lower: rawVal, upper: rawVal, confidence: 1 }
        if (field === 'capacity') {
          target.estimate = { ...prev, capacity: rawVal }
          markChannelFieldFresh(channelId, 'capacity')
        }
        else if (field === 'lower') {
          target.estimate = { ...prev, lower: rawVal }
          markChannelFieldFresh(channelId, 'lower')
        }
        else if (field === 'upper') {
          target.estimate = { ...prev, upper: rawVal }
          markChannelFieldFresh(channelId, 'upper')
        }
        else {
          target.estimate = { ...prev, lower: rawVal, upper: rawVal }
          markChannelFieldFresh(channelId, 'current')
        }
      }
      continue
    }
    const entityMatch = key.match(/^entity:([^.@]+)(?:@([^.]+))?\.(\w+)$/i)
    if (entityMatch) {
      const entityKey = normalizeEntityKey(entityMatch[1]!)
      const rawExplicitScope = entityMatch[2]?.trim()
      const isExplicitGlobal = rawExplicitScope?.toLowerCase() === 'global'
      const explicitScene = isExplicitGlobal ? undefined : rawExplicitScope
      const attrName = entityMatch[3]!.trim()
      if (!entityKey || !attrName)
        continue
      const existing = ctx.entityTable.entities[entityKey]
      const resolvedScene = isExplicitGlobal
        ? undefined
        : (explicitScene ?? entitySceneKey ?? currentSceneKey ?? existing?.sceneKey)
      ctx.entityTable = upsertEntityRecord(ctx.entityTable, {
        entityKey,
        kind: existing?.kind ?? (isExplicitGlobal ? 'resource' : 'generic'),
        label: existing?.label ?? entityKey,
        ...(resolvedScene ? { sceneKey: resolvedScene } : {}),
        sceneScoped: !isExplicitGlobal,
        ...(observedPhase ? { observedPhase } : {}),
        attributeOrigin: 'world_observed',
        attrs: { [attrName]: rawVal },
        stepIndex,
      })
    }
  }
  for (const grouped of groupedAffordanceProbes.values()) {
    ctx.stateGraph = recordStateGraphActionBinding(ctx.stateGraph, {
      sceneKey: grouped.sceneKey,
      actionSig: grouped.actionSig,
      ...(grouped.subjectEntityId ? { subjectEntityId: grouped.subjectEntityId } : {}),
      ...(grouped.effectFingerprint ? { effectFingerprint: grouped.effectFingerprint } : {}),
      stepIndex,
      ...(observedPhase ? { observedPhase } : {}),
    })
  }
  if (freshlyObservedChannelFields.size > 0 && ctx.campaignState.resources.length > 0) {
    ctx.entityTable = projectCampaignResourcesIntoEntityTable(
      ctx.entityTable,
      ctx.campaignState.resources,
      stepIndex,
      observedPhase,
      freshlyObservedChannelFields,
    )
  }
}

function extractUnlockedCapabilityKeys(entityTable: GenericEntityTableState): Set<string> {
  const out = new Set<string>()
  for (const rec of Object.values(entityTable.entities)) {
    if (rec.attrs.held === false || rec.attrs.unlocked === false || rec.attrs.active === false)
      continue
    if (rec.entityKey.trim())
      out.add(rec.entityKey.trim().toLowerCase())
    if (rec.label.trim())
      out.add(rec.label.trim().toLowerCase())
  }
  return out
}

function deriveRuntimeCampaignPreemptionCandidates(
  ctx: AtomicSessionRuntimeContext,
  observation: AtomicSurfaceObservation,
  currentSceneKey: string | undefined,
  stepIndex: number,
): ArbitrationCandidateProposal[] {
  const proposals: ArbitrationCandidateProposal[] = []

  if (ctx.campaignState.pendingPostDefeatReorg) {
    const goalId = `reorg-post-defeat-e${ctx.campaignState.timelineEpoch}`
    const preemptionInstanceId = `pinst:${goalId}:s${stepIndex}`
    proposals.push({
      layer: 'terminal_recovery',
      goalId,
      preemptionInstanceId,
      title: 'Stabilize and reorganize after defeat relocation',
      reason: 'post_defeat_reorganization',
      objectiveSpec: {
        objectiveId: goalId.slice(0, 48),
        preemptionInstanceId,
        title: 'Stabilize and reorganize after defeat relocation',
        // `M13-1-R6 P1-03`: Use an independently verified world-observed recovery state predicate
        // (`post_defeat_stabilized: false -> true`) instead of weak `scene_changed_from | canonical_progress`
        // so post-defeat reorganization earns a genuine `strongProof` to unlock suspended bookmarks!
        advanceWhen: {
          kind: 'entity_attr_equals',
          entityKey: 'campaign_recovery_state',
          attr: 'post_defeat_stabilized',
          expected: true,
        },
        maxStepsBudget: 12,
        goalRole: 'maintenance',
      },
    })
  }

  for (const rec of Object.values(ctx.entityTable.entities)) {
    const worldBag = rec.worldObservedAttrs ?? (rec.inferredAttrs === undefined ? rec.attrs : undefined)
    if (!worldBag)
      continue
    const getAttr = (k: string) => worldBag[k] ?? worldBag[k.toLowerCase()]
    const exactHpRaw = getAttr('hp')
    const currentValueRaw = getAttr('currentValue')
    const hasExactHp = typeof exactHpRaw === 'number' && Number.isFinite(exactHpRaw)
    const hasCurrentValue = typeof currentValueRaw === 'number' && Number.isFinite(currentValueRaw)
    const hpAttrName = hasExactHp ? 'hp' : 'currentValue'
    const hpVal = hasExactHp ? exactHpRaw : (hasCurrentValue ? currentValueRaw : undefined)
    const hpRatioVal = getAttr('hpRatio')
    const hpRatio = typeof hpRatioVal === 'number' && Number.isFinite(hpRatioVal) ? hpRatioVal : undefined
    const supplyCountAttr = getAttr('supplyCount')
    const supplyCount = typeof supplyCountAttr === 'number' && Number.isFinite(supplyCountAttr) ? supplyCountAttr : undefined
    const requiredForSurvivalAttr = getAttr('requiredForSurvival')
    const needsResupply = (hpRatio !== undefined && hpRatio <= 0.25)
      || (hpVal !== undefined && hpVal <= 0 && requiredForSurvivalAttr === true)
      || (supplyCount !== undefined && supplyCount <= 0 && requiredForSurvivalAttr === true)
    if (!needsResupply)
      continue
    const targetStationRaw = getAttr('resupplyTargetScene')
    const targetStation = typeof targetStationRaw === 'string' && targetStationRaw.trim()
      ? targetStationRaw.trim()
      : undefined
    const goalId = `survival-${rec.entityKey.slice(0, 24)}`.slice(0, 48)
    const preemptionInstanceId = `pinst:${goalId}:e${ctx.campaignState.timelineEpoch}:s${stepIndex}`
    const requireReturn = getAttr('requireReturnToFrontier') === true
    const numericRecoveryPredicate: SemanticPredicate = hpRatio !== undefined && hpRatio <= 0.25
      ? {
          kind: 'entity_attr_increased',
          entityKey: rec.entityKey,
          attr: 'hpRatio',
          baselineValue: hpRatio,
          minDelta: 0.1,
        }
      : (supplyCount !== undefined && supplyCount <= 0
          ? {
              kind: 'entity_attr_increased',
              entityKey: rec.entityKey,
              attr: 'supplyCount',
              baselineValue: supplyCount,
              minDelta: 1,
            }
          : {
              kind: 'entity_attr_increased',
              entityKey: rec.entityKey,
              attr: hpAttrName,
              baselineValue: hpVal ?? 0,
              minDelta: 1,
            })
    proposals.push({
      layer: 'emergency_survival',
      goalId,
      preemptionInstanceId,
      title: `Emergency survival resupply (${rec.label || rec.entityKey})`.slice(0, 175),
      reason: `critical_survival_resource:${rec.entityKey}`,
      ...(requireReturn ? { requireReturnToFrontier: true } : {}),
      objectiveSpec: {
        objectiveId: goalId,
        preemptionInstanceId,
        title: `Emergency survival resupply (${rec.label || rec.entityKey})`.slice(0, 175),
        advanceWhen: numericRecoveryPredicate,
        maxStepsBudget: 16,
        goalRole: 'maintenance',
        ...(targetStation ? { targetSceneKey: targetStation } : {}),
      },
    })
  }

  for (const ch of ctx.campaignState.resources) {
    if (
      ch.role === 'survival'
      && ch.estimate?.capacity
      && ch.estimate.capacity > 0
      && ch.estimate.upper / ch.estimate.capacity <= 0.25
    ) {
      const goalId = `survival-ch-${ch.channelId.slice(0, 24)}`.slice(0, 48)
      const channelEntityKey = normalizeEntityKey(`resource_channel_${ch.channelId}`)
      const minPositiveDelta = Math.max(1e-3, Math.min(1, ch.estimate.capacity * 0.1))
      proposals.push({
        layer: 'emergency_survival',
        goalId,
        title: `Recover depleted survival channel ${ch.channelId}`.slice(0, 175),
        reason: `survival_channel_low:${ch.channelId}`,
        objectiveSpec: {
          objectiveId: goalId,
          title: `Recover depleted survival channel ${ch.channelId}`.slice(0, 175),
          advanceWhen: {
            kind: 'entity_attr_increased',
            entityKey: channelEntityKey,
            attr: 'currentValue',
            baselineValue: ch.estimate.upper,
            minDelta: minPositiveDelta,
          },
          maxStepsBudget: 14,
          goalRole: 'maintenance',
        },
      })
    }
  }

  // Built-in `locked_logistics` derivation (`M13-1-R3 P1-02`): acquires known unheld prerequisite items / unlocks
  for (const rec of Object.values(ctx.entityTable.entities)) {
    const getAttr = (k: string) => rec.attrs[k] ?? rec.attrs[k.toLowerCase()]
    const needsLogistics = getAttr('needsLogisticsUnlock') === true
      || (rec.kind === 'item' && getAttr('held') === false && getAttr('requiredForActiveLead') === true)
    if (!needsLogistics)
      continue
    const targetSceneRaw = getAttr('logisticsTargetScene') ?? rec.sceneKey
    const targetScene = typeof targetSceneRaw === 'string' && targetSceneRaw.trim()
      ? targetSceneRaw.trim()
      : undefined
    const goalId = `logistics-${rec.entityKey.slice(0, 24)}`.slice(0, 48)
    proposals.push({
      layer: 'locked_logistics',
      goalId,
      title: `Acquire logistics prerequisite (${rec.label || rec.entityKey})`.slice(0, 175),
      reason: `locked_logistics_prerequisite:${rec.entityKey}`,
      objectiveSpec: {
        objectiveId: goalId,
        title: `Acquire logistics prerequisite (${rec.label || rec.entityKey})`.slice(0, 175),
        advanceWhen: {
          kind: 'entity_attr_equals',
          entityKey: rec.entityKey,
          attr: getAttr('needsLogisticsUnlock') !== undefined ? 'needsLogisticsUnlock' : 'held',
          expected: getAttr('needsLogisticsUnlock') === undefined,
        },
        maxStepsBudget: 18,
        ...(targetScene ? { targetSceneKey: targetScene } : {}),
      },
    })
  }

  if (ctx.logisticsEnabled) {
    proposals.push(...deriveLogisticsArbitrationProposals({
      decision: ctx.lastLogisticsDecision,
      logisticsState: ctx.logisticsState,
      entityTable: ctx.entityTable,
      campaignState: ctx.campaignState,
      stepIndex,
    }))
  }

  // Built-in `hypothesis_verification` derivation (`M13-1-R5 P0-02 A` & `P1-09`): strictly uses opaque handle title
  // and skips spawning `verify-*` once `staged.auxiliaryVerification` has already verified the hypothesis's own predicate!
  const existingStagedOriginalIds = new Set<string>()
  for (const staged of ctx.stagedExternalHypotheses.values()) {
    if (staged.originalExternalId)
      existingStagedOriginalIds.add(staged.originalExternalId)
    existingStagedOriginalIds.add(staged.opaqueHypothesisId)
    if (
      staged.status !== 'unverified'
      || staged.timelineEpoch !== ctx.reflectionState.timelineEpoch
      || !staged.targetPredicate
      || Boolean(staged.auxiliaryVerification)
    ) {
      continue
    }
    const goalId = `verify-${staged.opaqueHypothesisId}`.slice(0, 48)
    const opaqueSafeTitle = `Verify staged hypothesis ${staged.opaqueHypothesisId}`.slice(0, 175)
    proposals.push({
      layer: 'hypothesis_verification',
      goalId,
      title: opaqueSafeTitle,
      reason: `hypothesis_verification:${staged.opaqueHypothesisId}`,
      objectiveSpec: {
        objectiveId: goalId,
        title: opaqueSafeTitle,
        advanceWhen: structuredClone(staged.targetPredicate),
        maxStepsBudget: 12,
        goalRole: 'maintenance',
      },
    })
  }

  if (ctx.epistemicSupervisor) {
    proposals.push(...deriveEpistemicSandboxHypothesisProposals({
      supervisor: ctx.epistemicSupervisor,
      timelineId: ctx.timelineId,
      timelineEpoch: ctx.reflectionState.timelineEpoch,
      existingStagedOriginalIds,
    }))
  }

  if (ctx.campaignPreemptionEvaluator) {
    proposals.push(...ctx.campaignPreemptionEvaluator({
      observation,
      entityTable: ctx.entityTable,
      currentSceneKey,
      stepIndex,
      campaignState: ctx.campaignState,
    }))
  }

  return proposals
}

function buildKernelRuleProvenance(ctx: AtomicSessionRuntimeContext, stepIndex?: number): KnowledgeProvenance {
  const cStep = stepIndex !== undefined ? ctx.campaignStepOffset + stepIndex : undefined
  const stepTag = cStep !== undefined ? `step:${cStep}` : 'local:diagnostic_resolution'
  ctx.registeredLocalProvenanceIds.add(stepTag)
  const writeSeq = ++ctx.knowledgeWriteSeq
  if (ctx.activeExternalHypothesisIds.size > 0) {
    const rawExtAncs = [...ctx.activeExternalHypothesisIds]
    const overflowed = rawExtAncs.length > 31
    const extAncs = rawExtAncs.slice(0, 31)
    return {
      origin: 'external_hypothesis',
      derivedFrom: [...extAncs, stepTag],
      verificationProofIds: [],
      externalAncestorIds: extAncs,
      writeSeq,
      ...(overflowed ? { ancestorOverflow: true } : {}),
    }
  }
  return {
    origin: 'local_inference',
    derivedFrom: [stepTag],
    verificationProofIds: [],
    writeSeq,
  }
}

function collectObservedLeadEffectFingerprints(ctx: AtomicSessionRuntimeContext): Record<string, string> {
  const out: Record<string, string> = Object.fromEntries(ctx.leadObservedEffectByLeadId.entries())
  for (const lead of Object.values(ctx.timelineMemory.leadLedger.leads)) {
    if (out[lead.leadId])
      continue
    const canonLead = computeCanonicalLeadTombstoneIdentity(lead)
    const matchedTomb = ctx.campaignState.tombstones.find(
      t => t.subjectFingerprint === lead.leadId
        || t.subjectFingerprint === canonLead.subjectFingerprint
        || (t.subjectEntityId && t.subjectEntityId === canonLead.subjectEntityId),
    )
    if (matchedTomb?.effectFingerprint)
      out[lead.leadId] = matchedTomb.effectFingerprint
  }
  return out
}

function syncCampaignAndLeadsWithActiveObjective(params: {
  campaignEnabled: boolean
  campaignState: CampaignCoordinatorState
  objectiveTree: ObjectiveTreeState
  leadLedger: TimelineMemoryState['leadLedger']
  activeLayer?: CampaignCoordinatorState['activeLayer']
  activateLinkedLeads: boolean
  sceneKey?: string
  stepIndex: number
  prereqStateVersion: string
  worldlineMilestoneCount: number
}): {
  campaignState: CampaignCoordinatorState
  leadLedger: TimelineMemoryState['leadLedger']
} {
  const nextCampaign = structuredClone(params.campaignState)
  const activeNode = getActiveSubgoal(params.objectiveTree)
  const nextLeads = structuredClone(params.leadLedger.leads)
  let leadsChanged = false
  for (const [lid, lead] of Object.entries(nextLeads)) {
    if (lead.status === 'active' && lead.objectiveId !== activeNode?.objectiveId) {
      nextLeads[lid] = {
        ...lead,
        status: 'actionable',
        updatedAtStep: params.stepIndex,
      }
      leadsChanged = true
    }
    else if (
      params.activateLinkedLeads
      && activeNode
      && lead.objectiveId === activeNode.objectiveId
      && lead.status === 'actionable'
    ) {
      nextLeads[lid] = {
        ...lead,
        status: 'active',
        updatedAtStep: params.stepIndex,
      }
      leadsChanged = true
    }
  }
  const nextLeadLedger = leadsChanged
    ? { ...params.leadLedger, revision: params.leadLedger.revision + 1, leads: nextLeads }
    : params.leadLedger

  if (params.campaignEnabled) {
    const prevActiveId = nextCampaign.activeGoalId
    if (prevActiveId && (!activeNode || activeNode.objectiveId !== prevActiveId)) {
      const prevGoal = nextCampaign.goals[prevActiveId]
      if (prevGoal && prevGoal.status === 'active') {
        nextCampaign.goals[prevActiveId] = {
          ...prevGoal,
          status: 'invalidated',
        }
      }
    }
    if (activeNode) {
      const gid = activeNode.objectiveId
      const targetFp = (activeNode.targetSceneKey ?? activeNode.title).trim().toLowerCase()
      const scopeKey = activeNode.leaseScopeKey ?? resolveCanonicalObjectiveSpecScopeKey({
        spec: activeNode,
        targetFingerprint: targetFp,
        prereqStateVersion: params.prereqStateVersion,
        worldlineMilestoneCount: params.worldlineMilestoneCount,
      })
      const priorScope = nextCampaign.leaseLedgerByScopeKey[scopeKey]
      const horizon = activeNode.leaseHorizonSteps ?? priorScope?.leaseHorizonSteps ?? activeNode.maxStepsBudget
      const existingGoal = nextCampaign.goals[gid]
      const linkedLeadIds = Object.entries(nextLeadLedger.leads)
        .filter(([, l]) => l.objectiveId === gid)
        .map(([id]) => id)
      nextCampaign.goals[gid] = {
        goalId: gid,
        ...(activeNode.preemptionInstanceId
          ? { preemptionInstanceId: activeNode.preemptionInstanceId }
          : (existingGoal?.preemptionInstanceId ? { preemptionInstanceId: existingGoal.preemptionInstanceId } : {})),
        parentId: existingGoal?.parentId ?? `campaign-root:${nextCampaign.campaignId}`,
        level: existingGoal?.level ?? 'tactical',
        title: activeNode.title,
        status: 'active',
        objectiveSpec: structuredClone(activeNode),
        linkedLeadIds: linkedLeadIds.length > 0 ? linkedLeadIds : (existingGoal?.linkedLeadIds ?? []),
        ...(existingGoal?.originalPriority !== undefined ? { originalPriority: existingGoal.originalPriority } : {}),
        frontierFingerprint: params.sceneKey ?? existingGoal?.frontierFingerprint ?? 'frontier-unknown',
        ...(activeNode.requireReturnToFrontier ?? existingGoal?.requireReturnToFrontier ? { requireReturnToFrontier: true } : {}),
        resumePredicates: structuredClone(activeNode.resumePredicates ?? existingGoal?.resumePredicates ?? []),
        prerequisiteGoalIds: existingGoal?.prerequisiteGoalIds ?? [],
        successSignals: existingGoal?.successSignals ?? [],
        falsificationSignals: existingGoal?.falsificationSignals ?? [],
        evidenceRefs: existingGoal?.evidenceRefs ?? [],
        activeStepsSpent: activeNode.stepsSpent,
        maxActiveStepsBudget: activeNode.maxStepsBudget,
        lastVerifiedProgressStep: existingGoal?.lastVerifiedProgressStep ?? params.stepIndex,
      }
      nextCampaign.activeObjectiveBudgets[gid] = {
        objectiveId: gid,
        baseMaxActiveSteps: nextCampaign.activeObjectiveBudgets[gid]?.baseMaxActiveSteps ?? activeNode.maxStepsBudget,
        effectiveMaxActiveSteps: activeNode.maxStepsBudget,
        activeStepsSpent: activeNode.stepsSpent,
        leaseExtensionsCount: activeNode.leaseExtensionsCount ?? priorScope?.leaseExtensionsCount ?? 0,
      }
      const prevGoalLease = nextCampaign.progressLeases[gid]
      nextCampaign.progressLeases[gid] = {
        objectiveId: gid,
        targetFingerprint: prevGoalLease?.targetFingerprint ?? targetFp,
        leaseScopeKey: scopeKey,
        leaseHorizonSteps: horizon,
        leaseExtensionSteps: prevGoalLease?.leaseExtensionSteps ?? Math.max(8, Math.round(activeNode.maxStepsBudget * 0.75)),
        stepsSinceLastRenewal: activeNode.stepsSinceLastRenewal ?? 0,
        ...(activeNode.bestRemainingDistance !== undefined
          ? { bestRemainingDistance: activeNode.bestRemainingDistance }
          : (prevGoalLease?.bestRemainingDistance !== undefined ? { bestRemainingDistance: prevGoalLease.bestRemainingDistance } : {})),
        verifiedWaypointKeys: [...(prevGoalLease?.verifiedWaypointKeys ?? [])],
        lastRenewedAtStep: prevGoalLease?.lastRenewedAtStep ?? params.stepIndex,
        stalled: Boolean(activeNode.stalled),
      }
      nextCampaign.leaseLedgerByScopeKey[scopeKey] = {
        leaseScopeKey: scopeKey,
        ...(activeNode.bestRemainingDistance !== undefined
          ? { bestRemainingDistance: activeNode.bestRemainingDistance }
          : (priorScope?.bestRemainingDistance !== undefined ? { bestRemainingDistance: priorScope.bestRemainingDistance } : {})),
        cumulativeActiveSteps: activeNode.stepsSpent,
        stepsSinceLastRenewal: activeNode.stepsSinceLastRenewal ?? 0,
        leaseHorizonSteps: horizon,
        leaseExtensionsCount: activeNode.leaseExtensionsCount ?? priorScope?.leaseExtensionsCount ?? 0,
        effectiveMaxActiveSteps: activeNode.maxStepsBudget,
        stalled: Boolean(activeNode.stalled),
      }
      nextCampaign.activeGoalId = gid
      nextCampaign.activeLayer = params.activeLayer ?? nextCampaign.activeLayer ?? 'standard_p0_p1_p2'
    }
    else {
      nextCampaign.activeGoalId = undefined
      nextCampaign.activeLayer = undefined
    }
  }
  return {
    campaignState: nextCampaign,
    leadLedger: nextLeadLedger,
  }
}

/**
 * Stage 1 (Perceive): Executes `ui.observe` with read-only mutation guard,
 * preserves post-action UI diffs across step boundaries, updates visual place
 * anchors, and folds expired `'turn'` / previous-scene `'scene'` facts.
 */
export async function perceiveStage(
  ctx: AtomicSessionRuntimeContext,
  stepIndex: number,
): Promise<PerceivedStepBundle> {
  const stepStartedAt = Date.now()
  const dynamicToolsThisStep: string[] = []
  ctx.pendingSkillOutcomes = []
  ctx.pendingMicroStepFailure = undefined
  ctx.lastMicroStepObservation = undefined
  ctx.entityTableBeforeStep = structuredClone(ctx.entityTable)

  const obsTxId = `${ctx.sessionId}:step-${stepIndex}:observe`
  const obsPrepared = ctx.observeTool.implementation.prepare({
    transactionId: obsTxId,
    capability: 'ui.observe',
    input: { includeScreenshot: ctx.lastSurfaceMode === 'pixel' },
    evidenceRefs: [`step:${stepIndex}`],
  })
  const obsInspect = await ctx.observeTool.implementation.inspect!({
    requestId: obsTxId,
    capability: 'ui.observe',
    input: { includeScreenshot: ctx.lastSurfaceMode === 'pixel' },
    evidenceRefs: [`step:${stepIndex}`],
  })
  const rawObservation = obsInspect.data as AtomicSurfaceObservation
  ctx.lastSurfaceMode = rawObservation.surfaceMode ?? ctx.lastSurfaceMode
  const obsDispatch = {
    transactionId: obsTxId,
    toolId: ctx.observeTool.manifest.componentId,
    status: 'dispatched' as const,
    dispatchedAt: new Date().toISOString(),
    deliveredActions: ['ui.observe'],
    evidenceRefs: rawObservation.evidenceRefs,
  }
  const obsVerify = verifyToolTransactionWithMutationGuard({
    prepared: obsPrepared,
    dispatch: obsDispatch,
    verification: ctx.observeTool.implementation.verify({
      prepared: obsPrepared,
      dispatch: obsDispatch,
      observation: rawObservation,
      evidenceRefs: [`step:${stepIndex}`],
    }),
  })

  const preserveLastAfterDiff = !rawObservation.diffFromPrevious?.changed
    && Boolean(ctx.lastAfterObs)
    && rawObservation.surfaceHash === ctx.lastAfterObs!.surfaceHash
    && Boolean(ctx.lastAfterObs!.diffFromPrevious)
  let observation: AtomicSurfaceObservation = preserveLastAfterDiff
    ? {
        ...rawObservation,
        diffFromPrevious: ctx.lastAfterObs!.diffFromPrevious,
      }
    : rawObservation
  const cStepPerceiveObs = ctx.campaignStepOffset + stepIndex
  ctx.trustedObservationEvidenceRefs.add(`obs:${observation.surfaceHash}:s${cStepPerceiveObs}:before`)
  for (const evRef of observation.evidenceRefs) {
    if (evRef.trim())
      ctx.trustedObservationEvidenceRefs.add(evRef.trim())
  }

  const inspectMutated = obsVerify.stateMutated === true
  if (inspectMutated) {
    ctx.pendingUnexpectedEffects = [...new Set([
      ...ctx.pendingUnexpectedEffects,
      ...(obsVerify.unexpectedEffects.length > 0 ? obsVerify.unexpectedEffects : ['read_only_inspect_mutated_state']),
    ])]
    ctx.stateDesyncs += 1
  }

  if (
    (observation.hasCanvas || (observation.surfaceMode === 'pixel' && !observation.screenshotBase64))
    && observation.elements.filter(el => !el.disabled && el.role !== 'canvas').length <= 2
  ) {
    dynamicToolsThisStep.push('ui.screenshot(auto)')
    await invokeDynamicAtomicTool(
      ctx.toolRegistry,
      'ui.screenshot',
      { label: `step-${String(stepIndex).padStart(3, '0')}-auto` },
      `${ctx.sessionId}:s${stepIndex}:auto-shot`,
      observation,
    )
  }

  if (ctx.wantRawTrace && !observation.screenshotPath && ctx.driver.captureScreenshot) {
    const preShot = await ctx.driver.captureScreenshot(`step-${String(stepIndex).padStart(3, '0')}-before`)
    observation.screenshotPath = preShot.path
  }
  if (ctx.pendingRawTurn) {
    if (!ctx.pendingRawTurn.afterScreenshotPath && observation.screenshotPath)
      ctx.pendingRawTurn.afterScreenshotPath = observation.screenshotPath
    if (ctx.onRawTurn)
      await ctx.onRawTurn(ctx.pendingRawTurn)
    ctx.pendingRawTurn = undefined
  }
  const beforeScreenshotPath = observation.screenshotPath

  if (observation.frameMetrics && observation.observationId !== ctx.lastPlaceRecordedObsId) {
    const recorded = recordVisualPlace(ctx.placeMemory, observation.frameMetrics, stepIndex, undefined, {
      matchThreshold: ctx.tuning.perception.placeMatchThreshold,
      ambiguityMargin: ctx.tuning.perception.placeAmbiguityMargin,
      darkFrameLuminance: ctx.tuning.perception.darkFrameLuminance,
      maxAnchors: ctx.tuning.perception.maxVisualPlaceAnchors,
      maxLandmarks: ctx.tuning.perception.maxVisualPlaceLandmarks,
    })
    ctx.placeMemory = recorded.memory
    ctx.currentPlaceResult = recorded.result
    ctx.lastPlaceRecordedObsId = observation.observationId
  }
  const beforePlaceId = ctx.currentPlaceResult?.placeId
  const isPixelObs = observation.surfaceMode === 'pixel'

  let perceptionTrace: PerceptionProviderTrace[] | undefined
  if (isPromptModeV3OrNewer(ctx.tuning.promptMode)) {
    const perceivedV2 = await runPerceptionPipeline({
      observation,
      previousObservation: ctx.prevPerceivedObservation,
      driver: ctx.driver,
      tuning: ctx.tuning,
      cache: ctx.perceptionCache,
      placeId: beforePlaceId,
    })
    observation = perceivedV2.observation
    perceptionTrace = perceivedV2.trace
    ctx.prevPerceivedObservation = observation
    ctx.latestPerceivedObservation = observation
  }

  const isBeforeDark = Boolean(observation.frameMetrics?.isDarkFrame)
    || (observation.frameMetrics?.meanLuminance !== undefined && observation.frameMetrics.meanLuminance < ctx.tuning.perception.darkFrameLuminance)
  const currentStableScope = isPixelObs
    ? (!isBeforeDark && ctx.currentPlaceResult?.status !== 'ambiguous' ? beforePlaceId : undefined)
    : (isPromptModeV3OrNewer(ctx.tuning.promptMode) ? (observation.layerV2?.sceneKey ?? computeDomSceneScopeKey(observation)) : computeDomSceneScopeKey(observation))
  ctx.currentSceneKey = currentStableScope

  if (isPromptModeV3OrNewer(ctx.tuning.promptMode) && currentStableScope) {
    const filterAutonomousPolicy = isPromptModeV31OrNewer(ctx.tuning.promptMode) || ctx.goalMode === 'autonomous'
    const candidateActions = isPixelObs
      ? (filterAutonomousPolicy && observationHasDialogueOverlay(observation)
          ? []
          : (observation.availableKeys ?? ['up', 'down', 'left', 'right', 'a', 'b'])
              .filter(k => !filterAutonomousPolicy || isDirectionalNavigationKey(k, observation.availableKeys))
              .map(k => buildCanonicalStateGraphActionSignature({ action: { op: 'press_key', key: k } })))
      : observation.elements
          .filter((el) => {
            if (el.disabled || el.inNavigation || el.tag === 'canvas')
              return false
            if (filterAutonomousPolicy) {
              const syntheticAction: AtomicUiAction = (el.role === 'textbox' || el.tag === 'input' || el.tag === 'textarea')
                ? { op: 'type', ref: el.ref, text: '' }
                : { op: 'click', ref: el.ref }
              if (actionMatchesForbiddenPattern(syntheticAction, observation.elements, ctx.profile.safetyPolicy.forbiddenTextPatterns, observation.viewport))
                return false
              if (checkActionConsequenceViolation(syntheticAction, observation.elements, ctx.consequenceLexicon, ctx.consequencePolicy, observation.viewport))
                return false
            }
            return true
          })
          .slice(0, 16)
          .map((el) => {
            const syntheticAction: AtomicUiAction = (el.role === 'textbox' || el.tag === 'input' || el.tag === 'textarea')
              ? { op: 'type', ref: el.ref, text: '' }
              : { op: 'click', ref: el.ref }
            return buildCanonicalStateGraphActionSignature({
              action: syntheticAction,
              elements: observation.elements,
              viewport: observation.viewport,
            })
          })
    ctx.stateGraph = recordStateGraphScene(ctx.stateGraph, {
      sceneKey: currentStableScope,
      label: describeSemanticContextScope(observation),
      candidateActions,
      stepIndex: ctx.campaignStepOffset + stepIndex,
    })
    if (!isPixelObs) {
      for (const el of observation.elements) {
        if (el.disabled || el.inNavigation || el.tag === 'canvas')
          continue
        const nonAutoEntityId = el.entityId?.trim()
          && !/^ent[-_]/i.test(el.entityId.trim())
          && !/^(?:opt|option|choice|btn|button|e|ov|d)\d*$/i.test(el.entityId.trim())
          ? el.entityId.trim()
          : undefined
        if (!nonAutoEntityId)
          continue
        const syntheticAction: AtomicUiAction = (el.role === 'textbox' || el.tag === 'input' || el.tag === 'textarea')
          ? { op: 'type', ref: el.ref, text: '' }
          : { op: 'click', ref: el.ref }
        const actSig = buildCanonicalStateGraphActionSignature({
          action: syntheticAction,
          elements: observation.elements,
          viewport: observation.viewport,
        })
        if (actSig) {
          ctx.stateGraph = recordStateGraphActionBinding(ctx.stateGraph, {
            sceneKey: currentStableScope,
            actionSig: actSig,
            subjectEntityId: nonAutoEntityId,
            stepIndex: ctx.campaignStepOffset + stepIndex,
          })
        }
      }
    }
  }

  if (stepIndex === 1 && !ctx.initialFrame) {
    ctx.initialFrame = {
      base64: observation.screenshotBase64,
      path: observation.screenshotPath,
    }
  }
  if (!ctx.initialSceneKey && currentStableScope)
    ctx.initialSceneKey = currentStableScope

  ctx.activeSanitizeContext = buildMemorySanitizeContext({
    observation,
    placeMemory: ctx.placeMemory,
    currentStableScope,
  })

  const cStepPerceive = ctx.campaignStepOffset + stepIndex
  const beforeSpatialKey = resolveCanonicalSpatialLocationIdentity({
    observation,
    placeMemory: ctx.placeMemory,
    knownPlaceId: beforePlaceId,
    knownPlaceAmbiguous: ctx.currentPlaceResult?.status === 'ambiguous',
    tuning: ctx.tuning,
  })
  ingestObservedSemanticProbesIntoWorldState(ctx, observation, currentStableScope, cStepPerceive, 'before', beforeSpatialKey)
  ctx.entityTableBeforeStep = structuredClone(ctx.entityTable)
  if (ctx.config.enableMemory)
    ctx.memoryLedger = foldSceneFactsOnTransition(ctx.memoryLedger, currentStableScope, cStepPerceive)
  const perceivedLines = extractObservationNarrativeLines(observation, {
    stepIndex: cStepPerceive,
    sceneKey: currentStableScope,
  })
  if (perceivedLines.length > 0)
    ctx.timelineMemory = appendNarrativeLinesToTimeline(ctx.timelineMemory, perceivedLines).timeline
  ctx.timelineMemory = syncTimelineMemoryFromSession(ctx.timelineMemory, {
    entityTable: ctx.entityTable,
    memoryLedger: ctx.memoryLedger,
  })

  if (isBlankCaptureObservation(observation)) {
    if (ctx.lastBlankCaptureStep === undefined || cStepPerceive > ctx.lastBlankCaptureStep) {
      ctx.consecutiveBlankCaptureSteps += 1
      ctx.lastBlankCaptureStep = cStepPerceive
    }
  }
  else {
    ctx.consecutiveBlankCaptureSteps = 0
    ctx.lastBlankCaptureStep = undefined
  }

  if (ctx.epistemicSupervisor) {
    const activeGoalIdForObs = getActiveSubgoal(ctx.objectiveTree)?.objectiveId ?? ctx.campaignState.activeGoalId
    const beforeEpistemicObsId = `obs:${observation.surfaceHash}:s${cStepPerceive}:before`
    ctx.epistemicBeforeObsId = beforeEpistemicObsId
    ctx.epistemicSupervisor.sandbox.advanceTrustedStep(cStepPerceive)
    ctx.epistemicSupervisor.sandbox.recordTrustedObservation(buildAuthoritativeObservationSnapshot({
      observation,
      entityTable: ctx.entityTable,
      currentSceneKey: currentStableScope,
      timelineId: ctx.timelineId,
      timelineEpoch: ctx.reflectionState.timelineEpoch,
      stepIndex: cStepPerceive,
      evidenceId: beforeEpistemicObsId,
    }))
    ctx.epistemicStepObservedRecords[beforeEpistemicObsId] = createTrustedObservedEvidenceFromSurface(observation, {
      evidenceId: beforeEpistemicObsId,
      timelineId: ctx.timelineId,
      timelineEpoch: ctx.reflectionState.timelineEpoch,
      stepIndex: cStepPerceive,
      obstacleContextTag: activeGoalIdForObs,
      allowedKeys: observation.availableKeys,
    })
  }

  return {
    stepStartedAt,
    observation,
    isPixelObs,
    inspectMutated,
    beforeScreenshotPath,
    beforePlaceId,
    beforeSpatialKey,
    currentStableScope,
    dynamicToolsThisStep,
    ...(perceptionTrace ? { perceptionTrace } : {}),
  }
}

/**
 * Stage 2 (Evaluate & Recall): Evaluates declarative benchmark progress/termination,
 * releases position-local directional-movement diagnoses ONLY when the preceding
 * agent action achieved verified progress into a new place, and prepares working memory.
 */
export async function evaluateAndRecallStage(
  ctx: AtomicSessionRuntimeContext,
  stepIndex: number,
  perceived: PerceivedStepBundle,
): Promise<EvaluatedStepBundle> {
  let observation = perceived.observation
  const isV1Prompt = ctx.tuning.promptMode === 'v1-sft-compat'
  let evalState = ctx.customEvaluator
    ? ctx.customEvaluator(observation)
    : evaluateOfflineGameState(observation, ctx.profile.evaluator)

  if (evalState.objectiveScore !== undefined)
    ctx.lastScore = evalState.objectiveScore
  if (evalState.opponentObjectiveScore !== undefined)
    ctx.lastOpponentScore = evalState.opponentObjectiveScore

  const cStepEarlyStage2 = ctx.campaignStepOffset + stepIndex
  if (ctx.campaignEnabled && ctx.campaignState.resources.length > 0) {
    ctx.entityTable = projectCampaignResourcesIntoEntityTable(ctx.entityTable, ctx.campaignState.resources, cStepEarlyStage2)
  }

  const stage2SpatialKey = resolveCanonicalSpatialLocationIdentity({
    observation,
    placeMemory: ctx.placeMemory,
    knownPlaceId: perceived.beforePlaceId,
    knownPlaceAmbiguous: ctx.currentPlaceResult?.status === 'ambiguous',
    tuning: ctx.tuning,
  })
  const stage2SafeAnchorStatus = evaluateWorldObservedSafeAnchorStatus(observation, ctx.entityTable, stage2SpatialKey)
  ctx.campaignState.knownSafeAnchorKeys = syncKnownSafeAnchorCacheForScene(
    ctx.campaignState.knownSafeAnchorKeys,
    stage2SpatialKey,
    stage2SafeAnchorStatus,
    !evalState.isTerminal,
  )

  if (ctx.campaignEnabled) {
    // `M13-1-R7/FINAL P1-10 A`: Unified canonical spatial identity across micro-step, Stage 2, and Stage 6;
    // explicit `safeanchor:false` revokes stale `knownSafeAnchorKeys` cache immediately!
    const prevStage2SpatialKey = ctx.prevStage2SpatialKey ?? ctx.prevCuratorSceneKey
    const stage2RealRelocation = Boolean(
      prevStage2SpatialKey
      && stage2SpatialKey
      && prevStage2SpatialKey !== stage2SpatialKey,
    )
    const stage2VerifiedSafeAnchor = Boolean(
      stage2SpatialKey
      && (
        stage2SafeAnchorStatus === 'safe'
        || (
          stage2SafeAnchorStatus === 'unknown'
          && ctx.campaignState.knownSafeAnchorKeys.some(k => k.trim().toLowerCase() === stage2SpatialKey.trim().toLowerCase())
        )
      ),
    )
    const stage2HasLiveControls = surfaceRetainsLiveGameplayControls(observation)
    const stage2DefeatRespawn = Boolean(
      stage2RealRelocation
      && stage2VerifiedSafeAnchor
      && stage2HasLiveControls
      && ctx.campaignDefeatRespawnDetector?.({
        beforeObservation: ctx.prevPerceivedObservation ?? observation,
        afterObservation: observation,
        beforeSceneKey: ctx.prevCuratorSceneKey,
        afterSceneKey: perceived.currentStableScope,
        evalAfter: evalState,
        campaignState: ctx.campaignState,
      }),
    )
    const stage2RelocatedSafe = Boolean(
      evalState.terminalOutcome === 'loss'
      && stage2RealRelocation
      && stage2VerifiedSafeAnchor
      && stage2HasLiveControls,
    )
    const stage2BudgetExhausted = ctx.campaignState.campaignBudget.actionsSpent >= ctx.campaignState.campaignBudget.maxActions
    if (evalState.isTerminal || stage2DefeatRespawn || stage2BudgetExhausted || ctx.campaignState.pendingClearCandidate) {
      const stage2Term = classifyCampaignTerminalTransition({
        observationAfter: observation,
        evalAfter: evalState,
        runPolicy: ctx.runPolicy,
        campaignBudget: ctx.campaignState.campaignBudget,
        hasRecoveryCheckpoint: ctx.checkpoints.length > 0,
        defeatRespawnDetected: stage2DefeatRespawn,
        relocatedToKnownSafeAnchorOnLoss: stage2RelocatedSafe,
        pendingClearCandidate: ctx.campaignState.pendingClearCandidate,
      })
      ctx.campaignState.lastOutcome = stage2Term.outcome
      if (stage2Term.shouldTerminateCampaign) {
        ctx.finalOutcome = stage2Term.outcome === 'clear_verified'
          ? (evalState.terminalOutcome === 'win' ? 'win' : 'completed')
          : (stage2Term.outcome === 'budget_exhausted' ? 'max_steps' : 'loss')
        if (evalState.isTerminal && stage2Term.outcome !== 'budget_exhausted')
          ctx.completionSource = 'evaluator'
        return {
          evalState,
          terminatedEarly: true,
          activeKeywords: [],
          workingMemoryDigestBefore: '',
        }
      }
      if (stage2Term.directive === 'restore_recovery_checkpoint') {
        ctx.pendingCampaignRecoveryFailureEvidence = true
        let restoreOut = ''
        try {
          restoreOut = await invokeDynamicAtomicTool(
            ctx.toolRegistry,
            'session.restore',
            { reason: stage2Term.reason },
            `${ctx.sessionId}:s${stepIndex}:campaign-stage2-restore`,
            observation,
            undefined,
            stepIndex,
          )
        }
        finally {
          ctx.pendingCampaignRecoveryFailureEvidence = false
        }
        const restoreFailed = restoreOut.startsWith('contradicted:') || restoreOut.startsWith('blocked:') || restoreOut.startsWith('Tool ')
        if (restoreFailed && stage2Term.outcome === 'branch_bad_end') {
          ctx.campaignState.lastOutcome = 'run_failed'
          ctx.finalOutcome = 'loss'
          return {
            evalState,
            terminatedEarly: true,
            activeKeywords: [],
            workingMemoryDigestBefore: '',
          }
        }
        if (ctx.latestPerceivedObservation) {
          observation = ctx.latestPerceivedObservation
          perceived.observation = observation
          perceived.isPixelObs = observation.surfaceMode === 'pixel'
          perceived.beforePlaceId = ctx.currentPlaceResult?.placeId
          perceived.currentStableScope = ctx.currentSceneKey
          perceived.beforeSpatialKey = resolveCanonicalSpatialLocationIdentity({
            observation,
            placeMemory: ctx.placeMemory,
            knownPlaceId: perceived.beforePlaceId,
            knownPlaceAmbiguous: ctx.currentPlaceResult?.status === 'ambiguous',
            tuning: ctx.tuning,
          })
          evalState = ctx.customEvaluator
            ? ctx.customEvaluator(observation)
            : evaluateOfflineGameState(observation, ctx.profile.evaluator)
          ctx.lastScore = evalState.objectiveScore
          ctx.lastOpponentScore = evalState.opponentObjectiveScore
          ctx.activeSanitizeContext = buildMemorySanitizeContext({
            observation,
            placeMemory: ctx.placeMemory,
            currentStableScope: ctx.currentSceneKey,
          })
          if (ctx.logisticsEnabled) {
            const restoredLogStage2 = syncAndEvaluateRuntimeLogistics({
              logisticsState: ctx.logisticsState,
              stateGraph: ctx.stateGraph,
              placeMemory: ctx.placeMemory,
              observation,
              entityTable: ctx.entityTable,
              campaignState: ctx.campaignState,
              activeObjective: getActiveSubgoal(ctx.objectiveTree),
              currentNode: ctx.currentSceneKey ?? perceived.beforeSpatialKey,
              stepIndex: ctx.campaignStepOffset + stepIndex,
              observer: ctx.logisticsResourceObserver,
            })
            ctx.logisticsState = restoredLogStage2.state
            ctx.lastLogisticsDecision = restoredLogStage2.decision
            for (const chId of Object.keys(ctx.logisticsState.channels))
              ctx.observedLogisticsChannelIds.add(chId)
          }
        }
        ctx.pendingScratchpadNotes.push(`[Campaign Checkpoint Recovery]: ${stage2Term.reason}`)
      }
      else if (stage2Term.outcome === 'recoverable_defeat') {
        ctx.campaignState.pendingPostDefeatReorg = true
        ctx.pendingScratchpadNotes.push(`[Campaign Defeat Recovery]: ${stage2Term.reason}`)
      }
      else if (stage2Term.outcome === 'clear_candidate') {
        ctx.campaignState.pendingClearCandidate = true
        ctx.pendingScratchpadNotes.push('[Campaign Clear Candidate]: Provisional clear observed; confirm final clear independently.')
      }
    }
  }
  else if (evalState.isTerminal) {
    // `M13-1-R4 P0-04C`: Unknown/unspecified `evalState.terminalOutcome` NEVER upgrades to `'completed'`!
    ctx.finalOutcome = evalState.terminalOutcome ?? 'completed_provisional'
    return {
      evalState,
      terminatedEarly: true,
      activeKeywords: [],
      workingMemoryDigestBefore: '',
    }
  }

  // P0-1: Position-scope release applies strictly to pure directional movement
  // stalls after an audited checking step whose own agent action made verified progress.
  if (
    ctx.config.enableDiagnostics
    && ctx.activeDiagnosis
    && ctx.activeDiagnosis.status === 'checking'
    && ctx.lastStepAgentVerifiedProgress
    && isDirectionalMovementDiagnosis(ctx.activeDiagnosis)
    && isOutsideDiagnosisSurfaceScope(ctx.activeDiagnosis, perceived.currentStableScope)
  ) {
    ctx.activeDiagnosis = {
      ...ctx.activeDiagnosis,
      status: 'resolved',
    }
    if (ctx.config.enableMemory && ctx.lastCommittedActionSummary) {
      ctx.memoryLedger = upsertLearnedRule(
        ctx.memoryLedger,
        {
          ...formatCausalResolutionRule({
            diagnosis: ctx.activeDiagnosis,
            effectiveActionSummary: ctx.lastCommittedActionSummary,
            semanticContext: describeSemanticContextScope(observation),
            promptMode: ctx.tuning.promptMode,
          }),
          provenance: buildKernelRuleProvenance(ctx, stepIndex),
        },
      )
    }
  }

  const activeKeywords = isV1Prompt
    ? observation.elements.slice(0, 12).map(e => e.name).filter(Boolean)
    : buildActiveMemoryKeywords({
        goal: ctx.effectiveGoal,
        elementNames: observation.elements.slice(0, 12).map(e => e.name),
        visibleTexts: observation.visibleTextBlocks.slice(0, 6).map(b => b.text),
        placeId: perceived.beforePlaceId,
      })

  const retrievedKnowledge = retrieveRelevantKnowledgeRules({
    pack: ctx.knowledgePack,
    runPolicy: ctx.runPolicy,
    observation,
    scenarioId: ctx.profile.scenarioId,
    activeGoal: ctx.effectiveGoal,
  })
  for (const ruleId of retrievedKnowledge.usedRuleIds)
    ctx.usedKnowledgeRuleIdsSet.add(ruleId)

  let curatorReceipt: CuratorExecutionReceipt | undefined
  let awakenedLeadIds: string[] = []
  let synthesizedObjectiveId: string | undefined
  let synthesisTier: EvaluatedStepBundle['synthesisTier']

  if (isPromptModeV31OrNewer(ctx.tuning.promptMode) || ctx.campaignEnabled) {
    const cStepStage2 = ctx.campaignStepOffset + stepIndex
    const stage2PredicateContext: SemanticPredicateContext = {
      observation,
      currentSceneKey: perceived.currentStableScope,
      entitySceneKey: stage2SpatialKey,
      evalState,
      consecutiveStableFrames: ctx.consecutiveStableFrames,
      entityTable: ctx.entityTable,
      stateGraph: ctx.stateGraph,
      requireWorldObservedEntities: Boolean(ctx.campaignEnabled || isPromptModeV32OrNewer(ctx.tuning.promptMode)),
    }
    const stage2OptionSignatures = extractCurrentOptionSignatures(observation)
    const stage2OptionsBySubject = extractObservedOptionsBySubject(observation)
    const stage2SignalContext = {
      predicateContext: stage2PredicateContext,
      unlockedCapabilities: extractUnlockedCapabilityKeys(ctx.entityTable),
    }

    if (isPromptModeV31OrNewer(ctx.tuning.promptMode)) {
      const hasOcrBottomDialog = Boolean(
        observation.layerV2?.ocrBlocks?.some(b => b.zone === 'bottom_dialog' && b.text.trim().length >= 3),
      )
      const hasDialogNow = Boolean(observation.hasActiveDialog || hasOcrBottomDialog)
      const enabledInteractive = observation.elements.filter(el => !el.disabled && !el.inNavigation && el.tag !== 'canvas')
      const hasChoiceOrInputNow = enabledInteractive.length >= 2
        || enabledInteractive.some(el => el.role === 'textbox' || el.tag === 'input' || el.tag === 'textarea')

      if (ctx.config.useModel && ctx.config.enableMemory) {
        const curatorTrigger = detectCuratorTrigger({
          timeline: ctx.timelineMemory,
          curatorState: ctx.curatorState,
          stepIndex: cStepStage2,
          hadDialogBefore: Boolean(ctx.prevCuratorHadDialog),
          hasDialogNow,
          hasChoiceOrInputNow,
          previousSceneKey: ctx.prevCuratorSceneKey,
          currentSceneKey: perceived.currentStableScope,
          options: {
            choiceTriggerMinLines: ctx.tuning.budgets.curatorChoiceMinLines,
            sceneChangeMinLines: isPromptModeV32OrNewer(ctx.tuning.promptMode)
              ? ctx.tuning.budgets.curatorChoiceMinLines
              : 1,
            bufferWatermarkLines: ctx.tuning.budgets.curatorBufferWatermarkLines,
            minStepsBetweenCuratorRetries: ctx.tuning.budgets.minStepsBetweenCuratorRetries,
            maxConsecutiveCuratorFailures: ctx.tuning.budgets.maxConsecutiveCuratorFailures,
            maxCallsPerSession: ctx.tuning.budgets.maxCuratorCallsPerSession,
          },
        })
        if (curatorTrigger) {
          const curated = await runMemoryCuratorAtBoundary({
            sessionId: ctx.sessionId,
            stepIndex: cStepStage2,
            goal: ctx.effectiveGoal,
            trigger: curatorTrigger,
            currentSceneKey: perceived.currentStableScope,
            modelRegistry: ctx.modelRegistry,
            curatorState: ctx.curatorState,
            timeline: ctx.timelineMemory,
            entityTable: ctx.entityTable,
            memoryLedger: ctx.memoryLedger,
            persistentRuleCandidates: ctx.persistentRuleCandidates,
            activeExternalHypothesisIds: [...ctx.activeExternalHypothesisIds],
            options: {
              choiceTriggerMinLines: ctx.tuning.budgets.curatorChoiceMinLines,
              bufferWatermarkLines: ctx.tuning.budgets.curatorBufferWatermarkLines,
              minStepsBetweenCuratorRetries: ctx.tuning.budgets.minStepsBetweenCuratorRetries,
              maxConsecutiveCuratorFailures: ctx.tuning.budgets.maxConsecutiveCuratorFailures,
              maxCallsPerSession: ctx.tuning.budgets.maxCuratorCallsPerSession,
            },
          })
          ctx.curatorState = curated.curatorState
          ctx.timelineMemory = curated.timeline
          ctx.entityTable = curated.entityTable
          ctx.memoryLedger = curated.memoryLedger
          ctx.persistentRuleCandidates = curated.persistentRuleCandidates
          curatorReceipt = curated.receipt
          ctx.registeredLocalProvenanceIds.add(
            `curator:${curated.receipt.rangeStart}-${curated.receipt.rangeEnd}`,
          )
        }
      }
      ctx.prevCuratorSceneKey = perceived.currentStableScope
      ctx.prevStage2SpatialKey = stage2SpatialKey
      ctx.prevCuratorHadDialog = hasDialogNow

      const stage2LeadEffects = collectObservedLeadEffectFingerprints(ctx)
      const wakeupRes = wakeupBlockedLeadsFromEntities(
        ctx.timelineMemory.leadLedger,
        ctx.entityTable,
        cStepStage2,
        {
          tombstones: ctx.campaignState.tombstones,
          entityTable: ctx.entityTable,
          currentSceneKey: perceived.currentStableScope,
          currentOptionSignatures: stage2OptionSignatures,
          currentOptionsBySubjectEntityId: stage2OptionsBySubject,
          effectFingerprintByLeadId: stage2LeadEffects,
          signalContext: stage2SignalContext,
        },
      )
      if (wakeupRes.awakenedLeadIds.length > 0) {
        ctx.timelineMemory = {
          ...ctx.timelineMemory,
          leadLedger: wakeupRes.leadLedger,
        }
        awakenedLeadIds = wakeupRes.awakenedLeadIds
      }
    }

    // `M13-1-R5 P1-02`, `P1-03`, & `P1-05`: Single-pass unified 6-layer read-only candidate collection
    // (`terminal_recovery > emergency_survival > locked_logistics > hypothesis_verification > resume_bookmark > standard_p0_p1_p2`)
    // and ONE atomic commit across `CampaignCoordinatorState`, `ObjectiveTree`, `LeadLedger`, bookmarks, and leases!
    if (ctx.campaignEnabled || ctx.goalMode === 'autonomous') {
      const worldlineMilestoneCount = Object.keys(ctx.campaignState.ratchet.worldlineProgress).length
      const globalPrereqStateVersion = computePrerequisiteStateVersion(ctx.entityTable, undefined)

      // 1. Reconcile `ctx.campaignState.activeGoalId` if the tracked node disappeared (e.g. replaced by Planner) or settled!
      if (ctx.campaignState.activeGoalId) {
        const trackedNode = ctx.objectiveTree.subgoals.find(n => n.objectiveId === ctx.campaignState.activeGoalId)
        if (!trackedNode) {
          const staleGoal = ctx.campaignState.goals[ctx.campaignState.activeGoalId]
          if (staleGoal && staleGoal.status === 'active') {
            ctx.campaignState.goals[ctx.campaignState.activeGoalId] = {
              ...staleGoal,
              status: 'invalidated',
            }
          }
          ctx.campaignState.activeGoalId = undefined
          ctx.campaignState.activeLayer = undefined
        }
        else if (trackedNode.status === 'completed' || trackedNode.status === 'abandoned') {
          const stronglyVerified = trackedNode.status === 'completed' && isCertifiedStrongSubgoalCompletion(trackedNode)
          if (stronglyVerified)
            ctx.verifiedPreemptorGoalIds.add(trackedNode.objectiveId)
          const existingGoal = ctx.campaignState.goals[trackedNode.objectiveId]
          if (existingGoal) {
            ctx.campaignState.goals[trackedNode.objectiveId] = {
              ...existingGoal,
              status: stronglyVerified ? 'verified' : 'invalidated',
              activeStepsSpent: trackedNode.stepsSpent,
            }
          }
          ctx.campaignState.activeGoalId = undefined
          ctx.campaignState.activeLayer = undefined
        }
        else if (trackedNode.objectiveId.startsWith('verify-')) {
          // `M13-Int-FINAL P0-04/P0-05`: Ensure an active `verify-*` task still has a live backing hypothesis!
          const hypSuffix = trackedNode.objectiveId.slice('verify-'.length)
          const mappedSandboxId = ctx.epistemicOpaqueToSandboxHypId.get(hypSuffix)
          const directSandboxHyp = ctx.epistemicSupervisor?.sandbox.getHypothesis(mappedSandboxId ?? hypSuffix)
          const isSandboxBacked = Boolean(
            ctx.epistemicSupervisor
            && (
              mappedSandboxId !== undefined
              || ctx.epistemicSandboxToOpaqueHypId.has(hypSuffix)
              || directSandboxHyp !== undefined
            ),
          )
          const stagedBacking = ctx.stagedExternalHypotheses.get(hypSuffix)
            ?? [...ctx.stagedExternalHypotheses.values()].find(s => s.originalExternalId === hypSuffix)
          const hypStillActive = isSandboxBacked
            ? Boolean(
                directSandboxHyp
                && directSandboxHyp.timelineId === ctx.timelineId
                && directSandboxHyp.timelineEpoch === ctx.reflectionState.timelineEpoch
                && (directSandboxHyp.status === 'quarantined' || directSandboxHyp.status === 'testing'),
              )
            : Boolean(
                stagedBacking
                && stagedBacking.status === 'unverified'
                && stagedBacking.timelineEpoch === ctx.reflectionState.timelineEpoch
                && ctx.activeExternalHypothesisIds.has(stagedBacking.opaqueHypothesisId),
              )
          if (!hypStillActive) {
            const releasedSuspendedIds = new Set<string>()
            ctx.campaignState.bookmarks = ctx.campaignState.bookmarks.filter((bm) => {
              if (bm.preemptingObjectiveId === trackedNode.objectiveId) {
                releasedSuspendedIds.add(bm.suspendedObjectiveId)
                return false
              }
              return true
            })
            let resumedFrontier = false
            ctx.objectiveTree = {
              ...ctx.objectiveTree,
              revision: ctx.objectiveTree.revision + 1,
              subgoals: ctx.objectiveTree.subgoals.map((n) => {
                if (n.objectiveId === trackedNode.objectiveId)
                  return { ...n, status: 'abandoned' as const }
                if (!resumedFrontier && n.status === 'suspended' && releasedSuspendedIds.has(n.objectiveId)) {
                  resumedFrontier = true
                  ctx.campaignState.activeGoalId = n.objectiveId
                  ctx.campaignState.activeLayer = 'standard_p0_p1_p2'
                  if (ctx.campaignState.goals[n.objectiveId]) {
                    ctx.campaignState.goals[n.objectiveId] = {
                      ...ctx.campaignState.goals[n.objectiveId]!,
                      status: 'active',
                    }
                  }
                  return { ...n, status: 'active' as const }
                }
                return n
              }),
            }
            if (ctx.campaignState.goals[trackedNode.objectiveId]) {
              ctx.campaignState.goals[trackedNode.objectiveId] = {
                ...ctx.campaignState.goals[trackedNode.objectiveId]!,
                status: 'invalidated',
              }
            }
            delete ctx.campaignState.progressLeases[trackedNode.objectiveId]
            if (!resumedFrontier) {
              ctx.campaignState.activeGoalId = undefined
              ctx.campaignState.activeLayer = undefined
            }
          }
        }
      }

      // 2. Evaluate active-objective budget / lease-horizon expiration BEFORE candidate collection
      //    so an expired objective vacates cleanly and allows ready bookmarks / P0-P2 to arbitrate in the SAME atomic pass!
      const preArbActiveIdx = ctx.objectiveTree.subgoals.findIndex(n => n.status === 'active')
      if (preArbActiveIdx >= 0) {
        const actNode = ctx.objectiveTree.subgoals[preArbActiveIdx]!
        const horizonExpired = actNode.leaseHorizonSteps !== undefined
          && (actNode.stepsSinceLastRenewal ?? 0) >= actNode.leaseHorizonSteps
        if (actNode.stepsSpent >= actNode.maxStepsBudget || horizonExpired) {
          const nextTreeSubgoals = structuredClone(ctx.objectiveTree.subgoals)
          nextTreeSubgoals[preArbActiveIdx] = {
            ...actNode,
            status: 'abandoned',
            stalled: true,
          }
          ctx.objectiveTree = {
            ...ctx.objectiveTree,
            revision: ctx.objectiveTree.revision + 1,
            subgoals: nextTreeSubgoals,
          }
          if (actNode.leaseScopeKey && ctx.campaignState.leaseLedgerByScopeKey[actNode.leaseScopeKey]) {
            ctx.campaignState.leaseLedgerByScopeKey[actNode.leaseScopeKey] = {
              ...ctx.campaignState.leaseLedgerByScopeKey[actNode.leaseScopeKey]!,
              stalled: true,
            }
          }
          if (ctx.campaignState.goals[actNode.objectiveId]) {
            ctx.campaignState.goals[actNode.objectiveId] = {
              ...ctx.campaignState.goals[actNode.objectiveId]!,
              status: 'invalidated',
            }
          }
          if (ctx.goalMode === 'autonomous') {
            const nextLeads = structuredClone(ctx.timelineMemory.leadLedger.leads)
            let leadsChanged = false
            for (const [id, lead] of Object.entries(nextLeads)) {
              if (lead.objectiveId === actNode.objectiveId && (lead.status === 'active' || lead.status === 'actionable')) {
                const nextAttempts = lead.attempts + 1
                nextLeads[id] = {
                  ...lead,
                  attempts: nextAttempts,
                  status: nextAttempts >= 2 ? 'dead_end' : 'blocked',
                  priority: Math.max(1, lead.priority - 3),
                  updatedAtStep: cStepStage2,
                }
                leadsChanged = true
              }
            }
            if (leadsChanged) {
              ctx.timelineMemory = {
                ...ctx.timelineMemory,
                leadLedger: {
                  revision: ctx.timelineMemory.leadLedger.revision + 1,
                  leads: nextLeads,
                },
              }
            }
          }
          if (ctx.campaignState.activeGoalId === actNode.objectiveId) {
            ctx.campaignState.activeGoalId = undefined
            ctx.campaignState.activeLayer = undefined
          }
        }
      }

      // 3. Synchronize any currently active `ObjectiveTree` node into `ctx.campaignState`
      const currentTreeActive = getActiveSubgoal(ctx.objectiveTree)
      if (currentTreeActive) {
        const linkedLeads = Object.entries(ctx.timelineMemory.leadLedger.leads)
          .filter(([, l]) => l.objectiveId === currentTreeActive.objectiveId)
        const linkedLeadIds = linkedLeads.map(([id]) => id)
        const maxLeadPriority = linkedLeads.reduce<number | undefined>(
          (acc, [, l]) => (acc === undefined || l.priority > acc ? l.priority : acc),
          undefined,
        )
        const existingGoal = ctx.campaignState.goals[currentTreeActive.objectiveId]
        ctx.campaignState.goals[currentTreeActive.objectiveId] = {
          goalId: currentTreeActive.objectiveId,
          parentId: existingGoal?.parentId ?? `campaign-root:${ctx.campaignState.campaignId}`,
          level: existingGoal?.level ?? 'tactical',
          title: currentTreeActive.title,
          status: 'active',
          objectiveSpec: structuredClone(currentTreeActive),
          linkedLeadIds: linkedLeadIds.length > 0 ? linkedLeadIds : (existingGoal?.linkedLeadIds ?? []),
          ...(maxLeadPriority !== undefined
            ? { originalPriority: maxLeadPriority }
            : (existingGoal?.originalPriority !== undefined ? { originalPriority: existingGoal.originalPriority } : {})),
          frontierFingerprint: perceived.currentStableScope ?? existingGoal?.frontierFingerprint ?? 'frontier-unknown',
          ...(currentTreeActive.requireReturnToFrontier ?? existingGoal?.requireReturnToFrontier ? { requireReturnToFrontier: true } : {}),
          resumePredicates: structuredClone(currentTreeActive.resumePredicates ?? existingGoal?.resumePredicates ?? []),
          prerequisiteGoalIds: existingGoal?.prerequisiteGoalIds ?? [],
          successSignals: existingGoal?.successSignals ?? [],
          falsificationSignals: existingGoal?.falsificationSignals ?? [],
          evidenceRefs: existingGoal?.evidenceRefs ?? [],
          activeStepsSpent: currentTreeActive.stepsSpent,
          maxActiveStepsBudget: currentTreeActive.maxStepsBudget,
          lastVerifiedProgressStep: existingGoal?.lastVerifiedProgressStep ?? cStepStage2,
        }
        ctx.campaignState.activeGoalId = currentTreeActive.objectiveId
        ctx.campaignState.activeLayer = ctx.campaignState.activeLayer ?? 'standard_p0_p1_p2'
      }

      // `M13-1-R5/R6 P1-03`: Strictly include ONLY certified strong completions in `completedPreemptorIds`
      // AND track instance-bound `completedPreemptorInstanceIds` so historical same-ID completions never unlock new bookmarks!
      const completedPreemptorIds = new Set<string>([
        ...ctx.resolvedObjectiveIds,
        ...ctx.verifiedPreemptorGoalIds,
        ...ctx.objectiveTree.subgoals
          .filter(n => n.status === 'completed' && isCertifiedStrongSubgoalCompletion(n))
          .map(n => n.objectiveId),
      ])
      const completedPreemptorInstanceIds = new Set<string>([
        ...ctx.verifiedPreemptorInstanceIds,
        ...(ctx.campaignState.verifiedPreemptorInstanceIds ?? []),
        ...ctx.objectiveTree.subgoals
          .filter(n => n.status === 'completed' && Boolean(n.preemptionInstanceId) && isCertifiedStrongSubgoalCompletion(n))
          .map(n => n.preemptionInstanceId!),
      ])

      // 4. Homeostatic Logistics (`M13-2`) synchronization & single unified 7-level arbitration collection:
      if (ctx.logisticsEnabled) {
        const syncedLog = syncAndEvaluateRuntimeLogistics({
          logisticsState: ctx.logisticsState,
          stateGraph: ctx.stateGraph,
          placeMemory: ctx.placeMemory,
          observation,
          entityTable: ctx.entityTable,
          campaignState: ctx.campaignState,
          activeObjective: getActiveSubgoal(ctx.objectiveTree),
          currentNode: perceived.currentStableScope ?? perceived.beforeSpatialKey,
          stepIndex: cStepStage2,
          predicateCtx: stage2PredicateContext,
          observer: ctx.logisticsResourceObserver,
        })
        ctx.logisticsState = syncedLog.state
        ctx.lastLogisticsDecision = syncedLog.decision
        for (const chId of Object.keys(ctx.logisticsState.channels))
          ctx.observedLogisticsChannelIds.add(chId)
        if (syncedLog.decision.mode === 'resume_frontier' || syncedLog.decision.resumedBookmark) {
          const curLogSub = getActiveSubgoal(ctx.objectiveTree)
          if (curLogSub && (curLogSub.objectiveId.startsWith('logistics-homeostatic-') || curLogSub.objectiveId.startsWith('survival-'))) {
            ctx.verifiedPreemptorGoalIds.add(curLogSub.objectiveId)
            completedPreemptorIds.add(curLogSub.objectiveId)
            if (curLogSub.preemptionInstanceId) {
              ctx.verifiedPreemptorInstanceIds.add(curLogSub.preemptionInstanceId)
              completedPreemptorInstanceIds.add(curLogSub.preemptionInstanceId)
            }
          }
        }
      }

      const runtimePreemptions = ctx.campaignEnabled
        ? deriveRuntimeCampaignPreemptionCandidates(ctx, observation, perceived.currentStableScope, cStepStage2)
        : []

      const readyBookmarkCandidates: ArbitrationCandidateProposal[] = []
      for (let i = ctx.objectiveTree.subgoals.length - 1; i >= 0; i--) {
        const cand = ctx.objectiveTree.subgoals[i]!
        if (cand.status !== 'suspended')
          continue
        const bm = ctx.campaignState.bookmarks.find(b => b.suspendedObjectiveId === cand.objectiveId)
        if (!bm || !bm.preemptingObjectiveId?.trim())
          continue
        const preemptorId = bm.preemptingObjectiveId.trim()
        const requiredInst = bm.preemptingInstanceId?.trim()
        if (!requiredInst)
          continue
        const preemptorGoal = ctx.campaignState.goals[preemptorId]
        const preemptorDone = completedPreemptorInstanceIds.has(requiredInst)
          || Boolean(preemptorGoal && preemptorGoal.status === 'verified' && preemptorGoal.preemptionInstanceId === requiredInst)
        const frontierOk = !bm.requireReturnToFrontier
          || !bm.frontierFingerprint
          || bm.frontierFingerprint === 'frontier-unknown'
          || perceived.currentStableScope === bm.frontierFingerprint
        const predsOk = bm.resumePredicates.every(p => evaluateSemanticPredicate(p, stage2PredicateContext).satisfied)
        const epochOk = !bm.invalidated
          && !bm.requiresRelocalization
          && bm.timelineEpoch === ctx.campaignState.timelineEpoch
          && (!bm.timelineId || bm.timelineId === ctx.timelineId)
        if (preemptorDone && frontierOk && predsOk && epochOk) {
          readyBookmarkCandidates.push({
            layer: 'resume_bookmark',
            goalId: cand.objectiveId,
            title: cand.title,
            reason: `resume_bookmark:${bm.bookmarkId}`,
            objectiveSpec: structuredClone(cand),
            ...(bm.originalPriority !== undefined ? { originalPriority: bm.originalPriority } : {}),
          })
        }
      }

      const stage2P2Bindings = collectStateGraphActionBindingsMap(ctx.stateGraph, perceived.currentStableScope)
      const stage2ObservedLeadEffects = collectObservedLeadEffectFingerprints(ctx)
      let autonomousStandardPreview: ReturnType<typeof synthesizeAutonomousObjectiveIfNeeded> | undefined
      const standardCandidates: ArbitrationCandidateProposal[] = []
      if (!currentTreeActive) {
        if (ctx.goalMode === 'autonomous') {
          autonomousStandardPreview = synthesizeAutonomousObjectiveIfNeeded({
            objectiveTree: structuredClone(ctx.objectiveTree),
            leadLedger: structuredClone(ctx.timelineMemory.leadLedger),
            stateGraph: ctx.stateGraph,
            placeMemory: ctx.placeMemory,
            entityTable: ctx.entityTable,
            observation,
            isPixelObs: perceived.isPixelObs,
            currentSceneKey: perceived.currentStableScope,
            promptMode: ctx.tuning.promptMode,
            stepIndex: cStepStage2,
            bookmarks: ctx.campaignState.bookmarks,
            verifiedPreemptorGoalIds: completedPreemptorIds,
            verifiedPreemptorInstanceIds: completedPreemptorInstanceIds,
            currentTimelineId: ctx.timelineId,
            currentTimelineEpoch: ctx.campaignState.timelineEpoch,
            predicateContext: stage2PredicateContext,
            prereqStateVersion: globalPrereqStateVersion,
            worldlineMilestoneCount,
            leaseLedgerByScopeKey: ctx.campaignState.leaseLedgerByScopeKey,
            tombstones: ctx.campaignState.tombstones,
            currentOptionSignatures: stage2OptionSignatures,
            currentOptionsBySubjectEntityId: stage2OptionsBySubject,
            effectFingerprintByLeadId: stage2ObservedLeadEffects,
            p2ActionBindingsBySignature: stage2P2Bindings,
            signalContext: stage2SignalContext,
            resumeSuspendedWhenIdle: false,
          })
          if (autonomousStandardPreview.synthesizedObjectiveId) {
            const previewNode = autonomousStandardPreview.objectiveTree.subgoals.find(
              n => n.objectiveId === autonomousStandardPreview!.synthesizedObjectiveId,
            )
            if (previewNode) {
              const previewLeads = Object.values(autonomousStandardPreview.leadLedger.leads)
                .filter(l => l.objectiveId === previewNode.objectiveId)
              const previewPriority = previewLeads.reduce<number | undefined>(
                (acc, l) => (acc === undefined || l.priority > acc ? l.priority : acc),
                undefined,
              )
              const previewLead = previewLeads[0]
              standardCandidates.push({
                layer: 'standard_p0_p1_p2',
                goalId: previewNode.objectiveId,
                title: previewNode.title,
                reason: `autonomous_${autonomousStandardPreview.synthesisTier ?? 'standard'}`,
                objectiveSpec: structuredClone(previewNode),
                ...(previewLead ? { taskSemanticKey: computeCanonicalLeadTaskSemanticKey(previewLead) } : {}),
                ...(previewNode.targetSceneKey ? { targetFingerprint: previewNode.targetSceneKey } : {}),
                prereqStateVersion: previewLead?.requiredPrerequisite
                  ? computePrerequisiteStateVersion(ctx.entityTable, [previewLead.requiredPrerequisite])
                  : globalPrereqStateVersion,
                ...(previewPriority !== undefined ? { originalPriority: previewPriority } : {}),
              })
            }
          }
        }
        else if (ctx.campaignEnabled) {
          const hasUnreadySuspended = ctx.objectiveTree.subgoals.some(n => n.status === 'suspended')
            && readyBookmarkCandidates.length === 0
          if (!hasUnreadySuspended) {
            // `M13-1-R7 P1-02`: Submit ALL `pending` candidates in order so an exhausted/rejected first
            // `pending` candidate cleanly skips forward to subsequent eligible `pending` subgoals!
            for (const pendNode of ctx.objectiveTree.subgoals) {
              if (pendNode.status !== 'pending')
                continue
              standardCandidates.push({
                layer: 'standard_p0_p1_p2',
                goalId: pendNode.objectiveId,
                ...(pendNode.objectiveInstanceId ? { objectiveInstanceId: pendNode.objectiveInstanceId } : {}),
                title: pendNode.title,
                reason: 'directed_pending_promotion',
                objectiveSpec: structuredClone(pendNode),
                ...(pendNode.targetSceneKey ? { targetFingerprint: pendNode.targetSceneKey } : {}),
                prereqStateVersion: globalPrereqStateVersion,
              })
            }
          }
        }
      }

      // 5. Single unified 6-layer arbitration pass + ALL-OR-NOTHING transactional commit (`M13-1-R8 P1-02`)!
      //    Uses `arb.winningCandidate` directly (ZERO `runtimePreemptions.find(...)`), validates tree hydration,
      //    and sequentially advances to the next priority-ordered candidate if any candidate fails hydration!
      const unifiedCandidates = [
        ...runtimePreemptions,
        ...readyBookmarkCandidates,
        ...standardCandidates,
      ]
      if (unifiedCandidates.length > 0) {
        let remainingCandidates = [...unifiedCandidates]
        let txCommitted = false
        let committedCampaignState = ctx.campaignState
        let committedTree = ctx.objectiveTree
        let committedLeadLedger = ctx.timelineMemory.leadLedger
        let txSynthesizedObjId: string | undefined
        let txSynthesisTier: EvaluatedStepBundle['synthesisTier']

        while (remainingCandidates.length > 0 && !txCommitted) {
          const arb = arbitrateCampaignObjectives({
            state: ctx.campaignState,
            candidates: remainingCandidates,
            currentFrontierFingerprint: perceived.currentStableScope ?? 'frontier-unknown',
            currentTimelineId: ctx.timelineId,
            verifiedPreemptorGoalIds: completedPreemptorIds,
            verifiedPreemptorInstanceIds: completedPreemptorInstanceIds,
            existingObjectiveNodes: ctx.objectiveTree.subgoals,
            predicateContext: stage2PredicateContext,
            stepIndex: cStepStage2,
          })

          if (!arb.activatedGoalId || !arb.winningCandidate) {
            break
          }

          const winner = arb.winningCandidate
          let txCampaignState = structuredClone(arb.state)
          let txTree = structuredClone(ctx.objectiveTree)
          let txLeadLedger = structuredClone(ctx.timelineMemory.leadLedger)
          let candidateApplied = false
          let candidateActivateLinkedLeads = false
          let candidateSynthId: string | undefined
          let candidateSynthTier: EvaluatedStepBundle['synthesisTier']

          if (arb.resumedBookmarkId && winner.layer === 'resume_bookmark') {
            if (arb.preemptedGoalId) {
              const curAct = getActiveSubgoal(txTree)
              if (curAct && curAct.objectiveId === arb.preemptedGoalId) {
                txTree = suspendActiveSubgoal(txTree, {
                  stepIndex: cStepStage2,
                  reason: `preempted_by_bookmark_resume:${arb.activatedGoalId}`,
                }).tree
              }
            }
            const originalBm = ctx.campaignState.bookmarks.find(b => b.bookmarkId === arb.resumedBookmarkId)
            const resumed = resumeSuspendedSubgoal(txTree, {
              objectiveId: arb.activatedGoalId,
              stepIndex: cStepStage2,
              savedLease: originalBm?.savedLease,
              leaseLedgerByScopeKey: txCampaignState.leaseLedgerByScopeKey,
              worldlineMilestoneCount,
              prereqStateVersion: globalPrereqStateVersion,
            })
            if (resumed.resumedNode) {
              txTree = resumed.tree
              if (arb.activatedPreemptionInstanceId) {
                const resumedIdx = txTree.subgoals.findIndex(
                  n => n.status === 'active' && n.objectiveId === arb.activatedGoalId,
                )
                if (resumedIdx >= 0) {
                  txTree.subgoals[resumedIdx] = {
                    ...txTree.subgoals[resumedIdx]!,
                    preemptionInstanceId: arb.activatedPreemptionInstanceId,
                  }
                }
              }
              candidateActivateLinkedLeads = true
              candidateSynthId = arb.activatedGoalId
              candidateSynthTier = 'resumed_bookmark'
              candidateApplied = true
            }
          }
          else if (winner.layer !== 'standard_p0_p1_p2') {
            if (winner.reason === 'post_defeat_reorganization')
              txCampaignState.pendingPostDefeatReorg = false
            const stampedPreemptSpec = {
              ...structuredClone(winner.objectiveSpec),
              ...(arb.activatedPreemptionInstanceId ? { preemptionInstanceId: arb.activatedPreemptionInstanceId } : {}),
              ...(winner.layer === 'terminal_recovery' || winner.layer === 'emergency_survival'
                ? { goalRole: 'maintenance' as const }
                : {}),
            }

            if (ctx.goalMode === 'autonomous') {
              const synthPreempt = synthesizeAutonomousObjectiveIfNeeded({
                objectiveTree: txTree,
                leadLedger: txLeadLedger,
                stateGraph: ctx.stateGraph,
                placeMemory: ctx.placeMemory,
                entityTable: ctx.entityTable,
                observation,
                isPixelObs: perceived.isPixelObs,
                currentSceneKey: perceived.currentStableScope,
                promptMode: ctx.tuning.promptMode,
                stepIndex: cStepStage2,
                preemption: {
                  spec: stampedPreemptSpec,
                  reason: winner.reason,
                  kernelMintedPreemptionInstanceId: arb.activatedPreemptionInstanceId,
                },
                bookmarks: txCampaignState.bookmarks,
                verifiedPreemptorGoalIds: completedPreemptorIds,
                verifiedPreemptorInstanceIds: completedPreemptorInstanceIds,
                currentTimelineId: ctx.timelineId,
                currentTimelineEpoch: txCampaignState.timelineEpoch,
                predicateContext: stage2PredicateContext,
                prereqStateVersion: winner.prereqStateVersion ?? globalPrereqStateVersion,
                worldlineMilestoneCount,
                leaseLedgerByScopeKey: txCampaignState.leaseLedgerByScopeKey,
                tombstones: txCampaignState.tombstones,
                currentOptionSignatures: stage2OptionSignatures,
                currentOptionsBySubjectEntityId: stage2OptionsBySubject,
                effectFingerprintByLeadId: stage2ObservedLeadEffects,
                p2ActionBindingsBySignature: stage2P2Bindings,
                signalContext: stage2SignalContext,
              })
              if (getActiveSubgoal(synthPreempt.objectiveTree)?.objectiveId === stampedPreemptSpec.objectiveId) {
                txTree = synthPreempt.objectiveTree
                txLeadLedger = synthPreempt.leadLedger
                if (
                  synthPreempt.createdBookmark
                  && !txCampaignState.bookmarks.some(b => b.suspendedObjectiveId === synthPreempt.createdBookmark!.suspendedObjectiveId)
                ) {
                  txCampaignState.bookmarks = [
                    ...txCampaignState.bookmarks,
                    {
                      ...synthPreempt.createdBookmark,
                      ...(arb.activatedPreemptionInstanceId ? { preemptingInstanceId: arb.activatedPreemptionInstanceId } : {}),
                    },
                  ]
                }
                candidateSynthId = synthPreempt.synthesizedObjectiveId
                candidateSynthTier = synthPreempt.synthesisTier
                candidateApplied = true
              }
            }
            else {
              const curAct = getActiveSubgoal(txTree)
              if (curAct && curAct.objectiveId === stampedPreemptSpec.objectiveId && curAct.preemptionInstanceId === stampedPreemptSpec.preemptionInstanceId) {
                candidateApplied = true
              }
              else {
                if (curAct) {
                  txTree = suspendActiveSubgoal(txTree, {
                    stepIndex: cStepStage2,
                    reason: winner.reason,
                  }).tree
                }
                const initDist = computeVerifiedDirectedRemainingDistance({
                  fromNodeKey: perceived.currentStableScope,
                  targetNodeKey: stampedPreemptSpec.targetSceneKey,
                  stateGraph: ctx.stateGraph,
                  placeMemory: ctx.placeMemory,
                })
                const preemptScopeKey = resolveCanonicalObjectiveSpecScopeKey({
                  spec: stampedPreemptSpec,
                  taskSemanticKey: winner.taskSemanticKey,
                  targetFingerprint: winner.targetFingerprint,
                  prereqStateVersion: winner.prereqStateVersion ?? globalPrereqStateVersion,
                  worldlineMilestoneCount,
                })
                const hydratedPreemptNode = createLeaseHydratedObjectiveNode({
                  spec: stampedPreemptSpec,
                  status: 'active',
                  stepIndex: cStepStage2,
                  leaseScopeKey: preemptScopeKey,
                  prereqStateVersion: winner.prereqStateVersion ?? globalPrereqStateVersion,
                  worldlineMilestoneCount,
                  initialDistance: initDist,
                  leaseLedgerByScopeKey: txCampaignState.leaseLedgerByScopeKey,
                  existingNodesForScope: txTree.subgoals,
                })
                if (hydratedPreemptNode.status === 'active') {
                  const suspendedNodes = txTree.subgoals.filter(n => n.status === 'suspended')
                  const nonSuspendedNodes = txTree.subgoals.filter(n => n.status !== 'suspended')
                  txTree = {
                    ...txTree,
                    revision: txTree.revision + 1,
                    subgoals: [
                      ...suspendedNodes,
                      ...nonSuspendedNodes.slice(-15),
                      hydratedPreemptNode,
                    ],
                  }
                  candidateSynthId = stampedPreemptSpec.objectiveId
                  candidateSynthTier = 'preemption_override'
                  candidateApplied = true
                }
              }
            }
          }
          else if (ctx.goalMode === 'autonomous' && autonomousStandardPreview?.synthesizedObjectiveId === winner.goalId) {
            if (getActiveSubgoal(autonomousStandardPreview.objectiveTree)?.objectiveId === winner.goalId) {
              txTree = autonomousStandardPreview.objectiveTree
              txLeadLedger = autonomousStandardPreview.leadLedger
              candidateActivateLinkedLeads = true
              candidateSynthId = autonomousStandardPreview.synthesizedObjectiveId
              candidateSynthTier = autonomousStandardPreview.synthesisTier
              candidateApplied = true
            }
          }
          else if (ctx.campaignEnabled) {
            // `M13-1-FINAL P1-02`: Locate the EXACT winning pending node by `objectiveInstanceId` first (then by
            // target/title/predicate fingerprint), NEVER re-selecting a stalled earlier duplicate with the same `objectiveId`!
            const winnerInstId = winner.objectiveInstanceId?.trim()
            const winnerAdvanceJson = JSON.stringify(winner.objectiveSpec.advanceWhen)
            const winningPendingIdx = txTree.subgoals.findIndex(
              n => n.status === 'pending'
                && n.objectiveId === winner.goalId
                && (winnerInstId
                  ? n.objectiveInstanceId === winnerInstId
                  : (
                      (winner.targetFingerprint ? n.targetSceneKey === winner.targetFingerprint : true)
                      && n.title === winner.title
                      && JSON.stringify(n.advanceWhen) === winnerAdvanceJson
                    )),
            )
            if (winningPendingIdx >= 0) {
              for (let idx = 0; idx < winningPendingIdx; idx++) {
                const earlier = txTree.subgoals[idx]!
                if (earlier.status !== 'pending')
                  continue
                const earlierScope = earlier.leaseScopeKey ?? resolveCanonicalObjectiveSpecScopeKey({
                  spec: earlier,
                  prereqStateVersion: globalPrereqStateVersion,
                  worldlineMilestoneCount,
                })
                const hydratedEarlier = createLeaseHydratedObjectiveNode({
                  spec: earlier,
                  status: 'active',
                  stepIndex: cStepStage2,
                  objectiveInstanceId: earlier.objectiveInstanceId,
                  leaseScopeKey: earlierScope,
                  prereqStateVersion: globalPrereqStateVersion,
                  worldlineMilestoneCount,
                  leaseLedgerByScopeKey: txCampaignState.leaseLedgerByScopeKey,
                  existingNodesForScope: txTree.subgoals,
                })
                if (hydratedEarlier.status === 'abandoned')
                  txTree.subgoals[idx] = hydratedEarlier
              }
              const pendNode = txTree.subgoals[winningPendingIdx]!
              const pendScopeKey = pendNode.leaseScopeKey ?? resolveCanonicalObjectiveSpecScopeKey({
                spec: pendNode,
                prereqStateVersion: globalPrereqStateVersion,
                worldlineMilestoneCount,
              })
              const hydratedPend = createLeaseHydratedObjectiveNode({
                spec: pendNode,
                status: 'active',
                stepIndex: cStepStage2,
                objectiveInstanceId: pendNode.objectiveInstanceId,
                leaseScopeKey: pendScopeKey,
                prereqStateVersion: globalPrereqStateVersion,
                worldlineMilestoneCount,
                leaseLedgerByScopeKey: txCampaignState.leaseLedgerByScopeKey,
                existingNodesForScope: txTree.subgoals,
              })
              if (hydratedPend.status === 'active') {
                txTree.subgoals[winningPendingIdx] = hydratedPend
                txTree.revision += 1
                candidateActivateLinkedLeads = true
                candidateSynthId = hydratedPend.objectiveId
                candidateApplied = true
              }
            }
          }

          if (candidateApplied) {
            const syncedTx = syncCampaignAndLeadsWithActiveObjective({
              campaignEnabled: ctx.campaignEnabled,
              campaignState: txCampaignState,
              objectiveTree: txTree,
              leadLedger: txLeadLedger,
              activeLayer: txCampaignState.activeLayer,
              activateLinkedLeads: candidateActivateLinkedLeads,
              sceneKey: perceived.currentStableScope,
              stepIndex: cStepStage2,
              prereqStateVersion: winner.prereqStateVersion ?? globalPrereqStateVersion,
              worldlineMilestoneCount,
            })
            txCampaignState = syncedTx.campaignState
            txLeadLedger = syncedTx.leadLedger
            const activeNodesInTx = txTree.subgoals.filter(n => n.status === 'active')
            const txActiveNode = activeNodesInTx[0]
            const activeLeadsMismatch = Object.values(txLeadLedger.leads).some(
              l => l.status === 'active' && l.objectiveId !== txActiveNode?.objectiveId,
            )
            const coordIdMatches = !ctx.campaignEnabled || txCampaignState.activeGoalId === txActiveNode?.objectiveId
            if (activeNodesInTx.length <= 1 && !activeLeadsMismatch && coordIdMatches) {
              committedCampaignState = txCampaignState
              committedTree = txTree
              committedLeadLedger = txLeadLedger
              txSynthesizedObjId = candidateSynthId
              txSynthesisTier = candidateSynthTier
              txCommitted = true
              break
            }
          }

          // Candidate failed transactional hydration -> remove THIS exact candidate instance and continue to next priority candidate!
          const failedIdx = remainingCandidates.findIndex(
            c => c.layer === winner.layer
              && c.goalId === winner.goalId
              && c.reason === winner.reason
              && c.objectiveInstanceId === winner.objectiveInstanceId
              && c.taskSemanticKey === winner.taskSemanticKey
              && c.targetFingerprint === winner.targetFingerprint,
          )
          if (failedIdx < 0)
            break
          remainingCandidates = remainingCandidates.filter((_, idx) => idx !== failedIdx)
        }

        if (txCommitted) {
          ctx.campaignState = committedCampaignState
          ctx.objectiveTree = committedTree
          ctx.timelineMemory = {
            ...ctx.timelineMemory,
            leadLedger: committedLeadLedger,
          }
          if (txSynthesizedObjId)
            synthesizedObjectiveId = txSynthesizedObjId
          if (txSynthesisTier)
            synthesisTier = txSynthesisTier
        }
      }
      else if (ctx.goalMode === 'autonomous' && autonomousStandardPreview) {
        // Commit any non-synthesizing lead updates (e.g. suppressedLeadIds bookkeeping) cleanly
        ctx.objectiveTree = autonomousStandardPreview.objectiveTree
        ctx.timelineMemory = {
          ...ctx.timelineMemory,
          leadLedger: autonomousStandardPreview.leadLedger,
        }
      }
    }
    else if (ctx.logisticsEnabled) {
      const syncedLog = syncAndEvaluateRuntimeLogistics({
        logisticsState: ctx.logisticsState,
        stateGraph: ctx.stateGraph,
        placeMemory: ctx.placeMemory,
        observation,
        entityTable: ctx.entityTable,
        campaignState: ctx.campaignState,
        activeObjective: getActiveSubgoal(ctx.objectiveTree),
        currentNode: perceived.currentStableScope ?? perceived.beforeSpatialKey,
        stepIndex: cStepStage2,
        predicateCtx: stage2PredicateContext,
        observer: ctx.logisticsResourceObserver,
      })
      ctx.logisticsState = syncedLog.state
      ctx.lastLogisticsDecision = syncedLog.decision
      for (const chId of Object.keys(ctx.logisticsState.channels))
        ctx.observedLogisticsChannelIds.add(chId)
    }
  }

  const activeSubgoalForMrs = getActiveSubgoal(ctx.objectiveTree)
  const mrsStage2 = consumeReflectionMailboxAtStage2({
    state: ctx.reflectionState,
    stepIndex: ctx.campaignStepOffset + stepIndex,
    observation,
    sceneKey: perceived.currentStableScope,
    placeId: perceived.beforePlaceId,
    objectiveScore: evalState.objectiveScore,
    activeObjectiveId: activeSubgoalForMrs?.objectiveId,
    activeObjectiveInstanceId: activeSubgoalForMrs?.objectiveInstanceId,
    memoryLedger: ctx.memoryLedger,
  })
  if (ctx.reflectionState.mode === 'active') {
    // `R1-11` & `M13-1-R8 P1-10 C`: Register strictly campaign-monotonic `cStep` (`ctx.campaignStepOffset + stepIndex`)!
    ctx.memoryLedger = mrsStage2.persistedLedger
    ctx.registeredLocalProvenanceIds.add(`meta-reflection:s${ctx.campaignStepOffset + stepIndex}`)
  }
  if (mrsStage2.consumedScratchpadNote)
    ctx.pendingScratchpadNotes.push(mrsStage2.consumedScratchpadNote)

  const baseMemoryDigest = ctx.config.enableMemory
    ? queryMemoryDigest(mrsStage2.readableLedger, {
        activeKeywords,
        maxChars: ctx.tuning.budgets.maxMemoryDigestChars,
        preserveInsertionOrderWhenNoKeywords: isV1Prompt,
      })
    : 'Memory disabled for bare baseline.'

  let plannerReceipt: PlannerExecutionReceipt | undefined
  // `M13-1-R4 P1-02`: Freeze Directed Planner NOT ONLY while a preemption or suspended bookmark exists,
  // but ALSO whenever the currently active subgoal was resumed from a bookmark (`resumedFromBookmark === true`)
  // so Directed Planner can NEVER overwrite the last resumed frontier bookmark right after it pops!
  const preemptionOrBookmarkFreezeActive = ctx.campaignEnabled
    && (
      (ctx.campaignState.activeLayer !== undefined && ctx.campaignState.activeLayer !== 'standard_p0_p1_p2')
      || ctx.objectiveTree.subgoals.some(n => n.status === 'suspended')
      || synthesisTier === 'resumed_bookmark'
      || Boolean(getActiveSubgoal(ctx.objectiveTree)?.resumedFromBookmark)
    )
  if (
    isPromptModeV3OrNewer(ctx.tuning.promptMode)
    && ctx.goalMode !== 'autonomous'
    && !preemptionOrBookmarkFreezeActive
  ) {
    const plannerEntry = ctx.modelRegistry.resolveRole('planner')[0]
    if (plannerEntry) {
      const plannerPrereqVer = computePrerequisiteStateVersion(ctx.entityTable, undefined)
      const plannerWorldlineMsCount = Object.keys(ctx.campaignState.ratchet.worldlineProgress).length
      const planOut = await runDebouncedPlannerStage({
        stepIndex: ctx.campaignStepOffset + stepIndex,
        rootGoal: ctx.effectiveGoal,
        tree: ctx.objectiveTree,
        tuning: ctx.tuning,
        plannerAdapter: plannerEntry.implementation,
        plannerCallsUsed: ctx.plannerCalls,
        lastPlannerStep: ctx.lastPlannerStep,
        activeDiagnosis: ctx.activeDiagnosis,
        verificationStepsOnDiagnosis: ctx.verificationStepsOnDiagnosis,
        observation,
        currentSceneKey: perceived.currentStableScope,
        stateGraph: ctx.stateGraph,
        memoryDigest: baseMemoryDigest,
        requestId: `${ctx.sessionId}:s${ctx.campaignStepOffset + stepIndex}:planner`,
        leaseLedgerByScopeKey: ctx.campaignState.leaseLedgerByScopeKey,
        worldlineMilestoneCount: plannerWorldlineMsCount,
        prereqStateVersion: plannerPrereqVer,
      })
      if (planOut.receipt.triggered) {
        ctx.plannerCalls += 1
        ctx.lastPlannerStep = ctx.campaignStepOffset + stepIndex
        if (!planOut.receipt.accepted)
          ctx.plannerFallbacks += 1
        ctx.objectiveTree = ensureHydratedObjectiveTreeInstances(planOut.tree, ctx.campaignStepOffset + stepIndex)
        plannerReceipt = planOut.receipt
        // `M13-1-R5..R8 P1-02`: Route Planner replacement through the exact same unified cross-structure sync helper!
        if (planOut.receipt.accepted && ctx.campaignEnabled) {
          const syncedPlanner = syncCampaignAndLeadsWithActiveObjective({
            campaignEnabled: ctx.campaignEnabled,
            campaignState: ctx.campaignState,
            objectiveTree: ctx.objectiveTree,
            leadLedger: ctx.timelineMemory.leadLedger,
            activeLayer: 'standard_p0_p1_p2',
            activateLinkedLeads: true,
            sceneKey: perceived.currentStableScope,
            stepIndex: ctx.campaignStepOffset + stepIndex,
            prereqStateVersion: plannerPrereqVer,
            worldlineMilestoneCount: plannerWorldlineMsCount,
          })
          ctx.campaignState = syncedPlanner.campaignState
          ctx.timelineMemory = {
            ...ctx.timelineMemory,
            leadLedger: syncedPlanner.leadLedger,
          }
        }
      }
    }
  }

  // `R1-17` + `R2-17`: Exclude temporary `[Meta-Recovery Directive]` from `workingMemoryDigestBefore`
  // so offline SFT `sft_raw_turns.jsonl` stays 100% free of directive leakage; the live executor
  // receives `formatRecoveryOverlayInSlot` directly in Stage 4 `decideStage` (`loopAppendixBlocks`),
  // and `metaReflection.activeDirectiveLine` records the active directive cleanly for diagnostics!
  const appendixBlocks: string[] = []
  if (ctx.config.enableMemory && isPromptModeV3OrNewer(ctx.tuning.promptMode)) {
    const objBlock = formatObjectiveTreeInSlot(ctx.objectiveTree)
    if (objBlock)
      appendixBlocks.push(objBlock)
    const entityBlock = formatEntityTableDigest(ctx.entityTable)
    if (entityBlock)
      appendixBlocks.push(entityBlock)
  }
  if (ctx.config.enableMemory && isPromptModeV31OrNewer(ctx.tuning.promptMode)) {
    const leadBlock = formatLeadLedgerInSlot(ctx.timelineMemory.leadLedger)
    if (leadBlock)
      appendixBlocks.push(leadBlock)
    const narrativeSlot = formatTimelineNarrativeInSlot(ctx.timelineMemory)
    if (narrativeSlot)
      appendixBlocks.push(narrativeSlot)
    const metaBranchBlock = formatMetaBranchMemoryInSlot(ctx.metaBranchMemory)
    if (metaBranchBlock)
      appendixBlocks.push(metaBranchBlock)
    if (ctx.checkpoints.length > 0) {
      const cpList = ctx.checkpoints.slice(-4).map(c => `${c.slotId}(${c.label}${c.sceneKey ? ` @ ${c.sceneKey}` : ''})`).join(', ')
      appendixBlocks.push(`[Saved Checkpoints]: ${cpList}`)
    }
  }
  if (retrievedKnowledge.formattedBlock)
    appendixBlocks.push(retrievedKnowledge.formattedBlock)
  if (
    ctx.config.enableMemory
    && isPromptModeV32OrNewer(ctx.tuning.promptMode)
    && ctx.crossEpisodeMemoryMode !== 'off'
    && ctx.crossEpisodePriors
  ) {
    const priorSceneSig = resolveRuntimePriorSceneSignature(observation, perceived.currentStableScope ?? ctx.currentSceneKey)
    const priorQuery = queryCrossEpisodePriorsForPrompt(ctx.crossEpisodePriors, {
      mode: ctx.crossEpisodeMemoryMode,
      sceneSignature: priorSceneSig,
    })
    if (priorQuery.promptBlock)
      appendixBlocks.push(priorQuery.promptBlock)
  }
  if (isPromptModeV32OrNewer(ctx.tuning.promptMode) || ctx.campaignEnabled) {
    if (ctx.logisticsEnabled) {
      const logBlock = formatHomeostaticLogisticsPromptBlock(ctx.lastLogisticsDecision, ctx.logisticsState)
      if (logBlock)
        appendixBlocks.push(logBlock)
    }
    if (ctx.epistemicSupervisor) {
      const epBlock = formatEpistemicSandboxPromptBlock(
        ctx.epistemicSupervisor,
        ctx.timelineId,
        ctx.reflectionState.timelineEpoch,
      )
      if (epBlock)
        appendixBlocks.push(epBlock)
    }
  }
  const inSlotAppendices = appendixBlocks.join('\n')

  const workingMemoryDigestBefore = inSlotAppendices
    ? `${baseMemoryDigest}\n${inSlotAppendices}`
    : baseMemoryDigest

  const isV32Mode = isPromptModeV32OrNewer(ctx.tuning.promptMode)
  const isDiagnosisActive = !isV32Mode
    && ctx.config.enableDiagnostics
    && Boolean(ctx.activeDiagnosis)
    && (ctx.activeDiagnosis?.status === 'open' || ctx.activeDiagnosis?.status === 'checking')
  const openDiagnosisBefore = isDiagnosisActive && ctx.activeDiagnosis
    ? structuredClone(ctx.activeDiagnosis)
    : undefined

  return {
    evalState,
    terminatedEarly: false,
    activeKeywords,
    workingMemoryDigestBefore,
    ...(inSlotAppendices ? { inSlotAppendices } : {}),
    ...(retrievedKnowledge.formattedBlock ? { knowledgePackBlock: retrievedKnowledge.formattedBlock } : {}),
    ...(retrievedKnowledge.usedRuleIds.length > 0 ? { usedKnowledgeRuleIds: retrievedKnowledge.usedRuleIds } : {}),
    ...(plannerReceipt ? { plannerReceipt } : {}),
    ...(curatorReceipt ? { curatorReceipt } : {}),
    ...(synthesizedObjectiveId ? { synthesizedObjectiveId, synthesisTier } : {}),
    ...(awakenedLeadIds.length > 0 ? { awakenedLeadIds } : {}),
    openDiagnosisBefore,
  }
}

/**
 * Stage 3 (Route): Derives complexity signals from observation structure and
 * `RuntimeTuning` thresholds, selecting `short_circuit`, `tier1_direct`, or `tier2_escalated`.
 */
export function routeStage(
  ctx: AtomicSessionRuntimeContext,
  stepIndex: number,
  perceived: PerceivedStepBundle,
  evaluated: EvaluatedStepBundle,
): RoutedStepBundle {
  const { observation, isPixelObs } = perceived
  const { evalState } = evaluated

  const enabledAll = observation.elements.filter(el => !el.disabled)
  const enabledActionButtons = getEnabledActionButtons(observation, ctx.consequenceLexicon)
  const enabledDialogButtons = enabledActionButtons.filter(el => el.inDialog)
  const soleActionButton = findScopedSoleActionButton(observation, ctx.consequenceLexicon)
  const targetScore = evalState.targetObjectiveScore
  const addedCount = observation.diffFromPrevious?.addedElements.length ?? 0
  const removedCount = observation.diffFromPrevious?.removedElements.length ?? 0
  const changedCount = observation.diffFromPrevious?.changedElements.length ?? 0
  const diffMagnitude = addedCount + removedCount + changedCount
  const branchingLimit = ctx.tuning.routing.highBranchingThreshold
  const richBoardLimit = ctx.tuning.routing.richBoardThreshold

  const isFocusedSubMenu = !isPixelObs
    && stepIndex > 1
    && ctx.lastActionCategory === 'click'
    && addedCount >= 1
    && addedCount <= ctx.tuning.routing.focusedSubmenuMaxAdded
    && !observation.hasActiveDialog
    && !observation.hasCanvas

  const isV31Routing = isPromptModeV31OrNewer(ctx.tuning.promptMode)
  const isV32Routing = isPromptModeV32OrNewer(ctx.tuning.promptMode)
  const mixedCenterChoiceBlocks = (isV32Routing && observation.surfaceMode === 'mixed')
    ? (observation.layerV2?.ocrBlocks?.filter(b => b.zone === 'center_stage') ?? [])
    : []
  const hasMixedCenterChoice = mixedCenterChoiceBlocks.length >= 2
  const hasDomModal = !isPixelObs && observation.hasActiveDialog && enabledDialogButtons.length > 0
  const hasActionableModal = hasDomModal || hasMixedCenterChoice
  const dialogSig = hasDomModal
    ? enabledDialogButtons.map(b => b.name).join('|')
    : (hasMixedCenterChoice ? mixedCenterChoiceBlocks.map(b => b.text).join('|') : undefined)
  const hasV31NarrativeDecisionPrompt = isV31Routing && !isPixelObs && (
    enabledAll.some(el => !el.inNavigation && (el.role === 'textbox' || el.tag === 'input' || el.tag === 'textarea'))
    || (enabledAll.length === 0 && ctx.checkpoints.length > 0)
    || (enabledActionButtons.length >= 2 && ctx.runPolicy.checkpoint === 'exploration' && ctx.checkpoints.length === 0)
  )
  const routeToolDescriptors = isV32Routing ? ctx.toolRegistry.listToolDescriptors() : []
  const needsV32EvidenceCrossCheck = isV32Routing && shouldTriggerEvidenceCrossCheck({
    promptMode: ctx.tuning.promptMode,
    observation,
    enableMemory: ctx.config.enableMemory,
    stepIndex,
    currentSceneKey: perceived.currentStableScope ?? ctx.currentSceneKey,
    timelineMemory: ctx.timelineMemory,
    toolDescriptors: routeToolDescriptors,
    evalState,
    consequenceLexicon: ctx.consequenceLexicon,
    forbiddenTextPatterns: ctx.profile.safetyPolicy.forbiddenTextPatterns,
  })
  const modalNeedsThinking = (hasActionableModal && (stepIndex === 1 || dialogSig !== ctx.prevDialogSignature))
    || hasV31NarrativeDecisionPrompt
    || needsV32EvidenceCrossCheck

  let domCandidateCount = enabledAll.length
  let domGroupCount = enabledActionButtons.length >= branchingLimit ? 2 : 1
  if (!isPixelObs) {
    if (isFocusedSubMenu) {
      domCandidateCount = addedCount
      domGroupCount = 1
    }
    else if (hasActionableModal) {
      domCandidateCount = enabledDialogButtons.length
      domGroupCount = 1
    }
    else if (observation.hasActiveDialog && enabledDialogButtons.length === 0) {
      domCandidateCount = 0
      domGroupCount = 1
    }
    else if (
      stepIndex > 1
      && ctx.prevHadRichBoard
      && addedCount <= ctx.tuning.routing.richBoardSteadyMaxAdded
      && diffMagnitude <= ctx.tuning.routing.richBoardSteadyMaxDiff
    ) {
      domCandidateCount = Math.min(enabledActionButtons.length, ctx.tuning.routing.richBoardSteadyCandidateCap)
      domGroupCount = 1
    }
    else {
      domCandidateCount = enabledActionButtons.length
      domGroupCount = enabledActionButtons.length >= richBoardLimit ? 2 : 1
    }
  }

  const stepPixelDiff = observation.diffFromPrevious?.pixelDiffRatio ?? ctx.lastPixelDiffRatio
  const hasLargeVisualJump = isPixelObs
    && stepPixelDiff !== undefined
    && stepPixelDiff > ctx.tuning.perception.pixelSceneCutDiff
  const pixelWaitOnDark = isPixelObs && (
    Boolean(observation.frameMetrics?.isDarkFrame)
    || (observation.frameMetrics?.meanLuminance !== undefined && observation.frameMetrics.meanLuminance < ctx.tuning.perception.darkFrameLuminance)
  )

  const openDiagnosisActive = !isV32Routing && ctx.config.enableDiagnostics && Boolean(
    ctx.activeDiagnosis && (ctx.activeDiagnosis.status === 'open' || ctx.activeDiagnosis.status === 'checking'),
  )
  const excludedSkillIds = new Set<string>()
  if (!isV32Routing && ctx.activeDiagnosis) {
    for (const sig of ctx.activeDiagnosis.failedApproachSignatures) {
      if (sig.startsWith('run_macro:macro:'))
        excludedSkillIds.add(sig.slice('run_macro:macro:'.length))
      else if (sig.startsWith('target:macro:'))
        excludedSkillIds.add(sig.slice('target:macro:'.length))
    }
  }
  const homeostaticOrTerminalBypassBlocked = (ctx.campaignEnabled || ctx.logisticsEnabled || isV32Routing)
    && isHomeostaticOrTerminalBypassBlocked({
      activeLayer: ctx.campaignState.activeLayer,
      pendingPostDefeatReorg: ctx.campaignState.pendingPostDefeatReorg,
      pendingCampaignRecoveryFailureEvidence: ctx.pendingCampaignRecoveryFailureEvidence,
      lastLogisticsDecision: ctx.lastLogisticsDecision,
      entityTable: ctx.entityTable,
    })

  const matchedSkill = (
    !homeostaticOrTerminalBypassBlocked
    && isPromptModeV3OrNewer(ctx.tuning.promptMode)
    && ctx.config.enableShortCircuit
    && !openDiagnosisActive
  )
    ? findEligibleAutoSkill({
        registry: ctx.skillRegistry,
        predicateCtx: {
          observation,
          currentSceneKey: perceived.currentStableScope,
          evalState,
          consecutiveStableFrames: ctx.consecutiveStableFrames,
          entityTable: ctx.entityTable,
          stateGraph: ctx.stateGraph,
        },
        excludedSkillIds,
      })
    : undefined

  const obsBundle: AtomicSessionObs = {
    observation,
    soleActionButton: homeostaticOrTerminalBypassBlocked ? undefined : soleActionButton,
    ...(matchedSkill ? { matchedSkill } : {}),
    signals: {
      candidateCount: isPixelObs ? enabledAll.length : domCandidateCount,
      distinctTargetGroupCount: isPixelObs ? 1 : domGroupCount,
      hasModalChoice: modalNeedsThinking,
      initialOrientation: (isV31Routing ? ctx.totalLlmCalls === 0 : stepIndex === 1) && !ctx.config.alwaysThink && ctx.config.useModel,
      largeVisualTransition: hasLargeVisualJump,
      objectiveProgressRatio: evalState.objectiveScore !== undefined && targetScore !== undefined && targetScore > 0
        ? evalState.objectiveScore / targetScore
        : undefined,
      opponentProgressRatio: evalState.opponentObjectiveScore !== undefined && targetScore !== undefined && targetScore > 0
        ? evalState.opponentObjectiveScore / targetScore
        : undefined,
      openDiagnosisActive,
      lastStepParseFailed: ctx.lastStepParseFailed,
      lastStepUnexpectedEffect: ctx.pendingUnexpectedEffects.length > 0
        || (ctx.consecutiveNoChange > 0 && !pixelWaitOnDark)
        || (isV32Routing && ctx.config.enableDiagnostics && ctx.canonicalProgress.consecutiveNonProgressSteps >= 2 && !pixelWaitOnDark),
      recentActions: ctx.memoryLedger.recentActions.slice(-4).map(a => a.label),
    },
  }

  const recentLabelsForRoute = ctx.memoryLedger.recentActions.slice(-4).map(a => a.label)
  const tacticalTempo = (isV32Routing && !isPixelObs)
    ? resolveObservationTacticalTempo({
        observation,
        recentActionLabels: recentLabelsForRoute,
        explicitConsecutivePauseToggleSteps: ctx.consecutiveTempoToggleSteps,
      })
    : undefined

  let routing = selectDomainExecutionTier(ctx.tieredState, obsBundle, ctx.domainAdapter)
  if (homeostaticOrTerminalBypassBlocked) {
    if (routing.tier === 'short_circuit' || routing.tier === 'specialized' || (ctx.config.useModel && routing.tier === 'tier1_direct')) {
      routing = {
        tier: ctx.config.useModel ? 'tier2_escalated' : 'tier1_direct',
        enableThinking: Boolean(ctx.config.useModel),
        reason: `Homeostatic survival/resupply or terminal recovery preemption blocked ${routing.tier} bypass.`,
        ...(ctx.config.useModel
          ? {
              trigger: {
                kind: 'open_diagnosis' as const,
                mode: 'reactive' as const,
                detail: `Homeostatic/terminal preemption (${ctx.lastLogisticsDecision?.mode ?? ctx.campaignState.activeLayer ?? 'recovery'})`,
                recentActionSummaries: recentLabelsForRoute.slice(-3),
              },
            }
          : {}),
      }
    }
  }
  else if (
    tacticalTempo
    && ctx.config.useModel
    && routing.tier !== 'specialized'
  ) {
    const recTier = tacticalTempo.decision.recommendedRoutingTier
    if (
      tacticalTempo.decision.tempoMode === 'engage_tactical_pause'
      || tacticalTempo.decision.tempoMode === 'resume_clock_execution'
    ) {
      routing = {
        tier: 'tier1_direct',
        enableThinking: Boolean(ctx.config.alwaysThink),
        reason: `Tactical tempo (${tacticalTempo.decision.tempoMode}) requested immediate reflex clock control.`,
      }
    }
    else if (recTier === 'tier1_reflex' && !ctx.config.alwaysThink && routing.tier !== 'short_circuit') {
      routing = {
        ...routing,
        tier: 'tier1_direct',
        enableThinking: false,
      }
    }
    else if (recTier === 'tier2_deep' && routing.tier === 'tier1_direct') {
      routing = {
        tier: 'tier2_escalated',
        enableThinking: true,
        reason: 'Paused real-time tactical board escalated for multi-step deliberation.',
        trigger: {
          kind: 'high_branching',
          mode: 'proactive',
          detail: 'Paused real-time tactical deliberation',
          recentActionSummaries: recentLabelsForRoute.slice(-3),
        },
      }
    }
  }
  const effectiveTier = routing.tier === 'tier3_planner' ? 'tier2_escalated' : routing.tier
  const deliberationMode: DeliberationMode = (
    isV32Routing
    && ctx.config.useModel
    && effectiveTier !== 'short_circuit'
    && effectiveTier !== 'specialized'
  )
    ? resolveDeliberationMode({
        promptMode: ctx.tuning.promptMode,
        observation,
        enableThinking: routing.enableThinking,
        enableMemory: ctx.config.enableMemory,
        stepIndex,
        currentSceneKey: perceived.currentStableScope ?? ctx.currentSceneKey,
        timelineMemory: ctx.timelineMemory,
        toolDescriptors: routeToolDescriptors,
        evalState,
        consequenceLexicon: ctx.consequenceLexicon,
        forbiddenTextPatterns: ctx.profile.safetyPolicy.forbiddenTextPatterns,
      })
    : 'standard'

  return {
    enabledAll,
    enabledActionButtons,
    soleActionButton,
    ...(matchedSkill ? { matchedSkill } : {}),
    dialogSig,
    pixelWaitOnDark,
    obsBundle,
    routing,
    effectiveTier,
    deliberationMode,
    ...(tacticalTempo ? { tacticalTempoMode: tacticalTempo.decision.tempoMode } : {}),
    ...(tacticalTempo?.advisoryBlock ? { tacticalTempoAdvisory: tacticalTempo.advisoryBlock } : {}),
  }
}

/**
 * Stage 4 (Decide): Executes short-circuit selection, heuristic fallback, or the
 * bounded multi-turn model deliberation & dynamic read/write tool loop.
 */
export async function decideStage(
  ctx: AtomicSessionRuntimeContext,
  stepIndex: number,
  perceived: PerceivedStepBundle,
  evaluated: EvaluatedStepBundle,
  routed: RoutedStepBundle,
): Promise<DecidedStepBundle> {
  const { observation: initialStepObservation, dynamicToolsThisStep } = perceived
  let observation = initialStepObservation
  let isPixelObs = perceived.isPixelObs
  let beforePlaceId = perceived.beforePlaceId
  let { routing, effectiveTier, enabledActionButtons } = routed
  const { matchedSkill } = routed
  const isV1Prompt = ctx.tuning.promptMode === 'v1-sft-compat'
  const isV32Decide = isPromptModeV32OrNewer(ctx.tuning.promptMode)

  let chosenPayload: AtomicDecisionPayload | undefined
  let chosenRationale = routing.reason
  let chosenGoalStatus: AtomicProposal['goalStatus'] = 'in_progress'
  let chosenThought = ''
  let stepDeliberationMode: DeliberationMode = routed.deliberationMode
  let stepTacticalTempoMode: TacticalTempoMode | undefined = routed.tacticalTempoMode
  let stepLlmCalls = 0
  let stepExternalRequests = 0
  let stepAuditRejections = 0
  const stepMemoryNotes: AtomicAgentMemoryNote[] = []
  let parsedOk = true
  let alreadyArbitratedChosenPayload = false
  const scratchpad: string[] = [...ctx.pendingScratchpadNotes]
  ctx.pendingScratchpadNotes = []
  const stepLlmAttempts: AtomicRawLlmAttempt[] = []
  let recentActionsBefore = structuredClone(ctx.memoryLedger.recentActions)
  let registeredMacrosBefore = Object.values(ctx.memoryLedger.macros).map(m => ({
    macroId: m.macroId,
    name: m.name,
    description: m.description,
    stepCount: m.steps.length,
  }))

  let decisionOrigin: DecidedStepBundle['decisionOrigin'] = 'model'
  const buildFallbackPayload = (reasonOverride?: string) => {
    const picked = selectHeuristicAtomicAction({
      observation,
      diagnosis: (!isV32Decide && ctx.config.enableDiagnostics) ? ctx.activeDiagnosis : undefined,
      failedSignatures: isV32Decide ? [] : (ctx.activeDiagnosis?.failedApproachSignatures ?? []),
      recentTargets: ctx.memoryLedger.recentActions.map(a => a.targetKey),
      consequenceLexicon: ctx.consequenceLexicon,
      tuning: ctx.tuning,
    })
    const desc = describeAtomicActionTarget(picked.action, observation.elements)
    chosenPayload = {
      kind: 'act',
      action: picked.action,
      targetKey: desc.targetKey,
      summary: desc.summary,
    }
    chosenRationale = reasonOverride ?? picked.rationale
    decisionOrigin = 'heuristic_fallback'
  }

  if (routing.tier === 'specialized' && matchedSkill) {
    chosenPayload = {
      kind: 'run_macro',
      macroId: matchedSkill.spec.skillId,
      targetKey: `macro:${matchedSkill.spec.skillId}`,
      summary: `skill ${matchedSkill.spec.skillId}`,
    }
    chosenRationale = `Closed-loop skill router matched precondition for "${matchedSkill.spec.name}" (${matchedSkill.spec.skillId}).`
    decisionOrigin = 'skill'
  }
  else if (routing.tier === 'short_circuit' && routing.shortCircuitProposal) {
    chosenPayload = routing.shortCircuitProposal.action
    chosenRationale = routing.shortCircuitProposal.rationale
    decisionOrigin = 'short_circuit'
  }
  else if (!ctx.config.useModel || ctx.modelRegistry.resolveRole('strategist').length === 0) {
    buildFallbackPayload()
  }
  else {
    const modelEntry = ctx.modelRegistry.resolveRole('strategist')[0]!
    const turnZoomImages: string[] = []
    const seenReadToolCalls = new Set<string>()
    let currentEnableThinking = routing.enableThinking
    let reasonedThisTurn = false
    let didStateLocalLoopReprompt = false

    for (let loop = 0; loop <= ctx.config.maxToolCallsPerTurn; loop++) {
      const attemptEnableThinking = currentEnableThinking
      const validRefs = observation.elements.map(e => e.ref)
      const declaredKeys = (observation.availableKeys && observation.availableKeys.length > 0)
        ? observation.availableKeys
        : ctx.driver.capabilities?.declaredKeys
      const declaredKeySet = declaredKeys && declaredKeys.length > 0
        ? new Set(declaredKeys.map(k => k.trim().toLowerCase()))
        : undefined
      const cStepDecideLoop = ctx.campaignStepOffset + stepIndex
      const readableLoopLedger = getReadableLedgerForSupervisor({
        state: ctx.reflectionState,
        ledger: ctx.memoryLedger,
        stepIndex: cStepDecideLoop,
      })
      const baseLoopMemoryDigest = ctx.config.enableMemory
        ? queryMemoryDigest(readableLoopLedger, {
            activeKeywords: evaluated.activeKeywords,
            maxChars: ctx.tuning.budgets.maxMemoryDigestChars,
            preserveInsertionOrderWhenNoKeywords: isV1Prompt,
          })
        : 'Memory disabled for bare baseline.'
      const loopAppendixBlocks: string[] = []
      if (ctx.reflectionState.mode === 'active' && ctx.reflectionState.activeOverlay) {
        const activeDirective = formatRecoveryOverlayInSlot(ctx.reflectionState.activeOverlay, cStepDecideLoop)
        ctx.reflectionState.currentStepActiveDirectiveLine = activeDirective
        ctx.reflectionState.currentStepActiveOverlayId = ctx.reflectionState.activeOverlay.overlayId
        loopAppendixBlocks.push(activeDirective)
      }
      if (ctx.config.enableMemory && isPromptModeV3OrNewer(ctx.tuning.promptMode)) {
        const objBlock = formatObjectiveTreeInSlot(ctx.objectiveTree)
        if (objBlock)
          loopAppendixBlocks.push(objBlock)
        const entityBlock = formatEntityTableDigest(ctx.entityTable)
        if (entityBlock)
          loopAppendixBlocks.push(entityBlock)
      }
      if (ctx.config.enableMemory && isPromptModeV31OrNewer(ctx.tuning.promptMode)) {
        const leadBlock = formatLeadLedgerInSlot(ctx.timelineMemory.leadLedger)
        if (leadBlock)
          loopAppendixBlocks.push(leadBlock)
        const narrativeSlot = formatTimelineNarrativeInSlot(ctx.timelineMemory)
        if (narrativeSlot)
          loopAppendixBlocks.push(narrativeSlot)
        const metaBranchBlock = formatMetaBranchMemoryInSlot(ctx.metaBranchMemory)
        if (metaBranchBlock)
          loopAppendixBlocks.push(metaBranchBlock)
        if (ctx.checkpoints.length > 0) {
          const cpList = ctx.checkpoints.slice(-4).map(c => `${c.slotId}(${c.label}${c.sceneKey ? ` @ ${c.sceneKey}` : ''})`).join(', ')
          loopAppendixBlocks.push(`[Saved Checkpoints]: ${cpList}`)
        }
      }
      if (evaluated.knowledgePackBlock)
        loopAppendixBlocks.push(evaluated.knowledgePackBlock)
      const activeSceneForLoop = perceived.currentStableScope ?? ctx.currentSceneKey
      if (
        ctx.config.enableMemory
        && isV32Decide
        && ctx.crossEpisodeMemoryMode !== 'off'
        && ctx.crossEpisodePriors
      ) {
        const priorSceneSig = resolveRuntimePriorSceneSignature(observation, activeSceneForLoop)
        const priorQuery = queryCrossEpisodePriorsForPrompt(ctx.crossEpisodePriors, {
          mode: ctx.crossEpisodeMemoryMode,
          sceneSignature: priorSceneSig,
        })
        if (priorQuery.promptBlock)
          loopAppendixBlocks.push(priorQuery.promptBlock)
      }
      if (isV32Decide || ctx.campaignEnabled) {
        if (ctx.logisticsEnabled) {
          const logBlock = formatHomeostaticLogisticsPromptBlock(ctx.lastLogisticsDecision, ctx.logisticsState)
          if (logBlock)
            loopAppendixBlocks.push(logBlock)
        }
        if (ctx.epistemicSupervisor) {
          const epBlock = formatEpistemicSandboxPromptBlock(
            ctx.epistemicSupervisor,
            ctx.timelineId,
            ctx.reflectionState.timelineEpoch,
          )
          if (epBlock)
            loopAppendixBlocks.push(epBlock)
        }
      }
      if (isV32Decide && ctx.epistemicSupervisor) {
        const activeSubForEp = getActiveSubgoal(ctx.objectiveTree)
        const epGoalId = activeSubForEp?.objectiveId ?? ctx.campaignState.activeGoalId ?? `goal:${ctx.profile.gameId}`
        const epGoalInstanceId = activeSubForEp?.objectiveInstanceId ?? `inst:${epGoalId}`
        const isPreemptedForEp = isHomeostaticOrTerminalBypassBlocked({
          activeLayer: ctx.campaignState.activeLayer,
          pendingPostDefeatReorg: ctx.campaignState.pendingPostDefeatReorg,
          pendingCampaignRecoveryFailureEvidence: ctx.pendingCampaignRecoveryFailureEvidence,
          lastLogisticsDecision: ctx.lastLogisticsDecision,
          entityTable: ctx.entityTable,
        })
        const recentlyReflected = Boolean(
          ctx.reflectionState.currentStepConsumedVerdict
          || ctx.reflectionState.activeOverlay
          || (ctx.reflectionState.heartbeat.lastRequestStep > 0 && (cStepDecideLoop - ctx.reflectionState.heartbeat.lastRequestStep) <= 2),
        )
        const epAdvisory = buildEpistemicAdvisoryPromptBlock({
          promptMode: ctx.tuning.promptMode,
          runPolicy: ctx.runPolicy,
          epistemicSupervisor: ctx.epistemicSupervisor,
          hasSearchAdapter: Boolean(ctx.hasEpistemicSearchAdapter),
          hasMentorAdapter: Boolean(ctx.hasEpistemicMentorAdapter),
          timelineId: ctx.timelineId,
          timelineEpoch: ctx.reflectionState.timelineEpoch,
          stepIndex: cStepDecideLoop,
          goalId: epGoalId,
          goalInstanceId: epGoalInstanceId,
          frontierFingerprint: activeSceneForLoop,
          consecutiveNonProgressSteps: ctx.canonicalProgress.consecutiveNonProgressSteps,
          recentlyTriggeredReflection: recentlyReflected,
          isPreemptedBySurvivalOrLogisticsOrTerminal: isPreemptedForEp,
          isDarkFrame: Boolean(observation.frameMetrics?.isDarkFrame),
          isCaptureBlankCircuitOpen: ctx.epistemicSupervisor.sandbox.isBlankCaptureCircuitOpen(
            ctx.runPolicy.epistemic?.blankCaptureCircuitThreshold,
          ),
          scratchpad,
          lastExternalResearchStep: ctx.lastExternalResearchStep,
          isObstacleCooldownActive: (obstacleKey, curStep, cooldownSteps) => {
            const last = ctx.epistemicCooldownByObstacleKey.get(obstacleKey)
            return last !== undefined && (curStep - last) < cooldownSteps
          },
          getLocalProbeGoalInstanceId: attemptId => (attemptId ? ctx.epistemicLocalProbeGoalInstances.get(attemptId) : undefined),
        })
        if (epAdvisory)
          loopAppendixBlocks.push(epAdvisory)
      }
      if (isV32Decide) {
        const modalPanelState = detectGenericModalPanelState(observation)
        if (modalPanelState.advisoryLine)
          loopAppendixBlocks.push(modalPanelState.advisoryLine)
      }
      const memoryDigest = loopAppendixBlocks.length > 0
        ? `${baseLoopMemoryDigest}\n${loopAppendixBlocks.join('\n')}`
        : baseLoopMemoryDigest

      const includePlaceMemoryInPrompt = !isV32Decide || ctx.config.enableMemory
      const availableToolDescriptors = ctx.toolRegistry.listToolDescriptors()
      const loopNarrativeSearchCooling = isV32Decide && hasRecentNarrativeSearchExecution({
        stepIndex: cStepDecideLoop,
        currentSceneKey: activeSceneForLoop,
        surfaceHash: observation.surfaceHash,
        timelineMemory: ctx.timelineMemory,
        scratchpad,
      })
      const loopHasPriorNarrativeArchive = isV32Decide
        ? hasPriorStepNarrativeHistory(ctx.timelineMemory, cStepDecideLoop)
        : undefined
      const loopDeliberationMode: DeliberationMode = isV32Decide
        ? resolveDeliberationMode({
            promptMode: ctx.tuning.promptMode,
            observation,
            enableThinking: attemptEnableThinking,
            enableMemory: ctx.config.enableMemory,
            stepIndex: cStepDecideLoop,
            currentSceneKey: activeSceneForLoop,
            timelineMemory: ctx.timelineMemory,
            toolDescriptors: availableToolDescriptors,
            scratchpad,
            evalState: evaluated.evalState,
            consequenceLexicon: ctx.consequenceLexicon,
            forbiddenTextPatterns: ctx.profile.safetyPolicy.forbiddenTextPatterns,
          })
        : 'standard'
      const loopTacticalTempo = (isV32Decide && !isPixelObs)
        ? resolveObservationTacticalTempo({
            observation,
            recentActionLabels: ctx.memoryLedger.recentActions.slice(-4).map(a => a.label),
            explicitConsecutivePauseToggleSteps: ctx.consecutiveTempoToggleSteps,
          })
        : undefined
      if (loop === 0) {
        stepDeliberationMode = loopDeliberationMode
        stepTacticalTempoMode = loopTacticalTempo?.decision.tempoMode
      }
      const prompt = buildAtomicGameAgentPrompt({
        profile: ctx.profile,
        effectiveGoal: resolveEffectiveSessionGoal({
          profile: ctx.profile,
          knowledgePack: ctx.knowledgePack,
          runPolicy: ctx.runPolicy,
          promptMode: ctx.tuning.promptMode,
        }),
        toolDescriptors: availableToolDescriptors,
        observation,
        memoryDigest,
        scratchpad,
        diagnosis: (!isV32Decide && ctx.config.enableDiagnostics) ? ctx.activeDiagnosis : undefined,
        progressAdvisory: (isV32Decide && ctx.config.enableDiagnostics)
          ? formatCanonicalProgressAdvisory(ctx.canonicalProgress, observation, {
              capabilities: ctx.driver.capabilities,
            })
          : undefined,
        deliberationMode: isV32Decide ? loopDeliberationMode : undefined,
        tacticalTempoAdvisory: isV32Decide ? (loopTacticalTempo?.advisoryBlock || undefined) : undefined,
        narrativeSearchCoolingActive: isV32Decide ? loopNarrativeSearchCooling : undefined,
        hasPriorNarrativeArchive: loopHasPriorNarrativeArchive,
        escalationKind: routing.trigger?.kind,
        escalationDetail: routing.trigger?.detail,
        enableThinking: attemptEnableThinking,
        stepIndex,
        placeLocation: includePlaceMemoryInPrompt ? ctx.currentPlaceResult : undefined,
        placeAffordances: (includePlaceMemoryInPrompt && isPixelObs)
          ? formatVisualPlaceAffordances(ctx.placeMemory, beforePlaceId)
          : undefined,
        passiveTopologySummary: (
          includePlaceMemoryInPrompt
          && (ctx.tuning.promptMode === 'v2.1' || ctx.tuning.promptMode === 'v2.2' || isPromptModeV3OrNewer(ctx.tuning.promptMode))
          && isPixelObs
        )
          ? formatPassiveVisualPlaceTopology(ctx.placeMemory, {
              currentPlaceId: beforePlaceId,
              availableKeys: declaredKeys,
              minBlockedUnchangedCount: isPromptModeV31OrNewer(ctx.tuning.promptMode) ? 2 : 1,
              directionalOnly: isPromptModeV31OrNewer(ctx.tuning.promptMode),
            })
          : undefined,
        turnZoomImages,
        previousScreenshotBase64: ctx.previousFrameScreenshotBase64,
        previousFrameWasDark: ctx.previousFrameWasDark,
        tuning: ctx.tuning,
      })

      const scratchpadLineCountAtAttempt = scratchpad.length
      const zoomImagesCountAtAttempt = turnZoomImages.length
      const attemptTraceMeta = ctx.wantRawTrace
        ? buildAttemptContextTraceFields({
            prompt,
            enableThinking: attemptEnableThinking,
            zoomImagesCount: zoomImagesCountAtAttempt,
            scratchpadLineCount: scratchpadLineCountAtAttempt,
          })
        : undefined

      stepLlmCalls += 1
      ctx.totalLlmCalls += 1
      if (attemptEnableThinking) {
        ctx.thinkingCalls += 1
        reasonedThisTurn = true
      }

      const modelResult = await modelEntry.implementation.invoke({
        requestId: `${ctx.sessionId}:step-${stepIndex}:turn-${loop}`,
        role: 'strategist',
        input: prompt,
        metadata: {
          armId: ctx.arm,
          tier: effectiveTier,
          enableThinking: attemptEnableThinking,
          ...(isV32Decide ? { deliberationMode: loopDeliberationMode } : {}),
          stepIndex,
          observation,
          diagnosis: (!isV32Decide && ctx.config.enableDiagnostics) ? ctx.activeDiagnosis : undefined,
          toolDescriptors: availableToolDescriptors,
          scratchpad: [...scratchpad],
          tuningHash: ctx.tuningHash,
        },
      })

      const rawOutput = typeof modelResult.output === 'string'
        ? modelResult.output
        : JSON.stringify(modelResult.output)
      const parsed = parseAtomicAgentResponse(rawOutput, validRefs, {
        availableKeys: declaredKeys,
      })
      if (parsed.thought)
        chosenThought = parsed.thought

      if (!parsed.ok || !parsed.decision) {
        ctx.parseFailures += 1
        ctx.lastStepParseFailed = true
        if (ctx.wantRawTrace) {
          stepLlmAttempts.push({
            attemptIndex: stepLlmCalls,
            phase: 'parse_failed',
            enableThinking: attemptEnableThinking,
            systemPrompt: prompt.system,
            userPrompt: prompt.user,
            rawOutput,
            ...attemptTraceMeta,
            error: parsed.error,
            latencyMs: modelResult.latencyMs,
          })
        }
        const thoughtTail = parsed.thought
          ? ` Prior reasoning tail: "${parsed.thought.slice(-400).replace(/\s+/g, ' ').trim()}".`
          : ''
        const isUndeclaredKeyError = Boolean(parsed.error?.startsWith('Undeclared press_key'))
        scratchpad.push(
          isUndeclaredKeyError
            ? `Action contract error (${parsed.error})${thoughtTail} Output ONLY one strict valid JSON object now (no thinking/prose) using an allowed key.`
            : (parsed.thought && parsed.error?.includes('Empty JSON')
                ? `Previous thinking truncated before JSON.${thoughtTail} Output ONLY one strict valid JSON object now (no thinking/prose). Valid refs: [${validRefs.slice(0, 12).join(', ')}].`
                : `Previous output failed JSON parsing (${parsed.error}).${thoughtTail} Output ONLY one strict valid JSON object now (no thinking/prose). Valid refs: [${validRefs.slice(0, 12).join(', ')}].`),
        )
        currentEnableThinking = false
        if (loop === ctx.config.maxToolCallsPerTurn) {
          parsedOk = false
          buildFallbackPayload(`Fallback after parse failure: ${parsed.error}`)
        }
        continue
      }

      ctx.lastStepParseFailed = false

      if (parsed.decision.mode === 'tool_call') {
        const cap = parsed.decision.capability
        const resolvedExecForCheck = ctx.toolRegistry.resolveCapability(cap)[0]
        const isDisallowedCommitCap = DISALLOWED_DYNAMIC_TOOL_CAPABILITIES.has(cap)
          || (cap !== 'session.restore' && Boolean(resolvedExecForCheck?.manifest.sideEffects?.includes('surface.input')))
        if (isDisallowedCommitCap) {
          if (ctx.wantRawTrace) {
            stepLlmAttempts.push({
              attemptIndex: stepLlmCalls,
              phase: 'tool_blocked',
              enableThinking: attemptEnableThinking,
              systemPrompt: prompt.system,
              userPrompt: prompt.user,
              rawOutput,
              ...attemptTraceMeta,
              parsedMode: 'tool_call',
              parsedDecision: parsed.decision as unknown as Record<string, unknown>,
              toolCapability: cap,
              toolInput: parsed.decision.input,
              rejectionReasons: ['commit_tool_disallowed_in_tool_call'],
              latencyMs: modelResult.latencyMs,
            })
          }
          scratchpad.push(`Action commit capability "${cap}" is disallowed in mode="tool_call". Output mode="act" or mode="run_macro" directly.`)
          if (reasonedThisTurn)
            currentEnableThinking = false
          if (loop === ctx.config.maxToolCallsPerTurn)
            buildFallbackPayload('Tool budget exhausted after blocked commit tool_call; selected safe fallback action.')
          continue
        }

        const rawRegion = parsed.decision.input.region
        const hasValidRegion = Array.isArray(rawRegion)
          && rawRegion.length === 4
          && rawRegion.every(v => typeof v === 'number' && Number.isFinite(v))
        const isReadOnlyCap = Boolean(ctx.toolRegistry.resolveInspectCapability(cap)[0]?.implementation.inspect)
        const dedupKey = isReadOnlyCap ? buildReadToolDedupKey(cap, parsed.decision.input) : undefined

        if (cap === 'ui.screenshot' && !hasValidRegion && Boolean(observation.screenshotBase64)) {
          if (ctx.wantRawTrace) {
            stepLlmAttempts.push({
              attemptIndex: stepLlmCalls,
              phase: 'tool_blocked',
              enableThinking: attemptEnableThinking,
              systemPrompt: prompt.system,
              userPrompt: prompt.user,
              rawOutput,
              ...attemptTraceMeta,
              parsedMode: 'tool_call',
              parsedDecision: parsed.decision as unknown as Record<string, unknown>,
              toolCapability: cap,
              toolInput: parsed.decision.input,
              rejectionReasons: ['redundant_uncropped_screenshot'],
              latencyMs: modelResult.latencyMs,
            })
          }
          scratchpad.push('Full-frame screenshot is already attached; do not repeat un-cropped ui.screenshot without a zoom region [x1,y1,x2,y2]. Output mode="act" JSON now.')
          if (reasonedThisTurn)
            currentEnableThinking = false
          if (loop === ctx.config.maxToolCallsPerTurn)
            buildFallbackPayload('Tool budget exhausted; selected safe fallback action.')
          continue
        }

        if (dedupKey && seenReadToolCalls.has(dedupKey)) {
          if (ctx.wantRawTrace) {
            stepLlmAttempts.push({
              attemptIndex: stepLlmCalls,
              phase: 'tool_blocked',
              enableThinking: attemptEnableThinking,
              systemPrompt: prompt.system,
              userPrompt: prompt.user,
              rawOutput,
              ...attemptTraceMeta,
              parsedMode: 'tool_call',
              parsedDecision: parsed.decision as unknown as Record<string, unknown>,
              toolCapability: cap,
              toolInput: parsed.decision.input,
              rejectionReasons: ['duplicate_read_only_tool_call'],
              latencyMs: modelResult.latencyMs,
            })
          }
          scratchpad.push(`Duplicate read-only tool call (${cap}) blocked; use existing observations and output mode="act" JSON now.`)
          if (reasonedThisTurn)
            currentEnableThinking = false
          if (loop === ctx.config.maxToolCallsPerTurn)
            buildFallbackPayload('Tool budget exhausted; selected safe fallback action.')
          continue
        }

        if (dedupKey)
          seenReadToolCalls.add(dedupKey)
        dynamicToolsThisStep.push(cap)
        ctx.totalDynamicToolCalls += 1
        const cStepDecide = ctx.campaignStepOffset + stepIndex
        const toolOut = await invokeDynamicAtomicTool(
          ctx.toolRegistry,
          cap,
          parsed.decision.input,
          `${ctx.sessionId}:s${cStepDecide}:t${loop}`,
          observation,
          turnZoomImages,
          cStepDecide,
          {
            registeredIncidentIds: ctx.registeredIncidentIds,
            registeredHypothesisIds: ctx.issuedKernelHypothesisHandles,
            registeredRequestIds: ctx.registeredRequestIds,
            allocatedRequestHandles: ctx.allocatedRequestHandles,
            activeTimelineId: ctx.timelineId,
            resolveOpenIncidentId: () => ctx.resolveAuthoritativeOpenIncidentId?.(),
            allocateOpaqueHandle: ctx.allocateOpaqueHandle,
            evaluateEpistemicExecutionGate: ctx.evaluateEpistemicExecutionGate,
            tryAcquireEpistemicDispatchPermit: ctx.tryAcquireEpistemicDispatchPermit,
            onExternalResearchDispatched: (dispatchedStep) => {
              ctx.lastExternalResearchStep = dispatchedStep
            },
            onExternalToolInvoked: ({ capability: invokedCap, incidentId, requestId, status, hypothesisIds, rawHypothesisAliases }) => {
              // `M13-1-R5..FINAL P1-NEW-02`, `P1-09`, & `P0-02 A/B`: Skipped, failed, or contradicted external requests
              // NEVER enter `ctx.registeredRequestIds`, `ctx.kernelRequestRegistry`, or active/staged hypothesis flows!
              if (status === 'skipped' || status === 'failed' || status === 'contradicted')
                return
              stepExternalRequests += 1
              const effectiveHids = hypothesisIds
              const beforeEvidenceRef = `obs:${observation.surfaceHash}:s${cStepDecide}:before`
              ctx.trustedObservationEvidenceRefs.add(beforeEvidenceRef)
              const activeSubForStage = getActiveSubgoal(ctx.objectiveTree)
              const activeGoalIdForStage = activeSubForStage?.objectiveId
                ?? ctx.campaignState.activeGoalId
                ?? `blocked-goal-s${cStepDecide}`
              const activeGoalInstanceIdForStage = activeSubForStage?.objectiveInstanceId
              const resolvedGoalInstanceIdForStage = activeGoalInstanceIdForStage
                ?? `goal:${activeGoalIdForStage}:e${ctx.reflectionState.timelineEpoch}`
              const resolvedReqId = requestId ?? ctx.allocateOpaqueHandle('request', `${ctx.sessionId}:s${cStepDecide}:t${loop}`)
              ctx.registeredRequestIds.add(resolvedReqId)
              if (!ctx.kernelRequestRegistry.has(resolvedReqId)) {
                ctx.kernelRequestRegistry.set(resolvedReqId, Object.freeze({
                  requestId: resolvedReqId,
                  incidentId,
                  blockedGoalId: activeGoalIdForStage,
                  blockedGoalInstanceId: resolvedGoalInstanceIdForStage,
                  timelineId: ctx.timelineId,
                  timelineEpoch: ctx.reflectionState.timelineEpoch,
                  authorizedCapability: invokedCap,
                  requestedAtStep: cStepDecide,
                }))
              }
              for (const hid of effectiveHids) {
                ctx.knownExternalHypothesisIds.add(hid)
                ctx.activeExternalHypothesisIds.add(hid)
                const alias = rawHypothesisAliases.find(a => a.opaqueId === hid)
                if (alias?.rawExternalId && alias.rawExternalId !== hid)
                  ctx.knownExternalHypothesisIds.add(alias.rawExternalId)
                // `M13-1-R5 P1-09`: Match proofs STRICTLY against kernel-minted opaque handle `hid` — NEVER raw external aliases!
                const alreadyVerified = Object.values(ctx.verificationProofs).some(
                  p => p.hypothesisId === hid
                    && isValidKnowledgeVerificationProof(p, {
                      revokedProofIds: ctx.revokedProofIds,
                      revokedTimelineEpochs: ctx.revokedTimelineEpochs,
                      expectedDomainId: ctx.persistentDomainId,
                      runPolicy: ctx.runPolicy,
                    }),
                )
                if (!alreadyVerified) {
                  ctx.unverifiedHypothesisIds.add(hid)
                  if (alias?.rawExternalId && alias.rawExternalId !== hid)
                    ctx.unverifiedHypothesisIds.add(alias.rawExternalId)
                }
                if (!ctx.stagedExternalHypotheses.has(hid)) {
                  ctx.worldlineMutationSeq += 1
                  // `M13-1-R5 P0-02 B`: Do NOT auto-populate `targetPredicate` from the active subgoal's predicate
                  // for generic external adapters without their own hypothesis predicate!
                  ctx.stagedExternalHypotheses.set(hid, {
                    opaqueHypothesisId: hid,
                    ...(alias?.rawExternalId && alias.rawExternalId !== hid ? { originalExternalId: alias.rawExternalId } : {}),
                    incidentId,
                    requestId: resolvedReqId,
                    blockedGoalId: activeGoalIdForStage,
                    blockedGoalInstanceId: resolvedGoalInstanceIdForStage,
                    timelineId: ctx.timelineId,
                    stagedAtStep: cStepDecide,
                    stagedMutationSeq: ctx.worldlineMutationSeq,
                    timelineEpoch: ctx.reflectionState.timelineEpoch,
                    beforeEvidenceRef,
                    status: alreadyVerified ? 'verified' : 'unverified',
                  })
                }
              }
            },
          },
        )
        const restoreSucceeded = cap === 'session.restore'
          && !toolOut.startsWith('contradicted:')
          && !toolOut.startsWith('blocked:')
          && Boolean(ctx.latestPerceivedObservation)
        if (restoreSucceeded && ctx.latestPerceivedObservation) {
          // `R1-03` + `R2-12` + `V2-08`: Freeze the initial pre-restore `beforeScreenshotPath` ONCE so
          // offline prompt rendering can prove the exact pre-restore primary frame before refreshing onto the restored worldline!
          if (!perceived.hasRecordedPreRestoreBeforeShot) {
            perceived.preRestoreBeforeScreenshotPath = perceived.beforeScreenshotPath
            perceived.hasRecordedPreRestoreBeforeShot = true
          }
          observation = ctx.latestPerceivedObservation
          if (ctx.wantRawTrace && !observation.screenshotPath && ctx.driver.captureScreenshot) {
            const restoredShot = await ctx.driver.captureScreenshot(`step-${String(stepIndex).padStart(3, '0')}-restored-before`)
            observation.screenshotPath = restoredShot.path
          }
          isPixelObs = observation.surfaceMode === 'pixel'
          beforePlaceId = ctx.currentPlaceResult?.placeId
          perceived.observation = observation
          perceived.isPixelObs = isPixelObs
          perceived.beforePlaceId = beforePlaceId
          perceived.beforeScreenshotPath = observation.screenshotPath
          perceived.currentStableScope = ctx.currentSceneKey
          perceived.perceptionTrace = observation.layerV2?.perceptionTrace
          const restoredSpatialKey = resolveCanonicalSpatialLocationIdentity({
            observation,
            placeMemory: ctx.placeMemory,
            knownPlaceId: beforePlaceId,
            knownPlaceAmbiguous: ctx.currentPlaceResult?.status === 'ambiguous',
            tuning: ctx.tuning,
          })
          perceived.beforeSpatialKey = restoredSpatialKey
          ctx.trustedObservationEvidenceRefs.add(`obs:${observation.surfaceHash}:s${cStepDecide}:before`)
          for (const evRef of observation.evidenceRefs) {
            if (evRef.trim())
              ctx.trustedObservationEvidenceRefs.add(evRef.trim())
          }
          ingestObservedSemanticProbesIntoWorldState(ctx, observation, ctx.currentSceneKey, cStepDecide, 'before', restoredSpatialKey)
          ctx.entityTableBeforeStep = structuredClone(ctx.entityTable)
          if (ctx.logisticsEnabled) {
            const restoredLog = syncAndEvaluateRuntimeLogistics({
              logisticsState: ctx.logisticsState,
              stateGraph: ctx.stateGraph,
              placeMemory: ctx.placeMemory,
              observation,
              entityTable: ctx.entityTable,
              campaignState: ctx.campaignState,
              activeObjective: getActiveSubgoal(ctx.objectiveTree),
              currentNode: ctx.currentSceneKey ?? restoredSpatialKey,
              stepIndex: cStepDecide,
              observer: ctx.logisticsResourceObserver,
            })
            ctx.logisticsState = restoredLog.state
            ctx.lastLogisticsDecision = restoredLog.decision
            for (const chId of Object.keys(ctx.logisticsState.channels))
              ctx.observedLogisticsChannelIds.add(chId)
          }
          if (ctx.epistemicSupervisor && !ctx.epistemicBeforeObsId) {
            const restoredEpObsId = `obs:${observation.surfaceHash}:s${cStepDecide}:e${ctx.reflectionState.timelineEpoch}:r${ctx.restoresUsed}`
            ctx.epistemicBeforeObsId = restoredEpObsId
            ctx.epistemicSupervisor.sandbox.advanceTrustedStep(cStepDecide)
            ctx.epistemicSupervisor.sandbox.recordTrustedObservation(buildAuthoritativeObservationSnapshot({
              observation,
              entityTable: ctx.entityTable,
              currentSceneKey: ctx.currentSceneKey,
              timelineId: ctx.timelineId,
              timelineEpoch: ctx.reflectionState.timelineEpoch,
              stepIndex: cStepDecide,
              evidenceId: restoredEpObsId,
            }))
            ctx.epistemicStepObservedRecords[restoredEpObsId] = createTrustedObservedEvidenceFromSurface(observation, {
              evidenceId: restoredEpObsId,
              timelineId: ctx.timelineId,
              timelineEpoch: ctx.reflectionState.timelineEpoch,
              stepIndex: cStepDecide,
              obstacleContextTag: getActiveSubgoal(ctx.objectiveTree)?.objectiveId ?? ctx.campaignState.activeGoalId,
              allowedKeys: observation.availableKeys,
            })
          }
          ctx.previousFrameScreenshotBase64 = undefined
          ctx.previousFrameWasDark = false
          ctx.activeSanitizeContext = buildMemorySanitizeContext({
            observation,
            placeMemory: ctx.placeMemory,
            currentStableScope: ctx.currentSceneKey,
          })
          const restoredEvalState = ctx.customEvaluator
            ? ctx.customEvaluator(observation)
            : evaluateOfflineGameState(observation, ctx.profile.evaluator)
          evaluated.evalState = restoredEvalState
          // `V1-08`: Unconditionally sync `ctx.lastScore / ctx.lastOpponentScore` to the restored worldline
          // (including `undefined` so high scores from an abandoned branch never leak into the restored session!)
          ctx.lastScore = restoredEvalState.objectiveScore
          ctx.lastOpponentScore = restoredEvalState.opponentObjectiveScore
          evaluated.activeKeywords = isV1Prompt
            ? observation.elements.slice(0, 12).map(e => e.name).filter(Boolean)
            : buildActiveMemoryKeywords({
                goal: ctx.effectiveGoal,
                elementNames: observation.elements.slice(0, 12).map(e => e.name),
                visibleTexts: observation.visibleTextBlocks.slice(0, 6).map(b => b.text),
                placeId: beforePlaceId,
              })
          const restoredKnowledge = retrieveRelevantKnowledgeRules({
            pack: ctx.knowledgePack,
            runPolicy: ctx.runPolicy,
            observation,
            scenarioId: ctx.profile.scenarioId,
            activeGoal: ctx.effectiveGoal,
          })
          evaluated.knowledgePackBlock = restoredKnowledge.formattedBlock || undefined
          evaluated.usedKnowledgeRuleIds = restoredKnowledge.usedRuleIds.length > 0 ? restoredKnowledge.usedRuleIds : undefined
          const restoredReadableLedger = getReadableLedgerForSupervisor({
            state: ctx.reflectionState,
            ledger: ctx.memoryLedger,
            stepIndex: cStepDecide,
          })
          const restoredBaseDigest = ctx.config.enableMemory
            ? queryMemoryDigest(restoredReadableLedger, {
                activeKeywords: evaluated.activeKeywords,
                maxChars: ctx.tuning.budgets.maxMemoryDigestChars,
                preserveInsertionOrderWhenNoKeywords: isV1Prompt,
              })
            : 'Memory disabled for bare baseline.'
          const restoredAppendices: string[] = []
          if (ctx.config.enableMemory && isPromptModeV3OrNewer(ctx.tuning.promptMode)) {
            const objBlock = formatObjectiveTreeInSlot(ctx.objectiveTree)
            if (objBlock)
              restoredAppendices.push(objBlock)
            const entityBlock = formatEntityTableDigest(ctx.entityTable)
            if (entityBlock)
              restoredAppendices.push(entityBlock)
          }
          if (ctx.config.enableMemory && isPromptModeV31OrNewer(ctx.tuning.promptMode)) {
            const leadBlock = formatLeadLedgerInSlot(ctx.timelineMemory.leadLedger)
            if (leadBlock)
              restoredAppendices.push(leadBlock)
            const narrativeSlot = formatTimelineNarrativeInSlot(ctx.timelineMemory)
            if (narrativeSlot)
              restoredAppendices.push(narrativeSlot)
            const metaBranchBlock = formatMetaBranchMemoryInSlot(ctx.metaBranchMemory)
            if (metaBranchBlock)
              restoredAppendices.push(metaBranchBlock)
            if (ctx.checkpoints.length > 0) {
              const cpList = ctx.checkpoints.slice(-4).map(c => `${c.slotId}(${c.label}${c.sceneKey ? ` @ ${c.sceneKey}` : ''})`).join(', ')
              restoredAppendices.push(`[Saved Checkpoints]: ${cpList}`)
            }
          }
          if (restoredKnowledge.formattedBlock)
            restoredAppendices.push(restoredKnowledge.formattedBlock)
          evaluated.inSlotAppendices = restoredAppendices.length > 0 ? restoredAppendices.join('\n') : undefined
          evaluated.workingMemoryDigestBefore = evaluated.inSlotAppendices
            ? `${restoredBaseDigest}\n${evaluated.inSlotAppendices}`
            : restoredBaseDigest
          const restoredDiagActive = !isV32Decide
            && ctx.config.enableDiagnostics
            && Boolean(ctx.activeDiagnosis)
            && (ctx.activeDiagnosis?.status === 'open' || ctx.activeDiagnosis?.status === 'checking')
          evaluated.openDiagnosisBefore = restoredDiagActive && ctx.activeDiagnosis
            ? structuredClone(ctx.activeDiagnosis)
            : undefined
          recentActionsBefore = structuredClone(ctx.memoryLedger.recentActions)
          registeredMacrosBefore = Object.values(ctx.memoryLedger.macros).map(m => ({
            macroId: m.macroId,
            name: m.name,
            description: m.description,
            stepCount: m.steps.length,
          }))
          if (ctx.reflectionState.mode !== 'off') {
            ctx.reflectionState.currentStepSketch = buildSemanticObservationSketch({
              observation,
              stepIndex: cStepDecide,
              timelineEpoch: ctx.reflectionState.timelineEpoch,
              sceneKey: ctx.currentSceneKey,
              placeId: beforePlaceId,
              objectiveScore: restoredEvalState.objectiveScore,
            })
          }
          // `V1-08`: Re-run Stage 3 `routeStage` on the restored worldline so `routed`, `routing`,
          // `effectiveTier`, `enabledActionButtons`, and `currentEnableThinking` reflect the restored branch!
          const refreshedRoute = routeStage(ctx, stepIndex, perceived, evaluated)
          Object.assign(routed, refreshedRoute, {
            matchedSkill: refreshedRoute.matchedSkill,
          })
          routing = refreshedRoute.routing
          effectiveTier = refreshedRoute.effectiveTier
          enabledActionButtons = refreshedRoute.enabledActionButtons
          stepDeliberationMode = refreshedRoute.deliberationMode
          currentEnableThinking = routing.enableThinking
          chosenThought = ''
          reasonedThisTurn = false
          didStateLocalLoopReprompt = false
          seenReadToolCalls.clear()
          turnZoomImages.length = 0
          stepMemoryNotes.length = 0
          scratchpad.length = 0
        }
        if (ctx.wantRawTrace) {
          stepLlmAttempts.push({
            attemptIndex: stepLlmCalls,
            phase: 'tool_call',
            enableThinking: attemptEnableThinking,
            systemPrompt: prompt.system,
            userPrompt: prompt.user,
            rawOutput,
            ...attemptTraceMeta,
            parsedMode: 'tool_call',
            parsedDecision: parsed.decision as unknown as Record<string, unknown>,
            toolCapability: cap,
            toolInput: parsed.decision.input,
            toolOutputSummary: toolOut.slice(0, 2400),
            latencyMs: modelResult.latencyMs,
          })
        }
        scratchpad.push(`Tool [${cap}] => ${toolOut}`)
        // `P1-02`: Gate cooldown state writes strictly on `isV32Decide` so `v3.1` `timelineMemorySnapshot` stays 100% byte-frozen!
        const rawSearchQuery = typeof parsed.decision.input.query === 'string'
          ? parsed.decision.input.query.trim()
          : ''
        if (
          isV32Decide
          && cap === 'memory.search_narrative'
          && rawSearchQuery.length > 0
          && !toolOut.startsWith('blocked:')
          && !toolOut.startsWith('contradicted:')
          && !toolOut.startsWith('error:')
        ) {
          const activeSceneForSearch = (perceived.currentStableScope ?? ctx.currentSceneKey)?.trim() || undefined
          ctx.timelineMemory = {
            ...ctx.timelineMemory,
            lastNarrativeSearchStep: cStepDecide,
            lastNarrativeSearchSceneKey: activeSceneForSearch,
            lastNarrativeSearchSurfaceHash: observation.surfaceHash,
          }
        }
        // `P1-F1-02` (`V1-08`) + `M13-Int-FINAL P0-03`: Only allow immediate deterministic execution
        // after mid-step `session.restore` when the restored worldline is non-terminal AND NOT under
        // homeostatic/survival/terminal preemption!
        const restoredSafeForDeterministicBypass = restoreSucceeded
          && !evaluated.evalState.isTerminal
          && !isHomeostaticOrTerminalBypassBlocked({
            activeLayer: ctx.campaignState.activeLayer,
            pendingPostDefeatReorg: ctx.campaignState.pendingPostDefeatReorg,
            pendingCampaignRecoveryFailureEvidence: ctx.pendingCampaignRecoveryFailureEvidence,
            lastLogisticsDecision: ctx.lastLogisticsDecision,
            entityTable: ctx.entityTable,
          })
        if (restoredSafeForDeterministicBypass) {
          if (routing.tier === 'specialized' && routed.matchedSkill) {
            chosenPayload = {
              kind: 'run_macro',
              macroId: routed.matchedSkill.spec.skillId,
              targetKey: `macro:${routed.matchedSkill.spec.skillId}`,
              summary: `skill ${routed.matchedSkill.spec.skillId}`,
            }
            chosenRationale = `Closed-loop skill router matched precondition for "${routed.matchedSkill.spec.name}" (${routed.matchedSkill.spec.skillId}).`
            decisionOrigin = 'skill'
            break
          }
          if (routing.tier === 'short_circuit' && routing.shortCircuitProposal) {
            chosenPayload = routing.shortCircuitProposal.action
            chosenRationale = routing.shortCircuitProposal.rationale
            decisionOrigin = 'short_circuit'
            break
          }
        }
        if (cap === 'ui.ocr') {
          const jsonIdx = toolOut.indexOf('{')
          if (jsonIdx >= 0) {
            try {
              const parsedOcr = JSON.parse(toolOut.slice(jsonIdx)) as { rawText?: string }
              if (typeof parsedOcr.rawText === 'string' && parsedOcr.rawText.trim().length >= 2) {
                ctx.narrativeLog = appendNarrativeEvidence(ctx.narrativeLog, {
                  stepIndex: cStepDecide,
                  source: 'ocr_tool',
                  text: parsedOcr.rawText,
                })
              }
            }
            catch {
              // Ignore non-JSON OCR summary text
            }
          }
        }
        if (isReadOnlyCap && reasonedThisTurn && (isV32Decide || !ctx.config.enableDiagnostics || ctx.activeDiagnosis?.status !== 'open'))
          currentEnableThinking = false
        if (loop === ctx.config.maxToolCallsPerTurn)
          buildFallbackPayload('Tool budget exhausted; selected safe fallback action.')
        continue
      }

      let payloadCandidate: AtomicDecisionPayload
      let candidateSigs: string[]
      if (parsed.decision.mode === 'run_macro') {
        const macro = ctx.memoryLedger.macros[parsed.decision.macroId]
        const skillEntry = !macro ? ctx.skillRegistry.skills[parsed.decision.macroId] : undefined
        const resolvedId = macro?.macroId ?? skillEntry?.spec.skillId
        const resolvedName = macro?.name ?? skillEntry?.spec.name
        const resolvedSteps = macro?.steps ?? skillEntry?.spec.steps
        if (!resolvedId || !resolvedName || !resolvedSteps) {
          if (ctx.wantRawTrace) {
            stepLlmAttempts.push({
              attemptIndex: stepLlmCalls,
              phase: 'parse_failed',
              enableThinking: attemptEnableThinking,
              systemPrompt: prompt.system,
              userPrompt: prompt.user,
              rawOutput,
              ...attemptTraceMeta,
              parsedMode: 'run_macro',
              parsedDecision: parsed.decision as unknown as Record<string, unknown>,
              error: `Unknown macroId "${parsed.decision.macroId}"`,
              latencyMs: modelResult.latencyMs,
            })
          }
          const registeredIds = [...new Set([...Object.keys(ctx.memoryLedger.macros), ...Object.keys(ctx.skillRegistry.skills)])]
          scratchpad.push(`Unknown macroId "${parsed.decision.macroId}". Registered macros: [${registeredIds.join(', ') || 'none'}]. Either register it via memory.register_macro or issue mode="act".`)
          if (loop === ctx.config.maxToolCallsPerTurn)
            buildFallbackPayload(`Fallback after unknown macroId "${parsed.decision.macroId}"`)
          continue
        }
        const badMacroKeyStep = declaredKeySet
          ? resolvedSteps.find(s => s.op === 'press_key' && (!s.key || !declaredKeySet.has(s.key.trim().toLowerCase())))
          : undefined
        if (badMacroKeyStep && declaredKeys) {
          ctx.parseFailures += 1
          ctx.lastStepParseFailed = true
          const macroErr = `Macro "${resolvedId}" uses undeclared press_key "${badMacroKeyStep.key ?? ''}". Allowed keys: [${declaredKeys.join(', ')}].`
          if (ctx.wantRawTrace) {
            stepLlmAttempts.push({
              attemptIndex: stepLlmCalls,
              phase: 'parse_failed',
              enableThinking: attemptEnableThinking,
              systemPrompt: prompt.system,
              userPrompt: prompt.user,
              rawOutput,
              ...attemptTraceMeta,
              parsedMode: 'run_macro',
              parsedDecision: parsed.decision as unknown as Record<string, unknown>,
              error: macroErr,
              latencyMs: modelResult.latencyMs,
            })
          }
          scratchpad.push(`Action contract error (${macroErr}) Issue mode="act" using an allowed key.`)
          currentEnableThinking = false
          if (loop === ctx.config.maxToolCallsPerTurn) {
            parsedOk = false
            buildFallbackPayload(`Fallback after macro undeclared key: ${macroErr}`)
          }
          continue
        }
        payloadCandidate = {
          kind: 'run_macro',
          macroId: resolvedId,
          targetKey: resolvedName,
          summary: `run_macro ${resolvedId}`,
        }
        candidateSigs = buildAtomicApproachSignatures({
          op: 'run_macro',
          targetKey: resolvedName,
          macroId: resolvedId,
        })
      }
      else {
        const effectiveAction = resolveImplicitSoleTextboxAction(parsed.decision.action, observation.elements)
        const desc = describeAtomicActionTarget(effectiveAction, observation.elements)
        payloadCandidate = {
          kind: 'act',
          action: effectiveAction,
          targetKey: desc.targetKey,
          summary: desc.summary,
        }
        candidateSigs = buildAtomicApproachSignatures({
          op: effectiveAction.op,
          targetKey: desc.targetKey,
        })
      }

      if (
        !isV32Decide
        && ctx.config.enableDiagnostics
        && ctx.activeDiagnosis
        && (ctx.activeDiagnosis.status === 'open' || ctx.activeDiagnosis.status === 'checking')
      ) {
        const hasAlternativeNonNavButton = enabledActionButtons.some((el) => {
          if (!isSafeFallbackDomElement(el, ctx.tuning.perception.navHeaderSafeTopPx))
            return false
          const elSigs = buildAtomicApproachSignatures({ op: 'click', targetKey: el.name || el.ref })
          return !elSigs.some(sig => ctx.activeDiagnosis!.failedApproachSignatures.includes(sig))
        })
        const shouldEnforceAudit = ctx.activeDiagnosis.status === 'open'
          || hasAlternativeNonNavButton
          || Boolean(observation.availableKeys?.length)
          || observation.hasCanvas
        const auditResult = shouldEnforceAudit
          ? evaluateDiagnosticDecisionAudit(ctx.activeDiagnosis, {
              decisionAudit: parsed.decision.decisionAudit,
              candidateApproachSignatures: candidateSigs,
            })
          : { allowed: true, reasons: [] }
        if (!auditResult.allowed) {
          ctx.auditRejections += 1
          stepAuditRejections += 1
          if (ctx.wantRawTrace) {
            stepLlmAttempts.push({
              attemptIndex: stepLlmCalls,
              phase: 'audit_rejected',
              enableThinking: attemptEnableThinking,
              systemPrompt: prompt.system,
              userPrompt: prompt.user,
              rawOutput,
              ...attemptTraceMeta,
              parsedMode: parsed.decision.mode,
              parsedDecision: parsed.decision as unknown as Record<string, unknown>,
              rejectionReasons: [...auditResult.reasons],
              latencyMs: modelResult.latencyMs,
            })
          }
          scratchpad.push(
            `Audit rejected (${auditResult.reasons.join('; ')}). Forbidden signatures: [${ctx.activeDiagnosis.failedApproachSignatures.join(', ')}]. Provide valid decisionAudit with changedApproach=true and a DIFFERENT target/op.`,
          )
          currentEnableThinking = true
          if (loop >= ctx.config.maxToolCallsPerTurn - 1) {
            buildFallbackPayload()
            chosenRationale = `Audit-enforced switch to ${chosenPayload!.summary} after failed approach rejection.`
            chosenGoalStatus = parsed.decision.goalStatus
            break
          }
          continue
        }
      }

      let mrsDiscardNotesOnModelAccept = false
      let mrsForceInProgressOnModelAccept = false
      if (ctx.reflectionState.mode === 'active') {
        const mrsArb = arbitrateProposalWithSupervisor({
          state: ctx.reflectionState,
          proposedPayload: payloadCandidate,
          proposedMemoryNotesCount: parsed.decision.memoryNotes.length,
          observation,
          stepIndex: cStepDecideLoop,
          consequenceLexicon: ctx.consequenceLexicon,
          tuning: ctx.tuning,
        })
        mrsDiscardNotesOnModelAccept = mrsArb.discardProposedStrategyNotes
        mrsForceInProgressOnModelAccept = mrsArb.forceGoalStatusInProgress
        if (mrsArb.chosenPayload !== payloadCandidate) {
          alreadyArbitratedChosenPayload = true
          if (ctx.wantRawTrace) {
            stepLlmAttempts.push({
              attemptIndex: stepLlmCalls,
              phase: 'audit_rejected',
              enableThinking: attemptEnableThinking,
              systemPrompt: prompt.system,
              userPrompt: prompt.user,
              rawOutput,
              ...attemptTraceMeta,
              parsedMode: parsed.decision.mode,
              parsedDecision: parsed.decision as unknown as Record<string, unknown>,
              rejectionReasons: ['mrs_decision_edge_cooling_redirect'],
              latencyMs: modelResult.latencyMs,
            })
          }
          chosenPayload = mrsArb.chosenPayload
          chosenRationale = mrsArb.rationalePrefix
            ? `${mrsArb.rationalePrefix} ${parsed.decision.rationale}`
            : parsed.decision.rationale
          chosenGoalStatus = mrsArb.forceGoalStatusInProgress ? 'in_progress' : parsed.decision.goalStatus
          if (!mrsArb.discardProposedStrategyNotes)
            stepMemoryNotes.push(...parsed.decision.memoryNotes)
          break
        }
      }

      const hasDedicatedReflector = ctx.reflectionState.mode === 'active'
        && ctx.modelRegistry.resolveRole('reflector').length > 0
      if (
        isV32Decide
        && ctx.config.enableDiagnostics
        && !hasDedicatedReflector
        && !ctx.reflectionState.activeOverlay
        && ctx.reflectionState.coolingRules.length === 0
        && ctx.canonicalProgress.consecutiveNonProgressSteps >= 6
        && !observation.frameMetrics?.isDarkFrame
        && payloadCandidate.targetKey
      ) {
        const localExhausted = getExhaustedActionsForObservation(ctx.canonicalProgress, observation, isPixelObs, 3)
        if (localExhausted.exhaustedTargetKeys.has(payloadCandidate.targetKey)) {
          const pureCanvasKeyboardCapable = !isPixelObs
            && isPureCanvasSurfaceObservation(observation)
            && Boolean(ctx.driver.capabilities?.inputModes?.includes('keyboard'))
            && !(declaredKeys && declaredKeys.length > 0)
          const untriedCanvasKeyboardAlternatives = pureCanvasKeyboardCapable
            ? DEFAULT_CANVAS_KEYBOARD_EXPLORATION_KEYS
                .filter(k => !localExhausted.exhaustedTargetKeys.has(`key:${k}`))
                .map(k => `press_key ${k}`)
            : []
          const domButtonAlternatives = isPixelObs
            ? localExhausted.untriedKeyCandidates
            : enabledActionButtons
                .filter(el => isSafeFallbackDomElement(el, ctx.tuning.perception.navHeaderSafeTopPx))
                .map(el => el.name || el.ref)
                .filter(label => !localExhausted.exhaustedTargetKeys.has(label))
          const remainingAlternatives = [
            ...domButtonAlternatives,
            ...untriedCanvasKeyboardAlternatives,
          ]
          if (remainingAlternatives.length > 0) {
            if (!didStateLocalLoopReprompt && loop < ctx.config.maxToolCallsPerTurn) {
              // `V1-09`: Record the rejected exhausted-action model call in `stepLlmAttempts` BEFORE `continue`
              // so `stepTrace.llmCalls === rawTurn.llmAttempts.length` and offline replay never shifts attempt indices!
              if (ctx.wantRawTrace) {
                stepLlmAttempts.push({
                  attemptIndex: stepLlmCalls,
                  phase: 'audit_rejected',
                  enableThinking: attemptEnableThinking,
                  systemPrompt: prompt.system,
                  userPrompt: prompt.user,
                  rawOutput,
                  ...attemptTraceMeta,
                  parsedMode: parsed.decision.mode,
                  parsedDecision: parsed.decision as unknown as Record<string, unknown>,
                  rejectionReasons: ['state_local_exhausted_reprompt'],
                  latencyMs: modelResult.latencyMs,
                })
              }
              didStateLocalLoopReprompt = true
              currentEnableThinking = true
              scratchpad.push(
                `State-Local Loop Feedback: "${payloadCandidate.summary}" has already produced 0 net progression >= 3 times at this exact screen state across ${ctx.canonicalProgress.consecutiveNonProgressSteps} stagnant steps. Select one of the remaining options at this state: [${remainingAlternatives.slice(0, 6).join(', ')}].`,
              )
              continue
            }
            if (ctx.wantRawTrace) {
              stepLlmAttempts.push({
                attemptIndex: stepLlmCalls,
                phase: 'audit_rejected',
                enableThinking: attemptEnableThinking,
                systemPrompt: prompt.system,
                userPrompt: prompt.user,
                rawOutput,
                ...attemptTraceMeta,
                parsedMode: parsed.decision.mode,
                parsedDecision: parsed.decision as unknown as Record<string, unknown>,
                rejectionReasons: ['state_local_exhausted_nudge_override'],
                latencyMs: modelResult.latencyMs,
              })
            }
            const preferCanvasKeyboardFallback = pureCanvasKeyboardCapable
              && payloadCandidate.kind === 'act'
              && payloadCandidate.action.op === 'click'
              && (
                domButtonAlternatives.length === 0
                || (ctx.canonicalProgress.consecutivePointerNoProgressSteps ?? 0) >= 3
              )
            const nudged = selectHeuristicAtomicAction({
              observation,
              failedSignatures: localExhausted.targetSignatures,
              recentTargets: ctx.memoryLedger.recentActions.map(a => a.targetKey),
              consequenceLexicon: ctx.consequenceLexicon,
              tuning: ctx.tuning,
              preferCanvasKeyboardFallback,
            })
            const nudgedDesc = describeAtomicActionTarget(nudged.action, observation.elements)
            chosenPayload = {
              kind: 'act',
              action: nudged.action,
              targetKey: nudgedDesc.targetKey,
              summary: nudgedDesc.summary,
            }
            chosenRationale = `State-local dead-loop nudge to ${nudgedDesc.summary} after ${ctx.canonicalProgress.consecutiveNonProgressSteps} stagnant steps at identical local state.`
            chosenGoalStatus = 'in_progress'
            decisionOrigin = 'state_local_nudge'
            break
          }
        }
      }

      alreadyArbitratedChosenPayload = true
      if (ctx.wantRawTrace) {
        stepLlmAttempts.push({
          attemptIndex: stepLlmCalls,
          phase: parsed.decision.mode === 'run_macro' ? 'accepted_macro' : 'accepted_act',
          enableThinking: attemptEnableThinking,
          systemPrompt: prompt.system,
          userPrompt: prompt.user,
          rawOutput,
          ...attemptTraceMeta,
          parsedMode: parsed.decision.mode,
          parsedDecision: parsed.decision as unknown as Record<string, unknown>,
          latencyMs: modelResult.latencyMs,
        })
      }
      chosenPayload = payloadCandidate
      chosenRationale = parsed.decision.rationale
      chosenGoalStatus = mrsForceInProgressOnModelAccept ? 'in_progress' : parsed.decision.goalStatus
      decisionOrigin = 'model'
      if (!mrsDiscardNotesOnModelAccept)
        stepMemoryNotes.push(...parsed.decision.memoryNotes)
      break
    }
  }

  if (!chosenPayload)
    buildFallbackPayload()

  // `R1-07`: Ensure heuristic fallback, state-local nudge, specialized skill, and short-circuit exits
  // also pass through supervisor cooling arbitration once before leaving Stage 4!
  if (!alreadyArbitratedChosenPayload && ctx.reflectionState.mode === 'active' && chosenPayload) {
    const exitArb = arbitrateProposalWithSupervisor({
      state: ctx.reflectionState,
      proposedPayload: chosenPayload,
      proposedMemoryNotesCount: stepMemoryNotes.length,
      observation,
      stepIndex: ctx.campaignStepOffset + stepIndex,
      consequenceLexicon: ctx.consequenceLexicon,
      tuning: ctx.tuning,
    })
    if (exitArb.chosenPayload !== chosenPayload)
      decisionOrigin = 'reflection_override'
    chosenPayload = exitArb.chosenPayload
    if (exitArb.rationalePrefix)
      chosenRationale = `${exitArb.rationalePrefix} ${chosenRationale}`
    if (exitArb.discardProposedStrategyNotes)
      stepMemoryNotes.length = 0
    if (exitArb.forceGoalStatusInProgress)
      chosenGoalStatus = 'in_progress'
  }

  return {
    chosenPayload: chosenPayload!,
    chosenRationale,
    chosenGoalStatus,
    chosenThought,
    stepLlmCalls,
    stepExternalRequests,
    stepAuditRejections,
    stepMemoryNotes,
    parsedOk,
    scratchpad,
    stepLlmAttempts,
    recentActionsBefore,
    registeredMacrosBefore,
    deliberationMode: stepDeliberationMode,
    ...(stepTacticalTempoMode ? { tacticalTempoMode: stepTacticalTempoMode } : {}),
    decisionOrigin,
  }
}

/**
 * Stage 5 (Guard & Commit): Persists strategist memory notes, dispatches the
 * chosen atomic action or learned macro through `prepare -> execute -> verify`
 * (enforcing safety patterns and `ConsequenceCommitPolicy`), and observes settled UI.
 */
export async function guardAndCommitStage(
  ctx: AtomicSessionRuntimeContext,
  stepIndex: number,
  perceived: PerceivedStepBundle,
  routed: RoutedStepBundle,
  decided: DecidedStepBundle,
): Promise<CommittedStepBundle> {
  const { observation, isPixelObs, currentStableScope } = perceived
  const { stepMemoryNotes } = decided

  // `M13-Int-FINAL P0-01`: Unbypassable Stage 5 pre-commit homeostatic & terminal survival guard
  // covering model actions, heuristic fallbacks, state-local nudges, macros/skills, and reflection overrides!
  let chosenPayload = decided.chosenPayload
  let survivalGuardReason: string | undefined
  if (ctx.campaignEnabled || ctx.logisticsEnabled) {
    const guarded = enforcePreCommitHomeostaticSurvivalGuard({
      payload: chosenPayload,
      decisionOrigin: decided.decisionOrigin ?? 'model',
      observation,
      activeLayer: ctx.campaignState.activeLayer,
      pendingPostDefeatReorg: ctx.campaignState.pendingPostDefeatReorg,
      pendingCampaignRecoveryFailureEvidence: ctx.pendingCampaignRecoveryFailureEvidence,
      logisticsState: ctx.logisticsEnabled ? ctx.logisticsState : undefined,
      lastLogisticsDecision: ctx.lastLogisticsDecision,
      entityTable: ctx.entityTable,
      currentNode: currentStableScope ?? perceived.beforeSpatialKey,
    })
    if (guarded.guarded) {
      chosenPayload = guarded.payload
      decided.chosenPayload = guarded.payload
      survivalGuardReason = guarded.reason
      decided.chosenRationale = `[Survival Guard: ${guarded.reason ?? 'preempted'}] ${decided.chosenRationale}`
    }
  }

  // `M13-1-R6 P1-10 D`: Freeze the step's maintenance execution role & active objective instance BEFORE physical dispatch!
  const activeBeforeCommit = getActiveSubgoal(ctx.objectiveTree)
  const activeCoordGoalBeforeCommit = ctx.campaignState.activeGoalId
    ? ctx.campaignState.goals[ctx.campaignState.activeGoalId]
    : undefined
  const activePreemptionInstanceIdBeforeCommit = activeBeforeCommit?.preemptionInstanceId
    ?? activeCoordGoalBeforeCommit?.preemptionInstanceId
  const maintenanceLockedBeforeCommit = Boolean(
    (activeBeforeCommit && isMaintenanceObjectiveNode(activeBeforeCommit))
    || (activeCoordGoalBeforeCommit?.objectiveSpec && isMaintenanceObjectiveNode(activeCoordGoalBeforeCommit.objectiveSpec))
    || ctx.campaignState.activeLayer === 'terminal_recovery'
    || ctx.campaignState.activeLayer === 'emergency_survival'
    || ctx.campaignState.activeLayer === 'hypothesis_verification',
  )
  ctx.currentStepLockedMaintenance = maintenanceLockedBeforeCommit

  const entityTableBeforeStepNotes = structuredClone(ctx.entityTable)
  const acceptedMemoryNotes: AtomicAgentMemoryNote[] = []
  if (ctx.config.enableMemory && stepMemoryNotes.length > 0) {
    const memWriteTool = ctx.toolRegistry.resolveCapability('memory.write')[0]
    if (memWriteTool) {
      for (const note of stepMemoryNotes.slice(0, 4)) {
        const sanitized = sanitizeMemoryNoteForObservation(
          { key: note.key, fact: note.fact, lifetime: note.lifetime },
          ctx.activeSanitizeContext,
        )
        if (!sanitized.accepted) {
          ctx.pendingScratchpadNotes.push(`[Memory Write Rejected]: ${sanitized.reason}`)
          continue
        }
        const cleanNote: AtomicAgentMemoryNote = {
          ...note,
          key: sanitized.key,
          fact: sanitized.fact,
        }
        const cStepMem = ctx.campaignStepOffset + stepIndex
        const memPrep = memWriteTool.implementation.prepare({
          transactionId: `${ctx.sessionId}:s${cStepMem}:mem-${cleanNote.key}`,
          capability: 'memory.write',
          input: {
            ...cleanNote,
            sceneKey: cleanNote.sceneKey ?? (cleanNote.lifetime === 'scene' ? currentStableScope : undefined),
            stepIndex: cStepMem,
          },
          evidenceRefs: [`step:${cStepMem}`],
        })
        const memDisp = await memWriteTool.implementation.execute(memPrep)
        memWriteTool.implementation.verify({
          prepared: memPrep,
          dispatch: memDisp,
          observation: undefined,
          evidenceRefs: [`step:${cStepMem}`],
        })
        if (memDisp.status === 'dispatched') {
          acceptedMemoryNotes.push(cleanNote)
          ctx.entityTable = ingestMemoryNoteIntoEntityTable(ctx.entityTable, {
            key: cleanNote.key,
            scope: cleanNote.scope,
            fact: cleanNote.fact,
            sceneKey: cleanNote.sceneKey ?? (cleanNote.lifetime === 'scene' ? currentStableScope : undefined),
          }, cStepMem)
          ctx.timelineMemory = syncTimelineMemoryFromSession(ctx.timelineMemory, {
            entityTable: ctx.entityTable,
            memoryLedger: ctx.memoryLedger,
          })
        }
        else if (memDisp.message) {
          ctx.pendingScratchpadNotes.push(`[Memory Write Rejected]: ${memDisp.message}`)
        }
      }
    }
  }

  // `M13-1-R4 P0-01.1`: In `v3.2` / `campaignMode` (`requireWorldObservedEntities`), freeze `entityTableBeforeCommit`
  // immediately BEFORE physical action commit (`commitTool.execute`) so model `memory.write` or `stepMemoryNotes`
  // NEVER manufacture a `false -> true` transition; in legacy `< v3.2` non-campaign mode, preserve `v3.0` step-note compatibility.
  const entityTableBeforeCommit = (ctx.campaignEnabled || isPromptModeV32OrNewer(ctx.tuning.promptMode))
    ? structuredClone(ctx.entityTable)
    : entityTableBeforeStepNotes
  if (ctx.logisticsEnabled)
    ctx.logisticsStateBeforeCommit = structuredClone(ctx.logisticsState)
  const cStepCommit = ctx.campaignStepOffset + stepIndex
  const commitCap = chosenPayload.kind === 'run_macro' ? 'ui.run_macro' : 'ui.act'
  const commitTool = ctx.toolRegistry.resolveCapability(commitCap)[0]!
  const commitTxId = `${ctx.sessionId}:step-${cStepCommit}:commit`
  const commitEpoch = ctx.reflectionState.timelineEpoch
  let probeDispatchOpened = false
  if (ctx.epistemicSupervisor) {
    const beforeObsId = ctx.epistemicBeforeObsId ?? `obs:${observation.surfaceHash}:s${cStepCommit}:before`
    ctx.epistemicSupervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: commitTxId,
      stepIndex: cStepCommit,
      timelineId: ctx.timelineId,
      timelineEpoch: commitEpoch,
      beforeObservationId: beforeObsId,
    })
    probeDispatchOpened = true
  }
  const preparedCommit = commitTool.implementation.prepare({
    transactionId: commitTxId,
    capability: commitCap,
    input: chosenPayload.kind === 'run_macro'
      ? {
          macroId: chosenPayload.macroId,
          observation,
          stateRevisionBefore: observation.surfaceHash,
          [KERNEL_TRUSTED_OBSERVATION_SYMBOL]: observation,
        }
      : {
          action: chosenPayload.action,
          observation,
          stateRevisionBefore: observation.surfaceHash,
          [KERNEL_TRUSTED_OBSERVATION_SYMBOL]: observation,
        },
    evidenceRefs: observation.evidenceRefs,
  })
  let commitDispatch: AgentToolDispatchReceipt
  let commitVerify: AgentToolVerificationReceipt
  try {
    commitDispatch = await commitTool.implementation.execute(preparedCommit)
    commitVerify = verifyToolTransactionWithMutationGuard({
      prepared: preparedCommit,
      dispatch: commitDispatch,
      verification: commitTool.implementation.verify({
        prepared: preparedCommit,
        dispatch: commitDispatch,
        observation: undefined,
        evidenceRefs: observation.evidenceRefs,
      }),
    })
  }
  catch (err) {
    if (probeDispatchOpened && ctx.epistemicSupervisor) {
      ctx.epistemicSupervisor.sandbox.abortTrustedProbeDispatch({
        receiptId: commitTxId,
        timelineId: ctx.timelineId,
        timelineEpoch: commitEpoch,
        reason: 'commit_execute_threw',
      })
    }
    throw err
  }

  const receiptClosed = Boolean(
    preparedCommit.transactionId
    && commitDispatch.transactionId === preparedCommit.transactionId
    && commitVerify.transactionId === preparedCommit.transactionId,
  )
  if (receiptClosed)
    ctx.closedReceipts += 1

  const dispatched = commitDispatch.status === 'dispatched'
  const refRebound = commitDispatch.metadata?.refRebound as AtomicRefReboundReceipt | undefined

  const postObsInspect = await ctx.observeTool.implementation.inspect!({
    requestId: `${ctx.sessionId}:step-${cStepCommit}:post-observe`,
    capability: 'ui.observe',
    input: { includeScreenshot: isPixelObs },
    evidenceRefs: [`step:${cStepCommit}:after`],
  })
  const afterObs = postObsInspect.data as AtomicSurfaceObservation
  ctx.trustedObservationEvidenceRefs.add(`obs:${afterObs.surfaceHash}:s${cStepCommit}:after`)
  for (const evRef of afterObs.evidenceRefs) {
    if (evRef.trim())
      ctx.trustedObservationEvidenceRefs.add(evRef.trim())
  }
  // `M13-1-R4 P0-02 ②`: Register a trusted dispatch receipt ref ONLY when `dispatched && receiptClosed && commitVerify.status === 'confirmed'`!
  if (dispatched && receiptClosed && commitVerify.status === 'confirmed')
    ctx.trustedDispatchReceiptRefs.add(commitTxId)
  ctx.lastAfterObs = afterObs
  ctx.prevHadRichBoard = !isPixelObs && routed.enabledActionButtons.length >= ctx.tuning.routing.richBoardThreshold
  ctx.prevDialogSignature = routed.dialogSig

  return {
    dispatched,
    ...(dispatched ? { commitTransactionId: commitTxId } : {}),
    attemptedCommitTransactionId: commitTxId,
    receiptClosed,
    commitVerificationStatus: commitVerify.status,
    commitUnexpectedEffects: commitVerify.unexpectedEffects,
    ...(refRebound ? { refRebound } : {}),
    afterObs,
    acceptedMemoryNotes,
    entityTableBeforeCommit,
    maintenanceLockedBeforeCommit,
    ...(activeBeforeCommit ? { activeObjectiveBeforeCommit: structuredClone(activeBeforeCommit) } : {}),
    ...(activePreemptionInstanceIdBeforeCommit ? { activePreemptionInstanceIdBeforeCommit } : {}),
    ...(survivalGuardReason ? { survivalGuardReason } : {}),
  }
}

/**
 * Stage 6 (Verify, Reflect & Trace): Updates state-transition graph edges,
 * advances tiered orchestrator & `advanceDiagnosticRecovery` (>= 2 frames with
 * objective/substantive progress), records episode-scoped rules, and emits traces.
 */
export async function verifyReflectAndTraceStage(
  ctx: AtomicSessionRuntimeContext,
  stepIndex: number,
  perceived: PerceivedStepBundle,
  evaluated: EvaluatedStepBundle,
  routed: RoutedStepBundle,
  decided: DecidedStepBundle,
  committed: CommittedStepBundle,
): Promise<{ shouldTerminate: boolean }> {
  const { observation, isPixelObs, beforePlaceId, beforeScreenshotPath, preRestoreBeforeScreenshotPath, hasRecordedPreRestoreBeforeShot, dynamicToolsThisStep, stepStartedAt, inspectMutated, perceptionTrace } = perceived
  const { evalState, workingMemoryDigestBefore, openDiagnosisBefore, usedKnowledgeRuleIds, plannerReceipt, curatorReceipt, synthesizedObjectiveId, synthesisTier, awakenedLeadIds } = evaluated
  const { enabledAll, enabledActionButtons, soleActionButton, pixelWaitOnDark, obsBundle, routing, effectiveTier } = routed
  const {
    chosenPayload,
    chosenRationale,
    chosenGoalStatus,
    chosenThought,
    stepLlmCalls,
    stepAuditRejections,
    parsedOk,
    scratchpad,
    stepLlmAttempts,
    recentActionsBefore,
    registeredMacrosBefore,
  } = decided
  const { dispatched, receiptClosed, commitUnexpectedEffects, refRebound, acceptedMemoryNotes } = committed
  let afterObs = committed.afterObs

  const isV32Verify = isPromptModeV32OrNewer(ctx.tuning.promptMode)
  const uniquePlacesBefore = Object.keys(ctx.placeMemory.anchors).length
  const landmarkPlaceIdsBefore = new Set(
    Object.values(ctx.placeMemory.anchors)
      .filter(anchor => anchor.isLandmark)
      .map(anchor => anchor.placeId),
  )

  const asyncUiAdvanced = !dispatched
    && !commitUnexpectedEffects.includes('forbidden_control_blocked')
    && !commitUnexpectedEffects.some(eff => eff.startsWith('consequence_blocked:'))
    && (afterObs.surfaceHash !== observation.surfaceHash || commitUnexpectedEffects.includes('async_ui_advanced_before_action'))
  if (!dispatched && !asyncUiAdvanced)
    ctx.illegalActionLoops += 1

  ctx.lastPixelDiffRatio = afterObs.diffFromPrevious?.pixelDiffRatio
  let afterPlaceId: string | undefined
  if (afterObs.frameMetrics && afterObs.observationId !== ctx.lastPlaceRecordedObsId) {
    const recordedAfter = recordVisualPlace(ctx.placeMemory, afterObs.frameMetrics, stepIndex, undefined, {
      matchThreshold: ctx.tuning.perception.placeMatchThreshold,
      ambiguityMargin: ctx.tuning.perception.placeAmbiguityMargin,
      darkFrameLuminance: ctx.tuning.perception.darkFrameLuminance,
      maxAnchors: ctx.tuning.perception.maxVisualPlaceAnchors,
      maxLandmarks: ctx.tuning.perception.maxVisualPlaceLandmarks,
    })
    ctx.placeMemory = recordedAfter.memory
    ctx.currentPlaceResult = recordedAfter.result
    afterPlaceId = recordedAfter.result.placeId
    ctx.lastPlaceRecordedObsId = afterObs.observationId
  }
  else {
    afterPlaceId = ctx.currentPlaceResult?.placeId
  }

  if (isV32Verify) {
    const afterPerceptionCache = {
      ocrBySurfaceKey: ctx.perceptionCache.ocrBySurfaceKey,
      lastOcrLines: ctx.perceptionCache.lastOcrLines,
      lastOcrTextKeys: new Set(ctx.perceptionCache.lastOcrTextKeys),
      activeBadgesByEntityId: new Map(ctx.perceptionCache.activeBadgesByEntityId),
    }
    const perceivedAfter = await runPerceptionPipeline({
      observation: afterObs,
      previousObservation: observation,
      driver: ctx.driver,
      tuning: ctx.tuning,
      cache: afterPerceptionCache,
      placeId: afterPlaceId,
    })
    afterObs = perceivedAfter.observation
    ctx.lastAfterObs = afterObs
  }

  const afterEval = ctx.customEvaluator
    ? ctx.customEvaluator(afterObs)
    : evaluateOfflineGameState(afterObs, ctx.profile.evaluator)
  if (afterEval.objectiveScore !== undefined)
    ctx.lastScore = afterEval.objectiveScore
  if (afterEval.opponentObjectiveScore !== undefined)
    ctx.lastOpponentScore = afterEval.opponentObjectiveScore

  const afterCandidateSceneKey = isPixelObs
    ? (!afterObs.frameMetrics?.isDarkFrame && ctx.currentPlaceResult?.status !== 'ambiguous' ? afterPlaceId : undefined)
    : (isPromptModeV3OrNewer(ctx.tuning.promptMode)
        ? computeUnifiedSceneKey({ observation: afterObs, placeId: afterPlaceId })
        : computeDomSceneScopeKey(afterObs))

  const dialogueOverlayActive = observationHasDialogueOverlay(observation) || observationHasDialogueOverlay(afterObs)
  const bothHaveLayerV2 = observation.layerV2 !== undefined && afterObs.layerV2 !== undefined
  const pixelFocusChanged = isV32Verify
    && isPixelObs
    && (
      (bothHaveLayerV2 && JSON.stringify(observation.layerV2?.focus ?? null) !== JSON.stringify(afterObs.layerV2?.focus ?? null))
      || (dialogueOverlayActive && (afterObs.diffFromPrevious?.pixelDiffRatio ?? 0) >= 0.0025)
    )
  const cStep = ctx.campaignStepOffset + stepIndex
  const physicalUiChanged = isPixelObs
    ? (Boolean(afterObs.diffFromPrevious?.changed) || pixelFocusChanged)
    : (afterObs.surfaceHash !== observation.surfaceHash
      || Boolean(afterObs.diffFromPrevious?.changed))
  const rawStepUiChanged = physicalUiChanged || Boolean(afterEval.isTerminal && afterEval.terminalOutcome !== undefined)

  // `M13-1-R3 P0-04`, `P1-10`, & `R5 P1-NEW-02`: `externalRequestsSpent` is atomically pre-reserved at dispatch time
  // inside `ctx.tryAcquireEpistemicDispatchPermit`, so Stage 6 records `externalRequests: 0` (no double-charging or skipped charging!).
  ctx.campaignState.campaignBudget = recordCampaignBudgetExpenditure(ctx.campaignState.campaignBudget, {
    actions: dispatched ? 1 : 0,
    llmCalls: stepLlmCalls,
    toolCalls: dynamicToolsThisStep.length,
    externalRequests: 0,
    wallTimeMs: Math.max(0, Date.now() - stepStartedAt),
  })

  if (ctx.campaignEnabled && ctx.campaignState.resources.length > 0) {
    ctx.entityTable = projectCampaignResourcesIntoEntityTable(ctx.entityTable, ctx.campaignState.resources, cStep)
  }

  const actionOp = chosenPayload.kind === 'run_macro' ? 'run_macro' : chosenPayload.action.op
  const allUnexpected = [...new Set([
    ...ctx.pendingUnexpectedEffects,
    ...commitUnexpectedEffects,
    ...(asyncUiAdvanced ? ['async_ui_advanced_before_action'] : []),
  ])]
  const diagnosticUnexpectedEffects = [...new Set([
    ...ctx.pendingUnexpectedEffects,
    ...commitUnexpectedEffects.filter(eff => eff !== 'async_ui_advanced_before_action'),
  ])]
  ctx.pendingUnexpectedEffects = []

  if (observation.screenshotBase64) {
    ctx.previousFrameScreenshotBase64 = observation.screenshotBase64
    ctx.previousFrameWasDark = Boolean(observation.frameMetrics?.isDarkFrame)
  }

  let screenshotPath = afterObs.screenshotPath ?? observation.screenshotPath
  let postActionShot: { path?: string, base64?: string } | undefined
  if (ctx.driver.captureScreenshot && !screenshotPath) {
    postActionShot = await ctx.driver.captureScreenshot(`step-${String(stepIndex).padStart(3, '0')}`)
    screenshotPath = postActionShot.path
  }

  const afterStable = isObservationFrameStable(afterObs, ctx.tuning).stable
  ctx.consecutiveStableFrames = afterStable ? ctx.consecutiveStableFrames + 1 : 0

  const isMajorSceneTransition = isPixelObs
    ? (Boolean(observation.frameMetrics?.isDarkFrame)
      || ((afterObs.diffFromPrevious?.pixelDiffRatio ?? 0) > ctx.tuning.perception.pixelSceneCutDiff))
    : Boolean(afterObs.url && observation.url && afterObs.url !== observation.url)
  if (isMajorSceneTransition)
    ctx.pendingPostTransitionCheck = true

  const isDistinctSettledScene = Boolean(
    afterCandidateSceneKey
    && ctx.initialSceneKey
    && afterCandidateSceneKey !== ctx.initialSceneKey
    && !ctx.proactiveCheckedScenes.has(afterCandidateSceneKey),
  )

  let cachedBottomOcrText: string | undefined
  let didQueryBottomOcr = false
  const queryBottomOcrOnce = (isPixelObs && ctx.driver.readVisibleText)
    ? async () => {
      if (didQueryBottomOcr)
        return cachedBottomOcrText
      didQueryBottomOcr = true
      const res = await ctx.driver.readVisibleText!({ region: [0, 0.65, 1, 1] })
      const confident = res.lines
        .filter(line => (line.score === undefined || line.score >= 0.72) && line.text.trim().length >= 2)
        .map(line => line.text.trim())
      if (confident.length > 0) {
        cachedBottomOcrText = confident.join(' ')
        return cachedBottomOcrText
      }
      cachedBottomOcrText = res.lines.length === 0 && res.rawText.trim().length >= 3 ? res.rawText.trim() : undefined
      return cachedBottomOcrText
    }
    : undefined

  // Read-only episode narrative evidence collection (never modifies v1 / v2.1 / v2.2 executor prompts)
  const narrativeCollectionEnabled = !isPixelObs || Boolean(ctx.driver.readVisibleText)
  const narrativeOriginRole = committed.maintenanceLockedBeforeCommit ? ('maintenance' as const) : undefined
  let currStepHasBottomDialogText = false
  const newlyAppendedNarrativeTexts: string[] = []
  if (!isPixelObs) {
    const snippets = stepIndex === 1
      ? [
          ...observation.visibleTextBlocks.slice(0, 4).map(b => b.text),
          ...(afterObs.diffFromPrevious?.addedTextSnippets ?? []),
        ]
      : (afterObs.diffFromPrevious?.addedTextSnippets ?? [])
    for (const snippet of snippets.slice(0, 4)) {
      ctx.narrativeLog = appendNarrativeEvidence(ctx.narrativeLog, {
        stepIndex: cStep,
        source: 'visible_text',
        text: snippet,
      })
    }
    const postLines = extractObservationNarrativeLines(afterObs, {
      stepIndex: cStep,
      sceneKey: afterCandidateSceneKey ?? perceived.currentStableScope,
      source: effectiveTier === 'short_circuit' || effectiveTier === 'specialized' ? 'micro_step' : 'dom',
    }).map(l => (narrativeOriginRole ? { ...l, originGoalRole: narrativeOriginRole } : l))
    if (postLines.length > 0) {
      const appended = appendNarrativeLinesToTimeline(ctx.timelineMemory, postLines)
      ctx.timelineMemory = appended.timeline
      for (const line of appended.addedLines)
        newlyAppendedNarrativeTexts.push(`${line.speaker ? `${line.speaker}: ` : ''}${line.text}`)
    }
  }
  else if (queryBottomOcrOnce) {
    if (stepIndex === 1 || rawStepUiChanged || chosenGoalStatus === 'achieved') {
      try {
        const bottomText = await queryBottomOcrOnce()
        if (bottomText) {
          currStepHasBottomDialogText = true
          ctx.narrativeLog = appendNarrativeEvidence(ctx.narrativeLog, {
            stepIndex: cStep,
            source: 'ocr_bottom',
            text: bottomText,
          })
          const appended = appendNarrativeLinesToTimeline(ctx.timelineMemory, [{
            stepIndex: cStep,
            sceneKey: afterCandidateSceneKey ?? perceived.currentStableScope,
            text: bottomText,
            source: effectiveTier === 'short_circuit' || effectiveTier === 'specialized' ? 'micro_step' : 'ocr',
            ...(narrativeOriginRole ? { originGoalRole: narrativeOriginRole } : {}),
          }])
          ctx.timelineMemory = appended.timeline
          for (const line of appended.addedLines)
            newlyAppendedNarrativeTexts.push(`${line.speaker ? `${line.speaker}: ` : ''}${line.text}`)
        }
      }
      catch {
        // Ignore optional OCR failures during read-only narrative logging
      }
    }
    else {
      currStepHasBottomDialogText = ctx.prevStepHadBottomDialogText
    }
  }

  if (stepLlmCalls > 0) {
    ctx.timelineMemory = {
      ...ctx.timelineMemory,
      lastDecisionArchiveIndex: ctx.timelineMemory.nextArchiveLineIndex
        ?? (ctx.timelineMemory.narrativeArchive.length > 0
          ? ctx.timelineMemory.narrativeArchive.at(-1)!.index + 1
          : 0),
    }
  }

  const uniquePlacesAfterPreCredit = Object.keys(ctx.placeMemory.anchors).length
  const withinProactiveBudget = ctx.proactiveCriticCalls < ctx.tuning.budgets.maxProactiveCriticCallsPerSession
  const pendingClearFollowUpCandidate = Boolean(
    ctx.campaignEnabled
    && ctx.campaignState.pendingClearCandidate
    && ctx.consecutiveStableFrames >= 1,
  )
  const sceneTransitionCandidate = ctx.consecutiveStableFrames >= 1
    && isDistinctSettledScene
    && (ctx.pendingPostTransitionCheck || stepIndex === ctx.maxSteps)
  const spatialMilestoneCandidate = isV32Verify
    && isPixelObs
    && uniquePlacesAfterPreCredit > uniquePlacesBefore
    && !currStepHasBottomDialogText
    && ctx.consecutiveStableFrames >= 1
    && isDistinctSettledScene
    && ctx.lastDialogCloseCheckedNarrativeLen > ctx.lastSpatialMilestoneCheckedNarrativeLen
  const dialogClosedCandidate = isPixelObs
    && ctx.prevStepHadBottomDialogText
    && !currStepHasBottomDialogText
    && ctx.consecutiveStableFrames >= 1
    && ctx.narrativeLog.length > ctx.lastDialogCloseCheckedNarrativeLen
  const prevStepHadBottomDialogBeforeUpdate = ctx.prevStepHadBottomDialogText
  ctx.prevStepHadBottomDialogText = currStepHasBottomDialogText

  // `M13-1-R4 P1-10B`: Separate independent `pendingClearFollowUpCandidate` verification from `isProactiveCandidate`
  // so `pendingClearCandidate` NEVER short-circuits on `enableModelGoalCompletion` or provisional declarative evaluators!
  const isProactiveCandidate = Boolean(ctx.enableModelGoalCompletion)
    && !ctx.profile.evaluator?.terminalPatterns
    && withinProactiveBudget
    && (sceneTransitionCandidate || spatialMilestoneCandidate || dialogClosedCandidate)
  if (isProactiveCandidate) {
    if ((sceneTransitionCandidate || spatialMilestoneCandidate) && afterCandidateSceneKey) {
      if (sceneTransitionCandidate)
        ctx.pendingPostTransitionCheck = false
      if (spatialMilestoneCandidate)
        ctx.lastSpatialMilestoneCheckedNarrativeLen = ctx.lastDialogCloseCheckedNarrativeLen
      ctx.proactiveCheckedScenes.add(afterCandidateSceneKey)
    }
    if (dialogClosedCandidate)
      ctx.lastDialogCloseCheckedNarrativeLen = ctx.narrativeLog.length
  }

  if (
    !postActionShot
    && !afterObs.screenshotPath
    && !afterObs.screenshotBase64
    && ctx.criticAdapter
    && ctx.driver.captureScreenshot
    && (chosenGoalStatus === 'achieved' || isProactiveCandidate || pendingClearFollowUpCandidate)
  ) {
    postActionShot = await ctx.driver.captureScreenshot(`step-${String(stepIndex).padStart(3, '0')}-after`)
  }
  const postActionScreenshotPath = afterObs.screenshotPath ?? postActionShot?.path
  const postActionScreenshotBase64 = afterObs.screenshotBase64 ?? postActionShot?.base64

  const budgetedNarrativeEvidence = selectBudgetedNarrativeEvidence(ctx.narrativeLog, {
    maxItems: ctx.tuning.budgets.maxNarrativeEvidenceItems,
    maxChars: ctx.tuning.budgets.maxNarrativeEvidenceChars,
  })

  const verification = await verifyStepCompletion({
    sessionId: ctx.sessionId,
    stepIndex,
    profile: ctx.profile,
    afterEval,
    afterObs,
    isPixelObs,
    chosenGoalStatus,
    actionDispatchedCleanly: dispatched && allUnexpected.length === 0,
    enableModelGoalCompletion: ctx.enableModelGoalCompletion,
    isProactiveCandidate,
    // `M13-1-R5 P1-10 B`: Prioritize independent `pending_clear_candidate` follow-up verification unconditionally,
    // even when `enableModelGoalCompletion: false` and the model keeps self-reporting `goalStatus === 'achieved'`!
    ...(pendingClearFollowUpCandidate
      ? { triggerMode: 'pending_clear_candidate' as const }
      : {}),
    consecutiveStableFrames: ctx.consecutiveStableFrames,
    tuning: ctx.tuning,
    narrativeEvidence: budgetedNarrativeEvidence,
    narrativeCollectionEnabled,
    readBottomOcrText: queryBottomOcrOnce,
    criticAdapter: ctx.criticAdapter,
    startFrame: ctx.initialFrame,
    previousFrame: {
      base64: observation.screenshotBase64,
      path: beforeScreenshotPath ?? observation.screenshotPath,
    },
    currentFrame: {
      base64: postActionScreenshotBase64,
      path: postActionScreenshotPath,
    },
  })

  if (verification.record?.verifier.kind === 'critic') {
    ctx.criticCalls += 1
    if (verification.record.trigger === 'proactive_candidate' || verification.record.trigger === 'pending_clear_candidate')
      ctx.proactiveCriticCalls += 1
    ctx.criticTotalLatencyMs += verification.record.verifier.latencyMs ?? 0
    ctx.criticEstimatedCostUsd += verification.record.verifier.estimatedCostUsd ?? 0
  }
  if (verification.rejectedModelClaim && verification.record)
    ctx.pendingScratchpadNotes.push(formatCompletionRejectionScratchpad(verification.record))

  // `M13-1-R6 P0-04` & `P1-10 A`: Single authoritative step terminal & credit judgment unifying:
  // (1) micro-step explicit loss AND micro-step unknown terminal latching,
  // (2) campaign-only 3-condition respawn (`verifiedSafeAnchor && realSpatialRelocation && liveControls`),
  // (3) non-campaign explicit failure overriding any final-frame `'win'` / `'completed'`, and
  // (4) zero `uiChanged` / `waitDuringDark` / `verifiedProgress` emission on unknown or credit-suppressed terminals!
  const microStepFailure = ctx.pendingMicroStepFailure
  ctx.pendingMicroStepFailure = undefined
  ctx.lastMicroStepObservation = undefined

  const beforeSpatialKey = perceived.beforeSpatialKey ?? resolveCanonicalSpatialLocationIdentity({
    observation,
    placeMemory: ctx.placeMemory,
    knownPlaceId: beforePlaceId,
    tuning: ctx.tuning,
  })
  const afterSpatialKey = resolveCanonicalSpatialLocationIdentity({
    observation: afterObs,
    placeMemory: ctx.placeMemory,
    knownPlaceId: afterPlaceId,
    knownPlaceAmbiguous: ctx.currentPlaceResult?.status === 'ambiguous',
    tuning: ctx.tuning,
  })
  const directDefeatRespawn = Boolean(
    ctx.campaignEnabled
    && ctx.campaignDefeatRespawnDetector?.({
      beforeObservation: observation,
      afterObservation: afterObs,
      beforeSceneKey: beforeSpatialKey ?? perceived.currentStableScope,
      afterSceneKey: afterSpatialKey ?? afterCandidateSceneKey,
      evalAfter: afterEval,
      campaignState: ctx.campaignState,
    }),
  )
  ingestObservedSemanticProbesIntoWorldState(ctx, afterObs, afterCandidateSceneKey, cStep, 'after', afterSpatialKey)
  const afterSafeAnchorStatus = evaluateWorldObservedSafeAnchorStatus(afterObs, ctx.entityTable, afterSpatialKey)
  if (afterSafeAnchorStatus === 'explicitly_unsafe') {
    ctx.campaignState.knownSafeAnchorKeys = syncKnownSafeAnchorCacheForScene(
      ctx.campaignState.knownSafeAnchorKeys,
      afterSpatialKey,
      'explicitly_unsafe',
      false,
    )
  }
  const destinationIsVerifiedSafeAnchor = Boolean(
    afterSpatialKey
    && (
      afterSafeAnchorStatus === 'safe'
      || (
        afterSafeAnchorStatus === 'unknown'
        && ctx.campaignState.knownSafeAnchorKeys.some(k => k.trim().toLowerCase() === afterSpatialKey.trim().toLowerCase())
      )
    ),
  )
  const afterHasLiveControls = surfaceRetainsLiveGameplayControls(afterObs)
  const hasRealSpatialRelocation = Boolean(
    afterSpatialKey
    && (
      (beforeSpatialKey && afterSpatialKey !== beforeSpatialKey)
      || (microStepFailure?.microSpatialKey && afterSpatialKey !== microStepFailure.microSpatialKey)
    ),
  )
  const microLossRelocatedToLiveRespawn = Boolean(
    ctx.campaignEnabled
    && microStepFailure?.lossDetected
    && afterEval.terminalOutcome !== 'loss'
    && hasRealSpatialRelocation
    && destinationIsVerifiedSafeAnchor
    && afterHasLiveControls,
  )
  const defeatRespawnDetected = Boolean(
    ctx.campaignEnabled
    && afterHasLiveControls
    && hasRealSpatialRelocation
    && destinationIsVerifiedSafeAnchor
    && (
      directDefeatRespawn
      || microStepFailure?.defeatRespawnDetected
      || microLossRelocatedToLiveRespawn
    ),
  )
  const effectiveEvalAfterForTerminal: OfflineEvaluatedState = (
    microStepFailure?.lossDetected
    && !defeatRespawnDetected
    && afterEval.terminalOutcome !== 'loss'
  )
    ? {
        ...afterEval,
        isTerminal: true,
        terminalOutcome: 'loss',
      }
    : (
        microStepFailure?.unknownTerminalDetected
        && !afterEval.isTerminal
        && verification.terminalOutcome !== 'win'
        && verification.terminalOutcome !== 'completed'
        && verification.terminalOutcome !== 'loss'
          ? {
              ...afterEval,
              isTerminal: true,
              terminalOutcome: undefined,
            }
          : afterEval
      )
  const relocatedToKnownSafeAnchorOnLoss = Boolean(
    ctx.campaignEnabled
    && effectiveEvalAfterForTerminal.terminalOutcome === 'loss'
    && beforeSpatialKey
    && afterSpatialKey
    && beforeSpatialKey !== afterSpatialKey
    && destinationIsVerifiedSafeAnchor
    && afterHasLiveControls,
  )

  const effectiveCompletionSource = verification.completionSource
    ?? (effectiveEvalAfterForTerminal.isTerminal ? 'evaluator' : (chosenGoalStatus === 'achieved' ? 'model_self_claim' : undefined))
  const campaignTerm = ctx.campaignEnabled
    ? classifyCampaignTerminalTransition({
        observationAfter: afterObs,
        evalAfter: effectiveEvalAfterForTerminal,
        verificationCompleted: verification.completed,
        verificationTerminalOutcome: verification.terminalOutcome,
        completionSource: effectiveCompletionSource,
        modelSelfClaimedAchieved: chosenGoalStatus === 'achieved',
        runPolicy: ctx.runPolicy,
        campaignBudget: ctx.campaignState.campaignBudget,
        hasRecoveryCheckpoint: ctx.checkpoints.length > 0,
        defeatRespawnDetected,
        relocatedToKnownSafeAnchorOnLoss,
        pendingClearCandidate: ctx.campaignState.pendingClearCandidate,
      })
    : undefined
  if (campaignTerm) {
    ctx.campaignState.lastOutcome = campaignTerm.outcome
    ctx.campaignState.pendingClearCandidate = campaignTerm.outcome === 'clear_candidate'
  }

  const nonCampaignExplicitLoss = Boolean(
    !ctx.campaignEnabled
    && (
      microStepFailure?.lossDetected
      || afterEval.terminalOutcome === 'loss'
      || effectiveEvalAfterForTerminal.terminalOutcome === 'loss'
      || verification.terminalOutcome === 'loss'
    ),
  )
  const isUnverifiedUnknownTerminal = !nonCampaignExplicitLoss && Boolean(
    microStepFailure?.unknownTerminalDetected
    || verification.terminalOutcome === 'completed_provisional'
    || (
      effectiveEvalAfterForTerminal.isTerminal
      && effectiveEvalAfterForTerminal.terminalOutcome === undefined
      && verification.terminalOutcome !== 'win'
      && verification.terminalOutcome !== 'completed'
    ),
  )
  const suppressPositiveCredit = campaignTerm
    ? (
        campaignTerm.detectedFailureTransition
        || campaignTerm.outcome === 'recoverable_defeat'
        || campaignTerm.outcome === 'branch_bad_end'
        || campaignTerm.outcome === 'run_failed'
        || campaignTerm.outcome === 'clear_candidate'
        || isUnverifiedUnknownTerminal
      )
    : Boolean(
        nonCampaignExplicitLoss
        || isUnverifiedUnknownTerminal,
      )
  // `M13-1-R6 P0-04.2`: Never emit `uiChanged = true` on unknown or failure-suppressed terminals
  // (physical frame changes remain separately recorded on `physicalUiChanged`)!
  const uiChanged = (!suppressPositiveCredit && !isUnverifiedUnknownTerminal) ? rawStepUiChanged : false
  const afterIsBlankCapture = isBlankCaptureObservation(afterObs)
  if (uiChanged && !afterIsBlankCapture) {
    ctx.totalRealUiChanges += 1
  }
  if (afterIsBlankCapture) {
    if (ctx.lastBlankCaptureStep === undefined || cStep > ctx.lastBlankCaptureStep) {
      ctx.consecutiveBlankCaptureSteps += 1
      ctx.lastBlankCaptureStep = cStep
    }
  }
  else {
    ctx.consecutiveBlankCaptureSteps = 0
    ctx.lastBlankCaptureStep = undefined
  }

  // `M13-1-R3 P1-10A`: Settle buffered closed-loop skill outcomes AFTER formal terminal classification!
  for (const pendingSkill of ctx.pendingSkillOutcomes) {
    const skillSucceeded = !suppressPositiveCredit
      && pendingSkill.res.dispatched
      && (!pendingSkill.res.unexpectedEffects || pendingSkill.res.unexpectedEffects.length === 0)
      && (
        pendingSkill.res.terminationSatisfied
        || (pendingSkill.res.stopReason === 'steps_exhausted' && pendingSkill.res.afterObservation.surfaceHash !== observation.surfaceHash)
      )
    ctx.skillRegistry = recordSkillOutcome(
      ctx.skillRegistry,
      pendingSkill.skillId,
      skillSucceeded,
      suppressPositiveCredit ? 'terminal_failure_suppressed' : pendingSkill.res.stopReason,
    )
  }
  ctx.pendingSkillOutcomes = []

  const enforceSpatialOnlyPlaceOutcomes = isPromptModeV31OrNewer(ctx.tuning.promptMode) || ctx.goalMode === 'autonomous'
  if (
    !suppressPositiveCredit
    && isPixelObs
    && beforePlaceId
    && chosenPayload.kind === 'act'
    && chosenPayload.action.op === 'press_key'
    && (!enforceSpatialOnlyPlaceOutcomes || (
      isDirectionalNavigationKey(chosenPayload.action.key, observation.availableKeys)
      && !dialogueOverlayActive
    ))
  ) {
    const isJump = afterObs.diffFromPrevious?.pixelDiffRatio !== undefined
      && afterObs.diffFromPrevious.pixelDiffRatio > ctx.tuning.perception.pixelSceneCutDiff
    const affordanceOutcome: 'changed' | 'unchanged' | 'jumped'
      = isJump ? 'jumped' : (physicalUiChanged ? 'changed' : 'unchanged')
    ctx.placeMemory = recordVisualPlaceActionOutcome(
      ctx.placeMemory,
      beforePlaceId,
      chosenPayload.action.key,
      affordanceOutcome,
    )
    if (physicalUiChanged && afterPlaceId && afterPlaceId !== beforePlaceId) {
      ctx.placeMemory = recordVisualPlaceTransition(ctx.placeMemory, {
        fromPlaceId: beforePlaceId,
        toPlaceId: afterPlaceId,
        actionKey: chosenPayload.action.key,
        stepIndex: cStep,
        isLargeJump: isJump,
      })
    }
  }
  if (chosenPayload.kind === 'run_macro') {
    ctx.memoryLedger = recordMacroOutcome(
      ctx.memoryLedger,
      chosenPayload.macroId,
      dispatched && physicalUiChanged && !suppressPositiveCredit,
      {
        stepIndex: cStep,
        receiptId: `${ctx.sessionId}:macro-use:${chosenPayload.macroId}:e${ctx.reflectionState.timelineEpoch}:s${cStep}`,
      },
    )
  }

  if (
    !suppressPositiveCredit
    && dispatched
    && physicalUiChanged
    && ctx.config.enableShortCircuit
    && effectiveTier !== 'short_circuit'
    && soleActionButton
    && chosenPayload.kind === 'act'
    && chosenPayload.action.op === 'click'
    && chosenPayload.action.ref === soleActionButton.ref
  ) {
    const norm = normalizeSingletonLabel(soleActionButton.name)
    if (norm && !findForbiddenPatternMatch([norm], ctx.profile.safetyPolicy.forbiddenTextPatterns))
      ctx.verifiedSingletonLabels.add(norm)
  }

  const isTransientAsyncAdvance = !suppressPositiveCredit && asyncUiAdvanced && diagnosticUnexpectedEffects.length === 0
  const verifiedProgress = !suppressPositiveCredit && dispatched && uiChanged && allUnexpected.length === 0
  ctx.lastStepAgentVerifiedProgress = dispatched && verifiedProgress

  if (actionOp === 'wait') {
    if (pixelWaitOnDark)
      ctx.consecutiveNoChange = 0
    else
      ctx.consecutiveNoChange = uiChanged ? 0 : ctx.consecutiveNoChange + 1
  }
  else {
    ctx.consecutiveNoChange = (verifiedProgress || isTransientAsyncAdvance) ? 0 : ctx.consecutiveNoChange + 1
  }
  ctx.lastActionCategory = actionOp
  ctx.lastCommittedActionSummary = chosenPayload.summary

  if (ctx.config.enableMemory) {
    ctx.memoryLedger = recordMemoryAction(ctx.memoryLedger, {
      stepIndex,
      category: actionOp,
      label: chosenPayload.summary,
      targetKey: chosenPayload.targetKey,
      outcome: suppressPositiveCredit ? 'failed' : (dispatched ? (uiChanged ? 'changed' : 'unchanged') : 'failed'),
    }, ctx.tuning.budgets.maxRecentActions)
  }

  const sigs = buildAtomicApproachSignatures({
    op: actionOp,
    targetKey: chosenPayload.targetKey,
    macroId: chosenPayload.kind === 'run_macro' ? chosenPayload.macroId : undefined,
  })

  const isTerminalWinOrComplete = !suppressPositiveCredit
    && (
      campaignTerm
        ? campaignTerm.outcome === 'clear_verified'
        : (afterEval.isTerminal && (afterEval.terminalOutcome === 'win' || afterEval.terminalOutcome === 'completed'))
    )
  const proposal: AtomicProposal = {
    goalStatus: isTerminalWinOrComplete
      ? 'achieved'
      : (suppressPositiveCredit || campaignTerm?.outcome === 'clear_candidate' ? 'in_progress' : chosenGoalStatus),
    action: chosenPayload,
    rationale: chosenRationale,
    approachSignature: sigs.join('|'),
  }
  const stepReceipt: AtomicReceipt = {
    stepIndex,
    executedTier: effectiveTier,
    parsedOk,
    verifiedProgress,
    transientAsyncAdvance: isTransientAsyncAdvance,
    escalationMode: routing.trigger?.mode,
    stateRevisionBefore: observation.surfaceHash,
    stateRevisionAfter: afterObs.surfaceHash,
    llmCalls: stepLlmCalls,
    toolCalls: dynamicToolsThisStep.length + 2,
    thinkingUsed: routing.enableThinking,
    latencyMs: Date.now() - stepStartedAt,
    dispatched,
    unexpectedEffects: allUnexpected,
  }
  ctx.tieredState = recordDomainTierStep(ctx.tieredState, proposal, stepReceipt, ctx.domainAdapter, obsBundle)

  let triggeredKind: string | undefined
  const skipVerifiedZeroLlmDiag = (effectiveTier === 'short_circuit' || effectiveTier === 'specialized')
    && verifiedProgress
    && diagnosticUnexpectedEffects.length === 0
  if (!isV32Verify && ctx.config.enableDiagnostics && !skipVerifiedZeroLlmDiag) {
    const scoreImproved = !suppressPositiveCredit
      && afterEval.objectiveScore !== undefined
      && evalState.objectiveScore !== undefined
      && afterEval.objectiveScore > evalState.objectiveScore
    const waitDuringDark = !suppressPositiveCredit
      && !isUnverifiedUnknownTerminal
      && isPixelObs
      && actionOp === 'wait'
      && Boolean(observation.frameMetrics?.isDarkFrame)
    const beforeSceneSignature = isPixelObs
      ? (beforePlaceId ?? observation.frameMetrics?.perceptualHash ?? observation.surfaceHash)
      : (perceived.currentStableScope ?? computeDomSceneScopeKey(observation))
    const afterSceneSignature = isPixelObs
      ? (afterPlaceId ?? afterObs.frameMetrics?.perceptualHash ?? afterObs.surfaceHash)
      : computeDomSceneScopeKey(afterObs)
    const afterSurfaceSignature = isPixelObs
      ? afterSceneSignature
      : afterObs.surfaceHash

    const progObs: AgentProgressObservation = {
      frameId: `step-${stepIndex}`,
      stateRevision: stepIndex,
      surfaceSignature: afterSurfaceSignature,
      sceneSignatureBefore: beforeSceneSignature,
      sceneSignatureAfter: afterSceneSignature,
      rawSurfaceHashBefore: observation.surfaceHash,
      rawSurfaceHashAfter: afterObs.surfaceHash,
      taskOwnerSignature: `${ctx.profile.gameId}:atomic`,
      taskSignature: `${ctx.profile.gameId}:${chosenPayload.summary}`,
      actionSignature: `${actionOp}:${chosenPayload.targetKey ?? 'none'}`,
      dispatchedActionCount: dispatched ? 1 : 0,
      progress: verifiedProgress || scoreImproved || waitDuringDark || isTransientAsyncAdvance,
      objectiveProgress: scoreImproved,
      progressStatus: (verifiedProgress || waitDuringDark || isTransientAsyncAdvance) ? 'verified_progress' : 'verified_no_progress',
      unexpectedEffects: diagnosticUnexpectedEffects.length > 0 ? diagnosticUnexpectedEffects : undefined,
      domainId: ctx.profile.gameId,
      actionCategory: actionOp,
      availableActionCategories: (actionOp === 'run_macro' && enabledActionButtons.length <= 1)
        ? ['run_macro']
        : (enabledActionButtons.length > 0
            ? ['click']
            : (isPixelObs ? ['press_key'] : ['press_key', 'wait'])),
      isPassOrNoop: isPixelObs ? (actionOp === 'wait' && !observation.frameMetrics?.isDarkFrame) : actionOp === 'wait',
      targetKey: chosenPayload.targetKey,
      availableTargetKeys: (isPixelObs || (actionOp === 'run_macro' && enabledActionButtons.length <= 1))
        ? []
        : enabledActionButtons.slice(0, 8).map(e => e.name || e.ref),
      objectiveScore: afterEval.objectiveScore,
      opponentObjectiveScore: afterEval.opponentObjectiveScore,
      evidenceRefs: [...observation.evidenceRefs, ...afterObs.evidenceRefs],
    }
    ctx.diagnosticHistory.push(progObs)

    const cycleDetector = createStateGraphCycleDetector({
      maxCyclePeriod: ctx.tuning.routing.maxCyclePeriod,
    })
    const mergedDetectors = [
      ...(ctx.domainDetectors ?? []),
      ...(isPixelObs ? [pixelKeyOscillationDetector] : [domToggleOscillationDetector]),
    ]
    const detectedTrigger: AgentDiagnosticTrigger | undefined
      = detectAgentDiagnosticTrigger(ctx.diagnosticHistory, {
        cycleDetector,
        domainDetectors: mergedDetectors.length > 0 ? mergedDetectors : undefined,
      })

    if (ctx.activeDiagnosis && ctx.activeDiagnosis.status === 'open') {
      ctx.activeDiagnosis = {
        ...ctx.activeDiagnosis,
        status: 'checking',
      }
      ctx.verificationStepsOnDiagnosis = 1
    }
    else if (ctx.activeDiagnosis && ctx.activeDiagnosis.status === 'checking') {
      ctx.verificationStepsOnDiagnosis += 1
      const recoveryMadeProgress = !suppressPositiveCredit
        && diagnosticRecoveryMadeProgress(ctx.activeDiagnosis, progObs)
        && !detectedTrigger
      const recovery = advanceDiagnosticRecovery({
        diagnosis: ctx.activeDiagnosis,
        activeTrigger: detectedTrigger,
        madeProgress: recoveryMadeProgress,
        verificationFramesElapsed: ctx.verificationStepsOnDiagnosis,
        minimumVerificationFrames: 2,
      })
      ctx.activeDiagnosis = recovery.diagnosis
      if (!ctx.activeDiagnosis || ctx.activeDiagnosis.status === 'resolved' || ctx.activeDiagnosis.status === 'inconclusive') {
        ctx.activeDiagnosisScopedObjectiveId = undefined
        ctx.activeDiagnosisScopedObjectiveInstanceId = undefined
      }
      if (recovery.action === 'resolved' && ctx.config.enableMemory) {
        ctx.memoryLedger = upsertLearnedRule(
          ctx.memoryLedger,
          {
            ...formatCausalResolutionRule({
              diagnosis: ctx.activeDiagnosis,
              effectiveActionSummary: chosenPayload.summary,
              semanticContext: describeSemanticContextScope(afterObs),
              promptMode: ctx.tuning.promptMode,
            }),
            stepIndex: cStep,
            provenance: buildKernelRuleProvenance(ctx, stepIndex),
          },
        )
      }
    }

    if (detectedTrigger && (!ctx.activeDiagnosis || ctx.activeDiagnosis.status === 'resolved' || ctx.activeDiagnosis.status === 'inconclusive')) {
      triggeredKind = detectedTrigger.kind
      ctx.diagnosticTriggers.push(detectedTrigger.kind)
      const windowCount = Math.max(1, detectedTrigger.count)
      const afterStableScope = isPixelObs
        ? (!afterObs.frameMetrics?.isDarkFrame && ctx.currentPlaceResult?.status !== 'ambiguous' ? afterPlaceId : undefined)
        : computeDomSceneScopeKey(afterObs)
      const triggerScopes = (isPixelObs || detectedTrigger.kind === 'loop_no_progress')
        ? [...new Set(
            ctx.diagnosticHistory
              .slice(-windowCount)
              .flatMap(item => [item.sceneSignatureBefore, item.sceneSignatureAfter, item.surfaceSignature])
              .filter((val): val is string => Boolean(val)),
          )]
        : (afterStableScope ? [afterStableScope] : [])
      ctx.activeDiagnosis = createDeterministicDiagnosticAssessment({
        timelineId: ctx.sessionId,
        stateRevision: stepIndex,
        trigger: detectedTrigger,
        failedApproachSignatures: sigs,
        surfaceScope: triggerScopes.length > 0 ? triggerScopes.join('|') : afterStableScope,
      })
      const diagActiveSub = getActiveSubgoal(ctx.objectiveTree)
      ctx.activeDiagnosisScopedObjectiveId = diagActiveSub?.objectiveId
        ?? ctx.campaignState.activeGoalId
        ?? '__campaign_root__'
      ctx.activeDiagnosisScopedObjectiveInstanceId = diagActiveSub?.objectiveInstanceId
      ctx.verificationStepsOnDiagnosis = 0
    }
  }

  // `M13-1-R5 P1-04`: Independent spatial displacement check — on DOM surfaces, ordinary button `pressed/checked/expanded`
  // or label changes on the SAME URL without a `layerV2.sceneKey` change, location-heading change, or pre-verified
  // `StateGraph` spatial edge NEVER create cross-scene topology edges or renew `ProgressLease`!
  const sameUnderlyingSpatialScene = isPixelObs
    ? (perceived.currentStableScope === afterCandidateSceneKey)
    : (computeDialogStrippedDomSceneKey(observation) === computeDialogStrippedDomSceneKey(afterObs))
  const domHeadingBefore = !isPixelObs ? extractDomLocationHeadingFingerprint(observation) : undefined
  const domHeadingAfter = !isPixelObs ? extractDomLocationHeadingFingerprint(afterObs) : undefined
  const hasKnownSpatialGraphEdge = Boolean(
    !isPixelObs
    && perceived.currentStableScope
    && afterCandidateSceneKey
    && perceived.currentStableScope !== afterCandidateSceneKey
    && Object.values(ctx.stateGraph.nodes[perceived.currentStableScope]?.transitions ?? {}).some(
      byTo => Boolean(byTo[afterCandidateSceneKey]),
    ),
  )
  const isTrustedExplicitDomSceneKey = (k?: string): k is string =>
    Boolean(k && !k.startsWith('domscope-') && !k.startsWith('canvas-choice:'))
  const hasIndependentDomSpatialChange = !isPixelObs
    && Boolean(
      (
        isTrustedExplicitDomSceneKey(observation.layerV2?.sceneKey)
        && isTrustedExplicitDomSceneKey(afterObs.layerV2?.sceneKey)
        && observation.layerV2.sceneKey !== afterObs.layerV2.sceneKey
      )
      || (observation.url && afterObs.url && observation.url !== afterObs.url)
      || (domHeadingBefore && domHeadingAfter && domHeadingBefore !== domHeadingAfter)
      || hasKnownSpatialGraphEdge,
    )
  const isInPlaceDomControlMutation = !isPixelObs && !hasIndependentDomSpatialChange
  const isMenuOrModalToggle = (Boolean(observation.hasActiveDialog) !== Boolean(afterObs.hasActiveDialog) && sameUnderlyingSpatialScene)
    || isInPlaceDomControlMutation

  const isSpatialDirectionalMove = chosenPayload.kind === 'act'
    && chosenPayload.action.op === 'press_key'
    && isDirectionalNavigationKey(chosenPayload.action.key, observation.availableKeys)
    && !dialogueOverlayActive
  const allowPixelStateGraphEdge = !isPixelObs
    || !enforceSpatialOnlyPlaceOutcomes
    || isSpatialDirectionalMove
  let committedCanonicalGraphActionSig: string | undefined
  if (
    !suppressPositiveCredit
    && isPromptModeV3OrNewer(ctx.tuning.promptMode)
    && perceived.currentStableScope
    && dispatched
    && allowPixelStateGraphEdge
  ) {
    committedCanonicalGraphActionSig = chosenPayload.kind === 'run_macro'
      ? buildCanonicalStateGraphActionSignature({ macroId: chosenPayload.macroId })
      : buildCanonicalStateGraphActionSignature({
          action: chosenPayload.action,
          elements: observation.elements,
          viewport: observation.viewport,
        })
    if (committedCanonicalGraphActionSig) {
      ctx.stateGraph = recordStateGraphTransition(ctx.stateGraph, {
        fromSceneKey: perceived.currentStableScope,
        toSceneKey: isMenuOrModalToggle ? perceived.currentStableScope : afterCandidateSceneKey,
        actionSig: committedCanonicalGraphActionSig,
        uiChanged: physicalUiChanged,
        stepIndex: cStep,
      })
    }
    else if (!allUnexpected.includes('invalid_state_graph_action_signature')) {
      allUnexpected.push('invalid_state_graph_action_signature')
    }
  }

  const uniquePlacesAfter = Object.keys(ctx.placeMemory.anchors).length
  const initialNarrativeTexts = stepIndex === 1
    ? observation.visibleTextBlocks.slice(0, 8).map(b => b.text)
    : undefined
  const canonicalProgressStep = suppressPositiveCredit
    ? {
        state: ctx.canonicalProgress,
        canonicalProgress: false,
        classification: 'no_surface_change' as const,
      }
    : evaluateAndRecordCanonicalProgress(ctx.canonicalProgress, {
        observationBefore: observation,
        observationAfter: afterObs,
        isPixelObs,
        dispatched,
        uiChanged,
        waitDuringDark: !suppressPositiveCredit && !isUnverifiedUnknownTerminal && isPixelObs && actionOp === 'wait' && Boolean(observation.frameMetrics?.isDarkFrame),
        actionOp,
        actionSummary: chosenPayload.summary,
        actionTargetKey: chosenPayload.targetKey,
        domScopeBefore: (!isPixelObs && observation.elements.length > 0) ? computeDomSceneScopeKey(observation) : undefined,
        domScopeAfter: (!isPixelObs && afterObs.elements.length > 0) ? computeDomSceneScopeKey(afterObs) : undefined,
        sceneKeyBefore: perceived.currentStableScope,
        sceneKeyAfter: afterCandidateSceneKey,
        evalBefore: evalState,
        evalAfter: afterEval,
        uniqueVisitedPlacesBefore: uniquePlacesBefore,
        uniqueVisitedPlacesAfter: uniquePlacesAfter,
        narrativeTextsBefore: initialNarrativeTexts,
        narrativeTextsAfter: newlyAppendedNarrativeTexts,
        consequenceLexicon: ctx.consequenceLexicon,
      })
  ctx.canonicalProgress = canonicalProgressStep.state

  const beforeEntityTableForPredicates = committed.entityTableBeforeCommit
  // `M13-1-R7 P1-03`: Synthetic `post_defeat_stabilized: false -> true` auto-fabrication is DELETED!
  // Post-defeat reorganization (`reorg-post-defeat-*`) MUST consume genuine independent world-observed recovery state!
  const requireWorldObservedEntities = Boolean(ctx.campaignEnabled || isV32Verify)
  const beforeEvalCtxForPredicates: SemanticPredicateContext = {
    observation,
    currentSceneKey: perceived.currentStableScope,
    entitySceneKey: beforeSpatialKey,
    evalState,
    baselineScore: evalState.objectiveScore,
    consecutiveStableFrames: 0,
    hasBottomDialogText: prevStepHadBottomDialogBeforeUpdate,
    canonicalProgress: false,
    entityTable: beforeEntityTableForPredicates,
    stateGraph: ctx.stateGraph,
    currentStepIndex: cStep,
    requireWorldObservedEntities,
  }
  const afterEvalCtxForPredicates: SemanticPredicateContext = {
    observation: afterObs,
    currentSceneKey: afterCandidateSceneKey,
    entitySceneKey: afterSpatialKey,
    evalState: afterEval,
    baselineScore: evalState.objectiveScore,
    consecutiveStableFrames: ctx.consecutiveStableFrames,
    hasBottomDialogText: currStepHasBottomDialogText,
    canonicalProgress: canonicalProgressStep.canonicalProgress,
    entityTable: ctx.entityTable,
    stateGraph: ctx.stateGraph,
    currentStepIndex: cStep,
    requireWorldObservedEntities,
  }

  let activeObjectiveIdBeforeAdvance: string | undefined
  let activeObjectiveInstanceIdBeforeAdvance: string | undefined
  let activeWasMaintenanceBeforeAdvance = false
  let advancedObjectiveIds: string[] = []
  let completedNodesFromAdvance: typeof ctx.objectiveTree.subgoals = []
  if (isPromptModeV3OrNewer(ctx.tuning.promptMode) && ctx.objectiveTree.subgoals.length > 0) {
    const activeBefore = getActiveSubgoal(ctx.objectiveTree)
    activeObjectiveIdBeforeAdvance = activeBefore?.objectiveId
    activeObjectiveInstanceIdBeforeAdvance = activeBefore?.objectiveInstanceId
    activeWasMaintenanceBeforeAdvance = Boolean(activeBefore && isMaintenanceObjectiveNode(activeBefore))
    if (!suppressPositiveCredit) {
      const cleanPhysicalDispatched = dispatched && commitUnexpectedEffects.length === 0
      const hasIndependentSpatialDisplacement = Boolean(
        cleanPhysicalDispatched
        && physicalUiChanged
        && !isMenuOrModalToggle
        && (isPixelObs
          ? (
              isSpatialDirectionalMove
              && beforePlaceId !== undefined
              && afterPlaceId !== undefined
              && beforePlaceId !== afterPlaceId
              && !afterObs.frameMetrics?.isDarkFrame
              && ctx.currentPlaceResult?.status !== 'ambiguous'
            )
          : (
              hasIndependentDomSpatialChange
              && perceived.currentStableScope !== undefined
              && afterCandidateSceneKey !== undefined
              && perceived.currentStableScope !== afterCandidateSceneKey
              && !sameUnderlyingSpatialScene
            )),
      )
      const remainingDirectedDistance = (activeBefore?.targetSceneKey && hasIndependentSpatialDisplacement)
        ? computeVerifiedDirectedRemainingDistance({
            fromNodeKey: afterCandidateSceneKey,
            targetNodeKey: activeBefore.targetSceneKey,
            stateGraph: ctx.stateGraph,
            placeMemory: ctx.placeMemory,
          })
        : undefined
      const worldlineMsCountBeforeAdv = Object.keys(ctx.campaignState.ratchet.worldlineProgress).length
      const globalPrereqBeforeAdv = computePrerequisiteStateVersion(ctx.entityTable, undefined)
      const advanced = advanceObjectiveTreeOnStep(
        ctx.objectiveTree,
        afterEvalCtxForPredicates,
        cStep,
        {
          remainingDirectedDistance,
          dispatched: cleanPhysicalDispatched,
          uiChanged: physicalUiChanged,
          hasIndependentSpatialDisplacement,
          isMenuOrModalToggle,
          beforeEvalCtx: beforeEvalCtxForPredicates,
          leaseLedgerByScopeKey: ctx.campaignState.leaseLedgerByScopeKey,
          worldlineMilestoneCount: worldlineMsCountBeforeAdv,
          prereqStateVersion: globalPrereqBeforeAdv,
        },
      )
      ctx.objectiveTree = advanced.tree
      advancedObjectiveIds = advanced.advancedObjectiveIds
      completedNodesFromAdvance = advanced.completedNodesThisStep

      if (activeBefore) {
        const updatedActiveNode = activeBefore.objectiveInstanceId
          ? (
              ctx.objectiveTree.subgoals.find(n => n.objectiveInstanceId === activeBefore.objectiveInstanceId)
              ?? ctx.objectiveTree.subgoals.find(n => n.objectiveId === activeBefore.objectiveId)
            )
          : ctx.objectiveTree.subgoals.find(n => n.objectiveId === activeBefore.objectiveId)
        if (updatedActiveNode) {
          const worldlineMsCount = Object.keys(ctx.campaignState.ratchet.worldlineProgress).length
          const linkedLeadForScope = Object.values(ctx.timelineMemory.leadLedger.leads).find(l => l.objectiveId === updatedActiveNode.objectiveId)
          const causalScopePrereq = computePrerequisiteStateVersion(
            ctx.entityTable,
            linkedLeadForScope?.requiredPrerequisite ? [linkedLeadForScope.requiredPrerequisite] : undefined,
          )
          const targetFp = (updatedActiveNode.targetSceneKey ?? updatedActiveNode.title).trim().toLowerCase()
          const scopeKey = updatedActiveNode.leaseScopeKey ?? resolveCanonicalObjectiveSpecScopeKey({
            spec: updatedActiveNode,
            taskSemanticKey: linkedLeadForScope ? computeCanonicalLeadTaskSemanticKey(linkedLeadForScope) : undefined,
            targetFingerprint: targetFp,
            prereqStateVersion: causalScopePrereq,
            worldlineMilestoneCount: worldlineMsCount,
          })
          const priorRec = ctx.campaignState.leaseLedgerByScopeKey[scopeKey]
          const prevLease = ctx.campaignState.progressLeases[updatedActiveNode.objectiveId]
          const isStalledNow = Boolean(priorRec?.stalled || advanced.budgetExpiredObjectiveId === updatedActiveNode.objectiveId)
          const resolvedBestDist = updatedActiveNode.bestRemainingDistance ?? priorRec?.bestRemainingDistance
          const resolvedHorizon = updatedActiveNode.leaseHorizonSteps
            ?? priorRec?.leaseHorizonSteps
            ?? prevLease?.leaseHorizonSteps
            ?? activeBefore.maxStepsBudget
          // `M13-1-R7 P1-05`: Always preserve `leaseHorizonSteps` in `leaseLedgerByScopeKey`!
          ctx.campaignState.leaseLedgerByScopeKey[scopeKey] = {
            leaseScopeKey: scopeKey,
            ...(resolvedBestDist !== undefined ? { bestRemainingDistance: resolvedBestDist } : {}),
            cumulativeActiveSteps: updatedActiveNode.stepsSpent,
            stepsSinceLastRenewal: updatedActiveNode.stepsSinceLastRenewal ?? 0,
            leaseHorizonSteps: resolvedHorizon,
            leaseExtensionsCount: updatedActiveNode.leaseExtensionsCount ?? 0,
            effectiveMaxActiveSteps: updatedActiveNode.maxStepsBudget,
            stalled: isStalledNow,
          }
          const prevBudget = ctx.campaignState.activeObjectiveBudgets[updatedActiveNode.objectiveId]
          ctx.campaignState.activeObjectiveBudgets[updatedActiveNode.objectiveId] = {
            objectiveId: updatedActiveNode.objectiveId,
            baseMaxActiveSteps: prevBudget?.baseMaxActiveSteps ?? activeBefore.maxStepsBudget,
            effectiveMaxActiveSteps: updatedActiveNode.maxStepsBudget,
            activeStepsSpent: updatedActiveNode.stepsSpent,
            leaseExtensionsCount: updatedActiveNode.leaseExtensionsCount ?? 0,
          }
          ctx.campaignState.progressLeases[updatedActiveNode.objectiveId] = {
            objectiveId: updatedActiveNode.objectiveId,
            targetFingerprint: prevLease?.targetFingerprint ?? targetFp,
            leaseScopeKey: scopeKey,
            leaseHorizonSteps: resolvedHorizon,
            leaseExtensionSteps: prevLease?.leaseExtensionSteps ?? Math.max(8, Math.round(activeBefore.maxStepsBudget * 0.75)),
            stepsSinceLastRenewal: updatedActiveNode.stepsSinceLastRenewal ?? 0,
            ...(resolvedBestDist !== undefined ? { bestRemainingDistance: resolvedBestDist } : {}),
            verifiedWaypointKeys: (
              advanced.leaseRenewedObjectiveId === updatedActiveNode.objectiveId
              && afterCandidateSceneKey
              && !(prevLease?.verifiedWaypointKeys ?? []).includes(afterCandidateSceneKey)
            )
              ? [...(prevLease?.verifiedWaypointKeys ?? []), afterCandidateSceneKey].slice(-256)
              : [...(prevLease?.verifiedWaypointKeys ?? [])],
            lastRenewedAtStep: advanced.leaseRenewedObjectiveId === updatedActiveNode.objectiveId
              ? cStep
              : (prevLease?.lastRenewedAtStep ?? updatedActiveNode.activatedAtStep ?? cStep),
            stalled: isStalledNow,
          }
          const stronglyCompletedNow = updatedActiveNode.status === 'completed' && isCertifiedStrongSubgoalCompletion(updatedActiveNode)
          if (ctx.campaignState.goals[updatedActiveNode.objectiveId]) {
            ctx.campaignState.goals[updatedActiveNode.objectiveId] = {
              ...ctx.campaignState.goals[updatedActiveNode.objectiveId]!,
              activeStepsSpent: updatedActiveNode.stepsSpent,
              maxActiveStepsBudget: updatedActiveNode.maxStepsBudget,
              ...(advanced.leaseRenewedObjectiveId === updatedActiveNode.objectiveId || stronglyCompletedNow
                ? { lastVerifiedProgressStep: cStep }
                : {}),
              ...(updatedActiveNode.status === 'completed'
                ? { status: stronglyCompletedNow ? 'verified' : 'invalidated' }
                : {}),
            }
          }
          if (stronglyCompletedNow) {
            ctx.verifiedPreemptorGoalIds.add(updatedActiveNode.objectiveId)
            if (updatedActiveNode.preemptionInstanceId) {
              ctx.verifiedPreemptorInstanceIds.add(updatedActiveNode.preemptionInstanceId)
              if (!ctx.campaignState.verifiedPreemptorInstanceIds?.includes(updatedActiveNode.preemptionInstanceId)) {
                ctx.campaignState.verifiedPreemptorInstanceIds = [
                  ...(ctx.campaignState.verifiedPreemptorInstanceIds ?? []),
                  updatedActiveNode.preemptionInstanceId,
                ]
              }
            }
            // `M13-1-R5 P0-02 A` & `P1-10 D`: NEVER register auxiliary `maintenance` objectives (`verify-*`, `survival-*`,
            // `reorg-post-defeat-*`, `auto-return-*`) into `ctx.resolvedObjectiveIds` — only true progression goals enter!
            if (!isMaintenanceObjectiveNode(updatedActiveNode))
              ctx.resolvedObjectiveIds.add(updatedActiveNode.objectiveId)
          }
          // `M13-1-R8 P1-02`: Route Stage 6 auto-promotion through the exact same unified cross-structure sync helper,
          // matching by `objectiveInstanceId !== updatedActiveNode.objectiveInstanceId` so same-ID new instances ALSO sync!
          if ((ctx.campaignEnabled || ctx.goalMode === 'autonomous') && updatedActiveNode.status !== 'active') {
            const promotedActive = getActiveSubgoal(ctx.objectiveTree)
            if (
              promotedActive
              && (
                promotedActive.objectiveInstanceId !== updatedActiveNode.objectiveInstanceId
                || promotedActive.objectiveId !== updatedActiveNode.objectiveId
              )
            ) {
              const syncedPromoted = syncCampaignAndLeadsWithActiveObjective({
                campaignEnabled: ctx.campaignEnabled,
                campaignState: ctx.campaignState,
                objectiveTree: ctx.objectiveTree,
                leadLedger: ctx.timelineMemory.leadLedger,
                activeLayer: 'standard_p0_p1_p2',
                activateLinkedLeads: true,
                sceneKey: afterCandidateSceneKey ?? perceived.currentStableScope,
                stepIndex: cStep,
                prereqStateVersion: globalPrereqBeforeAdv,
                worldlineMilestoneCount: worldlineMsCountBeforeAdv,
              })
              ctx.campaignState = syncedPromoted.campaignState
              ctx.timelineMemory = {
                ...ctx.timelineMemory,
                leadLedger: syncedPromoted.leadLedger,
              }
            }
            else if (!promotedActive && ctx.campaignState.activeGoalId === updatedActiveNode.objectiveId) {
              ctx.campaignState.activeGoalId = undefined
              ctx.campaignState.activeLayer = undefined
            }
          }
        }
      }
    }
  }
  const measuredGoalIdThisStep = activeObjectiveIdBeforeAdvance
    ?? ctx.campaignState.activeGoalId
    ?? '__campaign_root__'
  const measuredGoalInstanceKey = activeObjectiveInstanceIdBeforeAdvance
    ?? `goal:${measuredGoalIdThisStep}:e${ctx.reflectionState.timelineEpoch}`
  ctx.lastImpasseMeasuredObjectiveId = measuredGoalIdThisStep
  ctx.lastImpasseMeasuredObjectiveInstanceId = measuredGoalInstanceKey

  const addedBeatsThisStep = ctx.timelineMemory.episodicBeats.slice(ctx.lastCertifiedBeatCount)
  ctx.lastCertifiedBeatCount = ctx.timelineMemory.episodicBeats.length
  // `M13-1-R7 P0-02 B`: Consume the exact `completedNodesFromAdvance` instances completed on THIS step —
  // NEVER re-filter `ctx.objectiveTree.subgoals` by `objectiveId` (which could match historical same-ID nodes)!
  const rawCompletedSubgoalsThisStep = !suppressPositiveCredit
    ? completedNodesFromAdvance
    : []
  // `M13-1-R5 P1-10 D`: Lock `isMaintenanceExecutionStep` from the pre-dispatch active objective role AND any completed
  // maintenance objective so the ENTIRE maintenance span (both mid-flight steps and completion step!) isolates
  // MRS milestones/score/beats, landmarks, tombstones, `ProgressRatchet`, and positive cross-episode distillation!
  const maintenanceSubgoalsThisStep = rawCompletedSubgoalsThisStep.filter(sub => isMaintenanceObjectiveNode(sub))
  const isMaintenanceExecutionStep = committed.maintenanceLockedBeforeCommit
    || activeWasMaintenanceBeforeAdvance
    || maintenanceSubgoalsThisStep.length > 0
  const progressionSubgoalsThisStep = isMaintenanceExecutionStep
    ? []
    : rawCompletedSubgoalsThisStep.filter(sub => !isMaintenanceObjectiveNode(sub))

  const afterPlaceAnchor = afterPlaceId
    ? ctx.placeMemory.anchors.find(anchor => anchor.placeId === afterPlaceId)
    : undefined
  const certifiedNewLandmarkId = (
    !suppressPositiveCredit
    && !isMaintenanceExecutionStep
    && afterPlaceId
    && afterPlaceAnchor?.isLandmark
    && !landmarkPlaceIdsBefore.has(afterPlaceId)
    && !afterObs.frameMetrics?.isDarkFrame
  )
    ? afterPlaceId
    : undefined

  const mrsStage6 = await recordStepAndMaybeScheduleReflection({
    state: ctx.reflectionState,
    sessionId: ctx.sessionId,
    gameId: ctx.profile.gameId,
    goal: ctx.effectiveGoal,
    goalMode: ctx.goalMode,
    runPolicy: ctx.runPolicy,
    hasSavedCheckpoints: ctx.checkpoints.length > 0,
    stepIndex: cStep,
    beforeObservation: observation,
    afterObservation: afterObs,
    beforeSceneKey: perceived.currentStableScope,
    afterSceneKey: afterCandidateSceneKey,
    beforePlaceId,
    afterPlaceId,
    newNonDarkLandmarkPlaceId: certifiedNewLandmarkId,
    beforeScore: evalState.objectiveScore,
    afterScore: afterEval.objectiveScore,
    chosenPayload,
    dispatched,
    uiChanged: physicalUiChanged,
    canonicalProgress: isMaintenanceExecutionStep ? false : canonicalProgressStep.canonicalProgress,
    suppressPositiveCredit,
    isMaintenanceStep: isMaintenanceExecutionStep,
    completedSubgoalsThisStep: progressionSubgoalsThisStep.length > 0 ? progressionSubgoalsThisStep : undefined,
    addedEpisodicBeatsThisStep: (!isMaintenanceExecutionStep && addedBeatsThisStep.length > 0) ? addedBeatsThisStep : undefined,
    memoryLedger: ctx.memoryLedger,
    modelRegistry: ctx.modelRegistry,
    onRecoveryEvent: ctx.onRecoveryEvent,
    awaitInFlightForDeterministicCalibration: ctx.awaitReflectorInFlight,
  })

  // `M13-1-R7 P1-NEW-02`: Update strictly goal-instance-scoped stall counters so newly activated goals
  // NEVER inherit a previous goal's `consecutiveNoChange`, `consecutiveNonProgress`, or EWMA pressure!
  const prevGoalStall = ctx.goalScopedStallCounters.get(measuredGoalInstanceKey) ?? {
    consecutiveNoChange: 0,
    consecutiveNonProgress: 0,
    contradictedSteps: 0,
  }
  const latestRingOutcome = ctx.reflectionState.ringBuffer.at(-1)?.outcome.expectationStatus
  ctx.goalScopedStallCounters.set(measuredGoalInstanceKey, {
    consecutiveNoChange: (verifiedProgress || isTransientAsyncAdvance || (actionOp === 'wait' && pixelWaitOnDark))
      ? 0
      : prevGoalStall.consecutiveNoChange + 1,
    consecutiveNonProgress: canonicalProgressStep.canonicalProgress
      ? 0
      : prevGoalStall.consecutiveNonProgress + 1,
    contradictedSteps: latestRingOutcome === 'satisfied'
      ? 0
      : (latestRingOutcome === 'contradicted' ? prevGoalStall.contradictedSteps + 1 : prevGoalStall.contradictedSteps),
  })
  ctx.syncOpenImpasseAtStepEnd?.()

  // `M13-1-R6/R7/FINAL P1-10 A`: Resource numeric recovery (`survival-*`) CANNOT register an arbitrary location into
  // `knownSafeAnchorKeys` — ONLY independent world-observed `safe` status qualifies, while `explicitly_unsafe` evicts cache!
  ctx.campaignState.knownSafeAnchorKeys = syncKnownSafeAnchorCacheForScene(
    ctx.campaignState.knownSafeAnchorKeys,
    afterSpatialKey,
    afterSafeAnchorStatus,
    !suppressPositiveCredit && !afterEval.isTerminal,
  )

  // `M13-1-R7 P1-06`: Derive real `(subjectEntityId, effectFingerprint)` from verified interaction evidence and
  // persist into `ctx.stateGraph` so Local, BFS, and Pixel P2 share the exact same `(subjectEntityId, effectId)` identity!
  let observedStepSubjectEntityId: string | undefined
  let observedStepEffectId: string | undefined
  if (!suppressPositiveCredit && dispatched && committedCanonicalGraphActionSig && perceived.currentStableScope) {
    if (chosenPayload.kind === 'act') {
      const targetedEls = resolveActionTargets(chosenPayload.action, observation.elements, observation.viewport)
      const explicitTargetEntity = targetedEls
        .map(el => el.entityId?.trim())
        .find(eid => Boolean(eid && !/^ent[-_]/i.test(eid) && !/^(?:opt|option|choice|btn|button|e|ov|d)\d*$/i.test(eid)))
      if (explicitTargetEntity)
        observedStepSubjectEntityId = explicitTargetEntity
    }
    const worldEntityDeltas: string[] = []
    for (const [ek, afterRec] of Object.entries(ctx.entityTable.entities)) {
      if (ek.startsWith('resource_channel_'))
        continue
      const afterBag = afterRec.worldObservedAttrs
      const afterMetaBag = afterRec.worldObservedMeta
      if (!afterBag || !afterMetaBag)
        continue
      const beforeBag = beforeEntityTableForPredicates.entities[ek]?.worldObservedAttrs
      for (const [ak, av] of Object.entries(afterBag)) {
        const meta = afterMetaBag[ak]
        if (!meta || meta.origin !== 'world_observed' || meta.observedAtStep !== cStep || meta.observedPhase !== 'after')
          continue
        const bv = beforeBag?.[ak]
        if (bv !== av) {
          if (!observedStepSubjectEntityId)
            observedStepSubjectEntityId = ek
          worldEntityDeltas.push(`${ek}.${ak}=${JSON.stringify(av)}`)
        }
      }
    }
    if (worldEntityDeltas.length > 0) {
      worldEntityDeltas.sort()
      observedStepEffectId = `eff:world_delta:${worldEntityDeltas.join('&')}`
    }
    else if (
      !isMenuOrModalToggle
      && afterCandidateSceneKey
      && afterCandidateSceneKey !== perceived.currentStableScope
    ) {
      observedStepEffectId = `eff:scene_to:${afterCandidateSceneKey.trim().toLowerCase()}`
    }
    if (observedStepSubjectEntityId || observedStepEffectId) {
      ctx.stateGraph = recordStateGraphActionBinding(ctx.stateGraph, {
        sceneKey: perceived.currentStableScope,
        actionSig: committedCanonicalGraphActionSig,
        ...(observedStepSubjectEntityId ? { subjectEntityId: observedStepSubjectEntityId } : {}),
        ...(observedStepEffectId ? { effectFingerprint: observedStepEffectId } : {}),
        stepIndex: cStep,
      })
    }
  }

  // `M13-1-R3 P1-06`, `P1-07`, `P1-10C`, & `P0-02C`: Settle maintenance events, certified strong milestones,
  // step-free `MilestoneTombstone`s, `ProgressRatchet`, and live in-session `KnowledgeVerificationProof`s!
  if (!suppressPositiveCredit) {
    for (const _maintSub of maintenanceSubgoalsThisStep) {
      ctx.campaignState.ratchet = advanceProgressRatchet(ctx.campaignState.ratchet, {
        isMaintenanceOnly: true,
      }).state
    }

    const afterDialogueEnum = extractObservedDialogueEnumeration(afterObs)
    const afterOptionsBySubject = afterDialogueEnum.optionsBySubject
    const resolveSubjectBaselineOptions = (entityId?: string): { options: string[], known: boolean } => {
      if (!entityId)
        return { options: [], known: false }
      const slug = normalizeSemanticSubjectSlug(entityId)
      const rawLower = entityId.trim().toLowerCase()
      const known = Boolean(
        (slug && afterDialogueEnum.enumeratedSubjects.has(slug))
        || (rawLower && afterDialogueEnum.enumeratedSubjects.has(rawLower)),
      )
      if (!known)
        return { options: [], known: false }
      const opts = (slug ? afterOptionsBySubject[slug] : undefined)
        ?? afterOptionsBySubject[rawLower]
        ?? []
      return { options: opts, known: true }
    }
    let recordedSubgoalMilestone = false
    for (const sub of progressionSubgoalsThisStep) {
      if (!isCertifiedStrongSubgoalCompletion(sub)) {
        const weakLeads = Object.entries(ctx.timelineMemory.leadLedger.leads)
          .filter(([, l]) => l.objectiveId === sub.objectiveId && l.status === 'active')
        if (weakLeads.length > 0) {
          const nextLeads = { ...ctx.timelineMemory.leadLedger.leads }
          for (const [lid, wl] of weakLeads) {
            nextLeads[lid] = canResolveLeadWithCertifiedSubgoal(wl, sub)
              ? { ...wl, status: 'resolved', updatedAtStep: cStep }
              : { ...wl, status: 'actionable', objectiveId: undefined, updatedAtStep: cStep }
          }
          ctx.timelineMemory = {
            ...ctx.timelineMemory,
            leadLedger: {
              revision: ctx.timelineMemory.leadLedger.revision + 1,
              leads: nextLeads,
            },
          }
        }
        continue
      }
      const semMsKey = computeSemanticSubgoalMilestoneKey(sub)
      ctx.campaignState.ratchet = advanceProgressRatchet(ctx.campaignState.ratchet, {
        milestone: {
          milestoneKey: semMsKey,
          kind: 'obstacle_cleared',
          summary: sub.title,
          verifiedAtStep: cStep,
          timelineEpoch: ctx.campaignState.timelineEpoch,
          evidenceRefs: [...afterObs.evidenceRefs],
        },
      }).state
      recordedSubgoalMilestone = true

      const linkedLeadsForSub = Object.values(ctx.timelineMemory.leadLedger.leads)
        .filter(l => l.objectiveId === sub.objectiveId)
      if (linkedLeadsForSub.length > 0) {
        const nextLeads = { ...ctx.timelineMemory.leadLedger.leads }
        let changedLeads = false
        for (const linkedLead of linkedLeadsForSub) {
          const subjectAligned = canResolveLeadWithCertifiedSubgoal(linkedLead, sub)
          if (linkedLead.status === 'active') {
            nextLeads[linkedLead.leadId] = subjectAligned
              ? {
                  ...linkedLead,
                  status: 'resolved',
                  updatedAtStep: cStep,
                }
              : {
                  ...linkedLead,
                  status: 'actionable',
                  objectiveId: undefined,
                  updatedAtStep: cStep,
                }
            changedLeads = true
          }
          if (!subjectAligned)
            continue
          const causalPrereqVer = computePrerequisiteStateVersion(
            ctx.entityTable,
            linkedLead.requiredPrerequisite ? [linkedLead.requiredPrerequisite] : undefined,
          )
          const tombScene = linkedLead.targetSceneHint ?? afterCandidateSceneKey ?? perceived.currentStableScope
          const canonLeadTomb = computeCanonicalLeadTombstoneIdentity(linkedLead)
          const canonPredEff = observedStepEffectId ?? computeCanonicalPredicateEffectId(sub.advanceWhen)
          ctx.leadObservedEffectByLeadId.set(linkedLead.leadId, canonPredEff)
          const leadBaseline = resolveSubjectBaselineOptions(canonLeadTomb.subjectEntityId)
          const subjectCandidates = [...new Set([
            canonLeadTomb.subjectFingerprint,
            linkedLead.leadId,
          ].map(s => s.trim()).filter(Boolean))]
          const assocActions = committedCanonicalGraphActionSig ? [committedCanonicalGraphActionSig] : []
          for (const subj of subjectCandidates) {
            const tomb = createMilestoneTombstone({
              milestoneId: semMsKey,
              scope: 'timeline',
              timelineEpoch: ctx.campaignState.timelineEpoch,
              subjectFingerprint: subj,
              // `M13-1-R8 P1-06`: Lead tombstones and interaction tombstones share the EXACT same observed effect identity!
              effectFingerprint: canonPredEff,
              subjectSceneKey: tombScene,
              subjectEntityId: canonLeadTomb.subjectEntityId,
              prereqStateVersion: causalPrereqVer,
              baselineOptionSignatures: leadBaseline.options,
              baselineOptionsKnown: leadBaseline.known,
              ...(assocActions.length > 0 ? { associatedActionSignatures: assocActions } : {}),
              verifiedAtStep: cStep,
              evidenceRefs: [...afterObs.evidenceRefs],
            })
            ctx.campaignState.tombstones = upsertMilestoneTombstone(ctx.campaignState.tombstones, tomb)
          }
          if (committedCanonicalGraphActionSig && perceived.currentStableScope) {
            const resolvedInteractSubject = observedStepSubjectEntityId ?? canonLeadTomb.subjectEntityId
            ctx.stateGraph = recordStateGraphActionBinding(ctx.stateGraph, {
              sceneKey: perceived.currentStableScope,
              actionSig: committedCanonicalGraphActionSig,
              subjectEntityId: resolvedInteractSubject,
              effectFingerprint: canonPredEff,
              stepIndex: cStep,
            })
            const canonInteract = computeCanonicalInteractionTombstoneIdentity(
              perceived.currentStableScope,
              committedCanonicalGraphActionSig,
              {
                subjectEntityId: resolvedInteractSubject,
                effectId: canonPredEff,
              },
            )
            const interactBaseline = resolveSubjectBaselineOptions(canonInteract.subjectEntityId)
            ctx.campaignState.tombstones = upsertMilestoneTombstone(
              ctx.campaignState.tombstones,
              createMilestoneTombstone({
                milestoneId: semMsKey,
                scope: 'timeline',
                timelineEpoch: ctx.campaignState.timelineEpoch,
                subjectFingerprint: canonInteract.subjectFingerprint,
                effectFingerprint: canonInteract.effectFingerprint,
                subjectSceneKey: perceived.currentStableScope,
                subjectEntityId: canonInteract.subjectEntityId,
                prereqStateVersion: causalPrereqVer,
                baselineOptionSignatures: interactBaseline.options,
                baselineOptionsKnown: interactBaseline.known,
                associatedActionSignatures: [committedCanonicalGraphActionSig],
                verifiedAtStep: cStep,
                evidenceRefs: [...afterObs.evidenceRefs],
              }),
            )
          }
        }
        if (changedLeads) {
          ctx.timelineMemory = {
            ...ctx.timelineMemory,
            leadLedger: {
              revision: ctx.timelineMemory.leadLedger.revision + 1,
              leads: nextLeads,
            },
          }
        }
      }
      else if (committedCanonicalGraphActionSig && perceived.currentStableScope) {
        const canonSubgoalEff = observedStepEffectId ?? computeCanonicalPredicateEffectId(sub.advanceWhen)
        const subProofEntity = observedStepSubjectEntityId
          ?? sub.completionProof?.subjectValue?.trim()
          ?? sub.completionProof?.subjectKey?.trim()
          ?? undefined
        ctx.stateGraph = recordStateGraphActionBinding(ctx.stateGraph, {
          sceneKey: perceived.currentStableScope,
          actionSig: committedCanonicalGraphActionSig,
          ...(subProofEntity ? { subjectEntityId: subProofEntity } : {}),
          effectFingerprint: canonSubgoalEff,
          stepIndex: cStep,
        })
        const canonInteract = computeCanonicalInteractionTombstoneIdentity(
          perceived.currentStableScope,
          committedCanonicalGraphActionSig,
          {
            subjectEntityId: subProofEntity,
            effectId: canonSubgoalEff,
          },
        )
        const interactBaseline = resolveSubjectBaselineOptions(canonInteract.subjectEntityId)
        const tomb = createMilestoneTombstone({
          milestoneId: semMsKey,
          scope: 'timeline',
          timelineEpoch: ctx.campaignState.timelineEpoch,
          subjectFingerprint: canonInteract.subjectFingerprint,
          effectFingerprint: canonInteract.effectFingerprint,
          subjectSceneKey: perceived.currentStableScope,
          subjectEntityId: canonInteract.subjectEntityId,
          prereqStateVersion: computePrerequisiteStateVersion(ctx.entityTable, undefined),
          baselineOptionSignatures: interactBaseline.options,
          baselineOptionsKnown: interactBaseline.known,
          associatedActionSignatures: [committedCanonicalGraphActionSig],
          verifiedAtStep: cStep,
          evidenceRefs: [...afterObs.evidenceRefs],
        })
        ctx.campaignState.tombstones = upsertMilestoneTombstone(ctx.campaignState.tombstones, tomb)
      }
    }
    if (!recordedSubgoalMilestone && !isMaintenanceExecutionStep && mrsStage6.certifiedMilestoneKey) {
      ctx.campaignState.ratchet = advanceProgressRatchet(ctx.campaignState.ratchet, {
        milestone: {
          milestoneKey: mrsStage6.certifiedMilestoneKey,
          kind: 'chapter_milestone',
          summary: mrsStage6.certifiedMilestoneKey,
          verifiedAtStep: cStep,
          timelineEpoch: ctx.campaignState.timelineEpoch,
          evidenceRefs: [...afterObs.evidenceRefs],
        },
      }).state
    }
  }

  // `M13-Int-FINAL P0-05` & `P1-05`: Evaluate `EpistemicSupervisor` (`M13-3`) sandbox FIRST as the
  // SINGLE verification authority BEFORE kernel `stagedExternalHypotheses` proof minting!
  // Also binds local failed probe attempts strictly to pre-commit `objectiveInstanceId`, and immediately
  // cancels active/pending `verify-*` tasks + releases suspended frontier when sandbox falsifies/expires a hypothesis.
  const sandboxVerifiedOpaqueIds = new Set<string>()
  const cancelVerifyTasksForDeadHypotheses = (deadIds: ReadonlySet<string>): void => {
    if (deadIds.size === 0)
      return
    const deadVerifyGoalIds = new Set<string>()
    for (const sub of ctx.objectiveTree.subgoals) {
      if ((sub.status !== 'active' && sub.status !== 'pending') || !sub.objectiveId.startsWith('verify-'))
        continue
      const suffix = sub.objectiveId.slice('verify-'.length)
      const mappedSandbox = ctx.epistemicOpaqueToSandboxHypId.get(suffix)
      const mappedOpaque = ctx.epistemicSandboxToOpaqueHypId.get(suffix)
      if (
        deadIds.has(suffix)
        || (mappedSandbox !== undefined && deadIds.has(mappedSandbox))
        || (mappedOpaque !== undefined && deadIds.has(mappedOpaque))
      ) {
        deadVerifyGoalIds.add(sub.objectiveId)
      }
    }
    if (deadVerifyGoalIds.size === 0)
      return
    const releasedSuspendedIds = new Set<string>()
    ctx.campaignState.bookmarks = ctx.campaignState.bookmarks.filter((bm) => {
      if (bm.preemptingObjectiveId && deadVerifyGoalIds.has(bm.preemptingObjectiveId)) {
        releasedSuspendedIds.add(bm.suspendedObjectiveId)
        return false
      }
      return true
    })
    for (const deadGoalId of deadVerifyGoalIds) {
      if (ctx.campaignState.goals[deadGoalId]) {
        ctx.campaignState.goals[deadGoalId] = {
          ...ctx.campaignState.goals[deadGoalId]!,
          status: 'invalidated',
        }
      }
      delete ctx.campaignState.progressLeases[deadGoalId]
      if (ctx.campaignState.activeGoalId === deadGoalId) {
        ctx.campaignState.activeGoalId = undefined
        ctx.campaignState.activeLayer = undefined
      }
    }
    let resumedFrontier = false
    ctx.objectiveTree = {
      ...ctx.objectiveTree,
      revision: ctx.objectiveTree.revision + 1,
      subgoals: ctx.objectiveTree.subgoals.map((n) => {
        if (deadVerifyGoalIds.has(n.objectiveId))
          return { ...n, status: 'abandoned' as const }
        if (!resumedFrontier && n.status === 'suspended' && releasedSuspendedIds.has(n.objectiveId)) {
          resumedFrontier = true
          ctx.campaignState.activeGoalId = n.objectiveId
          ctx.campaignState.activeLayer = 'standard_p0_p1_p2'
          if (ctx.campaignState.goals[n.objectiveId]) {
            ctx.campaignState.goals[n.objectiveId] = {
              ...ctx.campaignState.goals[n.objectiveId]!,
              status: 'active',
            }
          }
          return { ...n, status: 'active' as const }
        }
        return n
      }),
    }
  }

  if (ctx.epistemicSupervisor) {
    const preCommitGoalIdForEp = committed.activeObjectiveBeforeCommit?.objectiveId
      ?? getActiveSubgoal(ctx.objectiveTree)?.objectiveId
      ?? ctx.campaignState.activeGoalId
      ?? '__campaign_root__'
    const preCommitGoalInstanceIdForEp = committed.activeObjectiveBeforeCommit?.objectiveInstanceId
      ?? getActiveSubgoal(ctx.objectiveTree)?.objectiveInstanceId
      ?? `goal:${preCommitGoalIdForEp}:e${ctx.reflectionState.timelineEpoch}`
    const afterEpObsId = `obs:${afterObs.surfaceHash}:s${cStep}:after`
    const beforeEpObsId = ctx.epistemicBeforeObsId ?? `obs:${observation.surfaceHash}:s${cStep}:before`
    const afterEpSnapshot = buildAuthoritativeObservationSnapshot({
      observation: afterObs,
      evalState: afterEval,
      entityTable: ctx.entityTable,
      currentSceneKey: afterCandidateSceneKey ?? perceived.currentStableScope,
      timelineId: ctx.timelineId,
      timelineEpoch: ctx.reflectionState.timelineEpoch,
      stepIndex: cStep,
      evidenceId: afterEpObsId,
    })
    ctx.epistemicSupervisor.sandbox.advanceTrustedStep(cStep)
    ctx.epistemicStepObservedRecords[afterEpObsId] = createTrustedObservedEvidenceFromSurface(afterObs, {
      evidenceId: afterEpObsId,
      timelineId: ctx.timelineId,
      timelineEpoch: ctx.reflectionState.timelineEpoch,
      stepIndex: cStep,
      obstacleContextTag: preCommitGoalIdForEp,
      allowedKeys: afterObs.availableKeys,
    })

    const stepActionSigForEp = `${actionOp}:${chosenPayload.targetKey ?? chosenPayload.summary}`
    const stepHadProgress = Boolean(
      !suppressPositiveCredit
      && !isUnverifiedUnknownTerminal
      && (canonicalProgressStep.canonicalProgress || (uiChanged && allUnexpected.length === 0 && !nonCampaignExplicitLoss)),
    )
    const deadSandboxAndOpaqueIds = new Set<string>()
    const markSandboxHypothesisDead = (sandboxHypId: string, opaqueId?: string): void => {
      deadSandboxAndOpaqueIds.add(sandboxHypId)
      ctx.activeExternalHypothesisIds.delete(sandboxHypId)
      ctx.revokedHypothesisIds.add(sandboxHypId)
      ctx.unverifiedHypothesisIds.add(sandboxHypId)
      if (opaqueId) {
        deadSandboxAndOpaqueIds.add(opaqueId)
        ctx.activeExternalHypothesisIds.delete(opaqueId)
        ctx.revokedHypothesisIds.add(opaqueId)
        ctx.unverifiedHypothesisIds.add(opaqueId)
        const stagedRec = ctx.stagedExternalHypotheses.get(opaqueId)
        if (stagedRec && stagedRec.status === 'unverified') {
          stagedRec.status = 'falsified'
        }
      }
    }

    if (dispatched && receiptClosed && committed.commitTransactionId) {
      const dispatchRecord = mapAtomicActionToEpistemicProbeDispatch({
        action: chosenPayload.kind === 'act' ? chosenPayload.action : undefined,
        actionSummary: chosenPayload.summary,
        receiptId: committed.commitTransactionId,
        stepIndex: cStep,
        timelineId: ctx.timelineId,
        timelineEpoch: ctx.reflectionState.timelineEpoch,
        beforeObservationId: beforeEpObsId,
        afterObservationId: afterEpObsId,
      })
      ctx.epistemicSupervisor.sandbox.recordTrustedProbeOutcomeAndDispatch({
        afterObservation: afterEpSnapshot,
        dispatch: {
          receiptId: dispatchRecord.receiptId,
          stepIndex: dispatchRecord.stepIndex,
          timelineId: dispatchRecord.timelineId,
          timelineEpoch: dispatchRecord.timelineEpoch,
          beforeObservationId: dispatchRecord.beforeObservationId,
          actionOp: dispatchRecord.actionOp,
          dispatched: true,
          ...(dispatchRecord.targetRef ? { targetRef: dispatchRecord.targetRef } : {}),
          ...(dispatchRecord.targetLabel ? { targetLabel: dispatchRecord.targetLabel } : {}),
          ...(dispatchRecord.key ? { key: dispatchRecord.key } : {}),
        },
      })

      if (!stepHadProgress) {
        const probeAttemptId = `probe:${ctx.timelineId}:e${ctx.reflectionState.timelineEpoch}:s${cStep}:${stepActionSigForEp.slice(0, 48)}`
        ctx.epistemicLocalProbeGoalInstances.set(probeAttemptId, preCommitGoalInstanceIdForEp)
        ctx.epistemicSupervisor.sandbox.recordTrustedLocalProbeAttempt({
          attemptId: probeAttemptId,
          probeSignature: stepActionSigForEp,
          targetObstacleId: preCommitGoalIdForEp,
          timelineId: ctx.timelineId,
          timelineEpoch: ctx.reflectionState.timelineEpoch,
          stepIndex: cStep,
          outcome: 'contradicted',
          evidenceRef: afterEpObsId,
        })
      }

      const isDefeatOrRespawn = Boolean(
        nonCampaignExplicitLoss
        || effectiveEvalAfterForTerminal.terminalOutcome === 'loss'
        || campaignTerm?.outcome === 'recoverable_defeat'
        || campaignTerm?.outcome === 'branch_bad_end',
      )
      for (const hyp of ctx.epistemicSupervisor.sandbox.listWorldlineHypotheses()) {
        if (hyp.timelineId !== ctx.timelineId || hyp.timelineEpoch !== ctx.reflectionState.timelineEpoch)
          continue
        const opaqueId = ctx.epistemicSandboxToOpaqueHypId.get(hyp.hypothesisId)
        if (hyp.status === 'falsified' || hyp.status === 'expired') {
          markSandboxHypothesisDead(hyp.hypothesisId, opaqueId)
          continue
        }
        if (hyp.status !== 'quarantined' && hyp.status !== 'testing')
          continue
        if (hyp.status === 'quarantined') {
          ctx.epistemicSupervisor.sandbox.activateHypothesisForTesting(hyp.hypothesisId, {
            observationId: beforeEpObsId,
          })
        }
        const stagedForHyp = opaqueId ? ctx.stagedExternalHypotheses.get(opaqueId) : undefined
        const completedSubForHyp = progressionSubgoalsThisStep.find(
          sub => sub.objectiveId === hyp.blockedGoalId
            && (!stagedForHyp?.blockedGoalInstanceId || sub.objectiveInstanceId === stagedForHyp.blockedGoalInstanceId)
            && isCertifiedStrongSubgoalCompletion(sub)
            && sub.completedAtStep === cStep,
        )
        let sandboxMilestoneId: string | undefined
        if (completedSubForHyp) {
          sandboxMilestoneId = `ms:${ctx.timelineId}:e${ctx.reflectionState.timelineEpoch}:s${cStep}:${completedSubForHyp.objectiveId}:${hyp.hypothesisId}`
          ctx.epistemicSupervisor.sandbox.recordTrustedMilestone({
            milestoneId: sandboxMilestoneId,
            stepIndex: cStep,
            timelineId: ctx.timelineId,
            timelineEpoch: ctx.reflectionState.timelineEpoch,
            blockedGoalId: hyp.blockedGoalId,
            impasseFingerprint: hyp.impasseFingerprint,
            predicate: structuredClone(completedSubForHyp.advanceWhen),
          })
        }
        const evalRes = ctx.epistemicSupervisor.sandbox.evaluateHypothesisStep({
          hypothesisId: hyp.hypothesisId,
          currentStep: cStep,
          timelineId: ctx.timelineId,
          timelineEpoch: ctx.reflectionState.timelineEpoch,
          dispatchReceiptId: committed.commitTransactionId,
          currentObservationId: afterEpObsId,
          beforeEvidenceRefs: [beforeEpObsId],
          afterEvidenceRefs: [afterEpObsId],
          blockedObstacleResolved: Boolean(completedSubForHyp && ctx.resolvedObjectiveIds.has(hyp.blockedGoalId)),
          resolvedGoalIds: [...ctx.resolvedObjectiveIds],
          ...(completedSubForHyp ? { resolvedImpasseFingerprints: [hyp.impasseFingerprint] } : {}),
          ...(sandboxMilestoneId ? { verifiedMilestoneId: sandboxMilestoneId } : {}),
          ...(canonicalProgressStep.canonicalProgress ? { canonicalProgressRef: `cp:s${cStep}` } : {}),
          confounders: {
            wipeoutOrRespawnAfterDefeat: isDefeatOrRespawn,
            checkpointRestored: false,
          },
        })
        if (evalRes.hypothesis.status === 'verified' && opaqueId) {
          sandboxVerifiedOpaqueIds.add(opaqueId)
        }
        else if (evalRes.hypothesis.status === 'falsified' || evalRes.hypothesis.status === 'expired') {
          markSandboxHypothesisDead(hyp.hypothesisId, opaqueId)
        }
      }
    }
    else {
      // `M13-Int-FINAL P1-03`: Always close the open pending two-phase probe dispatch BEFORE
      // recording `afterEpSnapshot` so safety blocks / failed dispatches NEVER poison subsequent
      // observations as permanently ambiguous!
      if (committed.attemptedCommitTransactionId) {
        ctx.epistemicSupervisor.sandbox.abortTrustedProbeDispatch({
          receiptId: committed.attemptedCommitTransactionId,
          timelineId: ctx.timelineId,
          timelineEpoch: ctx.reflectionState.timelineEpoch,
          reason: dispatched ? 'commit_receipt_unclosed' : 'dispatch_blocked_or_failed',
        })
      }
      ctx.epistemicSupervisor.sandbox.recordTrustedObservation(afterEpSnapshot)
      if (!dispatched) {
        const rejProbeAttemptId = `probe:${ctx.timelineId}:e${ctx.reflectionState.timelineEpoch}:s${cStep}:rej:${stepActionSigForEp.slice(0, 40)}`
        ctx.epistemicLocalProbeGoalInstances.set(rejProbeAttemptId, preCommitGoalInstanceIdForEp)
        ctx.epistemicSupervisor.sandbox.recordTrustedLocalProbeAttempt({
          attemptId: rejProbeAttemptId,
          probeSignature: stepActionSigForEp,
          targetObstacleId: preCommitGoalIdForEp,
          timelineId: ctx.timelineId,
          timelineEpoch: ctx.reflectionState.timelineEpoch,
          stepIndex: cStep,
          outcome: 'rejected',
          evidenceRef: afterEpObsId,
        })
      }
      for (const hyp of ctx.epistemicSupervisor.sandbox.listWorldlineHypotheses()) {
        if (hyp.timelineId !== ctx.timelineId || hyp.timelineEpoch !== ctx.reflectionState.timelineEpoch)
          continue
        if (hyp.status === 'falsified' || hyp.status === 'expired' || cStep > hyp.expiresAtStep) {
          markSandboxHypothesisDead(hyp.hypothesisId, ctx.epistemicSandboxToOpaqueHypId.get(hyp.hypothesisId))
        }
      }
    }
    cancelVerifyTasksForDeadHypotheses(deadSandboxAndOpaqueIds)
  }

  // `M13-1-R5 P0-02 A/B/C/D`, `P1-09`, `P1-10 C`, & `M13-Int-FINAL P0-05`:
  // 1. Original `staged.blockedGoalId` (`G`), `incidentId`, `requestId`, and `timelineEpoch` are immutable proof bindings;
  // 2. When backed by `ctx.epistemicSupervisor`, the sandbox `evaluateHypothesisStep` verdict is the SINGLE verification authority;
  // 3. Auxiliary `verify-H` completion ONLY records `staged.auxiliaryVerification` — ZERO proof is issued until original `G` itself is strongly resolved!
  // 4. Proofs are minted exclusively through session-private `ctx.proofAuthority.issueProof(...)`.
  if (
    !suppressPositiveCredit
    && dispatched
    && receiptClosed
    && committed.commitVerificationStatus === 'confirmed'
    && committed.commitTransactionId
    && physicalUiChanged
    && allUnexpected.length === 0
    && ctx.stagedExternalHypotheses.size > 0
    && ctx.runPolicy.epistemic?.persistVerifiedKnowledge !== false
  ) {
    const afterEvidenceRef = `obs:${afterObs.surfaceHash}:s${cStep}:after`
    const executedStepActionSig = `${actionOp}:${chosenPayload.targetKey ?? chosenPayload.summary}`

    for (const staged of ctx.stagedExternalHypotheses.values()) {
      if (staged.status !== 'unverified' || staged.timelineEpoch !== ctx.reflectionState.timelineEpoch)
        continue
      if (staged.beforeEvidenceRef === afterEvidenceRef)
        continue

      // `M13-1-R7/R8 P0-02 ④`:
      // 1. Hypothesis MUST carry its own verifiable `staged.targetPredicate` AND strictly match ALL 6 frozen
      //    tuple fields in `ctx.kernelRequestRegistry` (including non-empty `blockedGoalInstanceId` & `timelineEpoch`!);
      // 2. Original `staged.blockedGoalId` + `staged.blockedGoalInstanceId` MUST freshly complete strongly on THIS step!
      if (!staged.targetPredicate)
        continue
      if (!ctx.registeredRequestIds.has(staged.requestId) || !ctx.registeredIncidentIds.has(staged.incidentId))
        continue
      const frozenReqRecord = ctx.kernelRequestRegistry.get(staged.requestId)
      if (
        !frozenReqRecord
        || frozenReqRecord.incidentId !== staged.incidentId
        || frozenReqRecord.blockedGoalId !== staged.blockedGoalId
        || !frozenReqRecord.blockedGoalInstanceId?.trim()
        || !staged.blockedGoalInstanceId?.trim()
        || frozenReqRecord.blockedGoalInstanceId !== staged.blockedGoalInstanceId
        || frozenReqRecord.timelineId !== (staged.timelineId ?? ctx.timelineId)
        || frozenReqRecord.timelineEpoch !== staged.timelineEpoch
        || frozenReqRecord.timelineEpoch !== ctx.reflectionState.timelineEpoch
      ) {
        continue
      }

      // `M13-Int-FINAL P0-05`: Single verification authority — when a staged hypothesis is backed by
      // `ctx.epistemicSupervisor.sandbox`, kernel proof minting MUST obey the sandbox verdict (no substring bypass!).
      const mappedSandboxHypId = ctx.epistemicOpaqueToSandboxHypId.get(staged.opaqueHypothesisId)
        ?? (staged.originalExternalId && ctx.epistemicSupervisor?.sandbox.getHypothesis(staged.originalExternalId)
          ? staged.originalExternalId
          : undefined)
      const isSandboxBackedHyp = Boolean(ctx.epistemicSupervisor && mappedSandboxHypId)
      if (isSandboxBackedHyp) {
        const sandboxHypState = ctx.epistemicSupervisor!.sandbox.getHypothesis(mappedSandboxHypId!)
        const verifiedBySandbox = sandboxVerifiedOpaqueIds.has(staged.opaqueHypothesisId)
          || sandboxHypState?.status === 'verified'
        if (!verifiedBySandbox)
          continue
      }

      const normExpectedActionSig = staged.expectedActionSignature?.trim().toLowerCase()
      const executedActionRef = chosenPayload.kind === 'act'
        && 'ref' in chosenPayload.action
        && typeof chosenPayload.action.ref === 'string'
        ? chosenPayload.action.ref.trim().toLowerCase()
        : undefined
      const actionRefMatchesThisStep = Boolean(
        normExpectedActionSig
        && executedActionRef
        && executedActionRef === normExpectedActionSig,
      )
      const actionSigMatchesThisStep = isSandboxBackedHyp
        || !normExpectedActionSig
        || actionRefMatchesThisStep
        || executedStepActionSig.trim().toLowerCase() === normExpectedActionSig
        || (committedCanonicalGraphActionSig ?? '').trim().toLowerCase() === normExpectedActionSig
        || (
          !executedActionRef
          && chosenPayload.summary.trim().toLowerCase() === normExpectedActionSig
        )

      let currentStepOwnPred: SemanticPredicate | undefined
      if (actionSigMatchesThisStep) {
        const predProof = evaluateSemanticPredicate(staged.targetPredicate, afterEvalCtxForPredicates, beforeEvalCtxForPredicates)
        if (predProof.satisfied && predProof.proof?.strongProof === true && predProof.proof.newlySatisfied === true) {
          currentStepOwnPred = staged.targetPredicate
          staged.auxiliaryVerification = {
            predicate: structuredClone(staged.targetPredicate),
            dispatchReceiptRef: committed.commitTransactionId,
            afterEvidenceRef,
            verifiedAtStep: cStep,
            timelineEpoch: ctx.reflectionState.timelineEpoch,
          }
        }
      }

      const completedOriginalGoal = progressionSubgoalsThisStep.find(
        sub => sub.objectiveId === staged.blockedGoalId
          && Boolean(sub.objectiveInstanceId)
          && sub.objectiveInstanceId === staged.blockedGoalInstanceId
          && isCertifiedStrongSubgoalCompletion(sub)
          && sub.completedAtStep === cStep
          && cStep >= staged.stagedAtStep,
      )
      if (!completedOriginalGoal || !ctx.resolvedObjectiveIds.has(staged.blockedGoalId))
        continue

      let matchedStrongPred: SemanticPredicate | undefined
      const proofDispatchRefs = new Set<string>()
      const proofAfterEvidenceRefs = new Set<string>()
      if (currentStepOwnPred) {
        matchedStrongPred = currentStepOwnPred
        proofDispatchRefs.add(committed.commitTransactionId)
        proofAfterEvidenceRefs.add(afterEvidenceRef)
      }
      else if (
        staged.auxiliaryVerification
        && staged.auxiliaryVerification.timelineEpoch === ctx.reflectionState.timelineEpoch
        && staged.auxiliaryVerification.verifiedAtStep >= staged.stagedAtStep
        && staged.auxiliaryVerification.verifiedAtStep <= cStep
        && ctx.trustedDispatchReceiptRefs.has(staged.auxiliaryVerification.dispatchReceiptRef)
        && ctx.trustedObservationEvidenceRefs.has(staged.auxiliaryVerification.afterEvidenceRef)
      ) {
        matchedStrongPred = staged.auxiliaryVerification.predicate
        proofDispatchRefs.add(staged.auxiliaryVerification.dispatchReceiptRef)
        proofAfterEvidenceRefs.add(staged.auxiliaryVerification.afterEvidenceRef)
        proofDispatchRefs.add(committed.commitTransactionId)
        proofAfterEvidenceRefs.add(afterEvidenceRef)
      }

      const incidentBoundR3Recovery = [...ctx.reflectionState.emittedRecoveryEvents]
        .reverse()
        .find(ev =>
          ev.timelineEpoch === staged.timelineEpoch
          && ev.outcomeGrade === 'R3'
          && ev.eventId === staged.incidentId
          && ev.appliedStep >= staged.stagedAtStep,
        )
      const effectiveMilestoneId = computeSemanticSubgoalMilestoneKey(completedOriginalGoal)
      if (!matchedStrongPred || !ctx.campaignState.ratchet.worldlineProgress[effectiveMilestoneId])
        continue

      // `M13-1-R8 P0-03 ①`: Freeze the exact set of existing knowledge artifacts referencing `staged.opaqueHypothesisId`
      // at the moment execution verification succeeds (kind, key, version, SHA-256 digest, writeSeq) so knowledge written
      // on later steps can NEVER retroactively borrow this step's execution evidence!
      const referencesStagedHypothesis = (prov?: KnowledgeProvenance): boolean => Boolean(
        prov
        && (
          prov.externalAncestorIds?.includes(staged.opaqueHypothesisId)
          || prov.derivedFrom.some(t => t.trim() === staged.opaqueHypothesisId)
        ),
      )
      const frozenCertifiableArtifacts: NonNullable<
        NonNullable<StagedExternalHypothesisRecord['verifiedExecutionEvidence']>['frozenCertifiableArtifacts']
      > = []
      for (const [fk, fv] of Object.entries(ctx.memoryLedger.facts)) {
        if (referencesStagedHypothesis(fv.provenance)) {
          frozenCertifiableArtifacts.push({
            knowledgeKind: 'fact',
            stableKey: fk.trim(),
            contentVersion: fv.provenance?.contentVersion ?? 1,
            contentSemanticDigest: computeCanonicalFactSemanticDigest(fv.scope, fv.fact),
            writeSeq: fv.provenance?.writeSeq ?? 0,
          })
        }
      }
      for (const [rk, rv] of Object.entries(ctx.memoryLedger.rules)) {
        if (referencesStagedHypothesis(rv.provenance)) {
          frozenCertifiableArtifacts.push({
            knowledgeKind: 'rule',
            stableKey: rk.trim(),
            contentVersion: rv.provenance?.contentVersion ?? 1,
            contentSemanticDigest: computeCanonicalRuleSemanticDigest(rv.title, rv.summary),
            writeSeq: rv.provenance?.writeSeq ?? 0,
          })
        }
      }
      for (const [mk, mv] of Object.entries(ctx.memoryLedger.macros)) {
        if (referencesStagedHypothesis(mv.provenance)) {
          frozenCertifiableArtifacts.push({
            knowledgeKind: 'macro',
            stableKey: mk.trim(),
            contentVersion: mv.provenance?.contentVersion ?? 1,
            contentSemanticDigest: computeCanonicalMacroSemanticDigest(mv.name, mv.description, mv.steps),
            writeSeq: mv.provenance?.writeSeq ?? 0,
          })
        }
      }
      for (const [sk, sv] of Object.entries(ctx.skillRegistry.skills)) {
        if (referencesStagedHypothesis(sv.spec.provenance)) {
          frozenCertifiableArtifacts.push({
            knowledgeKind: 'skill',
            stableKey: sk.trim(),
            contentVersion: sv.spec.provenance?.contentVersion ?? 1,
            contentSemanticDigest: computeCanonicalSkillSemanticDigest(sv.spec),
            writeSeq: sv.spec.provenance?.writeSeq ?? 0,
          })
        }
      }
      for (const cand of ctx.persistentRuleCandidates) {
        if (referencesStagedHypothesis(cand.provenance)) {
          frozenCertifiableArtifacts.push({
            knowledgeKind: 'rule',
            stableKey: cand.ruleId.trim(),
            contentVersion: cand.provenance?.contentVersion ?? 1,
            contentSemanticDigest: computeCanonicalRuleSemanticDigest(cand.title ?? cand.ruleId, cand.summary),
            writeSeq: cand.provenance?.writeSeq ?? 0,
          })
        }
      }

      // `M13-1-R8 P0-02 ④`: Validate & mint the base execution proof via `ctx.proofAuthority.issueProof` FIRST
      // BEFORE mutating `staged.status = 'verified'` or removing from `ctx.unverifiedHypothesisIds`!
      const candidateEv: NonNullable<StagedExternalHypothesisRecord['verifiedExecutionEvidence']> = {
        requestId: staged.requestId,
        incidentId: staged.incidentId,
        blockedGoalId: staged.blockedGoalId,
        blockedGoalInstanceId: staged.blockedGoalInstanceId,
        timelineId: ctx.timelineId,
        timelineEpoch: ctx.reflectionState.timelineEpoch,
        verifiedAtStep: cStep,
        dispatchReceiptRefs: [...proofDispatchRefs],
        beforeEvidenceRefs: [staged.beforeEvidenceRef],
        afterEvidenceRefs: [...proofAfterEvidenceRefs],
        matchedSignals: [{
          kind: 'predicate_became_true',
          predicate: structuredClone(matchedStrongPred),
        }],
        ...(canonicalProgressStep.canonicalProgress ? { canonicalProgressRef: `cp:s${cStep}` } : {}),
        ...(incidentBoundR3Recovery?.eventId ? { recoveryEventId: incidentBoundR3Recovery.eventId } : {}),
        verifiedMilestoneId: effectiveMilestoneId,
        frozenCertifiableArtifacts,
      }
      const issuedBaseProofId = `proof:${ctx.timelineId}:${staged.opaqueHypothesisId}:s${cStep}`
      const mintedBaseProof = ctx.proofAuthority.issueProof({
        proofId: issuedBaseProofId,
        domainId: ctx.persistentDomainId,
        hypothesisId: staged.opaqueHypothesisId,
        requestId: candidateEv.requestId,
        incidentId: candidateEv.incidentId,
        blockedGoalId: candidateEv.blockedGoalId,
        blockedGoalInstanceId: candidateEv.blockedGoalInstanceId,
        timelineId: candidateEv.timelineId,
        timelineEpoch: candidateEv.timelineEpoch,
        verifiedAtStep: candidateEv.verifiedAtStep,
        dispatchReceiptRefs: [...candidateEv.dispatchReceiptRefs],
        beforeEvidenceRefs: [...candidateEv.beforeEvidenceRefs],
        afterEvidenceRefs: [...candidateEv.afterEvidenceRefs],
        matchedSignals: structuredClone(candidateEv.matchedSignals),
        blockedObstacleResolved: true,
        ...(candidateEv.canonicalProgressRef ? { canonicalProgressRef: candidateEv.canonicalProgressRef } : {}),
        ...(candidateEv.recoveryEventId ? { recoveryEventId: candidateEv.recoveryEventId } : {}),
        ...(candidateEv.verifiedMilestoneId ? { verifiedMilestoneId: candidateEv.verifiedMilestoneId } : {}),
        attributionAccepted: true,
      })
      if (!mintedBaseProof)
        continue

      staged.verifiedExecutionEvidence = candidateEv
      ctx.unverifiedHypothesisIds.delete(staged.opaqueHypothesisId)
      // `M13-1-FINAL P1-10 C`: Close verified hypothesis out of `activeExternalHypothesisIds` immediately so
      // subsequent independent learning (`H2` or local rules) never inherits already-closed `H1` as an ancestor!
      ctx.activeExternalHypothesisIds.delete(staged.opaqueHypothesisId)
      if (staged.originalExternalId)
        ctx.activeExternalHypothesisIds.delete(staged.originalExternalId)
      staged.status = 'verified'
      if (frozenCertifiableArtifacts.length === 0) {
        ctx.sessionVerificationProofs[issuedBaseProofId] = mintedBaseProof
        ctx.verificationProofs[issuedBaseProofId] = mintedBaseProof
        staged.certifiedProofId = issuedBaseProofId
      }
    }

    // `M13-1-R7/R8 P0-03`: Mint content-bound `KnowledgeVerificationProof`s (`certifiedKnowledge`) ONLY for
    // frozen artifacts captured at verification time; keep `staged.certifiedProofId` aligned!
    ctx.certifyEligibleSessionExternalKnowledge?.()

    for (const staged of ctx.stagedExternalHypotheses.values()) {
      if (
        staged.status === 'verified'
        && !staged.certifiedProofId
        && staged.verifiedExecutionEvidence
        && staged.timelineEpoch === ctx.reflectionState.timelineEpoch
      ) {
        const ev = staged.verifiedExecutionEvidence
        const existingForHyp = Object.values(ctx.sessionVerificationProofs).find(
          p => p.hypothesisId === staged.opaqueHypothesisId && !ctx.revokedProofIds.has(p.proofId),
        )
        if (existingForHyp) {
          staged.certifiedProofId = existingForHyp.proofId
        }
        else {
          const issuedProofId = `proof:${ctx.timelineId}:${staged.opaqueHypothesisId}:s${ev.verifiedAtStep}`
          const mintedProof = ctx.proofAuthority.issueProof({
            proofId: issuedProofId,
            domainId: ctx.persistentDomainId,
            hypothesisId: staged.opaqueHypothesisId,
            requestId: ev.requestId,
            incidentId: ev.incidentId,
            blockedGoalId: ev.blockedGoalId,
            ...(ev.blockedGoalInstanceId ? { blockedGoalInstanceId: ev.blockedGoalInstanceId } : {}),
            timelineId: ev.timelineId,
            timelineEpoch: ev.timelineEpoch,
            verifiedAtStep: ev.verifiedAtStep,
            dispatchReceiptRefs: [...ev.dispatchReceiptRefs],
            beforeEvidenceRefs: [...ev.beforeEvidenceRefs],
            afterEvidenceRefs: [...ev.afterEvidenceRefs],
            matchedSignals: structuredClone(ev.matchedSignals),
            blockedObstacleResolved: true,
            ...(ev.canonicalProgressRef ? { canonicalProgressRef: ev.canonicalProgressRef } : {}),
            ...(ev.recoveryEventId ? { recoveryEventId: ev.recoveryEventId } : {}),
            ...(ev.verifiedMilestoneId ? { verifiedMilestoneId: ev.verifiedMilestoneId } : {}),
            attributionAccepted: true,
          })
          if (mintedProof) {
            ctx.sessionVerificationProofs[issuedProofId] = mintedProof
            ctx.verificationProofs[issuedProofId] = mintedProof
            staged.certifiedProofId = issuedProofId
          }
        }
      }
    }
  }

  // `M13-Int` Stage 6 post-action Homeostatic Logistics (`M13-2`) adjudication & bookmark unlock:
  if (ctx.logisticsEnabled && ctx.logisticsStateBeforeCommit) {
    const stepActionSig = `${actionOp}:${chosenPayload.targetKey ?? chosenPayload.summary}`
    const stepIsDefeat = Boolean(
      nonCampaignExplicitLoss
      || effectiveEvalAfterForTerminal.terminalOutcome === 'loss'
      || campaignTerm?.outcome === 'recoverable_defeat'
      || campaignTerm?.outcome === 'branch_bad_end'
      || campaignTerm?.outcome === 'run_failed',
    )
    const postLog = processPostActionLogisticsStep({
      logisticsStateBefore: ctx.logisticsStateBeforeCommit,
      currentLogisticsState: ctx.logisticsState,
      previousDecision: ctx.lastLogisticsDecision,
      beforeNode: perceived.currentStableScope ?? perceived.beforeSpatialKey,
      afterNode: afterCandidateSceneKey ?? perceived.currentStableScope,
      actionSignature: stepActionSig,
      dispatched,
      commitTransactionId: committed.commitTransactionId,
      afterObservation: afterObs,
      entityTable: ctx.entityTable,
      campaignState: ctx.campaignState,
      isDefeat: stepIsDefeat,
      wasSaveRestore: false,
      stepIndex: cStep,
      predicateCtx: afterEvalCtxForPredicates,
      observer: ctx.logisticsResourceObserver,
    })
    ctx.logisticsState = postLog.logisticsState
    ctx.lastLogisticsDecision = postLog.decision
    for (const chId of Object.keys(ctx.logisticsState.channels))
      ctx.observedLogisticsChannelIds.add(chId)
    ctx.logisticsStateBeforeCommit = undefined

    if (postLog.resupplyCompleted) {
      ctx.entityTable = upsertEntityRecord(ctx.entityTable, {
        entityKey: 'homeostatic_logistics_state',
        kind: 'flag',
        label: 'Homeostatic Logistics Resupply State',
        attributeOrigin: 'world_observed',
        sceneScoped: false,
        observedPhase: 'after',
        attrs: { resupplyCompleted: true },
        stepIndex: cStep,
      })
      // `M13-Int-FINAL P1-02`: Bind resupply settlement strictly to the pre-commit objective instance
      // AND homeostatic/survival goal family (NEVER blindly complete unrelated `locked_logistics` goals!).
      const preCommitObj = committed.activeObjectiveBeforeCommit
      const activeLogSub = getActiveSubgoal(ctx.objectiveTree)
      const samePreCommitInstance = Boolean(
        activeLogSub
        && preCommitObj
        && activeLogSub.objectiveId === preCommitObj.objectiveId
        && (
          !preCommitObj.objectiveInstanceId
          || activeLogSub.objectiveInstanceId === preCommitObj.objectiveInstanceId
        ),
      )
      const isHomeostaticOrSurvivalSub = Boolean(
        activeLogSub
        && (
          activeLogSub.objectiveId.startsWith('logistics-homeostatic-')
          || activeLogSub.objectiveId.startsWith('survival-')
        ),
      )
      const targetAnchorOrChannelMatches = !activeLogSub?.objectiveId.startsWith('logistics-homeostatic-resupply-')
        || postLog.decision.mode === 'resume_frontier'
        || Boolean(postLog.decision.resumedBookmark)
        || (postLog.adjudication?.anchor.anchorId !== undefined && activeLogSub.objectiveId.includes(postLog.adjudication.anchor.anchorId.slice(0, 18)))
      if (samePreCommitInstance && isHomeostaticOrSurvivalSub && targetAnchorOrChannelMatches && activeLogSub) {
        ctx.resolvedObjectiveIds.add(activeLogSub.objectiveId)
        ctx.verifiedPreemptorGoalIds.add(activeLogSub.objectiveId)
        const settledPreemptInst = committed.activePreemptionInstanceIdBeforeCommit ?? activeLogSub.preemptionInstanceId
        if (settledPreemptInst) {
          ctx.verifiedPreemptorInstanceIds.add(settledPreemptInst)
          ctx.campaignState.verifiedPreemptorInstanceIds = [
            ...new Set([...(ctx.campaignState.verifiedPreemptorInstanceIds ?? []), settledPreemptInst]),
          ]
        }
        const subIdx = ctx.objectiveTree.subgoals.findIndex(
          n => n.status === 'active' && n.objectiveId === activeLogSub.objectiveId,
        )
        if (subIdx >= 0) {
          ctx.objectiveTree = {
            ...ctx.objectiveTree,
            revision: ctx.objectiveTree.revision + 1,
            subgoals: ctx.objectiveTree.subgoals.map((n, idx) =>
              idx === subIdx
                ? {
                    ...n,
                    status: 'completed',
                    completedAtStep: cStep,
                    completionProof: {
                      kind: 'entity_attr_equals',
                      satisfied: true,
                      strongProof: true,
                      newlySatisfied: true,
                      evidence: `homeostatic_resupply_verified:${postLog.adjudication?.outcome ?? postLog.decision.mode}`,
                      matchedChildren: [],
                    },
                  }
                : n,
            ),
          }
        }
        if (ctx.campaignState.goals[activeLogSub.objectiveId]) {
          ctx.campaignState.goals[activeLogSub.objectiveId] = {
            ...ctx.campaignState.goals[activeLogSub.objectiveId]!,
            status: 'verified',
          }
        }
        ctx.campaignState.activeGoalId = undefined
        ctx.campaignState.activeLayer = undefined
      }
    }
    else if (isLogisticsDecisionPreempting(postLog.decision)) {
      ctx.entityTable = upsertEntityRecord(ctx.entityTable, {
        entityKey: 'homeostatic_logistics_state',
        kind: 'flag',
        label: 'Homeostatic Logistics Resupply State',
        attributeOrigin: 'world_observed',
        sceneScoped: false,
        observedPhase: 'after',
        attrs: { resupplyCompleted: false },
        stepIndex: cStep,
      })
    }
  }

  // `R1-14`: Only rewrite `recentActions` outcome tag in `active` mode so `shadow` mode remains
  // 100% side-effect-free on the formal `ctx.memoryLedger`!
  if (
    ctx.reflectionState.mode === 'active'
    && mrsStage6.semanticOutcomeSummaryTag
    && ctx.config.enableMemory
    && dispatched
    && ctx.memoryLedger.recentActions.length > 0
  ) {
    const updatedRecent = [...ctx.memoryLedger.recentActions]
    const lastIdx = updatedRecent.length - 1
    updatedRecent[lastIdx] = {
      ...updatedRecent[lastIdx]!,
      outcome: mrsStage6.semanticOutcomeSummaryTag,
    }
    ctx.memoryLedger = {
      ...ctx.memoryLedger,
      recentActions: updatedRecent,
    }
  }

  // `M12-2.1 P1-03`: Track consecutive pause/slow-time toggles via BOTH target-element inspection
  // (`name` + `description`, catching controls like `name="Time", description="Pause"|"Resume"`)
  // AND pre/post `isPaused` clock flips without substantive intermediate actions.
  const tempoBeforeForVerify = (isV32Verify && !perceived.isPixelObs)
    ? resolveObservationTacticalTempo({
        observation,
        explicitConsecutivePauseToggleSteps: ctx.consecutiveTempoToggleSteps,
      })
    : undefined
  const tempoAfterForVerify = (isV32Verify && !perceived.isPixelObs)
    ? resolveObservationTacticalTempo({
        observation: afterObs,
        explicitConsecutivePauseToggleSteps: ctx.consecutiveTempoToggleSteps,
      })
    : undefined
  if (isV32Verify && dispatched && chosenPayload.kind === 'act') {
    const targetedTempoControl = resolveActionTargets(
      chosenPayload.action,
      observation.elements,
      observation.viewport,
    ).some(isTempoToggleControlElement)
    const clockPauseFlipped = tempoBeforeForVerify !== undefined
      && tempoAfterForVerify !== undefined
      && tempoBeforeForVerify.extracted.isPaused !== tempoAfterForVerify.extracted.isPaused
    if (targetedTempoControl || clockPauseFlipped)
      ctx.consecutiveTempoToggleSteps += 1
    else
      ctx.consecutiveTempoToggleSteps = 0
  }

  // `M12-2` + `M12-2.1 P1-06`: Collect strictly structured, spoiler-free cross-episode prior candidates (`v3.2`, `read-write` only)
  // with honest cumulative confirmation counts (zero hardcoded `uiChangedCount: 2` single-step bypasses!).
  if (
    isV32Verify
    && ctx.crossEpisodeMemoryMode === 'read-write'
    && dispatched
    && chosenPayload.kind === 'act'
  ) {
    const derivedPrior = deriveStructuralPriorActionFromStep({
      action: chosenPayload.action,
      observation,
    })
    if (derivedPrior) {
      const priorSceneSig = resolveRuntimePriorSceneSignature(observation, perceived.currentStableScope ?? ctx.currentSceneKey)
      // `M12-2.3 P1-06`: Never accumulate in-session confirmation counts or record/promote prior candidates on wildcard `'*'` scenes!
      if (priorSceneSig && priorSceneSig !== '*') {
        const getExactPriorConfirmations = (expectedKind: 'verified_ui_affordance' | 'tempo_or_resource_rule'): number => {
          return ctx.crossEpisodePriors?.priors.find(
            p => p.kind === expectedKind && p.sceneSignature === priorSceneSig && p.actionKey === derivedPrior.actionKey,
          )?.confirmations ?? 0
        }

        if (
          !suppressPositiveCredit
          && !isMaintenanceExecutionStep
          && uiChanged
          && canonicalProgressStep.canonicalProgress
          && (!effectiveEvalAfterForTerminal.isTerminal || effectiveEvalAfterForTerminal.terminalOutcome !== 'loss')
        ) {
          ctx.episodePositiveTransitions.push({
            sceneSignature: priorSceneSig,
            actionKey: derivedPrior.actionKey,
            stepIndex: cStep,
            advancedProgress: true,
          })
        }
        if (!suppressPositiveCredit && !isMaintenanceExecutionStep && uiChanged && derivedPrior.isDismissIcon && !afterObs.hasActiveDialog) {
          const clickedTargets = resolveActionTargets(chosenPayload.action, observation.elements, observation.viewport)
          // `M12-2.2 P1-06`: Explicitly require `clickedTargets.length > 0` so `[].every(...)` can never pass vacuously!
          const dismissControlCleared = observation.hasActiveDialog || (
            clickedTargets.length > 0
            && clickedTargets.every(t =>
              !afterObs.elements.some(ae =>
                Math.hypot(ae.bbox.x - t.bbox.x, ae.bbox.y - t.bbox.y) <= 16
                && /close|dismiss/i.test(`${ae.name} ${ae.description ?? ''}`),
              ),
            )
          )
          if (dismissControlCleared) {
            const confirmKey = `verified_ui_affordance|${priorSceneSig}|${derivedPrior.actionKey}`
            const nextSessionCount = (ctx.affordanceConfirmCounts.get(confirmKey) ?? 0) + 1
            ctx.affordanceConfirmCounts.set(confirmKey, nextSessionCount)
            const honestUiChangedCount = getExactPriorConfirmations('verified_ui_affordance') + nextSessionCount
            ctx.episodePriorCandidates.push({
              kind: 'verified_ui_affordance',
              polarity: 'prefer',
              sceneSignature: priorSceneSig,
              actionKey: derivedPrior.actionKey,
              controlRole: derivedPrior.controlRole,
              riskTag: 'verified_dismiss',
              consequence: 'modal_dismissed',
              uiChangedCount: honestUiChangedCount,
              stepIndex: cStep,
            })
          }
        }
        else if (
          !suppressPositiveCredit
          && !isMaintenanceExecutionStep
          && uiChanged
          && derivedPrior.isPauseToggle
          && decided.tacticalTempoMode === 'engage_tactical_pause'
          && tempoAfterForVerify?.extracted.isPaused === true
        ) {
          const confirmKey = `tempo_or_resource_rule|${priorSceneSig}|${derivedPrior.actionKey}`
          const nextSessionCount = (ctx.affordanceConfirmCounts.get(confirmKey) ?? 0) + 1
          ctx.affordanceConfirmCounts.set(confirmKey, nextSessionCount)
          ctx.episodePriorCandidates.push({
            kind: 'tempo_or_resource_rule',
            polarity: 'prefer',
            sceneSignature: priorSceneSig,
            actionKey: derivedPrior.actionKey,
            controlRole: derivedPrior.controlRole,
            riskTag: 'none',
            consequence: 'tempo_stabilized',
            uiChangedCount: getExactPriorConfirmations('tempo_or_resource_rule') + nextSessionCount,
            stepIndex: cStep,
          })
        }
        else if (effectiveEvalAfterForTerminal.isTerminal && effectiveEvalAfterForTerminal.terminalOutcome === 'loss' && derivedPrior.isChoiceSlot) {
          ctx.episodePriorCandidates.push({
            kind: 'dead_end_choice_trap',
            polarity: 'avoid',
            sceneSignature: priorSceneSig,
            actionKey: derivedPrior.actionKey,
            controlRole: derivedPrior.controlRole,
            riskTag: 'bad_end',
            consequence: 'bad_end',
            stepIndex,
          })
        }
      }
    }
  }

  const stepTrace: AtomicAgentStepTrace = {
    stepIndex,
    executedTier: effectiveTier,
    enableThinking: routing.enableThinking,
    ...(isV32Verify ? { deliberationMode: decided.deliberationMode } : {}),
    ...(isV32Verify && decided.tacticalTempoMode ? { tacticalTempoMode: decided.tacticalTempoMode } : {}),
    escalationKind: routing.trigger?.kind,
    escalationMode: routing.trigger?.mode,
    enabledElementCount: enabledAll.length,
    actionOp,
    actionSummary: chosenPayload.summary,
    selectedTargetKey: chosenPayload.targetKey,
    macroId: chosenPayload.kind === 'run_macro' ? chosenPayload.macroId : undefined,
    rationale: chosenRationale,
    thought: chosenThought,
    llmCalls: stepLlmCalls,
    dynamicToolCalls: dynamicToolsThisStep,
    toolReceiptClosed: receiptClosed,
    inspectMutated,
    uiChanged,
    physicalUiChanged,
    ...(isV32Verify
      ? {
          canonicalProgress: canonicalProgressStep.canonicalProgress,
          progressClassification: canonicalProgressStep.classification,
        }
      : {}),
    surfaceHashBefore: observation.surfaceHash,
    surfaceHashAfter: afterObs.surfaceHash,
    objectiveScoreBefore: evalState.objectiveScore,
    objectiveScoreAfter: afterEval.objectiveScore,
    opponentObjectiveScoreAfter: afterEval.opponentObjectiveScore,
    diagnosticTriggerKind: triggeredKind,
    auditRejectedCount: stepAuditRejections,
    unexpectedEffects: allUnexpected,
    dispatched,
    ...(refRebound ? { refRebound } : {}),
    ...(perceptionTrace ? { perceptionTrace } : {}),
    ...(usedKnowledgeRuleIds && usedKnowledgeRuleIds.length > 0 ? { usedKnowledgeRuleIds } : {}),
    ...(activeObjectiveIdBeforeAdvance ? { activeObjectiveId: activeObjectiveIdBeforeAdvance } : {}),
    ...(advancedObjectiveIds.length > 0 ? { advancedObjectiveIds } : {}),
    ...(plannerReceipt ? { plannerReceipt } : {}),
    ...(curatorReceipt ? { curatorReceipt } : {}),
    ...(synthesizedObjectiveId ? { synthesizedObjectiveId, synthesisTier } : {}),
    ...(awakenedLeadIds && awakenedLeadIds.length > 0 ? { awakenedLeadIds } : {}),
    latencyMs: Date.now() - stepStartedAt,
    screenshotPath,
    ...(verification.record ? { completionVerification: verification.record } : {}),
  }
  ctx.trace.push(stepTrace)
  if (ctx.onStepCompleted)
    await ctx.onStepCompleted(stepTrace)

  if (ctx.wantRawTrace && ctx.onRawTurn) {
    const rawTurnRecord: AtomicRawTurnRecord = {
      schemaVersion: 'atomic_raw_turn.v1',
      promptFormatVersion: ctx.tuning.promptMode,
      tuningHash: ctx.tuningHash,
      ...(ctx.kernelCommit ? { kernelCommit: ctx.kernelCommit } : {}),
      ...(ctx.modelIdentity ? { modelIdentity: structuredClone(ctx.modelIdentity) } : {}),
      ...(ctx.criticConfig ? { criticConfig: structuredClone(ctx.criticConfig) } : {}),
      ...(isPromptModeV3OrNewer(ctx.tuning.promptMode) || ctx.runPolicy.knowledge === 'pack'
        ? {
            runPolicy: structuredClone(ctx.runPolicy),
            goalMode: ctx.goalMode,
            effectiveGoal: ctx.effectiveGoal,
            ...(ctx.runPolicy.knowledge === 'pack' && ctx.knowledgePack ? { knowledgePackId: ctx.knowledgePack.packId } : {}),
            ...(usedKnowledgeRuleIds && usedKnowledgeRuleIds.length > 0 ? { usedKnowledgeRuleIds: [...usedKnowledgeRuleIds] } : {}),
            ...(ctx.assistedByRestore ? { assistedByRestore: true } : {}),
          }
        : {}),
      ...(ctx.profile.successCriteria ? { successCriteria: structuredClone(ctx.profile.successCriteria) } : {}),
      sessionId: ctx.sessionId,
      gameId: ctx.profile.gameId,
      armId: ctx.arm,
      stepIndex,
      executedTier: effectiveTier,
      enableThinking: routing.enableThinking,
      ...(isV32Verify ? { deliberationMode: decided.deliberationMode } : {}),
      ...(isV32Verify && decided.tacticalTempoMode ? { tacticalTempoMode: decided.tacticalTempoMode } : {}),
      escalationKind: routing.trigger?.kind,
      escalationMode: routing.trigger?.mode,
      beforeScreenshotPath,
      ...(hasRecordedPreRestoreBeforeShot && preRestoreBeforeScreenshotPath
        ? { preRestoreBeforeScreenshotPath }
        : {}),
      afterScreenshotPath: afterObs.screenshotPath,
      observationBefore: stripObservationForRawTrace(observation),
      observationAfter: stripObservationForRawTrace(afterObs),
      workingMemoryDigest: workingMemoryDigestBefore,
      recentActions: recentActionsBefore,
      toolScratchpad: [...scratchpad],
      registeredMacros: registeredMacrosBefore,
      openDiagnosisBefore,
      openDiagnosisAfter: !isV32Verify
        && ctx.config.enableDiagnostics
        && ctx.activeDiagnosis
        && (ctx.activeDiagnosis.status === 'open' || ctx.activeDiagnosis.status === 'checking')
        ? structuredClone(ctx.activeDiagnosis)
        : undefined,
      llmAttempts: stepLlmAttempts,
      chosenPayload: structuredClone(chosenPayload),
      normalizedAction: chosenPayload.kind === 'act'
        ? normalizeAtomicActionTo1000(chosenPayload.action, observation.viewport)
        : undefined,
      chosenRationale,
      chosenThought,
      chosenGoalStatus,
      memoryNotesWritten: structuredClone(acceptedMemoryNotes),
      evalBefore: {
        objectiveScore: evalState.objectiveScore,
        opponentObjectiveScore: evalState.opponentObjectiveScore,
        targetObjectiveScore: evalState.targetObjectiveScore,
        isTerminal: evalState.isTerminal,
        terminalOutcome: evalState.terminalOutcome,
      },
      evalAfter: {
        objectiveScore: afterEval.objectiveScore,
        opponentObjectiveScore: afterEval.opponentObjectiveScore,
        targetObjectiveScore: afterEval.targetObjectiveScore,
        isTerminal: afterEval.isTerminal,
        terminalOutcome: afterEval.terminalOutcome,
      },
      uiChanged,
      physicalUiChanged,
      ...(isV32Verify
        ? {
            canonicalProgress: canonicalProgressStep.canonicalProgress,
            progressClassification: canonicalProgressStep.classification,
          }
        : {}),
      dispatched,
      ...(refRebound ? { refRebound } : {}),
      receiptClosed,
      auditRejectedCount: stepAuditRejections,
      unexpectedEffects: allUnexpected,
      latencyMs: stepTrace.latencyMs,
      ...(budgetedNarrativeEvidence.length > 0 ? { narrativeEvidence: budgetedNarrativeEvidence } : {}),
      ...(verification.record ? { completionVerification: verification.record } : {}),
      ...(mrsStage6.metaReflectionTrace ? { metaReflection: mrsStage6.metaReflectionTrace } : {}),
    }
    if (rawTurnRecord.afterScreenshotPath)
      await ctx.onRawTurn(rawTurnRecord)
    else
      ctx.pendingRawTurn = rawTurnRecord
  }

  if (
    ctx.maxConsecutiveBlankFrames > 0
    && ctx.consecutiveBlankCaptureSteps >= ctx.maxConsecutiveBlankFrames
    && ctx.totalRealUiChanges === 0
  ) {
    ctx.finalOutcome = 'capture_blank_unsupported'
    ctx.abortReason = 'sustained_blank_capture_circuit_breaker'
    if (!ctx.diagnosticTriggers.includes('capture_blank_circuit_breaker'))
      ctx.diagnosticTriggers.push('capture_blank_circuit_breaker')
    return { shouldTerminate: true }
  }

  if (ctx.campaignEnabled && campaignTerm) {
    if (campaignTerm.shouldTerminateCampaign) {
      if (campaignTerm.outcome === 'clear_verified') {
        ctx.finalOutcome = (verification.terminalOutcome === 'win' || afterEval.terminalOutcome === 'win')
          ? 'win'
          : 'completed'
        ctx.completionSource = verification.completionSource ?? (afterEval.isTerminal ? 'evaluator' : undefined)
      }
      else if (campaignTerm.outcome === 'budget_exhausted') {
        ctx.finalOutcome = 'max_steps'
      }
      else {
        ctx.finalOutcome = 'loss'
        ctx.completionSource = verification.completionSource ?? (afterEval.isTerminal ? 'evaluator' : undefined)
      }
      return { shouldTerminate: true }
    }

    if (campaignTerm.directive === 'restore_recovery_checkpoint') {
      ctx.pendingCampaignRecoveryFailureEvidence = true
      let restoreOut = ''
      try {
        restoreOut = await invokeDynamicAtomicTool(
          ctx.toolRegistry,
          'session.restore',
          { reason: campaignTerm.reason },
          `${ctx.sessionId}:s${stepIndex}:campaign-stage6-restore`,
          afterObs,
          undefined,
          stepIndex,
        )
      }
      finally {
        ctx.pendingCampaignRecoveryFailureEvidence = false
      }
      const restoreFailed = restoreOut.startsWith('contradicted:') || restoreOut.startsWith('blocked:') || restoreOut.startsWith('Tool ')
      if (restoreFailed && campaignTerm.outcome === 'branch_bad_end') {
        ctx.campaignState.lastOutcome = 'run_failed'
        ctx.finalOutcome = 'loss'
        return { shouldTerminate: true }
      }
      ctx.lastAfterObs = ctx.latestPerceivedObservation
      ctx.pendingScratchpadNotes.push(`[Campaign Checkpoint Recovery]: ${campaignTerm.reason}`)
      return { shouldTerminate: false }
    }

    if (campaignTerm.outcome === 'recoverable_defeat') {
      ctx.campaignState.pendingPostDefeatReorg = true
      ctx.entityTable = upsertEntityRecord(ctx.entityTable, {
        entityKey: 'campaign_recovery_state',
        kind: 'flag',
        label: 'Campaign Post-Defeat Recovery State',
        attributeOrigin: 'world_observed',
        sceneScoped: false,
        observedPhase: 'after',
        attrs: { post_defeat_stabilized: false },
        stepIndex: cStep,
      })
      ctx.pendingScratchpadNotes.push(`[Campaign Defeat Recovery]: ${campaignTerm.reason}`)
      return { shouldTerminate: false }
    }

    if (campaignTerm.outcome === 'clear_candidate') {
      ctx.campaignState.pendingClearCandidate = true
      ctx.pendingScratchpadNotes.push('[Campaign Clear Candidate]: Provisional completion signal observed; do not stop yet — verify final clear state independently.')
      return { shouldTerminate: false }
    }

    return { shouldTerminate: false }
  }

  if (nonCampaignExplicitLoss || effectiveEvalAfterForTerminal.isTerminal || verification.completed) {
    // `M13-1-R5/R6 P0-04.3`: Non-campaign explicit failure (`nonCampaignExplicitLoss`) UNCONDITIONALLY overrides
    // any final-frame `'win'` / `'completed'` or live-control respawn detector, preventing victory distillation!
    if (nonCampaignExplicitLoss || effectiveEvalAfterForTerminal.terminalOutcome === 'loss' || verification.terminalOutcome === 'loss') {
      ctx.finalOutcome = 'loss'
      ctx.completionSource = verification.completionSource ?? 'evaluator'
    }
    else {
      ctx.finalOutcome = verification.terminalOutcome ?? effectiveEvalAfterForTerminal.terminalOutcome ?? 'completed_provisional'
      ctx.completionSource = verification.completionSource ?? (effectiveEvalAfterForTerminal.isTerminal ? 'evaluator' : undefined)
    }
    return { shouldTerminate: true }
  }

  return { shouldTerminate: false }
}
