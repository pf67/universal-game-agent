import type {
  CertifiedKnowledgeBinding,
  ImmutableKernelRequestRecord,
  KnowledgeProvenance,
  KnowledgeVerificationProof,
} from '../campaign/campaign-contracts'
import type {
  ArbitrationCandidateProposal,
  CampaignCoordinatorState,
} from '../campaign/campaign-coordinator'
import type {
  ConsequenceCommitPolicy,
  ConsequenceLexicon,
} from '../contracts/consequence-policy'
import type {
  GameKnowledgePack,
  RunPolicy,
} from '../contracts/knowledge-pack'
import type {
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
  GoalMode,
  OfflineEvaluatedState,
} from '../contracts/surface'
import type {
  AgentModelIdentity,
  AtomicAgentArmId,
  AtomicAgentSessionResult,
  AtomicAgentStepTrace,
  AtomicDecisionPayload,
  AtomicProposal,
  AtomicRawTurnRecord,
  AtomicReceipt,
  AtomicTierMemory,
  CampaignContinuationSnapshot,
  CompletionCriticAdapter,
  CompletionCriticConfigSummary,
} from '../contracts/trace'
import type { PartialRuntimeTuning } from '../contracts/tuning'
import type { DomainDiagnosticDetector } from '../diagnostics/progress-diagnostics'
import type {
  HeartbeatMode,
  MetaRecoveryTrainingEvent,
  ReflectionMode,
  ReflectionPolicy,
} from '../diagnostics/reflection/reflection-contracts'
import type {
  EpistemicSupervisor,
  TrustedObservedEvidenceRecord,
} from '../epistemic/epistemic-supervisor'
import type { CreateHomeostaticLogisticsStateParams } from '../logistics/homeostatic-logistics-planner'
import type { HomeostaticLogisticsState } from '../logistics/logistics-contracts'
import type { CrossEpisodePriorLedger } from '../memory/cross-episode-priors'
import type { GenericEntityTableState } from '../memory/entity-table'
import type { GenericMemoryLedgerState } from '../memory/memory-ledger-tool'
import type {
  MetaBranchMemoryState,
  PersistentGameMemoryPayload,
  TimelineCheckpointSnapshot,
  TimelineMemoryState,
  TrustedPersistentStoreVerifier,
} from '../memory/memory-scopes'
import type { UnifiedStateGraph } from '../memory/state-graph'
import type { GenericVisualPlaceMemory } from '../memory/visual-place-memory'
import type { ObjectiveTreeState } from '../objectives/objective-tree'
import type { SemanticPredicate } from '../objectives/predicates'
import type { AgentModelAdapter } from '../registry/model-registry'
import type {
  AgentPreparedToolCall,
  AgentToolAdapterRegistration,
  AgentToolDispatchReceipt,
} from '../registry/tool-contract'
import type { TieredDomainAdapter } from '../routing/tiered-domain-orchestrator'
import type { SkillRegistryState } from '../skills/skill-runner'
import type {
  EpistemicMentorToolAdapter,
  EpistemicSearchToolAdapter,
  EpistemicVisualEvidenceProvider,
  LogisticsResourceObserver,
} from './m13-runtime-bridge'
import type {
  AtomicSessionObs,
  AtomicSessionRuntimeContext,
  StagedExternalHypothesisRecord,
} from './stages'

import { parse as parseValibot } from 'valibot'

import {
  areAllVerificationProofsInRegistryValid,
  computeCanonicalFactSemanticDigest,
  computeCanonicalMacroSemanticDigest,
  computeCanonicalRuleSemanticDigest,
  computeCanonicalSkillSemanticDigest,
  isKnownLocalAncestorToken,
  isProvenanceEligibleForPersistence,
  isValidKnowledgeVerificationProof,
} from '../campaign/campaign-contracts'
import { createCampaignCoordinatorState } from '../campaign/campaign-coordinator'
import { rollbackTombstonesToCheckpoint } from '../campaign/milestone-tombstone'
import {
  rollbackWorldlineProgress,
  snapshotWorldlineProgress,
} from '../campaign/progress-ratchet'
import {
  consumeKernelSealedContinuationSnapshot,
  createSessionKernelProofAuthority,
  EPISTEMIC_PERMIT_ACQUIRED_SYMBOL,
  KERNEL_MINTED_OPAQUE_METADATA_SYMBOL,
  mintSecureRandomHex,
  resolveVerifiedDiskPayloadAttestation,
  sealKernelContinuationSnapshot,
  sealKernelSessionProvenanceResult,
} from '../campaign/proof-seal'
import {
  surfaceRetainsLiveGameplayControls,
} from '../campaign/terminal-classifier'
import {
  DEFAULT_COMMON_UI_LEXICON,
  normalizeSingletonLabel,
} from '../contracts/consequence-policy'
import {
  mergeConsequenceLexiconWithPack,
  resolveEffectiveSessionGoal,
  resolveEpistemicPolicy,
  resolveRunPolicy,
} from '../contracts/knowledge-pack'
import {
  evaluateOfflineGameState,
} from '../contracts/surface'
import {
  computeTuningHash,
  isPromptModeV3OrNewer,
  isPromptModeV31OrNewer,
  isPromptModeV32OrNewer,
  resolveRuntimeTuning,
} from '../contracts/tuning'
import { getAtomicAgentArmConfig } from '../deliberation/response-parser'
import { createCanonicalProgressState } from '../diagnostics/canonical-progress'
import {
  resolveHeartbeatMode,
  resolveReflectionMode,
} from '../diagnostics/reflection/reflection-contracts'
import {
  applyBeliefWriteThroughSupervisor,
  applyRuleWriteThroughSupervisor,
  captureReflectionWorldlineHeartbeatSnapshot,
  createReflectionSupervisorState,
  getReadableLedgerForSupervisor,
  onReflectionWorldlineRestored,
  shouldSuppressShortCircuitForRecovery,
} from '../diagnostics/reflection/reflection-supervisor'
import {
  createEpistemicSupervisor,
  createTrustedObservedEvidenceFromSurface,
  DEFAULT_EPISTEMIC_BLANK_CAPTURE_CIRCUIT_THRESHOLD,
} from '../epistemic/epistemic-supervisor'
import {
  captureLogisticsCheckpoint,
  createHomeostaticLogisticsState,
  observeAndDecayResourceChannels,
  reconcileLogisticsTimelineEpoch,
} from '../logistics/homeostatic-logistics-planner'
import {
  createCrossEpisodePriorLedger,
  deserializeCrossEpisodePriorLedger,
  distillEpisodeOutcomeToPriors,
  normalizeCrossEpisodeMemoryMode,
} from '../memory/cross-episode-priors'
import {
  createGenericEntityTable,
  ingestMemoryNoteIntoEntityTable,
} from '../memory/entity-table'
import {
  createCuratorRuntimeState,
  extractObservationNarrativeLines,
} from '../memory/memory-curator'
import {
  createGenericMemoryLedger,
  createGenericMemoryToolAdapters,
  queryMemoryDigest,
} from '../memory/memory-ledger-tool'
import {
  appendNarrativeLinesToTimeline,
  createMetaBranchMemoryState,
  createTimelineCheckpointSnapshot,
  createTimelineMemoryState,
  hydrateSessionFromPersistentMemory,
  recordBranchOutcomeOnRestore,
  restoreTimelineFromSnapshot,
  syncTimelineMemoryFromSession,
} from '../memory/memory-scopes'
import { createNarrativeSearchToolAdapter } from '../memory/narrative-search'
import {
  createUnifiedStateGraph,
  recordStateGraphRestoreEdge,
} from '../memory/state-graph'
import {
  createGenericVisualPlaceMemory,
  recordVisualPlace,
} from '../memory/visual-place-memory'
import {
  assertValidGoalModeAndPromptMode,
  wakeupBlockedLeadsFromEntities,
} from '../objectives/autonomous-goals'
import {
  createObjectiveTreeState,
  ensureHydratedObjectiveTreeInstances,
  getActiveSubgoal,
} from '../objectives/objective-tree'
import {
  createPerceptionSessionCache,
  runPerceptionPipeline,
} from '../perception/pipeline'
import { createAgentRuntimeComponentRegistry } from '../registry/component-registry'
import {
  agentModelAdapterRegistration,
  createAgentModelAdapterRegistry,
} from '../registry/model-registry'
import {
  agentToolCapability,
  createAgentToolAdapterRegistry,
} from '../registry/tool-contract'
import {
  createDomainTieredOrchestratorState,
  detectGenericComplexityEscalation,
  registerTieredDomainComponents,
} from '../routing/tiered-domain-orchestrator'
import {
  convertLearnedMacroToSkill,
  createSkillRegistry,
  SkillSpecSchema,
  upsertSkillSpec,
} from '../skills/skill-runner'
import { createAtomicSurfaceToolAdapters } from '../tools/surface-tools'
import {
  buildAuthoritativeObservationSnapshot,
  createCoreEpistemicToolAdapter,
  evaluateMicroStepHomeostaticInterrupt,
  extractGenericResourceObservationsFromRuntime,
  isLogisticsDecisionPreempting,
} from './m13-runtime-bridge'
import {
  decideStage,
  evaluateAndRecallStage,
  guardAndCommitStage,
  hasVerifiedSafeAnchorEvidence,
  ingestObservedSemanticProbesIntoWorldState,
  perceiveStage,
  resolveCanonicalSpatialLocationIdentity,
  routeStage,
  verifyReflectAndTraceStage,
} from './stages'

export interface RunAtomicGameAgentSessionParams {
  profile: GameValidationProfile
  driver: AtomicSurfaceDriver
  modelAdapter?: AgentModelAdapter
  plannerAdapter?: AgentModelAdapter
  curatorAdapter?: AgentModelAdapter
  reflectorAdapter?: AgentModelAdapter
  criticAdapter?: CompletionCriticAdapter
  arm: AtomicAgentArmId
  maxSteps: number
  maxConsecutiveBlankFrames?: number
  sessionId?: string
  tuning?: PartialRuntimeTuning
  runPolicy?: Partial<RunPolicy>
  goalMode?: GoalMode
  reflectionMode?: ReflectionMode
  heartbeatMode?: HeartbeatMode
  reflectionPolicy?: Partial<ReflectionPolicy>
  awaitReflectorInFlight?: boolean
  knowledgePack?: GameKnowledgePack
  kernelCommit?: string
  modelIdentity?: AgentModelIdentity
  criticConfig?: CompletionCriticConfigSummary
  consequenceLexicon?: ConsequenceLexicon
  consequencePolicy?: ConsequenceCommitPolicy
  domainDetectors?: readonly DomainDiagnosticDetector[]
  enableModelGoalCompletion?: boolean
  customEvaluator?: (observation: AtomicSurfaceObservation) => OfflineEvaluatedState
  initialMemoryLedger?: GenericMemoryLedgerState
  initialPlaceMemory?: GenericVisualPlaceMemory
  initialStateGraph?: UnifiedStateGraph
  initialEntityTable?: GenericEntityTableState
  initialObjectiveTree?: ObjectiveTreeState
  initialSkillRegistry?: SkillRegistryState
  initialTimelineMemory?: TimelineMemoryState
  initialMetaBranchMemory?: MetaBranchMemoryState
  initialCrossEpisodePriors?: CrossEpisodePriorLedger
  campaignMode?: boolean
  maxCampaignActions?: number
  autoInitialRecoveryCheckpoint?: boolean
  continuationState?: CampaignContinuationSnapshot
  initialCampaignState?: CampaignCoordinatorState
  initialLogisticsState?: HomeostaticLogisticsState
  logisticsConfig?: CreateHomeostaticLogisticsStateParams
  logisticsResourceObserver?: LogisticsResourceObserver
  epistemicSupervisor?: EpistemicSupervisor
  epistemicSupervisorConfig?: Parameters<typeof createEpistemicSupervisor>[0]
  epistemicSearchAdapter?: EpistemicSearchToolAdapter | ((supervisor: EpistemicSupervisor) => EpistemicSearchToolAdapter)
  epistemicMentorAdapter?: EpistemicMentorToolAdapter | ((supervisor: EpistemicSupervisor) => EpistemicMentorToolAdapter | undefined)
  epistemicVisualEvidenceProvider?: EpistemicVisualEvidenceProvider
  initialVerificationProofs?: Record<string, KnowledgeVerificationProof>
  initialUnverifiedHypothesisIds?: readonly string[]
  initialKnownExternalHypothesisIds?: readonly string[]
  extraToolAdapters?: readonly AgentToolAdapterRegistration[]
  externalHypothesisProvider?: (request: {
    incidentId: string
    requestId: string
    blockedGoalId: string
    blockedGoalInstanceId?: string
    timelineId: string
    timelineEpoch: number
    authorizedCapability: string
    sceneKey?: string
    stepIndex: number
    input: Record<string, unknown>
  }) => Promise<{
    status?: string
    hypotheses?: Array<{
      hypothesisId?: string
      blockedGoalId?: string
      incidentId?: string
      requestId?: string
      timelineId?: string
      timelineEpoch?: number
      targetPredicate?: SemanticPredicate
      expectedActionSignature?: string
      title?: string
    }>
  }> | {
    status?: string
    hypotheses?: Array<{
      hypothesisId?: string
      blockedGoalId?: string
      incidentId?: string
      requestId?: string
      timelineId?: string
      timelineEpoch?: number
      targetPredicate?: SemanticPredicate
      expectedActionSignature?: string
      title?: string
    }>
  }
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
  persistentDomainId?: string
  persistentMemory?: PersistentGameMemoryPayload
  persistentMemoryVerifier?: TrustedPersistentStoreVerifier
  dumpTrainingTrace?: boolean
  onStepCompleted?: (trace: AtomicAgentStepTrace) => Promise<void> | void
  onRawTurn?: (turn: AtomicRawTurnRecord) => Promise<void> | void
  onRecoveryEvent?: (event: MetaRecoveryTrainingEvent) => Promise<void> | void
}

function mintRandomOpaqueNamespace(): string {
  // `M13-1-R6 P1-09`: Fail-closed Web Crypto CSPRNG — refuses deterministic digest/timestamp fallbacks!
  return mintSecureRandomHex(6)
}

/**
 * Resolves the first non-blank trimmed persistent domain identifier (`M12-2.3 P1-N05`),
 * ensuring whitespace-only `domainId: "   "` safely falls back to `gameId` / `suiteId` / `profileId`
 * identically across CLI persistence stores and kernel session hydration.
 */
export function resolvePersistentDomainKey(...candidates: Array<string | undefined>): string {
  for (const candidate of candidates) {
    if (typeof candidate === 'string') {
      const trimmed = candidate.trim()
      if (trimmed.length > 0)
        return trimmed
    }
  }
  return 'generic-domain'
}

/**
 * Runs a pure, domain-agnostic game agent session using the 6-stage kernel pipeline:
 * `perceiveStage -> evaluateAndRecallStage -> routeStage -> decideStage -> guardAndCommitStage -> verifyReflectAndTraceStage`.
 */
export async function runAtomicGameAgentSession(
  params: RunAtomicGameAgentSessionParams,
): Promise<AtomicAgentSessionResult> {
  const effectiveTuningOverrides: PartialRuntimeTuning | undefined
    = params.tuning?.promptMode && isPromptModeV3OrNewer(params.tuning.promptMode) && params.driver.capabilities?.tuning
      ? {
          ...params.tuning,
          perception: {
            ...params.driver.capabilities.tuning,
            ...params.tuning.perception,
          },
        }
      : params.tuning
  const tuning = resolveRuntimeTuning(effectiveTuningOverrides)
  const effectiveGoalMode: GoalMode = params.goalMode ?? params.profile.goalMode ?? 'directed'
  assertValidGoalModeAndPromptMode(effectiveGoalMode, tuning.promptMode)
  const tuningHash = computeTuningHash(tuning)
  const runPolicy = resolveRunPolicy({
    ...params.profile.defaultRunPolicy,
    ...params.runPolicy,
  })
  const baseConsequenceLexicon = params.consequenceLexicon ?? DEFAULT_COMMON_UI_LEXICON
  const consequenceLexicon = mergeConsequenceLexiconWithPack(
    baseConsequenceLexicon,
    params.knowledgePack,
    runPolicy,
  )
  const effectiveGoal = resolveEffectiveSessionGoal({
    profile: params.profile,
    knowledgePack: params.knowledgePack,
    runPolicy,
    promptMode: tuning.promptMode,
  })
  const config = getAtomicAgentArmConfig(params.arm, tuning)
  const sessionId = params.sessionId ?? `${params.profile.gameId}-${params.arm}-${Date.now()}`

  const runtimeRegistry = createAgentRuntimeComponentRegistry()
  const modelRegistry = createAgentModelAdapterRegistry()
  const toolRegistry = createAgentToolAdapterRegistry()

  const effectiveReflectionMode = resolveReflectionMode({
    promptMode: tuning.promptMode,
    arm: params.arm,
    enableDiagnostics: config.enableDiagnostics,
    explicitMode: params.reflectionMode,
  })
  const effectiveHeartbeatMode = resolveHeartbeatMode({
    goalMode: effectiveGoalMode,
    explicitHeartbeatMode: params.heartbeatMode,
  })
  // `M12-2.1 P1-07`: Single canonical persistent domain key unifying multi-scenario suite runs
  // (`suiteId = 's'`, `scenario = 'a'`, `profile.gameId = 's_a'`, `profile.domainId = 's'`)
  // across `hydrateSessionFromPersistentMemory`, `crossEpisodePriors`, `continuationState`, and `persistSessionForPolicy`.
  const effectivePersistentDomainId = resolvePersistentDomainKey(
    params.persistentDomainId,
    params.profile.domainId,
    params.profile.gameId,
    sessionId,
  )

  const reflectionState = createReflectionSupervisorState({
    mode: effectiveReflectionMode,
    heartbeatMode: effectiveHeartbeatMode,
    policy: params.reflectionPolicy,
  })
  // `M13-1-R7 P0-02 C` & `P1-09`: Consume the private authoritative continuation clone ONCE,
  // verifying full 256-bit SHA-256 across ALL nested state, domain binding, and non-conflicting initial* overrides!
  const rawContinuation = params.continuationState
  const cont = rawContinuation !== undefined
    ? consumeKernelSealedContinuationSnapshot(rawContinuation, effectivePersistentDomainId)
    : undefined
  if (rawContinuation !== undefined && !cont) {
    throw new Error(
      'Rejected unauthenticated, domain-mismatched, already-consumed, or tampered continuationState: continuation snapshots must originate from an unconsumed kernel-sealed session slice for the same domain.',
    )
  }
  if (
    cont
    && (
      params.initialCampaignState !== undefined
      || params.initialObjectiveTree !== undefined
      || params.initialMemoryLedger !== undefined
      || params.initialSkillRegistry !== undefined
      || params.initialTimelineMemory !== undefined
      || params.initialEntityTable !== undefined
      || params.initialStateGraph !== undefined
      || params.initialPlaceMemory !== undefined
    )
  ) {
    throw new Error(
      'Rejected conflicting initial* state override alongside authenticated continuationState.',
    )
  }
  if (cont?.reflectionSnapshot) {
    reflectionState.timelineEpoch = cont.reflectionSnapshot.timelineEpoch
    reflectionState.quarantinedMemories = structuredClone(cont.reflectionSnapshot.quarantinedMemories)
    reflectionState.coolingRules = structuredClone(cont.reflectionSnapshot.coolingRules)
    reflectionState.heartbeat = structuredClone(cont.reflectionSnapshot.heartbeat)
    if (typeof cont.reflectionSnapshot.fastPressure === 'number' && Number.isFinite(cont.reflectionSnapshot.fastPressure))
      reflectionState.pressure.fastPressure = cont.reflectionSnapshot.fastPressure
    if (typeof cont.reflectionSnapshot.slowPressure === 'number' && Number.isFinite(cont.reflectionSnapshot.slowPressure))
      reflectionState.pressure.slowPressure = cont.reflectionSnapshot.slowPressure
    if (typeof cont.reflectionSnapshot.lastReflectionStep === 'number' && Number.isFinite(cont.reflectionSnapshot.lastReflectionStep))
      reflectionState.heartbeat.lastCompletedStep = cont.reflectionSnapshot.lastReflectionStep
    if (typeof cont.reflectionSnapshot.reflectionsUsed === 'number' && Number.isFinite(cont.reflectionSnapshot.reflectionsUsed))
      reflectionState.reflectorCallsCompleted = cont.reflectionSnapshot.reflectionsUsed
  }

  const verifiedSingletonLabels = new Set<string>()
  const domainAdapter: TieredDomainAdapter<
    AtomicSessionObs,
    AtomicDecisionPayload,
    AtomicProposal,
    AtomicReceipt,
    AtomicTierMemory
  > = {
    domainId: params.profile.gameId,
    createInitialMemory: () => ({ consecutiveNoChange: 0 }),
    needsSpecialized: (_state, obs) =>
      obs.matchedSkill
        ? { reason: `Auto-skill "${obs.matchedSkill.spec.skillId}" matched precondition.` }
        : undefined,
    selectShortCircuit: (state, obs) => {
      if (!config.enableShortCircuit)
        return undefined
      if (shouldSuppressShortCircuitForRecovery(reflectionState))
        return undefined
      if (state.memory.consecutiveNoChange > 0)
        return undefined
      if (obs.observation.hasCanvas || obs.signals.openDiagnosisActive)
        return undefined
      if (!obs.soleActionButton)
        return undefined
      const norm = normalizeSingletonLabel(obs.soleActionButton.name)
      if (!norm || !verifiedSingletonLabels.has(norm))
        return undefined
      if (obs.signals.hasModalChoice && !obs.soleActionButton.inDialog)
        return undefined
      return {
        reason: `Verified non-destructive singleton action "${obs.soleActionButton.name}"`,
        proposal: {
          goalStatus: 'in_progress',
          action: {
            kind: 'act',
            action: { op: 'click', ref: obs.soleActionButton.ref },
            targetKey: obs.soleActionButton.name,
            summary: `click ${obs.soleActionButton.name}`,
          },
          rationale: `Short-circuit verified singleton action: ${obs.soleActionButton.name}.`,
          approachSignature: `click:${obs.soleActionButton.name}`,
        },
      }
    },
    detectEscalation: (_state, obs) =>
      detectGenericComplexityEscalation(obs.signals, {
        highBranchingThreshold: tuning.routing.highBranchingThreshold,
        highStakesRatio: tuning.routing.highStakesRatio,
        alwaysThink: config.alwaysThink,
      }),
    hasEffectiveProgress: (_state, _proposal, receipt) => receipt.verifiedProgress,
    updateMemory: (mem, proposal, receipt) => ({
      lastActionLabel: proposal.action.summary,
      consecutiveNoChange: (receipt.verifiedProgress || receipt.transientAsyncAdvance) ? 0 : mem.consecutiveNoChange + 1,
    }),
    summarizeMemory: mem => mem.lastActionLabel ?? '',
  }

  registerTieredDomainComponents(runtimeRegistry, {
    domainId: params.profile.gameId,
    domainImplementation: domainAdapter,
    routerImplementation: domainAdapter,
    tier1Implementation: { tier: 'tier1_direct' },
    tier2Implementation: { tier: 'tier2_escalated' },
  })

  if (params.modelAdapter) {
    modelRegistry.register(agentModelAdapterRegistration({
      componentId: 'active-strategist-model',
      roles: ['strategist'],
      priority: 100,
      implementation: params.modelAdapter,
    }))
  }
  if (params.plannerAdapter) {
    modelRegistry.register(agentModelAdapterRegistration({
      componentId: 'active-planner-model',
      roles: ['planner'],
      priority: 100,
      implementation: params.plannerAdapter,
    }))
  }
  if (params.curatorAdapter) {
    modelRegistry.register(agentModelAdapterRegistration({
      componentId: 'active-curator-model',
      roles: ['curator'],
      priority: 100,
      implementation: params.curatorAdapter,
    }))
  }
  if (params.reflectorAdapter && effectiveReflectionMode !== 'off') {
    modelRegistry.register(agentModelAdapterRegistration({
      componentId: 'active-reflector-model',
      roles: ['reflector'],
      priority: 100,
      implementation: params.reflectorAdapter,
    }))
  }

  const tieredState = createDomainTieredOrchestratorState({
    taskId: sessionId,
    goal: effectiveGoal,
    completionPolicy: 'reach-goal',
    scope: 'direct_local',
    maxTier2Escalations: tuning.routing.maxReactiveTier2,
    allowTier3Fallback: false,
  }, domainAdapter)

  const baseMemoryLedger = params.initialMemoryLedger
    ? structuredClone(params.initialMemoryLedger)
    : (cont ? structuredClone(cont.memoryLedger) : createGenericMemoryLedger())
  const baseSkillRegistry = params.initialSkillRegistry
    ? structuredClone(params.initialSkillRegistry)
    : (cont ? structuredClone(cont.skillRegistry) : createSkillRegistry(isPromptModeV3OrNewer(tuning.promptMode) ? params.profile.initialSkills : undefined))
  const campaignEnabled = params.campaignMode ?? Boolean(runPolicy.campaign?.enabled || cont)
  const initialCampaignState = params.initialCampaignState
    ? structuredClone(params.initialCampaignState)
    : (cont
        ? structuredClone(cont.campaignState)
        : createCampaignCoordinatorState({
            campaignId: sessionId,
            rootIntent: effectiveGoal,
            maxCampaignActions: params.maxCampaignActions ?? runPolicy.campaign?.maxActions ?? params.maxSteps,
            timelineEpoch: reflectionState.timelineEpoch,
          }))
  const sessionTimelineId = cont?.timelineId ?? params.epistemicSupervisor?.sandbox.getTimelineId() ?? sessionId
  const initialRevokedProofIds = new Set<string>(cont?.revokedProofIds ?? [])
  const initialRevokedTimelineEpochs = new Set<number>(cont?.revokedTimelineEpochs ?? [])
  const verifiedDiskPayload = resolveVerifiedDiskPayloadAttestation(
    params.persistentMemory,
    effectivePersistentDomainId,
    params.persistentMemoryVerifier,
  )
  // `M13-1-R8 P0-02 ⑤`: Partition historical cold-start disk proofs vs current-timeline session proofs so
  // historical proofs NEVER cause valid new current-timeline proofs to be dropped during persistence merge!
  const initialHistoricalVerificationProofs: Record<string, KnowledgeVerificationProof> = {}
  const initialSessionVerificationProofs: Record<string, KnowledgeVerificationProof> = {}
  if (
    params.persistentMemory?.verificationProofs
    && areAllVerificationProofsInRegistryValid(params.persistentMemory.verificationProofs, {
      expectedDomainId: effectivePersistentDomainId,
      requireKernelIssuedProof: true,
      diskAttestation: verifiedDiskPayload?.credential,
      persistentMemoryVerifier: params.persistentMemoryVerifier,
    })
  ) {
    for (const [pid, proof] of Object.entries(params.persistentMemory.verificationProofs)) {
      if (
        proof
        && proof.proofId.trim() === pid.trim()
        && isValidKnowledgeVerificationProof(proof, {
          revokedProofIds: initialRevokedProofIds,
          expectedDomainId: effectivePersistentDomainId,
          runPolicy,
          requireKernelIssuedProof: true,
          diskAttestation: verifiedDiskPayload?.credential,
          persistentMemoryVerifier: params.persistentMemoryVerifier,
        })
      ) {
        initialHistoricalVerificationProofs[pid] = structuredClone(proof)
      }
    }
  }
  if (
    cont?.historicalVerificationProofs
    && areAllVerificationProofsInRegistryValid(cont.historicalVerificationProofs, {
      expectedDomainId: effectivePersistentDomainId,
      requireKernelIssuedProof: true,
      diskAttestation: verifiedDiskPayload?.credential,
      persistentMemoryVerifier: params.persistentMemoryVerifier,
    })
  ) {
    for (const [pid, proof] of Object.entries(cont.historicalVerificationProofs)) {
      if (
        proof
        && proof.proofId.trim() === pid.trim()
        && isValidKnowledgeVerificationProof(proof, {
          revokedProofIds: initialRevokedProofIds,
          expectedDomainId: effectivePersistentDomainId,
          runPolicy,
          requireKernelIssuedProof: true,
          diskAttestation: verifiedDiskPayload?.credential,
          persistentMemoryVerifier: params.persistentMemoryVerifier,
        })
      ) {
        initialHistoricalVerificationProofs[pid] = structuredClone(proof)
      }
    }
  }
  const contSessionProofSource = cont?.sessionVerificationProofs ?? cont?.verificationProofs
  if (contSessionProofSource) {
    const filteredContSession: Record<string, KnowledgeVerificationProof> = {}
    for (const [pid, proof] of Object.entries(contSessionProofSource)) {
      if (proof && proof.timelineId.trim() === sessionTimelineId.trim())
        filteredContSession[pid] = proof
    }
    if (
      Object.keys(filteredContSession).length > 0
      && areAllVerificationProofsInRegistryValid(filteredContSession, {
        expectedDomainId: effectivePersistentDomainId,
        expectedTimelineId: sessionTimelineId,
        requireKernelIssuedProof: true,
      })
    ) {
      for (const [pid, proof] of Object.entries(filteredContSession)) {
        if (
          proof
          && proof.proofId.trim() === pid.trim()
          && isValidKnowledgeVerificationProof(proof, {
            revokedProofIds: initialRevokedProofIds,
            revokedTimelineEpochs: initialRevokedTimelineEpochs,
            expectedDomainId: effectivePersistentDomainId,
            expectedTimelineId: sessionTimelineId,
            runPolicy,
            requireKernelIssuedProof: true,
          })
        ) {
          initialSessionVerificationProofs[pid] = structuredClone(proof)
        }
      }
    }
  }
  if (
    params.initialVerificationProofs
    && areAllVerificationProofsInRegistryValid(params.initialVerificationProofs, {
      expectedDomainId: effectivePersistentDomainId,
      requireKernelIssuedProof: true,
    })
  ) {
    for (const [pid, proof] of Object.entries(params.initialVerificationProofs)) {
      if (
        proof
        && proof.proofId.trim() === pid.trim()
        && isValidKnowledgeVerificationProof(proof, {
          revokedProofIds: initialRevokedProofIds,
          revokedTimelineEpochs: initialRevokedTimelineEpochs,
          expectedDomainId: effectivePersistentDomainId,
          runPolicy,
          requireKernelIssuedProof: true,
        })
      ) {
        if (proof.timelineId.trim() === sessionTimelineId.trim())
          initialSessionVerificationProofs[pid] = structuredClone(proof)
        else
          initialHistoricalVerificationProofs[pid] = structuredClone(proof)
      }
    }
  }
  const initialVerificationProofs: Record<string, KnowledgeVerificationProof> = {
    ...initialHistoricalVerificationProofs,
    ...initialSessionVerificationProofs,
  }
  const initialRevokedHypotheses = new Set<string>(cont?.revokedHypothesisIds ?? [])
  const initialUnverifiedHypotheses = new Set<string>([
    ...(cont?.unverifiedHypothesisIds ?? []),
    ...(params.initialUnverifiedHypothesisIds ?? []),
    ...initialRevokedHypotheses,
  ])
  const initialKnownExternalHypotheses = new Set<string>([
    ...(params.persistentMemory?.knownExternalHypothesisIds ?? []),
    ...(cont?.knownExternalHypothesisIds ?? []),
    ...(params.initialKnownExternalHypothesisIds ?? []),
    ...(params.initialUnverifiedHypothesisIds ?? []),
    ...initialRevokedHypotheses,
    ...Object.values(initialVerificationProofs).map(p => p.hypothesisId),
  ])
  const initialRegisteredLocalProvenanceIds = new Set<string>([
    'local:diagnostic_resolution',
    ...(cont?.registeredLocalProvenanceIds ?? []),
    ...(verifiedDiskPayload?.attestedLocalProvenanceIds ?? []),
  ])
  const hydratedPersistentWithLineage = hydrateSessionFromPersistentMemory({
    runPolicy,
    expectedGameId: effectivePersistentDomainId,
    persistentMemory: params.persistentMemory,
    persistentMemoryVerifier: params.persistentMemoryVerifier,
    memoryLedger: baseMemoryLedger,
    skillRegistry: baseSkillRegistry,
    unverifiedHypothesisIds: initialUnverifiedHypotheses,
    knownExternalHypothesisIds: initialKnownExternalHypotheses,
    registeredLocalProvenanceIds: initialRegisteredLocalProvenanceIds,
  })
  for (const attestedLocalId of hydratedPersistentWithLineage.attestedLocalProvenanceIds)
    initialRegisteredLocalProvenanceIds.add(attestedLocalId)
  for (const [hpid, hproof] of Object.entries(hydratedPersistentWithLineage.verifiedHistoricalProofs)) {
    initialHistoricalVerificationProofs[hpid] = structuredClone(hproof)
    initialVerificationProofs[hpid] = structuredClone(hproof)
  }
  const initialEntityTable = params.initialEntityTable
    ? structuredClone(params.initialEntityTable)
    : (cont
        ? structuredClone(cont.entityTable)
        : (params.initialTimelineMemory?.entityTable
            ? structuredClone(params.initialTimelineMemory.entityTable)
            : createGenericEntityTable()))
  const initialTimeline = syncTimelineMemoryFromSession(
    params.initialTimelineMemory
      ? structuredClone(params.initialTimelineMemory)
      : (cont
          ? structuredClone(cont.timelineMemory)
          : createTimelineMemoryState({ entityTable: initialEntityTable })),
    {
      entityTable: initialEntityTable,
      memoryLedger: hydratedPersistentWithLineage.memoryLedger,
    },
  )

  const isV32Session = isPromptModeV32OrNewer(tuning.promptMode)
  const crossEpisodeMemoryMode = isV32Session
    ? normalizeCrossEpisodeMemoryMode(runPolicy.crossEpisodeMemory)
    : 'off'
  let initialCrossEpisodePriors: CrossEpisodePriorLedger | undefined
  if (isV32Session && crossEpisodeMemoryMode !== 'off') {
    if (params.initialCrossEpisodePriors) {
      const rawJson = JSON.stringify(params.initialCrossEpisodePriors)
      const verified = deserializeCrossEpisodePriorLedger(rawJson, effectivePersistentDomainId)
      initialCrossEpisodePriors = verified.ok
        ? verified.ledger
        : createCrossEpisodePriorLedger(effectivePersistentDomainId)
    }
    else if (
      params.persistentMemory?.crossEpisodePriorsJson
      && params.persistentMemory.gameId === effectivePersistentDomainId
    ) {
      const verified = deserializeCrossEpisodePriorLedger(
        params.persistentMemory.crossEpisodePriorsJson,
        effectivePersistentDomainId,
      )
      initialCrossEpisodePriors = verified.ok
        ? verified.ledger
        : createCrossEpisodePriorLedger(effectivePersistentDomainId)
    }
    else {
      initialCrossEpisodePriors = createCrossEpisodePriorLedger(effectivePersistentDomainId)
    }
  }

  const sessionOpaqueNamespace = cont?.opaqueNamespace ?? mintRandomOpaqueNamespace()
  const initialCampaignStepOffset = cont?.campaignStepOffset ?? 0
  const initialTimelineSnapshotsMap = new Map<string, TimelineCheckpointSnapshot>()
  for (const [slotKey, snapVal] of Object.entries(cont?.timelineSnapshotsBySlotId ?? {}))
    initialTimelineSnapshotsMap.set(slotKey, structuredClone(snapVal))
  const initialStagedHypothesesMap = new Map<string, StagedExternalHypothesisRecord>()
  for (const item of cont?.stagedExternalHypotheses ?? [])
    initialStagedHypothesesMap.set(item.opaqueHypothesisId, structuredClone(item))
  const initialOpaqueMap = new Map<string, string>(Object.entries(cont?.opaqueHandleByExternalKey ?? {}))
  const initialKernelRequestRegistry = new Map<string, ImmutableKernelRequestRecord>()
  for (const rec of cont?.kernelRequestRegistry ?? [])
    initialKernelRequestRegistry.set(rec.requestId, Object.freeze(structuredClone(rec)))
  const initialIssuedInc = new Set<string>(cont?.issuedKernelOpaqueHandles?.incident ?? [])
  const initialTrustedReq = new Set<string>(cont?.trustedRequestIds ?? cont?.issuedKernelOpaqueHandles?.request ?? [])
  const initialAllocatedReq = new Set<string>([
    ...(cont?.allocatedRequestHandles ?? []),
    ...(cont?.issuedKernelOpaqueHandles?.request ?? []),
    ...initialTrustedReq,
  ])
  const initialIssuedHyp = new Set<string>(cont?.issuedKernelOpaqueHandles?.hypothesis ?? [])
  const initialGoalScopedStallCounters = new Map<string, {
    consecutiveNoChange: number
    consecutiveNonProgress: number
    contradictedSteps: number
  }>()
  for (const [k, counters] of Object.entries(cont?.goalScopedStallCounters ?? {})) {
    initialGoalScopedStallCounters.set(k, { ...counters })
  }

  const logisticsEnabled = Boolean(
    campaignEnabled
    || params.initialLogisticsState
    || params.logisticsConfig
    || cont?.logisticsState,
  )
  const initialLogisticsState: HomeostaticLogisticsState = params.initialLogisticsState
    ? structuredClone(params.initialLogisticsState)
    : (cont?.logisticsState
        ? structuredClone(cont.logisticsState)
        : createHomeostaticLogisticsState({
            timelineEpoch: initialCampaignState.timelineEpoch,
            initialStep: initialCampaignStepOffset,
            ...params.logisticsConfig,
          }))

  const earlyEpistemicPolicy = resolveEpistemicPolicy(runPolicy)
  const shouldActivateEpistemicSupervisor = Boolean(
    params.epistemicSupervisor
    || params.epistemicSearchAdapter
    || params.epistemicMentorAdapter
    || params.epistemicSupervisorConfig
    || (campaignEnabled && earlyEpistemicPolicy.mode !== 'off'),
  )
  // `M13-Int-FINAL P1-07`: Validate caller-reused supervisor worldline on continuation AND seed fresh
  // supervisors with persisted monotonic campaign request/cost counters so multi-slice continuation NEVER resets budget!
  if (params.epistemicSupervisor && cont) {
    const supTl = params.epistemicSupervisor.sandbox.getTimelineId()
    const supEp = params.epistemicSupervisor.sandbox.getTimelineEpoch()
    if (supTl !== sessionTimelineId || supEp !== initialCampaignState.timelineEpoch) {
      throw new Error(
        `EpistemicSupervisor worldline mismatch on continuation (supervisor=${supTl}@e${supEp}, continuation=${sessionTimelineId}@e${initialCampaignState.timelineEpoch}).`,
      )
    }
    if (params.epistemicSupervisor.sandbox.getTrustedStep() < initialCampaignStepOffset) {
      params.epistemicSupervisor.sandbox.advanceTrustedStep(initialCampaignStepOffset)
    }
  }
  const initialEpistemicRequestsUsed = cont
    ? Math.max(
        cont.epistemicContinuation?.campaignRequestsUsed ?? 0,
        cont.campaignState.campaignBudget.externalRequestsSpent,
      )
    : (params.epistemicSupervisorConfig?.initialCampaignRequestsUsed ?? 0)
  const initialEpistemicCostMicros = cont
    ? (cont.epistemicContinuation?.campaignCostMicros ?? 0)
    : (params.epistemicSupervisorConfig?.initialCampaignCostMicros ?? 0)
  const epistemicSupervisor: EpistemicSupervisor | undefined = params.epistemicSupervisor
    ?? (shouldActivateEpistemicSupervisor
      ? createEpistemicSupervisor({
          initialTimelineId: sessionTimelineId,
          initialTimelineEpoch: initialCampaignState.timelineEpoch,
          initialStep: initialCampaignStepOffset,
          initialCampaignRequestsUsed: initialEpistemicRequestsUsed,
          initialCampaignCostMicros: initialEpistemicCostMicros,
          ...params.epistemicSupervisorConfig,
        })
      : undefined)
  const initialSandboxToOpaqueMap = new Map<string, string>(
    Object.entries(cont?.epistemicContinuation?.sandboxToOpaqueHypId ?? {}),
  )
  const initialOpaqueToSandboxMap = new Map<string, string>()
  for (const [sandboxId, opaqueId] of initialSandboxToOpaqueMap.entries())
    initialOpaqueToSandboxMap.set(opaqueId, sandboxId)
  const initialEpistemicCooldownMap = new Map<string, number>(
    Object.entries(cont?.epistemicContinuation?.cooldownByObstacleKey ?? {}),
  )
  const initialLocalProbeGoalInstancesMap = new Map<string, string>(
    Object.entries(cont?.epistemicContinuation?.localProbeGoalInstances ?? {}),
  )
  const resolvedSearchAdapter: EpistemicSearchToolAdapter | undefined = epistemicSupervisor && params.epistemicSearchAdapter
    ? (typeof params.epistemicSearchAdapter === 'function'
        ? params.epistemicSearchAdapter(epistemicSupervisor)
        : params.epistemicSearchAdapter)
    : undefined
  const resolvedMentorAdapter: EpistemicMentorToolAdapter | undefined = epistemicSupervisor && params.epistemicMentorAdapter
    ? (typeof params.epistemicMentorAdapter === 'function'
        ? params.epistemicMentorAdapter(epistemicSupervisor)
        : params.epistemicMentorAdapter)
    : undefined

  const ctx: AtomicSessionRuntimeContext = {
    sessionId,
    timelineId: sessionTimelineId,
    arm: params.arm,
    maxSteps: params.maxSteps,
    config,
    profile: params.profile,
    driver: params.driver,
    criticAdapter: params.criticAdapter,
    tuning,
    tuningHash,
    runPolicy,
    goalMode: effectiveGoalMode,
    knowledgePack: params.knowledgePack,
    effectiveGoal,
    usedKnowledgeRuleIdsSet: new Set<string>(),
    kernelCommit: params.kernelCommit,
    modelIdentity: params.modelIdentity,
    criticConfig: params.criticConfig ?? params.criticAdapter?.metadata,
    consequenceLexicon,
    consequencePolicy: params.consequencePolicy,
    modelRegistry,
    toolRegistry,
    observeTool: undefined as unknown as AtomicSessionRuntimeContext['observeTool'],
    domainAdapter,
    domainDetectors: params.domainDetectors,
    enableModelGoalCompletion: params.enableModelGoalCompletion,
    customEvaluator: params.customEvaluator,
    wantRawTrace: Boolean(params.dumpTrainingTrace || params.onRawTurn),
    onStepCompleted: params.onStepCompleted,
    onRawTurn: params.onRawTurn,
    onRecoveryEvent: params.onRecoveryEvent,
    awaitReflectorInFlight: params.awaitReflectorInFlight,
    reflectionState,
    lastCertifiedBeatCount: initialTimeline.episodicBeats.length,
    campaignEnabled,
    campaignState: initialCampaignState,
    logisticsEnabled,
    logisticsState: initialLogisticsState,
    observedLogisticsChannelIds: new Set<string>(Object.keys(initialLogisticsState.channels)),
    logisticsResourceObserver: params.logisticsResourceObserver,
    epistemicSupervisor,
    hasEpistemicSearchAdapter: Boolean(resolvedSearchAdapter),
    hasEpistemicMentorAdapter: Boolean(resolvedMentorAdapter),
    activeEpistemicAbortControllers: new Map<string, AbortController>(),
    epistemicStepObservedRecords: {},
    epistemicSandboxToOpaqueHypId: initialSandboxToOpaqueMap,
    epistemicOpaqueToSandboxHypId: initialOpaqueToSandboxMap,
    epistemicCooldownByObstacleKey: initialEpistemicCooldownMap,
    epistemicLocalProbeGoalInstances: initialLocalProbeGoalInstancesMap,
    campaignPreemptionEvaluator: params.campaignPreemptionEvaluator,
    campaignDefeatRespawnDetector: params.campaignDefeatRespawnDetector,
    pendingCampaignRecoveryFailureEvidence: false,
    persistentDomainId: effectivePersistentDomainId,
    // `M13-1-R8 P1-10 C`: Strictly separate `activeExternalHypothesisIds`, `unverifiedHypothesisIds`, and
    // `revokedHypothesisIds` — NEVER fold `cont.unverifiedHypothesisIds` or revoked hypotheses back into active!
    activeExternalHypothesisIds: new Set<string>([
      ...(cont?.activeExternalHypothesisIds ?? []),
      ...(params.initialUnverifiedHypothesisIds ?? []),
    ].filter(id => !initialRevokedHypotheses.has(id))),
    unverifiedHypothesisIds: initialUnverifiedHypotheses,
    revokedHypothesisIds: initialRevokedHypotheses,
    knownExternalHypothesisIds: initialKnownExternalHypotheses,
    verificationProofs: initialVerificationProofs,
    historicalVerificationProofs: initialHistoricalVerificationProofs,
    sessionVerificationProofs: initialSessionVerificationProofs,
    revokedProofIds: initialRevokedProofIds,
    revokedTimelineEpochs: initialRevokedTimelineEpochs,
    opaqueNamespace: sessionOpaqueNamespace,
    registeredIncidentIds: initialIssuedInc,
    registeredRequestIds: initialTrustedReq,
    allocatedRequestHandles: initialAllocatedReq,
    issuedKernelHypothesisHandles: initialIssuedHyp,
    opaqueHandleByExternalKey: initialOpaqueMap,
    nextOpaqueHandleSeq: cont?.nextOpaqueHandleSeq
      ? { ...cont.nextOpaqueHandleSeq }
      : { incident: 1, request: 1, hypothesis: 1 },
    kernelRequestRegistry: initialKernelRequestRegistry,
    worldlineMutationSeq: cont?.worldlineMutationSeq ?? 0,
    knowledgeWriteSeq: cont?.knowledgeWriteSeq ?? 0,
    leadObservedEffectByLeadId: new Map<string, string>(),
    stagedExternalHypotheses: initialStagedHypothesesMap,
    trustedDispatchReceiptRefs: new Set<string>(cont?.trustedDispatchReceiptRefs ?? []),
    trustedObservationEvidenceRefs: new Set<string>(cont?.trustedObservationEvidenceRefs ?? []),
    resolvedObjectiveIds: new Set<string>(cont?.resolvedObjectiveIds ?? []),
    verifiedPreemptorGoalIds: new Set<string>(cont?.verifiedPreemptorGoalIds ?? cont?.resolvedObjectiveIds ?? []),
    verifiedPreemptorInstanceIds: new Set<string>(cont?.verifiedPreemptorInstanceIds ?? cont?.campaignState.verifiedPreemptorInstanceIds ?? []),
    registeredLocalProvenanceIds: initialRegisteredLocalProvenanceIds,
    campaignStepOffset: initialCampaignStepOffset,
    ...(cont?.lastExternalResearchStep !== undefined ? { lastExternalResearchStep: cont.lastExternalResearchStep } : {}),
    ...(cont?.openImpasseIncident ? { openImpasseIncident: structuredClone(cont.openImpasseIncident) } : {}),
    ...(cont?.activeImpassePermit ? { activeImpassePermit: structuredClone(cont.activeImpassePermit) } : {}),
    goalScopedStallCounters: initialGoalScopedStallCounters,
    proofAuthority: undefined as unknown as AtomicSessionRuntimeContext['proofAuthority'],
    pendingSkillOutcomes: [],
    allocateOpaqueHandle: () => `opaque-inc-${sessionOpaqueNamespace}-1`,
    evaluateEpistemicExecutionGate: () => ({ allowed: false, skippedReason: 'policy_disabled' }),
    tryAcquireEpistemicDispatchPermit: () => ({ allowed: false, skippedReason: 'policy_disabled' }),

    memoryLedger: hydratedPersistentWithLineage.memoryLedger,
    placeMemory: params.initialPlaceMemory
      ? structuredClone(params.initialPlaceMemory)
      : (cont ? structuredClone(cont.placeMemory) : createGenericVisualPlaceMemory()),
    stateGraph: params.initialStateGraph
      ? structuredClone(params.initialStateGraph)
      : (cont ? structuredClone(cont.stateGraph) : createUnifiedStateGraph()),
    entityTable: initialEntityTable,
    // `M13-1-R8 P0-01 ④`: Guarantee every node in `objectiveTree` carries a unique non-empty
    // `objectiveInstanceId` BEFORE Stage 2 runs (including caller-supplied `initialObjectiveTree` & continuation trees!).
    objectiveTree: ensureHydratedObjectiveTreeInstances(
      params.initialObjectiveTree
        ? structuredClone(params.initialObjectiveTree)
        : (cont
            ? structuredClone(cont.objectiveTree)
            : createObjectiveTreeState({
                rootGoal: effectiveGoal,
                initialSubgoals: isPromptModeV3OrNewer(tuning.promptMode) ? params.profile.initialSubgoals : undefined,
                leaseLedgerByScopeKey: initialCampaignState.leaseLedgerByScopeKey,
                worldlineMilestoneCount: Object.keys(initialCampaignState.ratchet.worldlineProgress).length,
              })),
      initialCampaignStepOffset,
    ),
    skillRegistry: hydratedPersistentWithLineage.skillRegistry,
    timelineMemory: initialTimeline,
    timelineSnapshotsBySlotId: initialTimelineSnapshotsMap,
    metaBranchMemory: params.initialMetaBranchMemory
      ? structuredClone(params.initialMetaBranchMemory)
      : (cont ? structuredClone(cont.metaBranchMemory) : createMetaBranchMemoryState()),
    crossEpisodeMemoryMode,
    crossEpisodePriors: initialCrossEpisodePriors,
    episodePriorCandidates: [],
    episodePositiveTransitions: [],
    affordanceConfirmCounts: new Map<string, number>(),
    consecutiveTempoToggleSteps: 0,
    persistentRuleCandidates: [],
    curatorState: cont?.executionClocks?.curatorState
      ? structuredClone(cont.executionClocks.curatorState)
      : createCuratorRuntimeState(),
    checkpoints: cont?.checkpoints ? structuredClone(cont.checkpoints) : [],
    checkpointsSaved: cont?.checkpointsSaved ?? 0,
    restoresUsed: cont?.restoresUsed ?? 0,
    assistedByRestore: Boolean(cont?.assistedByRestore),
    plannerCalls: cont?.executionClocks?.plannerCalls ?? 0,
    plannerFallbacks: cont?.executionClocks?.plannerFallbacks ?? 0,
    ...(cont?.executionClocks?.lastPlannerStep !== undefined
      ? { lastPlannerStep: cont.executionClocks.lastPlannerStep }
      : {}),
    tieredState,
    verifiedSingletonLabels,
    trace: [],
    canonicalProgress: cont?.executionClocks?.canonicalProgress
      ? structuredClone(cont.executionClocks.canonicalProgress)
      : createCanonicalProgressState(6),
    diagnosticHistory: [],
    diagnosticTriggers: [],
    verificationStepsOnDiagnosis: 0,
    lastStepParseFailed: false,
    lastStepAgentVerifiedProgress: false,
    pendingUnexpectedEffects: [],
    pendingScratchpadNotes: [],
    consecutiveNoChange: 0,
    totalLlmCalls: 0,
    totalDynamicToolCalls: 0,
    thinkingCalls: 0,
    parseFailures: 0,
    auditRejections: 0,
    illegalActionLoops: 0,
    stateDesyncs: 0,
    closedReceipts: 0,
    finalOutcome: 'max_steps',
    maxConsecutiveBlankFrames: (
      typeof params.maxConsecutiveBlankFrames === 'number'
      && Number.isSafeInteger(params.maxConsecutiveBlankFrames)
      && params.maxConsecutiveBlankFrames > 0
    )
      ? params.maxConsecutiveBlankFrames
      : 0,
    consecutiveBlankCaptureSteps: 0,
    totalRealUiChanges: 0,
    criticCalls: cont?.executionClocks?.criticCalls ?? 0,
    proactiveCriticCalls: cont?.executionClocks?.proactiveCriticCalls ?? 0,
    criticTotalLatencyMs: 0,
    criticEstimatedCostUsd: 0,
    consecutiveStableFrames: 0,
    pendingPostTransitionCheck: false,
    proactiveCheckedScenes: new Set<string>(),
    prevStepHadBottomDialogText: false,
    lastDialogCloseCheckedNarrativeLen: 0,
    lastSpatialMilestoneCheckedNarrativeLen: 0,
    narrativeLog: [],
    previousFrameWasDark: false,
    prevHadRichBoard: false,
    perceptionCache: createPerceptionSessionCache(),
  }

  const getCurrentCampaignStep = (localStep?: number): number =>
    ctx.campaignStepOffset + (localStep ?? (ctx.trace.length + 1))

  ctx.proofAuthority = createSessionKernelProofAuthority({
    getTrustedDispatchReceiptRefs: () => ctx.trustedDispatchReceiptRefs,
    getTrustedEvidenceRefs: () => ctx.trustedObservationEvidenceRefs,
    getTrustedRequestIds: () => ctx.registeredRequestIds,
    getKernelRequestRegistry: () => ctx.kernelRequestRegistry,
    getResolvedGoalIds: () => ctx.resolvedObjectiveIds,
    getRevokedProofIds: () => ctx.revokedProofIds,
    getRevokedTimelineEpochs: () => ctx.revokedTimelineEpochs,
    expectedDomainId: effectivePersistentDomainId,
    expectedTimelineId: ctx.timelineId,
    getRunPolicy: () => ctx.runPolicy,
  })

  // `M13-1-R7/R8 P1-09`: CSPRNG session-isolated opaque handle allocator:
  // - Allocates `request` handles ONLY into `ctx.allocatedRequestHandles` (NEVER into `ctx.registeredRequestIds`
  //   until the transaction passes capability/gate/conflict checks AND provider execution succeeds without `'skipped'`!).
  // - Allocates distinct per-instance handles for `hypothesis` (`scopeKey` per request/incident/instance).
  ctx.allocateOpaqueHandle = (kind, rawExternalId, instanceScopeKey) => {
    const cleanRaw = rawExternalId.trim() || `${kind}-anon`
    const looksLikeKernelOpaque = /^opaque-(?:inc|req|hyp)-/i.test(cleanRaw)
    if (kind !== 'hypothesis') {
      const prefix = kind === 'incident'
        ? `opaque-inc-${ctx.opaqueNamespace}-`
        : `opaque-req-${ctx.opaqueNamespace}-`
      const seq = ctx.nextOpaqueHandleSeq[kind]
      ctx.nextOpaqueHandleSeq[kind] = seq + 1
      const handle = `${prefix}${seq}`
      ctx.opaqueHandleByExternalKey.set(`trace_last_raw:${kind}:${cleanRaw}`, handle)
      if (kind === 'incident')
        ctx.registeredIncidentIds.add(handle)
      else
        ctx.allocatedRequestHandles.add(handle)
      return handle
    }

    const scopedKey = instanceScopeKey
      ? `hypothesis_inst:${instanceScopeKey}:${looksLikeKernelOpaque ? `ext_collision:${cleanRaw}` : cleanRaw}`
      : undefined
    if (scopedKey) {
      const existingScoped = ctx.opaqueHandleByExternalKey.get(scopedKey)
      if (existingScoped)
        return existingScoped
    }
    const seq = ctx.nextOpaqueHandleSeq.hypothesis
    ctx.nextOpaqueHandleSeq.hypothesis = seq + 1
    const handle = `opaque-hyp-${ctx.opaqueNamespace}-${seq}`
    if (scopedKey)
      ctx.opaqueHandleByExternalKey.set(scopedKey, handle)
    if (!looksLikeKernelOpaque)
      ctx.opaqueHandleByExternalKey.set(`hypothesis_latest_unverified:${cleanRaw}`, handle)
    ctx.issuedKernelHypothesisHandles.add(handle)
    ctx.knownExternalHypothesisIds.add(handle)
    return handle
  }

  const resolvedEpistemicPolicy = resolveEpistemicPolicy(runPolicy)
  const allowedEpistemicCapabilities = new Set<string>(resolvedEpistemicPolicy.capabilities)
  const normalizeSingleEpistemicCapabilityToken = (raw: string): string => {
    const norm = raw.trim().toLowerCase()
    if (norm === 'search' || norm === 'epistemic.search')
      return 'epistemic.search'
    if (norm === 'consult' || norm === 'epistemic.consult')
      return 'epistemic.consult'
    return norm.startsWith('epistemic.') ? norm : `epistemic.${norm}`
  }
  const ALLOWED_EPISTEMIC_BUSINESS_INPUT_KEYS = new Set<string>([
    'query',
    'question',
    'topic',
    'hint',
    'focus',
    'keywords',
    'constraints',
    'observationSummary',
    'evidenceSummary',
    'targetLabel',
    'maxHypotheses',
  ])
  const normalizeAuthorizedExternalCapability = (
    capability: string,
    rawInput?: Record<string, unknown>,
  ): {
    ok: true
    authorizedCapability: string
    sanitizedInput: Record<string, unknown>
  } | {
    ok: false
    skippedReason: 'policy_disabled' | 'validation_failed'
  } => {
    if (resolvedEpistemicPolicy.mode === 'off' || allowedEpistemicCapabilities.size === 0)
      return { ok: false, skippedReason: 'policy_disabled' }
    const aliasValues = new Set<string>()
    for (const aliasKey of ['capability', 'authorizedCapability', 'delegatedCapability', 'mode', 'kind'] as const) {
      const v = rawInput?.[aliasKey]
      if (typeof v === 'string' && v.trim().length > 0)
        aliasValues.add(normalizeSingleEpistemicCapabilityToken(v))
    }
    if (aliasValues.size > 1) {
      // `M13-1-R7/R8 P1-NEW-02`: Reject conflicting capability aliases including `authorizedCapability`!
      return { ok: false, skippedReason: 'validation_failed' }
    }
    const explicitAlias = aliasValues.size === 1 ? [...aliasValues][0] : undefined
    let authorizedCapability: string
    if (capability === 'epistemic.request_research') {
      authorizedCapability = explicitAlias
        ?? (allowedEpistemicCapabilities.has('epistemic.search')
          ? 'epistemic.search'
          : (allowedEpistemicCapabilities.has('epistemic.consult') ? 'epistemic.consult' : 'epistemic.none'))
    }
    else {
      if (explicitAlias && explicitAlias !== capability)
        return { ok: false, skippedReason: 'validation_failed' }
      authorizedCapability = capability
    }
    if (!allowedEpistemicCapabilities.has(authorizedCapability))
      return { ok: false, skippedReason: 'policy_disabled' }

    // `M13-1-R8 P0-02 ④`: Strict business-parameter whitelist — identity/authority fields
    // (`blockedGoalInstanceId`, `authorizedCapability`, `requestId`, `incidentId`, etc.) can NEVER leak into `input`!
    const sanitizedInput: Record<string, unknown> = {}
    for (const [k, val] of Object.entries(rawInput ?? {})) {
      if (!ALLOWED_EPISTEMIC_BUSINESS_INPUT_KEYS.has(k))
        continue
      sanitizedInput[k] = structuredClone(val)
    }
    sanitizedInput.capability = authorizedCapability
    return {
      ok: true,
      authorizedCapability,
      sanitizedInput,
    }
  }

  const getCurrentActiveGoalIdentity = (): { goalId: string, goalInstanceId: string } => {
    const activeSub = getActiveSubgoal(ctx.objectiveTree)
    const goalId = activeSub?.objectiveId ?? ctx.campaignState.activeGoalId ?? '__campaign_root__'
    const goalInstanceId = activeSub?.objectiveInstanceId ?? `goal:${goalId}:e${ctx.reflectionState.timelineEpoch}`
    return { goalId, goalInstanceId }
  }

  const hasOpenGoalBoundImpasse = (goalId: string, goalInstanceId: string): boolean => {
    const activeSubNow = getActiveSubgoal(ctx.objectiveTree)
    const activeNodeMatchesInstance = Boolean(
      activeSubNow
      && activeSubNow.objectiveId === goalId
      && activeSubNow.objectiveInstanceId === goalInstanceId,
    )
    const hasOpenDiagnosis = Boolean(
      ctx.activeDiagnosis
      && (ctx.activeDiagnosis.status === 'open' || ctx.activeDiagnosis.status === 'checking')
      && ctx.activeDiagnosisScopedObjectiveId === goalId
      && Boolean(ctx.activeDiagnosisScopedObjectiveInstanceId)
      && ctx.activeDiagnosisScopedObjectiveInstanceId === goalInstanceId,
    )
    const hasGoalBoundPendingEval = ctx.reflectionState.pendingEvaluations.some(
      t => t.timelineEpoch === ctx.reflectionState.timelineEpoch
        && t.activeObjectiveIdAtApply === goalId
        && Boolean(t.activeObjectiveInstanceIdAtApply)
        && t.activeObjectiveInstanceIdAtApply === goalInstanceId,
    )
    const goalStall = ctx.goalScopedStallCounters.get(goalInstanceId)
    const hasGoalScopedReflectionPressure = Boolean(
      ctx.lastImpasseMeasuredObjectiveInstanceId === goalInstanceId
      && (goalStall?.contradictedSteps ?? 0) >= 2
      && (
        ctx.reflectionState.pressure.fastPressure >= ctx.reflectionState.policy.fastTrigger
        || ctx.reflectionState.pressure.slowPressure >= ctx.reflectionState.policy.slowTrigger
        || Boolean(ctx.reflectionState.activeOverlay)
      ),
    )
    const currentObjLease = activeNodeMatchesInstance ? ctx.campaignState.progressLeases[goalId] : undefined
    const currentObjLeaseStalled = Boolean(
      currentObjLease
      && (
        currentObjLease.stalled
        || (
          currentObjLease.bestRemainingDistance !== undefined
          && currentObjLease.stepsSinceLastRenewal >= Math.max(2, Math.floor(currentObjLease.leaseHorizonSteps / 2))
        )
      ),
    )
    const currentObjLeadBlocked = activeNodeMatchesInstance && Object.values(ctx.timelineMemory.leadLedger.leads).some(
      l => l.objectiveId === goalId && l.status === 'blocked',
    )
    const hasGoalScopedStall = Boolean(
      goalStall && (goalStall.consecutiveNoChange >= 2 || goalStall.consecutiveNonProgress >= 2),
    )
    const hasExhaustedSandboxLocalProbes = Boolean(
      ctx.epistemicSupervisor
      && (() => {
        const failedSigs = new Set(
          ctx.epistemicSupervisor.sandbox.listTrustedLocalProbeAttempts()
            .filter((a) => {
              if (
                (a.timelineId ?? ctx.timelineId) !== ctx.timelineId
                || (a.timelineEpoch ?? ctx.reflectionState.timelineEpoch) !== ctx.reflectionState.timelineEpoch
                || (a.outcome !== 'contradicted' && a.outcome !== 'no_effect' && a.outcome !== 'rejected')
              ) {
                return false
              }
              const trackedInst = a.attemptId ? ctx.epistemicLocalProbeGoalInstances.get(a.attemptId) : undefined
              if (trackedInst !== undefined)
                return trackedInst === goalInstanceId
              return a.targetObstacleId === goalId
            })
            .map(a => a.probeSignature.trim())
            .filter(Boolean),
        )
        return failedSigs.size >= 2
      })(),
    )
    return hasOpenDiagnosis
      || hasGoalBoundPendingEval
      || hasGoalScopedReflectionPressure
      || hasGoalScopedStall
      || hasExhaustedSandboxLocalProbes
      || currentObjLeaseStalled
      || currentObjLeadBlocked
  }

  const syncOpenImpasseIncident = (stepNo: number): {
    impasseOpen: boolean
    goalId: string
    goalInstanceId: string
    incidentId?: string
  } => {
    const { goalId, goalInstanceId } = getCurrentActiveGoalIdentity()
    const impasseOpen = hasOpenGoalBoundImpasse(goalId, goalInstanceId)
    if (!impasseOpen) {
      // `M13-1-R7 P1-NEW-02`: Closing an impasse immediately revokes any permit bound to that closed incident!
      ctx.openImpasseIncident = undefined
      ctx.activeImpassePermit = undefined
      return { impasseOpen: false, goalId, goalInstanceId }
    }
    if (
      !ctx.openImpasseIncident
      || ctx.openImpasseIncident.goalId !== goalId
      || ctx.openImpasseIncident.goalInstanceId !== goalInstanceId
      || ctx.openImpasseIncident.timelineEpoch !== ctx.reflectionState.timelineEpoch
    ) {
      const freshIncId = ctx.allocateOpaqueHandle(
        'incident',
        `impasse:${goalInstanceId}:e${ctx.reflectionState.timelineEpoch}:s${stepNo}`,
      )
      ctx.openImpasseIncident = {
        goalId,
        goalInstanceId,
        timelineEpoch: ctx.reflectionState.timelineEpoch,
        incidentId: freshIncId,
        openedAtStep: stepNo,
      }
      ctx.activeImpassePermit = undefined
    }
    return {
      impasseOpen: true,
      goalId,
      goalInstanceId,
      incidentId: ctx.openImpasseIncident.incidentId,
    }
  }

  ctx.resolveAuthoritativeOpenIncidentId = () => {
    const stepNo = getCurrentCampaignStep()
    if (resolvedEpistemicPolicy.mode === 'on_impasse')
      return syncOpenImpasseIncident(stepNo).incidentId
    return ctx.openImpasseIncident?.incidentId
  }

  ctx.syncOpenImpasseAtStepEnd = () => {
    if (!ctx.openImpasseIncident && !ctx.activeImpassePermit)
      return
    const { goalId, goalInstanceId } = getCurrentActiveGoalIdentity()
    const impasseOpen = hasOpenGoalBoundImpasse(goalId, goalInstanceId)
    if (
      !impasseOpen
      || (ctx.openImpasseIncident && (
        ctx.openImpasseIncident.goalId !== goalId
        || ctx.openImpasseIncident.goalInstanceId !== goalInstanceId
        || ctx.openImpasseIncident.timelineEpoch !== ctx.reflectionState.timelineEpoch
      ))
    ) {
      ctx.openImpasseIncident = undefined
      ctx.activeImpassePermit = undefined
    }
  }

  ctx.evaluateEpistemicExecutionGate = (capability, stepNo, rawInput) => {
    const capCheck = normalizeAuthorizedExternalCapability(capability, rawInput)
    if (!capCheck.ok)
      return { allowed: false, skippedReason: capCheck.skippedReason }
    const blankCircuitThreshold = resolvedEpistemicPolicy.blankCaptureCircuitThreshold
      ?? ctx.epistemicSupervisor?.sandbox.getBlankCaptureCircuitThreshold()
      ?? DEFAULT_EPISTEMIC_BLANK_CAPTURE_CIRCUIT_THRESHOLD
    const observedBlankStreak = Math.max(
      ctx.consecutiveBlankCaptureSteps,
      ctx.epistemicSupervisor?.sandbox.getConsecutiveBlankCaptureSteps() ?? 0,
    )
    if (
      Number.isSafeInteger(blankCircuitThreshold)
      && blankCircuitThreshold > 0
      && observedBlankStreak >= blankCircuitThreshold
    ) {
      return { allowed: false, skippedReason: 'capture_blank_circuit_open' }
    }
    if (
      resolvedEpistemicPolicy.maxRequestsPerCampaign !== undefined
      && ctx.campaignState.campaignBudget.externalRequestsSpent >= resolvedEpistemicPolicy.maxRequestsPerCampaign
    ) {
      return { allowed: false, skippedReason: 'budget_exhausted' }
    }
    if (resolvedEpistemicPolicy.escalationCooldownSteps !== undefined) {
      const { goalInstanceId } = getCurrentActiveGoalIdentity()
      const obstacleCooldownKey = `${ctx.currentSceneKey ?? 'unknown'}::${goalInstanceId}`
      const lastObstacleStep = ctx.epistemicCooldownByObstacleKey.get(obstacleCooldownKey)
      if (
        (ctx.lastExternalResearchStep !== undefined && (stepNo - ctx.lastExternalResearchStep) < resolvedEpistemicPolicy.escalationCooldownSteps)
        || (lastObstacleStep !== undefined && (stepNo - lastObstacleStep) < resolvedEpistemicPolicy.escalationCooldownSteps)
      ) {
        return { allowed: false, skippedReason: 'cooldown_active' }
      }
    }
    if (resolvedEpistemicPolicy.mode === 'on_impasse') {
      const synced = syncOpenImpasseIncident(stepNo)
      const openInc = ctx.openImpasseIncident
      const existingPermit = ctx.activeImpassePermit
      // `M13-1-R8 P1-NEW-02`: Retain permit expiry state directly on `openImpasseIncident` so 2nd/3rd/...
      // post-TTL retries on the SAME open incident remain denied (`missing_permit`) until genuine close+reopen!
      if (
        synced.impasseOpen
        && openInc
        && openInc.incidentId === synced.incidentId
        && openInc.permitIssued
        && openInc.permitExpiresAtStep !== undefined
        && stepNo > openInc.permitExpiresAtStep
      ) {
        ctx.activeImpassePermit = undefined
        return { allowed: false, skippedReason: 'missing_permit' }
      }
      if (
        synced.impasseOpen
        && synced.incidentId
        && existingPermit
        && existingPermit.incidentId === synced.incidentId
        && existingPermit.blockedGoalId === synced.goalId
        && existingPermit.blockedGoalInstanceId === synced.goalInstanceId
        && existingPermit.timelineEpoch === ctx.reflectionState.timelineEpoch
        && stepNo <= existingPermit.expiresAtStep
      ) {
        return { allowed: true }
      }
      if (existingPermit && stepNo > existingPermit.expiresAtStep) {
        ctx.activeImpassePermit = undefined
        if (synced.impasseOpen && existingPermit.incidentId === synced.incidentId)
          return { allowed: false, skippedReason: 'missing_permit' }
      }
      if (!synced.impasseOpen)
        return { allowed: false, skippedReason: 'missing_permit' }
    }
    return { allowed: true }
  }

  ctx.tryAcquireEpistemicDispatchPermit = (capability, stepNo, rawInput) => {
    const gate = ctx.evaluateEpistemicExecutionGate(capability, stepNo, rawInput)
    if (!gate.allowed)
      return gate
    const prevLastStep = ctx.lastExternalResearchStep
    const prevPermit = ctx.activeImpassePermit ? structuredClone(ctx.activeImpassePermit) : undefined
    const prevOpenInc = ctx.openImpasseIncident ? structuredClone(ctx.openImpasseIncident) : undefined
    ctx.campaignState.campaignBudget.externalRequestsSpent += 1
    ctx.lastExternalResearchStep = stepNo
    if (resolvedEpistemicPolicy.mode === 'on_impasse') {
      const synced = syncOpenImpasseIncident(stepNo)
      const permitTtl = Math.max(1, Math.trunc(resolvedEpistemicPolicy.permitTtlSteps ?? 6))
      const existingPermit = ctx.activeImpassePermit
      if (
        synced.impasseOpen
        && synced.incidentId
        && (
          !existingPermit
          || existingPermit.incidentId !== synced.incidentId
          || existingPermit.blockedGoalId !== synced.goalId
          || existingPermit.blockedGoalInstanceId !== synced.goalInstanceId
          || existingPermit.timelineEpoch !== ctx.reflectionState.timelineEpoch
        )
      ) {
        const expiresAtStep = stepNo + permitTtl
        ctx.activeImpassePermit = {
          blockedGoalId: synced.goalId,
          blockedGoalInstanceId: synced.goalInstanceId,
          incidentId: synced.incidentId,
          timelineEpoch: ctx.reflectionState.timelineEpoch,
          issuedAtStep: stepNo,
          expiresAtStep,
        }
        if (ctx.openImpasseIncident && ctx.openImpasseIncident.incidentId === synced.incidentId) {
          ctx.openImpasseIncident.permitIssued = true
          ctx.openImpasseIncident.permitExpiresAtStep = expiresAtStep
        }
      }
    }
    return {
      allowed: true,
      releaseIfSkipped: () => {
        ctx.campaignState.campaignBudget.externalRequestsSpent = Math.max(
          0,
          ctx.campaignState.campaignBudget.externalRequestsSpent - 1,
        )
        ctx.lastExternalResearchStep = prevLastStep
        ctx.activeImpassePermit = prevPermit
        ctx.openImpasseIncident = prevOpenInc
      },
    }
  }

  const certifyProvenanceForKnowledgeBinding = (
    prov: KnowledgeProvenance | undefined,
    binding: CertifiedKnowledgeBinding,
  ): KnowledgeProvenance | undefined => {
    if (!prov || prov.ancestorOverflow === true || prov.derivedFrom.length > 32)
      return prov
    if (prov.origin !== 'external_hypothesis' && prov.origin !== 'verified_external_learning')
      return prov
    const extIds = [...new Set([
      ...(prov.externalAncestorIds ?? []),
      ...prov.derivedFrom.filter(
        t => !isKnownLocalAncestorToken(t.trim(), ctx.registeredLocalProvenanceIds) || ctx.knownExternalHypothesisIds.has(t.trim()),
      ),
    ])]
    if (extIds.length === 0 || extIds.length > 32)
      return prov

    const contentBoundProofIds: string[] = []
    for (const extId of extIds) {
      if (!ctx.issuedKernelHypothesisHandles.has(extId) || ctx.unverifiedHypothesisIds.has(extId))
        return prov
      let matchedProof = Object.values(ctx.verificationProofs).find(
        p => p.hypothesisId === extId
          && !ctx.revokedProofIds.has(p.proofId)
          && p.certifiedKnowledge?.knowledgeKind === binding.knowledgeKind
          && p.certifiedKnowledge.stableKey === binding.stableKey
          && p.certifiedKnowledge.contentSemanticDigest === binding.contentSemanticDigest
          && (p.certifiedKnowledge.contentVersion ?? 1) === (binding.contentVersion ?? 1)
          && (
            prov.requiresFreshVerificationFromStep === undefined
            || (p.verifiedAtStep ?? -1) >= prov.requiresFreshVerificationFromStep
          ),
      )
      if (!matchedProof) {
        const staged = ctx.stagedExternalHypotheses.get(extId)
        const ev = staged?.verifiedExecutionEvidence
        // `M13-1-R8 P0-03 ①`: Strictly require that `(knowledgeKind, stableKey, contentVersion, contentSemanticDigest, writeSeq)`
        // was ALREADY frozen in `ev.frozenCertifiableArtifacts` at the moment execution verification succeeded!
        // Prevents post-verification knowledge (`K` written at step `t + 1`) from borrowing step `t` execution evidence!
        const matchesFrozenArtifact = Boolean(
          ev?.frozenCertifiableArtifacts?.some(
            art => art.knowledgeKind === binding.knowledgeKind
              && art.stableKey === binding.stableKey
              && art.contentVersion === (binding.contentVersion ?? 1)
              && art.contentSemanticDigest === binding.contentSemanticDigest
              && art.writeSeq === (prov.writeSeq ?? 0),
          ),
        )
        if (
          staged?.status === 'verified'
          && ev
          && matchesFrozenArtifact
          && ev.timelineEpoch === ctx.reflectionState.timelineEpoch
          && (
            prov.requiresFreshVerificationFromStep === undefined
            || ev.verifiedAtStep >= prov.requiresFreshVerificationFromStep
          )
        ) {
          const boundProofId = `proof:${ctx.timelineId}:${extId}:${binding.knowledgeKind}:${binding.stableKey}:v${binding.contentVersion ?? 1}:s${ev.verifiedAtStep}`
          const minted = ctx.proofAuthority.issueProof({
            proofId: boundProofId,
            domainId: effectivePersistentDomainId,
            hypothesisId: extId,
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
            certifiedKnowledge: structuredClone(binding),
            attributionAccepted: true,
          })
          if (minted) {
            ctx.sessionVerificationProofs[boundProofId] = minted
            ctx.verificationProofs[boundProofId] = minted
            if (!staged.certifiedProofId)
              staged.certifiedProofId = boundProofId
            matchedProof = minted
          }
        }
      }
      if (!matchedProof)
        return prov
      contentBoundProofIds.push(matchedProof.proofId)
    }

    const uniqueProofIds = [...new Set(contentBoundProofIds)]
    if (uniqueProofIds.length > 32)
      return prov
    const mergedReceipts = [...new Set([
      ...(prov.verificationReceiptIds ?? []),
      ...uniqueProofIds.map(pid => `proof:${pid}`),
    ])].slice(0, 256)
    const candidate: KnowledgeProvenance = {
      origin: 'verified_external_learning',
      derivedFrom: [...prov.derivedFrom],
      verificationProofIds: uniqueProofIds,
      externalAncestorIds: extIds,
      contentSemanticDigest: binding.contentSemanticDigest,
      contentVersion: binding.contentVersion ?? 1,
      ...(prov.writeSeq !== undefined ? { writeSeq: prov.writeSeq } : {}),
      ...(mergedReceipts.length > 0 ? { verificationReceiptIds: mergedReceipts } : {}),
      ...(prov.requiresFreshVerificationFromStep !== undefined
        ? { requiresFreshVerificationFromStep: prov.requiresFreshVerificationFromStep }
        : {}),
    }
    return isProvenanceEligibleForPersistence(candidate, {
      verificationProofs: ctx.verificationProofs,
      unverifiedHypothesisIds: ctx.unverifiedHypothesisIds,
      knownExternalHypothesisIds: ctx.knownExternalHypothesisIds,
      registeredLocalProvenanceIds: ctx.registeredLocalProvenanceIds,
      revokedProofIds: ctx.revokedProofIds,
      revokedTimelineEpochs: ctx.revokedTimelineEpochs,
      trustedDispatchReceiptRefs: ctx.trustedDispatchReceiptRefs,
      trustedEvidenceRefs: ctx.trustedObservationEvidenceRefs,
      trustedRequestIds: ctx.registeredRequestIds,
      kernelRequestRegistry: ctx.kernelRequestRegistry,
      resolvedGoalIds: ctx.resolvedObjectiveIds,
      requireTrustedVerificationSets: true,
      requireKernelIssuedProof: true,
      expectedDomainId: effectivePersistentDomainId,
      expectedTimelineId: ctx.timelineId,
      expectedKnowledgeBinding: binding,
      runPolicy: ctx.runPolicy,
    })
      ? candidate
      : prov
  }

  ctx.certifyEligibleSessionExternalKnowledge = () => {
    for (const [fk, fv] of Object.entries(ctx.memoryLedger.facts)) {
      const digest = computeCanonicalFactSemanticDigest(fv.scope, fv.fact)
      const upgraded = certifyProvenanceForKnowledgeBinding(fv.provenance, {
        knowledgeKind: 'fact',
        stableKey: fk.trim(),
        contentSemanticDigest: digest,
        contentVersion: fv.provenance?.contentVersion ?? 1,
      })
      if (upgraded && upgraded !== fv.provenance)
        ctx.memoryLedger.facts[fk] = { ...fv, provenance: upgraded }
    }
    for (const [rk, rv] of Object.entries(ctx.memoryLedger.rules)) {
      const digest = computeCanonicalRuleSemanticDigest(rv.title, rv.summary)
      const upgraded = certifyProvenanceForKnowledgeBinding(rv.provenance, {
        knowledgeKind: 'rule',
        stableKey: rk.trim(),
        contentSemanticDigest: digest,
        contentVersion: rv.provenance?.contentVersion ?? 1,
      })
      if (upgraded && upgraded !== rv.provenance)
        ctx.memoryLedger.rules[rk] = { ...rv, provenance: upgraded }
    }
    for (const [mk, mv] of Object.entries(ctx.memoryLedger.macros)) {
      const digest = computeCanonicalMacroSemanticDigest(mv.name, mv.description, mv.steps)
      const upgraded = certifyProvenanceForKnowledgeBinding(mv.provenance, {
        knowledgeKind: 'macro',
        stableKey: mk.trim(),
        contentSemanticDigest: digest,
        contentVersion: mv.provenance?.contentVersion ?? 1,
      })
      if (upgraded && upgraded !== mv.provenance)
        ctx.memoryLedger.macros[mk] = { ...mv, provenance: upgraded }
    }
    for (const [sk, sv] of Object.entries(ctx.skillRegistry.skills)) {
      const digest = computeCanonicalSkillSemanticDigest(sv.spec)
      const upgraded = certifyProvenanceForKnowledgeBinding(sv.spec.provenance, {
        knowledgeKind: 'skill',
        stableKey: sk.trim(),
        contentSemanticDigest: digest,
        contentVersion: sv.spec.provenance?.contentVersion ?? 1,
      })
      if (upgraded && upgraded !== sv.spec.provenance)
        ctx.skillRegistry.skills[sk] = { ...sv, spec: { ...sv.spec, provenance: upgraded } }
    }
    ctx.persistentRuleCandidates = ctx.persistentRuleCandidates.map((cand) => {
      const digest = computeCanonicalRuleSemanticDigest(cand.title ?? cand.ruleId, cand.summary)
      const upgraded = certifyProvenanceForKnowledgeBinding(cand.provenance, {
        knowledgeKind: 'rule',
        stableKey: cand.ruleId.trim(),
        contentSemanticDigest: digest,
        contentVersion: cand.provenance?.contentVersion ?? 1,
      })
      return upgraded && upgraded !== cand.provenance ? { ...cand, provenance: upgraded } : cand
    })
  }

  const normalizeExternalRefToken = (raw: string): string =>
    raw.trim().replace(/^(?:epistemic:|external_hypothesis:|unverified:|quarantined:)/i, '').trim()

  const memoryAdapters = createGenericMemoryToolAdapters({
    getState: () => ctx.memoryLedger,
    getReadableState: () => getReadableLedgerForSupervisor({
      state: ctx.reflectionState,
      ledger: ctx.memoryLedger,
      stepIndex: getCurrentCampaignStep(),
    }),
    setState: (next) => {
      ctx.memoryLedger = next
      ctx.certifyEligibleSessionExternalKnowledge?.()
      ctx.timelineMemory = syncTimelineMemoryFromSession(ctx.timelineMemory, {
        entityTable: ctx.entityTable,
        memoryLedger: ctx.memoryLedger,
      })
    },
    getSanitizeContext: () => ctx.activeSanitizeContext,
    getCurrentStepIndex: () => getCurrentCampaignStep(),
    resolveKernelWriteProvenance: ({ kind, stepIndex, sourceRef, semanticChanged }) => {
      const cStep = stepIndex
      const localStepTag = kind === 'fact'
        ? `tool:memory.write:step-${cStep}`
        : (kind === 'macro' ? `tool:memory.register_macro:step-${cStep}` : `tool:memory.record_rule:step-${cStep}`)
      ctx.registeredLocalProvenanceIds.add(localStepTag)
      ctx.registeredLocalProvenanceIds.add(`step:${cStep}`)

      // `M13-1-R5/R6 P0-02 D`, `P0-03`, & `P1-09`:
      // 1. Validate local `sourceRef` strictly against `ctx.registeredLocalProvenanceIds` (NEVER regex format alone);
      // 2. Raw external aliases NEVER resolve to historical verified opaque handles (`issuedKernelHypothesisHandles` only);
      // 3. When `semanticChanged === true`, NEVER pre-attach old `verificationProofIds`!
      const resolveActiveOpaqueHypothesisRef = (rawToken: string): string => {
        const clean = normalizeExternalRefToken(rawToken)
        if (!clean)
          return ''
        if (ctx.issuedKernelHypothesisHandles.has(clean))
          return clean
        const latestUnverified = ctx.opaqueHandleByExternalKey.get(`hypothesis_latest_unverified:${clean}`)
        if (latestUnverified && ctx.unverifiedHypothesisIds.has(latestUnverified))
          return latestUnverified
        // Raw external alias NOT matching any currently unverified handle stays quarantined as its own unverified alias
        // so it can NEVER piggyback on an already-verified historical handle's proof!
        return `unverified_alias:${clean}`
      }

      const extAncestorSet = new Set<string>()
      for (const hid of ctx.activeExternalHypothesisIds) {
        const mapped = resolveActiveOpaqueHypothesisRef(hid)
        if (mapped) {
          extAncestorSet.add(mapped)
          ctx.knownExternalHypothesisIds.add(mapped)
        }
      }
      const trimmedSourceRef = sourceRef?.trim()
      const isVerifiedLocalSourceRef = Boolean(
        trimmedSourceRef && isKnownLocalAncestorToken(trimmedSourceRef, ctx.registeredLocalProvenanceIds),
      )
      if (trimmedSourceRef && !isVerifiedLocalSourceRef) {
        const cleanRef = resolveActiveOpaqueHypothesisRef(trimmedSourceRef)
        if (cleanRef) {
          extAncestorSet.add(cleanRef)
          ctx.knownExternalHypothesisIds.add(cleanRef)
          const hasValidProofForRef = !semanticChanged
            && ctx.issuedKernelHypothesisHandles.has(cleanRef)
            && Object.values(ctx.verificationProofs).some(
              p => p.hypothesisId === cleanRef && isValidKnowledgeVerificationProof(p, {
                revokedProofIds: ctx.revokedProofIds,
                revokedTimelineEpochs: ctx.revokedTimelineEpochs,
                expectedDomainId: effectivePersistentDomainId,
                expectedTimelineId: ctx.timelineId,
                runPolicy,
              }),
            )
          if (!hasValidProofForRef)
            ctx.unverifiedHypothesisIds.add(cleanRef)
        }
      }

      const writeSeq = ++ctx.knowledgeWriteSeq
      if (extAncestorSet.size > 0) {
        const rawExtAncestors = [...extAncestorSet]
        const overflowed = rawExtAncestors.length > 31
        const extAncestors = rawExtAncestors.slice(0, 31)
        // `M13-1-R7/R8 P0-03`: Always enter ledger/skills as `external_hypothesis` with `verificationProofIds: []`
        // and monotonic `writeSeq`; only items already frozen in `verifiedExecutionEvidence.frozenCertifiableArtifacts`
        // at verification time can receive a content-bound proof!
        return {
          origin: 'external_hypothesis',
          derivedFrom: [...extAncestors, localStepTag].slice(0, 32),
          verificationProofIds: [],
          externalAncestorIds: extAncestors,
          writeSeq,
          ...(overflowed ? { ancestorOverflow: true } : {}),
          ...(semanticChanged ? { requiresFreshVerificationFromStep: Math.max(1, cStep) } : {}),
        }
      }

      const localDerived = [
        ...(trimmedSourceRef && isVerifiedLocalSourceRef ? [trimmedSourceRef] : []),
        localStepTag,
      ]
      return {
        origin: kind === 'fact' || kind === 'macro' ? 'game_observation' : 'local_inference',
        derivedFrom: [...new Set(localDerived)],
        verificationProofIds: [],
        writeSeq,
      }
    },
    customFactWriteHandler: effectiveReflectionMode !== 'off'
      ? (factInput) => {
          const gated = applyBeliefWriteThroughSupervisor({
            state: ctx.reflectionState,
            ledger: ctx.memoryLedger,
            stepIndex: factInput.stepIndex,
            factInput,
          })
          return {
            accepted: gated.accepted,
            nextState: gated.ledger,
            effectiveKey: gated.effectiveKey,
            blockedReason: gated.blockedReason,
          }
        }
      : undefined,
    customRuleWriteHandler: effectiveReflectionMode !== 'off'
      ? (ruleInput) => {
          const gated = applyRuleWriteThroughSupervisor({
            state: ctx.reflectionState,
            ledger: ctx.memoryLedger,
            stepIndex: ruleInput.stepIndex,
            ruleInput,
          })
          return {
            accepted: gated.accepted,
            nextState: gated.ledger,
            blockedReason: gated.blockedReason,
          }
        }
      : undefined,
    onEntityNote: (note, noteStep) => {
      ctx.entityTable = ingestMemoryNoteIntoEntityTable(ctx.entityTable, note, noteStep)
      if (isPromptModeV31OrNewer(tuning.promptMode)) {
        const effectFpByLead: Record<string, string> = Object.fromEntries(ctx.leadObservedEffectByLeadId.entries())
        for (const tomb of ctx.campaignState.tombstones) {
          if (tomb.subjectFingerprint && !effectFpByLead[tomb.subjectFingerprint])
            effectFpByLead[tomb.subjectFingerprint] = tomb.effectFingerprint
        }
        const woke = wakeupBlockedLeadsFromEntities(
          ctx.timelineMemory.leadLedger,
          ctx.entityTable,
          noteStep,
          {
            tombstones: ctx.campaignState.tombstones,
            entityTable: ctx.entityTable,
            currentSceneKey: ctx.currentSceneKey,
            effectFingerprintByLeadId: effectFpByLead,
          },
        )
        if (woke.awakenedLeadIds.length > 0) {
          ctx.timelineMemory = {
            ...ctx.timelineMemory,
            leadLedger: woke.leadLedger,
          }
        }
      }
      ctx.timelineMemory = syncTimelineMemoryFromSession(ctx.timelineMemory, {
        entityTable: ctx.entityTable,
        memoryLedger: ctx.memoryLedger,
      })
    },
    onRegisterSkill: (rawPayload, savedMacro, rawWriteProvenance, macroStepIndex) => {
      if (!isPromptModeV3OrNewer(tuning.promptMode))
        return
      const skillStepNo = macroStepIndex ?? getCurrentCampaignStep()
      // `M13-1-R6 P0-03`: Pass raw write provenance (NEVER `savedMacro.provenance` which retained historical macro proofs!)
      // AND forward all 4 skill behavioral parameters (`interruptOn`, `interruptPredicate`, `autoTrigger`, `maxMicroSteps`).
      if (rawPayload.precondition && rawPayload.termination) {
        try {
          const parsedSpec = parseValibot(SkillSpecSchema, {
            skillId: savedMacro.macroId,
            name: savedMacro.name,
            description: savedMacro.description,
            precondition: rawPayload.precondition,
            steps: savedMacro.steps,
            termination: rawPayload.termination,
            ...(Array.isArray(rawPayload.interruptOn) ? { interruptOn: rawPayload.interruptOn } : {}),
            ...(rawPayload.interruptPredicate ? { interruptPredicate: rawPayload.interruptPredicate } : {}),
            ...(typeof rawPayload.autoTrigger === 'boolean' ? { autoTrigger: rawPayload.autoTrigger } : {}),
            ...(typeof rawPayload.maxMicroSteps === 'number' && Number.isFinite(rawPayload.maxMicroSteps)
              ? { maxMicroSteps: Math.trunc(rawPayload.maxMicroSteps) }
              : {}),
            ...(rawWriteProvenance ? { provenance: rawWriteProvenance } : {}),
          })
          ctx.skillRegistry = upsertSkillSpec(ctx.skillRegistry, parsedSpec, skillStepNo)
          ctx.certifyEligibleSessionExternalKnowledge?.()
          return
        }
        catch {
          // Fall back to safe macro-derived skill wrapper
        }
      }
      const fallbackSkill = convertLearnedMacroToSkill({
        ...savedMacro,
        provenance: rawWriteProvenance,
      })
      ctx.skillRegistry = upsertSkillSpec(
        ctx.skillRegistry,
        fallbackSkill,
        skillStepNo,
      )
      ctx.certifyEligibleSessionExternalKnowledge?.()
    },
  })
  const surfaceAdapters = createAtomicSurfaceToolAdapters({
    driver: params.driver,
    safetyPolicy: params.profile.safetyPolicy,
    getMacro: macroId => ctx.memoryLedger.macros[macroId],
    getSkill: skillId => (isPromptModeV3OrNewer(tuning.promptMode) ? ctx.skillRegistry.skills[skillId] : undefined),
    onSkillOutcome: (skillId, res) => {
      // `M13-1-R3 P1-10A`: Buffer closed-loop skill execution outcomes until Stage 6 formal
      // `classifyCampaignTerminalTransition` completes so a skill executed on a wipeout / Bad-End
      // step NEVER receives `stats.successes += 1` before terminal failure classification!
      ctx.pendingSkillOutcomes.push({ skillId, res })
    },
    onMicroStepObservation: async (microObs) => {
      const stepNo = getCurrentCampaignStep()
      // `M13-1-R4 P0-04B`: Capture transient defeat/loss signals occurring on intermediate skill/macro micro-steps
      // BEFORE a subsequent micro-step or `post-observe` transitions to a clean respawn screen!
      const microEval = ctx.customEvaluator
        ? ctx.customEvaluator(microObs)
        : evaluateOfflineGameState(microObs, params.profile.evaluator)
      const prevMicro = ctx.lastMicroStepObservation ?? ctx.latestPerceivedObservation ?? microObs
      const prevMicroAmbiguous = prevMicro === ctx.latestPerceivedObservation
        ? ctx.currentPlaceResult?.status === 'ambiguous'
        : undefined
      const prevMicroSpatial = resolveCanonicalSpatialLocationIdentity({
        observation: prevMicro,
        placeMemory: ctx.placeMemory,
        knownPlaceAmbiguous: prevMicroAmbiguous,
        tuning: ctx.tuning,
      })
      const afterMicroSpatial = resolveCanonicalSpatialLocationIdentity({
        observation: microObs,
        placeMemory: ctx.placeMemory,
        tuning: ctx.tuning,
      })
      // `M13-Int-FINAL P0-02`: Immediately ingest live micro-step world semantic entity/resource probes
      // so `checkMicroStepInterrupt` inspects fresh live values instead of stale pre-macro cache!
      ingestObservedSemanticProbesIntoWorldState(
        ctx,
        microObs,
        microObs.layerV2?.sceneKey ?? ctx.currentSceneKey,
        stepNo,
        'after',
        afterMicroSpatial,
      )
      const microRealRelocation = Boolean(
        prevMicroSpatial && afterMicroSpatial && prevMicroSpatial !== afterMicroSpatial,
      )
      const microVerifiedSafeAnchor = Boolean(
        afterMicroSpatial
        && (
          ctx.campaignState.knownSafeAnchorKeys.includes(afterMicroSpatial)
          || hasVerifiedSafeAnchorEvidence(microObs, ctx.entityTable, afterMicroSpatial)
        ),
      )
      const microLiveControls = surfaceRetainsLiveGameplayControls(microObs)
      const microDefeatDetected = Boolean(
        ctx.campaignEnabled
        && microRealRelocation
        && microVerifiedSafeAnchor
        && microLiveControls
        && ctx.campaignDefeatRespawnDetector?.({
          beforeObservation: prevMicro,
          afterObservation: microObs,
          beforeSceneKey: prevMicroSpatial,
          afterSceneKey: afterMicroSpatial,
          evalAfter: microEval,
          campaignState: ctx.campaignState,
        }),
      )
      const microUnknownTerminal = Boolean(microEval.isTerminal && microEval.terminalOutcome === undefined)
      ctx.lastMicroStepObservation = microObs
      if (microEval.terminalOutcome === 'loss' || microDefeatDetected || microUnknownTerminal) {
        ctx.pendingMicroStepFailure = {
          lossDetected: Boolean(ctx.pendingMicroStepFailure?.lossDetected || microEval.terminalOutcome === 'loss'),
          defeatRespawnDetected: Boolean(ctx.pendingMicroStepFailure?.defeatRespawnDetected || microDefeatDetected),
          unknownTerminalDetected: Boolean(ctx.pendingMicroStepFailure?.unknownTerminalDetected || microUnknownTerminal),
          microObservation: microObs,
          microSceneKey: microObs.layerV2?.sceneKey,
          microSpatialKey: afterMicroSpatial,
        }
      }

      const microOriginRole = ctx.currentStepLockedMaintenance ? ('maintenance' as const) : undefined
      let lines = extractObservationNarrativeLines(microObs, {
        stepIndex: stepNo,
        sceneKey: ctx.currentSceneKey,
        source: 'micro_step',
      }).map(l => (microOriginRole ? { ...l, originGoalRole: microOriginRole } : l))
      if (lines.length === 0 && params.driver.readVisibleText && (microObs.surfaceMode === 'pixel' || microObs.hasCanvas)) {
        try {
          const ocrRes = await params.driver.readVisibleText(
            microObs.surfaceMode === 'pixel' ? { region: [0, 0.65, 1, 1] } : undefined,
          )
          lines = ocrRes.lines
            .filter(l => (l.score === undefined || l.score >= 0.72) && l.text.trim().length >= 2)
            .map(l => ({
              stepIndex: stepNo,
              sceneKey: ctx.currentSceneKey,
              text: l.text.trim(),
              source: 'micro_step' as const,
              ...(microOriginRole ? { originGoalRole: microOriginRole } : {}),
            }))
        }
        catch {
          // Ignore optional micro-step OCR errors
        }
      }
      if (lines.length > 0)
        ctx.timelineMemory = appendNarrativeLinesToTimeline(ctx.timelineMemory, lines).timeline
    },
    checkMicroStepInterrupt: async (microObs) => {
      // `M13-Int-FINAL P0-02`: Latched micro-step terminal loss, defeat respawn, or unknown terminal
      // MUST immediately abort remaining macro/skill micro-steps!
      if (
        ctx.pendingMicroStepFailure
        && (
          ctx.pendingMicroStepFailure.lossDetected
          || ctx.pendingMicroStepFailure.defeatRespawnDetected
          || ctx.pendingMicroStepFailure.unknownTerminalDetected
        )
      ) {
        return {
          interrupt: true,
          reason: 'Micro-step terminal loss, defeat respawn, or unknown terminal detected.',
          effectTag: 'macro_stopped_homeostatic_survival',
        }
      }
      if (!ctx.logisticsEnabled)
        return undefined
      const stepNo = getCurrentCampaignStep()
      const microSpatial = resolveCanonicalSpatialLocationIdentity({
        observation: microObs,
        placeMemory: ctx.placeMemory,
        tuning: ctx.tuning,
      })
      const activeSub = getActiveSubgoal(ctx.objectiveTree)
      const currentlyRunningSurvivalOrLogistics = Boolean(
        ctx.campaignState.activeLayer === 'emergency_survival'
        || ctx.campaignState.activeLayer === 'locked_logistics'
        || activeSub?.objectiveId.startsWith('logistics-homeostatic-')
        || activeSub?.objectiveId.startsWith('survival-'),
      )
      const checkRes = evaluateMicroStepHomeostaticInterrupt({
        logisticsState: ctx.logisticsState,
        previousDecision: ctx.lastLogisticsDecision,
        observation: microObs,
        entityTable: ctx.entityTable,
        campaignState: ctx.campaignState,
        currentNode: microSpatial ?? ctx.currentSceneKey,
        stepIndex: stepNo,
        currentlyExecutingSurvivalOrLogistics: currentlyRunningSurvivalOrLogistics,
        observer: ctx.logisticsResourceObserver,
      })
      ctx.logisticsState = checkRes.logisticsState
      ctx.lastLogisticsDecision = checkRes.decision
      for (const chId of Object.keys(ctx.logisticsState.channels))
        ctx.observedLogisticsChannelIds.add(chId)
      if (checkRes.interrupt) {
        return {
          interrupt: true,
          reason: checkRes.reason,
          effectTag: checkRes.effectTag,
        }
      }
      return undefined
    },
    getPlaceMemory: () => ctx.placeMemory,
    getStateGraph: () => ctx.stateGraph,
    getEntityTable: () => ctx.entityTable,
    getCurrentSceneKey: () => ctx.currentSceneKey,
    getLatestObservation: () => ctx.latestPerceivedObservation,
    runPolicy,
    isRecoveryRestoreAllowed: () => Boolean(
      ctx.pendingCampaignRecoveryFailureEvidence
      || ctx.consecutiveNoChange > 0
      || (isPromptModeV32OrNewer(tuning.promptMode) && ctx.canonicalProgress.consecutiveNonProgressSteps >= 3)
      || (ctx.activeDiagnosis && (ctx.activeDiagnosis.status === 'open' || ctx.activeDiagnosis.status === 'checking')),
    ),
    onCheckpointSaved: (rec) => {
      const existingIdx = ctx.checkpoints.findIndex(c => c.slotId === rec.slotId)
      if (existingIdx >= 0)
        ctx.checkpoints[existingIdx] = rec
      else
        ctx.checkpoints.push(rec)
      ctx.checkpointsSaved += 1
      const savedSceneForFp = rec.sceneKey ?? ctx.currentSceneKey ?? 'unknown'
      const savedSurfaceForFp = ctx.latestPerceivedObservation?.surfaceHash ?? 'no-hash'
      const savedStepNow = getCurrentCampaignStep()
      if (ctx.logisticsEnabled) {
        ctx.logisticsState = captureLogisticsCheckpoint(ctx.logisticsState, {
          checkpointId: rec.slotId,
          stepIndex: savedStepNow,
        })
      }
      const snap = createTimelineCheckpointSnapshot({
        slotId: rec.slotId,
        label: rec.label,
        savedAtStep: savedStepNow,
        savedSceneKey: rec.sceneKey,
        timelineMemory: ctx.timelineMemory,
        entityTable: ctx.entityTable,
        memoryLedger: ctx.memoryLedger,
        objectiveTree: ctx.objectiveTree,
        narrativeLog: ctx.narrativeLog,
        canonicalProgress: ctx.canonicalProgress,
        placeMemory: ctx.placeMemory,
        currentPlaceResult: ctx.currentPlaceResult,
        stateGraph: ctx.stateGraph,
        curatorState: ctx.curatorState,
        prevCuratorSceneKey: ctx.prevCuratorSceneKey,
        prevCuratorHadDialog: ctx.prevCuratorHadDialog,
        proactiveCheckedScenes: ctx.proactiveCheckedScenes,
        lastDialogCloseCheckedNarrativeLen: ctx.lastDialogCloseCheckedNarrativeLen,
        lastSpatialMilestoneCheckedNarrativeLen: ctx.lastSpatialMilestoneCheckedNarrativeLen,
        consecutiveNoChange: ctx.consecutiveNoChange,
        consecutiveStableFrames: ctx.consecutiveStableFrames,
        activeDiagnosis: ctx.activeDiagnosis,
        diagnosticHistory: ctx.diagnosticHistory,
        reflectionHeartbeatSnapshot: captureReflectionWorldlineHeartbeatSnapshot(ctx.reflectionState),
        campaignSnapshot: {
          timelineEpoch: ctx.campaignState.timelineEpoch,
          observationFingerprint: `${savedSceneForFp}|${savedSurfaceForFp}`,
          activeGoalId: ctx.campaignState.activeGoalId,
          activeLayer: ctx.campaignState.activeLayer,
          goals: structuredClone(ctx.campaignState.goals),
          activeObjectiveBudgets: structuredClone(ctx.campaignState.activeObjectiveBudgets),
          progressLeases: structuredClone(ctx.campaignState.progressLeases),
          leaseLedgerByScopeKey: structuredClone(ctx.campaignState.leaseLedgerByScopeKey),
          tombstones: structuredClone(ctx.campaignState.tombstones),
          bookmarks: structuredClone(ctx.campaignState.bookmarks),
          resources: structuredClone(ctx.campaignState.resources),
          knownSafeAnchorKeys: [...ctx.campaignState.knownSafeAnchorKeys],
          worldlineProgressSnapshot: snapshotWorldlineProgress(ctx.campaignState.ratchet),
          verifiedProofIdsAtSave: Object.keys(ctx.verificationProofs),
          trustedDispatchReceiptRefsAtSave: [...ctx.trustedDispatchReceiptRefs],
          trustedObservationEvidenceRefsAtSave: [...ctx.trustedObservationEvidenceRefs],
          trustedRequestIdsAtSave: [...ctx.registeredRequestIds],
          kernelRequestRegistryAtSave: [...ctx.kernelRequestRegistry.values()].map(r => structuredClone(r)),
          resolvedObjectiveIdsAtSave: [...ctx.resolvedObjectiveIds],
          verifiedPreemptorGoalIdsAtSave: [...ctx.verifiedPreemptorGoalIds],
          verifiedPreemptorInstanceIdsAtSave: [...ctx.verifiedPreemptorInstanceIds],
          registeredLocalProvenanceIdsAtSave: [...ctx.registeredLocalProvenanceIds],
          activeExternalHypothesisIdsAtSave: [...ctx.activeExternalHypothesisIds],
          stagedExternalHypothesesAtSave: [...ctx.stagedExternalHypotheses.values()].map(s => structuredClone(s)),
          savedMutationSeq: ctx.worldlineMutationSeq,
          pendingClearCandidate: ctx.campaignState.pendingClearCandidate,
          ...(ctx.logisticsEnabled ? { logisticsCheckpointId: rec.slotId } : {}),
          epistemicSavedStep: savedStepNow,
        },
      })
      ctx.timelineMemory = structuredClone(snap.timelineMemory)
      ctx.timelineSnapshotsBySlotId.set(rec.slotId, snap)
    },
    onCheckpointRestored: async ({ slotId, observation: restoredRawObs, reason }) => {
      const fromScene = ctx.currentSceneKey
      const stepNo = getCurrentCampaignStep()
      const abandonedLastAction = ctx.memoryLedger.recentActions.at(-1)?.label ?? ctx.lastCommittedActionSummary
      const abandonedTimeline = syncTimelineMemoryFromSession(ctx.timelineMemory, {
        entityTable: ctx.entityTable,
        memoryLedger: ctx.memoryLedger,
      })
      ctx.restoresUsed += 1
      ctx.assistedByRestore = true

      // Layer A (`I9` + `G1-B` + `A18..A21`): Atomically roll back full worldline state FIRST
      // (including canonicalProgress, placeMemory, stateGraph, curatorState, narrative cursors)
      const savedTimelineSnap = ctx.timelineSnapshotsBySlotId.get(slotId)
      if (savedTimelineSnap) {
        const rolledBack = restoreTimelineFromSnapshot({
          snapshot: savedTimelineSnap,
          currentMemoryLedger: ctx.memoryLedger,
        })
        ctx.timelineMemory = rolledBack.timelineMemory
        ctx.entityTable = rolledBack.entityTable
        ctx.objectiveTree = ensureHydratedObjectiveTreeInstances(rolledBack.objectiveTree, stepNo)
        ctx.memoryLedger = rolledBack.memoryLedger
        ctx.narrativeLog = rolledBack.narrativeLog
        if (savedTimelineSnap.canonicalProgress)
          ctx.canonicalProgress = structuredClone(savedTimelineSnap.canonicalProgress)
        if (savedTimelineSnap.placeMemory)
          ctx.placeMemory = structuredClone(savedTimelineSnap.placeMemory)
        ctx.currentPlaceResult = savedTimelineSnap.currentPlaceResult
          ? structuredClone(savedTimelineSnap.currentPlaceResult)
          : undefined
        if (savedTimelineSnap.stateGraph)
          ctx.stateGraph = structuredClone(savedTimelineSnap.stateGraph)
        if (savedTimelineSnap.curatorState)
          ctx.curatorState = structuredClone(savedTimelineSnap.curatorState)
        ctx.prevCuratorSceneKey = savedTimelineSnap.prevCuratorSceneKey
        ctx.prevStage2SpatialKey = savedTimelineSnap.prevCuratorSceneKey
        ctx.prevCuratorHadDialog = savedTimelineSnap.prevCuratorHadDialog
        ctx.proactiveCheckedScenes = new Set(savedTimelineSnap.proactiveCheckedScenes ?? [])
        ctx.lastDialogCloseCheckedNarrativeLen = savedTimelineSnap.lastDialogCloseCheckedNarrativeLen ?? 0
        ctx.lastSpatialMilestoneCheckedNarrativeLen = savedTimelineSnap.lastSpatialMilestoneCheckedNarrativeLen ?? 0
        ctx.consecutiveNoChange = savedTimelineSnap.consecutiveNoChange ?? 0
        ctx.consecutiveStableFrames = savedTimelineSnap.consecutiveStableFrames ?? 0
        ctx.activeDiagnosis = savedTimelineSnap.activeDiagnosis
          ? structuredClone(savedTimelineSnap.activeDiagnosis)
          : undefined
        ctx.diagnosticHistory = savedTimelineSnap.diagnosticHistory
          ? structuredClone(savedTimelineSnap.diagnosticHistory)
          : []
      }
      ctx.lastCommittedActionSummary = undefined
      ctx.pendingUnexpectedEffects = []
      ctx.pendingSkillOutcomes = []
      ctx.pendingMicroStepFailure = undefined
      ctx.lastMicroStepObservation = undefined
      ctx.perceptionCache = createPerceptionSessionCache()
      ctx.lastCertifiedBeatCount = ctx.timelineMemory.episodicBeats.length
      onReflectionWorldlineRestored(ctx.reflectionState, savedTimelineSnap?.reflectionHeartbeatSnapshot)

      if (restoredRawObs.frameMetrics) {
        const recordedRestored = recordVisualPlace(ctx.placeMemory, restoredRawObs.frameMetrics, stepNo, undefined, {
          matchThreshold: tuning.perception.placeMatchThreshold,
          ambiguityMargin: tuning.perception.placeAmbiguityMargin,
          darkFrameLuminance: tuning.perception.darkFrameLuminance,
          maxAnchors: tuning.perception.maxVisualPlaceAnchors,
          maxLandmarks: tuning.perception.maxVisualPlaceLandmarks,
        })
        ctx.placeMemory = recordedRestored.memory
        ctx.currentPlaceResult = recordedRestored.result
        ctx.lastPlaceRecordedObsId = restoredRawObs.observationId
      }

      let perceivedObs = restoredRawObs
      if (isPromptModeV3OrNewer(tuning.promptMode)) {
        const perceivedV2 = await runPerceptionPipeline({
          observation: restoredRawObs,
          previousObservation: undefined,
          driver: params.driver,
          tuning,
          cache: ctx.perceptionCache,
          placeId: ctx.currentPlaceResult?.placeId,
        })
        perceivedObs = perceivedV2.observation
      }
      ctx.prevPerceivedObservation = perceivedObs
      ctx.latestPerceivedObservation = perceivedObs
      const matchedRec = ctx.checkpoints.find(c => c.slotId === slotId)
      const restoredToScene = matchedRec?.sceneKey ?? perceivedObs.layerV2?.sceneKey ?? savedTimelineSnap?.savedSceneKey ?? ctx.currentSceneKey
      ctx.currentSceneKey = restoredToScene

      // `M13-1-R2 P0-02` & `P1-06`: Atomically roll back worldline campaign progress, worldline tombstones,
      // and post-checkpoint worldline `KnowledgeVerificationProof`s while preserving `historicalProgress`,
      // Layer B `metaBranchMemory`, and monotonic `campaignBudget`!
      const abandonedEpoch = ctx.campaignState.timelineEpoch
      const savedCampaign = savedTimelineSnap?.campaignSnapshot
      const nextRatchet = savedCampaign
        ? rollbackWorldlineProgress(ctx.campaignState.ratchet, savedCampaign.worldlineProgressSnapshot)
        : {
            ...ctx.campaignState.ratchet,
            timelineEpoch: Math.max(abandonedEpoch + 1, ctx.reflectionState.timelineEpoch),
            worldlineProgress: {},
          }
      // `M13-Int-FINAL P0-03`: Single authoritative monotonic `timelineEpoch` independent of `reflectionMode`!
      // Synchronize Campaign, Ratchet, Reflection (even when `mode === 'off'`), Logistics, and Epistemic atomically.
      const nextTimelineEpoch = Math.max(abandonedEpoch + 1, nextRatchet.timelineEpoch, ctx.reflectionState.timelineEpoch)
      nextRatchet.timelineEpoch = nextTimelineEpoch
      ctx.reflectionState.timelineEpoch = nextTimelineEpoch

      // `M13-Int` Atomic 3-Subsystem Cross-Worldline Restore:
      // Subsystem 2 (`HomeostaticLogisticsPlanner`): reconcile channel bounds, anchor usage, and timeline epoch
      // Subsystem 3 (`EpistemicSupervisor`): immediately abort in-flight HTTP AbortControllers, revoke in-flight
      // execution tokens & unconsumed permits, roll back post-checkpoint worldline hypotheses/proofs, while keeping
      // Layer B falsified hypotheses and strictly monotonic campaign request/cost budgets!
      for (const controller of ctx.activeEpistemicAbortControllers.values()) {
        try {
          controller.abort(new Error('checkpoint_restored'))
        }
        catch {
          // Ignore already-aborted controllers
        }
      }
      ctx.activeEpistemicAbortControllers.clear()
      ctx.epistemicBeforeObsId = undefined
      ctx.consecutiveBlankCaptureSteps = 0
      ctx.lastBlankCaptureStep = undefined
      if (ctx.logisticsEnabled) {
        ctx.logisticsState = reconcileLogisticsTimelineEpoch(ctx.logisticsState, {
          timelineEpoch: nextTimelineEpoch,
          restoredStep: savedTimelineSnap?.savedAtStep ?? 0,
          checkpointId: savedCampaign?.logisticsCheckpointId ?? slotId,
        })
        ctx.lastLogisticsDecision = undefined
        ctx.logisticsStateBeforeCommit = undefined
      }
      if (ctx.epistemicSupervisor) {
        ctx.epistemicSupervisor.sandbox.onCheckpointRestore(
          nextTimelineEpoch,
          ctx.timelineId,
          savedCampaign?.epistemicSavedStep ?? savedTimelineSnap?.savedAtStep ?? 0,
        )
        const restoreStepCutoff = savedCampaign?.epistemicSavedStep ?? savedTimelineSnap?.savedAtStep ?? 0
        const nextObsMap: Record<string, TrustedObservedEvidenceRecord> = {}
        for (const [obsKey, obsRec] of Object.entries(ctx.epistemicStepObservedRecords)) {
          if (obsRec.stepIndex <= restoreStepCutoff && obsRec.timelineEpoch <= (savedCampaign?.timelineEpoch ?? nextTimelineEpoch))
            nextObsMap[obsKey] = obsRec
        }
        ctx.epistemicStepObservedRecords = nextObsMap
      }

      const proofIdsAtCheckpoint = new Set(savedCampaign?.verifiedProofIdsAtSave ?? [])
      const savedStepBoundary = savedTimelineSnap?.savedAtStep ?? 0
      const savedEpochBoundary = savedCampaign?.timelineEpoch ?? -1
      if (abandonedEpoch > savedEpochBoundary)
        ctx.revokedTimelineEpochs.add(abandonedEpoch)

      // `M13-1-FINAL P0-02 ③`: Strictly revoke ONLY current-session proofs (`ctx.sessionVerificationProofs`,
      // matching `ctx.timelineId` and NOT in `ctx.historicalVerificationProofs`) created after this checkpoint!
      // Historical proofs loaded from previous episodes (e.g. step 50) MUST NEVER be compared against this session's
      // checkpoint step boundary, and revoked proofs are expelled from `ctx.sessionVerificationProofs` so they NEVER
      // poison valid subsequent proofs minted after restore!
      for (const proof of Object.values(ctx.sessionVerificationProofs)) {
        if (proof.crossWorldlineVerified === true)
          continue
        if (proof.timelineId.trim() !== ctx.timelineId.trim() || ctx.historicalVerificationProofs[proof.proofId])
          continue
        const createdAfterCheckpoint = (savedCampaign && !proofIdsAtCheckpoint.has(proof.proofId))
          || proof.timelineEpoch > savedEpochBoundary
          || (proof.verifiedAtStep !== undefined && proof.verifiedAtStep > savedStepBoundary)
        if (createdAfterCheckpoint) {
          ctx.revokedProofIds.add(proof.proofId)
          ctx.unverifiedHypothesisIds.add(proof.hypothesisId)
          delete ctx.sessionVerificationProofs[proof.proofId]
        }
      }

      // `M13-1-R5/R7 P1-10 C` & `P1-03`: Symmetrically roll back worldline trusted receipt/evidence/request/registry/
      // active-hypothesis/resolved-goal/preemptor-instance/local-provenance sets to the checkpoint boundary
      // (while preserving monotonic `campaignBudget` and revoked proof sets!), revoking post-checkpoint hypotheses
      // (including same-step hypotheses with `stagedMutationSeq > savedMutationSeq`!).
      ctx.activeImpassePermit = undefined
      ctx.openImpasseIncident = undefined
      ctx.goalScopedStallCounters.clear()
      const savedMutationBoundary = savedCampaign?.savedMutationSeq ?? Number.MAX_SAFE_INTEGER
      const savedByOpaqueId = new Map<string, StagedExternalHypothesisRecord>()
      if (savedCampaign) {
        if (savedCampaign.trustedDispatchReceiptRefsAtSave)
          ctx.trustedDispatchReceiptRefs = new Set(savedCampaign.trustedDispatchReceiptRefsAtSave)
        if (savedCampaign.trustedObservationEvidenceRefsAtSave)
          ctx.trustedObservationEvidenceRefs = new Set(savedCampaign.trustedObservationEvidenceRefsAtSave)
        if (savedCampaign.trustedRequestIdsAtSave)
          ctx.registeredRequestIds = new Set(savedCampaign.trustedRequestIdsAtSave)
        if (savedCampaign.kernelRequestRegistryAtSave) {
          ctx.kernelRequestRegistry = new Map(
            savedCampaign.kernelRequestRegistryAtSave.map(rec => [rec.requestId, Object.freeze(structuredClone(rec))]),
          )
        }
        if (savedCampaign.resolvedObjectiveIdsAtSave) {
          ctx.resolvedObjectiveIds = new Set(savedCampaign.resolvedObjectiveIdsAtSave)
        }
        ctx.verifiedPreemptorGoalIds = new Set(
          savedCampaign.verifiedPreemptorGoalIdsAtSave ?? savedCampaign.resolvedObjectiveIdsAtSave ?? [],
        )
        ctx.verifiedPreemptorInstanceIds = new Set(
          savedCampaign.verifiedPreemptorInstanceIdsAtSave ?? [],
        )
        if (savedCampaign.registeredLocalProvenanceIdsAtSave) {
          ctx.registeredLocalProvenanceIds = new Set([
            'local:diagnostic_resolution',
            ...savedCampaign.registeredLocalProvenanceIdsAtSave,
          ])
        }
        if (savedCampaign.activeExternalHypothesisIdsAtSave) {
          ctx.activeExternalHypothesisIds = new Set(savedCampaign.activeExternalHypothesisIdsAtSave)
        }
        if (savedCampaign.stagedExternalHypothesesAtSave) {
          for (const item of savedCampaign.stagedExternalHypothesesAtSave)
            savedByOpaqueId.set(item.opaqueHypothesisId, structuredClone(item))
          for (const [hid, savedRec] of savedByOpaqueId.entries())
            ctx.stagedExternalHypotheses.set(hid, savedRec)
        }
      }

      for (const staged of ctx.stagedExternalHypotheses.values()) {
        const wasStagedAfterCheckpoint = Boolean(savedCampaign && !savedByOpaqueId.has(staged.opaqueHypothesisId))
          || (staged.stagedMutationSeq !== undefined && staged.stagedMutationSeq > savedMutationBoundary)
          || staged.stagedAtStep > savedStepBoundary
          || staged.timelineEpoch > savedEpochBoundary
        const certifiedProofWasRevoked = Boolean(staged.certifiedProofId && ctx.revokedProofIds.has(staged.certifiedProofId))
        if (wasStagedAfterCheckpoint || certifiedProofWasRevoked || staged.status === 'unverified') {
          // `M13-1-R8 P0-02 ④ & P1-10 C`: Cleanly revoke post-checkpoint AND unverified/revoked-proof staged
          // hypotheses on restore (NEVER mutating old-epoch requests/hypotheses into `nextTimelineEpoch`!),
          // and isolate them in `ctx.revokedHypothesisIds` so continuation slices never re-inject them into active!
          staged.status = 'revoked'
          staged.certifiedProofId = undefined
          staged.auxiliaryVerification = undefined
          staged.verifiedExecutionEvidence = undefined
          ctx.activeExternalHypothesisIds.delete(staged.opaqueHypothesisId)
          ctx.revokedHypothesisIds.add(staged.opaqueHypothesisId)
          ctx.unverifiedHypothesisIds.add(staged.opaqueHypothesisId)
          if (staged.originalExternalId) {
            ctx.activeExternalHypothesisIds.delete(staged.originalExternalId)
            ctx.revokedHypothesisIds.add(staged.originalExternalId)
            ctx.unverifiedHypothesisIds.add(staged.originalExternalId)
          }
        }
      }

      // `M13-Int-FINAL P1-05`: Evict local probe instance mappings from abandoned epochs on restore.
      const abandonedEpochToken = `:e${abandonedEpoch}:`
      for (const probeKey of [...ctx.epistemicLocalProbeGoalInstances.keys()]) {
        if (probeKey.includes(abandonedEpochToken))
          ctx.epistemicLocalProbeGoalInstances.delete(probeKey)
      }

      // Demote any in-session persistent ledger/skill/candidate item whose `verified_external_learning` proof was just revoked
      const isItemStillEligible = (prov: KnowledgeProvenance | undefined, expectedBinding: CertifiedKnowledgeBinding) =>
        isProvenanceEligibleForPersistence(prov, {
          verificationProofs: ctx.verificationProofs,
          unverifiedHypothesisIds: ctx.unverifiedHypothesisIds,
          knownExternalHypothesisIds: ctx.knownExternalHypothesisIds,
          registeredLocalProvenanceIds: ctx.registeredLocalProvenanceIds,
          revokedProofIds: ctx.revokedProofIds,
          revokedTimelineEpochs: ctx.revokedTimelineEpochs,
          trustedDispatchReceiptRefs: ctx.trustedDispatchReceiptRefs,
          trustedEvidenceRefs: ctx.trustedObservationEvidenceRefs,
          trustedRequestIds: ctx.registeredRequestIds,
          kernelRequestRegistry: ctx.kernelRequestRegistry,
          resolvedGoalIds: ctx.resolvedObjectiveIds,
          requireTrustedVerificationSets: true,
          expectedDomainId: effectivePersistentDomainId,
          expectedKnowledgeBinding: expectedBinding,
          runPolicy,
        })
      for (const [k, f] of Object.entries(ctx.memoryLedger.facts)) {
        const binding: CertifiedKnowledgeBinding = {
          knowledgeKind: 'fact',
          stableKey: k.trim(),
          contentSemanticDigest: computeCanonicalFactSemanticDigest(f.scope, f.fact),
          contentVersion: f.provenance?.contentVersion ?? 1,
        }
        if (f.provenance?.origin === 'verified_external_learning' && !isItemStillEligible(f.provenance, binding)) {
          ctx.memoryLedger.facts[k] = {
            ...f,
            provenance: {
              ...f.provenance,
              origin: 'external_hypothesis',
              verificationProofIds: [],
            },
          }
        }
      }
      for (const [rid, r] of Object.entries(ctx.memoryLedger.rules)) {
        const binding: CertifiedKnowledgeBinding = {
          knowledgeKind: 'rule',
          stableKey: rid.trim(),
          contentSemanticDigest: computeCanonicalRuleSemanticDigest(r.title, r.summary),
          contentVersion: r.provenance?.contentVersion ?? 1,
        }
        if (r.provenance?.origin === 'verified_external_learning' && !isItemStillEligible(r.provenance, binding)) {
          ctx.memoryLedger.rules[rid] = {
            ...r,
            provenance: {
              ...r.provenance,
              origin: 'external_hypothesis',
              verificationProofIds: [],
            },
          }
        }
      }
      for (const [mid, m] of Object.entries(ctx.memoryLedger.macros)) {
        const binding: CertifiedKnowledgeBinding = {
          knowledgeKind: 'macro',
          stableKey: mid.trim(),
          contentSemanticDigest: computeCanonicalMacroSemanticDigest(m.name, m.description, m.steps),
          contentVersion: m.provenance?.contentVersion ?? 1,
        }
        if (m.provenance?.origin === 'verified_external_learning' && !isItemStillEligible(m.provenance, binding)) {
          ctx.memoryLedger.macros[mid] = {
            ...m,
            provenance: {
              ...m.provenance,
              origin: 'external_hypothesis',
              verificationProofIds: [],
            },
          }
        }
      }
      for (const [sid, s] of Object.entries(ctx.skillRegistry.skills)) {
        const binding: CertifiedKnowledgeBinding = {
          knowledgeKind: 'skill',
          stableKey: sid.trim(),
          contentSemanticDigest: computeCanonicalSkillSemanticDigest(s.spec),
          contentVersion: s.spec.provenance?.contentVersion ?? 1,
        }
        if (s.spec.provenance?.origin === 'verified_external_learning' && !isItemStillEligible(s.spec.provenance, binding)) {
          ctx.skillRegistry.skills[sid] = {
            ...s,
            spec: {
              ...s.spec,
              provenance: {
                ...s.spec.provenance,
                origin: 'external_hypothesis',
                verificationProofIds: [],
              },
            },
          }
        }
      }

      ctx.persistentRuleCandidates = ctx.persistentRuleCandidates.map((cand) => {
        const binding: CertifiedKnowledgeBinding = {
          knowledgeKind: 'rule',
          stableKey: cand.ruleId.trim(),
          contentSemanticDigest: computeCanonicalRuleSemanticDigest(cand.title ?? cand.ruleId, cand.summary),
          contentVersion: cand.provenance?.contentVersion ?? 1,
        }
        return cand.provenance?.origin === 'verified_external_learning' && !isItemStillEligible(cand.provenance, binding)
          ? {
              ...cand,
              provenance: {
                ...cand.provenance,
                origin: 'external_hypothesis',
                verificationProofIds: [],
              },
            }
          : cand
      })

      const actualPerceivedScene = perceivedObs.layerV2?.sceneKey
        ?? (!perceivedObs.hasCanvas && perceivedObs.surfaceMode !== 'pixel'
          ? undefined
          : ctx.currentPlaceResult?.placeId)
      const expectedSavedScene = savedTimelineSnap?.savedSceneKey ?? matchedRec?.sceneKey
      const actualRestoredFp = `${actualPerceivedScene ?? restoredToScene ?? 'unknown'}|${perceivedObs.surfaceHash ?? 'no-hash'}`
      const restoreDrifted = Boolean(
        (savedCampaign && actualRestoredFp !== savedCampaign.observationFingerprint)
        || (expectedSavedScene && actualPerceivedScene && actualPerceivedScene !== expectedSavedScene),
      )

      const restoredBookmarks = (savedCampaign?.bookmarks ?? []).map(bm => ({
        ...structuredClone(bm),
        timelineEpoch: nextTimelineEpoch,
        ...(restoreDrifted ? { requiresRelocalization: true } : {}),
      }))

      ctx.campaignState = {
        ...ctx.campaignState,
        timelineEpoch: nextTimelineEpoch,
        activeGoalId: savedCampaign?.activeGoalId,
        activeLayer: savedCampaign?.activeLayer,
        goals: savedCampaign ? structuredClone(savedCampaign.goals) : ctx.campaignState.goals,
        // `M13-Int-FINAL P0-04`: Restore checkpointed worldline resources & safe anchors so future
        // abandoned-branch resupply/anchors NEVER bleed back into the restored worldline!
        resources: savedCampaign?.resources ? structuredClone(savedCampaign.resources) : [],
        knownSafeAnchorKeys: savedCampaign?.knownSafeAnchorKeys ? [...savedCampaign.knownSafeAnchorKeys] : [],
        // Monotonic Clock 1 (`campaignBudget`) is intentionally preserved across worldline restores!
        campaignBudget: ctx.campaignState.campaignBudget,
        activeObjectiveBudgets: savedCampaign ? structuredClone(savedCampaign.activeObjectiveBudgets) : {},
        progressLeases: savedCampaign ? structuredClone(savedCampaign.progressLeases) : {},
        leaseLedgerByScopeKey: savedCampaign?.leaseLedgerByScopeKey ? structuredClone(savedCampaign.leaseLedgerByScopeKey) : {},
        tombstones: rollbackTombstonesToCheckpoint({
          currentTombstones: ctx.campaignState.tombstones,
          checkpointTombstones: savedCampaign?.tombstones ?? [],
        }),
        bookmarks: restoredBookmarks,
        verifiedPreemptorInstanceIds: [...(savedCampaign?.verifiedPreemptorInstanceIdsAtSave ?? [])],
        ratchet: nextRatchet,
        pendingPostDefeatReorg: false,
        pendingClearCandidate: Boolean(savedCampaign?.pendingClearCandidate),
      }

      // `M13-Int-FINAL P0-04`: Referential integrity check on restored `verify-*` tasks & bookmarks!
      // Any `verify-*` task whose backing hypothesis was cleared/revoked on restore MUST be
      // atomically invalidated so the suspended frontier objective is cleanly released.
      const survivingHypIds = new Set<string>(ctx.activeExternalHypothesisIds)
      if (ctx.epistemicSupervisor) {
        for (const hyp of ctx.epistemicSupervisor.sandbox.listWorldlineHypotheses()) {
          if (hyp.timelineId === ctx.timelineId && hyp.timelineEpoch === nextTimelineEpoch && (hyp.status === 'quarantined' || hyp.status === 'testing')) {
            survivingHypIds.add(hyp.hypothesisId)
            const mappedOpaque = ctx.epistemicSandboxToOpaqueHypId.get(hyp.hypothesisId)
            if (mappedOpaque)
              survivingHypIds.add(mappedOpaque)
          }
        }
      }
      const orphanedVerifyGoalIds = new Set<string>()
      for (const sub of ctx.objectiveTree.subgoals) {
        if ((sub.status !== 'active' && sub.status !== 'pending') || !sub.objectiveId.startsWith('verify-'))
          continue
        const hypRef = sub.objectiveId.slice('verify-'.length)
        const mappedSandbox = ctx.epistemicOpaqueToSandboxHypId.get(hypRef)
        const mappedOpaque = ctx.epistemicSandboxToOpaqueHypId.get(hypRef)
        const hasSurvivingBacking = survivingHypIds.has(hypRef)
          || (mappedSandbox !== undefined && survivingHypIds.has(mappedSandbox))
          || (mappedOpaque !== undefined && survivingHypIds.has(mappedOpaque))
        if (!hasSurvivingBacking)
          orphanedVerifyGoalIds.add(sub.objectiveId)
      }
      if (orphanedVerifyGoalIds.size > 0) {
        const releasedSuspendedIds = new Set<string>()
        const remainingBookmarks = []
        for (const bm of ctx.campaignState.bookmarks) {
          if (bm.preemptingObjectiveId && orphanedVerifyGoalIds.has(bm.preemptingObjectiveId)) {
            releasedSuspendedIds.add(bm.suspendedObjectiveId)
          }
          else {
            remainingBookmarks.push(bm)
          }
        }
        ctx.campaignState.bookmarks = remainingBookmarks
        for (const orphanId of orphanedVerifyGoalIds) {
          if (ctx.campaignState.goals[orphanId]) {
            ctx.campaignState.goals[orphanId] = {
              ...ctx.campaignState.goals[orphanId]!,
              status: 'invalidated',
            }
          }
          delete ctx.campaignState.progressLeases[orphanId]
          if (ctx.campaignState.activeGoalId === orphanId) {
            ctx.campaignState.activeGoalId = undefined
            ctx.campaignState.activeLayer = undefined
          }
        }
        let resumedOneFrontier = false
        ctx.objectiveTree = {
          ...ctx.objectiveTree,
          revision: ctx.objectiveTree.revision + 1,
          subgoals: ctx.objectiveTree.subgoals.map((n) => {
            if (orphanedVerifyGoalIds.has(n.objectiveId)) {
              return { ...n, status: 'abandoned' as const }
            }
            if (!resumedOneFrontier && n.status === 'suspended' && releasedSuspendedIds.has(n.objectiveId)) {
              resumedOneFrontier = true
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

      // `M13-Int-FINAL P0-03`: Re-ingest live restored semantic probes and immediately register a
      // fresh trusted `beforeObservationId` on `nextTimelineEpoch` inside `EpistemicSupervisor` so
      // ALL 3 restore entry points (Stage 2 auto, Stage 4 manual, Stage 6 auto) share one atomic baseline!
      const restoredSpatialKey = resolveCanonicalSpatialLocationIdentity({
        observation: perceivedObs,
        placeMemory: ctx.placeMemory,
        knownPlaceId: ctx.currentPlaceResult?.placeId,
        knownPlaceAmbiguous: ctx.currentPlaceResult?.status === 'ambiguous',
        tuning,
      })
      ingestObservedSemanticProbesIntoWorldState(
        ctx,
        perceivedObs,
        restoredToScene,
        stepNo,
        'before',
        restoredSpatialKey,
      )
      ctx.entityTableBeforeStep = structuredClone(ctx.entityTable)
      if (ctx.epistemicSupervisor) {
        const restoredObsId = `obs:${perceivedObs.surfaceHash}:s${stepNo}:e${nextTimelineEpoch}:r${ctx.restoresUsed}`
        ctx.epistemicBeforeObsId = restoredObsId
        ctx.trustedObservationEvidenceRefs.add(restoredObsId)
        for (const evRef of perceivedObs.evidenceRefs) {
          if (evRef.trim())
            ctx.trustedObservationEvidenceRefs.add(evRef.trim())
        }
        ctx.epistemicSupervisor.sandbox.advanceTrustedStep(stepNo)
        ctx.epistemicSupervisor.sandbox.recordTrustedObservation(buildAuthoritativeObservationSnapshot({
          observation: perceivedObs,
          entityTable: ctx.entityTable,
          currentSceneKey: restoredToScene,
          timelineId: ctx.timelineId,
          timelineEpoch: nextTimelineEpoch,
          stepIndex: stepNo,
          evidenceId: restoredObsId,
        }))
        ctx.epistemicStepObservedRecords[restoredObsId] = createTrustedObservedEvidenceFromSurface(perceivedObs, {
          evidenceId: restoredObsId,
          timelineId: ctx.timelineId,
          timelineEpoch: nextTimelineEpoch,
          stepIndex: stepNo,
          obstacleContextTag: getActiveSubgoal(ctx.objectiveTree)?.objectiveId ?? ctx.campaignState.activeGoalId,
          allowedKeys: perceivedObs.availableKeys,
        })
      }

      // Layer B: Record failed/abandoned branch outcome into cross-restore meta-memory (never rolled back)
      ctx.metaBranchMemory = recordBranchOutcomeOnRestore(ctx.metaBranchMemory, {
        restoredSlotId: slotId,
        fromSceneKey: fromScene,
        restoredToSceneKey: restoredToScene,
        lastActionSummary: abandonedLastAction,
        reason,
        abandonedTimeline,
        stepIndex: stepNo,
      })

      if (fromScene && restoredToScene) {
        ctx.stateGraph = recordStateGraphRestoreEdge(ctx.stateGraph, {
          restoredToSceneKey: restoredToScene,
          fromSceneKey: fromScene,
          stepIndex: stepNo,
        })
      }
    },
    getLatestCheckpointSlotId: () => ctx.checkpoints.at(-1)?.slotId,
    getCheckpoints: () => ctx.checkpoints,
    tuning,
    consequenceLexicon,
    consequencePolicy: params.consequencePolicy,
  })

  const narrativeSearchAdapters = isPromptModeV31OrNewer(tuning.promptMode)
    ? [
        createNarrativeSearchToolAdapter({
          getTimelineMemory: () => ctx.timelineMemory,
          getLatestSurfaceHash: () => ctx.latestPerceivedObservation?.surfaceHash,
        }),
      ]
    : []

  // `M13-1-R5/R6 P1-NEW-02` & `M13-Int-FINAL P1-04`: Decouple offline `runPolicy.knowledge` (`'none' | 'pack'`)
  // from online `resolvedEpistemicPolicy`, NEVER grant `epistemic.request_research` to `extraToolAdapters`,
  // and block `extraToolAdapters` from overriding/bypassing Core `epistemic.search` / `epistemic.consult`
  // whenever `ctx.epistemicSupervisor` is active!
  const externalResearchPermitted = resolvedEpistemicPolicy.mode !== 'off' && allowedEpistemicCapabilities.size > 0
  const coreReservedEpistemicCaps = new Set<string>(
    ctx.epistemicSupervisor
      ? ['epistemic.request_research', 'epistemic.search', 'epistemic.consult']
      : ['epistemic.request_research'],
  )
  const isExtraAdapterExternalCapWhitelisted = (cap: string): boolean => {
    if (!externalResearchPermitted || coreReservedEpistemicCaps.has(cap))
      return false
    return allowedEpistemicCapabilities.has(cap)
  }
  const policyFilteredExtraAdapters: AgentToolAdapterRegistration[] = []
  for (const reg of params.extraToolAdapters ?? []) {
    const declaresExternal = reg.manifest.capabilities.some(c => c.startsWith('epistemic.'))
      || Boolean(reg.manifest.sideEffects?.some(s => s === 'network.external' || s === 'external.knowledge' || s.startsWith('epistemic.')))
    if (!declaresExternal) {
      policyFilteredExtraAdapters.push(reg)
      continue
    }
    if (!externalResearchPermitted)
      continue
    const permittedCaps = reg.manifest.capabilities.filter(c => isExtraAdapterExternalCapWhitelisted(c))
    if (permittedCaps.length === 0)
      continue
    policyFilteredExtraAdapters.push(
      permittedCaps.length === reg.manifest.capabilities.length
        ? reg
        : {
            ...reg,
            manifest: {
              ...reg.manifest,
              capabilities: permittedCaps,
            },
          },
    )
  }
  const createCoreEpistemicBridgeForCapability = (
    cap: 'epistemic.search' | 'epistemic.consult',
  ): AgentToolAdapterRegistration => createCoreEpistemicToolAdapter({
    capability: cap,
    supervisor: ctx.epistemicSupervisor!,
    searchAdapter: resolvedSearchAdapter,
    mentorAdapter: resolvedMentorAdapter,
    visualEvidenceProvider: params.epistemicVisualEvidenceProvider,
    kernelMintedMetadataSymbol: KERNEL_MINTED_OPAQUE_METADATA_SYMBOL,
    getRunPolicy: () => ctx.runPolicy,
    getTimelineId: () => ctx.timelineId,
    getTimelineEpoch: () => ctx.reflectionState.timelineEpoch,
    getCurrentCampaignStep: () => getCurrentCampaignStep(),
    getActiveGoalContext: () => {
      const { goalId, goalInstanceId } = getCurrentActiveGoalIdentity()
      const activeSub = getActiveSubgoal(ctx.objectiveTree)
      const lease = ctx.campaignState.progressLeases[goalId]
      const leaseScopeRec = lease?.leaseScopeKey ? ctx.campaignState.leaseLedgerByScopeKey[lease.leaseScopeKey] : undefined
      const leaseHasGenuineRenewal = Boolean(
        lease
        && (
          lease.verifiedWaypointKeys.length > 0
          || (leaseScopeRec?.leaseExtensionsCount ?? 0) > 0
          || lease.bestRemainingDistance !== undefined
        ),
      )
      const hasActiveProgressLease = Boolean(
        lease
        && !lease.stalled
        && leaseHasGenuineRenewal
        && lease.stepsSinceLastRenewal <= 1
        && ctx.consecutiveNoChange < 2,
      )
      const goalStall = ctx.goalScopedStallCounters.get(goalInstanceId)
      return {
        goalId,
        goalInstanceId,
        frontierFingerprint: ctx.currentSceneKey,
        activePredicate: activeSub?.advanceWhen,
        isGoalBlocked: hasOpenGoalBoundImpasse(goalId, goalInstanceId),
        consecutiveNoEffectSteps: Math.max(
          ctx.consecutiveNoChange,
          goalStall?.consecutiveNoChange ?? 0,
          goalStall?.consecutiveNonProgress ?? 0,
        ),
        hasActiveProgressLease,
      }
    },
    getLatestObservation: () => ctx.latestPerceivedObservation,
    getObservedEvidenceMap: () => ctx.epistemicStepObservedRecords,
    getConsecutiveBlankCaptureSteps: () => ctx.consecutiveBlankCaptureSteps,
    getLocalProbeGoalInstanceId: attemptId => (attemptId ? ctx.epistemicLocalProbeGoalInstances.get(attemptId) : undefined),
    isObstacleCooldownActive: (obstacleKey, stepIndex, cooldownSteps) => {
      const last = ctx.epistemicCooldownByObstacleKey.get(obstacleKey)
      return last !== undefined && (stepIndex - last) < cooldownSteps
    },
    recordObstacleEscalation: (obstacleKey, stepIndex) => {
      ctx.epistemicCooldownByObstacleKey.set(obstacleKey, stepIndex)
    },
    getLogisticsStatus: () => ({
      activeLogisticsMode: ctx.lastLogisticsDecision?.mode,
      isEmergencySurvival: ctx.campaignState.activeLayer === 'emergency_survival'
        || ctx.lastLogisticsDecision?.mode === 'emergency_survival',
      isLockedResupplyOrRetreat: ctx.campaignState.activeLayer === 'locked_logistics'
        || isLogisticsDecisionPreempting(ctx.lastLogisticsDecision),
      isTerminalRecoveryActive: ctx.campaignState.activeLayer === 'terminal_recovery'
        || ctx.campaignState.pendingPostDefeatReorg
        || ctx.pendingCampaignRecoveryFailureEvidence,
    }),
    registerAbortController: (id, controller) => {
      ctx.activeEpistemicAbortControllers.set(id, controller)
    },
    unregisterAbortController: (id) => {
      ctx.activeEpistemicAbortControllers.delete(id)
    },
    onExternalHypothesesAdmitted: ({
      capability: admittedCap,
      request,
      hypotheses,
      blockedGoalId,
      blockedGoalInstanceId,
      beforeEvidenceRef,
      stepIndex: admittedStep,
    }) => {
      const opaqueIncidentId = ctx.allocateOpaqueHandle('incident', request.incidentId)
      const opaqueRequestId = ctx.allocateOpaqueHandle('request', request.requestId)
      const frozenRecord: ImmutableKernelRequestRecord = Object.freeze({
        requestId: opaqueRequestId,
        incidentId: opaqueIncidentId,
        blockedGoalId,
        blockedGoalInstanceId,
        timelineId: ctx.timelineId,
        timelineEpoch: ctx.reflectionState.timelineEpoch,
        authorizedCapability: admittedCap,
        requestedAtStep: admittedStep,
      })
      ctx.kernelRequestRegistry.set(opaqueRequestId, frozenRecord)
      ctx.registeredRequestIds.add(opaqueRequestId)
      ctx.trustedObservationEvidenceRefs.add(beforeEvidenceRef)

      const opaqueHypothesisIds: string[] = []
      for (let idx = 0; idx < hypotheses.length; idx++) {
        const hyp = hypotheses[idx]!
        const opaqueHypId = ctx.allocateOpaqueHandle('hypothesis', hyp.hypothesisId, `${opaqueRequestId}:${opaqueIncidentId}:#${idx}`)
        opaqueHypothesisIds.push(opaqueHypId)
        ctx.epistemicSandboxToOpaqueHypId.set(hyp.hypothesisId, opaqueHypId)
        ctx.epistemicOpaqueToSandboxHypId.set(opaqueHypId, hyp.hypothesisId)
        ctx.knownExternalHypothesisIds.add(opaqueHypId)
        ctx.knownExternalHypothesisIds.add(hyp.hypothesisId)
        ctx.activeExternalHypothesisIds.add(opaqueHypId)
        ctx.unverifiedHypothesisIds.add(opaqueHypId)
        ctx.unverifiedHypothesisIds.add(hyp.hypothesisId)
        const primaryPred = hyp.expectedObservableSignal.find(s => s.kind === 'predicate_became_true')
        const expectedActionSig = hyp.probeContract.targetNameIncludes
          ?? hyp.probeContract.targetRef
          ?? hyp.probeContract.key
        ctx.worldlineMutationSeq += 1
        ctx.stagedExternalHypotheses.set(opaqueHypId, {
          opaqueHypothesisId: opaqueHypId,
          originalExternalId: hyp.hypothesisId,
          incidentId: opaqueIncidentId,
          requestId: opaqueRequestId,
          blockedGoalId,
          blockedGoalInstanceId,
          timelineId: ctx.timelineId,
          ...(primaryPred && primaryPred.kind === 'predicate_became_true' ? { targetPredicate: structuredClone(primaryPred.predicate) } : {}),
          ...(expectedActionSig ? { expectedActionSignature: expectedActionSig } : {}),
          stagedAtStep: admittedStep,
          stagedMutationSeq: ctx.worldlineMutationSeq,
          timelineEpoch: ctx.reflectionState.timelineEpoch,
          beforeEvidenceRef,
          status: 'unverified',
        })
      }
      return {
        opaqueRequestId,
        opaqueIncidentId,
        opaqueHypothesisIds,
      }
    },
  })

  const coreEpistemicAdapters: AgentToolAdapterRegistration[] = []
  if (
    externalResearchPermitted
    && ctx.epistemicSupervisor
    && resolvedSearchAdapter
    && allowedEpistemicCapabilities.has('epistemic.search')
    && !policyFilteredExtraAdapters.some(reg => reg.manifest.capabilities.includes(agentToolCapability('epistemic.search')))
  ) {
    coreEpistemicAdapters.push(createCoreEpistemicBridgeForCapability('epistemic.search'))
  }
  // Clean degradation (`M13-Int` §4): Register `epistemic.consult` ONLY when `epistemicMentorAdapter` is explicitly injected!
  if (
    externalResearchPermitted
    && ctx.epistemicSupervisor
    && resolvedMentorAdapter
    && allowedEpistemicCapabilities.has('epistemic.consult')
    && !policyFilteredExtraAdapters.some(reg => reg.manifest.capabilities.includes(agentToolCapability('epistemic.consult')))
  ) {
    coreEpistemicAdapters.push(createCoreEpistemicBridgeForCapability('epistemic.consult'))
  }

  // `M13-Int-FINAL P1-04`: When Core `epistemic.search` / `epistemic.consult` adapters are active,
  // do NOT expose a parallel legacy `externalHypothesisProvider` bypass alongside them!
  const builtinEpistemicCaps = (!resolvedSearchAdapter && !resolvedMentorAdapter)
    ? [
        ...(allowedEpistemicCapabilities.size > 0 ? [agentToolCapability('epistemic.request_research')] : []),
        ...(params.externalHypothesisProvider && allowedEpistemicCapabilities.has('epistemic.search') ? [agentToolCapability('epistemic.search')] : []),
      ].filter(cap =>
        !coreEpistemicAdapters.some(reg => reg.manifest.capabilities.includes(cap))
        && !policyFilteredExtraAdapters.some(reg => reg.manifest.capabilities.includes(cap)),
      )
    : []
  const builtinEpistemicAdapters: AgentToolAdapterRegistration[] = (
    externalResearchPermitted && builtinEpistemicCaps.length > 0
  )
    ? [{
        manifest: {
          componentId: 'tool.campaign-epistemic-authority',
          kind: 'executor',
          capabilities: builtinEpistemicCaps,
          inputSchemaVersion: 'campaign-epistemic-research/v1',
          outputSchemaVersion: 'campaign-epistemic-handle/v1',
          priority: 95,
          sideEffects: ['epistemic.external'],
          preconditions: [],
          interruptEvents: [],
        },
        implementation: {
          prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
            transactionId,
            toolId: 'tool.campaign-epistemic-authority',
            capability,
            mutationMode: 'commit',
            stateRevisionBefore: ctx.latestPerceivedObservation?.surfaceHash,
            input,
            expectedEffects: ['epistemic_hypotheses_staged'],
            forbiddenEffects: [],
            evidenceRefs,
            status: 'prepared',
            preparedAt: new Date().toISOString(),
          }),
          execute: async (prepared): Promise<AgentToolDispatchReceipt & { metadata?: unknown }> => {
            const stepNo = getCurrentCampaignStep()
            const rawInput = (prepared.input && typeof prepared.input === 'object' && !Array.isArray(prepared.input))
              ? prepared.input as Record<string, unknown>
              : {}
            const alreadyPreReserved = Boolean(
              (prepared as unknown as Record<symbol, unknown>)[EPISTEMIC_PERMIT_ACQUIRED_SYMBOL] === true,
            )
            // `M13-1-R7 P1-NEW-02` & `P0-02 A`: Strictly normalize delegated capability (rejecting conflicting aliases!),
            // check ALL 5 tuple fields for conflict, register frozen `ImmutableKernelRequestRecord`, and pass sanitized `input`!
            const capNorm = normalizeAuthorizedExternalCapability(prepared.capability, rawInput)
            const gateCheck = !capNorm.ok
              ? { allowed: false as const, skippedReason: capNorm.skippedReason }
              : (alreadyPreReserved
                  ? { allowed: true as const }
                  : ctx.tryAcquireEpistemicDispatchPermit(prepared.capability, stepNo, rawInput))
            const activeSubNow = getActiveSubgoal(ctx.objectiveTree)
            const kernelBlockedGoalId = activeSubNow?.objectiveId
              ?? ctx.campaignState.activeGoalId
              ?? '__campaign_root__'
            const kernelBlockedGoalInstanceId = activeSubNow?.objectiveInstanceId
            const resolvedBlockedGoalInstId = kernelBlockedGoalInstanceId
              ?? `goal:${kernelBlockedGoalId}:e${ctx.reflectionState.timelineEpoch}`
            // `M13-1-R8 P1-09 & P1-NEW-02`: Require EXACT `goalInstanceId` match for BOTH active permit and
            // open incident reuse — zero `goalId`-only fallback!
            const permitMatchesActiveGoal = Boolean(
              ctx.activeImpassePermit
              && ctx.activeImpassePermit.blockedGoalId === kernelBlockedGoalId
              && ctx.activeImpassePermit.blockedGoalInstanceId === resolvedBlockedGoalInstId
              && ctx.activeImpassePermit.timelineEpoch === ctx.reflectionState.timelineEpoch
              && stepNo <= ctx.activeImpassePermit.expiresAtStep,
            )
            const openIncidentMatchesActiveGoal = Boolean(
              ctx.openImpasseIncident
              && ctx.openImpasseIncident.goalId === kernelBlockedGoalId
              && ctx.openImpasseIncident.goalInstanceId === resolvedBlockedGoalInstId
              && ctx.openImpasseIncident.timelineEpoch === ctx.reflectionState.timelineEpoch,
            )
            const incidentHandle = permitMatchesActiveGoal
              ? ctx.activeImpassePermit!.incidentId
              : (openIncidentMatchesActiveGoal
                  ? ctx.openImpasseIncident!.incidentId
                  : ctx.allocateOpaqueHandle(
                      'incident',
                      `kernel-inc:${resolvedBlockedGoalInstId}:e${ctx.reflectionState.timelineEpoch}:tx-${prepared.transactionId}`,
                    ))
            const requestHandle = ctx.allocateOpaqueHandle('request', prepared.transactionId)

            const hasCallerGoalConflict = rawInput.blockedGoalId !== undefined
              && (typeof rawInput.blockedGoalId !== 'string' || (rawInput.blockedGoalId.trim().length > 0 && rawInput.blockedGoalId.trim() !== kernelBlockedGoalId))
            const hasCallerGoalInstanceConflict = rawInput.blockedGoalInstanceId !== undefined
              && (typeof rawInput.blockedGoalInstanceId !== 'string' || (rawInput.blockedGoalInstanceId.trim().length > 0 && rawInput.blockedGoalInstanceId.trim() !== resolvedBlockedGoalInstId))
            const hasCallerIncidentConflict = rawInput.incidentId !== undefined
              && (typeof rawInput.incidentId !== 'string' || (rawInput.incidentId.trim().length > 0 && rawInput.incidentId.trim() !== incidentHandle))
            const hasCallerRequestConflict = rawInput.requestId !== undefined
              && (typeof rawInput.requestId !== 'string' || (rawInput.requestId.trim().length > 0 && rawInput.requestId.trim() !== requestHandle))
            const hasCallerTimelineIdConflict = rawInput.timelineId !== undefined
              && (typeof rawInput.timelineId !== 'string' || (rawInput.timelineId.trim().length > 0 && rawInput.timelineId.trim() !== ctx.timelineId))
            const hasCallerEpochConflict = rawInput.timelineEpoch !== undefined
              && (typeof rawInput.timelineEpoch !== 'number' || rawInput.timelineEpoch !== ctx.reflectionState.timelineEpoch)
            const hasAnyTupleConflict = hasCallerGoalConflict
              || hasCallerGoalInstanceConflict
              || hasCallerIncidentConflict
              || hasCallerRequestConflict
              || hasCallerTimelineIdConflict
              || hasCallerEpochConflict
            // `M13-Int-FINAL P1-04`: Even legacy `externalHypothesisProvider` MUST obey Core survival /
            // locked-logistics / terminal-recovery preemption gates (no parallel bypass!).
            const blockedByHigherPriorityLayer = ctx.campaignState.activeLayer === 'emergency_survival'
              || ctx.lastLogisticsDecision?.mode === 'emergency_survival'
              || ctx.campaignState.activeLayer === 'locked_logistics'
              || isLogisticsDecisionPreempting(ctx.lastLogisticsDecision)
              || ctx.campaignState.activeLayer === 'terminal_recovery'
              || ctx.campaignState.pendingPostDefeatReorg
              || ctx.pendingCampaignRecoveryFailureEvidence

            if (!capNorm.ok || !gateCheck.allowed || hasAnyTupleConflict || blockedByHigherPriorityLayer) {
              gateCheck.releaseIfSkipped?.()
              return {
                transactionId: prepared.transactionId,
                toolId: 'tool.campaign-epistemic-authority',
                status: 'dispatched',
                dispatchedAt: new Date().toISOString(),
                deliveredActions: [`${prepared.capability}:skipped`],
                evidenceRefs: prepared.evidenceRefs,
                metadata: {
                  [KERNEL_MINTED_OPAQUE_METADATA_SYMBOL]: true,
                  quarantinedExternalPayload: true,
                  requestId: requestHandle,
                  incidentId: incidentHandle,
                  timelineId: ctx.timelineId,
                  timelineEpoch: ctx.reflectionState.timelineEpoch,
                  status: 'skipped',
                  skippedReason: !capNorm.ok
                    ? capNorm.skippedReason
                    : (!gateCheck.allowed
                        ? (gateCheck.skippedReason ?? 'missing_permit')
                        : (blockedByHigherPriorityLayer ? 'missing_permit' : 'validation_failed')),
                  hypothesisIds: [],
                },
              }
            }

            const frozenRequestRecord: ImmutableKernelRequestRecord = Object.freeze({
              requestId: requestHandle,
              incidentId: incidentHandle,
              blockedGoalId: kernelBlockedGoalId,
              blockedGoalInstanceId: resolvedBlockedGoalInstId,
              timelineId: ctx.timelineId,
              timelineEpoch: ctx.reflectionState.timelineEpoch,
              authorizedCapability: capNorm.authorizedCapability,
              requestedAtStep: stepNo,
            })

            const beforeObsHash = ctx.latestPerceivedObservation?.surfaceHash ?? 'pre-obs'
            const beforeEvidenceRef = `obs:${beforeObsHash}:s${stepNo}:before`

            const providerOut = params.externalHypothesisProvider
              ? await params.externalHypothesisProvider({
                  incidentId: incidentHandle,
                  requestId: requestHandle,
                  blockedGoalId: kernelBlockedGoalId,
                  blockedGoalInstanceId: resolvedBlockedGoalInstId,
                  timelineId: ctx.timelineId,
                  timelineEpoch: ctx.reflectionState.timelineEpoch,
                  authorizedCapability: capNorm.authorizedCapability,
                  sceneKey: ctx.currentSceneKey,
                  stepIndex: stepNo,
                  input: capNorm.sanitizedInput,
                })
              : undefined
            // `M13-1-FINAL P1-09`: Only genuine success provider responses may commit `requestHandle` into
            // `ctx.registeredRequestIds` / `ctx.kernelRequestRegistry` and stage hypotheses. `skipped`, `failed`, and
            // `contradicted` responses are strictly quarantined and NEVER enter trusted request registries!
            if (providerOut?.status === 'skipped' || providerOut?.status === 'failed' || providerOut?.status === 'contradicted') {
              const nonSuccessStatus = providerOut.status
              if (nonSuccessStatus === 'skipped')
                gateCheck.releaseIfSkipped?.()
              return {
                transactionId: prepared.transactionId,
                toolId: 'tool.campaign-epistemic-authority',
                status: 'dispatched',
                dispatchedAt: new Date().toISOString(),
                deliveredActions: [`${prepared.capability}:${nonSuccessStatus}`],
                evidenceRefs: prepared.evidenceRefs,
                metadata: {
                  [KERNEL_MINTED_OPAQUE_METADATA_SYMBOL]: true,
                  quarantinedExternalPayload: true,
                  requestId: requestHandle,
                  incidentId: incidentHandle,
                  timelineId: ctx.timelineId,
                  timelineEpoch: ctx.reflectionState.timelineEpoch,
                  status: nonSuccessStatus,
                  ...(nonSuccessStatus === 'skipped' ? { skippedReason: 'missing_permit' } : {}),
                  hypothesisIds: [],
                },
              }
            }
            // `M13-1-R8 P1-09`: Commit `requestHandle` into `ctx.registeredRequestIds` & `ctx.kernelRequestRegistry`
            // ONLY AFTER capability, gate, tuple-conflict, and provider execution all succeed (never on skipped/rejected calls!).
            ctx.kernelRequestRegistry.set(requestHandle, frozenRequestRecord)
            ctx.registeredRequestIds.add(requestHandle)
            ctx.trustedObservationEvidenceRefs.add(beforeEvidenceRef)
            ctx.epistemicCooldownByObstacleKey.set(`${ctx.currentSceneKey ?? 'unknown'}::${resolvedBlockedGoalInstId}`, stepNo)
            // `M13-1-R6/R7 P0-02 A & B`: NEVER fabricate a default predictive-less hypothesis when provider returns empty `hypotheses`,
            // and uniformly reject ANY provider hypothesis conflicting with the frozen 5-tuple record!
            const rawHypotheses = providerOut?.hypotheses && providerOut.hypotheses.length > 0
              ? providerOut.hypotheses.slice(0, 3)
              : []

            const stagedOpaqueIds: string[] = []
            for (let idx = 0; idx < rawHypotheses.length; idx++) {
              const item = rawHypotheses[idx]!
              if (item.blockedGoalId !== undefined && item.blockedGoalId.trim() !== '' && item.blockedGoalId.trim() !== frozenRequestRecord.blockedGoalId)
                continue
              if (item.incidentId !== undefined && item.incidentId.trim() !== '' && item.incidentId.trim() !== frozenRequestRecord.incidentId)
                continue
              if (item.requestId !== undefined && item.requestId.trim() !== '' && item.requestId.trim() !== frozenRequestRecord.requestId)
                continue
              if (item.timelineId !== undefined && item.timelineId.trim() !== '' && item.timelineId.trim() !== frozenRequestRecord.timelineId)
                continue
              if (item.timelineEpoch !== undefined && item.timelineEpoch !== frozenRequestRecord.timelineEpoch)
                continue

              const rawExtId = (item.hypothesisId ?? `ext-${requestHandle}-${idx + 1}`).trim()
              const opaqueHypId = ctx.allocateOpaqueHandle('hypothesis', rawExtId, `${requestHandle}:${incidentHandle}:#${idx}`)
              stagedOpaqueIds.push(opaqueHypId)
              ctx.knownExternalHypothesisIds.add(opaqueHypId)
              ctx.knownExternalHypothesisIds.add(rawExtId)
              ctx.activeExternalHypothesisIds.add(opaqueHypId)
              ctx.unverifiedHypothesisIds.add(opaqueHypId)
              if (rawExtId !== opaqueHypId)
                ctx.unverifiedHypothesisIds.add(rawExtId)
              ctx.worldlineMutationSeq += 1
              ctx.stagedExternalHypotheses.set(opaqueHypId, {
                opaqueHypothesisId: opaqueHypId,
                ...(rawExtId !== opaqueHypId ? { originalExternalId: rawExtId } : {}),
                incidentId: frozenRequestRecord.incidentId,
                requestId: frozenRequestRecord.requestId,
                blockedGoalId: frozenRequestRecord.blockedGoalId,
                blockedGoalInstanceId: frozenRequestRecord.blockedGoalInstanceId,
                timelineId: frozenRequestRecord.timelineId,
                ...(item.targetPredicate ? { targetPredicate: structuredClone(item.targetPredicate) } : {}),
                ...(item.expectedActionSignature?.trim() ? { expectedActionSignature: item.expectedActionSignature.trim() } : {}),
                stagedAtStep: stepNo,
                stagedMutationSeq: ctx.worldlineMutationSeq,
                timelineEpoch: frozenRequestRecord.timelineEpoch,
                beforeEvidenceRef,
                status: 'unverified',
              })
            }

            return {
              transactionId: prepared.transactionId,
              toolId: 'tool.campaign-epistemic-authority',
              status: 'dispatched',
              dispatchedAt: new Date().toISOString(),
              deliveredActions: [`epistemic.request_research:${incidentHandle}`],
              evidenceRefs: prepared.evidenceRefs,
              metadata: {
                [KERNEL_MINTED_OPAQUE_METADATA_SYMBOL]: true,
                quarantinedExternalPayload: true,
                requestId: requestHandle,
                incidentId: incidentHandle,
                timelineId: ctx.timelineId,
                timelineEpoch: ctx.reflectionState.timelineEpoch,
                status: providerOut?.status ?? 'hypotheses_staged',
                hypothesisIds: stagedOpaqueIds,
              },
            }
          },
          verify: ({ prepared, dispatch, evidenceRefs }) => ({
            transactionId: prepared.transactionId,
            toolId: 'tool.campaign-epistemic-authority',
            status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
            observedAt: new Date().toISOString(),
            observedEffects: dispatch.status === 'dispatched' ? ['epistemic_hypotheses_staged'] : [],
            unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['epistemic_hypotheses_staged'],
            unexpectedEffects: [],
            stateRevisionAfter: ctx.latestPerceivedObservation?.surfaceHash,
            stateMutated: false,
            evidenceRefs,
          }),
        },
      }]
    : []

  for (const reg of [
    ...surfaceAdapters,
    ...memoryAdapters,
    ...narrativeSearchAdapters,
    ...coreEpistemicAdapters,
    ...builtinEpistemicAdapters,
    ...policyFilteredExtraAdapters,
  ]) {
    toolRegistry.register(reg)
    runtimeRegistry.register({ manifest: reg.manifest, implementation: reg.implementation })
  }
  ctx.observeTool = toolRegistry.resolveInspectCapability('ui.observe')[0]!

  // `M13-Int-FINAL P1-09`: When `campaignMode` runs under `checkpoint === 'recovery'`:
  // - On virtual-checkpoint-capable drivers (emulator/web), establish an initial isolated recovery baseline
  //   slot when `autoInitialRecoveryCheckpoint` is requested (never touching personal saves);
  // - On drivers lacking virtual checkpoint support (e.g. `desktop-win32`), explicitly report
  //   `recoveryCapabilityDegradedReason = 'driver_missing_virtual_checkpoint_support'`.
  let recoveryCapabilityDegradedReason: string | undefined
  if (ctx.campaignEnabled && runPolicy.checkpoint === 'recovery') {
    const driverSupportsVirtualCheckpoints = Boolean(params.driver.checkpoint && params.driver.restore)
    if (!driverSupportsVirtualCheckpoints) {
      recoveryCapabilityDegradedReason = 'driver_missing_virtual_checkpoint_support'
    }
    else if (params.autoInitialRecoveryCheckpoint && !cont && ctx.checkpoints.length === 0) {
      try {
        const initObs = await params.driver.observe({ includeScreenshot: false })
        const initScene = initObs.layerV2?.sceneKey ?? ctx.currentSceneKey
        const initSlot = await params.driver.checkpoint!('campaign-init-recovery')
        const initStepNo = getCurrentCampaignStep()
        if (ctx.logisticsEnabled) {
          // `M14-2 Bug #1`: Project initial HUD/semantic resource observations BEFORE capturing `cp-0`
          // so rolling back to `cp-0` preserves legitimate initial resource channels rather than wiping them.
          const initExtracted = extractGenericResourceObservationsFromRuntime({
            observation: initObs,
            entityTable: ctx.entityTable,
            campaignState: ctx.campaignState,
            logisticsState: ctx.logisticsState,
            currentSceneKey: initScene,
            stepIndex: initStepNo,
            phase: 'before',
            campaignEnabled: true,
            observer: ctx.logisticsResourceObserver,
          })
          if (initExtracted.observations.length > 0 || initExtracted.events.length > 0) {
            ctx.logisticsState = observeAndDecayResourceChannels(ctx.logisticsState, {
              stepIndex: initStepNo,
              observations: initExtracted.observations,
              ...(initExtracted.events.length > 0 ? { events: initExtracted.events } : {}),
            })
            for (const chId of Object.keys(ctx.logisticsState.channels))
              ctx.observedLogisticsChannelIds.add(chId)
          }
          ctx.logisticsState = captureLogisticsCheckpoint(ctx.logisticsState, {
            checkpointId: initSlot.slotId,
            stepIndex: initStepNo,
          })
        }
        const initSnap = createTimelineCheckpointSnapshot({
          slotId: initSlot.slotId,
          label: 'campaign-init-recovery',
          savedAtStep: initStepNo,
          savedSceneKey: initScene,
          timelineMemory: ctx.timelineMemory,
          entityTable: ctx.entityTable,
          memoryLedger: ctx.memoryLedger,
          objectiveTree: ctx.objectiveTree,
          narrativeLog: ctx.narrativeLog,
          canonicalProgress: ctx.canonicalProgress,
          placeMemory: ctx.placeMemory,
          currentPlaceResult: ctx.currentPlaceResult,
          stateGraph: ctx.stateGraph,
          curatorState: ctx.curatorState,
          prevCuratorSceneKey: ctx.prevCuratorSceneKey,
          prevCuratorHadDialog: ctx.prevCuratorHadDialog,
          proactiveCheckedScenes: ctx.proactiveCheckedScenes,
          lastDialogCloseCheckedNarrativeLen: ctx.lastDialogCloseCheckedNarrativeLen,
          lastSpatialMilestoneCheckedNarrativeLen: ctx.lastSpatialMilestoneCheckedNarrativeLen,
          consecutiveNoChange: ctx.consecutiveNoChange,
          consecutiveStableFrames: ctx.consecutiveStableFrames,
          activeDiagnosis: ctx.activeDiagnosis,
          diagnosticHistory: ctx.diagnosticHistory,
          reflectionHeartbeatSnapshot: captureReflectionWorldlineHeartbeatSnapshot(ctx.reflectionState),
          campaignSnapshot: {
            timelineEpoch: ctx.campaignState.timelineEpoch,
            observationFingerprint: `${initScene ?? 'unknown'}|${initObs.surfaceHash ?? 'no-hash'}`,
            activeGoalId: ctx.campaignState.activeGoalId,
            activeLayer: ctx.campaignState.activeLayer,
            goals: structuredClone(ctx.campaignState.goals),
            resources: structuredClone(ctx.campaignState.resources),
            knownSafeAnchorKeys: [...ctx.campaignState.knownSafeAnchorKeys],
            activeObjectiveBudgets: structuredClone(ctx.campaignState.activeObjectiveBudgets),
            progressLeases: structuredClone(ctx.campaignState.progressLeases),
            leaseLedgerByScopeKey: structuredClone(ctx.campaignState.leaseLedgerByScopeKey),
            tombstones: structuredClone(ctx.campaignState.tombstones),
            bookmarks: structuredClone(ctx.campaignState.bookmarks),
            worldlineProgressSnapshot: snapshotWorldlineProgress(ctx.campaignState.ratchet),
            verifiedProofIdsAtSave: Object.keys(ctx.verificationProofs),
            trustedDispatchReceiptRefsAtSave: [...ctx.trustedDispatchReceiptRefs],
            trustedObservationEvidenceRefsAtSave: [...ctx.trustedObservationEvidenceRefs],
            trustedRequestIdsAtSave: [...ctx.registeredRequestIds],
            kernelRequestRegistryAtSave: [...ctx.kernelRequestRegistry.values()].map(r => structuredClone(r)),
            resolvedObjectiveIdsAtSave: [...ctx.resolvedObjectiveIds],
            verifiedPreemptorGoalIdsAtSave: [...ctx.verifiedPreemptorGoalIds],
            verifiedPreemptorInstanceIdsAtSave: [...ctx.verifiedPreemptorInstanceIds],
            registeredLocalProvenanceIdsAtSave: [...ctx.registeredLocalProvenanceIds],
            activeExternalHypothesisIdsAtSave: [...ctx.activeExternalHypothesisIds],
            stagedExternalHypothesesAtSave: [...ctx.stagedExternalHypotheses.values()].map(s => structuredClone(s)),
            savedMutationSeq: ctx.worldlineMutationSeq,
            pendingClearCandidate: ctx.campaignState.pendingClearCandidate,
            ...(ctx.logisticsEnabled ? { logisticsCheckpointId: initSlot.slotId } : {}),
            epistemicSavedStep: initStepNo,
          },
        })
        ctx.timelineMemory = structuredClone(initSnap.timelineMemory)
        ctx.timelineSnapshotsBySlotId.set(initSlot.slotId, initSnap)
        ctx.checkpoints.push({
          slotId: initSlot.slotId,
          label: 'campaign-init-recovery',
          sceneKey: initScene,
          surfaceHash: initObs.surfaceHash,
          savedAt: new Date().toISOString(),
        })
        ctx.checkpointsSaved += 1
      }
      catch {
        recoveryCapabilityDegradedReason = 'initial_virtual_checkpoint_failed'
      }
    }
  }

  for (let stepIndex = 1; stepIndex <= params.maxSteps; stepIndex++) {
    const perceived = await perceiveStage(ctx, stepIndex)
    const evaluated = await evaluateAndRecallStage(ctx, stepIndex, perceived)
    if (evaluated.terminatedEarly)
      break

    const routed = routeStage(ctx, stepIndex, perceived, evaluated)
    const decided = await decideStage(ctx, stepIndex, perceived, evaluated, routed)
    const committed = await guardAndCommitStage(ctx, stepIndex, perceived, routed, decided)
    const verified = await verifyReflectAndTraceStage(
      ctx,
      stepIndex,
      perceived,
      evaluated,
      routed,
      decided,
      committed,
    )
    if (verified.shouldTerminate)
      break
  }

  if (ctx.pendingRawTurn && params.onRawTurn) {
    if (!ctx.pendingRawTurn.afterScreenshotPath && ctx.wantRawTrace && params.driver.captureScreenshot) {
      const finalShot = await params.driver.captureScreenshot(`step-${String(ctx.pendingRawTurn.stepIndex).padStart(3, '0')}-after`)
      ctx.pendingRawTurn.afterScreenshotPath = finalShot.path
    }
    await params.onRawTurn(ctx.pendingRawTurn)
    ctx.pendingRawTurn = undefined
  }

  for (const controller of ctx.activeEpistemicAbortControllers.values()) {
    try {
      controller.abort(new Error('Session terminated'))
    }
    catch {
      // Ignore abort errors on already-settled controllers
    }
  }
  ctx.activeEpistemicAbortControllers.clear()

  if (ctx.reflectionState.inFlightAbortController) {
    try {
      ctx.reflectionState.inFlightAbortController.abort(new Error('Session terminated'))
    }
    catch {
      // Ignore abort errors on already-settled controllers
    }
    ctx.reflectionState.inFlight = false
    ctx.reflectionState.inFlightRequestId = undefined
    ctx.reflectionState.inFlightStartedAtMs = undefined
    ctx.reflectionState.inFlightAbortController = undefined
  }

  ctx.timelineMemory = syncTimelineMemoryFromSession(ctx.timelineMemory, {
    entityTable: ctx.entityTable,
    memoryLedger: ctx.memoryLedger,
  })

  if (isV32Session && ctx.crossEpisodeMemoryMode === 'read-write' && ctx.crossEpisodePriors) {
    // `M13-1 F6`: Never promote unverified `completed_provisional` self-claims into `'win'` prior distillation!
    const mappedDistillOutcome = (ctx.finalOutcome === 'win' || ctx.finalOutcome === 'completed')
      ? 'win'
      : (ctx.finalOutcome === 'loss'
          ? 'loss'
          : (ctx.restoresUsed > 0 ? 'restored_branch' : 'ongoing'))
    const distilled = distillEpisodeOutcomeToPriors(
      ctx.crossEpisodePriors,
      {
        outcome: mappedDistillOutcome,
        candidates: ctx.episodePriorCandidates,
        positiveTransitions: ctx.episodePositiveTransitions,
      },
      { mode: 'read-write' },
    )
    ctx.crossEpisodePriors = distilled.ledger
  }

  for (const chId of Object.keys(ctx.logisticsState.channels))
    ctx.observedLogisticsChannelIds.add(chId)
  const sessionObservedLogisticsChannelIds = [...ctx.observedLogisticsChannelIds].sort()
  const hasObservedAnyLogisticsChannels = Object.keys(ctx.logisticsState.channels).length > 0
    || sessionObservedLogisticsChannelIds.length > 0

  const totalLatencyMs = ctx.trace.reduce((sum, item) => sum + item.latencyMs, 0)
  const finalResult: AtomicAgentSessionResult = {
    sessionId,
    armId: params.arm,
    gameId: params.profile.gameId,
    ...(isPromptModeV31OrNewer(tuning.promptMode) || effectiveGoalMode === 'autonomous' ? { goalMode: effectiveGoalMode } : {}),
    promptFormatVersion: tuning.promptMode,
    tuningHash,
    ...(params.kernelCommit ? { kernelCommit: params.kernelCommit } : {}),
    ...(params.modelIdentity ? { modelIdentity: structuredClone(params.modelIdentity) } : {}),
    ...(ctx.criticConfig ? { criticConfig: structuredClone(ctx.criticConfig) } : {}),
    runPolicy,
    ...(runPolicy.knowledge === 'pack' && params.knowledgePack ? { knowledgePackId: params.knowledgePack.packId } : {}),
    ...(ctx.usedKnowledgeRuleIdsSet.size > 0 ? { usedKnowledgeRuleIds: [...ctx.usedKnowledgeRuleIdsSet] } : {}),
    ...(ctx.assistedByRestore ? { assistedByRestore: true } : {}),
    ...(ctx.checkpointsSaved > 0 ? { checkpointsSaved: ctx.checkpointsSaved } : {}),
    ...(ctx.restoresUsed > 0 ? { restoresUsed: ctx.restoresUsed } : {}),
    outcome: ctx.finalOutcome,
    ...(ctx.abortReason ? { abortReason: ctx.abortReason } : {}),
    ...(ctx.completionSource ? { completionSource: ctx.completionSource } : {}),
    criticCalls: ctx.criticCalls,
    criticTotalLatencyMs: ctx.criticTotalLatencyMs,
    criticEstimatedCostUsd: Number(ctx.criticEstimatedCostUsd.toFixed(6)),
    objectiveScore: ctx.lastScore,
    opponentObjectiveScore: ctx.lastOpponentScore,
    steps: ctx.trace.length,
    llmCalls: ctx.totalLlmCalls,
    dynamicToolCalls: ctx.totalDynamicToolCalls,
    shortCircuitCount: ctx.tieredState.totalShortCircuits,
    tier1Count: ctx.tieredState.totalTier1Calls,
    tier2Count: ctx.tieredState.totalTier2Escalations,
    thinkingCalls: ctx.thinkingCalls,
    parseFailures: ctx.parseFailures,
    auditRejections: ctx.auditRejections,
    illegalActionLoops: ctx.illegalActionLoops,
    stateDesyncs: ctx.stateDesyncs,
    receiptClosureRate: ctx.trace.length > 0 ? Number((ctx.closedReceipts / ctx.trace.length).toFixed(4)) : 1,
    meanStepLatencyMs: ctx.trace.length > 0 ? Number((totalLatencyMs / ctx.trace.length).toFixed(1)) : 0,
    totalLatencyMs,
    diagnosticTriggers: ctx.diagnosticTriggers,
    memoryDigest: queryMemoryDigest(ctx.memoryLedger, {
      maxChars: tuning.budgets.maxMemoryDigestChars,
      preserveInsertionOrderWhenNoKeywords: tuning.promptMode === 'v1-sft-compat',
    }),
    macroCount: Object.keys(ctx.memoryLedger.macros).length,
    ...(ctx.plannerCalls > 0 ? { plannerCalls: ctx.plannerCalls, plannerFallbacks: ctx.plannerFallbacks } : {}),
    ...(ctx.curatorState.calls > 0
      ? {
          curatorCalls: ctx.curatorState.calls,
          curatorFailures: ctx.curatorState.failures,
          curatorFallbackBeats: ctx.curatorState.fallbackBeatsGenerated,
        }
      : {}),
    ...(
      ctx.reflectionState.reflectorCallsCompleted > 0
      || ctx.reflectionState.reflectorParseFailures > 0
      || ctx.reflectionState.reflectorTimeouts > 0
      || ctx.reflectionState.reflectorTransportFailures > 0
        ? {
            reflectorCalls: ctx.reflectionState.reflectorCallsCompleted,
            ...(ctx.reflectionState.reflectorParseFailures > 0
              ? { reflectorParseFailures: ctx.reflectionState.reflectorParseFailures }
              : {}),
            ...(ctx.reflectionState.reflectorTimeouts > 0
              ? { reflectorTimeouts: ctx.reflectionState.reflectorTimeouts }
              : {}),
            ...(ctx.reflectionState.reflectorTransportFailures > 0
              ? { reflectorTransportFailures: ctx.reflectionState.reflectorTransportFailures }
              : {}),
            reflectorTotalLatencyMs: ctx.reflectionState.reflectorTotalLatencyMs,
          }
        : {}
    ),
    ...(ctx.reflectionState.emittedRecoveryEvents.length > 0
      ? {
          metaRecoveryEvents: structuredClone(ctx.reflectionState.emittedRecoveryEvents),
        }
      : {}),
    memoryLedgerSnapshot: ctx.memoryLedger,
    placeMemorySnapshot: ctx.placeMemory,
    timelineMemorySnapshot: ctx.timelineMemory,
    metaBranchMemorySnapshot: ctx.metaBranchMemory,
    leadLedgerSnapshot: ctx.timelineMemory.leadLedger,
    ...(isV32Session && ctx.crossEpisodeMemoryMode !== 'off' && ctx.crossEpisodePriors
      ? { crossEpisodePriorsSnapshot: structuredClone(ctx.crossEpisodePriors) }
      : {}),
    ...(ctx.persistentRuleCandidates.length > 0
      ? { persistentRuleCandidates: structuredClone(ctx.persistentRuleCandidates) }
      : {}),
    ...(Object.keys(ctx.verificationProofs).length > 0
      ? { verificationProofs: structuredClone(ctx.verificationProofs) }
      : {}),
    ...(Object.keys(ctx.historicalVerificationProofs).length > 0
      ? { historicalVerificationProofs: structuredClone(ctx.historicalVerificationProofs) }
      : {}),
    ...(Object.keys(ctx.sessionVerificationProofs).length > 0
      ? { sessionVerificationProofs: structuredClone(ctx.sessionVerificationProofs) }
      : {}),
    ...(ctx.unverifiedHypothesisIds.size > 0
      ? { unverifiedHypothesisIds: [...ctx.unverifiedHypothesisIds] }
      : {}),
    ...(ctx.revokedHypothesisIds.size > 0
      ? { revokedHypothesisIds: [...ctx.revokedHypothesisIds] }
      : {}),
    ...(ctx.knownExternalHypothesisIds.size > 0
      ? { knownExternalHypothesisIds: [...ctx.knownExternalHypothesisIds] }
      : {}),
    ...(ctx.revokedProofIds.size > 0
      ? { revokedProofIds: [...ctx.revokedProofIds] }
      : {}),
    ...(ctx.revokedTimelineEpochs.size > 0
      ? { revokedTimelineEpochs: [...ctx.revokedTimelineEpochs] }
      : {}),
    ...(ctx.trustedDispatchReceiptRefs.size > 0
      ? { trustedDispatchReceiptRefs: [...ctx.trustedDispatchReceiptRefs] }
      : {}),
    ...(ctx.trustedObservationEvidenceRefs.size > 0
      ? { trustedObservationEvidenceRefs: [...ctx.trustedObservationEvidenceRefs] }
      : {}),
    ...(ctx.registeredRequestIds.size > 0
      ? { trustedRequestIds: [...ctx.registeredRequestIds] }
      : {}),
    ...(ctx.resolvedObjectiveIds.size > 0
      ? { resolvedObjectiveIds: [...ctx.resolvedObjectiveIds] }
      : {}),
    ...(ctx.registeredLocalProvenanceIds.size > 0
      ? { registeredLocalProvenanceIds: [...ctx.registeredLocalProvenanceIds] }
      : {}),
    timelineId: ctx.timelineId,
    ...(ctx.campaignEnabled
      ? {
          campaignOutcome: ctx.campaignState.lastOutcome,
          campaignBudgetSnapshot: structuredClone(ctx.campaignState.campaignBudget),
          campaignStateSnapshot: structuredClone(ctx.campaignState),
          ...(recoveryCapabilityDegradedReason ? { recoveryCapabilityDegradedReason } : {}),
          ...(ctx.logisticsEnabled
            ? {
                logisticsStateSnapshot: structuredClone(ctx.logisticsState),
                ...(ctx.lastLogisticsDecision ? { lastLogisticsDecision: structuredClone(ctx.lastLogisticsDecision) } : {}),
                ...(sessionObservedLogisticsChannelIds.length > 0
                  ? { observedLogisticsChannelIds: sessionObservedLogisticsChannelIds }
                  : {}),
                ...(!hasObservedAnyLogisticsChannels
                  ? { logisticsDegradedReason: 'no_resource_channels_observed' }
                  : {}),
              }
            : {}),
          ...(ctx.epistemicSupervisor
            ? {
                epistemicSupervisorMetrics: {
                  campaignRequestsUsed: ctx.epistemicSupervisor.sandbox.getCampaignRequestsUsed(),
                  campaignCostUsed: ctx.epistemicSupervisor.sandbox.getCampaignCostUsed(),
                  activeHypothesesCount: ctx.epistemicSupervisor.sandbox.listWorldlineHypotheses().filter(
                    h => h.status === 'quarantined' || h.status === 'testing',
                  ).length,
                  verifiedProofsCount: ctx.epistemicSupervisor.sandbox.listVerificationProofs().length,
                  layerBFalsifiedCount: ctx.epistemicSupervisor.sandbox.listLayerBFalsifiedHypotheses().length,
                },
              }
            : {}),
          ...(
            ctx.finalOutcome === 'max_steps'
            && ctx.campaignState.lastOutcome !== 'budget_exhausted'
            && ctx.campaignState.campaignBudget.actionsSpent < ctx.campaignState.campaignBudget.maxActions
              ? {
                  campaignContinuationState: sealKernelContinuationSnapshot({
                    resumable: true,
                    reason: 'session_step_slice_reached',
                    domainId: effectivePersistentDomainId,
                    timelineId: ctx.timelineId,
                    remainingCampaignActions: Math.max(
                      0,
                      ctx.campaignState.campaignBudget.maxActions - ctx.campaignState.campaignBudget.actionsSpent,
                    ),
                    campaignState: {
                      ...structuredClone(ctx.campaignState),
                      verifiedPreemptorInstanceIds: [...ctx.verifiedPreemptorInstanceIds],
                    },
                    ...(ctx.logisticsEnabled ? { logisticsState: structuredClone(ctx.logisticsState) } : {}),
                    memoryLedger: structuredClone(ctx.memoryLedger),
                    placeMemory: structuredClone(ctx.placeMemory),
                    stateGraph: structuredClone(ctx.stateGraph),
                    entityTable: structuredClone(ctx.entityTable),
                    objectiveTree: structuredClone(ctx.objectiveTree),
                    skillRegistry: structuredClone(ctx.skillRegistry),
                    timelineMemory: structuredClone(ctx.timelineMemory),
                    metaBranchMemory: structuredClone(ctx.metaBranchMemory),
                    checkpoints: structuredClone(ctx.checkpoints),
                    checkpointsSaved: ctx.checkpointsSaved,
                    restoresUsed: ctx.restoresUsed,
                    assistedByRestore: ctx.assistedByRestore,
                    timelineSnapshotsBySlotId: Object.fromEntries(
                      [...ctx.timelineSnapshotsBySlotId.entries()].map(([k, v]) => [k, structuredClone(v)]),
                    ),
                    opaqueNamespace: ctx.opaqueNamespace,
                    nextOpaqueHandleSeq: { ...ctx.nextOpaqueHandleSeq },
                    issuedKernelOpaqueHandles: {
                      incident: [...ctx.registeredIncidentIds],
                      request: [...ctx.registeredRequestIds],
                      hypothesis: [...ctx.issuedKernelHypothesisHandles],
                    },
                    allocatedRequestHandles: [...ctx.allocatedRequestHandles],
                    opaqueHandleByExternalKey: Object.fromEntries(ctx.opaqueHandleByExternalKey.entries()),
                    kernelRequestRegistry: [...ctx.kernelRequestRegistry.values()].map(r => structuredClone(r)),
                    worldlineMutationSeq: ctx.worldlineMutationSeq,
                    knowledgeWriteSeq: ctx.knowledgeWriteSeq,
                    stagedExternalHypotheses: [...ctx.stagedExternalHypotheses.values()].map(s => structuredClone(s)),
                    activeExternalHypothesisIds: [...ctx.activeExternalHypothesisIds],
                    verificationProofs: structuredClone(ctx.verificationProofs),
                    historicalVerificationProofs: structuredClone(ctx.historicalVerificationProofs),
                    sessionVerificationProofs: structuredClone(ctx.sessionVerificationProofs),
                    unverifiedHypothesisIds: [...ctx.unverifiedHypothesisIds],
                    revokedHypothesisIds: [...ctx.revokedHypothesisIds],
                    knownExternalHypothesisIds: [...ctx.knownExternalHypothesisIds],
                    revokedProofIds: [...ctx.revokedProofIds],
                    revokedTimelineEpochs: [...ctx.revokedTimelineEpochs],
                    trustedDispatchReceiptRefs: [...ctx.trustedDispatchReceiptRefs],
                    trustedObservationEvidenceRefs: [...ctx.trustedObservationEvidenceRefs],
                    trustedRequestIds: [...ctx.registeredRequestIds],
                    resolvedObjectiveIds: [...ctx.resolvedObjectiveIds],
                    verifiedPreemptorGoalIds: [...ctx.verifiedPreemptorGoalIds],
                    verifiedPreemptorInstanceIds: [...ctx.verifiedPreemptorInstanceIds],
                    registeredLocalProvenanceIds: [...ctx.registeredLocalProvenanceIds],
                    campaignStepOffset: ctx.campaignStepOffset + ctx.trace.length,
                    ...(ctx.lastExternalResearchStep !== undefined ? { lastExternalResearchStep: ctx.lastExternalResearchStep } : {}),
                    ...(ctx.epistemicSupervisor || ctx.epistemicCooldownByObstacleKey.size > 0
                      ? {
                          epistemicContinuation: {
                            campaignRequestsUsed: Math.max(
                              ctx.epistemicSupervisor?.sandbox.getCampaignRequestsUsed() ?? 0,
                              ctx.campaignState.campaignBudget.externalRequestsSpent,
                            ),
                            campaignCostMicros: ctx.epistemicSupervisor?.sandbox.getCampaignCostMicros() ?? 0,
                            ...(ctx.epistemicCooldownByObstacleKey.size > 0
                              ? { cooldownByObstacleKey: Object.fromEntries(ctx.epistemicCooldownByObstacleKey.entries()) }
                              : {}),
                            ...(ctx.epistemicSandboxToOpaqueHypId.size > 0
                              ? { sandboxToOpaqueHypId: Object.fromEntries(ctx.epistemicSandboxToOpaqueHypId.entries()) }
                              : {}),
                            ...(ctx.epistemicLocalProbeGoalInstances.size > 0
                              ? { localProbeGoalInstances: Object.fromEntries(ctx.epistemicLocalProbeGoalInstances.entries()) }
                              : {}),
                          },
                        }
                      : {}),
                    ...(ctx.openImpasseIncident ? { openImpasseIncident: structuredClone(ctx.openImpasseIncident) } : {}),
                    ...(ctx.activeImpassePermit ? { activeImpassePermit: structuredClone(ctx.activeImpassePermit) } : {}),
                    goalScopedStallCounters: Object.fromEntries(
                      [...ctx.goalScopedStallCounters.entries()].map(([k, v]) => [k, { ...v }]),
                    ),
                    reflectionSnapshot: {
                      timelineEpoch: ctx.reflectionState.timelineEpoch,
                      quarantinedMemories: structuredClone(ctx.reflectionState.quarantinedMemories),
                      coolingRules: structuredClone(ctx.reflectionState.coolingRules),
                      heartbeat: structuredClone(ctx.reflectionState.heartbeat),
                      fastPressure: ctx.reflectionState.pressure.fastPressure,
                      slowPressure: ctx.reflectionState.pressure.slowPressure,
                      lastReflectionStep: ctx.reflectionState.heartbeat.lastCompletedStep,
                      reflectionsUsed: ctx.reflectionState.reflectorCallsCompleted,
                    },
                    executionClocks: {
                      plannerCalls: ctx.plannerCalls,
                      plannerFallbacks: ctx.plannerFallbacks,
                      ...(ctx.lastPlannerStep !== undefined ? { lastPlannerStep: ctx.lastPlannerStep } : {}),
                      criticCalls: ctx.criticCalls,
                      proactiveCriticCalls: ctx.proactiveCriticCalls,
                      curatorState: structuredClone(ctx.curatorState),
                      canonicalProgress: structuredClone(ctx.canonicalProgress),
                    },
                  }, effectivePersistentDomainId),
                }
              : {}
          ),
        }
      : {}),
    ...(isPromptModeV3OrNewer(tuning.promptMode)
      ? {
          stateGraphSnapshot: ctx.stateGraph,
          entityTableSnapshot: ctx.entityTable,
          objectiveTreeSnapshot: ctx.objectiveTree,
          skillRegistrySnapshot: ctx.skillRegistry,
        }
      : {}),
    ...(!ctx.campaignEnabled && ctx.logisticsEnabled
      ? {
          logisticsStateSnapshot: structuredClone(ctx.logisticsState),
          ...(ctx.lastLogisticsDecision ? { lastLogisticsDecision: structuredClone(ctx.lastLogisticsDecision) } : {}),
          ...(sessionObservedLogisticsChannelIds.length > 0
            ? { observedLogisticsChannelIds: sessionObservedLogisticsChannelIds }
            : {}),
          ...(!hasObservedAnyLogisticsChannels
            ? { logisticsDegradedReason: 'no_resource_channels_observed' }
            : {}),
        }
      : {}),
    ...(!ctx.campaignEnabled && ctx.epistemicSupervisor
      ? {
          epistemicSupervisorMetrics: {
            campaignRequestsUsed: ctx.epistemicSupervisor.sandbox.getCampaignRequestsUsed(),
            campaignCostUsed: ctx.epistemicSupervisor.sandbox.getCampaignCostUsed(),
            activeHypothesesCount: ctx.epistemicSupervisor.sandbox.listWorldlineHypotheses().filter(
              h => h.status === 'quarantined' || h.status === 'testing',
            ).length,
            verifiedProofsCount: ctx.epistemicSupervisor.sandbox.listVerificationProofs().length,
            layerBFalsifiedCount: ctx.epistemicSupervisor.sandbox.listLayerBFalsifiedHypotheses().length,
          },
        }
      : {}),
    trace: ctx.trace,
  }
  const activeSessionVerificationProofs: Record<string, KnowledgeVerificationProof> = {}
  for (const [pid, proof] of Object.entries(ctx.sessionVerificationProofs)) {
    if (ctx.revokedProofIds.has(pid) || ctx.revokedTimelineEpochs.has(proof.timelineEpoch))
      continue
    activeSessionVerificationProofs[pid] = proof
  }
  return sealKernelSessionProvenanceResult(finalResult, {
    domainId: effectivePersistentDomainId,
    timelineId: ctx.timelineId,
    registeredLocalProvenanceIds: ctx.registeredLocalProvenanceIds,
    sessionVerificationProofs: activeSessionVerificationProofs,
    historicalVerificationProofs: ctx.historicalVerificationProofs,
    unverifiedHypothesisIds: ctx.unverifiedHypothesisIds,
    knownExternalHypothesisIds: ctx.knownExternalHypothesisIds,
    revokedHypothesisIds: ctx.revokedHypothesisIds,
    revokedProofIds: ctx.revokedProofIds,
    revokedTimelineEpochs: ctx.revokedTimelineEpochs,
    trustedDispatchReceiptRefs: ctx.trustedDispatchReceiptRefs,
    trustedEvidenceRefs: ctx.trustedObservationEvidenceRefs,
    trustedRequestIds: ctx.registeredRequestIds,
    kernelRequestRegistry: ctx.kernelRequestRegistry,
    resolvedObjectiveIds: ctx.resolvedObjectiveIds,
  })
}

export const runGenericToolAgentSession = runAtomicGameAgentSession
