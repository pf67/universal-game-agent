import type {
  AgentRuntimeComponentManifest,
  AgentRuntimeComponentRegistry,
} from '../registry/component-registry'

export type DomainExecutionTier
  = | 'short_circuit'
    | 'specialized'
    | 'tier1_direct'
    | 'tier2_escalated'
    | 'tier3_planner'

export type DomainCompletionPolicy = 'reach-goal' | 'round-trip'

export type DomainTaskScope = 'direct_local' | 'long_horizon'

export type DomainGoalStatus = 'in_progress' | 'achieved' | 'need_long_horizon'

export interface DomainEscalationTrigger {
  kind: string
  mode: 'reactive' | 'proactive'
  detail: string
  recentActionSummaries: string[]
  evidenceRefs?: string[]
}

export interface DomainActionProposalBase<TAction = unknown> {
  goalStatus: DomainGoalStatus
  action: TAction
  rationale: string
  targetEvidence?: string
  approachSignature?: string
}

export interface DomainStepReceiptBase {
  stepIndex: number
  executedTier: DomainExecutionTier
  parsedOk: boolean
  verifiedProgress: boolean
  escalationMode?: 'reactive' | 'proactive'
  stateRevisionBefore?: string | number
  stateRevisionAfter?: string | number
  llmCalls?: number
  toolCalls?: number
  thinkingUsed?: boolean
  latencyMs?: number
  error?: string
}

export interface DomainTieredTask {
  taskId: string
  goal: string
  completionPolicy?: DomainCompletionPolicy
  scope?: DomainTaskScope
  maxTier2Escalations?: number
  stallThreshold?: number
  allowTier3Fallback?: boolean
}

export interface RecordedDomainTierStep<TProposal, TReceipt> {
  proposal: TProposal
  receipt: TReceipt
}

export interface DomainTieredOrchestratorState<TProposal, TReceipt, TMemory> {
  domainId: string
  task: Required<Pick<
    DomainTieredTask,
    'taskId' | 'goal' | 'completionPolicy' | 'scope' | 'maxTier2Escalations' | 'stallThreshold' | 'allowTier3Fallback'
  >>
  status: 'active' | 'completed' | 'escalated'
  phase: 'execute' | 'return' | 'complete'
  tier3Active: boolean
  consecutiveReactiveTier2Count: number
  totalShortCircuits: number
  totalTier1Calls: number
  totalTier2Escalations: number
  proactiveTier2Escalations: number
  reactiveTier2Escalations: number
  hasEffectiveProgress: boolean
  history: RecordedDomainTierStep<TProposal, TReceipt>[]
  memory: TMemory
}

export interface DomainTierRoutingDecision<TProposal> {
  tier: DomainExecutionTier
  enableThinking: boolean
  trigger?: DomainEscalationTrigger
  shortCircuitProposal?: TProposal
  reason: string
}

export interface TieredDomainAdapter<
  TObservation,
  TAction,
  TProposal extends DomainActionProposalBase<TAction>,
  TReceipt extends DomainStepReceiptBase,
  TMemory,
> {
  domainId: string
  createInitialMemory: () => TMemory
  selectShortCircuit?: (
    state: DomainTieredOrchestratorState<TProposal, TReceipt, TMemory>,
    observation: TObservation,
  ) => { proposal: TProposal, reason: string } | undefined
  needsSpecialized?: (
    state: DomainTieredOrchestratorState<TProposal, TReceipt, TMemory>,
    observation: TObservation,
  ) => { reason: string } | undefined
  detectEscalation: (
    state: DomainTieredOrchestratorState<TProposal, TReceipt, TMemory>,
    observation: TObservation,
  ) => DomainEscalationTrigger | undefined
  hasEffectiveProgress: (
    state: DomainTieredOrchestratorState<TProposal, TReceipt, TMemory>,
    proposal: TProposal,
    receipt: TReceipt,
  ) => boolean
  updateMemory: (
    memory: TMemory,
    proposal: TProposal,
    receipt: TReceipt,
    observation?: TObservation,
  ) => TMemory
  summarizeMemory: (memory: TMemory) => string
}

export interface GenericDecisionComplexitySignals {
  candidateCount: number
  distinctTargetGroupCount?: number
  hasModalChoice?: boolean
  initialOrientation?: boolean
  largeVisualTransition?: boolean
  objectiveProgressRatio?: number
  opponentProgressRatio?: number
  openDiagnosisActive?: boolean
  lastStepParseFailed?: boolean
  lastStepUnexpectedEffect?: boolean
  recentActions?: string[]
}

/**
 * Domain-agnostic complexity router: triggers proactive deep thinking on modal
 * choices, multi-target branching, high-stakes progress ratios, or always-think
 * ablation baselines, and reactive thinking on parse/tool/diagnostic alerts.
 */
export function detectGenericComplexityEscalation(
  signals: GenericDecisionComplexitySignals,
  options: {
    highBranchingThreshold?: number
    highStakesRatio?: number
    alwaysThink?: boolean
  } = {},
): DomainEscalationTrigger | undefined {
  const recent = signals.recentActions ?? []

  if (signals.lastStepParseFailed) {
    return {
      kind: 'parse_failure',
      mode: 'reactive',
      detail: 'Previous model output failed structured proposal validation.',
      recentActionSummaries: recent,
    }
  }
  if (signals.lastStepUnexpectedEffect) {
    return {
      kind: 'unexpected_effect',
      mode: 'reactive',
      detail: 'Previous tool dispatch or read-only inspect reported an unexpected side effect.',
      recentActionSummaries: recent,
    }
  }
  if (signals.openDiagnosisActive) {
    return {
      kind: 'strategic_regression',
      mode: 'reactive',
      detail: 'An open structural diagnostic assessment requires strategic self-correction with changed approach.',
      recentActionSummaries: recent,
    }
  }

  if (options.alwaysThink) {
    return {
      kind: 'always_think_baseline',
      mode: 'proactive',
      detail: 'Always-think benchmark arm requires reasoning on every non-short-circuit decision.',
      recentActionSummaries: recent,
    }
  }
  if (signals.hasModalChoice) {
    return {
      kind: 'modal_choice_decision',
      mode: 'proactive',
      detail: 'A modal choice prompt (e.g. initial selection or conditional prompt) requires strategic deliberation.',
      recentActionSummaries: recent,
    }
  }
  if (signals.initialOrientation) {
    return {
      kind: 'initial_orientation',
      mode: 'proactive',
      detail: 'First step requires initial spatial/UI orientation before fast execution.',
      recentActionSummaries: recent,
    }
  }
  if (signals.largeVisualTransition) {
    return {
      kind: 'large_visual_transition',
      mode: 'proactive',
      detail: 'A large visual frame transition occurred and requires scene re-orientation.',
      recentActionSummaries: recent,
    }
  }

  const targetGroupCount = signals.distinctTargetGroupCount ?? 0
  const branchingThreshold = options.highBranchingThreshold ?? 4
  if (targetGroupCount >= 2 || signals.candidateCount >= branchingThreshold) {
    return {
      kind: 'high_branching_decision',
      mode: 'proactive',
      detail: `High strategic branching (${signals.candidateCount} candidates across ${targetGroupCount} target groups).`,
      recentActionSummaries: recent,
    }
  }

  const highStakesRatio = options.highStakesRatio ?? 0.75
  const maxRatio = Math.max(signals.objectiveProgressRatio ?? 0, signals.opponentProgressRatio ?? 0)
  if (maxRatio >= highStakesRatio) {
    return {
      kind: 'high_stakes_window',
      mode: 'proactive',
      detail: `Endgame or high-leverage progress ratio reached ${(maxRatio * 100).toFixed(0)}%.`,
      recentActionSummaries: recent,
    }
  }

  return undefined
}

export function createDomainTieredOrchestratorState<
  TObservation,
  TAction,
  TProposal extends DomainActionProposalBase<TAction>,
  TReceipt extends DomainStepReceiptBase,
  TMemory,
>(
  task: DomainTieredTask,
  adapter: TieredDomainAdapter<TObservation, TAction, TProposal, TReceipt, TMemory>,
): DomainTieredOrchestratorState<TProposal, TReceipt, TMemory> {
  return {
    domainId: adapter.domainId,
    task: {
      taskId: task.taskId,
      goal: task.goal,
      completionPolicy: task.completionPolicy ?? 'reach-goal',
      scope: task.scope ?? 'direct_local',
      maxTier2Escalations: Math.max(1, task.maxTier2Escalations ?? 3),
      stallThreshold: Math.max(2, task.stallThreshold ?? 2),
      allowTier3Fallback: task.allowTier3Fallback ?? true,
    },
    status: 'active',
    phase: 'execute',
    tier3Active: task.scope === 'long_horizon',
    consecutiveReactiveTier2Count: 0,
    totalShortCircuits: 0,
    totalTier1Calls: 0,
    totalTier2Escalations: 0,
    proactiveTier2Escalations: 0,
    reactiveTier2Escalations: 0,
    hasEffectiveProgress: false,
    history: [],
    memory: adapter.createInitialMemory(),
  }
}

export function selectDomainExecutionTier<
  TObservation,
  TAction,
  TProposal extends DomainActionProposalBase<TAction>,
  TReceipt extends DomainStepReceiptBase,
  TMemory,
>(
  state: DomainTieredOrchestratorState<TProposal, TReceipt, TMemory>,
  observation: TObservation,
  adapter: TieredDomainAdapter<TObservation, TAction, TProposal, TReceipt, TMemory>,
): DomainTierRoutingDecision<TProposal> {
  const specialized = adapter.needsSpecialized?.(state, observation)
  if (specialized) {
    return {
      tier: 'specialized',
      enableThinking: false,
      reason: specialized.reason,
    }
  }

  const shortCircuit = adapter.selectShortCircuit?.(state, observation)
  if (shortCircuit) {
    return {
      tier: 'short_circuit',
      enableThinking: false,
      shortCircuitProposal: shortCircuit.proposal,
      reason: shortCircuit.reason,
    }
  }

  if (state.tier3Active || state.task.scope === 'long_horizon') {
    return {
      tier: 'tier3_planner',
      enableThinking: false,
      reason: state.task.scope === 'long_horizon'
        ? 'Task explicitly scoped as long-horizon planning.'
        : 'Escalated to Tier 3 planner after Tier 1/2 exhaustion or need_long_horizon.',
    }
  }

  const trigger = adapter.detectEscalation(state, observation)
  if (trigger) {
    if (
      trigger.mode === 'reactive'
      && state.consecutiveReactiveTier2Count >= state.task.maxTier2Escalations
      && state.task.allowTier3Fallback
    ) {
      return {
        tier: 'tier3_planner',
        enableThinking: false,
        trigger,
        reason: `Consecutive reactive Tier 2 escalations reached limit (${state.task.maxTier2Escalations}); fallback to Tier 3 planner.`,
      }
    }

    return {
      tier: 'tier2_escalated',
      enableThinking: true,
      trigger,
      reason: `${trigger.mode === 'proactive' ? 'Proactive' : 'Reactive'} trigger (${trigger.kind}): ${trigger.detail}`,
    }
  }

  return {
    tier: 'tier1_direct',
    enableThinking: false,
    reason: 'Direct fast-path execution without upfront deliberation.',
  }
}

export function recordDomainTierStep<
  TObservation,
  TAction,
  TProposal extends DomainActionProposalBase<TAction>,
  TReceipt extends DomainStepReceiptBase,
  TMemory,
>(
  state: DomainTieredOrchestratorState<TProposal, TReceipt, TMemory>,
  proposal: TProposal,
  receipt: TReceipt,
  adapter: TieredDomainAdapter<TObservation, TAction, TProposal, TReceipt, TMemory>,
  observation?: TObservation,
): DomainTieredOrchestratorState<TProposal, TReceipt, TMemory> {
  const nextMemory = adapter.updateMemory(state.memory, proposal, receipt, observation)
  const stepMadeProgress = adapter.hasEffectiveProgress(state, proposal, receipt)
  const hasEffectiveProgress = state.hasEffectiveProgress || stepMadeProgress

  const isTier2 = receipt.executedTier === 'tier2_escalated'
  const escalationMode = receipt.escalationMode ?? 'reactive'
  const consecutiveReactiveTier2Count = receipt.verifiedProgress
    ? 0
    : (isTier2 && escalationMode === 'reactive'
        ? state.consecutiveReactiveTier2Count + 1
        : state.consecutiveReactiveTier2Count)

  let status = state.status
  let phase = state.phase
  let tier3Active = state.tier3Active

  if (proposal.goalStatus === 'need_long_horizon') {
    tier3Active = true
    status = 'escalated'
  }
  else if (
    consecutiveReactiveTier2Count >= state.task.maxTier2Escalations
    && !receipt.verifiedProgress
    && isTier2
    && escalationMode === 'reactive'
    && state.task.allowTier3Fallback
  ) {
    tier3Active = true
    status = 'escalated'
  }

  if (proposal.goalStatus === 'achieved' && hasEffectiveProgress) {
    if (state.task.completionPolicy === 'reach-goal') {
      status = 'completed'
      phase = 'complete'
    }
    else {
      status = 'active'
      phase = 'return'
    }
  }

  return {
    ...state,
    status,
    phase,
    tier3Active,
    consecutiveReactiveTier2Count,
    totalShortCircuits: state.totalShortCircuits + (receipt.executedTier === 'short_circuit' ? 1 : 0),
    totalTier1Calls: state.totalTier1Calls + (receipt.executedTier === 'tier1_direct' ? 1 : 0),
    totalTier2Escalations: state.totalTier2Escalations + (isTier2 ? 1 : 0),
    proactiveTier2Escalations: state.proactiveTier2Escalations + (isTier2 && escalationMode === 'proactive' ? 1 : 0),
    reactiveTier2Escalations: state.reactiveTier2Escalations + (isTier2 && escalationMode === 'reactive' ? 1 : 0),
    hasEffectiveProgress,
    history: [...state.history, { proposal, receipt }],
    memory: nextMemory,
  }
}

export function registerTieredDomainComponents<
  Implementation = unknown,
  Capability extends string = string,
>(
  registry: AgentRuntimeComponentRegistry<Implementation, Capability>,
  params: {
    domainId: string
    domainCapabilities?: readonly Capability[]
    domainImplementation: Implementation
    routerImplementation: Implementation
    tier1Implementation: Implementation
    tier2Implementation: Implementation
    priority?: number
  },
) {
  const priority = params.priority ?? 100
  const manifests: Array<{ manifest: AgentRuntimeComponentManifest<Capability>, implementation: Implementation }> = [
    {
      manifest: {
        componentId: `domain.${params.domainId}`,
        kind: 'domain',
        capabilities: (params.domainCapabilities?.length
          ? params.domainCapabilities
          : [`domain.${params.domainId}.play`]) as Capability[],
        inputSchemaVersion: '1',
        outputSchemaVersion: '1',
        priority,
        sideEffects: [],
        preconditions: [],
        interruptEvents: [],
      },
      implementation: params.domainImplementation,
    },
    {
      manifest: {
        componentId: `policy.${params.domainId}.tier-router`,
        kind: 'policy',
        capabilities: [`orchestration.${params.domainId}.tier-route` as Capability],
        inputSchemaVersion: '1',
        outputSchemaVersion: '1',
        priority,
        sideEffects: [],
        preconditions: [],
        interruptEvents: ['modal_opened', 'unexpected_effect'],
      },
      implementation: params.routerImplementation,
    },
    {
      manifest: {
        componentId: `executor.${params.domainId}.tier1-direct`,
        kind: 'executor',
        capabilities: [`goal.${params.domainId}.direct-execute` as Capability],
        inputSchemaVersion: '1',
        outputSchemaVersion: '1',
        priority,
        sideEffects: ['tool.commit', 'domain_memory.write'],
        preconditions: ['observation.available'],
        interruptEvents: ['stall_detected', 'unexpected_effect'],
      },
      implementation: params.tier1Implementation,
    },
    {
      manifest: {
        componentId: `executor.${params.domainId}.tier2-escalated`,
        kind: 'executor',
        capabilities: [`goal.${params.domainId}.self-correct` as Capability],
        inputSchemaVersion: '1',
        outputSchemaVersion: '1',
        priority: priority - 10,
        sideEffects: ['tool.commit', 'domain_memory.write'],
        preconditions: ['escalation.triggered'],
        interruptEvents: ['escalation_limit_reached'],
      },
      implementation: params.tier2Implementation,
    },
  ]

  for (const item of manifests)
    registry.register(item)
}
