export type AgentDiagnosticLayer
  = | 'perception'
    | 'state'
    | 'strategy'
    | 'tool'
    | 'executor'
    | 'orchestrator'
    | 'provider'
    | 'environment'

export type AgentDiagnosticTriggerKind
  = | 'no_action_stall'
    | 'task_budget_exhausted'
    | 'task_oscillation_no_progress'
    | 'repeated_action_no_progress'
    | 'loop_no_progress'
    | 'unexpected_effect'
    | 'boundary_suppression_loop'
    | 'state_conflict'
    | 'provider_unavailable'
    | 'strategic_regression'

export interface AgentDiagnosticTrigger {
  triggerId: string
  kind: AgentDiagnosticTriggerKind
  frameId: string
  count: number
  summary: string
  /** All task-owner, full-task, and action signatures observed in the trigger window. */
  approachSignatures: string[]
  evidenceRefs: string[]
}

export interface AgentDiagnosticHypothesis {
  hypothesisId: string
  layer: AgentDiagnosticLayer
  claim: string
  confidence: number
  evidenceRefs: string[]
  falsificationCheck: string
  recommendedCheck: string
}

/**
 * Advisory root-cause analysis. Guides changed-approach recovery without
 * directly mutating canonical game state or bypassing tool receipts.
 */
export interface AgentDiagnosticAssessment {
  diagnosisId: string
  timelineId: string
  frameId: string
  basedOnStateRevision: number
  status: 'open' | 'checking' | 'resolved' | 'inconclusive'
  /**
   * Optional surface or visual-place scope where the failure occurred.
   * When the agent genuinely transitions out of this scope (for example to a
   * distinct visual place anchor after a scene transition), position-local
   * movement/control blocks can be released cleanly without poisoning the new area.
   */
  surfaceScope?: string
  trigger: AgentDiagnosticTrigger
  primaryLayer: AgentDiagnosticLayer
  hypotheses: AgentDiagnosticHypothesis[]
  ruledOutHypothesisIds: string[]
  failedApproachSignatures: string[]
  correctionRequirements: string[]
  retryBudget: number
  evidenceRefs: string[]
}

export interface AgentDecisionAudit {
  diagnosisId: string
  acknowledgedHypothesisId: string
  changedApproach: boolean
  correctionSummary: string
  verificationPlan: string[]
}
