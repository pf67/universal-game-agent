import type { RunPolicy } from '../contracts/knowledge-pack'
import type { AtomicSurfaceObservation, OfflineEvaluatedState } from '../contracts/surface'
import type { CompletionSource } from '../contracts/trace'
import type { CampaignBudgetState, CampaignOutcome } from './campaign-contracts'

export type CampaignRecoveryDirective
  = | 'continue_in_place'
    | 'restore_recovery_checkpoint'
    | 'verify_clear_candidate'
    | 'terminate_campaign'

export type CampaignFailureKind = 'recoverable_defeat' | 'branch_bad_end' | 'run_failed'

export interface CampaignTerminalClassification {
  outcome: CampaignOutcome
  grantsPositiveProgress: boolean
  shouldTerminateCampaign: boolean
  directive: CampaignRecoveryDirective
  reason: string
  /**
   * Preserves the underlying failure fact even when `outcome` becomes `'budget_exhausted'`
   * on the final campaign budget action (`M13-1-R4 P0-04A`).
   */
  detectedFailureTransition: boolean
  failureKind?: CampaignFailureKind
}

export interface ClassifyCampaignTerminalInput {
  observationAfter: AtomicSurfaceObservation
  evalAfter?: OfflineEvaluatedState
  verificationCompleted?: boolean
  verificationTerminalOutcome?: 'win' | 'loss' | 'draw' | 'completed' | 'completed_provisional'
  completionSource?: CompletionSource | 'model_self_claim'
  modelSelfClaimedAchieved?: boolean
  runPolicy: RunPolicy
  campaignBudget?: CampaignBudgetState
  hasRecoveryCheckpoint?: boolean
  pendingClearCandidate?: boolean
  /**
   * Domain-agnostic causal defeat-respawn signal: e.g. survival resource channel hit 0
   * followed by automatic relocation to a previously visited safe anchor / hub while
   * interactive movement/controls remain live (`I2 = 0`, zero game-specific strings).
   */
  defeatRespawnDetected?: boolean
  relocatedToKnownSafeAnchorOnLoss?: boolean
}

const DEAD_END_ONLY_CONTROL_LABEL_RE = /^(?:retry|restart|try\s*again|load(?:\s*game|\s*save)?|title(?:\s*screen)?|main\s*menu|return\s*to\s*(?:title|menu)|back\s*to\s*(?:title|menu)|quit(?:\s*game)?|exit(?:\s*game)?|new\s*game|give\s*up|game\s*over|重试|重新开始|再试一次|读取存档|读档|返回标题|回到标题|标题画面|主菜单|返回主菜单|退出(?:游戏)?|新游戏|放弃)$/iu

export function surfaceRetainsLiveGameplayControls(obs: AtomicSurfaceObservation): boolean {
  if (obs.frameMetrics?.isDarkFrame)
    return false
  const enabledNonNav = obs.elements.filter(el => !el.disabled && !el.inNavigation && el.tag !== 'canvas')
  if (enabledNonNav.length > 0) {
    // `M13-1-R4 P1-10A`: A Game Over / Bad End screen showing only Retry / Load / Title / Quit buttons
    // does NOT retain live gameplay control and must NEVER misclassify a Bad End as `recoverable_defeat`!
    const playableControls = enabledNonNav.filter((el) => {
      const label = (el.name || el.description || '').trim()
      if (!label)
        return true
      return !DEAD_END_ONLY_CONTROL_LABEL_RE.test(label)
    })
    return playableControls.length > 0
  }
  if (obs.availableKeys && obs.availableKeys.length > 0)
    return true
  return false
}

/**
 * Classifies step-level terminal / defeat / provisional-clear signals into campaign-scoped
 * `CampaignOutcome` decisions (`M13-1` §4.6 & `F6`):
 * - `recoverable_defeat` (party wipe / auto-respawn back to safe hub): `grantsPositiveProgress = false`
 *   (even when visual/scene jump is large!) and `shouldTerminateCampaign = false`.
 * - `branch_bad_end` (narrative / choice dead-end): `grantsPositiveProgress = false`; triggers
 *   `restore_recovery_checkpoint` instead of killing the campaign whenever `runPolicy.checkpoint !== 'forbidden'`
 *   and a recovery checkpoint exists.
 * - `completed_provisional` or model self-claim NEVER counts as `clear_verified` (at most `clear_candidate`).
 */
export function classifyCampaignTerminalTransition(
  input: ClassifyCampaignTerminalInput,
): CampaignTerminalClassification {
  const {
    observationAfter,
    evalAfter,
    verificationCompleted,
    verificationTerminalOutcome,
    completionSource,
    modelSelfClaimedAchieved,
    runPolicy,
    campaignBudget,
    hasRecoveryCheckpoint,
    pendingClearCandidate,
    defeatRespawnDetected,
    relocatedToKnownSafeAnchorOnLoss,
  } = input

  const budgetExhausted = Boolean(campaignBudget && campaignBudget.actionsSpent >= campaignBudget.maxActions)

  // 1. Explicit failure signals MUST take priority over any conflicting completion claims (`M13-1-R2 P0-04`),
  //    and ALL respawn paths (`defeatRespawnDetected` AND `relocatedToKnownSafeAnchorOnLoss`) MUST retain live
  //    non-dead-end gameplay controls (`M13-1-R5 P1-10 A`)!
  const rawLossSignal = evalAfter?.terminalOutcome === 'loss' || verificationTerminalOutcome === 'loss'
  const retainsLiveGameplay = surfaceRetainsLiveGameplayControls(observationAfter)
  if (
    retainsLiveGameplay
    && (
      defeatRespawnDetected
      || (rawLossSignal && relocatedToKnownSafeAnchorOnLoss)
    )
  ) {
    if (budgetExhausted) {
      return {
        outcome: 'budget_exhausted',
        grantsPositiveProgress: false,
        shouldTerminateCampaign: true,
        directive: 'terminate_campaign',
        reason: `Campaign action budget exhausted (${campaignBudget!.actionsSpent}/${campaignBudget!.maxActions}) on defeat transition.`,
        detectedFailureTransition: true,
        failureKind: 'recoverable_defeat',
      }
    }
    const preferRestore = runPolicy.checkpoint === 'exploration' && Boolean(hasRecoveryCheckpoint)
    return {
      outcome: 'recoverable_defeat',
      grantsPositiveProgress: false,
      shouldTerminateCampaign: false,
      directive: preferRestore ? 'restore_recovery_checkpoint' : 'continue_in_place',
      reason: 'Party/unit defeat relocated to live recovery anchor; zero positive progress awarded and campaign continues.',
      detectedFailureTransition: true,
      failureKind: 'recoverable_defeat',
    }
  }

  // 2. Branch Bad End / Game Over screen (`branch_bad_end` vs `run_failed`)
  if (rawLossSignal) {
    const canRecoverViaCheckpoint = runPolicy.checkpoint !== 'forbidden' && Boolean(hasRecoveryCheckpoint)
    const underlyingFailureKind: CampaignFailureKind = canRecoverViaCheckpoint ? 'branch_bad_end' : 'run_failed'
    if (budgetExhausted) {
      return {
        outcome: 'budget_exhausted',
        grantsPositiveProgress: false,
        shouldTerminateCampaign: true,
        directive: 'terminate_campaign',
        reason: `Campaign action budget exhausted (${campaignBudget!.actionsSpent}/${campaignBudget!.maxActions}) before checkpoint recovery.`,
        detectedFailureTransition: true,
        failureKind: underlyingFailureKind,
      }
    }
    if (canRecoverViaCheckpoint) {
      return {
        outcome: 'branch_bad_end',
        grantsPositiveProgress: false,
        shouldTerminateCampaign: false,
        directive: 'restore_recovery_checkpoint',
        reason: 'Terminal loss/bad-end branch detected; recovering from saved checkpoint while retaining Layer B failure memory.',
        detectedFailureTransition: true,
        failureKind: 'branch_bad_end',
      }
    }
    return {
      outcome: 'run_failed',
      grantsPositiveProgress: false,
      shouldTerminateCampaign: true,
      directive: 'terminate_campaign',
      reason: 'Terminal loss reached with no permitted recovery checkpoint.',
      detectedFailureTransition: true,
      failureKind: 'run_failed',
    }
  }

  // 3. Authoritative world-verified clear (`clear_verified`) — NEVER maps unknown/provisional terminal to win!
  const hasEvaluatorWorldClear = evalAfter?.isTerminal === true
    && (evalAfter.terminalOutcome === 'win' || evalAfter.terminalOutcome === 'completed')
  const hasVerifiedCriticClear = verificationCompleted === true
    && (verificationTerminalOutcome === 'win' || verificationTerminalOutcome === 'completed')
    && completionSource !== 'model_self_claim'
  if (hasEvaluatorWorldClear || hasVerifiedCriticClear) {
    return {
      outcome: 'clear_verified',
      grantsPositiveProgress: true,
      shouldTerminateCampaign: true,
      directive: 'terminate_campaign',
      reason: 'Campaign clear verified by independent world state evidence.',
      detectedFailureTransition: false,
    }
  }

  // 4. Monotonic campaign action budget check MUST run BEFORE approving `clear_candidate` or `in_progress` continuation (`M13-1-R2 P1-04`)!
  if (budgetExhausted) {
    return {
      outcome: 'budget_exhausted',
      grantsPositiveProgress: false,
      shouldTerminateCampaign: true,
      directive: 'terminate_campaign',
      reason: `Campaign action budget exhausted (${campaignBudget!.actionsSpent}/${campaignBudget!.maxActions}).`,
      detectedFailureTransition: false,
    }
  }

  // 5. Provisional, unknown-terminal, self-claimed, or sticky pending clear candidate stays `clear_candidate` (`P0-04`)
  if (
    pendingClearCandidate
    || verificationTerminalOutcome === 'completed_provisional'
    || (evalAfter?.isTerminal === true && evalAfter.terminalOutcome === undefined)
    || modelSelfClaimedAchieved
    || (verificationCompleted && completionSource === 'model_self_claim')
  ) {
    return {
      outcome: 'clear_candidate',
      grantsPositiveProgress: false,
      shouldTerminateCampaign: false,
      directive: 'verify_clear_candidate',
      reason: 'Provisional or unverified completion signal requires independent world verification before counting as verified campaign clear.',
      detectedFailureTransition: false,
    }
  }

  return {
    outcome: 'in_progress',
    grantsPositiveProgress: false,
    shouldTerminateCampaign: false,
    directive: 'continue_in_place',
    reason: 'Campaign active and in progress.',
    detectedFailureTransition: false,
  }
}
