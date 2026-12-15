import type {
  MetaReflectionVerdict,
  RecoveryCandidatePlan,
  RecoveryOverlay,
  RecoveryPredicate,
  ReflectionPolicy,
  SemanticObservationSketch,
} from '../diagnostics/reflection/reflection-contracts'

import { normalizeTextForNgrams } from '../diagnostics/reflection/information-gain'

export function createRecoveryOverlay(params: {
  stepIndex: number
  timelineEpoch: number
  verdict: MetaReflectionVerdict
  selectedPlan: RecoveryCandidatePlan
  originSketch: SemanticObservationSketch
  recentVisualClusters: readonly string[]
  retractedMemoryKeys: readonly string[]
  counterRuleId?: string
  policy: ReflectionPolicy
}): RecoveryOverlay {
  const originFocus = params.verdict.cooledTargetHint?.focusedTarget ?? params.originSketch.focusedTarget
  const probePredicate: RecoveryPredicate | undefined = originFocus
    ? {
        kind: 'focus_moved_from',
        previousFocus: originFocus,
        hubId: params.originSketch.decisionHubId,
      }
    : undefined

  const recoveryPredicate: RecoveryPredicate = params.originSketch.interactionRole === 'decision_hub'
    ? {
        kind: 'exited_decision_hub',
        hubId: params.originSketch.decisionHubId,
      }
    : {
        kind: 'entered_distinct_visual_cluster',
        excludedClusters: [...new Set([params.originSketch.visualClusterKey, ...params.recentVisualClusters])].slice(0, 8),
      }

  return {
    overlayId: `rov-s${params.stepIndex}-e${params.timelineEpoch}`,
    createdAtStep: params.stepIndex,
    expiresAtStep: params.stepIndex + params.policy.recoveryTtlSteps,
    timelineEpoch: params.timelineEpoch,
    classification: params.verdict.classification,
    planId: params.selectedPlan.planId,
    planKind: params.selectedPlan.kind,
    hypothesis: params.verdict.recoveryHypothesis ?? params.selectedPlan.description,
    originHubId: params.originSketch.decisionHubId,
    originFocusedTarget: originFocus,
    originVisualClusters: [...new Set([params.originSketch.visualClusterKey, ...params.recentVisualClusters])].slice(0, 8),
    probePredicate,
    recoveryPredicate,
    stage: 'probing',
    retractedMemoryKeys: [...params.retractedMemoryKeys],
    counterRuleId: params.counterRuleId,
  }
}

export function evaluateRecoveryPredicate(
  predicate: RecoveryPredicate,
  afterSketch: SemanticObservationSketch,
  hasCertifiedMilestone: boolean,
): boolean {
  if (hasCertifiedMilestone)
    return true
  switch (predicate.kind) {
    case 'focus_moved_from': {
      if (afterSketch.interactionRole !== 'decision_hub')
        return false
      if (!afterSketch.focusedTarget)
        return false
      return normalizeTextForNgrams(afterSketch.focusedTarget) !== normalizeTextForNgrams(predicate.previousFocus)
    }
    case 'exited_decision_hub': {
      // Bare modal/dialogue feedback popup does NOT count as exiting the hub into a new branch!
      if (afterSketch.interactionRole === 'modal_prompt' || afterSketch.interactionRole === 'dialogue_advance')
        return false
      return afterSketch.decisionHubId !== predicate.hubId
    }
    case 'entered_distinct_visual_cluster': {
      if (afterSketch.isDarkFrame)
        return false
      return !predicate.excludedClusters.includes(afterSketch.visualClusterKey)
    }
    case 'verified_milestone_delta': {
      if (predicate.baselineScore !== undefined && afterSketch.objectiveScore !== undefined)
        return afterSketch.objectiveScore > predicate.baselineScore
      return false
    }
  }
}

/**
 * Advances non-destructive `RecoveryOverlay` lifecycle across `probing -> probe_succeeded ->
 * alternative_branch_entered -> recovered` (or `expired / invalidated`), never mistaking bare
 * `surface_changed` or a rejection popup for true recovery.
 */
export function advanceRecoveryOverlayOnStep(params: {
  overlay: RecoveryOverlay
  afterSketch: SemanticObservationSketch
  stepIndex: number
  timelineEpoch: number
  hasCertifiedMilestone: boolean
  expectationContradicted: boolean
}): {
  overlay: RecoveryOverlay
  isActive: boolean
} {
  const { overlay } = params
  if (overlay.timelineEpoch !== params.timelineEpoch) {
    return {
      overlay: { ...overlay, stage: 'invalidated' },
      isActive: false,
    }
  }

  if (params.hasCertifiedMilestone) {
    return {
      overlay: { ...overlay, stage: 'recovered' },
      isActive: false,
    }
  }

  let nextStage = overlay.stage
  if (
    overlay.probePredicate
    && (nextStage === 'probing')
    && evaluateRecoveryPredicate(overlay.probePredicate, params.afterSketch, false)
  ) {
    nextStage = 'probe_succeeded'
  }

  if (!params.expectationContradicted && evaluateRecoveryPredicate(overlay.recoveryPredicate, params.afterSketch, false)) {
    if (nextStage === 'alternative_branch_entered') {
      return {
        overlay: { ...overlay, stage: 'recovered' },
        isActive: false,
      }
    }
    nextStage = 'alternative_branch_entered'
  }

  if (params.stepIndex >= overlay.expiresAtStep) {
    return {
      overlay: {
        ...overlay,
        stage: nextStage === 'alternative_branch_entered' ? 'recovered' : 'expired',
      },
      isActive: false,
    }
  }

  return {
    overlay: {
      ...overlay,
      stage: nextStage,
    },
    isActive: true,
  }
}

export function formatRecoveryOverlayInSlot(overlay: RecoveryOverlay, currentStep: number): string {
  const total = Math.max(1, overlay.expiresAtStep - overlay.createdAtStep + 1)
  const remaining = Math.min(total, Math.max(1, overlay.expiresAtStep - currentStep + 1))
  const avoidPart = overlay.originFocusedTarget
    ? ` | Blocked option at hub: "${overlay.originFocusedTarget}" (move cursor or select a different option first)`
    : ''
  return `[Meta-Recovery Directive (${remaining}/${total} steps left, stage=${overlay.stage}, plan=${overlay.planId})]: ${overlay.hypothesis}${avoidPart}`
}
