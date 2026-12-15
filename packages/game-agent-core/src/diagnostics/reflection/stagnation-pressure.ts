import type {
  MetaStepEvidence,
  ReflectionPolicy,
  StagnationPressureSnapshot,
  StrategyWriteAttemptRecord,
  WindowStagnationMetrics,
} from './reflection-contracts'

import {
  computeHexHammingDistance,
  computeWindowInformationGain,
  normalizeTextForNgrams,
} from './information-gain'
import { areSketchesSameDecisionHub } from './temporal-evidence'

function areVisualStatesFuzzyMatch(a: MetaStepEvidence['before'], b: MetaStepEvidence['before']): boolean {
  if (a.interactionRole !== b.interactionRole)
    return false
  if (a.interactionRole === 'decision_hub')
    return areSketchesSameDecisionHub(a, b)
  if (a.visualClusterKey === b.visualClusterKey)
    return true
  if (a.pHash && b.pHash && computeHexHammingDistance(a.pHash, b.pHash) <= 6)
    return true
  return false
}

function areTransitionEdgesFuzzyMatch(a: MetaStepEvidence, b: MetaStepEvidence): boolean {
  if (a.expectation.actionSignature !== b.expectation.actionSignature)
    return false
  return areVisualStatesFuzzyMatch(a.before, b.before) && areVisualStatesFuzzyMatch(a.after, b.after)
}

function computeFuzzyEdgeRecurrence(
  evidences: readonly MetaStepEvidence[],
  maxLoopPeriod: number,
): {
  recurrence: number
  detectedPeriod?: number
  cycleHubStep?: number
  cycleFeedbackStep?: number
  cycleReturnStep?: number
} {
  const n = evidences.length
  if (n < 4)
    return { recurrence: 0 }

  const maxP = Math.min(maxLoopPeriod, Math.floor(n / 2))
  let bestPeriodicScore = 0
  let bestPeriod: number | undefined

  for (let p = 1; p <= maxP; p++) {
    let matches = 0
    let comparisons = 0
    for (let i = p; i < n; i++) {
      comparisons += 1
      if (areTransitionEdgesFuzzyMatch(evidences[i]!, evidences[i - p]!))
        matches += 1
    }
    const score = comparisons > 0 ? matches / comparisons : 0
    // Slight tie-break toward smaller fundamental period (so p=2 beats harmonic p=4/6)
    if (score > bestPeriodicScore + 0.03 || (bestPeriod === undefined && score >= 0.45)) {
      bestPeriodicScore = score
      if (score >= 0.45)
        bestPeriod = p
    }
  }

  // Also measure non-strictly-periodic edge multiset repetition (e.g. occasional tool call / wait inserted inside a loop)
  let repeatedEdges = 0
  for (let i = 0; i < n; i++) {
    let seenElsewhere = false
    for (let j = 0; j < n; j++) {
      if (i === j)
        continue
      if (areTransitionEdgesFuzzyMatch(evidences[i]!, evidences[j]!)) {
        seenElsewhere = true
        break
      }
    }
    if (seenElsewhere)
      repeatedEdges += 1
  }
  const hasMilestone = evidences.some(ev => Boolean(ev.certifiedMilestone))
  const multisetRecurrence = hasMilestone ? (repeatedEdges / n) * 0.5 : (repeatedEdges / n) * 0.88
  const recurrence = Math.max(0, Math.min(1, Math.max(bestPeriodicScore, multisetRecurrence)))

  // Extract representative causal cycle steps `[hub -> feedback -> return to hub]` when genuinely traversed
  let cycleHubStep: number | undefined
  let cycleFeedbackStep: number | undefined
  let cycleReturnStep: number | undefined
  for (let i = Math.max(0, n - 8); i < n - 1; i++) {
    const first = evidences[i]!
    const second = evidences[i + 1]!
    const enteredDistinctFeedbackPhase = !areSketchesSameDecisionHub(first.before, first.after)
      || second.expectation.intent === 'dismiss_feedback'
    if (
      first.before.interactionRole === 'decision_hub'
      && first.expectation.intent === 'branch_selection'
      && enteredDistinctFeedbackPhase
      && (first.outcome.expectationStatus === 'contradicted' || second.expectation.intent === 'dismiss_feedback' || second.after.interactionRole === 'decision_hub')
      && areSketchesSameDecisionHub(first.before, second.after)
    ) {
      cycleHubStep = first.stepIndex
      cycleFeedbackStep = first.stepIndex
      cycleReturnStep = second.stepIndex
    }
  }

  return {
    recurrence: Number(recurrence.toFixed(4)),
    detectedPeriod: bestPeriod,
    cycleHubStep,
    cycleFeedbackStep,
    cycleReturnStep,
  }
}

function computeDominantActionRatio(evidences: readonly MetaStepEvidence[]): {
  ratio: number
  topSignature?: string
} {
  if (evidences.length === 0)
    return { ratio: 0 }

  // Focus on decision/exploratory steps when available so alternating `confirm@hub` + `dismiss@popup`
  // does not cap hub branch-selection dominance at 0.50.
  const decisionSubset = evidences.filter(ev => ev.expectation.intent !== 'dismiss_feedback')
  const pool = decisionSubset.length >= 2 ? decisionSubset : evidences

  const counts = new Map<string, number>()
  let maxCount = 0
  let topSignature: string | undefined
  for (const ev of pool) {
    const sig = ev.expectation.actionSignature
    const next = (counts.get(sig) ?? 0) + 1
    counts.set(sig, next)
    if (next > maxCount) {
      maxCount = next
      topSignature = sig
    }
  }

  return {
    ratio: Number((maxCount / pool.length).toFixed(4)),
    topSignature,
  }
}

/**
 * Computes Simpson strategy-memory concentration `B_W in [0, 1]` across all write attempts
 * in `[minStep..maxStep]` (including deduplicated/blocked echo-chamber writes):
 *   simpson = sum_j n_j(n_j - 1) / (N(N - 1))
 * Scaled by `min(1, N / 4)` so 2 isolated writes do not saturate `1.0`, while >= 4 repeated
 * single-cluster writes approach `1.0`.
 */
export function computeBeliefConcentration(
  writeAttempts: readonly StrategyWriteAttemptRecord[],
): { concentration: number, topClusterId?: string } {
  const N = writeAttempts.length
  if (N < 2)
    return { concentration: 0 }

  const clusterCounts = new Map<string, number>()
  let topClusterId: string | undefined
  let maxCount = 0
  for (const rec of writeAttempts) {
    const c = (clusterCounts.get(rec.clusterId) ?? 0) + 1
    clusterCounts.set(rec.clusterId, c)
    if (c > maxCount) {
      maxCount = c
      topClusterId = rec.clusterId
    }
  }

  let numerator = 0
  for (const n_j of clusterCounts.values())
    numerator += n_j * (n_j - 1)

  const simpson = numerator / (N * (N - 1))
  const volumeScale = Math.min(1, N / 4)
  return {
    concentration: Number((simpson * volumeScale).toFixed(4)),
    topClusterId,
  }
}

/**
 * Intent-separated falsification rate:
 *   F_W = n_contradicted / (n_contradicted + n_satisfied_non_dismiss + 2)
 * Popup dismissals (`dismiss_feedback`) are excluded from `n_satisfied_non_dismiss`
 * so closing an error dialog never dilutes falsification of the decision branch!
 */
export function computeIntentSeparatedFalsificationRate(
  evidences: readonly MetaStepEvidence[],
): number {
  let contradicted = 0
  let satisfiedDecision = 0
  for (const ev of evidences) {
    if (ev.outcome.expectationStatus === 'contradicted') {
      contradicted += 1
    }
    else if (
      ev.outcome.expectationStatus === 'satisfied'
      && ev.expectation.intent !== 'dismiss_feedback'
    ) {
      // Only count as genuine satisfied decision when it isn't pure repetitive zero-novelty noise
      const hasText = normalizeTextForNgrams(ev.after.reliableText).length >= 3
      if (ev.outcome.netProgress === 'verified' || !hasText || ev.textNovelty >= 0.30)
        satisfiedDecision += 1
    }
  }
  return Number((contradicted / (contradicted + satisfiedDecision + 2)).toFixed(4))
}

/**
 * Updates Dual-EWMA stagnation pressure (`P_t^fast`, `P_t^slow`) across `W in {12, 24, 48}`.
 * Strictly invariant: NO single-step signal (`uiChanged`, `canonicalProgress`, or 1-frame OCR jitter)
 * ever hard-resets `fastPressure` or `slowPressure` to zero.
 */
export function updateStagnationPressure(params: {
  ringBuffer: readonly MetaStepEvidence[]
  writeAttempts: readonly StrategyWriteAttemptRecord[]
  timelineEpoch: number
  prevFastPressure: number
  prevSlowPressure: number
  policy: ReflectionPolicy
}): StagnationPressureSnapshot {
  const epochEvidences = params.ringBuffer.filter(ev => ev.timelineEpoch === params.timelineEpoch)
  const latestStep = epochEvidences.at(-1)?.stepIndex ?? 0

  const windows: WindowStagnationMetrics[] = []
  let maxStepScore = 0
  let dominantPeriod: number | undefined
  let topRepeatedActionSignature: string | undefined
  let topDominantBeliefClusterId: string | undefined
  let causalLoopFrames: StagnationPressureSnapshot['causalLoopFrames']

  for (const windowSize of params.policy.windows) {
    const slice = epochEvidences.slice(-windowSize)
    if (slice.length === 0)
      continue
    const minStep = slice[0]!.stepIndex
    const windowWrites = params.writeAttempts.filter(w =>
      w.timelineEpoch === params.timelineEpoch && w.stepIndex >= minStep && w.stepIndex <= latestStep,
    )

    const gain = computeWindowInformationGain(slice)
    const rec = computeFuzzyEdgeRecurrence(slice, params.policy.maxLoopPeriod)
    const dom = computeDominantActionRatio(slice)
    const bel = computeBeliefConcentration(windowWrites)
    const fals = computeIntentSeparatedFalsificationRate(slice)

    const loopStagnation = rec.recurrence
      * (0.70 + 0.15 * dom.ratio + 0.15 * bel.concentration)
      * (1 - gain.combinedGain)
    const rawWindowScore = Math.max(fals, loopStagnation)
    // Warm-up damping for tiny initial prefixes (< 4 steps) so Step 1-2 doesn't spike prematurely
    const sampleScale = Math.min(1, slice.length / 4)
    const windowScore = Number((Math.max(0, Math.min(1, rawWindowScore * sampleScale))).toFixed(4))

    windows.push({
      windowSize,
      sampleCount: slice.length,
      textGain: gain.textGain,
      effectiveVisualClusters: gain.effectiveVisualClusters,
      combinedGain: gain.combinedGain,
      edgeRecurrence: rec.recurrence,
      detectedPeriod: rec.detectedPeriod,
      cycleHubStep: rec.cycleHubStep,
      cycleFeedbackStep: rec.cycleFeedbackStep,
      cycleReturnStep: rec.cycleReturnStep,
      dominantActionRatio: dom.ratio,
      beliefConcentration: bel.concentration,
      falsificationRate: fals,
      windowScore,
    })

    if (windowScore >= maxStepScore) {
      maxStepScore = windowScore
      if (rec.detectedPeriod !== undefined)
        dominantPeriod = rec.detectedPeriod
      if (dom.topSignature)
        topRepeatedActionSignature = dom.topSignature
      if (bel.topClusterId)
        topDominantBeliefClusterId = bel.topClusterId
    }
    if (!causalLoopFrames && rec.cycleHubStep !== undefined && rec.cycleFeedbackStep !== undefined && rec.cycleReturnStep !== undefined) {
      causalLoopFrames = {
        hubStep: rec.cycleHubStep,
        feedbackStep: rec.cycleFeedbackStep,
        returnStep: rec.cycleReturnStep,
        currentStep: latestStep,
      }
    }
  }

  const fastPressure = Number((
    params.policy.fastDecay * params.prevFastPressure
    + (1 - params.policy.fastDecay) * maxStepScore
  ).toFixed(4))
  const slowPressure = Number((
    params.policy.slowDecay * params.prevSlowPressure
    + (1 - params.policy.slowDecay) * maxStepScore
  ).toFixed(4))

  return {
    stepScore: Number(maxStepScore.toFixed(4)),
    fastPressure,
    slowPressure,
    windows,
    dominantPeriod,
    topRepeatedActionSignature,
    topDominantBeliefClusterId,
    causalLoopFrames,
  }
}
