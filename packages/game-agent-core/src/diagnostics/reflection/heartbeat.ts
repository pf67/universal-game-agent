import type { EpisodicBeatRecord } from '../../memory/memory-scopes'
import type { ObjectiveNode } from '../../objectives/objective-tree'
import type { SemanticPredicate } from '../../objectives/predicates'
import type {
  HeartbeatMode,
  ReflectionMode,
  ReflectionPolicy,
  ReflectionTriggerReason,
  StagnationPressureSnapshot,
} from './reflection-contracts'

import { computeGenericTextDigest } from '../../contracts/surface'
import { isStrongMilestonePredicate } from '../../objectives/predicates'

export interface HeartbeatTrackerState {
  lastRequestStep: number
  lastCompletedStep: number
  lastVerifiedMilestoneStep: number
  maxVerifiedObjectiveScore?: number
  certifiedMilestoneKeys: string[]
  slowProgressLeaseUntilStep: number
  calls: number
}

export function createInitialHeartbeatTrackerState(initialScore?: number): HeartbeatTrackerState {
  return {
    lastRequestStep: 0,
    lastCompletedStep: 0,
    lastVerifiedMilestoneStep: 0,
    maxVerifiedObjectiveScore: initialScore,
    certifiedMilestoneKeys: [],
    slowProgressLeaseUntilStep: 0,
    calls: 0,
  }
}

const STEP_BOUND_SUBGOAL_ID_RE = /\bauto-p[012]-[\w-]*-s\d+\b/gi

/**
 * Recursively detects weak escape/churn predicates (`M13-1-R2 P0-01`):
 * returns `true` whenever `isStrongMilestonePredicate(predicate)` is `false`
 * (i.e. `strong(any) = children.every(strong)`, `strong(all) = children.some(strong)`).
 */
export function isWeakEscapeMilestonePredicate(predicate: SemanticPredicate): boolean {
  return !isStrongMilestonePredicate(predicate)
}

/**
 * Certifies a completed `ObjectiveNode` strictly from its structured `PredicateProofNode` AST (`M13-1-R2 P0-01`):
 * - Zero string-splitting on `completionEvidence`;
 * - Empty, unknown, or unverified `completionProof` defaults to `false` (fail-closed);
 * - Mixed `any([...])` containing ANY weak escape branch is unconditionally rejected (`strong(any) = children.every(strong)`).
 */
export function isCertifiedStrongSubgoalCompletion(node: ObjectiveNode): boolean {
  if (!isStrongMilestonePredicate(node.advanceWhen))
    return false
  if (!node.completionProof || !node.completionProof.satisfied)
    return false
  return node.completionProof.strongProof === true
}

/**
 * Builds a deterministic, step-number-free semantic milestone key for an `ObjectiveNode` (`M13-1-R2 P1-06`)
 * so re-synthesizing `auto-p1-foo-s250` after `auto-p1-foo-s25` never re-awards milestone credit.
 */
export function computeSemanticSubgoalMilestoneKey(node: ObjectiveNode): string {
  const cleanId = node.objectiveId.replace(STEP_BOUND_SUBGOAL_ID_RE, '').trim().toLowerCase()
  const cleanTitle = (node.title ?? '').replace(STEP_BOUND_SUBGOAL_ID_RE, '').trim().toLowerCase().replace(/\s+/g, ' ')
  const predicateDigest = computeGenericTextDigest(`${cleanId}|${cleanTitle}|${JSON.stringify(node.advanceWhen)}`)
  return `subgoal:${predicateDigest}`
}

/**
 * Certifies ONLY authoritative macro-level breakthroughs (`certified-progress` mode).
 * Explicitly rejects weak/noisy signals (`M13-1-R2 P0-01`, `P1-06`, `P1-10`):
 * - `suppressPositiveCredit === true` (defeat, wipeout, bad-end, or maintenance-only step)
 * - `uiChanged` / `canonicalProgress` / `sceneKey` hash changes
 * - `ObjectiveTree` subgoals lacking a structured `completionProof.strongProof === true`
 * - `raw_fallback_beat` (curator failure fallback)
 * - Model self-claimed `goalStatus === 'achieved'`
 * - Duplicate firing of the same semantic milestone key across the entire campaign
 */
export function detectCertifiedMacroMilestone(params: {
  tracker: HeartbeatTrackerState
  stepIndex: number
  objectiveScoreAfter?: number
  completedSubgoalsThisStep?: readonly ObjectiveNode[]
  addedEpisodicBeatsThisStep?: readonly EpisodicBeatRecord[]
  newNonDarkLandmarkPlaceId?: string
  /**
   * Explicit hard-failure guard (`M13-1-R8 P1-10 D`): true ONLY for undispatched steps,
   * defeat/wipeout/aborted steps, or expectation contradictions. Evaluated FIRST so hard failures
   * neither award credit nor shift the silent score high-water baseline.
   */
  isHardFailure?: boolean
  suppressPositiveCredit?: boolean
  /**
   * When true (`M13-1-R6..R8 P1-10 D`, non-failure maintenance execution step), advances
   * `maxVerifiedObjectiveScore` baseline silently WITHOUT minting a `score:*` milestone,
   * even when `suppressPositiveCredit: true` is simultaneously set!
   */
  updateBaselineWithoutCredit?: boolean
}): {
  tracker: HeartbeatTrackerState
  certifiedMilestoneKey?: string
} {
  if (params.isHardFailure)
    return { tracker: params.tracker }

  if (params.updateBaselineWithoutCredit) {
    let nextBaselineScore = params.tracker.maxVerifiedObjectiveScore
    if (
      params.objectiveScoreAfter !== undefined
      && (nextBaselineScore === undefined || params.objectiveScoreAfter > nextBaselineScore)
    ) {
      nextBaselineScore = params.objectiveScoreAfter
    }
    if (nextBaselineScore !== params.tracker.maxVerifiedObjectiveScore) {
      return {
        tracker: {
          ...params.tracker,
          maxVerifiedObjectiveScore: nextBaselineScore,
        },
      }
    }
    return { tracker: params.tracker }
  }

  if (params.suppressPositiveCredit)
    return { tracker: params.tracker }

  const seen = new Set(params.tracker.certifiedMilestoneKeys)
  let nextMaxScore = params.tracker.maxVerifiedObjectiveScore
  let matchedKey: string | undefined

  if (params.objectiveScoreAfter !== undefined) {
    if (nextMaxScore === undefined) {
      nextMaxScore = params.objectiveScoreAfter
    }
    else if (params.objectiveScoreAfter > nextMaxScore) {
      const scoreKey = `score:${params.objectiveScoreAfter}`
      nextMaxScore = params.objectiveScoreAfter
      if (!seen.has(scoreKey))
        matchedKey = scoreKey
    }
  }

  if (!matchedKey && params.completedSubgoalsThisStep && params.completedSubgoalsThisStep.length > 0) {
    for (const node of params.completedSubgoalsThisStep) {
      if (!isCertifiedStrongSubgoalCompletion(node))
        continue
      const subgoalKey = computeSemanticSubgoalMilestoneKey(node)
      if (!seen.has(subgoalKey)) {
        matchedKey = subgoalKey
        break
      }
    }
  }

  if (!matchedKey && params.addedEpisodicBeatsThisStep && params.addedEpisodicBeatsThisStep.length > 0) {
    for (const beat of params.addedEpisodicBeatsThisStep) {
      if (
        beat.originGoalRole === 'maintenance'
        || beat.kind === 'raw_fallback_beat'
        || beat.beatId.includes('fallback')
        || beat.lineRange[1] < beat.lineRange[0]
      ) {
        continue
      }
      const beatDigest = computeGenericTextDigest(beat.summary.trim().toLowerCase())
      const beatKey = `beat:${beatDigest}`
      if (!seen.has(beatKey) && !seen.has(`beat:${beat.beatId}`)) {
        matchedKey = beatKey
        break
      }
    }
  }

  if (!matchedKey && params.newNonDarkLandmarkPlaceId && params.stepIndex > 1) {
    const placeKey = `landmark:${params.newNonDarkLandmarkPlaceId}`
    if (!seen.has(placeKey))
      matchedKey = placeKey
  }

  if (!matchedKey) {
    if (nextMaxScore !== params.tracker.maxVerifiedObjectiveScore) {
      return {
        tracker: {
          ...params.tracker,
          maxVerifiedObjectiveScore: nextMaxScore,
        },
      }
    }
    return { tracker: params.tracker }
  }

  const nextKeys = [...params.tracker.certifiedMilestoneKeys, matchedKey].slice(-4096)
  return {
    tracker: {
      ...params.tracker,
      lastVerifiedMilestoneStep: params.stepIndex,
      maxVerifiedObjectiveScore: nextMaxScore,
      certifiedMilestoneKeys: nextKeys,
    },
    certifiedMilestoneKey: matchedKey,
  }
}

export function evaluateReflectionTrigger(params: {
  mode: ReflectionMode
  heartbeatMode: HeartbeatMode
  policy: ReflectionPolicy
  tracker: HeartbeatTrackerState
  pressure: StagnationPressureSnapshot
  stepIndex: number
  inFlight: boolean
  inFlightStartedAtMs?: number
  nowMs?: number
}): {
  shouldTrigger: boolean
  reason?: ReflectionTriggerReason
  expiredStaleInFlight: boolean
} {
  if (params.mode === 'off')
    return { shouldTrigger: false, expiredStaleInFlight: false }

  if (params.tracker.calls >= params.policy.maxReflectionsPerSession)
    return { shouldTrigger: false, expiredStaleInFlight: false }

  const nowMs = params.nowMs ?? Date.now()
  let expiredStaleInFlight = false
  if (params.inFlight) {
    if (
      params.inFlightStartedAtMs !== undefined
      && nowMs - params.inFlightStartedAtMs > params.policy.inFlightTimeoutMs
    ) {
      expiredStaleInFlight = true
    }
    else {
      return { shouldTrigger: false, expiredStaleInFlight: false }
    }
  }

  const stepsSinceLastRequest = params.stepIndex - params.tracker.lastRequestStep
  // Allow the VERY FIRST acute pressure trigger as early as `initialPressureMinStep` (default 6)
  // so 2-step loops (`►Run <-> Cannot run!`) are caught within ~8-10 steps rather than waiting until step 18!
  // Subsequent triggers strictly obey `minReflectorIntervalSteps` (default 18).
  const minInterval = params.tracker.lastRequestStep === 0
    ? params.policy.initialPressureMinStep
    : params.policy.minReflectorIntervalSteps

  if (stepsSinceLastRequest < minInterval)
    return { shouldTrigger: false, expiredStaleInFlight }

  if (params.pressure.fastPressure >= params.policy.fastTrigger) {
    return {
      shouldTrigger: true,
      reason: 'pressure_fast',
      expiredStaleInFlight,
    }
  }

  if (params.pressure.slowPressure >= params.policy.slowTrigger) {
    return {
      shouldTrigger: true,
      reason: 'pressure_slow',
      expiredStaleInFlight,
    }
  }

  const underSlowLease = params.stepIndex <= params.tracker.slowProgressLeaseUntilStep
  const heartbeatBudget = underSlowLease
    ? params.policy.slowProgressHeartbeatSteps
    : params.policy.heartbeatSteps

  if (params.heartbeatMode === 'strict-heartbeat') {
    if (stepsSinceLastRequest >= heartbeatBudget) {
      return {
        shouldTrigger: true,
        reason: 'strict_heartbeat',
        expiredStaleInFlight,
      }
    }
    return { shouldTrigger: false, expiredStaleInFlight }
  }

  // `certified-progress` mode
  const anchorStep = Math.max(params.tracker.lastRequestStep, params.tracker.lastVerifiedMilestoneStep)
  if (params.stepIndex - anchorStep >= heartbeatBudget) {
    return {
      shouldTrigger: true,
      reason: 'certified_heartbeat',
      expiredStaleInFlight,
    }
  }
  if (stepsSinceLastRequest >= heartbeatBudget * 2) {
    return {
      shouldTrigger: true,
      reason: 'certified_hard_ceiling',
      expiredStaleInFlight,
    }
  }

  return { shouldTrigger: false, expiredStaleInFlight }
}
