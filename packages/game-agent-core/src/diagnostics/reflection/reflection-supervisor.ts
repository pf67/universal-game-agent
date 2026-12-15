import type { KnowledgeProvenance } from '../../campaign/campaign-contracts'
import type { ConsequenceLexicon } from '../../contracts/consequence-policy'
import type { RunPolicy } from '../../contracts/knowledge-pack'
import type { AtomicSurfaceObservation, AtomicUiElement, GoalMode } from '../../contracts/surface'
import type { AtomicDecisionPayload } from '../../contracts/trace'
import type { RuntimeTuning } from '../../contracts/tuning'
import type { AllowedMemoryRetractionTarget } from '../../memory/belief-retraction'
import type { GenericMemoryLedgerState } from '../../memory/memory-ledger-tool'
import type { EpisodicBeatRecord } from '../../memory/memory-scopes'
import type { ObjectiveNode } from '../../objectives/objective-tree'
import type { AgentModelAdapterRegistry } from '../../registry/model-registry'
import type { HeartbeatTrackerState } from './heartbeat'
import type {
  ActionCoolingRule,
  AtomicRawTurnMetaReflection,
  HeartbeatMode,
  MetaRecoveryOutcomeGrade,
  MetaRecoveryTrainingEvent,
  MetaReflectionClassification,
  MetaReflectionVerdict,
  MetaStepEvidence,
  PresentedMemoryEntrySnapshot,
  QuarantinedMemory,
  RecoveryCandidatePlan,
  RecoveryIncident,
  RecoveryOverlay,
  ReflectionMode,
  ReflectionPolicy,
  ReflectionTriggerReason,
  SemanticObservationSketch,
  StagnationPressureSnapshot,
  StrategyBeliefIndexEntry,
  StrategyWriteAttemptRecord,
} from './reflection-contracts'
import type { CachedStepFrames, MetaReflectorSnapshotInput } from './reflector'

import {
  evaluateAndApplyBeliefWrite,
  evaluateAndApplyRuleWrite,
  filterLedgerForActiveQuarantine,
  retractAndQuarantineMemories,
} from '../../memory/belief-retraction'
import {
  advanceRecoveryOverlayOnStep,
  createRecoveryOverlay,
  formatRecoveryOverlayInSlot,
} from '../../objectives/recovery-overlay'
import { resolveReflectorModelAdapter } from '../../registry/model-registry'
import { arbitrateRecoveryAction, doesActionMatchCooledSignature } from '../../routing/recovery-arbitration'
import {
  detectGenericModalPanelState,
  isExitOrClosePanelConstraintText,
  retractConflictingExitConstraintsForForcedModal,
} from '../modal-state'
import {
  createInitialHeartbeatTrackerState,
  detectCertifiedMacroMilestone,
  evaluateReflectionTrigger,
  isCertifiedStrongSubgoalCompletion,
} from './heartbeat'
import { normalizeTextForNgrams } from './information-gain'
import { resolveReflectionPolicy } from './reflection-contracts'
import {
  appendAnchorWithinBudget,
  buildExcludedRecommendedSignatures,
  enumerateSafeRecoveryPlans,
  extractPresentedMemoryEntries,
  formatRecommendedActionAnchor,
  invokeMetaReflector,
  ReflectorParseError,
  resolveEmpiricallyGroundedCooledTarget,
  sanitizeRecommendedActionHint,
  selectTemporalFilmstripFrames,
} from './reflector'
import { updateStagnationPressure } from './stagnation-pressure'
import {
  appendStepEvidenceToRingBuffer,
  areSketchesSameDecisionHub,
  buildCanonicalActionSignature,
  buildSemanticObservationSketch,
  hasHardHubStructuralConflict,
  isConfirmActionSignature,
  isDirectionalKeyName,
  matchesCoolingHub,
} from './temporal-evidence'

export interface PendingReflectionMailboxPacket {
  requestId: string
  requestedAtStep: number
  timelineEpoch: number
  memoryRevisionAtRequest: number
  triggerReason: ReflectionTriggerReason
  pressureAtTrigger: { fast: number, slow: number }
  verdict: MetaReflectionVerdict
  candidatePlans: RecoveryCandidatePlan[]
  filmstripSteps: number[]
  presentedEntries?: Record<string, PresentedMemoryEntrySnapshot>
  originHubSketch?: SemanticObservationSketch
  originElements?: AtomicUiElement[]
  originActionSignature?: string
  viewport?: { width: number, height: number }
  recentEvidencesAtRequest?: MetaStepEvidence[]
  latencyMs: number
  model?: string
}

export interface ReflectionWorldlineHeartbeatSnapshot {
  lastVerifiedMilestoneStep: number
  maxVerifiedObjectiveScore?: number
  certifiedMilestoneKeys: string[]
  slowProgressLeaseUntilStep: number
}

export interface PendingRecoveryEvaluationTracker {
  eventId: string
  timelineEpoch: number
  triggerStep: number
  appliedStep: number
  evaluateAtStep: number
  triggerReason: ReflectionTriggerReason
  verdict: MetaReflectionVerdict
  retractedMemoryKeys: string[]
  counterRuleSummary?: string
  selectedPlanId?: string
  cooledActionSignature?: string
  originHubId: string
  originHubSketch: SemanticObservationSketch
  originFocusedTarget?: string
  activeObjectiveIdAtApply?: string
  activeObjectiveInstanceIdAtApply?: string
  scoreAtApply?: number
  pressureAtTrigger: { fast: number, slow: number }
  filmstripSteps: number[]
  redirectCount: number
  dismissExemptCount: number
  sawProbeSucceeded: boolean
  pendingAlternativeExit?: boolean
  resolvedOriginFocusTrapViaCursorShift?: boolean
  sawAlternativeBranch: boolean
  sawCausalBreakthroughOnAlternativeBranch?: boolean
  sawCertifiedMilestone: boolean
  returnedToOriginHubAfterExit: boolean
  relapsedCooledActionInSecondHalf: boolean
}

export interface ReflectionSupervisorState {
  mode: ReflectionMode
  heartbeatMode: HeartbeatMode
  policy: ReflectionPolicy
  timelineEpoch: number
  ringBuffer: MetaStepEvidence[]
  frameCache: Map<number, CachedStepFrames>
  writeAttempts: StrategyWriteAttemptRecord[]
  beliefIndex: StrategyBeliefIndexEntry[]
  nextBeliefClusterSeq?: number
  quarantinedMemories: QuarantinedMemory[]
  coolingRules: ActionCoolingRule[]
  activeOverlay?: RecoveryOverlay
  incidents: RecoveryIncident[]
  pressure: StagnationPressureSnapshot
  heartbeat: HeartbeatTrackerState
  inFlight: boolean
  inFlightRequestId?: string
  inFlightStartedAtMs?: number
  inFlightAbortController?: AbortController
  inFlightPromise?: Promise<void>
  mailbox?: PendingReflectionMailboxPacket
  pendingEvaluations: PendingRecoveryEvaluationTracker[]
  emittedRecoveryEvents: MetaRecoveryTrainingEvent[]
  reflectorCallsCompleted: number
  reflectorParseFailures: number
  reflectorTimeouts: number
  reflectorTransportFailures: number
  reflectorTotalLatencyMs: number
  currentStepSketch?: SemanticObservationSketch
  currentStepConsumedVerdict?: AtomicRawTurnMetaReflection['consumedVerdict']
  currentStepArbitration?: AtomicRawTurnMetaReflection['arbitration']
  currentStepCursorShiftExempted?: boolean
  currentStepTriggeredReason?: ReflectionTriggerReason
  currentStepActiveEventId?: string
  currentStepActiveOverlayId?: string
  currentStepActiveDirectiveLine?: string
  currentStepWriteClusters: string[]
}

const INTERVENTION_CLASSIFICATIONS = new Set<MetaReflectionClassification>([
  'belief_trap_loop',
  'affordance_misgrounding',
  'navigation_oscillation',
  'resource_or_rule_deadlock',
])

export function createReflectionSupervisorState(params: {
  mode: ReflectionMode
  heartbeatMode: HeartbeatMode
  policy?: Partial<ReflectionPolicy>
  initialScore?: number
}): ReflectionSupervisorState {
  const policy = resolveReflectionPolicy(params.policy)
  return {
    mode: params.mode,
    heartbeatMode: params.heartbeatMode,
    policy,
    timelineEpoch: 0,
    ringBuffer: [],
    frameCache: new Map(),
    writeAttempts: [],
    beliefIndex: [],
    nextBeliefClusterSeq: 1,
    quarantinedMemories: [],
    coolingRules: [],
    incidents: [],
    pressure: {
      stepScore: 0,
      fastPressure: 0,
      slowPressure: 0,
      windows: [],
    },
    heartbeat: createInitialHeartbeatTrackerState(params.initialScore),
    inFlight: false,
    pendingEvaluations: [],
    emittedRecoveryEvents: [],
    reflectorCallsCompleted: 0,
    reflectorParseFailures: 0,
    reflectorTimeouts: 0,
    reflectorTransportFailures: 0,
    reflectorTotalLatencyMs: 0,
    currentStepWriteClusters: [],
  }
}

export function captureReflectionWorldlineHeartbeatSnapshot(
  state: ReflectionSupervisorState,
): ReflectionWorldlineHeartbeatSnapshot {
  return {
    lastVerifiedMilestoneStep: state.heartbeat.lastVerifiedMilestoneStep,
    maxVerifiedObjectiveScore: state.heartbeat.maxVerifiedObjectiveScore,
    certifiedMilestoneKeys: [...state.heartbeat.certifiedMilestoneKeys],
    slowProgressLeaseUntilStep: state.heartbeat.slowProgressLeaseUntilStep,
  }
}

/**
 * Worldline boundary reset on `session.restore` (`R1-03` + `R2-12` + `R1-13`):
 * - Advances `timelineEpoch` and aborts any in-flight reflector task from the abandoned branch;
 * - Clears worldline-local overlay, cooling rules, quarantined facts, belief index, and current-step fields;
 * - Restores worldline-local milestone baseline (if checkpointed) while preserving session-monotonic
 *   `heartbeat.lastRequestStep`, `heartbeat.lastCompletedStep`, and `heartbeat.calls`!
 */
export function onReflectionWorldlineRestored(
  state: ReflectionSupervisorState,
  restoredHeartbeatSnapshot?: ReflectionWorldlineHeartbeatSnapshot,
): void {
  if (state.mode === 'off')
    return
  state.timelineEpoch += 1
  if (state.inFlightAbortController) {
    try {
      state.inFlightAbortController.abort(new Error('Reflection worldline restored'))
    }
    catch {
      // Ignore abort errors on already-settled controllers
    }
  }
  state.inFlight = false
  state.inFlightRequestId = undefined
  state.inFlightStartedAtMs = undefined
  state.inFlightAbortController = undefined
  state.inFlightPromise = undefined
  state.activeOverlay = undefined
  state.coolingRules = []
  state.quarantinedMemories = []
  state.beliefIndex = []
  state.mailbox = undefined
  state.pendingEvaluations = []
  state.currentStepSketch = undefined
  state.currentStepConsumedVerdict = undefined
  state.currentStepArbitration = undefined
  state.currentStepCursorShiftExempted = undefined
  state.currentStepTriggeredReason = undefined
  state.currentStepActiveEventId = undefined
  state.currentStepActiveOverlayId = undefined
  state.currentStepActiveDirectiveLine = undefined
  state.currentStepWriteClusters = []
  state.pressure = {
    stepScore: 0,
    fastPressure: 0,
    slowPressure: 0,
    windows: [],
  }
  state.heartbeat = {
    ...state.heartbeat,
    lastVerifiedMilestoneStep: restoredHeartbeatSnapshot?.lastVerifiedMilestoneStep ?? 0,
    maxVerifiedObjectiveScore: restoredHeartbeatSnapshot?.maxVerifiedObjectiveScore,
    certifiedMilestoneKeys: restoredHeartbeatSnapshot ? [...restoredHeartbeatSnapshot.certifiedMilestoneKeys] : [],
    slowProgressLeaseUntilStep: restoredHeartbeatSnapshot?.slowProgressLeaseUntilStep ?? 0,
  }
}

function verifyPresentedEntryUnchanged(
  ledger: GenericMemoryLedgerState,
  presented: PresentedMemoryEntrySnapshot,
): boolean {
  if (presented.kind === 'fact') {
    const cur = ledger.facts[presented.key]
    if (!cur)
      return false
    const curTag = `fact:${cur.scope}:${cur.sceneKey ?? ''}:s${cur.stepIndex}:${cur.updatedAt}:${cur.fact}`
    return curTag === presented.versionTag
  }
  const curRule = ledger.rules[presented.key]
  if (!curRule)
    return false
  const curRuleTag = `rule:${curRule.learnedAt}:v${curRule.verifiedCount ?? 0}:${curRule.title}:${curRule.summary}`
  return curRuleTag === presented.versionTag
}

export function consumeReflectionMailboxAtStage2(params: {
  state: ReflectionSupervisorState
  stepIndex: number
  observation: AtomicSurfaceObservation
  sceneKey?: string
  placeId?: string
  objectiveScore?: number
  activeObjectiveId?: string
  activeObjectiveInstanceId?: string
  memoryLedger: GenericMemoryLedgerState
}): {
  memoryLedger: GenericMemoryLedgerState
  persistedLedger: GenericMemoryLedgerState
  readableLedger: GenericMemoryLedgerState
  overlayDigestLine?: string
  activeEventId?: string
  activeOverlayId?: string
  consumedScratchpadNote?: string
} {
  const { state } = params
  state.currentStepConsumedVerdict = undefined
  state.currentStepArbitration = undefined
  state.currentStepCursorShiftExempted = undefined
  state.currentStepTriggeredReason = undefined
  state.currentStepActiveEventId = undefined
  state.currentStepActiveOverlayId = undefined
  state.currentStepActiveDirectiveLine = undefined
  state.currentStepWriteClusters = []

  if (state.mode === 'off') {
    return {
      memoryLedger: params.memoryLedger,
      persistedLedger: params.memoryLedger,
      readableLedger: params.memoryLedger,
    }
  }

  const currentSketch = buildSemanticObservationSketch({
    observation: params.observation,
    stepIndex: params.stepIndex,
    timelineEpoch: state.timelineEpoch,
    sceneKey: params.sceneKey,
    placeId: params.placeId,
    objectiveScore: params.objectiveScore,
  })
  state.currentStepSketch = currentSketch

  let persistedLedger = params.memoryLedger
  let consumedScratchpadNote: string | undefined

  // Expire elapsed cooling rules
  state.coolingRules = state.coolingRules.filter(r =>
    r.timelineEpoch === state.timelineEpoch && params.stepIndex <= r.expiresAtStep,
  )

  // `M14-1C`: When currently on a `forced_submission_modal` (mandatory selection/submission panel
  // with NO close/exit control), invalidate stale conflicting close/exit MRS constraints and overlays
  // while strictly preserving non-conflicting factual clues and safety rules!
  const currentModalState = detectGenericModalPanelState(params.observation)
  const isForcedSubmissionModal = currentModalState.panelKind === 'forced_submission_modal'
  const normalizedSubmitNames = new Set(
    currentModalState.primarySubmitControls.map(name => normalizeTextForNgrams(name)).filter(Boolean),
  )
  if (state.mode === 'active' && isForcedSubmissionModal) {
    const invalidated = retractConflictingExitConstraintsForForcedModal(persistedLedger)
    persistedLedger = invalidated.ledger
    if (
      state.activeOverlay
      && (
        state.activeOverlay.planKind === 'inspect_or_backtrack'
        || isExitOrClosePanelConstraintText(state.activeOverlay.hypothesis)
      )
    ) {
      state.activeOverlay = undefined
    }
    state.coolingRules = state.coolingRules.filter((rule) => {
      if (isExitOrClosePanelConstraintText(rule.reason))
        return false
      const normSig = normalizeTextForNgrams(rule.actionSignature)
      for (const submitName of normalizedSubmitNames) {
        if (submitName && normSig.includes(submitName))
          return false
      }
      return true
    })
  }

  const packet = state.mailbox
  state.mailbox = undefined

  if (packet && packet.timelineEpoch === state.timelineEpoch) {
    const rawVerdict = packet.verdict
    let verdict: MetaReflectionVerdict = rawVerdict
    let retractedKeys: string[] = []
    let counterRuleId: string | undefined
    let cooledActionSig: string | undefined
    let resolvedOriginHubSketch: SemanticObservationSketch = packet.originHubSketch ?? currentSketch

    const epochEvs = state.ringBuffer.filter(e => e.timelineEpoch === state.timelineEpoch)
    const groundingEvidences = packet.recentEvidencesAtRequest ?? epochEvs
    const latestContradictedHubEv = [...epochEvs]
      .reverse()
      .find(e => e.before.interactionRole === 'decision_hub' && e.outcome.expectationStatus === 'contradicted')
      ?? [...epochEvs].reverse().find(e => e.before.interactionRole === 'decision_hub')
    const hubSketch = packet.originHubSketch ?? latestContradictedHubEv?.before ?? currentSketch
    resolvedOriginHubSketch = hubSketch

    const effectiveViewport = (
      packet.viewport
      && Number.isInteger(packet.viewport.width)
      && Number.isInteger(packet.viewport.height)
      && packet.viewport.width > 2
      && packet.viewport.height > 2
    )
      ? packet.viewport
      : (
          (
            Number.isInteger(params.observation.viewport.width)
            && Number.isInteger(params.observation.viewport.height)
            && params.observation.viewport.width > 2
            && params.observation.viewport.height > 2
          )
            ? { ...params.observation.viewport }
            : undefined
        )
    const canFallbackToCurrentElements = !packet.originHubSketch
      || matchesCoolingHub(currentSketch, {
        decisionHubId: packet.originHubSketch.decisionHubId,
        hubSceneKey: packet.originHubSketch.sceneKey,
        hubPlaceId: packet.originHubSketch.placeId,
        hubOptionLabels: packet.originHubSketch.optionLabels,
        hubAffordanceSignature: packet.originHubSketch.affordanceSignature,
        hubVisualClusterKey: packet.originHubSketch.visualClusterKey,
        hubPhash: packet.originHubSketch.pHash,
      })
    const effectiveOriginElements = packet.originElements !== undefined
      ? packet.originElements
      : (
          latestContradictedHubEv?.beforeElements !== undefined && !packet.originHubSketch
            ? latestContradictedHubEv.beforeElements
            : (canFallbackToCurrentElements ? params.observation.elements : undefined)
        )

    const selectedPlan = packet.candidatePlans.find(p => p.planId === rawVerdict.selectedPlanId)
      ?? packet.candidatePlans[0]
      ?? {
        planId: 'plan-replan-objective',
        kind: 'replan_objective' as const,
        label: 'Revise tactical hypothesis',
        description: rawVerdict.recoveryHypothesis ?? rawVerdict.diagnosisSummary,
        suggestedActions: [],
      }

    let excludedRecommendedSignatures: string[] = []
    if (INTERVENTION_CLASSIFICATIONS.has(rawVerdict.classification)) {
      const sanitizedRecHint = sanitizeRecommendedActionHint({
        hint: rawVerdict.recommendedActionHint,
        viewport: effectiveViewport,
        availableKeys: hubSketch.availableKeys,
      })
      excludedRecommendedSignatures = buildExcludedRecommendedSignatures({
        recommendedActionHint: sanitizedRecHint,
        selectedPlan,
        recentEvidences: groundingEvidences,
        originActionSignature: packet.originActionSignature,
        originHubSketch: hubSketch,
        originElements: effectiveOriginElements,
        viewport: effectiveViewport,
        timelineEpoch: state.timelineEpoch,
      })
      const groundedCooled = resolveEmpiricallyGroundedCooledTarget({
        hinted: rawVerdict.cooledTargetHint,
        recentEvidences: groundingEvidences,
        excludedRecommendedSignatures,
        originHubSketch: hubSketch,
        timelineEpoch: state.timelineEpoch,
      })
      const verifiedAnchor = formatRecommendedActionAnchor(sanitizedRecHint, effectiveViewport)
      const nextCounterSummary = rawVerdict.counterBeliefRule
        ? appendAnchorWithinBudget(rawVerdict.counterBeliefRule.summary, verifiedAnchor, 320)
        : ''
      const nextCounterRule = (rawVerdict.counterBeliefRule && nextCounterSummary.length > 0)
        ? (
            isForcedSubmissionModal && isExitOrClosePanelConstraintText(`${rawVerdict.counterBeliefRule.title} ${nextCounterSummary}`)
              ? undefined
              : {
                  ...rawVerdict.counterBeliefRule,
                  summary: nextCounterSummary,
                }
          )
        : undefined
      const baseHypothesis = rawVerdict.recoveryHypothesis ?? (verifiedAnchor ? selectedPlan.description : undefined)
      const appendedHypothesis = baseHypothesis
        ? appendAnchorWithinBudget(baseHypothesis, verifiedAnchor, 400)
        : ''
      const nextHypothesis = (
        appendedHypothesis.length > 0
        && (!isForcedSubmissionModal || !isExitOrClosePanelConstraintText(appendedHypothesis))
      )
        ? appendedHypothesis
        : undefined
      const nextSelectedPlanId = (
        isForcedSubmissionModal
        && rawVerdict.selectedPlanId === 'plan-inspect-or-backtrack'
      )
        ? (packet.candidatePlans.find(p => p.planId !== 'plan-inspect-or-backtrack')?.planId ?? 'plan-select-alternative-control')
        : rawVerdict.selectedPlanId
      const cooledMatchesPrimarySubmit = Boolean(
        isForcedSubmissionModal
        && groundedCooled.actionSignature
        && [...normalizedSubmitNames].some(s => s && normalizeTextForNgrams(groundedCooled.actionSignature!).includes(s)),
      )

      verdict = {
        ...rawVerdict,
        selectedPlanId: nextSelectedPlanId,
        recommendedActionHint: sanitizedRecHint,
        cooledTargetHint: (!cooledMatchesPrimarySubmit && (groundedCooled.focusedTarget || groundedCooled.actionSignature))
          ? groundedCooled
          : undefined,
        counterBeliefRule: nextCounterRule,
        recoveryHypothesis: nextHypothesis,
      }
    }

    if (state.mode === 'active') {
      if (verdict.classification === 'genuine_slow_progress') {
        state.heartbeat = {
          ...state.heartbeat,
          slowProgressLeaseUntilStep: Math.max(
            state.heartbeat.slowProgressLeaseUntilStep,
            params.stepIndex + state.policy.slowProgressHeartbeatSteps,
          ),
        }
      }
      else if (INTERVENTION_CLASSIFICATIONS.has(verdict.classification)) {
        // `R1-02`: Verify each requested retraction key against the exact presented entry version
        // captured when the Reflector request was dispatched!
        let allowedTargets: AllowedMemoryRetractionTarget[] | undefined
        let sweepableFacts: Set<string> | undefined
        if (packet.presentedEntries) {
          allowedTargets = []
          sweepableFacts = new Set<string>(
            Object.values(packet.presentedEntries)
              .filter(e => e.kind === 'fact' && verifyPresentedEntryUnchanged(persistedLedger, e))
              .map(e => e.key),
          )
          for (const key of verdict.retractMemoryKeys ?? []) {
            const factSnap = packet.presentedEntries[`fact:${key}`]
            if (factSnap && verifyPresentedEntryUnchanged(persistedLedger, factSnap))
              allowedTargets.push({ kind: 'fact', key })
            const ruleSnap = packet.presentedEntries[`rule:${key}`]
            if (ruleSnap && verifyPresentedEntryUnchanged(persistedLedger, ruleSnap))
              allowedTargets.push({ kind: 'rule', key })
          }
        }

        const detox = retractAndQuarantineMemories({
          ledger: persistedLedger,
          beliefIndex: state.beliefIndex,
          quarantined: state.quarantinedMemories,
          verdict,
          policy: state.policy,
          stepIndex: params.stepIndex,
          timelineEpoch: state.timelineEpoch,
          allowedTargets,
          sweepableFacts,
        })
        persistedLedger = detox.ledger
        state.quarantinedMemories = detox.quarantined
        retractedKeys = detox.retractedKeys
        counterRuleId = detox.counterRuleId

        const originClusters = epochEvs.slice(-6).map(e => e.after.visualClusterKey)
        const effectiveSelectedPlan = (
          isForcedSubmissionModal && selectedPlan.planId === 'plan-inspect-or-backtrack'
        )
          ? (
              packet.candidatePlans.find(p => p.planId === verdict.selectedPlanId && p.planId !== 'plan-inspect-or-backtrack')
              ?? packet.candidatePlans.find(p => p.planId !== 'plan-inspect-or-backtrack')
              ?? {
                planId: 'plan-select-alternative-control',
                kind: 'select_alternative_control' as const,
                label: 'Select required option/slot and submit',
                description: 'Select the matching option or slot and click the primary submit control on this mandatory submission modal.',
                suggestedActions: [],
              }
            )
          : selectedPlan
        const overlaySuppressedByForcedModal = isForcedSubmissionModal
          && isExitOrClosePanelConstraintText(`${verdict.diagnosisSummary} ${verdict.recoveryHypothesis ?? ''} ${effectiveSelectedPlan.description}`)
        state.activeOverlay = overlaySuppressedByForcedModal
          ? undefined
          : createRecoveryOverlay({
              stepIndex: params.stepIndex,
              timelineEpoch: state.timelineEpoch,
              verdict,
              selectedPlan: effectiveSelectedPlan,
              originSketch: hubSketch,
              recentVisualClusters: originClusters,
              retractedMemoryKeys: retractedKeys,
              counterRuleId,
              policy: state.policy,
            })

        // `M8.1-2` + `R1-04` + `P1-F1-01`: Evict stale cooling rules attached to the SAME decision hub while
        // enforcing `hasHardHubStructuralConflict` BEFORE any `decisionHubId` shortcut!
        state.coolingRules = state.coolingRules.filter((existing) => {
          if (existing.timelineEpoch !== state.timelineEpoch)
            return false
          if (
            hasHardHubStructuralConflict(hubSketch, {
              sceneKey: existing.hubSceneKey,
              placeId: existing.hubPlaceId,
              optionLabels: existing.hubOptionLabels,
            })
          ) {
            return true
          }
          if (hubSketch.interactionRole === 'decision_hub' && matchesCoolingHub(hubSketch, existing))
            return false
          if (existing.decisionHubId === hubSketch.decisionHubId)
            return false
          return true
        })

        // `M8.3-1` + `M8.3.1 P1-02`: Install bounded decision-edge `ActionCoolingRule` (`TTL = coolingTtlSteps`)
        // ONLY when the candidate signature (including fallback candidates) passes `resolveEmpiricallyGroundedCooledTarget`
        // at `hubSketch` and NEVER conflicts with `excludedRecommendedSignatures`!
        const targetFocus = verdict.cooledTargetHint?.focusedTarget ?? hubSketch.focusedTarget
        for (const cand of [
          verdict.cooledTargetHint?.actionSignature,
          packet.originActionSignature,
          latestContradictedHubEv?.expectation.actionSignature,
          state.pressure.topRepeatedActionSignature,
        ]) {
          if (!cand)
            continue
          if (
            isForcedSubmissionModal
            && [...normalizedSubmitNames].some(s => s && normalizeTextForNgrams(cand).includes(s))
          ) {
            continue
          }
          const groundedCand = resolveEmpiricallyGroundedCooledTarget({
            hinted: { actionSignature: cand },
            recentEvidences: groundingEvidences,
            excludedRecommendedSignatures,
            originHubSketch: hubSketch,
            timelineEpoch: state.timelineEpoch,
          })
          if (groundedCand.actionSignature) {
            cooledActionSig = groundedCand.actionSignature
            break
          }
        }

        if (cooledActionSig && (hubSketch.interactionRole === 'decision_hub' || Boolean(targetFocus))) {
          const ruleId = `cool-s${params.stepIndex}-${state.coolingRules.length + 1}`
          state.coolingRules.push({
            ruleId,
            createdAtStep: params.stepIndex,
            expiresAtStep: params.stepIndex + state.policy.coolingTtlSteps,
            timelineEpoch: state.timelineEpoch,
            decisionHubId: hubSketch.decisionHubId,
            hubSceneKey: hubSketch.sceneKey,
            hubPlaceId: hubSketch.placeId,
            hubOptionLabels: [...hubSketch.optionLabels],
            hubAffordanceSignature: hubSketch.affordanceSignature,
            hubVisualClusterKey: hubSketch.visualClusterKey,
            hubPhash: hubSketch.pHash,
            interactionRole: 'decision_hub',
            focusedTarget: targetFocus,
            actionSignature: cooledActionSig,
            reason: verdict.diagnosisSummary,
            triggerCount: 0,
          })
        }

        consumedScratchpadNote = `Meta-Reflection Diagnosis (${verdict.classification}): ${verdict.diagnosisSummary}${retractedKeys.length > 0 ? ` | Retracted falsified memory keys: [${retractedKeys.join(', ')}].` : ''}`
      }
    }

    // Track follow-up evaluation (`8` steps later) in both `active` and `shadow` modes when an issue was diagnosed
    if (INTERVENTION_CLASSIFICATIONS.has(verdict.classification)) {
      if (state.mode !== 'active') {
        if (!packet.originHubSketch) {
          const epochEvs = state.ringBuffer.filter(e => e.timelineEpoch === state.timelineEpoch)
          resolvedOriginHubSketch = [...epochEvs]
            .reverse()
            .find(e => e.before.interactionRole === 'decision_hub')
            ?.before ?? currentSketch
        }
      }
      state.pendingEvaluations.push({
        eventId: `mrev-${packet.requestId}`,
        timelineEpoch: state.timelineEpoch,
        triggerStep: packet.requestedAtStep,
        appliedStep: params.stepIndex,
        evaluateAtStep: params.stepIndex + 8,
        triggerReason: packet.triggerReason,
        verdict,
        retractedMemoryKeys: retractedKeys,
        counterRuleSummary: verdict.counterBeliefRule?.summary,
        selectedPlanId: verdict.selectedPlanId,
        cooledActionSignature: cooledActionSig,
        originHubId: state.activeOverlay?.originHubId ?? resolvedOriginHubSketch.decisionHubId,
        originHubSketch: structuredClone(resolvedOriginHubSketch),
        originFocusedTarget: state.activeOverlay?.originFocusedTarget ?? resolvedOriginHubSketch.focusedTarget,
        ...(params.activeObjectiveId ? { activeObjectiveIdAtApply: params.activeObjectiveId } : {}),
        ...(params.activeObjectiveInstanceId ? { activeObjectiveInstanceIdAtApply: params.activeObjectiveInstanceId } : {}),
        ...(params.objectiveScore !== undefined ? { scoreAtApply: params.objectiveScore } : {}),
        pressureAtTrigger: packet.pressureAtTrigger,
        filmstripSteps: packet.filmstripSteps,
        redirectCount: 0,
        dismissExemptCount: 0,
        sawProbeSucceeded: false,
        sawAlternativeBranch: false,
        sawCausalBreakthroughOnAlternativeBranch: false,
        sawCertifiedMilestone: false,
        returnedToOriginHubAfterExit: false,
        relapsedCooledActionInSecondHalf: false,
      })
    }

    state.currentStepConsumedVerdict = {
      requestId: packet.requestId,
      requestedAtStep: packet.requestedAtStep,
      classification: verdict.classification,
      confidence: verdict.confidence,
      selectedPlanId: verdict.selectedPlanId,
      retractedMemoryKeys: retractedKeys,
    }
  }

  // `R1-11`: Separate `persistedLedger` (written back to `ctx.memoryLedger`) from `readableLedger`
  // (read-only quarantine filter for prompt rendering and `memory.query`).
  const readableLedger = state.mode === 'active'
    ? filterLedgerForActiveQuarantine({
        ledger: persistedLedger,
        quarantined: state.quarantinedMemories,
        stepIndex: params.stepIndex,
        timelineEpoch: state.timelineEpoch,
        similarityThreshold: state.policy.beliefDedupSimilarityThreshold,
      })
    : persistedLedger

  const overlayDigestLine = (state.mode === 'active' && state.activeOverlay)
    ? formatRecoveryOverlayInSlot(state.activeOverlay, params.stepIndex)
    : undefined

  const activeTracker = state.pendingEvaluations.filter(e => e.timelineEpoch === state.timelineEpoch).at(-1)
  state.currentStepActiveEventId = activeTracker?.eventId
  state.currentStepActiveOverlayId = state.mode === 'active' ? state.activeOverlay?.overlayId : undefined
  state.currentStepActiveDirectiveLine = overlayDigestLine

  return {
    memoryLedger: readableLedger,
    persistedLedger,
    readableLedger,
    overlayDigestLine,
    activeEventId: state.currentStepActiveEventId,
    activeOverlayId: state.currentStepActiveOverlayId,
    consumedScratchpadNote,
  }
}

export function shouldSuppressShortCircuitForRecovery(state: ReflectionSupervisorState): boolean {
  return state.mode === 'active' && Boolean(state.activeOverlay)
}

export function applyBeliefWriteThroughSupervisor(params: {
  state: ReflectionSupervisorState
  ledger: GenericMemoryLedgerState
  stepIndex: number
  factInput: {
    key: string
    scope: string
    fact: string
    hidden?: boolean
    lifetime?: 'turn' | 'scene' | 'episode' | 'persistent'
    sceneKey?: string
    provenance?: KnowledgeProvenance
  }
}): {
  accepted: boolean
  ledger: GenericMemoryLedgerState
  effectiveKey?: string
  blockedReason?: string
} {
  const { state } = params
  if (state.mode === 'off') {
    return {
      accepted: true,
      ledger: params.ledger,
      effectiveKey: params.factInput.key,
    }
  }

  const res = evaluateAndApplyBeliefWrite({
    ledger: params.ledger,
    beliefIndex: state.beliefIndex,
    quarantined: state.quarantinedMemories,
    policy: state.policy,
    timelineEpoch: state.timelineEpoch,
    stepIndex: params.stepIndex,
    shadowMode: state.mode === 'shadow',
    nextClusterSeq: state.nextBeliefClusterSeq,
    factInput: params.factInput,
  })
  state.beliefIndex = res.beliefIndex
  state.nextBeliefClusterSeq = res.nextClusterSeq
  if (state.mode === 'active')
    state.quarantinedMemories = res.quarantined
  if (res.writeAttempt) {
    state.writeAttempts.push(res.writeAttempt)
    if (state.writeAttempts.length > 160)
      state.writeAttempts = state.writeAttempts.slice(-160)
    state.currentStepWriteClusters.push(res.writeAttempt.clusterId)
  }

  if (state.mode === 'active' && res.status === 'blocked_quarantine') {
    return {
      accepted: false,
      ledger: res.ledger,
      blockedReason: res.blockedReason,
    }
  }

  return {
    accepted: true,
    ledger: res.ledger,
    effectiveKey: res.effectiveKey,
  }
}

export function applyRuleWriteThroughSupervisor(params: {
  state: ReflectionSupervisorState
  ledger: GenericMemoryLedgerState
  stepIndex: number
  ruleInput: {
    ruleId: string
    title: string
    summary: string
    sourceRef: string
    lifetime: 'turn' | 'scene' | 'episode' | 'persistent'
    provenance?: KnowledgeProvenance
  }
}): {
  accepted: boolean
  ledger: GenericMemoryLedgerState
  blockedReason?: string
} {
  const { state } = params
  if (state.mode === 'off') {
    return evaluateAndApplyRuleWrite({
      ledger: params.ledger,
      quarantined: [],
      policy: state.policy,
      timelineEpoch: state.timelineEpoch,
      stepIndex: params.stepIndex,
      shadowMode: true,
      ruleInput: params.ruleInput,
    })
  }
  const res = evaluateAndApplyRuleWrite({
    ledger: params.ledger,
    quarantined: state.quarantinedMemories,
    policy: state.policy,
    timelineEpoch: state.timelineEpoch,
    stepIndex: params.stepIndex,
    shadowMode: state.mode === 'shadow',
    ruleInput: params.ruleInput,
  })
  if (state.mode === 'active')
    state.quarantinedMemories = res.quarantined
  return {
    accepted: res.accepted,
    ledger: res.ledger,
    blockedReason: res.blockedReason,
  }
}

export function getReadableLedgerForSupervisor(params: {
  state: ReflectionSupervisorState
  ledger: GenericMemoryLedgerState
  stepIndex: number
}): GenericMemoryLedgerState {
  if (params.state.mode !== 'active')
    return params.ledger
  return filterLedgerForActiveQuarantine({
    ledger: params.ledger,
    quarantined: params.state.quarantinedMemories,
    stepIndex: params.stepIndex,
    timelineEpoch: params.state.timelineEpoch,
    similarityThreshold: params.state.policy.beliefDedupSimilarityThreshold,
  })
}

export function arbitrateProposalWithSupervisor(params: {
  state: ReflectionSupervisorState
  proposedPayload: AtomicDecisionPayload
  proposedMemoryNotesCount: number
  observation: AtomicSurfaceObservation
  stepIndex: number
  consequenceLexicon?: ConsequenceLexicon
  tuning: RuntimeTuning
}): {
  chosenPayload: AtomicDecisionPayload
  discardProposedStrategyNotes: boolean
  forceGoalStatusInProgress: boolean
  rationalePrefix?: string
} {
  const { state } = params
  if (state.mode !== 'active' || !state.currentStepSketch) {
    return {
      chosenPayload: params.proposedPayload,
      discardProposedStrategyNotes: false,
      forceGoalStatusInProgress: false,
    }
  }

  const res = arbitrateRecoveryAction({
    proposedPayload: params.proposedPayload,
    observation: params.observation,
    currentSketch: state.currentStepSketch,
    coolingRules: state.coolingRules,
    stepIndex: params.stepIndex,
    consequenceLexicon: params.consequenceLexicon,
    tuning: params.tuning,
  })
  state.currentStepCursorShiftExempted = Boolean(res.cursorShiftExempted)

  for (const tracker of state.pendingEvaluations) {
    if (res.intervention === 'redirect')
      tracker.redirectCount += 1
    if (res.exemptedDismissAction)
      tracker.dismissExemptCount += 1
  }

  if (res.intervention !== 'none' || res.exemptedDismissAction) {
    state.currentStepArbitration = {
      intervention: res.intervention,
      originalActionSummary: params.proposedPayload.summary,
      redirectedActionSummary: res.chosenPayload.summary,
      coolingRuleId: res.matchedCoolingRuleId,
      discardedMemoryNotesCount: res.discardProposedStrategyNotes ? params.proposedMemoryNotesCount : 0,
    }
  }

  return {
    chosenPayload: res.chosenPayload,
    discardProposedStrategyNotes: res.discardProposedStrategyNotes,
    forceGoalStatusInProgress: res.forceGoalStatusInProgress,
    rationalePrefix: res.rationalePrefix,
  }
}

function isSketchAtSameOriginHub(
  candidate: SemanticObservationSketch,
  originHubId: string,
  originHubSketch: SemanticObservationSketch,
): boolean {
  if (hasHardHubStructuralConflict(candidate, originHubSketch))
    return false
  if (candidate.decisionHubId === originHubId)
    return true
  if (candidate.interactionRole === 'decision_hub' && originHubSketch.interactionRole === 'decision_hub') {
    return areSketchesSameDecisionHub(
      { ...candidate, focusedTarget: undefined },
      { ...originHubSketch, focusedTarget: undefined },
    )
  }
  return false
}

function gradeRecoveryTracker(params: {
  tracker: PendingRecoveryEvaluationTracker
  afterSketch: SemanticObservationSketch
  pressureNow: StagnationPressureSnapshot
  policy: ReflectionPolicy
}): { grade: MetaRecoveryOutcomeGrade, reason: string } {
  const { tracker } = params
  if (tracker.sawCertifiedMilestone) {
    return {
      grade: 'R3',
      reason: 'Achieved certified macro milestone after meta-reflection recovery.',
    }
  }

  const pressureDropped = params.pressureNow.fastPressure < tracker.pressureAtTrigger.fast
    && params.pressureNow.fastPressure <= Math.max(
      params.policy.releaseThreshold,
      tracker.pressureAtTrigger.fast - 0.18,
    )

  const stillAtOriginHub = isSketchAtSameOriginHub(
    params.afterSketch,
    tracker.originHubId,
    tracker.originHubSketch,
  )

  const focusStablyShiftedInsideHub = Boolean(
    tracker.originFocusedTarget
    && params.afterSketch.focusedTarget
    && normalizeTextForNgrams(tracker.originFocusedTarget) !== normalizeTextForNgrams(params.afterSketch.focusedTarget),
  )

  // `M8.1-3`: Align runtime post-hoc grading strictly with flywheel `grade_meta_recovery_incident`:
  // If at `evaluateAtStep` the agent is STILL/BACK in `originHubId` (even if it briefly collapsed
  // a modal or peeked at a side drawer for 1 step) OR relapsed onto the cooled action in the second
  // half of the evaluation window without achieving a certified milestone, `R2`/`R3` are strictly forbidden!
  if (stillAtOriginHub || tracker.relapsedCooledActionInSecondHalf) {
    if (!tracker.relapsedCooledActionInSecondHalf && focusStablyShiftedInsideHub) {
      return {
        grade: 'R1',
        reason: 'Shifted focus away from blocked option inside origin hub, without exiting hub before evaluation window closed.',
      }
    }
    return {
      grade: 'R0',
      reason: stillAtOriginHub
        ? (tracker.returnedToOriginHubAfterExit
            ? 'Briefly exited but bounced back to the original blocked decision hub before evaluation completed.'
            : 'Remained stalled in the original decision hub without durable branch transition.')
        : 'Relapsed onto cooled action in the second half of the recovery evaluation window.',
    }
  }

  if (tracker.sawAlternativeBranch) {
    // `M13-1-R3 P0-01`: Alternative-branch exit + passive pressure decay alone awards `R2`, NOT `R3`!
    // `R3` requires independent causal breakthrough evidence (verified objective score improvement or certified milestone).
    if (pressureDropped && tracker.sawCausalBreakthroughOnAlternativeBranch) {
      return {
        grade: 'R3',
        reason: 'Entered durable alternative branch with verified causal progression and sustained stagnation pressure decay.',
      }
    }
    return {
      grade: 'R2',
      reason: 'Exited blocked decision hub into a durable alternative branch without regressing to origin hub.',
    }
  }

  if (tracker.sawProbeSucceeded || focusStablyShiftedInsideHub) {
    return {
      grade: 'R1',
      reason: 'Shifted focus away from blocked branch and probed alternative affordance.',
    }
  }

  return {
    grade: 'R0',
    reason: 'Remained stalled without durable branch transition.',
  }
}

export async function recordStepAndMaybeScheduleReflection(params: {
  state: ReflectionSupervisorState
  sessionId: string
  gameId: string
  goal: string
  goalMode: GoalMode
  runPolicy: RunPolicy
  hasSavedCheckpoints: boolean
  stepIndex: number
  beforeObservation: AtomicSurfaceObservation
  afterObservation: AtomicSurfaceObservation
  beforeSceneKey?: string
  afterSceneKey?: string
  beforePlaceId?: string
  afterPlaceId?: string
  newNonDarkLandmarkPlaceId?: string
  beforeScore?: number
  afterScore?: number
  chosenPayload: AtomicDecisionPayload
  dispatched?: boolean
  uiChanged: boolean
  canonicalProgress: boolean
  completedSubgoalsThisStep?: readonly ObjectiveNode[]
  addedEpisodicBeatsThisStep?: readonly EpisodicBeatRecord[]
  memoryLedger: GenericMemoryLedgerState
  modelRegistry: AgentModelAdapterRegistry
  onRecoveryEvent?: (event: MetaRecoveryTrainingEvent) => Promise<void> | void
  awaitInFlightForDeterministicCalibration?: boolean
  suppressPositiveCredit?: boolean
  isMaintenanceStep?: boolean
}): Promise<{
  semanticOutcomeSummaryTag?: string
  metaReflectionTrace?: AtomicRawTurnMetaReflection
  certifiedMilestoneKey?: string
}> {
  const { state } = params
  if (state.mode === 'off')
    return {}

  // Cache bounded 24-step screenshots for Temporal Filmstrip
  state.frameCache.set(params.stepIndex, {
    stepIndex: params.stepIndex,
    timelineEpoch: state.timelineEpoch,
    beforeBase64: params.beforeObservation.screenshotBase64,
    afterBase64: params.afterObservation.screenshotBase64,
    beforePath: params.beforeObservation.screenshotPath,
    afterPath: params.afterObservation.screenshotPath,
  })
  if (state.frameCache.size > 24) {
    const oldestKey = state.frameCache.keys().next().value
    if (oldestKey !== undefined)
      state.frameCache.delete(oldestKey)
  }

  const beforeSketch = (state.currentStepSketch && state.currentStepSketch.stepIndex === params.stepIndex)
    ? state.currentStepSketch
    : buildSemanticObservationSketch({
        observation: params.beforeObservation,
        stepIndex: params.stepIndex,
        timelineEpoch: state.timelineEpoch,
        sceneKey: params.beforeSceneKey,
        placeId: params.beforePlaceId,
        objectiveScore: params.beforeScore,
      })
  const afterSketch = buildSemanticObservationSketch({
    observation: params.afterObservation,
    stepIndex: params.stepIndex,
    timelineEpoch: state.timelineEpoch,
    sceneKey: params.afterSceneKey,
    placeId: params.afterPlaceId,
    objectiveScore: params.afterScore,
  })

  const wasDispatched = params.dispatched ?? true

  // `R1-06`: Grant `cursorShiftedSinceLastConfirm` ONLY after a directional key action at that
  // matching hub was actually dispatched in Stage 5 and did not remain visibly parked on `rule.focusedTarget`;
  // and clear any residual `cursorShiftedSinceLastConfirm` token whenever a confirm key is actually dispatched at that hub!
  if (
    state.mode === 'active'
    && wasDispatched
    && beforeSketch.interactionRole === 'decision_hub'
    && params.chosenPayload.kind === 'act'
    && params.chosenPayload.action.op === 'press_key'
  ) {
    if (isDirectionalKeyName(params.chosenPayload.action.key)) {
      for (const rule of state.coolingRules) {
        if (rule.timelineEpoch !== state.timelineEpoch || params.stepIndex > rule.expiresAtStep)
          continue
        if (!isConfirmActionSignature(rule.actionSignature))
          continue
        if (!matchesCoolingHub(beforeSketch, rule))
          continue
        const visiblyStuckOnCooledFocus = Boolean(
          rule.focusedTarget
          && afterSketch.focusedTarget
          && normalizeTextForNgrams(rule.focusedTarget) === normalizeTextForNgrams(afterSketch.focusedTarget),
        )
        if (!visiblyStuckOnCooledFocus && (!beforeSketch.focusedTarget || !rule.focusedTarget || params.uiChanged))
          rule.cursorShiftedSinceLastConfirm = true
      }
    }
    else if (isConfirmActionSignature(`press_key:${params.chosenPayload.action.key}`)) {
      for (const rule of state.coolingRules) {
        if (rule.timelineEpoch !== state.timelineEpoch || params.stepIndex > rule.expiresAtStep)
          continue
        if (!isConfirmActionSignature(rule.actionSignature))
          continue
        if (matchesCoolingHub(beforeSketch, rule)) {
          if (rule.cursorShiftedSinceLastConfirm)
            state.currentStepCursorShiftExempted = true
          rule.cursorShiftedSinceLastConfirm = false
        }
      }
    }
  }

  // 1. Append causal step evidence FIRST (`M13-1-R4 P0-01.2` & `M13-1-R7 P1-10 D`):
  //    Separate real failure/undispatched suppression from maintenance credit suppression so valid
  //    maintenance steps evaluate `expectationStatus` honestly and update score high-water baselines silently!
  const hardFailureBeforeAppend = Boolean(params.suppressPositiveCredit || !wasDispatched)
  const effectiveSuppressCredit = Boolean(hardFailureBeforeAppend || params.isMaintenanceStep)
  const appended = appendStepEvidenceToRingBuffer({
    ringBuffer: state.ringBuffer,
    ringCapacity: state.policy.ringCapacity,
    stepIndex: params.stepIndex,
    timelineEpoch: state.timelineEpoch,
    before: beforeSketch,
    after: afterSketch,
    beforeElements: params.beforeObservation.elements,
    beforeViewport: params.beforeObservation.viewport,
    payload: params.chosenPayload,
    uiChanged: params.uiChanged,
    canonicalProgress: params.canonicalProgress,
    suppressPositiveCredit: hardFailureBeforeAppend,
    isMaintenanceStep: params.isMaintenanceStep,
    strategyWriteClusters: state.currentStepWriteClusters,
  })
  state.ringBuffer = appended.ringBuffer

  // 2. Check certified macro milestone ONLY after independent step evidence is non-contradicted (`M13-1-R8 P1-10 D`):
  //    Separate true hard failures (undispatched / defeat-wipeout / contradicted expectation) from pure credit suppression
  //    (maintenance step or non-wait zero-UI-change step) so `isHardFailure` runs first, then `updateBaselineWithoutCredit`,
  //    then `suppressPositiveCredit`.
  const isHardFailure = Boolean(
    hardFailureBeforeAppend
    || appended.latestEvidence.outcome.expectationStatus === 'contradicted',
  )
  const suppressMilestoneCredit = Boolean(
    isHardFailure
    || params.isMaintenanceStep
    || (!params.uiChanged && appended.latestEvidence.expectation.intent !== 'state_wait'),
  )
  const cert = detectCertifiedMacroMilestone({
    tracker: state.heartbeat,
    stepIndex: params.stepIndex,
    objectiveScoreAfter: params.afterScore,
    completedSubgoalsThisStep: params.completedSubgoalsThisStep,
    addedEpisodicBeatsThisStep: params.addedEpisodicBeatsThisStep,
    newNonDarkLandmarkPlaceId: params.newNonDarkLandmarkPlaceId,
    isHardFailure,
    suppressPositiveCredit: suppressMilestoneCredit,
    updateBaselineWithoutCredit: Boolean(params.isMaintenanceStep && !isHardFailure),
  })
  state.heartbeat = cert.tracker
  if (!effectiveSuppressCredit && cert.certifiedMilestoneKey && appended.latestEvidence.outcome.expectationStatus === 'satisfied') {
    appended.latestEvidence.certifiedMilestone = cert.certifiedMilestoneKey
    if (appended.latestEvidence.outcome.netProgress !== 'verified') {
      appended.latestEvidence.outcome = {
        ...appended.latestEvidence.outcome,
        outcomeTag: 'advanced',
        netProgress: 'verified',
        summaryTag: 'advanced (netProgress=verified)',
      }
    }
  }

  // 3. Update Dual-EWMA Stagnation Pressure (`fastPressure`, `slowPressure`)
  state.pressure = updateStagnationPressure({
    ringBuffer: state.ringBuffer,
    writeAttempts: state.writeAttempts,
    timelineEpoch: state.timelineEpoch,
    prevFastPressure: state.pressure.fastPressure,
    prevSlowPressure: state.pressure.slowPressure,
    policy: state.policy,
  })

  // 4. Advance active `RecoveryOverlay`
  if (state.activeOverlay) {
    const overlayRes = advanceRecoveryOverlayOnStep({
      overlay: state.activeOverlay,
      afterSketch,
      stepIndex: params.stepIndex,
      timelineEpoch: state.timelineEpoch,
      hasCertifiedMilestone: Boolean(!effectiveSuppressCredit && cert.certifiedMilestoneKey),
      expectationContradicted: Boolean(effectiveSuppressCredit) || appended.latestEvidence.outcome.expectationStatus === 'contradicted',
    })
    if (!effectiveSuppressCredit) {
      for (const tracker of state.pendingEvaluations) {
        if (overlayRes.overlay.stage === 'probe_succeeded')
          tracker.sawProbeSucceeded = true
      }
    }
    state.activeOverlay = overlayRes.isActive ? overlayRes.overlay : undefined
  }

  // 5. Update and finalize matured `MetaRecoveryTrainingEvent`s (`R0..R3`)
  const executedCanonicalSig = buildCanonicalActionSignature(
    params.chosenPayload,
    beforeSketch,
    params.beforeObservation.elements,
  )
  const remainingEvaluations: PendingRecoveryEvaluationTracker[] = []
  for (const tracker of state.pendingEvaluations) {
    if (tracker.timelineEpoch !== state.timelineEpoch)
      continue
    const atOriginBefore = isSketchAtSameOriginHub(beforeSketch, tracker.originHubId, tracker.originHubSketch)
    const atOriginAfter = isSketchAtSameOriginHub(afterSketch, tracker.originHubId, tracker.originHubSketch)
    // `M13-1-R8 P0-01 ④`: BOTH `R3` exits strictly require non-empty `activeObjectiveIdAtApply`,
    // non-empty `activeObjectiveInstanceIdAtApply`, exact `s.objectiveInstanceId === tracker.activeObjectiveInstanceIdAtApply`,
    // exact `s.completedAtStep === params.stepIndex`, AND independent certified strong completion!
    const completedBoundStrongObjective = Boolean(
      tracker.activeObjectiveIdAtApply
      && tracker.activeObjectiveInstanceIdAtApply
      && params.completedSubgoalsThisStep?.some(
        s => isCertifiedStrongSubgoalCompletion(s)
          && s.objectiveId === tracker.activeObjectiveIdAtApply
          && Boolean(s.objectiveInstanceId)
          && s.objectiveInstanceId === tracker.activeObjectiveInstanceIdAtApply
          && s.completedAtStep !== undefined
          && s.completedAtStep === params.stepIndex,
      ),
    )
    const causallyBoundMilestone = completedBoundStrongObjective
    if (
      cert.certifiedMilestoneKey
      && wasDispatched
      && params.uiChanged
      && !effectiveSuppressCredit
      && params.stepIndex >= tracker.appliedStep
      && appended.latestEvidence.outcome.expectationStatus === 'satisfied'
      && causallyBoundMilestone
    ) {
      tracker.sawCertifiedMilestone = true
    }

    const sameCooledEdge = Boolean(atOriginBefore && tracker.cooledActionSignature) && doesActionMatchCooledSignature({
      cooledActionSignature: tracker.cooledActionSignature!,
      payload: params.chosenPayload,
      beforeSketch,
      beforeElements: params.beforeObservation.elements,
      originFocusedTarget: tracker.originFocusedTarget,
      cursorShiftedSinceLastConfirm: Boolean(state.currentStepCursorShiftExempted),
    })

    const viable = !effectiveSuppressCredit
      && !afterSketch.isDarkFrame
      && afterSketch.interactionRole !== 'modal_prompt'
      && afterSketch.interactionRole !== 'dialogue_advance'

    // `M13-1-R5/R6 P0-01 B`: Alternative-branch `R3` requires the exact same `causallyBoundMilestone`!
    const hasAlternativeBranchCausalBreakthrough = Boolean(
      viable
      && wasDispatched
      && params.uiChanged
      && appended.latestEvidence.outcome.expectationStatus === 'satisfied'
      && causallyBoundMilestone,
    )

    if (effectiveSuppressCredit) {
      tracker.pendingAlternativeExit = false
      tracker.resolvedOriginFocusTrapViaCursorShift = false
      tracker.sawAlternativeBranch = false
      tracker.sawCausalBreakthroughOnAlternativeBranch = false
    }
    else if (atOriginAfter) {
      if (tracker.sawAlternativeBranch || tracker.pendingAlternativeExit)
        tracker.returnedToOriginHubAfterExit = true
      tracker.pendingAlternativeExit = false
      tracker.resolvedOriginFocusTrapViaCursorShift = false
      tracker.sawAlternativeBranch = false
      tracker.sawCausalBreakthroughOnAlternativeBranch = false
    }
    else if (atOriginBefore) {
      const exitedCleanly = Boolean(
        wasDispatched
        && params.uiChanged
        && !sameCooledEdge
        && viable
        && appended.latestEvidence.outcome.expectationStatus !== 'contradicted',
      )
      tracker.pendingAlternativeExit = exitedCleanly
      tracker.resolvedOriginFocusTrapViaCursorShift = Boolean(
        exitedCleanly
        && state.currentStepCursorShiftExempted
        && tracker.verdict.classification === 'affordance_misgrounding'
        && afterSketch.placeId
        && afterSketch.placeId !== tracker.originHubSketch.placeId,
      )
      tracker.sawAlternativeBranch = false
    }
    else if (
      tracker.pendingAlternativeExit
      && viable
      && wasDispatched
      && params.uiChanged
      && appended.latestEvidence.outcome.expectationStatus === 'satisfied'
    ) {
      tracker.sawAlternativeBranch = true
      if (hasAlternativeBranchCausalBreakthrough)
        tracker.sawCausalBreakthroughOnAlternativeBranch = true
    }
    else if (tracker.sawAlternativeBranch && hasAlternativeBranchCausalBreakthrough) {
      tracker.sawCausalBreakthroughOnAlternativeBranch = true
    }

    const midEvalStep = tracker.appliedStep + Math.floor((tracker.evaluateAtStep - tracker.appliedStep) / 2)
    if (params.stepIndex > midEvalStep && tracker.cooledActionSignature && atOriginBefore) {
      if (
        wasDispatched
        && sameCooledEdge
        && appended.latestEvidence.outcome.expectationStatus !== 'satisfied'
      ) {
        tracker.relapsedCooledActionInSecondHalf = true
      }
    }

    if (params.stepIndex >= tracker.evaluateAtStep || tracker.sawCertifiedMilestone) {
      const graded = gradeRecoveryTracker({
        tracker,
        afterSketch,
        pressureNow: state.pressure,
        policy: state.policy,
      })
      const event: MetaRecoveryTrainingEvent = {
        schemaVersion: 'meta_recovery_event.v1',
        eventId: tracker.eventId,
        sessionId: params.sessionId,
        gameId: params.gameId,
        timelineEpoch: tracker.timelineEpoch,
        triggerStep: tracker.triggerStep,
        appliedStep: tracker.appliedStep,
        evaluatedAtStep: params.stepIndex,
        triggerReason: tracker.triggerReason,
        classification: tracker.verdict.classification,
        confidence: tracker.verdict.confidence,
        diagnosisSummary: tracker.verdict.diagnosisSummary,
        falsifiedBeliefSummary: tracker.verdict.falsifiedBeliefSummary,
        retractedMemoryKeys: tracker.retractedMemoryKeys,
        counterRuleSummary: tracker.counterRuleSummary,
        selectedPlanId: tracker.selectedPlanId,
        cooledActionSignature: tracker.cooledActionSignature,
        redirectCount: tracker.redirectCount,
        dismissExemptCount: tracker.dismissExemptCount,
        pressureAtTrigger: tracker.pressureAtTrigger,
        pressureAtEvaluation: {
          fast: state.pressure.fastPressure,
          slow: state.pressure.slowPressure,
        },
        filmstripSteps: tracker.filmstripSteps,
        outcomeGrade: graded.grade,
        outcomeReason: graded.reason,
      }
      state.emittedRecoveryEvents.push(event)
      if (params.onRecoveryEvent)
        await params.onRecoveryEvent(event)
    }
    else {
      remainingEvaluations.push(tracker)
    }
  }
  state.pendingEvaluations = remainingEvaluations
  state.currentStepCursorShiftExempted = undefined
  state.currentStepSketch = undefined

  // 6. Check whether to dispatch async single-in-flight `Reflector` (`R1-13`: never overwrite an unconsumed `state.mailbox` packet!)
  const resolvedReflector = resolveReflectorModelAdapter(params.modelRegistry)
  if (resolvedReflector && !state.mailbox) {
    const trig = evaluateReflectionTrigger({
      mode: state.mode,
      heartbeatMode: state.heartbeatMode,
      policy: state.policy,
      tracker: state.heartbeat,
      pressure: state.pressure,
      stepIndex: params.stepIndex,
      inFlight: state.inFlight,
      inFlightStartedAtMs: state.inFlightStartedAtMs,
    })

    if (trig.expiredStaleInFlight) {
      if (state.inFlightAbortController) {
        try {
          state.inFlightAbortController.abort(new Error('Reflector inFlightTimeoutMs exceeded'))
        }
        catch {
          // Ignore abort errors
        }
      }
      state.reflectorTimeouts += 1
      state.inFlight = false
      state.inFlightRequestId = undefined
      state.inFlightStartedAtMs = undefined
      state.inFlightAbortController = undefined
    }

    if (trig.shouldTrigger && trig.reason && !state.mailbox) {
      const requestId = `${params.sessionId}:mrs:s${params.stepIndex}:e${state.timelineEpoch}`
      const filmstrip = selectTemporalFilmstripFrames({
        ringBuffer: state.ringBuffer,
        frameCache: state.frameCache,
        timelineEpoch: state.timelineEpoch,
        currentStep: params.stepIndex,
        pressure: state.pressure,
      })
      const epochEvs = state.ringBuffer.filter(e => e.timelineEpoch === state.timelineEpoch)
      const latestContradictedHubEv = [...epochEvs]
        .reverse()
        .find(e => e.before.interactionRole === 'decision_hub' && e.outcome.expectationStatus === 'contradicted')
        ?? [...epochEvs].reverse().find(e => e.before.interactionRole === 'decision_hub')
      const recentHubSketch = latestContradictedHubEv?.before
      const validViewport = (vp?: { width: number, height: number }): { width: number, height: number } | undefined => (
        vp
        && Number.isInteger(vp.width)
        && Number.isInteger(vp.height)
        && vp.width > 2
        && vp.height > 2
          ? { width: vp.width, height: vp.height }
          : undefined
      )
      let originHubSketchForPacket: SemanticObservationSketch
      let originElementsForPacket: AtomicUiElement[] | undefined
      let snapshotViewport: { width: number, height: number } | undefined
      if (latestContradictedHubEv) {
        originHubSketchForPacket = structuredClone(latestContradictedHubEv.before)
        originElementsForPacket = latestContradictedHubEv.beforeElements
          ? structuredClone(latestContradictedHubEv.beforeElements)
          : undefined
        snapshotViewport = validViewport(latestContradictedHubEv.beforeViewport)
          ?? validViewport(params.afterObservation.viewport)
      }
      else if (afterSketch.interactionRole === 'decision_hub') {
        originHubSketchForPacket = structuredClone(afterSketch)
        originElementsForPacket = structuredClone(params.afterObservation.elements)
        snapshotViewport = validViewport(params.afterObservation.viewport)
      }
      else {
        originHubSketchForPacket = structuredClone(beforeSketch)
        originElementsForPacket = structuredClone(params.beforeObservation.elements)
        snapshotViewport = validViewport(params.beforeObservation.viewport)
          ?? validViewport(params.afterObservation.viewport)
      }
      const originActionSigForPacket = latestContradictedHubEv?.expectation.actionSignature
        ?? state.pressure.topRepeatedActionSignature
      const afterModalState = detectGenericModalPanelState(params.afterObservation)
      const candidatePlans = enumerateSafeRecoveryPlans({
        latestSketch: afterSketch,
        recentHubSketch,
        originActionSignature: originActionSigForPacket,
        runPolicy: params.runPolicy,
        hasSavedCheckpoints: params.hasSavedCheckpoints,
        goalMode: params.goalMode,
        modalPanelKind: afterModalState.panelKind,
      })
      const ledgerClone = structuredClone(params.memoryLedger)
      const presentedEntries = extractPresentedMemoryEntries(ledgerClone)
      const snapshot: MetaReflectorSnapshotInput = {
        requestId,
        sessionId: params.sessionId,
        gameId: params.gameId,
        goal: params.goal,
        goalMode: params.goalMode,
        timelineEpoch: state.timelineEpoch,
        memoryRevisionAtRequest: params.memoryLedger.revision,
        requestedAtStep: params.stepIndex,
        triggerReason: trig.reason,
        pressure: structuredClone(state.pressure),
        recentEvidences: structuredClone(epochEvs.slice(-24)),
        memoryLedgerSnapshot: ledgerClone,
        presentedEntries,
        originHubSketch: originHubSketchForPacket,
        originElements: originElementsForPacket,
        originActionSignature: originActionSigForPacket,
        viewport: snapshotViewport,
        modalPanelKind: afterModalState.panelKind,
        candidatePlans,
        filmstrip,
      }

      const abortController = new AbortController()
      state.inFlight = true
      state.inFlightRequestId = requestId
      state.inFlightStartedAtMs = Date.now()
      state.inFlightAbortController = abortController
      state.currentStepTriggeredReason = trig.reason
      state.heartbeat = {
        ...state.heartbeat,
        lastRequestStep: params.stepIndex,
        calls: state.heartbeat.calls + 1,
      }

      const triggerReason = trig.reason
      const pressureAtTrigger = {
        fast: state.pressure.fastPressure,
        slow: state.pressure.slowPressure,
      }
      const filmstripSteps = filmstrip.map(f => f.stepIndex)

      // `R1-13` + `V1-06`: Universal hard deadline timer across BOTH standard async mode and
      // `awaitInFlightForDeterministicCalibration`, preventing late completions from entering `mailbox`
      // even when `maxReflectionsPerSession` stops future `evaluateReflectionTrigger` polls!
      const timeoutMs = Math.max(1, state.policy.inFlightTimeoutMs)
      const deadline = Date.now() + timeoutMs
      const expire = () => {
        if (state.inFlightRequestId !== requestId)
          return
        state.reflectorTimeouts += 1
        state.inFlight = false
        state.inFlightRequestId = undefined
        state.inFlightStartedAtMs = undefined
        state.inFlightAbortController = undefined
        try {
          abortController.abort(new Error('Reflector inFlightTimeoutMs exceeded'))
        }
        catch {
          // Ignore abort errors
        }
      }
      const deadlineTimer = setTimeout(expire, timeoutMs)

      const task = invokeMetaReflector({
        adapter: resolvedReflector.registration.implementation,
        snapshot,
        timeoutMs,
        signal: abortController.signal,
      })
        .then((res) => {
          if (state.inFlightRequestId !== requestId)
            return
          if (Date.now() >= deadline) {
            expire()
            return
          }
          state.inFlight = false
          state.inFlightRequestId = undefined
          state.inFlightStartedAtMs = undefined
          state.inFlightAbortController = undefined
          state.reflectorCallsCompleted += 1
          state.reflectorTotalLatencyMs += res.latencyMs
          state.heartbeat = {
            ...state.heartbeat,
            lastCompletedStep: params.stepIndex,
          }
          // Discard immediately if worldline changed while in flight or mailbox already holds an unconsumed verdict
          if (snapshot.timelineEpoch !== state.timelineEpoch || state.mailbox)
            return
          state.mailbox = {
            requestId,
            requestedAtStep: snapshot.requestedAtStep,
            timelineEpoch: snapshot.timelineEpoch,
            memoryRevisionAtRequest: snapshot.memoryRevisionAtRequest,
            triggerReason,
            pressureAtTrigger,
            verdict: res.verdict,
            candidatePlans,
            filmstripSteps,
            presentedEntries,
            originHubSketch: originHubSketchForPacket,
            originElements: originElementsForPacket,
            originActionSignature: originActionSigForPacket,
            viewport: snapshotViewport,
            recentEvidencesAtRequest: snapshot.recentEvidences,
            latencyMs: res.latencyMs,
            model: res.model,
          }
        })
        .catch((err) => {
          if (state.inFlightRequestId !== requestId)
            return
          const isWorldlineAbort = snapshot.timelineEpoch !== state.timelineEpoch
          if (!isWorldlineAbort) {
            const errMsg = err instanceof Error ? `${err.name}: ${err.message}` : String(err)
            if (err instanceof ReflectorParseError) {
              state.reflectorParseFailures += 1
            }
            else if (
              abortController.signal.aborted
              || /timeout|timed\s*out|aborted|AbortError/i.test(errMsg)
            ) {
              state.reflectorTimeouts += 1
            }
            else {
              state.reflectorTransportFailures += 1
            }
          }
          state.inFlight = false
          state.inFlightRequestId = undefined
          state.inFlightStartedAtMs = undefined
          state.inFlightAbortController = undefined
        })
        .finally(() => {
          clearTimeout(deadlineTimer)
        })

      state.inFlightPromise = task
      if (params.awaitInFlightForDeterministicCalibration) {
        let waitHandle: ReturnType<typeof setTimeout> | undefined
        await Promise.race([
          task,
          new Promise<void>((resolve) => {
            waitHandle = setTimeout(() => {
              expire()
              resolve()
            }, Math.max(50, timeoutMs))
          }),
        ]).finally(() => {
          if (waitHandle !== undefined)
            clearTimeout(waitHandle)
        })
      }
    }
  }

  const metaReflectionTrace: AtomicRawTurnMetaReflection = {
    mode: state.mode,
    heartbeatMode: state.heartbeatMode,
    timelineEpoch: state.timelineEpoch,
    fastPressure: state.pressure.fastPressure,
    slowPressure: state.pressure.slowPressure,
    stepStagnationScore: state.pressure.stepScore,
    ...(state.pressure.dominantPeriod !== undefined ? { dominantPeriod: state.pressure.dominantPeriod } : {}),
    semanticOutcomeTag: appended.latestEvidence.outcome.outcomeTag,
    canonicalActionSignature: executedCanonicalSig,
    actionSignatureVersion: 'mrs.v1',
    ...(state.currentStepActiveEventId ? { activeEventIdAtDecision: state.currentStepActiveEventId } : {}),
    ...(state.currentStepActiveOverlayId ? { overlayIdAtDecision: state.currentStepActiveOverlayId } : {}),
    ...(state.currentStepActiveDirectiveLine ? { activeDirectiveLine: state.currentStepActiveDirectiveLine } : {}),
    ...(state.currentStepTriggeredReason ? { triggeredThisStep: state.currentStepTriggeredReason } : {}),
    ...(state.currentStepConsumedVerdict ? { consumedVerdict: state.currentStepConsumedVerdict } : {}),
    ...(state.activeOverlay
      ? {
          activeOverlay: {
            overlayId: state.activeOverlay.overlayId,
            planId: state.activeOverlay.planId,
            stage: state.activeOverlay.stage,
            remainingSteps: Math.max(0, state.activeOverlay.expiresAtStep - params.stepIndex),
          },
        }
      : {}),
    ...(state.currentStepArbitration ? { arbitration: state.currentStepArbitration } : {}),
  }

  return {
    semanticOutcomeSummaryTag: appended.latestEvidence.outcome.summaryTag,
    metaReflectionTrace,
    ...(cert.certifiedMilestoneKey ? { certifiedMilestoneKey: cert.certifiedMilestoneKey } : {}),
  }
}
