import type { AtomicSurfaceObservation } from '../src/contracts/surface'
import type {
  EpistemicPolicy,
  RegisteredObstacleAffordance,
} from '../src/epistemic/epistemic-contracts'
import type {
  EpistemicSupervisor,
  ExternalHypothesisCandidateDraft,
  LocalProbeAttemptRecord,
  TrustedObservedEvidenceRecord,
} from '../src/epistemic/epistemic-supervisor'
import type { SemanticPredicate } from '../src/objectives/predicates'

import { describe, expect, it } from 'vitest'

import * as v from 'valibot'

import {
  EpistemicProbeContractSchema,
  hasBoundedRawCandidateDraftAst,
  hasBoundedRawPredicateAst,
  isSafeBoundedPredicatePattern,
  isSafeBoundedSemanticPredicate,
  isStrongObservableSignal,
  isStrongVerificationPredicate,
  materializeBoundedRegisteredAffordanceAst,
  ObservableSignalSchema,
  RegisteredObstacleAffordanceSchema,
  resolveEpistemicPolicy,
  SafeSemanticPredicateSchema,
  toExactCostMicros,
} from '../src/epistemic/epistemic-contracts'
import {
  buildGroundedEpistemicQuery,
  computeCanonicalImpasseFingerprint,
  computeDistanceAwareExpiresAtStep,
  computeObservationContentDigest,
  computeObservationIntegrityDigest,
  createEpistemicSupervisorWithAuditor,
  createHostLeakGuard,
  createTrustedObservedEvidenceFromSurface,
  deriveKnowledgeProvenance,
  detectAndAuthorizeEpistemicEscalation,
  inspectEpistemicRequestEgressPrivacy,
  isAffordanceGroundedInAuthorizedObservations,
  isSensitiveCredentialKeyName,
} from '../src/epistemic/epistemic-supervisor'

function makeMockObservation(params: {
  id: string
  hash: string
  title?: string
  texts?: string[]
  elementNames?: string[]
  disabledElements?: ReadonlySet<string>
  capturedAt?: string
}): AtomicSurfaceObservation {
  return {
    observationId: params.id,
    surfaceHash: params.hash,
    title: params.title ?? 'GameAlpha',
    viewport: { width: 1280, height: 720 },
    hasCanvas: true,
    hasActiveDialog: false,
    visibleTextBlocks: (params.texts ?? []).map((text, idx) => ({
      region: `region_${idx}`,
      text,
    })),
    elements: (params.elementNames ?? []).map((name, idx) => ({
      ref: `e${idx + 1}`,
      source: 'dom',
      role: 'button',
      tag: 'button',
      name,
      disabled: params.disabledElements?.has(name) ?? false,
      bbox: { x: 20 * idx, y: 20, width: 80, height: 32 },
    })),
    capturedAt: params.capturedAt ?? '2026-12-13T00:00:00.000Z',
    evidenceRefs: [`ev:${params.id}`],
  }
}

function makeEvidenceMap(
  entries: ReadonlyArray<{
    evidenceId: string
    mapKeyOverride?: string
    stepIndex: number
    timelineId?: string
    timelineEpoch?: number
    hash?: string
    title?: string
    texts?: string[]
    elementNames?: string[]
    disabledElements?: ReadonlySet<string>
    obstacleContextTag?: string
    allowedKeys?: readonly string[]
  }>,
): Record<string, TrustedObservedEvidenceRecord> {
  const out: Record<string, TrustedObservedEvidenceRecord> = {}
  for (const item of entries) {
    const obs = makeMockObservation({
      id: item.evidenceId,
      hash: item.hash ?? `hash-${item.evidenceId}`,
      title: item.title ?? 'GameAlpha',
      texts: item.texts ?? ['DoorMechanismB remains sealed.'],
      elementNames: item.elementNames ?? ['DoorMechanismB', 'ConsoleA'],
      disabledElements: item.disabledElements,
    })
    const key = item.mapKeyOverride ?? item.evidenceId
    out[key] = createTrustedObservedEvidenceFromSurface(obs, {
      evidenceId: item.evidenceId,
      timelineId: item.timelineId ?? 'tl-primary',
      timelineEpoch: item.timelineEpoch ?? 1,
      stepIndex: item.stepIndex,
      obstacleContextTag: item.obstacleContextTag,
      allowedKeys: item.allowedKeys,
    })
  }
  return out
}

function registerExhaustedProbesOnSandbox(params: {
  supervisor: EpistemicSupervisor
  targetObstacleId: string
  stepIndex: number
}): LocalProbeAttemptRecord[] {
  const tlId = params.supervisor.sandbox.getTimelineId()
  const epoch = params.supervisor.sandbox.getTimelineEpoch()
  const currentWorldStep = params.supervisor.sandbox.getWorldlineStep()
  const s0 = Math.max(currentWorldStep, Math.max(0, params.stepIndex - 1))
  const attempts = [
    {
      attemptId: `att-1-${params.targetObstacleId}-${params.stepIndex}`,
      probeSignature: 'click:DoorMechanismB:direct',
      affordanceId: 'aff-local-1',
      targetObstacleId: params.targetObstacleId,
      timelineId: tlId,
      timelineEpoch: epoch,
      stepIndex: s0,
      outcome: 'contradicted' as const,
    },
    {
      attemptId: `att-2-${params.targetObstacleId}-${params.stepIndex}`,
      probeSignature: 'click:ConsoleA:default',
      affordanceId: 'aff-local-2',
      targetObstacleId: params.targetObstacleId,
      timelineId: tlId,
      timelineEpoch: epoch,
      stepIndex: params.stepIndex,
      outcome: 'contradicted' as const,
    },
  ]
  return attempts.map(a => params.supervisor.sandbox.recordTrustedLocalProbeAttempt(a))
}

function makeExhaustedLocalProbeAttempts(params: {
  targetObstacleId: string
  stepIndex: number
  timelineId?: string
  timelineEpoch?: number
}): LocalProbeAttemptRecord[] {
  const s0 = Math.max(0, params.stepIndex - 1)
  return [
    {
      attemptId: `att-1-${params.targetObstacleId}-${params.stepIndex}`,
      probeSignature: 'click:DoorMechanismB:direct',
      affordanceId: 'aff-local-1',
      targetObstacleId: params.targetObstacleId,
      timelineId: params.timelineId ?? 'tl-primary',
      timelineEpoch: params.timelineEpoch ?? 1,
      stepIndex: s0,
      outcome: 'contradicted',
    },
    {
      attemptId: `att-2-${params.targetObstacleId}-${params.stepIndex}`,
      probeSignature: 'click:ConsoleA:default',
      affordanceId: 'aff-local-2',
      targetObstacleId: params.targetObstacleId,
      timelineId: params.timelineId ?? 'tl-primary',
      timelineEpoch: params.timelineEpoch ?? 1,
      stepIndex: params.stepIndex,
      outcome: 'contradicted',
    },
  ]
}

function makeAffordanceFromDraft(
  blockedGoalId: string,
  draft: ExternalHypothesisCandidateDraft,
  affordanceId = 'aff_registered_1',
): RegisteredObstacleAffordance {
  return {
    affordanceId,
    blockedGoalId,
    probeContract: draft.probeContract,
    preconditions: draft.preconditions ?? [],
    expectedObservableSignal: draft.expectedObservableSignal,
    falsificationSignals: draft.falsificationSignals,
    ...(draft.estimatedStepsToVerificationPoint !== undefined
      ? { estimatedStepsToVerificationPoint: draft.estimatedStepsToVerificationPoint }
      : {}),
    ...(draft.maximumProbes !== undefined ? { maximumProbes: draft.maximumProbes } : {}),
  }
}

const ACTIVE_POLICY: EpistemicPolicy = resolveEpistemicPolicy({
  mode: 'on_impasse',
  capabilities: ['epistemic.search', 'epistemic.consult'],
  maxConcurrentRequests: 1,
  maxRequestsPerCampaign: 16,
  maxCampaignCost: 30,
  escalationCooldownSteps: 8,
  permitTtlSteps: 4,
  allowVisualEvidence: true,
  persistVerifiedKnowledge: true,
})

function admitHypothesisViaFullPipeline(params: {
  supervisor: EpistemicSupervisor
  stepIndex: number
  goalId: string
  requestId: string
  draft: ExternalHypothesisCandidateDraft
  policy?: EpistemicPolicy
}) {
  const tlId = params.supervisor.sandbox.getTimelineId()
  const epoch = params.supervisor.sandbox.getTimelineEpoch()
  const evId = `obs:${params.requestId}-${params.stepIndex}`
  const obsMap = makeEvidenceMap([
    {
      evidenceId: evId,
      timelineId: tlId,
      timelineEpoch: epoch,
      stepIndex: params.stepIndex,
      texts: ['DoorMechanismB sealed by ConsoleA'],
      elementNames: ['DoorMechanismB', 'ConsoleA'],
      obstacleContextTag: params.goalId,
    },
  ])

  const registeredProbes = registerExhaustedProbesOnSandbox({
    supervisor: params.supervisor,
    targetObstacleId: params.goalId,
    stepIndex: params.stepIndex,
  })

  const issued = params.supervisor.authorizeAndIssuePermit({
    requestId: params.requestId,
    escalation: {
      stepIndex: params.stepIndex,
      policy: params.policy ?? { ...ACTIVE_POLICY, escalationCooldownSteps: 1 },
      blockedGoalId: params.goalId,
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
      evidenceRefs: [evId],
      observedEvidenceById: obsMap,
      attemptedLocalProbes: registeredProbes,
      registeredAffordances: [makeAffordanceFromDraft(params.goalId, params.draft)],
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
      localMrsExhausted: true,
    },
    candidateTerms: [
      { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [evId], confidence: 0.96 },
      { text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: [evId], confidence: 0.95 },
    ],
  })

  const permit = issued.queryResult!.permit!
  const request = issued.queryResult!.request!
  const consumed = params.supervisor.permitGate.consumeOutboundPermit({
    permit,
    request,
    expectedCapability: 'epistemic.search',
    currentStep: params.stepIndex,
  })
  expect(consumed.ok).toBe(true)
  if (!consumed.ok)
    throw new Error(`Expected permit consumption success: ${consumed.reason}`)

  const settled = params.supervisor.quarantine.ingestExternalEvidenceWithSettlement({
    request,
    executionToken: consumed.executionToken,
    candidateDrafts: [params.draft],
  })
  expect(settled.settlement).toEqual({ permitTerminated: true, slotReleased: true })
  expect(settled.receipt.status).toBe('hypothesis_available')
  return params.supervisor.sandbox.getHypothesis(settled.receipt.hypothesisIds[0]!)!
}

describe('m13-3-r4 epistemic supervisor, dual clocks, immutable temporal ledgers, affordance quarantine, and provenance', () => {
  it('group 1 (P1-01): rejects summary-only counts without authoritative local probe records, survival preemption, active R2/R3 recovery, untried affordances, and conflicting obstacle tags', () => {
    const matchingObs = makeEvidenceMap([
      {
        evidenceId: 'obs:10',
        stepIndex: 10,
        texts: ['DoorMechanismB locked'],
        elementNames: ['DoorMechanismB'],
        obstacleContextTag: 'goal_open_door_mechanism_b',
      },
    ])

    // 1. Summary counts alone (`distinctLocalProbes: 5, contradictedPredictions: 4`) WITHOUT authoritative `attemptedLocalProbes` MUST reject!
    expect(
      detectAndAuthorizeEpistemicEscalation({
        stepIndex: 10,
        timelineEpoch: 1,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        distinctLocalProbes: 5,
        contradictedPredictions: 4,
        localAffordableActionsExhausted: true,
        localMrsExhausted: true,
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    // High-risk category WITHOUT an authoritative safe-inspection record MUST also reject!
    expect(
      detectAndAuthorizeEpistemicEscalation({
        stepIndex: 10,
        timelineEpoch: 1,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'high_risk_unknown',
        highIrreversibleRisk: true,
        minimumSafeInspectionCompleted: true,
        unresolvedQuestion: 'Will pulling LeverB destroy EmblemKey?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        distinctLocalProbes: 2,
        contradictedPredictions: 0,
        localAffordableActionsExhausted: true,
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    // High-risk WITH an ordinary `outcome: 'contradicted'` probe (NOT `safe_inspection`) MUST reject (`P1-01` `S:466`)!
    expect(
      detectAndAuthorizeEpistemicEscalation({
        stepIndex: 10,
        timelineEpoch: 1,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'high_risk_unknown',
        highIrreversibleRisk: true,
        minimumSafeInspectionCompleted: true,
        unresolvedQuestion: 'Will pulling LeverB destroy EmblemKey?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        attemptedLocalProbes: [
          {
            attemptId: 'att-wrong-kind-high-risk',
            probeSignature: 'click:LeverB:pull',
            targetObstacleId: 'goal_open_door_mechanism_b',
            timelineId: 'tl-primary',
            timelineEpoch: 1,
            stepIndex: 10,
            outcome: 'contradicted',
            evidenceRef: 'obs:10',
          },
        ],
        distinctLocalProbes: 1,
        consecutiveNoEffectSteps: 2,
        contradictedPredictions: 1,
        localAffordableActionsExhausted: true,
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    // `P1-01` R6 Gate 3 separation: High-risk WITH `>= 2` distinct ordinary `contradicted` probes (satisfying normal `localExhausted`)
    // and ZERO `safe_inspection` records MUST STILL reject (`local_mrs_not_exhausted`)!
    expect(
      detectAndAuthorizeEpistemicEscalation({
        stepIndex: 10,
        timelineEpoch: 1,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'high_risk_unknown',
        highIrreversibleRisk: true,
        minimumSafeInspectionCompleted: true,
        unresolvedQuestion: 'Will pulling LeverB destroy EmblemKey?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        attemptedLocalProbes: makeExhaustedLocalProbeAttempts({
          targetObstacleId: 'goal_open_door_mechanism_b',
          stepIndex: 10,
        }),
        distinctLocalProbes: 2,
        consecutiveNoEffectSteps: 3,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    // Non-integer / NaN `minDistinctLocalProbes` MUST fail closed (`P1-01` `R4 L124`)!
    expect(
      detectAndAuthorizeEpistemicEscalation({
        stepIndex: 10,
        timelineEpoch: 1,
        policy: ACTIVE_POLICY,
        minDistinctLocalProbes: Number.NaN,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        attemptedLocalProbes: makeExhaustedLocalProbeAttempts({
          targetObstacleId: 'goal_open_door_mechanism_b',
          stepIndex: 10,
        }),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    // High-risk WITH an authoritative `safe_inspection` record on the active timeline authorizes cleanly!
    expect(
      detectAndAuthorizeEpistemicEscalation({
        stepIndex: 10,
        timelineEpoch: 1,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'high_risk_unknown',
        highIrreversibleRisk: true,
        minimumSafeInspectionCompleted: true,
        unresolvedQuestion: 'Will pulling LeverB destroy EmblemKey?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        attemptedLocalProbes: [
          {
            attemptId: 'att-safe-insp-10',
            probeSignature: 'inspect:LeverB: inscription',
            targetObstacleId: 'goal_open_door_mechanism_b',
            timelineId: 'tl-primary',
            timelineEpoch: 1,
            stepIndex: 10,
            outcome: 'safe_inspection',
            evidenceRef: 'obs:10',
          },
        ],
        distinctLocalProbes: 1,
        contradictedPredictions: 0,
        localAffordableActionsExhausted: true,
      }).authorized,
    ).toBe(true)

    // Stateful Supervisor MUST reject unrecorded caller `attemptedLocalProbes` & unrecorded `mrsRecoveryGrades` (`P1-01`)!
    const { supervisor: authLedgerSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    expect(
      authLedgerSup.detectAndAuthorize({
        stepIndex: 10,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        attemptedLocalProbes: makeExhaustedLocalProbeAttempts({
          targetObstacleId: 'goal_open_door_mechanism_b',
          stepIndex: 10,
        }),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    // Register 2 distinct failed probes (1 contradicted + 1 no_effect): caller `mrsRecoveryGrades: ['R0']` alone still rejects until authoritative `recordTrustedRecoveryEvent` is recorded!
    authLedgerSup.sandbox.recordTrustedLocalProbeAttempt({
      attemptId: 'att-mrs-1',
      probeSignature: 'click:DoorMechanismB:1',
      targetObstacleId: 'goal_open_door_mechanism_b',
      stepIndex: 10,
      outcome: 'contradicted',
    })
    authLedgerSup.sandbox.recordTrustedLocalProbeAttempt({
      attemptId: 'att-mrs-2',
      probeSignature: 'click:ConsoleA:2',
      targetObstacleId: 'goal_open_door_mechanism_b',
      stepIndex: 10,
      outcome: 'no_effect',
    })
    expect(
      authLedgerSup.detectAndAuthorize({
        stepIndex: 10,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        distinctLocalProbes: 2,
        contradictedPredictions: 1,
        localAffordableActionsExhausted: true,
        mrsRecoveryGrades: ['R0'],
        localMrsExhausted: true,
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    const exactDoorFp = computeCanonicalImpasseFingerprint({
      blockedGoalId: 'goal_open_door_mechanism_b',
      category: 'unknown_mechanic',
    })
    const differentFrontierFp = computeCanonicalImpasseFingerprint({
      blockedGoalId: 'goal_open_door_mechanism_b',
      category: 'unknown_mechanic',
      blockedFrontierFingerprint: 'frontier_north_wing',
    })
    const mechanismV1Fp = computeCanonicalImpasseFingerprint({
      blockedGoalId: 'goal_open_door_mechanism_b',
      category: 'unknown_mechanic',
      verifiedMechanismVersion: 1,
    })

    // `P1-01` R7: Recording `R0` / `R3` under the SAME `blockedGoalId` but DIFFERENT `impasseFingerprint` (different frontier or mechanism version)
    // MUST NOT satisfy Gate 3 exhaustion for the current obstacle and MUST NOT bleed into `incident.recoveryEventIds`!
    authLedgerSup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-other-frontier-r0',
      stepIndex: 10,
      timelineEpoch: 1,
      incidentId: 'inc-other-frontier',
      blockedGoalId: 'goal_open_door_mechanism_b',
      impasseFingerprint: differentFrontierFp,
      grade: 'R0',
    })
    authLedgerSup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-old-mech-v1-r3',
      stepIndex: 10,
      timelineEpoch: 1,
      incidentId: 'inc-old-v1',
      blockedGoalId: 'goal_open_door_mechanism_b',
      impasseFingerprint: mechanismV1Fp,
      grade: 'R3',
    })
    expect(
      authLedgerSup.detectAndAuthorize({
        stepIndex: 10,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        distinctLocalProbes: 2,
        contradictedPredictions: 1,
        localAffordableActionsExhausted: true,
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    authLedgerSup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-mrs-r0-auth',
      stepIndex: 10,
      timelineEpoch: 1,
      incidentId: 'inc-local-mrs',
      blockedGoalId: 'goal_open_door_mechanism_b',
      impasseFingerprint: exactDoorFp,
      grade: 'R0',
    })
    const authorizedWithAuthoritativeRecovery = authLedgerSup.detectAndAuthorize({
      stepIndex: 10,
      policy: ACTIVE_POLICY,
      blockedGoalId: 'goal_open_door_mechanism_b',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does DoorMechanismB open?',
      evidenceRefs: ['obs:10'],
      observedEvidenceById: matchingObs,
      distinctLocalProbes: 2,
      contradictedPredictions: 1,
      localAffordableActionsExhausted: true,
      // Spoofed caller `recoveryEventIds` AND mismatched-fingerprint `rec-other-frontier-r0` / `rec-old-mech-v1-r3` MUST ALL be excluded!
      recoveryEventIds: ['spoofed-unverified-recovery-id-999'],
    })
    expect(authorizedWithAuthoritativeRecovery.authorized).toBe(true)
    expect(authorizedWithAuthoritativeRecovery.incident?.recoveryEventIds).toEqual(['rec-mrs-r0-auth'])

    // 1b. `P1-01` R8 (`S81-91, 230-255, 546-550`):
    // - Distinct non-ASCII CJK frontiers (`"东门"` vs `"西门"`, and omitted `undefined` vs `""`) under the SAME `blockedGoalId`
    //   MUST produce distinct `semanticFingerprint`s!
    // - Recovery events whose `blockedGoalId` equals `blockedFrontierFingerprint` (`"东门"`) or another goal instead of the actual
    //   `blockedGoalId` MUST be strictly rejected EVEN WHEN `impasseFingerprint` matches!
    const fpEastGate = computeCanonicalImpasseFingerprint({
      blockedGoalId: 'goal_cjk_gate_puzzle',
      category: 'unknown_mechanic',
      blockedFrontierFingerprint: '东门',
    })
    const fpWestGate = computeCanonicalImpasseFingerprint({
      blockedGoalId: 'goal_cjk_gate_puzzle',
      category: 'unknown_mechanic',
      blockedFrontierFingerprint: '西门',
    })
    const fpOmittedFrontier = computeCanonicalImpasseFingerprint({
      blockedGoalId: 'goal_cjk_gate_puzzle',
      category: 'unknown_mechanic',
    })
    const fpEmptyFrontier = computeCanonicalImpasseFingerprint({
      blockedGoalId: 'goal_cjk_gate_puzzle',
      category: 'unknown_mechanic',
      blockedFrontierFingerprint: '',
    })
    expect(fpEastGate).not.toBe(fpWestGate)
    expect(fpOmittedFrontier).not.toBe(fpEmptyFrontier)
    expect(fpEastGate).not.toBe(fpOmittedFrontier)

    const { supervisor: cjkFpSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    cjkFpSup.sandbox.recordTrustedLocalProbeAttempt({
      attemptId: 'att-cjk-west-1',
      probeSignature: 'click:DoorMechanismB:west_panel',
      targetObstacleId: 'goal_cjk_gate_puzzle',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 10,
      outcome: 'contradicted',
    })
    cjkFpSup.sandbox.recordTrustedLocalProbeAttempt({
      attemptId: 'att-cjk-west-2',
      probeSignature: 'push:DoorMechanismB:west_latch',
      targetObstacleId: 'goal_cjk_gate_puzzle',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 10,
      outcome: 'no_effect',
    })
    // Record R0 and R3 for `"东门"` under the same goal, PLUS a wrong-goal R0 carrying `fpWestGate` (and frontier-as-goal `"西门"` carrying `fpWestGate`)!
    cjkFpSup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-cjk-east-r0',
      stepIndex: 10,
      timelineEpoch: 1,
      incidentId: 'inc-east',
      blockedGoalId: 'goal_cjk_gate_puzzle',
      impasseFingerprint: fpEastGate,
      grade: 'R0',
    })
    cjkFpSup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-cjk-east-r3',
      stepIndex: 10,
      timelineEpoch: 1,
      incidentId: 'inc-east-r3',
      blockedGoalId: 'goal_cjk_gate_puzzle',
      impasseFingerprint: fpEastGate,
      grade: 'R3',
    })
    cjkFpSup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-cjk-wrong-goal-same-fp',
      stepIndex: 10,
      timelineEpoch: 1,
      incidentId: 'inc-wrong-goal',
      blockedGoalId: 'goal_unrelated_other_quest',
      impasseFingerprint: fpWestGate,
      grade: 'R0',
    })
    cjkFpSup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-cjk-frontier-as-goal-rejected',
      stepIndex: 10,
      timelineEpoch: 1,
      incidentId: 'inc-frontier-as-goal',
      blockedGoalId: '西门',
      impasseFingerprint: fpWestGate,
      grade: 'R0',
    })
    const westObs = makeEvidenceMap([
      { evidenceId: 'obs:cjk-west-10', stepIndex: 10, obstacleContextTag: 'goal_cjk_gate_puzzle' },
    ])
    expect(
      cjkFpSup.detectAndAuthorize({
        stepIndex: 10,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_cjk_gate_puzzle',
        blockedFrontierFingerprint: '西门',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:cjk-west-10'],
        observedEvidenceById: westObs,
        distinctLocalProbes: 2,
        contradictedPredictions: 1,
        localAffordableActionsExhausted: true,
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    // Recording an exact `(blockedGoalId === 'goal_cjk_gate_puzzle', impasseFingerprint === fpWestGate)` R0 authorizes `"西门"` cleanly
    // (and `"东门"`'s old `R3` does NOT block `"西门"` and does NOT enter `incident.recoveryEventIds`)!
    cjkFpSup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-cjk-west-exact-r0',
      stepIndex: 10,
      timelineEpoch: 1,
      incidentId: 'inc-west',
      blockedGoalId: 'goal_cjk_gate_puzzle',
      impasseFingerprint: fpWestGate,
      grade: 'R0',
    })
    const westAuth = cjkFpSup.detectAndAuthorize({
      stepIndex: 10,
      policy: ACTIVE_POLICY,
      blockedGoalId: 'goal_cjk_gate_puzzle',
      blockedFrontierFingerprint: '西门',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does DoorMechanismB open?',
      evidenceRefs: ['obs:cjk-west-10'],
      observedEvidenceById: westObs,
      distinctLocalProbes: 2,
      contradictedPredictions: 1,
      localAffordableActionsExhausted: true,
    })
    expect(westAuth.authorized).toBe(true)
    expect(westAuth.incident?.recoveryEventIds).toEqual(['rec-cjk-west-exact-r0'])

    // 2. Survival / resupply preemption
    for (const mode of ['emergency_survival', 'return_to_service', 'service_interaction'] as const) {
      expect(
        detectAndAuthorizeEpistemicEscalation({
          stepIndex: 10,
          timelineEpoch: 1,
          policy: ACTIVE_POLICY,
          activeLogisticsMode: mode,
          blockedGoalId: 'goal_open_door_mechanism_b',
          isGoalBlocked: true,
          category: 'unknown_mechanic',
          unresolvedQuestion: 'How does DoorMechanismB open?',
          evidenceRefs: ['obs:10'],
          observedEvidenceById: matchingObs,
          attemptedLocalProbes: makeExhaustedLocalProbeAttempts({
            targetObstacleId: 'goal_open_door_mechanism_b',
            stepIndex: 10,
          }),
          distinctLocalProbes: 2,
          contradictedPredictions: 2,
          localAffordableActionsExhausted: true,
          localMrsExhausted: true,
        }).rejectionReason,
      ).toBe('preempted_by_survival_or_resupply')
    }

    // 3. Active partial recovery (`R2`) or untried local affordances MUST reject escalation
    expect(
      detectAndAuthorizeEpistemicEscalation({
        stepIndex: 10,
        timelineEpoch: 1,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        attemptedLocalProbes: makeExhaustedLocalProbeAttempts({
          targetObstacleId: 'goal_open_door_mechanism_b',
          stepIndex: 10,
        }),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        mrsRecoveryGrades: ['R1', 'R2'],
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    expect(
      detectAndAuthorizeEpistemicEscalation({
        stepIndex: 10,
        timelineEpoch: 1,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: matchingObs,
        localAffordableActionsExhausted: true,
        availableLocalAffordanceIds: ['aff-lever-1', 'aff-lever-2'],
        attemptedLocalProbes: [
          {
            attemptId: 'att-untried-1',
            probeSignature: 'click:lever-1',
            affordanceId: 'aff-lever-1',
            targetObstacleId: 'goal_open_door_mechanism_b',
            stepIndex: 8,
            outcome: 'contradicted',
          },
          {
            attemptId: 'att-untried-2',
            probeSignature: 'push:door-b',
            targetObstacleId: 'goal_open_door_mechanism_b',
            stepIndex: 9,
            outcome: 'contradicted',
          },
        ],
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localMrsExhausted: true,
      }).rejectionReason,
    ).toBe('local_mrs_not_exhausted')

    // 4. Conflicting obstacle tag or mapKey !== evidenceId rejected!
    const conflictingTagObs = makeEvidenceMap([
      {
        evidenceId: 'obs:conflict',
        stepIndex: 10,
        texts: ['DoorMechanismB locked'],
        elementNames: ['DoorMechanismB'],
        obstacleContextTag: 'goal_unrelated_shop',
      },
    ])
    expect(
      detectAndAuthorizeEpistemicEscalation({
        stepIndex: 10,
        timelineEpoch: 1,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:conflict'],
        observedEvidenceById: conflictingTagObs,
        attemptedLocalProbes: makeExhaustedLocalProbeAttempts({
          targetObstacleId: 'goal_open_door_mechanism_b',
          stepIndex: 10,
        }),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        localMrsExhausted: true,
      }).rejectionReason,
    ).toBe('missing_trusted_observations')

    const mismatchedKeyObs = makeEvidenceMap([
      {
        evidenceId: 'obs:actual-id',
        mapKeyOverride: 'obs:spoofed-key',
        stepIndex: 10,
        texts: ['DoorMechanismB locked'],
        elementNames: ['DoorMechanismB'],
        obstacleContextTag: 'goal_open_door_mechanism_b',
      },
    ])
    expect(
      detectAndAuthorizeEpistemicEscalation({
        stepIndex: 10,
        timelineEpoch: 1,
        policy: ACTIVE_POLICY,
        blockedGoalId: 'goal_open_door_mechanism_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:spoofed-key'],
        observedEvidenceById: mismatchedKeyObs,
        attemptedLocalProbes: makeExhaustedLocalProbeAttempts({
          targetObstacleId: 'goal_open_door_mechanism_b',
          stepIndex: 10,
        }),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        localMrsExhausted: true,
      }).rejectionReason,
    ).toBe('missing_trusted_observations')
  })

  it('group 2 (P0-01, P1-02, P1-06): enforces non-regressing monotonicCampaignStep across checkpoint restores, unauthorized same-timeline ref rejection, and individual field/ref tamper detection', () => {
    expect(toExactCostMicros(0.0000002)).toBe(1)

    const { supervisor } = createEpistemicSupervisorWithAuditor({
      initialTimelineId: 'tl-alpha',
      initialTimelineEpoch: 1,
      initialStep: 10,
    })

    // 1. Unauthorized same-timeline observations sitting inside `observedEvidenceById` MUST be excluded from frozen snapshot & rejected!
    const multiObsMap = makeEvidenceMap([
      {
        evidenceId: 'obs:20-auth',
        timelineId: 'tl-alpha',
        stepIndex: 20,
        hash: 'h20',
        texts: ['NpcElder mentions EmblemKey opens DoorMechanismB'],
        elementNames: ['DoorMechanismB'],
        obstacleContextTag: 'goal_open_door_mechanism_b',
      },
      {
        evidenceId: 'obs:20-filmstrip-auth',
        timelineId: 'tl-alpha',
        stepIndex: 19,
        hash: 'h19',
        texts: ['DoorMechanismB sealed earlier'],
        elementNames: ['DoorMechanismB'],
        obstacleContextTag: 'goal_open_door_mechanism_b',
      },
      {
        evidenceId: 'obs:20-unapproved-same-tl',
        timelineId: 'tl-alpha',
        stepIndex: 20,
        hash: 'h20-unapproved',
        texts: ['SecretVaultCode is 7749 on same timeline'],
        elementNames: ['SecretVaultCode'],
        obstacleContextTag: 'goal_open_door_mechanism_b',
      },
    ])

    const registeredAuthProbes = registerExhaustedProbesOnSandbox({
      supervisor,
      targetObstacleId: 'goal_open_door_mechanism_b',
      stepIndex: 20,
    })

    const authTicketDecision = supervisor.detectAndAuthorize({
      stepIndex: 20,
      policy: ACTIVE_POLICY,
      blockedGoalId: 'goal_open_door_mechanism_b',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does DoorMechanismB open?',
      evidenceRefs: ['obs:20-auth'], // ONLY `obs:20-auth` & `obs:20-filmstrip-auth` are authorized; `obs:20-unapproved-same-tl` is NOT!
      authorizedFilmstripRefs: ['obs:20-filmstrip-auth'],
      observedEvidenceById: multiObsMap,
      attemptedLocalProbes: registeredAuthProbes,
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
      localMrsExhausted: true,
      estimatedQueryCost: 0.0000002,
    })
    expect(authTicketDecision.authorized).toBe(true)

    // Attempt to cite `obs:20-unapproved-same-tl` in `filmstripRefs` -> rejected (`unauthorized_evidence_ref`) and slot released!
    const unauthorizedFilmstripBuild = supervisor.buildGroundedQuery({
      authorizationTicketId: authTicketDecision.authorizationTicketId!,
      requestId: 'req-unauth-filmstrip',
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:20-auth'], confidence: 0.95 },
      ],
      filmstripRefs: ['obs:20-unapproved-same-tl'],
    })
    expect(unauthorizedFilmstripBuild.ok).toBe(false)
    expect(unauthorizedFilmstripBuild.failureReason).toBe('unauthorized_evidence_ref')
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // Standalone `buildGroundedEpistemicQuery` rejects unauthorized `currentObservationRefs`, `failedProbes`, and `candidateTerms` (`P2-B` `CT:733-753`)!
    const unauthCurrentObsCheck = buildGroundedEpistemicQuery({
      requestId: 'req-unauth-current-obs-standalone',
      incident: authTicketDecision.incident!,
      observedEvidenceById: multiObsMap,
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:20-auth'], confidence: 0.95 },
      ],
      currentObservationRefs: ['obs:20-unapproved-same-tl'],
    })
    expect(unauthCurrentObsCheck.ok).toBe(false)
    expect(unauthCurrentObsCheck.failureReason).toBe('unauthorized_evidence_ref')

    const unauthTermAndProbeCheck = buildGroundedEpistemicQuery({
      requestId: 'req-unauth-probe',
      incident: authTicketDecision.incident!,
      observedEvidenceById: multiObsMap,
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:20-auth'], confidence: 0.95 },
        { text: 'SecretVaultCode', origin: 'observed_dialogue', evidenceRefs: ['obs:20-unapproved-same-tl'], confidence: 0.99 },
      ],
      failedProbes: [
        {
          actionSummary: 'Clicked DoorMechanismB',
          expectedEffect: 'Open',
          observedEffect: 'Locked',
          evidenceRefs: ['obs:20-unapproved-same-tl'],
        },
      ],
    })
    expect(unauthTermAndProbeCheck.ok).toBe(false)
    expect(unauthTermAndProbeCheck.failureReason).toBe('unauthorized_evidence_ref')
    expect(unauthTermAndProbeCheck.rejectedTerms.some(r => r.text === 'SecretVaultCode' && r.reason === 'unverified_evidence_ref')).toBe(true)

    // 1c. `P1-02` R8 (`S823-839, 1724-1738, 3612-3638`): Single-read immutable observation snapshot prevents same-ID TOCTOU getter swap!
    let toctouMapReads = 0
    let toctouVisibleTextsReads = 0
    const baseCleanObs20 = multiObsMap['obs:20-auth']!
    const swappedPoisonObs20 = {
      ...baseCleanObs20,
      obstacleContextTag: 'goal_unrelated_other_wing',
      visibleTexts: ['SwappedToctouSecretPhrase appears here.'],
      uiElementLabels: ['UnrelatedSwitchZ'],
    }
    const toctouObsRecord = {
      ...baseCleanObs20,
    }
    Object.defineProperty(toctouObsRecord, 'visibleTexts', {
      enumerable: true,
      get() {
        toctouVisibleTextsReads += 1
        return toctouVisibleTextsReads === 1
          ? ['NpcElder mentions EmblemKey opens DoorMechanismB.']
          : ['SwappedToctouSecretPhrase appears here.']
      },
    })
    const toctouLiveMap: Record<string, typeof baseCleanObs20> = {}
    Object.defineProperty(toctouLiveMap, 'obs:20-auth', {
      enumerable: true,
      get() {
        toctouMapReads += 1
        return toctouMapReads === 1 ? toctouObsRecord : swappedPoisonObs20
      },
    })

    const toctouProbes = registerExhaustedProbesOnSandbox({
      supervisor,
      targetObstacleId: 'goal_toctou_single_read',
      stepIndex: 21,
    })
    // Override `obstacleContextTag` dynamically for first read only via `toctouSingleReadMap`:
    let singleReadGetterCount = 0
    const firstReadRelevantObs = {
      ...baseCleanObs20,
      evidenceId: 'obs:21-toctou',
      stepIndex: 21,
      obstacleContextTag: 'goal_toctou_single_read',
    }
    const secondReadPoisonObs = {
      ...swappedPoisonObs20,
      evidenceId: 'obs:21-toctou',
      stepIndex: 21,
    }
    const toctouSingleReadMap: Record<string, typeof baseCleanObs20> = {}
    Object.defineProperty(toctouSingleReadMap, 'obs:21-toctou', {
      enumerable: true,
      get() {
        singleReadGetterCount += 1
        return singleReadGetterCount === 1 ? firstReadRelevantObs : secondReadPoisonObs
      },
    })

    const toctouAuth = supervisor.detectAndAuthorize({
      stepIndex: 21,
      policy: { ...ACTIVE_POLICY, escalationCooldownSteps: 1 },
      blockedGoalId: 'goal_toctou_single_read',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does EmblemKey open DoorMechanismB?',
      evidenceRefs: ['obs:21-toctou'],
      observedEvidenceById: toctouSingleReadMap,
      attemptedLocalProbes: toctouProbes,
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(toctouAuth.authorized).toBe(true)
    // Read #2 NEVER occurred during `detectAndAuthorize` + `reserveAuthorizedEscalationTicket`!
    expect(singleReadGetterCount).toBe(1)

    const toctouQueryRes = supervisor.buildGroundedQuery({
      authorizationTicketId: toctouAuth.authorizationTicketId!,
      requestId: 'req-toctou-single-read',
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:21-toctou'], confidence: 0.95 },
        { text: 'SwappedToctouSecretPhrase', origin: 'observed_dialogue', evidenceRefs: ['obs:21-toctou'], confidence: 0.99 },
      ],
    })
    expect(toctouQueryRes.ok).toBe(true)
    // First-read `'DoorMechanismB'` is grounded, while post-authorization `'SwappedToctouSecretPhrase'` is absent from the frozen snapshot!
    expect(toctouQueryRes.acceptedTerms.map(t => t.text)).toEqual(['DoorMechanismB'])
    expect(toctouQueryRes.rejectedTerms.some(r => r.text === 'SwappedToctouSecretPhrase')).toBe(true)
    expect(
      supervisor.permitGate.abandonUnconsumedPermit({
        permit: toctouQueryRes.permit,
        reason: 'cleanup_toctou_test',
      }),
    ).toBe(true)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    // Also check nested `visibleTexts` getter via `toctouLiveMap` on standalone `detectAndAuthorizeEpistemicEscalation`: read at most once!
    detectAndAuthorizeEpistemicEscalation({
      stepIndex: 21,
      timelineId: 'tl-alpha',
      timelineEpoch: 1,
      policy: ACTIVE_POLICY,
      blockedGoalId: 'goal_door_b',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does EmblemKey open DoorMechanismB?',
      evidenceRefs: ['obs:20-auth'],
      observedEvidenceById: toctouLiveMap,
      attemptedLocalProbes: registeredAuthProbes,
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(toctouMapReads).toBe(1)
    expect(toctouVisibleTextsReads).toBe(1)

    // 2. Non-regressing `monotonicCampaignStep` across `onCheckpointRestore()` (`P0-01` ①)
    supervisor.sandbox.advanceTrustedStep(50)
    expect(supervisor.sandbox.getWorldlineStep()).toBe(50)
    expect(supervisor.sandbox.getCampaignStep()).toBe(50)
    const costBeforeRestore = supervisor.sandbox.getCampaignCostMicros()
    const reqsBeforeRestore = supervisor.sandbox.getCampaignRequestsUsed()

    // Restore game checkpoint back to worldline step 15 on epoch 2!
    supervisor.sandbox.onCheckpointRestore(2, 'tl-alpha', 15)
    expect(supervisor.sandbox.getWorldlineStep()).toBe(15)
    expect(supervisor.sandbox.getCampaignStep()).toBe(50) // Campaign clock NEVER regresses!
    expect(supervisor.sandbox.getCampaignCostMicros()).toBe(costBeforeRestore)
    expect(supervisor.sandbox.getCampaignRequestsUsed()).toBe(reqsBeforeRestore)

    // Advancing restored worldline from 15 -> 18 advances `monotonicCampaignStep` from 50 -> 53!
    supervisor.sandbox.advanceTrustedStep(18)
    expect(supervisor.sandbox.getWorldlineStep()).toBe(18)
    expect(supervisor.sandbox.getCampaignStep()).toBe(53)

    // 3. Individual field & ref tamper assertions (`reservedCostMicros`, `expiresAtCampaignStep`, `currentObservationRefs`, `filmstripRefs`, `failedProbes.evidenceRefs`, `confidence`)
    const tamperCases = [
      'futureStepOnConsume',
      'reservedCostMicros',
      'expiresAtCampaignStep',
      'currentObservationRefs',
      'filmstripRefs',
      'failedProbeRefs',
      'confidence',
    ] as const

    let stepCursor = 20
    for (const tamperKind of tamperCases) {
      stepCursor += 2
      const goalId = `goal_tamper_${tamperKind}`
      const obsA = `obs:${stepCursor}-a`
      const obsB = `obs:${stepCursor}-b`
      const localObsMap = makeEvidenceMap([
        {
          evidenceId: obsA,
          timelineId: 'tl-alpha',
          timelineEpoch: 2,
          stepIndex: stepCursor - 1,
          texts: ['MechanismD earlier frame'],
          elementNames: ['MechanismD'],
          obstacleContextTag: goalId,
        },
        {
          evidenceId: obsB,
          timelineId: 'tl-alpha',
          timelineEpoch: 2,
          stepIndex: stepCursor,
          texts: ['MechanismD sealed'],
          elementNames: ['MechanismD'],
          obstacleContextTag: goalId,
        },
      ])

      const registeredTamperProbes = registerExhaustedProbesOnSandbox({
        supervisor,
        targetObstacleId: goalId,
        stepIndex: stepCursor,
      })

      const issued = supervisor.authorizeAndIssuePermit({
        requestId: `req-tamper-${tamperKind}`,
        escalation: {
          stepIndex: stepCursor,
          policy: { ...ACTIVE_POLICY, escalationCooldownSteps: 1 },
          blockedGoalId: goalId,
          isGoalBlocked: true,
          category: 'unknown_mechanic',
          unresolvedQuestion: 'How does MechanismD unseal?',
          evidenceRefs: [obsA, obsB],
          authorizedFilmstripRefs: [obsA],
          observedEvidenceById: localObsMap,
          attemptedLocalProbes: registeredTamperProbes,
          distinctLocalProbes: 2,
          contradictedPredictions: 2,
          localAffordableActionsExhausted: true,
          localMrsExhausted: true,
        },
        candidateTerms: [
          { text: 'MechanismD', origin: 'observed_ui', evidenceRefs: [obsB], confidence: 0.91 },
        ],
        currentObservationRefs: [obsB],
        filmstripRefs: [obsA],
        failedProbes: [
          {
            actionSummary: 'Clicked MechanismD',
            expectedEffect: 'Unseal',
            observedEffect: 'Remained sealed',
            evidenceRefs: [obsA],
          },
        ],
      })

      const origPermit = issued.queryResult!.permit!
      const origReq = issued.queryResult!.request!
      const worldStepBefore = supervisor.sandbox.getWorldlineStep()
      const campaignStepBefore = supervisor.sandbox.getCampaignStep()

      // Verify `consumeOutboundPermit` rejects caller attempts to advance the clock (`currentStep > worldlineStep`, `P2-B` `CT L673`)!
      if (tamperKind === 'futureStepOnConsume') {
        const res = supervisor.permitGate.consumeOutboundPermit({
          permit: origPermit,
          request: origReq,
          expectedCapability: 'epistemic.search',
          currentStep: worldStepBefore + 99,
        })
        expect(res).toEqual({ ok: false, reason: 'invalid_step_clock' })
        expect(supervisor.sandbox.getWorldlineStep()).toBe(worldStepBefore)
      }
      else if (tamperKind === 'reservedCostMicros') {
        const res = supervisor.permitGate.consumeOutboundPermit({
          permit: { ...origPermit, reservedCostMicros: 0 },
          request: origReq,
          expectedCapability: 'epistemic.search',
        })
        expect(res).toEqual({ ok: false, reason: 'permit_field_tampered' })
      }
      else if (tamperKind === 'expiresAtCampaignStep') {
        const res = supervisor.permitGate.consumeOutboundPermit({
          permit: { ...origPermit, expiresAtCampaignStep: origPermit.expiresAtCampaignStep + 20 },
          request: origReq,
          expectedCapability: 'epistemic.search',
        })
        expect(res).toEqual({ ok: false, reason: 'permit_field_tampered' })
      }
      else if (tamperKind === 'currentObservationRefs') {
        const res = supervisor.permitGate.consumeOutboundPermit({
          permit: origPermit,
          request: { ...origReq, currentObservationRefs: [obsA] },
          expectedCapability: 'epistemic.search',
        })
        expect(res).toEqual({ ok: false, reason: 'permit_query_digest_mismatch' })
      }
      else if (tamperKind === 'filmstripRefs') {
        const res = supervisor.permitGate.consumeOutboundPermit({
          permit: origPermit,
          request: { ...origReq, filmstripRefs: [obsB] },
          expectedCapability: 'epistemic.search',
        })
        expect(res).toEqual({ ok: false, reason: 'permit_query_digest_mismatch' })
      }
      else if (tamperKind === 'failedProbeRefs') {
        const res = supervisor.permitGate.consumeOutboundPermit({
          permit: origPermit,
          request: {
            ...origReq,
            failedProbes: [{ ...origReq.failedProbes[0]!, evidenceRefs: [obsB] }],
          },
          expectedCapability: 'epistemic.search',
        })
        expect(res).toEqual({ ok: false, reason: 'permit_query_digest_mismatch' })
      }
      else if (tamperKind === 'confidence') {
        const res = supervisor.permitGate.consumeOutboundPermit({
          permit: origPermit,
          request: {
            ...origReq,
            groundedTerms: [{ ...origReq.groundedTerms[0]!, confidence: 0.25 }],
          },
          expectedCapability: 'epistemic.search',
        })
        expect(res).toEqual({ ok: false, reason: 'permit_query_digest_mismatch' })
      }

      expect(supervisor.sandbox.getCampaignStep()).toBe(campaignStepBefore)
      expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)
    }

    // 4. `in_flight_outbound` cryptographic executionToken, duplicate-bind & spoofed-timeline non-interference, malformed `requestId` cleanup, & step + wall-clock watchdogs (`P0-01`, `P1-06`)
    const stepWatch = supervisor.sandbox.getWorldlineStep() + 2
    const obsWatch = `obs:watch-${stepWatch}`
    const watchProbes = registerExhaustedProbesOnSandbox({
      supervisor,
      targetObstacleId: 'goal_watchdog_ttl',
      stepIndex: stepWatch,
    })
    const issuedWatch = supervisor.authorizeAndIssuePermit({
      requestId: 'req-inflight-watchdog',
      escalation: {
        stepIndex: stepWatch,
        policy: { ...ACTIVE_POLICY, escalationCooldownSteps: 1, permitTtlSteps: 2, inFlightWatchdogSteps: 5 },
        blockedGoalId: 'goal_watchdog_ttl',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: [obsWatch],
        observedEvidenceById: makeEvidenceMap([
          {
            evidenceId: obsWatch,
            timelineId: 'tl-alpha',
            timelineEpoch: 2,
            stepIndex: stepWatch,
            texts: ['DoorMechanismB locked'],
            elementNames: ['DoorMechanismB'],
            obstacleContextTag: 'goal_watchdog_ttl',
          },
        ]),
        attemptedLocalProbes: watchProbes,
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        localMrsExhausted: true,
      },
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [obsWatch], confidence: 0.95 },
      ],
    })
    const watchPermit = issuedWatch.queryResult!.permit!
    const watchReq = issuedWatch.queryResult!.request!
    expect(watchPermit.expiresAtCampaignStep).toBe(watchPermit.issuedAtCampaignStep + 2)

    const consumedWatch = supervisor.permitGate.consumeOutboundPermit({
      permit: watchPermit,
      request: watchReq,
      expectedCapability: 'epistemic.search',
    })
    expect(consumedWatch.ok).toBe(true)
    if (consumedWatch.ok)
      expect(consumedWatch.executionToken).toMatch(/^exec-v2:[0-9a-f]{32}$/)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)

    // (a) Duplicate `buildGroundedQuery` on the same authorization ticket MUST reject WITHOUT terminating the active `in_flight_outbound` owner!
    const duplicateBind = supervisor.buildGroundedQuery({
      authorizationTicketId: issuedWatch.escalationDecision.authorizationTicketId!,
      requestId: 'req-duplicate-bind-attempt',
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [obsWatch], confidence: 0.95 },
      ],
    })
    expect(duplicateBind.ok).toBe(false)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)

    // (b) Unauthenticated mailbox delivery carrying a spoofed `responseTimelineEpoch: 999` WITHOUT valid `executionToken`
    // MUST reject with `execution_token_mismatch` WITHOUT revoking the active in-flight owner!
    const spoofedTimelineHijack = supervisor.quarantine.ingestExternalEvidenceWithSettlement({
      request: watchReq,
      responseTimelineEpoch: 999,
      candidateDrafts: [],
    })
    expect(spoofedTimelineHijack.receipt.status).toBe('skipped')
    expect(spoofedTimelineHijack.receipt.skippedReason).toBe('execution_token_mismatch')
    expect(spoofedTimelineHijack.settlement).toEqual({ permitTerminated: false, slotReleased: false })
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)

    // (c) Advancing +3 steps exceeds unconsumed `permitTtlSteps (2)` but is STILL within dedicated `inFlightWatchdogSteps (5)`!
    supervisor.sandbox.advanceTrustedStep(stepWatch + 3)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(1)

    // (d) Advancing past `inFlightWatchdogSteps` (+6 > 5) reclaims the `in_flight_outbound` concurrency slot!
    supervisor.sandbox.advanceTrustedStep(stepWatch + 6)
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)
    const lateDelivery = supervisor.quarantine.ingestExternalEvidenceWithSettlement({
      request: watchReq,
      executionToken: consumedWatch.ok ? consumedWatch.executionToken : undefined,
      candidateDrafts: [],
    })
    expect(lateDelivery.receipt.status).toBe('skipped')
    expect(lateDelivery.receipt.skippedReason).toBe('permit_expired')
    expect(lateDelivery.settlement.permitTerminated).toBe(true)

    // (e) Step-independent wall-clock watchdog (`inFlightWatchdogMs`) & wrong-`requestId` `abandonUnconsumedPermit` cleanup!
    let mockWallMs = 1_000_000
    const { supervisor: wallSup } = createEpistemicSupervisorWithAuditor({
      initialStep: 10,
      clockMs: () => mockWallMs,
      defaultInFlightWatchdogMs: 2_000,
    })
    registerExhaustedProbesOnSandbox({ supervisor: wallSup, targetObstacleId: 'goal_wall_wd', stepIndex: 10 })
    const issuedWrongReqCleanup = wallSup.authorizeAndIssuePermit({
      requestId: 'req-unconsumed-cleanup',
      escalation: {
        stepIndex: 10,
        policy: { ...ACTIVE_POLICY, escalationCooldownSteps: 1 },
        blockedGoalId: 'goal_wall_wd',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:wall-10'],
        observedEvidenceById: makeEvidenceMap([
          { evidenceId: 'obs:wall-10', stepIndex: 10, obstacleContextTag: 'goal_wall_wd' },
        ]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:wall-10'], confidence: 0.9 }],
    })
    expect(wallSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    // `P1-06` R8 (`S4005-4012`): Bare `permitId` WITHOUT a full byte-identical `permit` object MUST NOT evict when `requestId` mismatches!
    expect(
      wallSup.permitGate.abandonUnconsumedPermit({
        permitId: issuedWrongReqCleanup.queryResult!.permit!.permitId,
        requestId: 'CORRUPT_MISMATCHED_REQUEST_ID',
        reason: 'malformed_input_bare_id_rejected',
      }),
    ).toBe(false)
    expect(wallSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    // Passing the complete byte-identical `permit` object cleanly releases its own slot even when `requestId` was corrupted!
    expect(
      wallSup.permitGate.abandonUnconsumedPermit({
        permit: issuedWrongReqCleanup.queryResult!.permit!,
        permitId: issuedWrongReqCleanup.queryResult!.permit!.permitId,
        requestId: 'CORRUPT_MISMATCHED_REQUEST_ID',
        reason: 'malformed_input_full_permit_verified',
      }),
    ).toBe(true)
    expect(wallSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // (e2) `P1-06` R6: Policy finite-integer / range validation (`NaN`, `Infinity`, floats) & missing/corrupt outer `permit` cleanup via authoritative request binding!
    expect(() => resolveEpistemicPolicy({ permitTtlSteps: Number.NaN })).toThrow()
    expect(() => resolveEpistemicPolicy({ inFlightWatchdogMs: Number.POSITIVE_INFINITY })).toThrow()
    expect(() => resolveEpistemicPolicy({ inFlightWatchdogSteps: Number.NEGATIVE_INFINITY })).toThrow()
    expect(() => resolveEpistemicPolicy({ maxCampaignCost: Number.POSITIVE_INFINITY })).toThrow()
    expect(() => resolveEpistemicPolicy({ escalationCooldownSteps: 2.5 })).toThrow()
    expect(() => createEpistemicSupervisorWithAuditor({ defaultInFlightWatchdogMs: Number.NaN })).toThrow()
    expect(() => createEpistemicSupervisorWithAuditor({ defaultInFlightWatchdogSteps: Number.POSITIVE_INFINITY })).toThrow()

    const invalidPolicyDecision = wallSup.detectAndAuthorize({
      stepIndex: 10,
      policy: { ...ACTIVE_POLICY, permitTtlSteps: Number.NaN },
      blockedGoalId: 'goal_bad_policy_nan',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does DoorMechanismB open?',
      evidenceRefs: ['obs:wall-10'],
      observedEvidenceById: makeEvidenceMap([
        { evidenceId: 'obs:wall-10', stepIndex: 10, obstacleContextTag: 'goal_bad_policy_nan' },
      ]),
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(invalidPolicyDecision.authorized).toBe(false)
    expect(invalidPolicyDecision.rejectionReason).toBe('invalid_epistemic_policy')

    registerExhaustedProbesOnSandbox({ supervisor: wallSup, targetObstacleId: 'goal_missing_outer_permit', stepIndex: 10 })
    const issuedMissingOuterPermit = wallSup.authorizeAndIssuePermit({
      requestId: 'req-missing-outer-permit',
      escalation: {
        stepIndex: 10,
        policy: { ...ACTIVE_POLICY, escalationCooldownSteps: 1 },
        blockedGoalId: 'goal_missing_outer_permit',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:wall-10'],
        observedEvidenceById: makeEvidenceMap([
          { evidenceId: 'obs:wall-10', stepIndex: 10, obstacleContextTag: 'goal_missing_outer_permit' },
        ]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:wall-10'], confidence: 0.9 }],
    })
    expect(wallSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    expect(
      wallSup.permitGate.abandonUnconsumedPermit({
        permitId: 'CORRUPT_NONEXISTENT_OUTER_PERMIT',
        requestPermitId: issuedMissingOuterPermit.queryResult!.request!.permitId,
        requestId: issuedMissingOuterPermit.queryResult!.request!.requestId,
        reason: 'missing_or_corrupt_outer_permit',
      }),
    ).toBe(true)
    expect(wallSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // (e3) `P1-06` R7 Cross-Slot Protection & Core Direct `consumeOutboundPermit` Malformed-Outer-Permit Cleanup:
    // - When two real unconsumed permits A & B coexist (`maxConcurrentRequests: 2`) and B's call has outer `permitId = A.permitId`,
    //   Permit A MUST NOT be evicted while Permit B IS cleaned up!
    // - When Permit A is `in_flight_outbound` or already settled and B's call has outer `permitId = A.permitId`,
    //   Permit A is untouched and Permit B IS cleaned up!
    const twoSlotPolicy: EpistemicPolicy = { ...ACTIVE_POLICY, maxConcurrentRequests: 2, escalationCooldownSteps: 1 }
    const { supervisor: crossSlotSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    const issueOnCrossSlot = (suffix: string, stepIdx: number) => {
      const gId = `goal_cs_${suffix}`
      const eId = `obs:cs-${suffix}`
      registerExhaustedProbesOnSandbox({ supervisor: crossSlotSup, targetObstacleId: gId, stepIndex: stepIdx })
      return crossSlotSup.authorizeAndIssuePermit({
        requestId: `req-cs-${suffix}`,
        escalation: {
          stepIndex: stepIdx,
          policy: twoSlotPolicy,
          blockedGoalId: gId,
          isGoalBlocked: true,
          category: 'unknown_mechanic',
          unresolvedQuestion: 'How does DoorMechanismB open?',
          evidenceRefs: [eId],
          observedEvidenceById: makeEvidenceMap([{ evidenceId: eId, stepIndex: stepIdx, obstacleContextTag: gId }]),
          distinctLocalProbes: 2,
          contradictedPredictions: 2,
          localAffordableActionsExhausted: true,
        },
        candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [eId], confidence: 0.9 }],
      }).queryResult!
    }

    const csA = issueOnCrossSlot('a', 10)
    const csB1 = issueOnCrossSlot('b1', 10)
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // Direct Core `consumeOutboundPermit` with `permit: undefined` cleans up `csB1`'s unconsumed slot directly while preserving `csA`!
    expect(
      crossSlotSup.permitGate.consumeOutboundPermit({
        permit: undefined,
        request: csB1.request!,
        expectedCapability: 'epistemic.search',
      }),
    ).toEqual({ ok: false, reason: 'missing_permit' })
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    const csB2 = issueOnCrossSlot('b2', 10)
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(2)
    // Outer `permitId` corrupted to point to real unconsumed `csA.permit.permitId` while `request` is `csB2`:
    // MUST release `csB2` ONLY and keep `csA` intact!
    expect(
      crossSlotSup.permitGate.abandonUnconsumedPermit({
        permitId: csA.permit!.permitId,
        requestPermitId: csB2.request!.permitId,
        requestId: csB2.request!.requestId,
        reason: 'cross_slot_corrupt_outer_permit',
      }),
    ).toBe(true)
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // `csA` is STILL intact and transitions cleanly to `in_flight_outbound`!
    const consumedCsA = crossSlotSup.permitGate.consumeOutboundPermit({
      permit: csA.permit,
      request: csA.request!,
      expectedCapability: 'epistemic.search',
    })
    expect(consumedCsA.ok).toBe(true)

    // Now `csA` is `in_flight_outbound`; issue `csB3` (`concurrency === 2`) and pass outer `permit: csA.permit` with `request: csB3.request`:
    // `csA` MUST remain `in_flight_outbound` (`concurrency === 1`) while `csB3` is cleaned up!
    const csB3 = issueOnCrossSlot('b3', 10)
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(2)
    expect(
      crossSlotSup.permitGate.consumeOutboundPermit({
        permit: csA.permit,
        request: csB3.request!,
        expectedCapability: 'epistemic.search',
      }),
    ).toEqual({ ok: false, reason: 'permit_request_binding_mismatch' })
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // Settle `csA` via its authentic `executionToken` -> `concurrency === 0`; referencing settled `csA.permit.permitId` on new `csB4` still cleans up `csB4`!
    expect(
      crossSlotSup.quarantine.ingestExternalEvidenceWithSettlement({
        request: csA.request!,
        executionToken: consumedCsA.ok ? consumedCsA.executionToken : undefined,
        candidateDrafts: [],
      }).settlement,
    ).toEqual({ permitTerminated: true, slotReleased: true })
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    const csB4 = issueOnCrossSlot('b4', 10)
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    expect(
      crossSlotSup.permitGate.abandonUnconsumedPermit({
        permitId: csA.permit!.permitId,
        requestPermitId: csB4.request!.permitId,
        requestId: csB4.request!.requestId,
        reason: 'outer_points_to_settled_historical_permit',
      }),
    ).toBe(true)
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // (e4) `P1-06` R8 (`S3961-3990, 4047-4123`):
    // 1) Intact outer Permit B + `request.permitId === B.permitId` + single corrupted `request.requestId = 'unknown-corrupt'` -> B released cleanly to `0`!
    const csB5 = issueOnCrossSlot('b5', 10)
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    expect(
      crossSlotSup.permitGate.abandonUnconsumedPermit({
        permit: csB5.permit,
        permitId: csB5.permit!.permitId,
        requestPermitId: csB5.request!.permitId,
        requestId: 'unknown-single-corrupted-req-id',
        reason: 'single_id_corrupted_with_intact_outer_permit',
      }),
    ).toBe(true)
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // 2) Two live permits `csA6` and `csB6`: both request IDs corrupted (`permitId: 'bad-p'`, `requestId: 'bad-r'`)
    //    AND outer permit is `{ ...csB6.permit, permitId: csA6.permit.permitId }` -> MUST NOT revoke victim `csA6`
    //    in EITHER `abandonUnconsumedPermit` OR `consumeOutboundPermit`!
    const csA6 = issueOnCrossSlot('a6', 10)
    const csB6 = issueOnCrossSlot('b6', 10)
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(2)
    const crossTamperedOuterForA = {
      ...csB6.permit!,
      permitId: csA6.permit!.permitId,
    }
    expect(
      crossSlotSup.permitGate.abandonUnconsumedPermit({
        permit: crossTamperedOuterForA,
        permitId: csA6.permit!.permitId,
        requestPermitId: 'corrupt-unknown-perm-id',
        requestId: 'corrupt-unknown-req-id',
        reason: 'cross_slot_tampered_outer_both_req_ids_corrupt',
      }),
    ).toBe(false)
    expect(
      crossSlotSup.permitGate.consumeOutboundPermit({
        permit: crossTamperedOuterForA,
        request: {
          ...csB6.request!,
          permitId: 'corrupt-unknown-perm-id',
          requestId: 'corrupt-unknown-req-id',
        },
        expectedCapability: 'epistemic.search',
      }),
    ).toEqual({ ok: false, reason: 'permit_field_tampered' })
    // Neither `csA6` nor `csB6` was spuriously evicted, and `csA6` STILL consumes & settles cleanly!
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(2)
    const validConsumeA6 = crossSlotSup.permitGate.consumeOutboundPermit({
      permit: csA6.permit,
      request: csA6.request!,
      expectedCapability: 'epistemic.search',
    })
    expect(validConsumeA6.ok).toBe(true)
    expect(
      crossSlotSup.quarantine.ingestExternalEvidenceWithSettlement({
        request: csA6.request!,
        executionToken: validConsumeA6.ok ? validConsumeA6.executionToken : undefined,
        candidateDrafts: [],
      }).settlement,
    ).toEqual({ permitTerminated: true, slotReleased: true })
    expect(
      crossSlotSup.permitGate.abandonUnconsumedPermit({
        permit: csB6.permit,
        reason: 'cleanup_csB6',
      }),
    ).toBe(true)
    expect(crossSlotSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    registerExhaustedProbesOnSandbox({ supervisor: wallSup, targetObstacleId: 'goal_wall_hang', stepIndex: 11 })
    const issuedWallHang = wallSup.authorizeAndIssuePermit({
      requestId: 'req-wall-hang',
      escalation: {
        stepIndex: 11,
        policy: { ...ACTIVE_POLICY, escalationCooldownSteps: 1, inFlightWatchdogMs: 2_000 },
        blockedGoalId: 'goal_wall_hang',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:wall-11'],
        observedEvidenceById: makeEvidenceMap([
          { evidenceId: 'obs:wall-11', stepIndex: 11, obstacleContextTag: 'goal_wall_hang' },
        ]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:wall-11'], confidence: 0.9 }],
    })
    expect(
      wallSup.permitGate.consumeOutboundPermit({
        permit: issuedWallHang.queryResult!.permit,
        request: issuedWallHang.queryResult!.request!,
        expectedCapability: 'epistemic.search',
      }).ok,
    ).toBe(true)
    expect(wallSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    // Calling `abandonUnconsumedPermit` WITHOUT `executionToken` MUST NEVER release an `in_flight_outbound` slot!
    expect(
      wallSup.permitGate.abandonUnconsumedPermit({
        requestPermitId: issuedWallHang.queryResult!.request!.permitId,
        requestId: issuedWallHang.queryResult!.request!.requestId,
        reason: 'spoofed_unauthenticated_abandon',
      }),
    ).toBe(false)
    expect(wallSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    // Advance ONLY wall-clock (+2,500 ms > 2,000 ms) with ZERO step advancement -> slot reclaimed!
    mockWallMs += 2_500
    expect(wallSup.sandbox.getActiveConcurrencyCount()).toBe(0)
  })

  it('group 3 & 4 (P1-03, P1-04, P2-04): rejects raw 500-deep oversized AST in public quarantine before recursion, disabled/unregistered affordances, and full-tree spoilers', () => {
    const leaf = { kind: 'text_matches' as const, pattern: 'DoorMechanismB open' }
    let depth500: unknown = leaf
    for (let i = 0; i < 500; i++)
      depth500 = { kind: 'all', predicates: [depth500] }
    expect(hasBoundedRawPredicateAst(depth500)).toBe(false)
    expect(
      hasBoundedRawCandidateDraftAst({
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        preconditions: [depth500],
        expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: leaf }],
        falsificationSignals: [{ kind: 'predicate_became_true', predicate: leaf }],
      }),
    ).toBe(false)

    const width7 = { kind: 'all', predicates: Array.from({ length: 7 }, () => ({ ...leaf })) }
    expect(hasBoundedRawPredicateAst(width7)).toBe(false)

    const nodes13 = {
      kind: 'all',
      predicates: [
        { kind: 'any', predicates: [{ ...leaf }, { ...leaf }, { ...leaf }] },
        { kind: 'any', predicates: [{ ...leaf }, { ...leaf }, { ...leaf }] },
        { kind: 'any', predicates: [{ ...leaf }, { ...leaf }, { ...leaf }] },
      ],
    }
    expect(hasBoundedRawPredicateAst(nodes13)).toBe(false)
    expect(v.safeParse(SafeSemanticPredicateSchema, nodes13).success).toBe(false)

    const legalBoundary12: SemanticPredicate = {
      kind: 'all',
      predicates: [
        {
          kind: 'any',
          predicates: [
            {
              kind: 'all',
              predicates: [{ ...leaf }, { ...leaf }, { ...leaf }, { ...leaf }, { ...leaf }, { ...leaf }],
            },
            { ...leaf },
          ],
        },
        { ...leaf },
        { ...leaf },
      ],
    }
    expect(hasBoundedRawPredicateAst(legalBoundary12)).toBe(true)
    expect(v.safeParse(SafeSemanticPredicateSchema, legalBoundary12).success).toBe(true)
    expect(v.safeParse(ObservableSignalSchema, { kind: 'predicate_became_true', predicate: nodes13 }).success).toBe(false)
    expect(isSafeBoundedPredicatePattern('/(a+)+$/')).toBe(false)

    // Egress privacy check (including `registeredAffordances` embedded host paths / tokens, New `P1`!)
    const leakGuard = createHostLeakGuard({
      gameId: 'internal_slug_99',
      hostUsernames: ['workstation_operator_7'],
    })
    expect(
      inspectEpistemicRequestEgressPrivacy(
        {
          requestId: 'req-ok',
          incidentId: 'inc-ok',
          canonicalSearchQuery: 'GameAlpha DoorMechanismB',
          question: 'How does DoorMechanismB open?',
          groundedTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:1'], confidence: 0.95 }],
          failedProbes: [],
          knownConstraints: ['computername=DEVBOX09'],
        },
        leakGuard,
      )?.kind,
    ).toBe('filesystem_or_user_path')

    expect(
      inspectEpistemicRequestEgressPrivacy(
        {
          requestId: 'req-aff-leak',
          incidentId: 'inc-aff-leak',
          canonicalSearchQuery: 'GameAlpha DoorMechanismB',
          question: 'How does DoorMechanismB open?',
          groundedTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:1'], confidence: 0.95 }],
          failedProbes: [],
          knownConstraints: [],
          registeredAffordances: [
            {
              affordanceId: 'aff-ok',
              blockedGoalId: 'goal_door_b',
              probeContract: {
                actionOp: 'click',
                targetNameIncludes: 'ConsoleA',
                normalizedArgs: { debugDumpPath: 'C:\\Users\\workstation_operator_7\\save.bin' },
              },
              preconditions: [],
              expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Open' } }],
              falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Closed' } }],
            },
          ],
        },
        leakGuard,
      )?.kind,
    ).toBe('filesystem_or_user_path')

    // R6 + R7 Shared Sensitive Key-Value Privacy Association:
    // Business-prefixed / compound / numbered keys (`serviceApiKey`, `providerPrivateKey`, `clientAccessKey`, `oauthRefreshToken`, `service_api_key_2`, `serviceapikey`)
    // MUST be caught as `credential_or_email_pii` even with ordinary plain values, while benign game `key` fields remain allowed (`undefined`)!
    for (const sensitiveKey of [
      'apiKey',
      'userPassword',
      'serviceApiKey',
      'serviceAPIKey2',
      'providerPrivateKey',
      'clientAccessKey',
      'oauthRefreshToken',
      'service_api_key_v2',
      'serviceapikey',
    ]) {
      expect(isSensitiveCredentialKeyName(sensitiveKey), `Expected ${sensitiveKey} to be sensitive`).toBe(true)
    }
    for (const benignGameKey of [
      'key',
      'doorKey',
      'room_key_count',
      'sceneKey',
      'timelineKey',
      'capabilityKey',
      'hotkey',
      'arrowKey',
      'bronzeKey',
      'keyCount',
    ]) {
      expect(isSensitiveCredentialKeyName(benignGameKey), `Expected ${benignGameKey} to be benign`).toBe(false)
    }

    const badArgCases: ReadonlyArray<Readonly<Record<string, string>>> = [
      { apiKey: 'plainvalue123' },
      { userPassword: 'correcthorsebatterystaple' },
      { serviceApiKey: 'ordinaryserviceval' },
      { providerPrivateKey: 'ordinaryprivateval' },
      { clientAccessKey: 'ordinaryaccessval' },
      { serviceapiKey: 'mixedcasepartialsplitval' },
      { providerprivateKey: 'mixedcaseprivateval' },
      { oauthrefreshToken: 'mixedcaserefreshtokenval' },
    ]
    for (const badArgs of badArgCases) {
      expect(
        inspectEpistemicRequestEgressPrivacy(
          {
            requestId: 'req-kv-leak',
            incidentId: 'inc-kv-leak',
            canonicalSearchQuery: 'GameAlpha DoorMechanismB',
            question: 'How does DoorMechanismB open?',
            groundedTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:1'], confidence: 0.95 }],
            failedProbes: [],
            knownConstraints: [],
            registeredAffordances: [
              {
                affordanceId: 'aff-kv-leak',
                blockedGoalId: 'goal_door_b',
                probeContract: {
                  actionOp: 'click',
                  targetNameIncludes: 'ConsoleA',
                  normalizedArgs: badArgs,
                },
                preconditions: [],
                expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Open' } }],
                falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Closed' } }],
              },
            ],
          },
          leakGuard,
        )?.kind,
      ).toBe('credential_or_email_pii')
    }

    expect(
      inspectEpistemicRequestEgressPrivacy(
        {
          requestId: 'req-benign-game-keys',
          incidentId: 'inc-benign-game-keys',
          canonicalSearchQuery: 'GameAlpha DoorMechanismB',
          question: 'How does DoorMechanismB open?',
          groundedTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:1'], confidence: 0.95 }],
          failedProbes: [],
          knownConstraints: ['sceneKey=chamber_b', 'doorKey=EmblemKey', 'keyCount: 2'],
          registeredAffordances: [
            {
              affordanceId: 'aff-benign-game-keys',
              blockedGoalId: 'goal_door_b',
              probeContract: {
                actionOp: 'click',
                targetNameIncludes: 'ConsoleA',
                normalizedArgs: { doorKey: 'EmblemKey', sceneKey: 'chamber_b', room_key_count: 2 },
              },
              preconditions: [],
              expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Open' } }],
              falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Closed' } }],
            },
          ],
        },
        leakGuard,
      ),
    ).toBeUndefined()

    // `P1-Mentor Privacy` R8 (`S1243-1244, 1451-1454, 1517-1524`): Inline `key=value` / `key: value` expressions
    // inside `knownConstraints` or free-form strings MUST reuse `isSensitiveCredentialKeyName`!
    for (const inlineLeakConstraint of [
      'serviceApiKey=plainserviceval',
      'serviceapiKey: plainserviceval',
      '{"clientAccessKey":"plainclientval"}',
    ]) {
      expect(
        inspectEpistemicRequestEgressPrivacy(
          {
            requestId: 'req-inline-constraint-leak',
            incidentId: 'inc-inline-constraint-leak',
            canonicalSearchQuery: 'GameAlpha DoorMechanismB',
            question: 'How does DoorMechanismB open?',
            groundedTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:1'], confidence: 0.95 }],
            failedProbes: [],
            knownConstraints: [inlineLeakConstraint],
            registeredAffordances: [],
          },
          leakGuard,
        )?.kind,
      ).toBe('credential_or_email_pii')
    }

    // `P1-04`: Targetless `EpistemicProbeContract` (`normalizedArgs` only, no `targetNameIncludes`/`targetRef`) MUST fail schema & grounding!
    expect(
      v.safeParse(EpistemicProbeContractSchema, {
        actionOp: 'click',
        normalizedArgs: { slot: 1 },
      }).success,
    ).toBe(false)

    // Direct call to public `quarantine.ingestExternalEvidence` with 500-deep raw AST, cross-element `ref`/`name` mismatch, `visibleTexts`-only target, disabled affordances, and spoilers!
    const { supervisor, quarantineAuditor } = createEpistemicSupervisorWithAuditor({ initialTimelineEpoch: 1 })
    const obsWithDisabledControl = makeEvidenceMap([
      {
        evidenceId: 'obs:10',
        stepIndex: 10,
        texts: ['DoorMechanismB sealed by MuralInscriptionTextOnly'],
        elementNames: ['DoorMechanismB', 'ConsoleA', 'DisabledSwitchZ'],
        disabledElements: new Set(['DisabledSwitchZ']),
        obstacleContextTag: 'goal_door_b',
      },
    ])

    expect(
      isAffordanceGroundedInAuthorizedObservations(
        {
          affordanceId: 'aff-targetless',
          blockedGoalId: 'goal_door_b',
          probeContract: { actionOp: 'click', normalizedArgs: { slot: 1 } },
          preconditions: [],
          expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: leaf }],
          falsificationSignals: [{ kind: 'predicate_became_true', predicate: leaf }],
        },
        [obsWithDisabledControl['obs:10']!],
      ),
    ).toBe(false)

    const validConsoleAffordance: RegisteredObstacleAffordance = {
      affordanceId: 'aff-console-a',
      blockedGoalId: 'goal_door_b',
      probeContract: { actionOp: 'click', targetRef: 'e2', targetNameIncludes: 'ConsoleA' },
      preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
      expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB open' } }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } }],
    }
    // Cross-element mismatch (`e1` is `DoorMechanismB`, `ConsoleA` is `e2`) MUST be rejected (`P1-04`)!
    const crossElementMismatchAffordance: RegisteredObstacleAffordance = {
      affordanceId: 'aff-cross-element-mismatch',
      blockedGoalId: 'goal_door_b',
      probeContract: { actionOp: 'click', targetRef: 'e1', targetNameIncludes: 'ConsoleA' },
      preconditions: [],
      expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB open' } }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } }],
    }
    // Text-only mention in `visibleTexts` (`MuralInscriptionTextOnly`) that is NOT an `actionableElements` control MUST be rejected (`P1-04`)!
    const visibleTextOnlyAffordance: RegisteredObstacleAffordance = {
      affordanceId: 'aff-visible-text-only',
      blockedGoalId: 'goal_door_b',
      probeContract: { actionOp: 'click', targetNameIncludes: 'MuralInscriptionTextOnly' },
      preconditions: [],
      expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB open' } }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } }],
    }
    // Unregistered targetless `press_key` without matching `allowedKeys` MUST be rejected EVEN WHEN an enabled element declares `supportedOps: ['press_key']` (`P1-04` `S:2358-2376`)!
    const undeclaredKeyAffordance: RegisteredObstacleAffordance = {
      affordanceId: 'aff-undeclared-key',
      blockedGoalId: 'goal_door_b',
      probeContract: { actionOp: 'press_key', key: 'Enter' },
      preconditions: [],
      expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB open' } }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } }],
    }
    const obsWithElementPressKeyOpButNoAllowedKey: TrustedObservedEvidenceRecord = {
      ...obsWithDisabledControl['obs:10']!,
      allowedKeys: ['Escape'],
      actionableElements: [
        { ref: 'e1', name: 'ConsoleA', enabled: true, supportedOps: ['click', 'press_key'] },
      ],
    }
    expect(
      isAffordanceGroundedInAuthorizedObservations(undeclaredKeyAffordance, [obsWithElementPressKeyOpButNoAllowedKey]),
    ).toBe(false)
    expect(
      isAffordanceGroundedInAuthorizedObservations(undeclaredKeyAffordance, [
        { ...obsWithElementPressKeyOpButNoAllowedKey, allowedKeys: ['Enter'] },
      ]),
    ).toBe(true)
    const disabledAffordance: RegisteredObstacleAffordance = {
      affordanceId: 'aff-disabled-switch',
      blockedGoalId: 'goal_door_b',
      probeContract: { actionOp: 'click', targetNameIncludes: 'DisabledSwitchZ' },
      preconditions: [],
      expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Switch on' } }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Switch off' } }],
    }
    const invisibleGhostAffordance: RegisteredObstacleAffordance = {
      affordanceId: 'aff-invisible-ghost',
      blockedGoalId: 'goal_door_b',
      probeContract: { actionOp: 'click', targetNameIncludes: 'NonExistentButtonQ' },
      preconditions: [],
      expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Opened' } }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Closed' } }],
    }

    // `P1-03`: Unverified `visualCropDigest` passed to `authorizeAndIssuePermit` WITHOUT `recordTrustedVisualCapture` MUST reject!
    const qProbes = registerExhaustedProbesOnSandbox({
      supervisor,
      targetObstacleId: 'goal_door_b',
      stepIndex: 10,
    })
    const unverifiedVisualAuth = supervisor.authorizeAndIssuePermit({
      requestId: 'req-unverified-visual-digest',
      visualCropDigest: `vcrop-sha256:${'a'.repeat(64)}`,
      escalation: {
        stepIndex: 10,
        policy: { ...ACTIVE_POLICY, escalationCooldownSteps: 1 },
        blockedGoalId: 'goal_door_b',
        isGoalBlocked: true,
        category: 'perception_failure',
        requiresVisualConsultation: true,
        hasMentorAdapter: true,
        unresolvedQuestion: 'How does DoorMechanismB unseal?',
        evidenceRefs: ['obs:10'],
        observedEvidenceById: obsWithDisabledControl,
        attemptedLocalProbes: qProbes,
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:10'], confidence: 0.96 },
      ],
    })
    expect(unverifiedVisualAuth.queryResult?.ok).toBe(false)
    expect(unverifiedVisualAuth.queryResult?.failureReason).toBe('unverified_visual_capture_provenance')
    expect(supervisor.sandbox.getActiveConcurrencyCount()).toBe(0)

    const obsStep12 = makeEvidenceMap([
      {
        evidenceId: 'obs:12',
        stepIndex: 12,
        hash: 'hash-obs-12-fresh',
        texts: ['DoorMechanismB sealed by MuralInscriptionTextOnly now'],
        elementNames: ['DoorMechanismB', 'ConsoleA', 'DisabledSwitchZ'],
        disabledElements: new Set(['DisabledSwitchZ']),
        obstacleContextTag: 'goal_door_b',
      },
    ])
    const qProbes12 = registerExhaustedProbesOnSandbox({
      supervisor,
      targetObstacleId: 'goal_door_b',
      stepIndex: 12,
    })

    const issued = supervisor.authorizeAndIssuePermit({
      requestId: 'req-quarantine-ast-and-affordance',
      escalation: {
        stepIndex: 12,
        policy: { ...ACTIVE_POLICY, escalationCooldownSteps: 1 },
        blockedGoalId: 'goal_door_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB unseal?',
        evidenceRefs: ['obs:12'],
        observedEvidenceById: obsStep12,
        attemptedLocalProbes: qProbes12,
        // Cross-element mismatch, visible-text-only, undeclared press_key, disabled, and ghost controls MUST ALL be filtered out!
        registeredAffordances: [
          validConsoleAffordance,
          crossElementMismatchAffordance,
          visibleTextOnlyAffordance,
          undeclaredKeyAffordance,
          disabledAffordance,
          invisibleGhostAffordance,
        ],
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        localMrsExhausted: true,
      },
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:12'], confidence: 0.96 },
      ],
    })

    // Only `aff-console-a` was visible, enabled, and same-element (`e2` === `ConsoleA`) on `obs:12`!
    expect(issued.queryResult!.request!.registeredAffordances.map(a => a.affordanceId)).toEqual(['aff-console-a'])

    const consumed = supervisor.permitGate.consumeOutboundPermit({
      permit: issued.queryResult!.permit,
      request: issued.queryResult!.request!,
      expectedCapability: 'epistemic.search',
    })
    expect(consumed.ok).toBe(true)

    // `P2-04`: Direct execution-order getter spy proving `hasBoundedRawCandidateDraftAst` runs and short-circuits
    // BEFORE Valibot schema parsing, BEFORE `draft.claim` access, and BEFORE deep leaf node traversal!
    let claimAccessedAfterAstFailure = false
    let deepLeafPatternAccessed = false
    const spyLeaf = { kind: 'text_matches' as const }
    Object.defineProperty(spyLeaf, 'pattern', {
      enumerable: true,
      get() {
        deepLeafPatternAccessed = true
        return 'DoorMechanismB open'
      },
    })
    let spyDepth500: unknown = spyLeaf
    for (let i = 0; i < 500; i++)
      spyDepth500 = { kind: 'all', predicates: [spyDepth500] }

    const oversizedRawDraft = {
      proposedProbe: 'Click ConsoleA',
      probeContract: { actionOp: 'click', targetRef: 'e2', targetNameIncludes: 'ConsoleA' },
      preconditions: [spyDepth500],
      expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: spyDepth500 }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: leaf }],
    } as unknown as ExternalHypothesisCandidateDraft
    Object.defineProperty(oversizedRawDraft, 'claim', {
      enumerable: true,
      get() {
        claimAccessedAfterAstFailure = true
        return 'Oversized AST draft for DoorMechanismB.'
      },
    })

    const unregisteredTargetDraft: ExternalHypothesisCandidateDraft = {
      claim: 'Click unregistered SecretLeverX for DoorMechanismB.',
      proposedProbe: 'Click SecretLeverX',
      probeContract: { actionOp: 'click', targetNameIncludes: 'SecretLeverX' },
      preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
      expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB open' } }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } }],
    }

    const disabledTargetDraft: ExternalHypothesisCandidateDraft = {
      claim: 'Click DisabledSwitchZ for DoorMechanismB.',
      proposedProbe: 'Click DisabledSwitchZ',
      probeContract: { actionOp: 'click', targetNameIncludes: 'DisabledSwitchZ' },
      preconditions: [],
      expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Switch on' } }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Switch off' } }],
    }

    const spoilerClaimDraft: ExternalHypothesisCandidateDraft = {
      claim: 'In Chapter 4 Final Boss use ConsoleA on DoorMechanismB.',
      proposedProbe: 'Click ConsoleA',
      probeContract: validConsoleAffordance.probeContract,
      preconditions: validConsoleAffordance.preconditions,
      expectedObservableSignal: validConsoleAffordance.expectedObservableSignal,
      falsificationSignals: validConsoleAffordance.falsificationSignals,
    }

    const treeReceipt = supervisor.quarantine.ingestExternalEvidence({
      request: issued.queryResult!.request!,
      executionToken: consumed.ok ? consumed.executionToken : undefined,
      candidateDrafts: [
        oversizedRawDraft,
        unregisteredTargetDraft,
        disabledTargetDraft,
        spoilerClaimDraft,
      ],
    })
    expect(treeReceipt.status).toBe('no_actionable_hypothesis')
    expect(treeReceipt.hypothesisIds).toHaveLength(0)
    expect(quarantineAuditor.listQuarantineAuditRecords()[0]?.rejectedDraftCount).toBe(4)
    expect(claimAccessedAfterAstFailure).toBe(false)
    expect(deepLeafPatternAccessed).toBe(false)
  })

  it('group 5 & 6 (P0-02, P1-07, P2-A): enforces mandatory two-phase dispatch sequence, zero clock side effects on rejected ledger writes, immutable observation/milestone/recovery ledgers, explicit capability/transition baselines, cross-confound two-phase taint, tainted-receipt non-falsification, and ALL 6 confounders', () => {
    expect(isStrongVerificationPredicate({ kind: 'scene_changed_from', sceneKey: 's1' })).toBe(false)
    expect(isStrongObservableSignal({ kind: 'predicate_became_true', predicate: { kind: 'canonical_progress' } })).toBe(false)
    expect(computeDistanceAwareExpiresAtStep({ createdAtStep: 50, estimatedStepsToVerificationPoint: 30 })).toBeGreaterThan(95)

    const { supervisor } = createEpistemicSupervisorWithAuditor({ initialTimelineEpoch: 1, initialStep: 10 })

    // 1. Write-once immutable observation & recovery ledgers + `P2-A` zero clock advancement when a ledger call throws!
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-immut-10',
      stepIndex: 10,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'snap-immut-10', hash: 'h-immut-1', texts: ['Original text'] }),
      evidenceRefs: ['ev:immut-10'],
    })
    expect(() =>
      supervisor.sandbox.recordTrustedObservation({
        observationId: 'snap-immut-10',
        stepIndex: 99, // Future step on a throwing conflict MUST NOT advance `worldlineStep` or `monotonicCampaignStep` (`P2-A`)!
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'snap-immut-10', hash: 'h-immut-TAMPERED', texts: ['Mutated text'] }),
        evidenceRefs: ['ev:immut-10'],
      }),
    ).toThrow(/Immutable observation ledger conflict/)
    expect(supervisor.sandbox.getWorldlineStep()).toBe(10)
    expect(supervisor.sandbox.getCampaignStep()).toBe(10)

    // `P2-B` (`CT L1004`): Explicit immutable recovery ledger conflict assertion + zero clock advancement (`P2-A`)!
    supervisor.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-immut-10',
      stepIndex: 10,
      timelineEpoch: 1,
      incidentId: 'inc-immut',
      blockedGoalId: 'goal_immut',
      impasseFingerprint: 'impasse:goal_immut:unknown_mechanic',
      grade: 'R1',
    })
    expect(() =>
      supervisor.sandbox.recordTrustedRecoveryEvent({
        eventId: 'rec-immut-10',
        stepIndex: 88,
        timelineEpoch: 1,
        incidentId: 'inc-immut',
        blockedGoalId: 'goal_immut',
        impasseFingerprint: 'impasse:goal_immut:unknown_mechanic',
        grade: 'R3', // Mutating grade R1 -> R3 on existing `eventId` MUST throw without advancing clock!
      }),
    ).toThrow(/Immutable recovery ledger conflict/)
    expect(supervisor.sandbox.getWorldlineStep()).toBe(10)
    expect(supervisor.sandbox.getCampaignStep()).toBe(10)

    // 2. Mandatory Two-Phase `beginTrustedProbeDispatch` (`P0-02`):
    // (a) Skipping `beginTrustedProbeDispatch` (single-phase retroactive dispatch registration) MUST throw without advancing clock!
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-early-10',
      stepIndex: 10,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'snap-early-10', hash: 'he10', texts: ['DoorMechanismB locked'] }),
      evidenceRefs: ['ev:early-10'],
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-early-11',
      stepIndex: 11,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'snap-early-11', hash: 'he11', texts: ['DoorMechanismB unsealed'] }),
      evidenceRefs: ['ev:early-11'],
    })
    expect(() =>
      supervisor.sandbox.recordTrustedProbeDispatch({
        receiptId: 'tx-single-phase-missing-begin',
        stepIndex: 55,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'snap-early-10',
        afterObservationId: 'snap-early-11',
      }),
    ).toThrow(/missing beginTrustedProbeDispatch record/)
    expect(supervisor.sandbox.getWorldlineStep()).toBe(11)

    // (b) `afterObs.stepIndex (11) < dispatchedAtStep (12)` -> rejected!
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-diff-before-dispatch-step',
      stepIndex: 12,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-early-10',
    })
    expect(() =>
      supervisor.sandbox.recordTrustedProbeDispatch({
        receiptId: 'tx-diff-before-dispatch-step',
        stepIndex: 12,
        dispatchedAtStep: 12,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'snap-early-10',
        afterObservationId: 'snap-early-11',
      }),
    ).toThrow(/temporal order invalid/)
    supervisor.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'snap-b-settle-12',
        stepIndex: 12,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'snap-b-settle-12', hash: 'hbs12' }),
        evidenceRefs: ['ev:b-settle-12'],
      },
      dispatch: {
        receiptId: 'tx-diff-before-dispatch-step',
        stepIndex: 12,
        dispatchedAtStep: 12,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'snap-early-10',
      },
    })

    // (c) Two-phase `beginTrustedProbeDispatch` on the SAME step 12 AFTER `afterObs` was already recorded -> rejected!
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-seq-b12',
      stepIndex: 12,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'snap-seq-b12',
        hash: 'hsb12',
        capturedAt: '2026-12-13T00:00:10.000Z',
      }),
      evidenceRefs: ['ev:seq-b12'],
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-seq-a12',
      stepIndex: 12,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'snap-seq-a12',
        hash: 'hsa12',
        capturedAt: '2026-12-13T00:00:11.000Z',
      }),
      evidenceRefs: ['ev:seq-a12'],
    })
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-two-phase-late',
      stepIndex: 12,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-seq-b12',
    })
    expect(() =>
      supervisor.sandbox.recordTrustedProbeDispatch({
        receiptId: 'tx-two-phase-late',
        stepIndex: 12,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'snap-seq-b12',
        afterObservationId: 'snap-seq-a12',
      }),
    ).toThrow(/causal sequence invalid/)
    supervisor.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'snap-c-settle-12',
        stepIndex: 12,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'snap-c-settle-12', hash: 'hcs12' }),
        evidenceRefs: ['ev:c-settle-12'],
      },
      dispatch: {
        receiptId: 'tx-two-phase-late',
        stepIndex: 12,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'snap-seq-b12',
      },
    })

    // (d) Timestamp `dispatchedAt` AFTER `afterObservation.capturedAt` on a valid two-phase sequence -> rejected!
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-ts-b12',
      stepIndex: 12,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'snap-ts-b12',
        hash: 'htsb12',
        capturedAt: '2026-12-13T00:00:10.000Z',
      }),
      evidenceRefs: ['ev:ts-b12'],
    })
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-ts-late',
      stepIndex: 12,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-ts-b12',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-ts-a12',
      stepIndex: 12,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-ts-late',
      observation: makeMockObservation({
        id: 'snap-ts-a12',
        hash: 'htsa12',
        capturedAt: '2026-12-13T00:00:11.000Z',
      }),
      evidenceRefs: ['ev:ts-a12'],
    })
    expect(() =>
      supervisor.sandbox.recordTrustedProbeDispatch({
        receiptId: 'tx-ts-late',
        stepIndex: 12,
        dispatchedAt: '2026-12-13T00:00:15.000Z',
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'snap-ts-b12',
        afterObservationId: 'snap-ts-a12',
      }),
    ).toThrow(/timestamp falls outside/)
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-ts-late',
      stepIndex: 12,
      dispatchedAt: '2026-12-13T00:00:10.500Z',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'snap-ts-b12',
      afterObservationId: 'snap-ts-a12',
    })

    // (e) `P0-02` R6 Same-step pre-admission completed dispatch receipt (`dispatchSequence < admittedAtSequence`):
    // Within step 12, complete a full valid two-phase dispatch FIRST, THEN admit a brand-new hypothesis on step 12,
    // THEN submit that earlier unconsumed receipt -> MUST reject (`invalid_probe_temporal_clamping`) and NEVER enter `supported`, `verified`, or `falsified`!
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-preadmit-b12',
      stepIndex: 12,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'snap-preadmit-b12',
        hash: 'hpab12',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB locked'],
      }),
      evidenceRefs: ['ev:preadmit-b12'],
    })
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-completed-before-admission-12',
      stepIndex: 12,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-preadmit-b12',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-preadmit-a12',
      stepIndex: 12,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-completed-before-admission-12',
      observation: makeMockObservation({
        id: 'snap-preadmit-a12',
        hash: 'hpaa12',
        elementNames: ['ConsoleA', 'DoorMechanismB'],
        texts: ['DoorMechanismB unsealed'],
      }),
      evidenceRefs: ['ev:preadmit-a12'],
    })
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-completed-before-admission-12',
      stepIndex: 12,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'snap-preadmit-b12',
      afterObservationId: 'snap-preadmit-a12',
    })

    const hypAdmittedAfterDispatch = admitHypothesisViaFullPipeline({
      supervisor,
      stepIndex: 12,
      goalId: 'goal_admitted_after_dispatch_12',
      requestId: 'req-admitted-after-dispatch-12',
      draft: {
        claim: 'Click ConsoleA to unseal DoorMechanismB.',
        proposedProbe: 'Click ConsoleA',
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        expectedObservableSignal: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
        ],
        falsificationSignals: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB shattered' } },
        ],
      },
    })
    supervisor.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-preadmit-12',
      stepIndex: 12,
      timelineEpoch: 1,
      incidentId: hypAdmittedAfterDispatch.incidentId,
      blockedGoalId: 'goal_admitted_after_dispatch_12',
      impasseFingerprint: hypAdmittedAfterDispatch.impasseFingerprint,
      grade: 'R3',
    })
    const layerBCountBeforePreAdmit = supervisor.sandbox.listLayerBFalsifiedHypotheses().length
    const retroactiveAttributionAttempt = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypAdmittedAfterDispatch.hypothesisId,
      currentStep: 12,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-completed-before-admission-12',
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_admitted_after_dispatch_12'],
      resolvedImpasseFingerprints: [hypAdmittedAfterDispatch.impasseFingerprint],
      recoveryEventId: 'rec-preadmit-12',
    })
    expect(retroactiveAttributionAttempt.attributionAccepted).toBe(false)
    expect(retroactiveAttributionAttempt.proof).toBeUndefined()
    expect(retroactiveAttributionAttempt.rejectionReason).toBe('invalid_probe_temporal_clamping')
    expect(retroactiveAttributionAttempt.nextStatus).toBe('quarantined')
    expect(supervisor.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(layerBCountBeforePreAdmit)

    // 3. Omitted `unlockedCapabilities: undefined` AND omitted `verifiedTransitions: undefined` on `beforeObservation`
    // MUST fail closed for BOTH expected AND falsification signals (`P0-02` ③, `P1-07`)!
    const hypMissingBaseline = admitHypothesisViaFullPipeline({
      supervisor,
      stepIndex: 13,
      goalId: 'goal_missing_cap_baseline',
      requestId: 'req-missing-cap-baseline',
      draft: {
        claim: 'Click ConsoleA to unlock cap_door_b for DoorMechanismB.',
        proposedProbe: 'Click ConsoleA',
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        expectedObservableSignal: [
          { kind: 'capability_unlocked', capabilityKey: 'cap_door_b' },
          { kind: 'verified_transition', targetFingerprint: 'room:vault_b' },
        ],
        falsificationSignals: [
          { kind: 'verified_transition', targetFingerprint: 'room:trap_pit' },
        ],
      },
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-nobase-b',
      stepIndex: 13,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'snap-nobase-b', hash: 'hnb', elementNames: ['ConsoleA'] }),
      evidenceRefs: ['ev:nobase-b'],
      // `unlockedCapabilities` AND `verifiedTransitions` intentionally omitted (`undefined`, NOT `[]`)!
    })
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-nobase-13',
      stepIndex: 13,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-nobase-b',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-nobase-a',
      stepIndex: 13,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-nobase-13',
      observation: makeMockObservation({ id: 'snap-nobase-a', hash: 'hna', elementNames: ['ConsoleA'] }),
      evidenceRefs: ['ev:nobase-a'],
      unlockedCapabilities: ['cap_door_b'],
      verifiedTransitions: ['room:vault_b', 'room:trap_pit'],
    })
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-nobase-13',
      stepIndex: 13,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'snap-nobase-b',
      afterObservationId: 'snap-nobase-a',
    })
    const noBaselineEval = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypMissingBaseline.hypothesisId,
      currentStep: 13,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-nobase-13',
      blockedObstacleResolved: false,
    })
    // Missing pre-baselines MUST NOT promote to `supported` AND MUST NOT falsely trigger `verified_transition` falsification!
    expect(noBaselineEval.nextStatus).toBe('testing')
    expect(noBaselineEval.matchedExpectedSignals).toHaveLength(0)
    expect(noBaselineEval.matchedFalsificationSignals).toHaveLength(0)

    // 4. Same-step confound + cross-confound two-phase dispatch + tainted-receipt non-falsification (`P1-07`)!
    const hypConfoundTaint = admitHypothesisViaFullPipeline({
      supervisor,
      stepIndex: 14,
      goalId: 'goal_same_step_confound',
      requestId: 'req-same-step-confound',
      draft: {
        claim: 'Click ConsoleA once for DoorMechanismB.',
        proposedProbe: 'Click ConsoleA',
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        expectedObservableSignal: [
          { kind: 'capability_unlocked', capabilityKey: 'cap_clean_taint_test' },
        ],
        falsificationSignals: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB welded shut' } },
        ],
        maximumProbes: 2,
      },
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-ct-b',
      stepIndex: 15,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'snap-ct-b', hash: 'hctb', elementNames: ['ConsoleA'], texts: ['Ready'] }),
      evidenceRefs: ['ev:ct-b'],
      unlockedCapabilities: [],
    })
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-confounded-same-step',
      stepIndex: 15,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-ct-b',
    })
    // Also START a second two-phase dispatch `tx-cross-confound-spanning` BEFORE the step-16 confound,
    // and only complete its `recordTrustedProbeDispatch` AFTER the confound (`P1-07` `S:3966`)!
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-cross-confound-spanning',
      stepIndex: 15,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-ct-b',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-ct-a',
      stepIndex: 15,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-confounded-same-step',
      // Notice `snap-ct-a` ALSO contains the falsification text `'DoorMechanismB welded shut'`!
      // Because `tx-confounded-same-step` becomes tainted on step 16, re-submitting it on step 17 MUST NOT falsify `hypConfoundTaint`!
      observation: makeMockObservation({
        id: 'snap-ct-a',
        hash: 'hcta',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB welded shut'],
      }),
      evidenceRefs: ['ev:ct-a'],
      unlockedCapabilities: ['cap_clean_taint_test'],
    })
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-confounded-same-step',
      stepIndex: 15,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'snap-ct-b',
      afterObservationId: 'snap-ct-a',
    })

    // Submit `tx-confounded-same-step` on step 16 simultaneously with a confounder (also verifies clock advances to 16!)
    const confoundedSubmit = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypConfoundTaint.hypothesisId,
      currentStep: 16,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-confounded-same-step',
      blockedObstacleResolved: false,
      confounders: { fledOrRetreatedToUnrelatedScene: true },
    })
    expect(confoundedSubmit.rejectionReason).toBe('unrelated_room_or_retreat_confounder')
    expect(supervisor.sandbox.getWorldlineStep()).toBe(16)

    // Complete `tx-cross-confound-spanning` on step 17 AFTER the step-16 confound: its `ledgerSequence` is post-confound,
    // but its `dispatchSequence` started at step 15 (`<= taintedThroughSequence`), so it MUST be rejected as tainted!
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-ct-post17',
      stepIndex: 17,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-cross-confound-spanning',
      observation: makeMockObservation({ id: 'snap-ct-post17', hash: 'hctp17', elementNames: ['ConsoleA'], texts: ['Clean'] }),
      evidenceRefs: ['ev:ct-post17'],
      unlockedCapabilities: ['cap_clean_taint_test'],
    })
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-cross-confound-spanning',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'snap-ct-b',
      afterObservationId: 'snap-ct-post17',
    })

    // Re-submitting tainted `tx-confounded-same-step` (carrying falsification text!) on clean step 17 MUST reject
    // BEFORE falsification so `hypConfoundTaint` is NOT permanently falsified (`P1-07` `S:3929-3952`)!
    supervisor.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-ct-17',
      stepIndex: 17,
      timelineEpoch: 1,
      incidentId: hypConfoundTaint.incidentId,
      blockedGoalId: 'goal_same_step_confound',
      impasseFingerprint: hypConfoundTaint.impasseFingerprint,
      grade: 'R3',
    })
    const replayTaintedReceipt = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypConfoundTaint.hypothesisId,
      currentStep: 17,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-confounded-same-step',
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_same_step_confound'],
      resolvedImpasseFingerprints: [hypConfoundTaint.impasseFingerprint],
      recoveryEventId: 'rec-ct-17',
    })
    expect(replayTaintedReceipt.attributionAccepted).toBe(false)
    expect(replayTaintedReceipt.proof).toBeUndefined()
    expect(replayTaintedReceipt.rejectionReason).toBe('confound_tainted_dispatch_receipt')
    expect(replayTaintedReceipt.nextStatus).not.toBe('falsified')

    const crossConfoundSpanningEval = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypConfoundTaint.hypothesisId,
      currentStep: 17,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-cross-confound-spanning',
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_same_step_confound'],
      resolvedImpasseFingerprints: [hypConfoundTaint.impasseFingerprint],
      recoveryEventId: 'rec-ct-17',
    })
    expect(crossConfoundSpanningEval.attributionAccepted).toBe(false)
    expect(crossConfoundSpanningEval.rejectionReason).toBe('confound_tainted_dispatch_receipt')

    // `P1-07` & `P2-B` #6 (`CT:1817-1843`): Receipt-less submission of a post-confound observation carrying the EXACT falsification text
    // (`DoorMechanismB welded shut`) MUST NOT permanently falsify `hypConfoundTaint` and MUST NOT grow Layer B ledger!
    const layerBLenBeforeAmbientBypass = supervisor.sandbox.listLayerBFalsifiedHypotheses().length
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-ct-17-post-confound-ambient',
      stepIndex: 17,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'snap-ct-17-post-confound-ambient',
        hash: 'hct17amb',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB welded shut'],
      }),
      evidenceRefs: ['ev:ct-17-post-confound-ambient'],
    })
    for (const candidateAmbientObsId of ['snap-ct-a', 'snap-ct-17-post-confound-ambient'] as const) {
      const receiptlessPostConfoundEval = supervisor.sandbox.evaluateHypothesisStep({
        hypothesisId: hypConfoundTaint.hypothesisId,
        currentStep: 17,
        timelineEpoch: 1,
        currentObservationId: candidateAmbientObsId,
        blockedObstacleResolved: false,
      })
      expect(receiptlessPostConfoundEval.attributionAccepted).toBe(false)
      expect(receiptlessPostConfoundEval.nextStatus).not.toBe('falsified')
      expect(receiptlessPostConfoundEval.matchedFalsificationSignals).toEqual([])
      expect(supervisor.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(layerBLenBeforeAmbientBypass)
    }

    // New post-confound dispatch reusing a PRE-confound `beforeObservationId` (`snap-ct-b`, `beforeSeq <= taintedThroughSequence`) MUST also be rejected as tainted (`P1-07` #3)!
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-post-confound-old-before',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-ct-b',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-ct-17-after-old-before',
      stepIndex: 17,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-post-confound-old-before',
      observation: makeMockObservation({
        id: 'snap-ct-17-after-old-before',
        hash: 'hct17aob',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB welded shut'],
      }),
      evidenceRefs: ['ev:ct-17-after-old-before'],
    })
    // `P2-A` R6: Throwing getter during `recordTrustedProbeDispatch` clone/deepFreeze MUST NOT advance clock or delete `pending`!
    const throwingArgs = {} as Record<string, string | number | boolean>
    Object.defineProperty(throwingArgs, 'boom', {
      enumerable: true,
      get() {
        throw new Error('Synthetic getter throw during deepFreeze')
      },
    })
    expect(() =>
      supervisor.sandbox.recordTrustedProbeDispatch({
        receiptId: 'tx-post-confound-old-before',
        stepIndex: 99,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        normalizedArgs: throwingArgs,
        dispatched: true,
        beforeObservationId: 'snap-ct-b',
        afterObservationId: 'snap-ct-17-after-old-before',
      }),
    ).toThrow(/Synthetic getter throw/)
    expect(supervisor.sandbox.getWorldlineStep()).toBe(17)
    // Pending record survived the pre-commit throw and can still complete cleanly at step 17:
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-post-confound-old-before',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'snap-ct-b',
      afterObservationId: 'snap-ct-17-after-old-before',
    })
    const oldBeforeAcrossConfoundEval = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypConfoundTaint.hypothesisId,
      currentStep: 17,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-post-confound-old-before',
      blockedObstacleResolved: false,
    })
    expect(oldBeforeAcrossConfoundEval.rejectionReason).toBe('confound_tainted_dispatch_receipt')
    expect(oldBeforeAcrossConfoundEval.nextStatus).not.toBe('falsified')
    expect(supervisor.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(layerBLenBeforeAmbientBypass)

    // 4b. `P1-07` R7/R8/R10/R11 Adversarial Combo (`R6 L154-170`, `R10 L99-111`):
    // (1) Old two-phase dispatch `tx-r7-delayed-old` starts BEFORE a confound and crosses the confound boundary -> tainted.
    //     Any unattributed observation recorded while `tx-r7-delayed-old` is open (`snap-r7-ambiguous-base`) is PERMANENTLY rejected as `beforeObservationId` (both during and after `tx-r7-delayed-old` completion).
    // (2) Once `tx-r7-delayed-old` settles (producing tainted `obs-X-delayed-tainted`), a clean post-confound two-phase probe `tx-r7-clean-window` establishes an active `verifiedProbeWindow` (`supported`).
    // (3) While `hypConfoundTaint` is `supported`, opening a concurrent pending dispatch `tx-r8-open-while-supported` and recording `obs-X-unattributed` blocks BOTH receipt-less falsification AND proof minting (`pending_dispatch_in_flight`) and rejects retroactive `afterObservationId` binding!
    // (4) Submitting `tx-r7-delayed-old` explicitly is rejected (`confound_tainted_dispatch_receipt`).
    // (5) Submitting `currentObservationId: 'obs-X-delayed-tainted'` WITHOUT `dispatchReceiptId` is REJECTED (`confound_tainted_observation`) and Layer B does NOT grow!
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-r7-preconf-b',
      stepIndex: 17,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'snap-r7-preconf-b', hash: 'hr7pcb', elementNames: ['ConsoleA'], texts: ['Ready'] }),
      evidenceRefs: ['ev:r7-preconf-b'],
      unlockedCapabilities: [],
    })
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r7-delayed-old',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-r7-preconf-b',
    })
    // Step (1): Confound occurs while `tx-r7-delayed-old` is still open in `pendingTwoPhaseDispatches`!
    expect(
      supervisor.sandbox.evaluateHypothesisStep({
        hypothesisId: hypConfoundTaint.hypothesisId,
        currentStep: 17,
        timelineEpoch: 1,
        blockedObstacleResolved: false,
        confounders: { enteredUnrelatedRoom: true },
      }).rejectionReason,
    ).toBe('unrelated_room_or_retreat_confounder')

    // R11 `P1-07`: Recording an unattributed observation while `tx-r7-delayed-old` is still open enters `ambiguousOpenDispatchObservationIds`
    // and MUST be rejected as `beforeObservationId` BOTH while `tx-r7-delayed-old` is open AND after it settles!
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-r7-ambiguous-base',
      stepIndex: 17,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'snap-r7-ambiguous-base', hash: 'hr7ambb', elementNames: ['ConsoleA'], texts: ['Ready'] }),
      evidenceRefs: ['ev:r7-ambiguous-base'],
      unlockedCapabilities: [],
    })
    expect(() =>
      supervisor.sandbox.beginTrustedProbeDispatch({
        receiptId: 'tx-r7-clean-window',
        stepIndex: 17,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        beforeObservationId: 'snap-r7-ambiguous-base',
      }),
    ).toThrow(/Cannot use unattributed or ambiguous observation/)

    // Confounded dispatch `tx-r7-delayed-old` registers `obs-X-delayed-tainted` (immediately marked tainted) and settles:
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'obs-X-delayed-tainted',
      stepIndex: 17,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-r7-delayed-old',
      observation: makeMockObservation({
        id: 'obs-X-delayed-tainted',
        hash: 'hr7obsx',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB welded shut', 'MilestoneAchievedAfterCleanProbe'],
      }),
      evidenceRefs: ['ev:obs-X-delayed-tainted'],
      unlockedCapabilities: [],
    })
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-r7-delayed-old',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'snap-r7-preconf-b',
      afterObservationId: 'obs-X-delayed-tainted',
    })

    // Even after `tx-r7-delayed-old` settled (`0` open dispatches), `snap-r7-ambiguous-base` remains PERMANENTLY forbidden as `beforeObservationId`!
    expect(() =>
      supervisor.sandbox.beginTrustedProbeDispatch({
        receiptId: 'tx-r7-clean-window',
        stepIndex: 17,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        beforeObservationId: 'snap-r7-ambiguous-base',
      }),
    ).toThrow(/Cannot use unattributed or ambiguous observation/)

    // Step (2): Clean post-confound baseline `snap-r7-clean-b` (recorded with `0` open pending dispatches) establishes a valid `verifiedProbeWindow` (`supported`)!
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-r7-clean-b',
      stepIndex: 17,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'snap-r7-clean-b', hash: 'hr7cb', elementNames: ['ConsoleA'], texts: ['Ready'] }),
      evidenceRefs: ['ev:r7-clean-b'],
      unlockedCapabilities: [],
    })
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r7-clean-window',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-r7-clean-b',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-r7-clean-a',
      stepIndex: 17,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-r7-clean-window',
      observation: makeMockObservation({ id: 'snap-r7-clean-a', hash: 'hr7ca', elementNames: ['ConsoleA'], texts: ['Progressing'] }),
      evidenceRefs: ['ev:r7-clean-a'],
      unlockedCapabilities: ['cap_clean_taint_test'],
    })
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-r7-clean-window',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'snap-r7-clean-b',
      afterObservationId: 'snap-r7-clean-a',
    })
    expect(
      supervisor.sandbox.evaluateHypothesisStep({
        hypothesisId: hypConfoundTaint.hypothesisId,
        currentStep: 17,
        timelineEpoch: 1,
        dispatchReceiptId: 'tx-r7-clean-window',
        blockedObstacleResolved: false,
      }).nextStatus,
    ).toBe('supported')

    // Step (3) & (3b): Open an in-flight pending dispatch `tx-r8-open-while-supported` while `hypConfoundTaint` is `supported`,
    // and register `obs-X-unattributed` (without `originDispatchReceiptId`, permanently ambiguous) BEFORE completion!
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r8-open-while-supported',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-r7-clean-a',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'obs-X-unattributed',
      stepIndex: 17,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'obs-X-unattributed',
        hash: 'hr7obsx-unattr',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB welded shut', 'MilestoneAchievedAfterCleanProbe'],
      }),
      evidenceRefs: ['ev:obs-X-unattributed'],
      unlockedCapabilities: [],
    })

    // BEFORE `tx-r8-open-while-supported` completes, evaluating `obs-X-unattributed` OR `obs-X-delayed-tainted`
    // MUST NOT write permanent falsification to Layer B AND MUST NOT mint a verification proof!
    const proofsBeforePreCompletionWindow = supervisor.sandbox.listVerificationProofs().length
    supervisor.sandbox.recordTrustedMilestone({
      milestoneId: 'ms-r8-precompletion-window-check',
      stepIndex: 17,
      timelineEpoch: 1,
      blockedGoalId: hypConfoundTaint.blockedGoalId,
      impasseFingerprint: hypConfoundTaint.impasseFingerprint,
      predicate: { kind: 'text_matches', pattern: 'MilestoneAchievedAfterCleanProbe' },
    })

    const preCompletionFalsifyAttempt = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypConfoundTaint.hypothesisId,
      currentStep: 17,
      timelineEpoch: 1,
      currentObservationId: 'obs-X-unattributed',
      blockedObstacleResolved: false,
    })
    expect(preCompletionFalsifyAttempt.attributionAccepted).toBe(false)
    expect(preCompletionFalsifyAttempt.rejectionReason).toBe('pending_dispatch_in_flight')
    expect(preCompletionFalsifyAttempt.nextStatus).toBe('supported')
    expect(supervisor.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(layerBLenBeforeAmbientBypass)

    const preCompletionBoundTaintedAttempt = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypConfoundTaint.hypothesisId,
      currentStep: 17,
      timelineEpoch: 1,
      currentObservationId: 'obs-X-delayed-tainted',
      blockedObstacleResolved: false,
    })
    expect(preCompletionBoundTaintedAttempt.attributionAccepted).toBe(false)
    expect(preCompletionBoundTaintedAttempt.rejectionReason).toBe('confound_tainted_observation')
    expect(supervisor.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(layerBLenBeforeAmbientBypass)

    const preCompletionProofAttempt = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypConfoundTaint.hypothesisId,
      currentStep: 17,
      timelineEpoch: 1,
      currentObservationId: 'obs-X-unattributed',
      blockedObstacleResolved: true,
      resolvedGoalIds: [hypConfoundTaint.blockedGoalId],
      resolvedImpasseFingerprints: [hypConfoundTaint.impasseFingerprint],
      verifiedMilestoneId: 'ms-r8-precompletion-window-check',
    })
    expect(preCompletionProofAttempt.attributionAccepted).toBe(false)
    expect(preCompletionProofAttempt.rejectionReason).toBe('pending_dispatch_in_flight')
    expect(preCompletionProofAttempt.proof).toBeUndefined()
    expect(supervisor.sandbox.listVerificationProofs()).toHaveLength(proofsBeforePreCompletionWindow)
    expect(supervisor.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(layerBLenBeforeAmbientBypass)

    // Attempting to retroactively rehabilitate `obs-X-unattributed` via `recordTrustedProbeDispatch` MUST throw (`P1-07` R10)!
    expect(() =>
      supervisor.sandbox.recordTrustedProbeDispatch({
        receiptId: 'tx-r8-open-while-supported',
        stepIndex: 17,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'snap-r7-clean-a',
        afterObservationId: 'obs-X-unattributed',
      }),
    ).toThrow(/Cannot retroactively bind unattributed or ambiguous observation/)

    // Settle `tx-r8-open-while-supported` cleanly AND verify write-once dispatch provenance cannot be overwritten (`S3392`)!
    supervisor.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-r8-open-settled',
        stepIndex: 17,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'obs-r8-open-settled', hash: 'hros', elementNames: ['ConsoleA'], texts: ['Settled'] }),
        evidenceRefs: ['ev:obs-r8-open-settled'],
      },
      dispatch: {
        receiptId: 'tx-r8-open-while-supported',
        stepIndex: 17,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'snap-r7-clean-a',
      },
    })
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r8-overwrite-after-obs-attempt',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-r7-clean-b',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'obs-r8-after-dummy-seq',
      stepIndex: 17,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-r8-after-dummy-seq', hash: 'hdum', elementNames: ['ConsoleA'], texts: ['Dummy'] }),
      evidenceRefs: ['ev:obs-r8-after-dummy-seq'],
    })
    // Attempting to re-bind an already-owned `afterObservationId` (even if sequence were valid, or via `originDispatchReceiptId` conflict) is strictly immutable:
    expect(() =>
      supervisor.sandbox.recordTrustedObservation({
        observationId: 'obs-r8-after-dummy-seq',
        stepIndex: 17,
        timelineEpoch: 1,
        originDispatchReceiptId: 'tx-r8-overwrite-after-obs-attempt',
        observation: makeMockObservation({ id: 'obs-r8-after-dummy-seq', hash: 'hdum', elementNames: ['ConsoleA'], texts: ['Dummy'] }),
        evidenceRefs: ['ev:obs-r8-after-dummy-seq'],
      }),
    ).toThrow(/Immutable observation ledger conflict/)
    supervisor.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-r8-settle-overwrite',
        stepIndex: 17,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'obs-r8-settle-overwrite', hash: 'hsetr8', elementNames: ['ConsoleA'], texts: ['Dummy'] }),
        evidenceRefs: ['ev:obs-r8-settle-overwrite'],
      },
      dispatch: {
        receiptId: 'tx-r8-overwrite-after-obs-attempt',
        stepIndex: 17,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'snap-r7-clean-b',
      },
    })

    // Step (4): Submitting old receipt `tx-r7-delayed-old` is rejected!
    expect(
      supervisor.sandbox.evaluateHypothesisStep({
        hypothesisId: hypConfoundTaint.hypothesisId,
        currentStep: 17,
        timelineEpoch: 1,
        dispatchReceiptId: 'tx-r7-delayed-old',
        blockedObstacleResolved: false,
      }).rejectionReason,
    ).toBe('confound_tainted_dispatch_receipt')

    // Step (5): Submitting `currentObservationId: 'obs-X-delayed-tainted'` WITHOUT `dispatchReceiptId` MUST BE REJECTED with zero Layer B growth!
    const delayedTaintedObsAmbientAttempt = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypConfoundTaint.hypothesisId,
      currentStep: 17,
      timelineEpoch: 1,
      currentObservationId: 'obs-X-delayed-tainted',
      blockedObstacleResolved: false,
    })
    expect(delayedTaintedObsAmbientAttempt.attributionAccepted).toBe(false)
    expect(delayedTaintedObsAmbientAttempt.rejectionReason).toBe('confound_tainted_observation')
    expect(delayedTaintedObsAmbientAttempt.nextStatus).toBe('supported')
    expect(supervisor.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(layerBLenBeforeAmbientBypass)

    // Also verify submitting a tainted receipt AFTER TTL expiry (`currentStep > expiresAtStep`) rejects with `confound_tainted_dispatch_receipt`
    // BEFORE past-TTL retirement, AND subsequent past-TTL retirement does NOT write to Layer B (`P1-07` R7 `S4541-4557`)!
    const pastTtlStepForConfound = hypConfoundTaint.expiresAtStep + 1
    const taintedPastTtl = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypConfoundTaint.hypothesisId,
      currentStep: pastTtlStepForConfound,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-r7-delayed-old',
      blockedObstacleResolved: false,
    })
    expect(taintedPastTtl.rejectionReason).toBe('confound_tainted_dispatch_receipt')
    expect(taintedPastTtl.nextStatus).toBe('supported')

    const cleanPastTtlRetirement = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypConfoundTaint.hypothesisId,
      currentStep: pastTtlStepForConfound,
      timelineEpoch: 1,
      blockedObstacleResolved: false,
    })
    expect(cleanPastTtlRetirement.rejectionReason).toBe('ttl_exhausted')
    expect(cleanPastTtlRetirement.nextStatus).toBe('falsified')
    expect(supervisor.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(layerBLenBeforeAmbientBypass)

    // Advance `stepCursor` cleanly so step 18+ tests below use monotonic steps >= `pastTtlStepForConfound`!
    const budgetBaseStep = supervisor.sandbox.getWorldlineStep() + 1

    // 5. Over-budget probe (`maximumProbes: 1`) retires worldline hypothesis WITHOUT polluting Layer B + ALL 6 confounders wiping open `supported` windows
    const layerBBeforeBudgetExhaust = supervisor.sandbox.listLayerBFalsifiedHypotheses().length
    const hypBudget = admitHypothesisViaFullPipeline({
      supervisor,
      stepIndex: budgetBaseStep,
      goalId: 'goal_probe_budget',
      requestId: 'req-probe-budget',
      draft: {
        claim: 'Click ConsoleA once for DoorMechanismB.',
        proposedProbe: 'Click ConsoleA',
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        expectedObservableSignal: [
          { kind: 'capability_unlocked', capabilityKey: 'cap_door_b' },
        ],
        falsificationSignals: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Broken' } },
        ],
        maximumProbes: 1,
      },
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-pb-1b',
      stepIndex: budgetBaseStep,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'snap-pb-1b', hash: 'hpb1b', elementNames: ['ConsoleA'] }),
      evidenceRefs: ['ev:pb-1b'],
      unlockedCapabilities: [],
    })
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-pb-1',
      stepIndex: budgetBaseStep,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-pb-1b',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-pb-1a',
      stepIndex: budgetBaseStep,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-pb-1',
      observation: makeMockObservation({ id: 'snap-pb-1a', hash: 'hpb1a', elementNames: ['ConsoleA'] }),
      evidenceRefs: ['ev:pb-1a'],
      unlockedCapabilities: ['cap_door_b'],
    })
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-pb-1',
      stepIndex: budgetBaseStep,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'snap-pb-1b',
      afterObservationId: 'snap-pb-1a',
    })
    expect(
      supervisor.sandbox.evaluateHypothesisStep({
        hypothesisId: hypBudget.hypothesisId,
        currentStep: budgetBaseStep,
        timelineEpoch: 1,
        dispatchReceiptId: 'tx-pb-1',
        blockedObstacleResolved: false,
      }).nextStatus,
    ).toBe('supported')

    const budgetNextStep = budgetBaseStep + 1
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-pb-2b',
      stepIndex: budgetNextStep,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'snap-pb-2b', hash: 'hpb2b', elementNames: ['ConsoleA'] }),
      evidenceRefs: ['ev:pb-2b'],
      unlockedCapabilities: [],
    })
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-pb-2',
      stepIndex: budgetNextStep,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'snap-pb-2b',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'snap-pb-2a',
      stepIndex: budgetNextStep,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-pb-2',
      observation: makeMockObservation({ id: 'snap-pb-2a', hash: 'hpb2a', elementNames: ['ConsoleA'] }),
      evidenceRefs: ['ev:pb-2a'],
      unlockedCapabilities: ['cap_door_b'],
    })
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-pb-2',
      stepIndex: budgetNextStep,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'snap-pb-2b',
      afterObservationId: 'snap-pb-2a',
    })
    const pbOverBudget = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypBudget.hypothesisId,
      currentStep: budgetNextStep,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-pb-2',
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_probe_budget'],
      resolvedImpasseFingerprints: [hypBudget.impasseFingerprint],
    })
    expect(pbOverBudget.nextStatus).toBe('falsified')
    expect(pbOverBudget.hypothesis.falsificationReason).toBe('probe_budget_exhausted')
    // Non-evidential `probe_budget_exhausted` MUST NOT pollute cross-episode Layer B permanent falsification ledger (`P1-07` R7)!
    expect(supervisor.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(layerBBeforeBudgetExhaust)

    const allSixConfounders = [
      { wipeoutOrRespawnAfterDefeat: true },
      { returnedToTownOrHubEscape: true },
      { checkpointRestored: true },
      { fledOrRetreatedToUnrelatedScene: true },
      { enteredUnrelatedRoom: true },
      { unrelatedSideObjectiveOnly: true },
    ] as const

    let stepCursor = budgetNextStep + 1
    for (const conf of allSixConfounders) {
      const confKey = Object.keys(conf)[0]!
      const goalId = `goal_conf6_${confKey}`
      const hypC = admitHypothesisViaFullPipeline({
        supervisor,
        stepIndex: stepCursor,
        goalId,
        requestId: `req-conf6-${confKey}`,
        draft: {
          claim: 'Click ConsoleA for DoorMechanismB.',
          proposedProbe: 'Click ConsoleA',
          probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
          expectedObservableSignal: [
            { kind: 'capability_unlocked', capabilityKey: `cap_${confKey}` },
          ],
          falsificationSignals: [
            { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Jammed' } },
          ],
          maximumProbes: 3,
        },
      })

      stepCursor += 1
      const bId = `snap-c6-b-${confKey}`
      const aId = `snap-c6-a-${confKey}`
      supervisor.sandbox.recordTrustedObservation({
        observationId: bId,
        stepIndex: stepCursor,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: bId, hash: `hb-${confKey}`, elementNames: ['ConsoleA'] }),
        evidenceRefs: [`ev:${bId}`],
        unlockedCapabilities: [],
      })
      supervisor.sandbox.beginTrustedProbeDispatch({
        receiptId: `tx-c6-${confKey}`,
        stepIndex: stepCursor,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        beforeObservationId: bId,
      })
      supervisor.sandbox.recordTrustedObservation({
        observationId: aId,
        stepIndex: stepCursor,
        timelineEpoch: 1,
        originDispatchReceiptId: `tx-c6-${confKey}`,
        observation: makeMockObservation({ id: aId, hash: `ha-${confKey}`, elementNames: ['ConsoleA'] }),
        evidenceRefs: [`ev:${aId}`],
        unlockedCapabilities: [`cap_${confKey}`],
      })
      supervisor.sandbox.recordTrustedProbeDispatch({
        receiptId: `tx-c6-${confKey}`,
        stepIndex: stepCursor,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: bId,
        afterObservationId: aId,
      })

      expect(
        supervisor.sandbox.evaluateHypothesisStep({
          hypothesisId: hypC.hypothesisId,
          currentStep: stepCursor,
          timelineEpoch: 1,
          dispatchReceiptId: `tx-c6-${confKey}`,
          blockedObstacleResolved: false,
        }).nextStatus,
      ).toBe('supported')

      stepCursor += 1
      const confRes = supervisor.sandbox.evaluateHypothesisStep({
        hypothesisId: hypC.hypothesisId,
        currentStep: stepCursor,
        timelineEpoch: 1,
        blockedObstacleResolved: true,
        resolvedGoalIds: [goalId],
        resolvedImpasseFingerprints: [hypC.impasseFingerprint],
        confounders: conf,
      })
      expect(confRes.attributionAccepted).toBe(false)
      expect(confRes.nextStatus).toBe('testing')

      stepCursor += 1
      supervisor.sandbox.recordTrustedRecoveryEvent({
        eventId: `rec-after-wipe-${confKey}`,
        stepIndex: stepCursor,
        timelineEpoch: 1,
        incidentId: hypC.incidentId,
        blockedGoalId: goalId,
        impasseFingerprint: hypC.impasseFingerprint,
        grade: 'R3',
      })
      const afterWipeAttempt = supervisor.sandbox.evaluateHypothesisStep({
        hypothesisId: hypC.hypothesisId,
        currentStep: stepCursor,
        timelineEpoch: 1,
        blockedObstacleResolved: true,
        resolvedGoalIds: [goalId],
        resolvedImpasseFingerprints: [hypC.impasseFingerprint],
        recoveryEventId: `rec-after-wipe-${confKey}`,
      })
      expect(afterWipeAttempt.attributionAccepted).toBe(false)
      expect(afterWipeAttempt.rejectionReason).toBe('missing_verified_probe_execution')
      stepCursor += 1
    }
  })

  it('group 7 & 8 (P0-02 #4/#6/#9, P2-01, P1-08): enforces post-probe milestone observation clamping, atomic proof rollback, strict provenance kind matching, non-empty ancestors, and worldline source rollback', () => {
    let allowProofCommit = false
    const { supervisor } = createEpistemicSupervisorWithAuditor({
      initialTimelineEpoch: 1,
      initialStep: 10,
      proofValidationHook: () => allowProofCommit,
    })

    // Pre-probe observation at step 10 (`pre-probe-obs-10`)
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'pre-probe-obs-10',
      stepIndex: 10,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'pre-probe-obs-10',
        hash: 'hpre10',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB unsealed'], // Even if text matched on an old pre-probe observation, it MUST NOT be usable!
      }),
      evidenceRefs: ['ev:pre-probe-10'],
    })

    const hypAtomic = admitHypothesisViaFullPipeline({
      supervisor,
      stepIndex: 10,
      goalId: 'goal_atomic_commit',
      requestId: 'req-atomic',
      draft: {
        claim: 'Click ConsoleA to unseal DoorMechanismB.',
        proposedProbe: 'Click ConsoleA',
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
        expectedObservableSignal: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
        ],
        falsificationSignals: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Access denied' } },
        ],
      },
    })

    // Same-step R3 recovery event AND same-step milestone recorded BEFORE `beginTrustedProbeDispatch` (`seq < dispatchSeq`, `P0-02` & `P2-B` #1)
    supervisor.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-recorded-before-dispatch-11',
      stepIndex: 11,
      timelineEpoch: 1,
      incidentId: hypAtomic.incidentId,
      blockedGoalId: 'goal_atomic_commit',
      impasseFingerprint: hypAtomic.impasseFingerprint,
      grade: 'R3',
    })
    supervisor.sandbox.recordTrustedMilestone({
      milestoneId: 'ms-recorded-before-dispatch-11',
      stepIndex: 11,
      timelineEpoch: 1,
      blockedGoalId: 'goal_atomic_commit',
      impasseFingerprint: hypAtomic.impasseFingerprint,
      predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' },
    })

    supervisor.sandbox.recordTrustedObservation({
      observationId: 'at-b',
      stepIndex: 11,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'at-b',
        hash: 'hatb',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB sealed'],
      }),
      evidenceRefs: ['ev:at-b'],
      currentSceneKey: 'chamber_b',
    })
    // Authentic Two-Phase Dispatch Order (`P0-02`): `beforeObs` -> `beginTrustedProbeDispatch` -> `afterObs` -> `recordTrustedProbeDispatch`!
    supervisor.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-at-11',
      stepIndex: 11,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'at-b',
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: 'at-a',
      stepIndex: 11,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-at-11',
      observation: makeMockObservation({
        id: 'at-a',
        hash: 'hata',
        elementNames: ['ConsoleA', 'DoorMechanismB'],
        texts: ['DoorMechanismB unsealed'],
      }),
      evidenceRefs: ['ev:at-a'],
      currentSceneKey: 'corridor_beyond_b',
    })
    supervisor.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-at-11',
      stepIndex: 11,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'at-b',
      afterObservationId: 'at-a',
    })

    supervisor.sandbox.recordTrustedMilestone({
      milestoneId: 'ms-newly-true-strong',
      stepIndex: 11,
      timelineEpoch: 1,
      blockedGoalId: 'goal_atomic_commit',
      impasseFingerprint: hypAtomic.impasseFingerprint,
      predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' },
    })

    // Immutable milestone ledger rejects overwriting `ms-newly-true-strong` with different predicate WITHOUT advancing clock (`P2-A`)!
    expect(() =>
      supervisor.sandbox.recordTrustedMilestone({
        milestoneId: 'ms-newly-true-strong',
        stepIndex: 77,
        timelineEpoch: 1,
        blockedGoalId: 'goal_atomic_commit',
        impasseFingerprint: hypAtomic.impasseFingerprint,
        predicate: { kind: 'text_matches', pattern: 'Mutated milestone text' },
      }),
    ).toThrow(/Immutable milestone ledger conflict/)
    expect(supervisor.sandbox.getWorldlineStep()).toBe(11)

    // 1. Entering `supported` on step 11 while `allowProofCommit = false` (`P2-01`)
    const failedSchemaCommit = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypAtomic.hypothesisId,
      currentStep: 11,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-at-11',
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_atomic_commit'],
      resolvedImpasseFingerprints: [hypAtomic.impasseFingerprint],
      verifiedMilestoneId: 'ms-newly-true-strong',
    })
    expect(failedSchemaCommit.attributionAccepted).toBe(false)
    expect(failedSchemaCommit.nextStatus).toBe('supported')
    expect(supervisor.sandbox.listVerificationProofs()).toHaveLength(0)

    // 1b. Same-step `rec-recorded-before-dispatch-11` (`recoverySeq < dispatchSeq`) MUST fail closed (`P0-02` #3)!
    allowProofCommit = true
    const preDispatchRecoveryAttempt = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypAtomic.hypothesisId,
      currentStep: 11,
      timelineEpoch: 1,
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_atomic_commit'],
      resolvedImpasseFingerprints: [hypAtomic.impasseFingerprint],
      recoveryEventId: 'rec-recorded-before-dispatch-11',
    })
    expect(preDispatchRecoveryAttempt.attributionAccepted).toBe(false)
    expect(preDispatchRecoveryAttempt.rejectionReason).toBe('missing_incident_bound_r3_or_strong_milestone')
    expect(supervisor.sandbox.listVerificationProofs()).toHaveLength(0)

    // 1c. Same-step `ms-recorded-before-dispatch-11` (`milestoneSeq < dispatchSeq`) MUST ALSO fail closed (`P2-B` #1 `CT:2170-2189`)!
    const preDispatchMilestoneAttempt = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypAtomic.hypothesisId,
      currentStep: 11,
      timelineEpoch: 1,
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_atomic_commit'],
      resolvedImpasseFingerprints: [hypAtomic.impasseFingerprint],
      verifiedMilestoneId: 'ms-recorded-before-dispatch-11',
    })
    expect(preDispatchMilestoneAttempt.attributionAccepted).toBe(false)
    expect(preDispatchMilestoneAttempt.rejectionReason).toBe('missing_incident_bound_r3_or_strong_milestone')
    expect(supervisor.sandbox.listVerificationProofs()).toHaveLength(0)

    // 2. Passing pre-probe observation `pre-probe-obs-10` AND same-step pre-dispatch `at-b` as `currentObservationId` MUST BOTH fail closed (`invalid_post_probe_observation`, `P0-02` ④ & `P2-B` #3)!
    allowProofCommit = true
    for (const badCurrentObsId of ['pre-probe-obs-10', 'at-b'] as const) {
      const preProbeObsMilestoneAttempt = supervisor.sandbox.evaluateHypothesisStep({
        hypothesisId: hypAtomic.hypothesisId,
        currentStep: 12,
        timelineEpoch: 1,
        currentObservationId: badCurrentObsId,
        blockedObstacleResolved: true,
        resolvedGoalIds: ['goal_atomic_commit'],
        resolvedImpasseFingerprints: [hypAtomic.impasseFingerprint],
        verifiedMilestoneId: 'ms-newly-true-strong',
      })
      expect(preProbeObsMilestoneAttempt.attributionAccepted).toBe(false)
      expect(preProbeObsMilestoneAttempt.rejectionReason).toBe('invalid_post_probe_observation')
      expect(supervisor.sandbox.listVerificationProofs()).toHaveLength(0)
    }

    // 3. Valid post-probe observation `at-a` atomically mints proof and promotes to `verified`!
    const validCommit = supervisor.sandbox.evaluateHypothesisStep({
      hypothesisId: hypAtomic.hypothesisId,
      currentStep: 12,
      timelineEpoch: 1,
      currentObservationId: 'at-a',
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_atomic_commit'],
      resolvedImpasseFingerprints: [hypAtomic.impasseFingerprint],
      verifiedMilestoneId: 'ms-newly-true-strong',
    })
    expect(validCommit.nextStatus).toBe('verified')
    expect(validCommit.attributionAccepted).toBe(true)
    const proof = validCommit.proof!

    // 4. `P1-08` Strict Provenance Consistency:
    // (a) Zero-ancestor `local_inference` (`derivedFrom: []`) MUST fail closed!
    expect(
      supervisor.sandbox.canPromoteToPersistentMemory({
        origin: 'local_inference',
        derivedFrom: [],
        verificationProofIds: [],
      }),
    ).toBe(false)

    // (b) Conflicting source kind registration (`ev:at-a` is `native_observation`, re-registering as `verified_rule`) MUST throw!
    expect(() =>
      supervisor.sandbox.registerTrustedNativeSource('ev:at-a', 'verified_rule'),
    ).toThrow(/Conflicting provenance source kind/)

    // (c) Mismatched declared kind (`ev:at-a` is `native_observation`, declared as `verified_rule`) MUST return `false`!
    expect(
      supervisor.sandbox.canPromoteToPersistentMemory({
        origin: 'local_inference',
        derivedFrom: ['ev:at-a'],
        ancestors: [{ id: 'ev:at-a', kind: 'verified_rule' }],
        verificationProofIds: [],
      }),
    ).toBe(false)

    // (d) Duplicate conflicting ancestor entries on the same provenance object MUST return `false`!
    expect(
      supervisor.sandbox.canPromoteToPersistentMemory({
        origin: 'local_inference',
        derivedFrom: ['ev:at-a'],
        ancestors: [
          { id: 'ev:at-a', kind: 'native_observation' },
          { id: 'ev:at-a', kind: 'verified_rule' },
        ],
        verificationProofIds: [],
      }),
    ).toBe(false)

    // (e) Exact matching `native_observation` succeeds on active worldline, and cross-timeline `verified_rule` persists across `onCheckpointRestore` while worldline `native_observation` is cleared!
    supervisor.sandbox.registerTrustedNativeSource('rule:universal-physics-1', 'verified_rule')
    expect(
      supervisor.sandbox.canPromoteToPersistentMemory({
        origin: 'local_inference',
        derivedFrom: ['ev:at-a'],
        ancestors: [{ id: 'ev:at-a', kind: 'native_observation' }],
        verificationProofIds: [],
      }),
    ).toBe(true)

    const taintedMixed = deriveKnowledgeProvenance({
      parents: [
        {
          origin: 'verified_external_learning',
          derivedFrom: [hypAtomic.hypothesisId],
          ancestors: [{ id: hypAtomic.hypothesisId, kind: 'external_hypothesis' }],
          verificationProofIds: [proof.proofId],
        },
        {
          origin: 'local_inference',
          derivedFrom: ['unverified_external_alias'],
          ancestors: [{ id: 'unverified_external_alias', kind: 'external_hypothesis' }],
          verificationProofIds: [],
        },
      ],
      requestedOrigin: 'local_inference',
    })
    expect(taintedMixed.origin).toBe('external_hypothesis')
    expect(supervisor.sandbox.canPromoteToPersistentMemory(taintedMixed)).toBe(false)

    // (f) `deriveKnowledgeProvenance` conflict preservation (`P1-08` `S:4519-4531`):
    // Two parents declaring different `kind`s for the same ancestor ID (`ev:at-a` as `native_observation` vs `verified_rule`)
    // MUST preserve BOTH conflicting declarations, set `hasConflictingAncestors: true`, and fail `canPromoteToPersistentMemory`!
    const derivedWithKindConflict = deriveKnowledgeProvenance({
      parents: [
        {
          origin: 'local_inference',
          derivedFrom: ['ev:at-a'],
          ancestors: [{ id: 'ev:at-a', kind: 'native_observation' }],
          verificationProofIds: [],
        },
        {
          origin: 'local_inference',
          derivedFrom: ['ev:at-a'],
          ancestors: [{ id: 'ev:at-a', kind: 'verified_rule' }],
          verificationProofIds: [],
        },
      ],
      requestedOrigin: 'local_inference',
    })
    expect(derivedWithKindConflict.hasConflictingAncestors).toBe(true)
    expect(derivedWithKindConflict.origin).toBe('external_hypothesis')
    expect(derivedWithKindConflict.ancestors).toEqual([
      { id: 'ev:at-a', kind: 'native_observation' },
      { id: 'ev:at-a', kind: 'verified_rule' },
    ])
    expect(supervisor.sandbox.canPromoteToPersistentMemory(derivedWithKindConflict)).toBe(false)

    // (g) `P1-08` & `P2-B` #4 (`CT:2263-2348`): Direct bidirectional ID collision proof between external hypotheses & native sources!
    // Direction 1 (External admitted FIRST -> Native registration SECOND): `hypAtomic.hypothesisId` is already an external hypothesis -> `registerTrustedNativeSource` MUST throw!
    expect(() =>
      supervisor.sandbox.registerTrustedNativeSource(hypAtomic.hypothesisId, 'native_observation'),
    ).toThrow(/already registered as external_hypothesis/)
    expect(() =>
      supervisor.sandbox.registerTrustedNativeSource(hypAtomic.hypothesisId, 'verified_rule'),
    ).toThrow(/already registered as external_hypothesis/)

    // Direction 2 (Native registered FIRST -> External admission SECOND): Pre-register `'hyp-1-tl-primary-e1'` as a native source on a fresh sandbox -> external candidate with that colliding ID MUST be rejected!
    const { supervisor: collisionSup } = createEpistemicSupervisorWithAuditor({
      initialTimelineId: 'tl-primary',
      initialTimelineEpoch: 1,
      initialStep: 10,
    })
    collisionSup.sandbox.registerTrustedNativeSource('hyp-1-tl-primary-e1', 'native_observation')
    const colDraft: ExternalHypothesisCandidateDraft = {
      claim: 'Click ConsoleA to unseal DoorMechanismB.',
      proposedProbe: 'Click ConsoleA',
      probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
      expectedObservableSignal: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
      ],
      falsificationSignals: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'Access denied' } },
      ],
    }
    const colObsMap = makeEvidenceMap([
      {
        evidenceId: 'obs:col-10',
        stepIndex: 10,
        texts: ['DoorMechanismB locked'],
        elementNames: ['DoorMechanismB', 'ConsoleA'],
        obstacleContextTag: 'goal_col_10',
      },
    ])
    const colProbes = registerExhaustedProbesOnSandbox({
      supervisor: collisionSup,
      targetObstacleId: 'goal_col_10',
      stepIndex: 10,
    })
    const colIssued = collisionSup.authorizeAndIssuePermit({
      requestId: 'req-collision-dir2',
      escalation: {
        stepIndex: 10,
        policy: { ...ACTIVE_POLICY, escalationCooldownSteps: 1 },
        blockedGoalId: 'goal_col_10',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:col-10'],
        observedEvidenceById: colObsMap,
        attemptedLocalProbes: colProbes,
        registeredAffordances: [makeAffordanceFromDraft('goal_col_10', colDraft)],
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:col-10'], confidence: 0.95 },
      ],
    })
    const colConsumed = collisionSup.permitGate.consumeOutboundPermit({
      permit: colIssued.queryResult!.permit,
      request: colIssued.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 10,
    })
    expect(colConsumed.ok).toBe(true)
    const colSettled = collisionSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: colIssued.queryResult!.request!,
      executionToken: colConsumed.ok ? colConsumed.executionToken : undefined,
      candidateDrafts: [colDraft],
    })
    expect(colSettled.receipt.status).toBe('no_actionable_hypothesis')
    expect(colSettled.receipt.hypothesisIds).toEqual([])
    expect(collisionSup.sandbox.listWorldlineHypotheses()).toHaveLength(0)

    // (h) `P2-A` R7 (`S3479-3561, 3722-3757, 4119-4151, 5690`):
    // 1) Because `hyp-1-tl-primary-e1` was rejected BEFORE committing `hypothesisSeq` on `collisionSup`,
    //    restoring epoch 2 (clearing worldline native observations) and admitting the first clean hypothesis
    //    mints `hyp-1-tl-primary-e2` (proving `hypothesisSeq` was NOT incremented on the rejected collision!).
    collisionSup.sandbox.onCheckpointRestore(2, 'tl-primary', 10)
    const firstCleanAfterCollision = admitHypothesisViaFullPipeline({
      supervisor: collisionSup,
      stepIndex: 10,
      goalId: 'goal_after_col_clean',
      requestId: 'req-after-col-clean',
      draft: colDraft,
    })
    expect(firstCleanAfterCollision.hypothesisId).toBe('hyp-1-tl-primary-e2')

    // 2) Throwing getter inside `registeredAffordances` during `supervisor.detectAndAuthorize` / `reserveAuthorizedEscalationTicket`
    //    at future step 25 MUST NOT advance `worldlineStep` (stays 10), MUST NOT expire an active step-10 permit,
    //    MUST NOT charge campaign budget/requests, and MUST NOT increment `ticketSeq`!
    const { supervisor: p2aSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    const p2aPolicy: EpistemicPolicy = { ...ACTIVE_POLICY, maxConcurrentRequests: 2, permitTtlSteps: 4, escalationCooldownSteps: 1 }
    registerExhaustedProbesOnSandbox({ supervisor: p2aSup, targetObstacleId: 'goal_p2a_live', stepIndex: 10 })
    const liveTicket1 = p2aSup.authorizeAndIssuePermit({
      requestId: 'req-p2a-live-1',
      escalation: {
        stepIndex: 10,
        policy: p2aPolicy,
        blockedGoalId: 'goal_p2a_live',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:p2a-10'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:p2a-10', stepIndex: 10, obstacleContextTag: 'goal_p2a_live' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:p2a-10'], confidence: 0.9 }],
    })
    expect(liveTicket1.escalationDecision.authorizationTicketId).toBe('auth-tkt-1-tl-primary-e1')
    expect(liveTicket1.queryResult?.permit?.permitId).toBe('perm-1-tl-primary-e1')
    expect(p2aSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    const reqsBeforeThrow = p2aSup.sandbox.getCampaignRequestsUsed()
    const costBeforeThrow = p2aSup.sandbox.getCampaignCostMicros()

    registerExhaustedProbesOnSandbox({ supervisor: p2aSup, targetObstacleId: 'goal_p2a_throw', stepIndex: 10 })
    const throwingAffordance = { ...makeAffordanceFromDraft('goal_p2a_throw', colDraft) }
    Object.defineProperty(throwingAffordance, 'affordanceId', {
      enumerable: true,
      get() {
        throw new Error('Synthetic affordance getter throw during reserveAuthorizedEscalationTicket')
      },
    })
    expect(() =>
      p2aSup.detectAndAuthorize({
        stepIndex: 25, // Would expire `liveTicket1` (expiresAtStep: 14) IF clock had prematurely advanced!
        policy: p2aPolicy,
        blockedGoalId: 'goal_p2a_throw',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:p2a-throw'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:p2a-throw', stepIndex: 10, obstacleContextTag: 'goal_p2a_throw' }]),
        registeredAffordances: [throwingAffordance],
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      }),
    ).toThrow(/Synthetic affordance getter throw/)

    // Zero premature clock, permit-expiry, budget, or `ticketSeq` mutation!
    expect(p2aSup.sandbox.getWorldlineStep()).toBe(10)
    expect(p2aSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    expect(p2aSup.sandbox.getCampaignRequestsUsed()).toBe(reqsBeforeThrow)
    expect(p2aSup.sandbox.getCampaignCostMicros()).toBe(costBeforeThrow)

    const cleanTicket2 = p2aSup.authorizeAndIssuePermit({
      requestId: 'req-p2a-clean-2',
      escalation: {
        stepIndex: 10,
        policy: p2aPolicy,
        blockedGoalId: 'goal_p2a_throw',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:p2a-clean'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:p2a-clean', stepIndex: 10, obstacleContextTag: 'goal_p2a_throw' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:p2a-clean'], confidence: 0.9 }],
    })
    expect(cleanTicket2.escalationDecision.authorizationTicketId).toBe('auth-tkt-2-tl-primary-e1')
    expect(cleanTicket2.queryResult?.permit?.permitId).toBe('perm-2-tl-primary-e1')

    // 3) `P2-A` R8 (`S3059, 3098-3100, 3716, 6047-6051`):
    //    - Throwing `clockMs()` AND throwing observation getter on `observedEvidenceById` MUST BOTH leave
    //      `worldlineStep`, `monotonicCampaignStep`, active permits, campaign budget, and `ticketSeq` 100% unchanged!
    let syntheticClockMs = 1_000_000
    let shouldClockThrow = false
    const { supervisor: clockAtomicitySup } = createEpistemicSupervisorWithAuditor({
      initialStep: 10,
      clockMs: () => {
        if (shouldClockThrow)
          throw new Error('Synthetic clockMs hardware failure')
        return syntheticClockMs
      },
    })
    registerExhaustedProbesOnSandbox({ supervisor: clockAtomicitySup, targetObstacleId: 'goal_clock_live', stepIndex: 10 })
    const clockLive1 = clockAtomicitySup.authorizeAndIssuePermit({
      requestId: 'req-clock-atomicity-1',
      escalation: {
        stepIndex: 10,
        policy: p2aPolicy,
        blockedGoalId: 'goal_clock_live',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:clk-10'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:clk-10', stepIndex: 10, obstacleContextTag: 'goal_clock_live' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:clk-10'], confidence: 0.9 }],
    })
    expect(clockLive1.escalationDecision.authorizationTicketId).toBe('auth-tkt-1-tl-primary-e1')
    registerExhaustedProbesOnSandbox({ supervisor: clockAtomicitySup, targetObstacleId: 'goal_clock_fail', stepIndex: 10 })

    // (a) Throwing observation getter at future step 28:
    const throwingObsMap: Record<string, ReturnType<typeof makeEvidenceMap>[string]> = {}
    Object.defineProperty(throwingObsMap, 'obs:clk-throw', {
      enumerable: true,
      get() {
        throw new Error('Synthetic observation map getter throw')
      },
    })
    expect(() =>
      clockAtomicitySup.detectAndAuthorize({
        stepIndex: 28,
        policy: p2aPolicy,
        blockedGoalId: 'goal_clock_fail',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:clk-throw'],
        observedEvidenceById: throwingObsMap,
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      }),
    ).toThrow(/Synthetic observation map getter throw/)
    expect(clockAtomicitySup.sandbox.getWorldlineStep()).toBe(10)
    expect(clockAtomicitySup.sandbox.getCampaignStep()).toBe(10)
    expect(clockAtomicitySup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // (b) Throwing `clockMs()` during `advanceTrustedStep(28)` AND `detectAndAuthorize` at future step 28:
    shouldClockThrow = true
    expect(() => clockAtomicitySup.sandbox.advanceTrustedStep(28)).toThrow(/Synthetic clockMs hardware failure/)
    expect(() =>
      clockAtomicitySup.detectAndAuthorize({
        stepIndex: 28,
        policy: p2aPolicy,
        blockedGoalId: 'goal_clock_fail',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:clk-ok'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:clk-ok', stepIndex: 10, obstacleContextTag: 'goal_clock_fail' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      }),
    ).toThrow(/Synthetic clockMs hardware failure/)

    shouldClockThrow = false
    syntheticClockMs += 10
    // Clocks stayed at 10, `clockLive1` did NOT expire, budget stayed at 1, and next ticket is `auth-tkt-2-tl-primary-e1`!
    expect(clockAtomicitySup.sandbox.getWorldlineStep()).toBe(10)
    expect(clockAtomicitySup.sandbox.getCampaignStep()).toBe(10)
    expect(clockAtomicitySup.sandbox.getActiveConcurrencyCount()).toBe(1)
    expect(clockAtomicitySup.sandbox.getCampaignRequestsUsed()).toBe(1)
    const clockLive2 = clockAtomicitySup.authorizeAndIssuePermit({
      requestId: 'req-clock-atomicity-2',
      escalation: {
        stepIndex: 10,
        policy: p2aPolicy,
        blockedGoalId: 'goal_clock_fail',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:clk-ok'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:clk-ok', stepIndex: 10, obstacleContextTag: 'goal_clock_fail' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:clk-ok'], confidence: 0.9 }],
    })
    expect(clockLive2.escalationDecision.authorizationTicketId).toBe('auth-tkt-2-tl-primary-e1')

    // Checkpoint restore clears worldline observation `ev:at-a`, while preserving cross-timeline `rule:universal-physics-1`!
    supervisor.sandbox.onCheckpointRestore(2)
    expect(
      supervisor.sandbox.canPromoteToPersistentMemory({
        origin: 'local_inference',
        derivedFrom: ['ev:at-a'],
        ancestors: [{ id: 'ev:at-a', kind: 'native_observation' }],
        verificationProofIds: [],
      }),
    ).toBe(false)
    expect(
      supervisor.sandbox.canPromoteToPersistentMemory({
        origin: 'local_inference',
        derivedFrom: ['rule:universal-physics-1'],
        ancestors: [{ id: 'rule:universal-physics-1', kind: 'verified_rule' }],
        verificationProofIds: [],
      }),
    ).toBe(true)
  })

  it('m13-3-r9 closures: enforces case/whitespace-exact blockedGoalId, single-read optional observation getters & colliding keys, zero cross-level permit splicing & groundedTerms guard, retroactive completed-dispatch blocking & open-worldline pending lock, overlapping LHS credential scanning, and single-read clockMs composite atomicity', () => {
    const r9Policy: EpistemicPolicy = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 2,
      maxRequestsPerCampaign: 24,
      escalationCooldownSteps: 1,
      permitTtlSteps: 6,
      allowVisualEvidence: true,
      persistVerifiedKnowledge: true,
    })

    // =========================================================================
    // 1. P1-01: Case- & Whitespace-Exact Machine `blockedGoalId` (`'GateA' !== 'gatea'`, `'Gate  A' !== 'Gate A'`)
    // =========================================================================
    const { supervisor: p101Sup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    const exactDoubleSpaceGoal = 'Gate  A'
    const singleSpaceGoal = 'Gate A'
    const lowerCaseGoal = 'gate  a'

    const fpDoubleSpace = computeCanonicalImpasseFingerprint({
      category: 'high_risk_unknown',
      blockedGoalId: exactDoubleSpaceGoal,
      blockedFrontierFingerprint: 'Frontier_1',
    })
    const fpSingleSpace = computeCanonicalImpasseFingerprint({
      category: 'high_risk_unknown',
      blockedGoalId: singleSpaceGoal,
      blockedFrontierFingerprint: 'Frontier_1',
    })
    const fpLowerCase = computeCanonicalImpasseFingerprint({
      category: 'high_risk_unknown',
      blockedGoalId: lowerCaseGoal,
      blockedFrontierFingerprint: 'Frontier_1',
    })
    expect(fpDoubleSpace).not.toBe(fpSingleSpace)
    expect(fpDoubleSpace).not.toBe(fpLowerCase)
    expect(
      computeCanonicalImpasseFingerprint({ category: 'unknown_mechanic', blockedGoalId: 'GateA' }),
    ).not.toBe(
      computeCanonicalImpasseFingerprint({ category: 'unknown_mechanic', blockedGoalId: 'gatea' }),
    )

    // Recovery events registered for `'Gate A'` or `'gate  a'` MUST NOT authorize `'Gate  A'` high-risk Gate 3!
    registerExhaustedProbesOnSandbox({ supervisor: p101Sup, targetObstacleId: exactDoubleSpaceGoal, stepIndex: 10 })
    p101Sup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-single-space',
      incidentId: 'inc-r9-single-space',
      grade: 'R1',
      stepIndex: 10,
      timelineEpoch: 1,
      blockedGoalId: singleSpaceGoal,
      impasseFingerprint: fpDoubleSpace,
    })
    p101Sup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-lowercase-goal',
      incidentId: 'inc-r9-lowercase-goal',
      grade: 'R1',
      stepIndex: 10,
      timelineEpoch: 1,
      blockedGoalId: lowerCaseGoal,
      impasseFingerprint: fpDoubleSpace,
    })

    const mismatchGoalGate3 = p101Sup.detectAndAuthorize({
      stepIndex: 10,
      policy: r9Policy,
      blockedGoalId: exactDoubleSpaceGoal,
      blockedFrontierFingerprint: 'Frontier_1',
      isGoalBlocked: true,
      category: 'high_risk_unknown',
      highIrreversibleRisk: true,
      minimumSafeInspectionCompleted: true,
      unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
      evidenceRefs: ['obs:g-exact-10'],
      observedEvidenceById: makeEvidenceMap([
        { evidenceId: 'obs:g-exact-10', stepIndex: 10, obstacleContextTag: exactDoubleSpaceGoal },
      ]),
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(mismatchGoalGate3.authorized).toBe(false)
    expect(mismatchGoalGate3.rejectionReason).toBe('local_mrs_not_exhausted')

    // Register authoritative `safe_inspection` for exact `'Gate  A'`, admit hypothesis, and verify proof matching & exact output!
    p101Sup.sandbox.recordTrustedLocalProbeAttempt({
      attemptId: 'att-safe-exact-double-space',
      probeSignature: 'inspect:ConsoleA:exact',
      targetObstacleId: exactDoubleSpaceGoal,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 10,
      outcome: 'safe_inspection',
    })
    const exactAffordance: RegisteredObstacleAffordance = {
      affordanceId: 'aff_exact_gate_double_space',
      blockedGoalId: exactDoubleSpaceGoal,
      probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
      preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
      expectedObservableSignal: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
      ],
      falsificationSignals: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } },
      ],
    }
    const issuedExactGoal = p101Sup.authorizeAndIssuePermit({
      requestId: 'req-r9-exact-goal',
      escalation: {
        stepIndex: 10,
        policy: r9Policy,
        blockedGoalId: exactDoubleSpaceGoal,
        blockedFrontierFingerprint: 'Frontier_1',
        isGoalBlocked: true,
        category: 'high_risk_unknown',
        highIrreversibleRisk: true,
        minimumSafeInspectionCompleted: true,
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:g-exact-10'],
        observedEvidenceById: makeEvidenceMap([
          { evidenceId: 'obs:g-exact-10', stepIndex: 10, obstacleContextTag: exactDoubleSpaceGoal },
        ]),
        distinctLocalProbes: 3,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        registeredAffordances: [exactAffordance],
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:g-exact-10'], confidence: 0.95 }],
    })
    expect(issuedExactGoal.escalationDecision.authorized).toBe(true)
    const consumedExact = p101Sup.permitGate.consumeOutboundPermit({
      permit: issuedExactGoal.queryResult!.permit,
      request: issuedExactGoal.queryResult!.request!,
      expectedCapability: 'epistemic.search',
    })
    expect(consumedExact.ok).toBe(true)
    if (!consumedExact.ok)
      throw new Error('Expected consumedExact.ok')

    const exactDelivered = p101Sup.quarantine.ingestExternalEvidenceWithSettlement({
      request: consumedExact.canonicalRequest,
      executionToken: consumedExact.executionToken,
      rawDocuments: [{ sourceId: 'doc-exact-goal', bodyText: 'Click ConsoleA to unseal DoorMechanismB.' }],
      candidateDrafts: [
        {
          claim: 'Click ConsoleA for DoorMechanismB',
          proposedProbe: 'Click ConsoleA',
          probeContract: exactAffordance.probeContract,
          preconditions: exactAffordance.preconditions,
          expectedObservableSignal: exactAffordance.expectedObservableSignal,
          falsificationSignals: exactAffordance.falsificationSignals,
        },
      ],
    })
    const exactHyp = p101Sup.sandbox.getHypothesis(exactDelivered.receipt.hypothesisIds[0]!)!
    expect(exactHyp.blockedGoalId).toBe('Gate  A')

    p101Sup.sandbox.recordTrustedObservation({
      observationId: 'obs-exact-b',
      stepIndex: 11,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-exact-b', hash: 'hexb', elementNames: ['ConsoleA'], texts: ['Sealed'] }),
      evidenceRefs: ['ev:exact-b'],
    })
    p101Sup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-exact-11',
      stepIndex: 11,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-exact-b',
    })
    p101Sup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-exact-a',
        stepIndex: 11,
        timelineEpoch: 1,
        observation: makeMockObservation({
          id: 'obs-exact-a',
          hash: 'hexa',
          elementNames: ['ConsoleA'],
          texts: ['DoorMechanismB unsealed'],
        }),
        evidenceRefs: ['ev:exact-a'],
      },
      dispatch: {
        receiptId: 'tx-exact-11',
        stepIndex: 11,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-exact-b',
      },
    })

    // Register milestones with wrong case `'gate  a'` and collapsed space `'Gate A'` -> BOTH MUST reject proof minting!
    p101Sup.sandbox.recordTrustedMilestone({
      milestoneId: 'ms-wrong-case',
      stepIndex: 11,
      timelineEpoch: 1,
      blockedGoalId: lowerCaseGoal,
      impasseFingerprint: exactHyp.impasseFingerprint,
      predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' },
    })
    p101Sup.sandbox.recordTrustedMilestone({
      milestoneId: 'ms-collapsed-space',
      stepIndex: 11,
      timelineEpoch: 1,
      blockedGoalId: singleSpaceGoal,
      impasseFingerprint: exactHyp.impasseFingerprint,
      predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' },
    })

    const enteredSupportedExact = p101Sup.sandbox.evaluateHypothesisStep({
      hypothesisId: exactHyp.hypothesisId,
      currentStep: 11,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-exact-11',
      blockedObstacleResolved: true,
      resolvedGoalIds: [singleSpaceGoal, lowerCaseGoal],
      resolvedImpasseFingerprints: [exactHyp.impasseFingerprint],
      verifiedMilestoneId: 'ms-collapsed-space',
    })
    expect(enteredSupportedExact.attributionAccepted).toBe(false)
    expect(enteredSupportedExact.rejectionReason).toBe('blocked_obstacle_not_yet_resolved')

    const wrongMilestoneGoalExact = p101Sup.sandbox.evaluateHypothesisStep({
      hypothesisId: exactHyp.hypothesisId,
      currentStep: 11,
      timelineEpoch: 1,
      blockedObstacleResolved: true,
      resolvedGoalIds: [exactDoubleSpaceGoal],
      resolvedImpasseFingerprints: [exactHyp.impasseFingerprint],
      verifiedMilestoneId: 'ms-wrong-case',
    })
    expect(wrongMilestoneGoalExact.attributionAccepted).toBe(false)
    expect(wrongMilestoneGoalExact.rejectionReason).toBe('missing_incident_bound_r3_or_strong_milestone')

    p101Sup.sandbox.recordTrustedMilestone({
      milestoneId: 'ms-exact-double-space',
      stepIndex: 11,
      timelineEpoch: 1,
      blockedGoalId: exactDoubleSpaceGoal,
      impasseFingerprint: exactHyp.impasseFingerprint,
      predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' },
    })
    const verifiedExactGoal = p101Sup.sandbox.evaluateHypothesisStep({
      hypothesisId: exactHyp.hypothesisId,
      currentStep: 11,
      timelineEpoch: 1,
      blockedObstacleResolved: true,
      resolvedGoalIds: [exactDoubleSpaceGoal],
      resolvedImpasseFingerprints: [exactHyp.impasseFingerprint],
      verifiedMilestoneId: 'ms-exact-double-space',
    })
    expect(verifiedExactGoal.attributionAccepted).toBe(true)
    expect(verifiedExactGoal.proof?.blockedGoalId).toBe('Gate  A')

    // =========================================================================
    // 2. P1-02: Single-Read Property Access Across ALL Optional Fields & Colliding Map Keys
    // =========================================================================
    const { supervisor: p102Sup } = createEpistemicSupervisorWithAuditor({ initialStep: 12 })
    registerExhaustedProbesOnSandbox({ supervisor: p102Sup, targetObstacleId: 'goal_single_read_r9', stepIndex: 12 })

    let mapPropGetterReads = 0
    let allowedKeysGetterReads = 0
    let actionableElementsGetterReads = 0
    let supportedOpsGetterReads = 0
    let elementNamesGetterReads = 0
    let elementRefsGetterReads = 0

    const baseSingleReadRec = makeEvidenceMap([
      { evidenceId: 'obs:sr-12', stepIndex: 12, obstacleContextTag: 'goal_single_read_r9' },
    ])['obs:sr-12']!

    const customElementWithGetterOps = {
      ref: 'e1',
      name: 'ConsoleA',
      enabled: true,
    } as { ref: string, name: string, enabled: boolean, supportedOps?: readonly string[] }
    Object.defineProperty(customElementWithGetterOps, 'supportedOps', {
      enumerable: true,
      get() {
        supportedOpsGetterReads += 1
        // Read #1 only allows `'select'`, Read #2 would flip to `'click'` if re-read!
        return supportedOpsGetterReads === 1 ? ['select'] : ['click']
      },
    })

    const singleReadTargetRec = {
      ...baseSingleReadRec,
      visibleTexts: [...baseSingleReadRec.visibleTexts],
    } as TrustedObservedEvidenceRecord
    Object.defineProperty(singleReadTargetRec, 'allowedKeys', {
      enumerable: true,
      get() {
        allowedKeysGetterReads += 1
        // Read #1 has NO `'Enter'`, Read #2 would sneak in `'Enter'`!
        return allowedKeysGetterReads === 1 ? ['Escape'] : ['Enter']
      },
    })
    Object.defineProperty(singleReadTargetRec, 'actionableElements', {
      enumerable: true,
      get() {
        actionableElementsGetterReads += 1
        return [customElementWithGetterOps]
      },
    })
    Object.defineProperty(singleReadTargetRec, 'actionableElementNames', {
      enumerable: true,
      get() {
        elementNamesGetterReads += 1
        return ['ConsoleA']
      },
    })
    Object.defineProperty(singleReadTargetRec, 'actionableElementRefs', {
      enumerable: true,
      get() {
        elementRefsGetterReads += 1
        return ['e1']
      },
    })

    const escalationInputWithMapGetter = {
      stepIndex: 12,
      policy: r9Policy,
      blockedGoalId: 'goal_single_read_r9',
      isGoalBlocked: true,
      category: 'unknown_mechanic' as const,
      unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
      evidenceRefs: ['obs:sr-12'],
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
      registeredAffordances: [
        {
          affordanceId: 'aff_sr_enter',
          blockedGoalId: 'goal_single_read_r9',
          probeContract: { actionOp: 'press_key' as const, key: 'Enter' },
          preconditions: [],
          expectedObservableSignal: [
            { kind: 'predicate_became_true' as const, predicate: { kind: 'text_matches' as const, pattern: 'DoorMechanismB unsealed' } },
          ],
          falsificationSignals: [
            { kind: 'predicate_became_true' as const, predicate: { kind: 'text_matches' as const, pattern: 'DoorMechanismB locked' } },
          ],
        },
        {
          affordanceId: 'aff_sr_click_console',
          blockedGoalId: 'goal_single_read_r9',
          probeContract: { actionOp: 'click' as const, targetRef: 'e1', targetNameIncludes: 'ConsoleA' },
          preconditions: [],
          expectedObservableSignal: [
            { kind: 'predicate_became_true' as const, predicate: { kind: 'text_matches' as const, pattern: 'DoorMechanismB unsealed' } },
          ],
          falsificationSignals: [
            { kind: 'predicate_became_true' as const, predicate: { kind: 'text_matches' as const, pattern: 'DoorMechanismB locked' } },
          ],
        },
      ],
    } as Parameters<typeof p102Sup.authorizeAndIssuePermit>[0]['escalation']

    Object.defineProperty(escalationInputWithMapGetter, 'observedEvidenceById', {
      enumerable: true,
      get() {
        mapPropGetterReads += 1
        return { 'obs:sr-12': singleReadTargetRec }
      },
    })

    const srIssued = p102Sup.authorizeAndIssuePermit({
      requestId: 'req-r9-single-read-all',
      escalation: escalationInputWithMapGetter,
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_dialogue', evidenceRefs: ['obs:sr-12'], confidence: 0.9 }],
    })
    expect(srIssued.escalationDecision.authorized).toBe(true)
    expect(mapPropGetterReads).toBe(1)
    expect(allowedKeysGetterReads).toBe(1)
    expect(actionableElementsGetterReads).toBe(1)
    expect(supportedOpsGetterReads).toBe(1)
    expect(elementNamesGetterReads).toBe(1)
    expect(elementRefsGetterReads).toBe(1)
    // Neither `press_key: Enter` nor `click: ConsoleA` (only `select` was in Read #1) could sneak in via a 2nd read!
    expect(srIssued.queryResult?.request?.registeredAffordances).toEqual([])

    // Colliding normalized map keys (`'obs:collide'` vs `' obs:collide '`) MUST fail closed!
    registerExhaustedProbesOnSandbox({ supervisor: p102Sup, targetObstacleId: 'goal_key_collision', stepIndex: 13 })
    const cleanCollideRec = makeEvidenceMap([
      { evidenceId: 'obs:collide', stepIndex: 13, obstacleContextTag: 'goal_key_collision' },
    ])['obs:collide']!
    const collidingMap: Record<string, TrustedObservedEvidenceRecord> = {
      'obs:collide': cleanCollideRec,
      ' obs:collide ': cleanCollideRec,
    }
    const collidedRes = p102Sup.detectAndAuthorize({
      stepIndex: 13,
      policy: r9Policy,
      blockedGoalId: 'goal_key_collision',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does DoorMechanismB open?',
      evidenceRefs: ['obs:collide'],
      observedEvidenceById: collidingMap,
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(collidedRes.authorized).toBe(false)
    expect(collidedRes.rejectionReason).toBe('missing_trusted_observations')

    // =========================================================================
    // 3. P1-06: Zero Cross-Level Splicing, Pre-Trim Raw 14-Field Comparison, & `groundedTerms` Guard
    // =========================================================================
    const { supervisor: p106Sup } = createEpistemicSupervisorWithAuditor({ initialStep: 14 })
    registerExhaustedProbesOnSandbox({ supervisor: p106Sup, targetObstacleId: 'goal_p106_slot_a', stepIndex: 14 })
    registerExhaustedProbesOnSandbox({ supervisor: p106Sup, targetObstacleId: 'goal_p106_slot_b', stepIndex: 14 })

    const slotAIssued = p106Sup.authorizeAndIssuePermit({
      requestId: 'req-r9-slot-a',
      escalation: {
        stepIndex: 14,
        policy: r9Policy,
        blockedGoalId: 'goal_p106_slot_a',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:slot-a'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:slot-a', stepIndex: 14, obstacleContextTag: 'goal_p106_slot_a' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:slot-a'], confidence: 0.9 }],
    })
    const slotBIssued = p106Sup.authorizeAndIssuePermit({
      requestId: 'req-r9-slot-b',
      escalation: {
        stepIndex: 14,
        policy: r9Policy,
        blockedGoalId: 'goal_p106_slot_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA work?',
        evidenceRefs: ['obs:slot-b'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:slot-b', stepIndex: 14, obstacleContextTag: 'goal_p106_slot_b' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:slot-b'], confidence: 0.9 }],
    })
    const permitA = slotAIssued.queryResult!.permit!
    const requestA = slotAIssued.queryResult!.request!
    const permitB = slotBIssued.queryResult!.permit!
    const requestB = slotBIssued.queryResult!.request!
    expect(p106Sup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (a) Cross-level Priority 1b splicing `{ permit: { permitId: permitA.permitId }, requestId: requestA.requestId }` MUST NOT release A!
    expect(
      p106Sup.permitGate.abandonUnconsumedPermit({
        permit: { permitId: permitA.permitId },
        requestId: requestA.requestId,
        fromToolPayload: true,
        reason: 'attempted_cross_level_splice',
      }),
    ).toBe(false)
    expect(p106Sup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (b) Full intact outer `permitA` paired with conflicting `requestB.requestId` MUST NOT release A!
    expect(
      p106Sup.permitGate.abandonUnconsumedPermit({
        permit: permitA,
        requestId: requestB.requestId,
        fromToolPayload: true,
        reason: 'attempted_cross_ticket_outer_eviction',
      }),
    ).toBe(false)
    expect(p106Sup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (c) Whitespace-padded outer permit field (`permitId: "${permitA.permitId} "`) MUST fail raw pre-trim comparison & NOT release A!
    const paddedOuterA = { ...permitA, permitId: `${permitA.permitId} ` }
    expect(
      p106Sup.permitGate.abandonUnconsumedPermit({
        permit: paddedOuterA,
        reason: 'whitespace_padded_outer',
      }),
    ).toBe(false)
    const paddedConsumeRes = p106Sup.permitGate.consumeOutboundPermit({
      permit: paddedOuterA,
      request: { ...requestA, permitId: 'corrupt-perm', requestId: 'corrupt-req' },
      expectedCapability: 'epistemic.search',
    })
    expect(paddedConsumeRes.ok).toBe(false)
    if (!paddedConsumeRes.ok)
      expect(paddedConsumeRes.reason).toBe('permit_field_tampered')
    expect(p106Sup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (d) Direct `consumeOutboundPermit` with `groundedTerms: null` / `123` MUST NOT throw past cleanup —
    //     it returns `permit_query_digest_mismatch`, cleanly revokes verified owner B, and leaves A intact!
    const nonIterableTermsRes = p106Sup.permitGate.consumeOutboundPermit({
      permit: permitB,
      request: { ...requestB, groundedTerms: 123 as unknown as typeof requestB.groundedTerms },
      expectedCapability: 'epistemic.search',
    })
    expect(nonIterableTermsRes.ok).toBe(false)
    if (!nonIterableTermsRes.ok)
      expect(nonIterableTermsRes.reason).toBe('permit_query_digest_mismatch')
    expect(p106Sup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // Slot A is STILL intact and consumes cleanly!
    const slotAStillAlive = p106Sup.permitGate.consumeOutboundPermit({
      permit: permitA,
      request: requestA,
      expectedCapability: 'epistemic.search',
    })
    expect(slotAStillAlive.ok).toBe(true)

    // =========================================================================
    // 4. P1-07: Block Retroactive Claiming of Completed Dispatch & Open-Worldline Pending Lock
    // =========================================================================
    const { supervisor: p107Sup } = createEpistemicSupervisorWithAuditor({ initialStep: 20 })
    const hypR9P107 = admitHypothesisViaFullPipeline({
      supervisor: p107Sup,
      stepIndex: 20,
      goalId: 'goal_p107_r9',
      requestId: 'req-p107-r9',
      policy: r9Policy,
      draft: {
        claim: 'Click ConsoleA to unseal DoorMechanismB',
        proposedProbe: 'Click ConsoleA',
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
        expectedObservableSignal: [
          { kind: 'capability_unlocked', capabilityKey: 'cap_r9_clean_a' },
        ],
        falsificationSignals: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB welded' } },
        ],
      },
    })

    // Complete clean dispatch A (`tx-r9-done-A`) -> enters `supported`!
    p107Sup.sandbox.recordTrustedObservation({
      observationId: 'obs-r9-a-before',
      stepIndex: 21,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-r9-a-before', hash: 'hr9ab', elementNames: ['ConsoleA'], texts: ['Ready'] }),
      evidenceRefs: ['ev:r9-a-before'],
      unlockedCapabilities: [],
    })
    p107Sup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r9-done-A',
      stepIndex: 21,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r9-a-before',
    })
    p107Sup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-r9-a-after',
        stepIndex: 21,
        timelineEpoch: 1,
        observation: makeMockObservation({
          id: 'obs-r9-a-after',
          hash: 'hr9aa',
          elementNames: ['ConsoleA'],
          texts: ['DoorMechanismB unsealed'],
        }),
        evidenceRefs: ['ev:r9-a-after'],
        unlockedCapabilities: ['cap_r9_clean_a'],
      },
      dispatch: {
        receiptId: 'tx-r9-done-A',
        stepIndex: 21,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-r9-a-before',
      },
    })
    p107Sup.sandbox.recordTrustedMilestone({
      milestoneId: 'ms-r9-a-unsealed',
      stepIndex: 21,
      timelineEpoch: 1,
      blockedGoalId: 'goal_p107_r9',
      impasseFingerprint: hypR9P107.impasseFingerprint,
      predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' },
    })
    expect(
      p107Sup.sandbox.evaluateHypothesisStep({
        hypothesisId: hypR9P107.hypothesisId,
        currentStep: 21,
        timelineEpoch: 1,
        dispatchReceiptId: 'tx-r9-done-A',
        blockedObstacleResolved: false,
      }).nextStatus,
    ).toBe('supported')

    // Now open a second pending dispatch B (`tx-r9-open-B`) on the active worldline!
    p107Sup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r9-open-B',
      stepIndex: 21,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r9-a-after',
    })

    // (a) Registering a new observation `obs-r9-retro-piggyback` claiming `originDispatchReceiptId = 'tx-r9-done-A'` MUST throw!
    expect(() =>
      p107Sup.sandbox.recordTrustedObservation({
        observationId: 'obs-r9-retro-piggyback',
        stepIndex: 21,
        timelineEpoch: 1,
        originDispatchReceiptId: 'tx-r9-done-A',
        observation: makeMockObservation({
          id: 'obs-r9-retro-piggyback',
          hash: 'hretro',
          elementNames: ['ConsoleA'],
          texts: ['DoorMechanismB welded'],
        }),
        evidenceRefs: ['ev:r9-retro'],
      }),
    ).toThrow(/Cannot retroactively bind new observation/)

    // (b) Attempting proof issuance while `tx-r9-open-B` is open — EVEN OMITTING `currentObservationId` — MUST reject!
    const proofWhilePendingOpen = p107Sup.sandbox.evaluateHypothesisStep({
      hypothesisId: hypR9P107.hypothesisId,
      currentStep: 21,
      timelineEpoch: 1,
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_p107_r9'],
      resolvedImpasseFingerprints: [hypR9P107.impasseFingerprint],
      verifiedMilestoneId: 'ms-r9-a-unsealed',
    })
    expect(proofWhilePendingOpen.attributionAccepted).toBe(false)
    expect(proofWhilePendingOpen.rejectionReason).toBe('pending_dispatch_in_flight')
    expect(p107Sup.sandbox.listVerificationProofs()).toHaveLength(0)

    // (c) Unattributed observation recorded while `tx-r9-open-B` is open stays permanently ambiguous even AFTER `tx-r9-open-B` finishes!
    p107Sup.sandbox.recordTrustedObservation({
      observationId: 'obs-r9-stray-during-b',
      stepIndex: 21,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'obs-r9-stray-during-b',
        hash: 'hstrayb',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB welded'],
      }),
      evidenceRefs: ['ev:r9-stray-b'],
    })
    const evalStrayWhileOpen = p107Sup.sandbox.evaluateHypothesisStep({
      hypothesisId: hypR9P107.hypothesisId,
      currentStep: 21,
      timelineEpoch: 1,
      currentObservationId: 'obs-r9-stray-during-b',
      blockedObstacleResolved: false,
    })
    expect(evalStrayWhileOpen.rejectionReason).toBe('pending_dispatch_in_flight')
    expect(p107Sup.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(0)

    // Settle `tx-r9-open-B` with its own `obs-r9-b-after`:
    p107Sup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-r9-b-after',
        stepIndex: 21,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'obs-r9-b-after', hash: 'hr9ba', elementNames: ['ConsoleA'], texts: ['Settled B'] }),
        evidenceRefs: ['ev:r9-b-after'],
      },
      dispatch: {
        receiptId: 'tx-r9-open-B',
        stepIndex: 21,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'hover',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-r9-a-after',
      },
    })

    // Even after `tx-r9-open-B` settled, `obs-r9-stray-during-b` CANNOT write permanent falsification to Layer B!
    const evalStrayAfterSettled = p107Sup.sandbox.evaluateHypothesisStep({
      hypothesisId: hypR9P107.hypothesisId,
      currentStep: 21,
      timelineEpoch: 1,
      currentObservationId: 'obs-r9-stray-during-b',
      blockedObstacleResolved: false,
    })
    expect(evalStrayAfterSettled.rejectionReason).toBe('unconfirmed_observation_provenance')
    expect(p107Sup.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(0)

    // =========================================================================
    // 5. P1-Mentor Privacy: Overlapping / Chained / Quoted LHS Assignment Key Scanner
    // =========================================================================
    const baseCleanReq = slotAIssued.queryResult!.request!
    for (const leakedConstraint of [
      'note: serviceApiKey=plainserviceval',
      'sceneKey=room&serviceApiKey=plainserviceval',
      'cfg={"note":"x","serviceapiKey":"plainval"}',
      'meta: \'providerPrivateKey\': \'plainproviderval\'',
    ]) {
      const violation = inspectEpistemicRequestEgressPrivacy({
        ...baseCleanReq,
        knownConstraints: [leakedConstraint],
      })
      expect(violation?.kind).toBe('credential_or_email_pii')
    }
    expect(
      inspectEpistemicRequestEgressPrivacy({
        ...baseCleanReq,
        knownConstraints: ['note: sceneKey=room&doorKey=brass&keyCount=2'],
      }),
    ).toBeUndefined()

    // =========================================================================
    // 6. P2-A: Single `clockMs()` Snapshot Per Composite Entry & Full Pre-Commit Atomicity
    // =========================================================================
    const r9WallMs = 5_000_000
    let clockReadsInCurrentOp = 0
    let failOnSecondClockRead = false
    const { supervisor: p2aR9Sup } = createEpistemicSupervisorWithAuditor({
      initialStep: 30,
      clockMs: () => {
        clockReadsInCurrentOp += 1
        if (failOnSecondClockRead && clockReadsInCurrentOp >= 2)
          throw new Error('Second clockMs() call inside single composite operation is forbidden!')
        return r9WallMs
      },
    })
    registerExhaustedProbesOnSandbox({ supervisor: p2aR9Sup, targetObstacleId: 'goal_p2a_r9', stepIndex: 30 })

    // (a) `authorizeAndIssuePermit` MUST read `clockMs()` AT MOST ONCE even when Call #2 is armed to throw!
    failOnSecondClockRead = true
    clockReadsInCurrentOp = 0
    const p2aIssued = p2aR9Sup.authorizeAndIssuePermit({
      requestId: 'req-p2a-r9-single-clock',
      escalation: {
        stepIndex: 31,
        policy: r9Policy,
        blockedGoalId: 'goal_p2a_r9',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:p2a-31'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:p2a-31', stepIndex: 31, obstacleContextTag: 'goal_p2a_r9' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        registeredAffordances: [
          {
            affordanceId: 'aff_p2a_r9',
            blockedGoalId: 'goal_p2a_r9',
            probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
            preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
            expectedObservableSignal: [
              { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
            ],
            falsificationSignals: [
              { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } },
            ],
          },
        ],
      },
      candidateTerms: [
        { text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:p2a-31'], confidence: 0.95 },
        { text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:p2a-31'], confidence: 0.9 },
      ],
    })
    expect(p2aIssued.escalationDecision.authorized).toBe(true)
    expect(clockReadsInCurrentOp).toBe(1)

    // (b) `recordTrustedProbeOutcomeAndDispatch` failing dispatch validation MUST NOT partially register `afterObservation` or advance step!
    failOnSecondClockRead = false
    p2aR9Sup.sandbox.recordTrustedObservation({
      observationId: 'obs-p2a-b',
      stepIndex: 31,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-p2a-b', hash: 'hp2ab', elementNames: ['ConsoleA'], texts: ['Closed'] }),
      evidenceRefs: ['ev:p2a-b'],
    })
    expect(() =>
      p2aR9Sup.sandbox.recordTrustedProbeOutcomeAndDispatch({
        afterObservation: {
          observationId: 'obs-p2a-partial-check',
          stepIndex: 35,
          timelineEpoch: 1,
          observation: makeMockObservation({
            id: 'obs-p2a-partial-check',
            hash: 'hpartial1',
            elementNames: ['ConsoleA'],
            texts: ['Aborted text that must never persist'],
          }),
          evidenceRefs: ['ev:p2a-partial'],
        },
        dispatch: {
          receiptId: 'tx-p2a-missing-begin',
          stepIndex: 35,
          timelineId: 'tl-primary',
          timelineEpoch: 1,
          actionOp: 'click',
          targetLabel: 'ConsoleA',
          dispatched: true,
          beforeObservationId: 'obs-p2a-b',
        },
      }),
    ).toThrow(/missing beginTrustedProbeDispatch/)
    // Clock stayed at 31 AND `'obs-p2a-partial-check'` was NOT committed (can now be cleanly registered with different text)!
    expect(p2aR9Sup.sandbox.getWorldlineStep()).toBe(31)

    p2aR9Sup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-p2a-clean-32',
      stepIndex: 32,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-p2a-b',
    })
    failOnSecondClockRead = true
    clockReadsInCurrentOp = 0
    const atomicCompositeOk = p2aR9Sup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-p2a-partial-check',
        stepIndex: 32,
        timelineEpoch: 1,
        observation: makeMockObservation({
          id: 'obs-p2a-partial-check',
          hash: 'hpartial2',
          elementNames: ['ConsoleA'],
          texts: ['DoorMechanismB unsealed'],
        }),
        evidenceRefs: ['ev:p2a-partial'],
      },
      dispatch: {
        receiptId: 'tx-p2a-clean-32',
        stepIndex: 32,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-p2a-b',
      },
    })
    expect(atomicCompositeOk.dispatch.receiptId).toBe('tx-p2a-clean-32')
    expect(clockReadsInCurrentOp).toBe(1)

    // (c) `evaluateHypothesisStep` ALSO calls `clockMs()` AT MOST ONCE!
    failOnSecondClockRead = false
    const p2aConsumed = p2aR9Sup.permitGate.consumeOutboundPermit({
      permit: p2aIssued.queryResult!.permit,
      request: p2aIssued.queryResult!.request!,
      expectedCapability: 'epistemic.search',
    })
    if (!p2aConsumed.ok)
      throw new Error('Expected p2aConsumed.ok')
    const p2aDelivered = p2aR9Sup.quarantine.ingestExternalEvidenceWithSettlement({
      request: p2aConsumed.canonicalRequest,
      executionToken: p2aConsumed.executionToken,
      rawDocuments: [{ sourceId: 'doc-p2a', bodyText: 'Click ConsoleA to unseal DoorMechanismB.' }],
      candidateDrafts: [
        {
          claim: 'Click ConsoleA to unseal DoorMechanismB',
          proposedProbe: 'Click ConsoleA for DoorMechanismB',
          probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
          preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
          expectedObservableSignal: [
            { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
          ],
          falsificationSignals: [
            { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } },
          ],
        },
      ],
    })
    failOnSecondClockRead = true
    clockReadsInCurrentOp = 0
    const p2aEvalRes = p2aR9Sup.sandbox.evaluateHypothesisStep({
      hypothesisId: p2aDelivered.receipt.hypothesisIds[0]!,
      currentStep: 33,
      timelineEpoch: 1,
      blockedObstacleResolved: false,
    })
    expect(p2aEvalRes.attributionAccepted).toBe(false)
    expect(clockReadsInCurrentOp).toBe(1)
    expect(p2aR9Sup.sandbox.getWorldlineStep()).toBe(33)
  })

  it('m13-3-r10 closures: enforces isolated blockedGoalId MRS/R3 exactness, permanent non-rehabilitable ambiguous observations, tri-state single-read permit & groundedTerms snapshots, single-read surface/two-stage observation adapters, quoted spaced credential LHS scanning, and mid-operation fault-injected pre-commit atomicity', () => {
    const r10Policy: EpistemicPolicy = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 2,
      maxRequestsPerCampaign: 24,
      escalationCooldownSteps: 1,
      permitTtlSteps: 6,
      allowVisualEvidence: true,
      persistVerifiedKnowledge: true,
    })

    // =========================================================================
    // 1. P1-01 Isolated-Variable Coverage (R9 L58):
    //    (a) Normal `unknown_mechanic` (1 contradicted + 1 no_effect -> Gate 3 depends SOLELY on R0/R1 recovery match!)
    //    (b) `R3` proof issuance (no milestone -> proof depends SOLELY on R3 recovery `blockedGoalId` exactness!)
    // =========================================================================
    const { supervisor: isoP101Sup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    const targetGoalExact = 'Gate  A'
    const goalCollapsed = 'Gate A'
    const goalLower = 'gate  a'
    const fpNormalExact = computeCanonicalImpasseFingerprint({
      category: 'unknown_mechanic',
      blockedGoalId: targetGoalExact,
      blockedFrontierFingerprint: 'Frontier_Iso',
    })

    // Register 1 `contradicted` + 1 `no_effect` (`distinct = 2`, `contradicted = 1 < 2`), so Gate 3 requires authoritative R0/R1!
    isoP101Sup.sandbox.recordTrustedLocalProbeAttempt({
      attemptId: 'iso-p1',
      probeSignature: 'click:ConsoleA',
      targetObstacleId: targetGoalExact,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 10,
      outcome: 'contradicted',
    })
    isoP101Sup.sandbox.recordTrustedLocalProbeAttempt({
      attemptId: 'iso-p2',
      probeSignature: 'hover:ConsoleA',
      targetObstacleId: targetGoalExact,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 10,
      outcome: 'no_effect',
    })
    isoP101Sup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-iso-collapsed',
      incidentId: 'inc-iso-pre-1',
      grade: 'R1',
      stepIndex: 10,
      timelineEpoch: 1,
      blockedGoalId: goalCollapsed,
      impasseFingerprint: fpNormalExact,
    })
    isoP101Sup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-iso-lower',
      incidentId: 'inc-iso-pre-2',
      grade: 'R1',
      stepIndex: 10,
      timelineEpoch: 1,
      blockedGoalId: goalLower,
      impasseFingerprint: fpNormalExact,
    })

    const isoObsMap = makeEvidenceMap([
      { evidenceId: 'obs:iso-10', stepIndex: 10, obstacleContextTag: targetGoalExact },
    ])
    const isoAff: RegisteredObstacleAffordance = {
      affordanceId: 'aff_iso_gate_double_space',
      blockedGoalId: targetGoalExact,
      probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
      preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
      expectedObservableSignal: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
      ],
      falsificationSignals: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } },
      ],
    }

    const isoGate3Rejected = isoP101Sup.detectAndAuthorize({
      stepIndex: 10,
      policy: r10Policy,
      blockedGoalId: targetGoalExact,
      blockedFrontierFingerprint: 'Frontier_Iso',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
      evidenceRefs: ['obs:iso-10'],
      observedEvidenceById: isoObsMap,
      distinctLocalProbes: 2,
      contradictedPredictions: 1,
      localAffordableActionsExhausted: true,
    })
    expect(isoGate3Rejected.authorized).toBe(false)
    expect(isoGate3Rejected.rejectionReason).toBe('local_mrs_not_exhausted')

    // Adding ONLY the exact `'Gate  A'` R1 recovery event flips the identical escalation input to `authorized: true`!
    isoP101Sup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-iso-exact',
      incidentId: 'inc-iso-pre-exact',
      grade: 'R1',
      stepIndex: 10,
      timelineEpoch: 1,
      blockedGoalId: targetGoalExact,
      impasseFingerprint: fpNormalExact,
    })
    const isoIssued = isoP101Sup.authorizeAndIssuePermit({
      requestId: 'req-r10-iso-exact',
      escalation: {
        stepIndex: 10,
        policy: r10Policy,
        blockedGoalId: targetGoalExact,
        blockedFrontierFingerprint: 'Frontier_Iso',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:iso-10'],
        observedEvidenceById: isoObsMap,
        distinctLocalProbes: 2,
        contradictedPredictions: 1,
        localAffordableActionsExhausted: true,
        registeredAffordances: [isoAff],
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:iso-10'], confidence: 0.95 }],
    })
    expect(isoIssued.escalationDecision.authorized).toBe(true)
    expect(isoIssued.escalationDecision.incident?.recoveryEventIds).toEqual(['rec-iso-exact'])

    const isoConsumed = isoP101Sup.permitGate.consumeOutboundPermit({
      permit: isoIssued.queryResult!.permit,
      request: isoIssued.queryResult!.request!,
      expectedCapability: 'epistemic.search',
    })
    if (!isoConsumed.ok)
      throw new Error('Expected isoConsumed.ok')
    const isoDelivered = isoP101Sup.quarantine.ingestExternalEvidenceWithSettlement({
      request: isoConsumed.canonicalRequest,
      executionToken: isoConsumed.executionToken,
      rawDocuments: [{ sourceId: 'doc-iso', bodyText: 'Click ConsoleA to unseal DoorMechanismB.' }],
      candidateDrafts: [
        {
          claim: 'Click ConsoleA for DoorMechanismB',
          proposedProbe: 'Click ConsoleA',
          probeContract: isoAff.probeContract,
          preconditions: isoAff.preconditions,
          expectedObservableSignal: isoAff.expectedObservableSignal,
          falsificationSignals: isoAff.falsificationSignals,
        },
      ],
    })
    const isoHyp = isoP101Sup.sandbox.getHypothesis(isoDelivered.receipt.hypothesisIds[0]!)!
    isoP101Sup.sandbox.recordTrustedObservation({
      observationId: 'obs-iso-b11',
      stepIndex: 11,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-iso-b11', hash: 'hisob', elementNames: ['ConsoleA'], texts: ['Locked'] }),
      evidenceRefs: ['ev:iso-b11'],
    })
    isoP101Sup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-iso-11',
      stepIndex: 11,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-iso-b11',
    })
    isoP101Sup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-iso-a11',
        stepIndex: 11,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'obs-iso-a11', hash: 'hisoa', elementNames: ['ConsoleA'], texts: ['DoorMechanismB unsealed'] }),
        evidenceRefs: ['ev:iso-a11'],
      },
      dispatch: {
        receiptId: 'tx-iso-11',
        stepIndex: 11,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-iso-b11',
      },
    })

    // Register R3 events where ONLY `blockedGoalId` differs (`'Gate A'` and `'gate  a'`), with exact `incidentId` & `impasseFingerprint`:
    isoP101Sup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-r3-iso-collapsed',
      incidentId: isoHyp.incidentId,
      grade: 'R3',
      stepIndex: 11,
      timelineEpoch: 1,
      blockedGoalId: goalCollapsed,
      impasseFingerprint: isoHyp.impasseFingerprint,
    })
    isoP101Sup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-r3-iso-lower',
      incidentId: isoHyp.incidentId,
      grade: 'R3',
      stepIndex: 11,
      timelineEpoch: 1,
      blockedGoalId: goalLower,
      impasseFingerprint: isoHyp.impasseFingerprint,
    })

    const r3CollapsedReject = isoP101Sup.sandbox.evaluateHypothesisStep({
      hypothesisId: isoHyp.hypothesisId,
      currentStep: 11,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-iso-11',
      blockedObstacleResolved: true,
      resolvedGoalIds: [targetGoalExact],
      resolvedImpasseFingerprints: [isoHyp.impasseFingerprint],
      recoveryEventId: 'rec-r3-iso-collapsed',
    })
    expect(r3CollapsedReject.attributionAccepted).toBe(false)
    expect(r3CollapsedReject.rejectionReason).toBe('missing_incident_bound_r3_or_strong_milestone')

    const r3LowerReject = isoP101Sup.sandbox.evaluateHypothesisStep({
      hypothesisId: isoHyp.hypothesisId,
      currentStep: 11,
      timelineEpoch: 1,
      blockedObstacleResolved: true,
      resolvedGoalIds: [targetGoalExact],
      resolvedImpasseFingerprints: [isoHyp.impasseFingerprint],
      recoveryEventId: 'rec-r3-iso-lower',
    })
    expect(r3LowerReject.attributionAccepted).toBe(false)
    expect(r3LowerReject.rejectionReason).toBe('missing_incident_bound_r3_or_strong_milestone')

    isoP101Sup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-r3-iso-exact',
      incidentId: isoHyp.incidentId,
      grade: 'R3',
      stepIndex: 11,
      timelineEpoch: 1,
      blockedGoalId: targetGoalExact,
      impasseFingerprint: isoHyp.impasseFingerprint,
    })
    const r3ExactAccepted = isoP101Sup.sandbox.evaluateHypothesisStep({
      hypothesisId: isoHyp.hypothesisId,
      currentStep: 11,
      timelineEpoch: 1,
      blockedObstacleResolved: true,
      resolvedGoalIds: [targetGoalExact],
      resolvedImpasseFingerprints: [isoHyp.impasseFingerprint],
      recoveryEventId: 'rec-r3-iso-exact',
    })
    expect(r3ExactAccepted.attributionAccepted).toBe(true)
    expect(r3ExactAccepted.proof?.recoveryEventId).toBe('rec-r3-iso-exact')
    expect(r3ExactAccepted.proof?.blockedGoalId).toBe('Gate  A')

    // =========================================================================
    // 2. P1-07 (R9 L130-172): Permanent Non-Rehabilitable Ambiguous Observations (Single & Multi Pending)
    // =========================================================================
    const { supervisor: permAmbSup } = createEpistemicSupervisorWithAuditor({ initialStep: 15 })
    const hypPermAmb = admitHypothesisViaFullPipeline({
      supervisor: permAmbSup,
      stepIndex: 15,
      goalId: 'goal_perm_ambiguous_r10',
      requestId: 'req-perm-ambiguous-r10',
      draft: {
        claim: 'Click ConsoleA to unseal DoorMechanismB.',
        proposedProbe: 'Click ConsoleA',
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
        expectedObservableSignal: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
        ],
        falsificationSignals: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB shattered' } },
        ],
      },
    })

    // (a) Single pending dispatch open -> unattributed `obs-r10-unattrib-single` CANNOT be retroactively bound!
    permAmbSup.sandbox.recordTrustedObservation({
      observationId: 'obs-r10-base-16',
      stepIndex: 16,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-r10-base-16', hash: 'hr10b16', elementNames: ['ConsoleA'], texts: ['Sealed'] }),
      evidenceRefs: ['ev:r10-base-16'],
    })
    permAmbSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r10-single-pending',
      stepIndex: 16,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r10-base-16',
    })
    permAmbSup.sandbox.recordTrustedObservation({
      observationId: 'obs-r10-unattrib-single',
      stepIndex: 16,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'obs-r10-unattrib-single',
        hash: 'hr10u1',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB shattered'],
      }),
      evidenceRefs: ['ev:r10-unattrib-single'],
    })

    expect(() =>
      permAmbSup.sandbox.recordTrustedProbeDispatch({
        receiptId: 'tx-r10-single-pending',
        stepIndex: 16,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-r10-base-16',
        afterObservationId: 'obs-r10-unattrib-single',
      }),
    ).toThrow(/Cannot retroactively bind unattributed or ambiguous observation/)

    expect(() =>
      permAmbSup.sandbox.recordTrustedProbeOutcomeAndDispatch({
        afterObservation: {
          observationId: 'obs-r10-unattrib-single',
          stepIndex: 16,
          timelineEpoch: 1,
          observation: makeMockObservation({
            id: 'obs-r10-unattrib-single',
            hash: 'hr10u1',
            elementNames: ['ConsoleA'],
            texts: ['DoorMechanismB shattered'],
          }),
          evidenceRefs: ['ev:r10-unattrib-single'],
        },
        dispatch: {
          receiptId: 'tx-r10-single-pending',
          stepIndex: 16,
          timelineId: 'tl-primary',
          timelineEpoch: 1,
          actionOp: 'click',
          targetLabel: 'ConsoleA',
          dispatched: true,
          beforeObservationId: 'obs-r10-base-16',
        },
      }),
    ).toThrow(/Cannot retroactively bind unattributed or ambiguous observation/)

    // Settle `tx-r10-single-pending` legitimately via explicit `originDispatchReceiptId`:
    permAmbSup.sandbox.recordTrustedObservation({
      observationId: 'obs-r10-bound-single',
      stepIndex: 16,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-r10-single-pending',
      observation: makeMockObservation({
        id: 'obs-r10-bound-single',
        hash: 'hr10bs1',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB unsealed'],
      }),
      evidenceRefs: ['ev:r10-bound-single'],
    })
    permAmbSup.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-r10-single-pending',
      stepIndex: 16,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      beforeObservationId: 'obs-r10-base-16',
      afterObservationId: 'obs-r10-bound-single',
    })
    expect(
      permAmbSup.sandbox.evaluateHypothesisStep({
        hypothesisId: hypPermAmb.hypothesisId,
        currentStep: 16,
        timelineEpoch: 1,
        dispatchReceiptId: 'tx-r10-single-pending',
        blockedObstacleResolved: false,
      }).nextStatus,
    ).toBe('supported')

    // Even after `tx-r10-single-pending` settled, `obs-r10-unattrib-single` remains permanently ambiguous!
    const afterSingleSettled = permAmbSup.sandbox.evaluateHypothesisStep({
      hypothesisId: hypPermAmb.hypothesisId,
      currentStep: 16,
      timelineEpoch: 1,
      currentObservationId: 'obs-r10-unattrib-single',
      blockedObstacleResolved: false,
    })
    expect(afterSingleSettled.rejectionReason).toBe('unconfirmed_observation_provenance')
    expect(permAmbSup.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(0)

    // (b) Multiple concurrent pending dispatches (`tx-r10-m1`, `tx-r10-m2`) -> unattributed `obs-r10-unattrib-multi` CANNOT bind to either!
    permAmbSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r10-m1',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r10-bound-single',
    })
    permAmbSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r10-m2',
      stepIndex: 17,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r10-bound-single',
    })
    permAmbSup.sandbox.recordTrustedObservation({
      observationId: 'obs-r10-unattrib-multi',
      stepIndex: 17,
      timelineEpoch: 1,
      observation: makeMockObservation({
        id: 'obs-r10-unattrib-multi',
        hash: 'hr10um',
        elementNames: ['ConsoleA'],
        texts: ['DoorMechanismB shattered'],
      }),
      evidenceRefs: ['ev:r10-unattrib-multi'],
    })
    for (const pendingId of ['tx-r10-m1', 'tx-r10-m2'] as const) {
      expect(() =>
        permAmbSup.sandbox.recordTrustedProbeDispatch({
          receiptId: pendingId,
          stepIndex: 17,
          timelineId: 'tl-primary',
          timelineEpoch: 1,
          actionOp: 'click',
          targetLabel: 'ConsoleA',
          dispatched: true,
          beforeObservationId: 'obs-r10-bound-single',
          afterObservationId: 'obs-r10-unattrib-multi',
        }),
      ).toThrow(/Cannot retroactively bind unattributed or ambiguous observation/)
    }

    // =========================================================================
    // 3. P1-06 (R9 L95-127): Tri-State Permit Snapshot (Zero 2nd Getter Read After Invalid),
    //    Single-Read `request.permitId` / `requestId` / `groundedTerms`, & Untrimmed Release
    // =========================================================================
    const { supervisor: p106R10Sup } = createEpistemicSupervisorWithAuditor({ initialStep: 20 })
    registerExhaustedProbesOnSandbox({ supervisor: p106R10Sup, targetObstacleId: 'goal_r10_slot_a', stepIndex: 20 })
    registerExhaustedProbesOnSandbox({ supervisor: p106R10Sup, targetObstacleId: 'goal_r10_slot_b', stepIndex: 20 })

    const r10SlotA = p106R10Sup.authorizeAndIssuePermit({
      requestId: 'req-r10-slot-a',
      escalation: {
        stepIndex: 20,
        policy: r10Policy,
        blockedGoalId: 'goal_r10_slot_a',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r10-sa'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r10-sa', stepIndex: 20, obstacleContextTag: 'goal_r10_slot_a' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r10-sa'], confidence: 0.95 }],
    })
    const r10SlotB = p106R10Sup.authorizeAndIssuePermit({
      requestId: 'req-r10-slot-b',
      escalation: {
        stepIndex: 20,
        policy: r10Policy,
        blockedGoalId: 'goal_r10_slot_b',
        isGoalBlocked: true,
        category: 'missing_prerequisite',
        unresolvedQuestion: 'Where is EmblemKey for DoorMechanismB?',
        evidenceRefs: ['obs:r10-sb'],
        observedEvidenceById: makeEvidenceMap([
          {
            evidenceId: 'obs:r10-sb',
            stepIndex: 20,
            texts: ['DoorMechanismB requires EmblemKey'],
            obstacleContextTag: 'goal_r10_slot_b',
          },
        ]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'EmblemKey', origin: 'observed_ui', evidenceRefs: ['obs:r10-sb'], confidence: 0.95 }],
    })
    const permR10A = r10SlotA.queryResult!.permit!
    const reqR10A = r10SlotA.queryResult!.request!
    const permR10B = r10SlotB.queryResult!.permit!
    const reqR10B = r10SlotB.queryResult!.request!
    expect(p106R10Sup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (a) Stateful `outerPermit.permitId` getter: Read #1 invalid padded `"${permR10A.permitId} "` -> Read #2 valid `permR10A.permitId`!
    // Must read `permitId` ONLY ONCE and NEVER release `permR10A`!
    let flipPermitIdReads = 0
    const flippingOuterPermitA = { ...permR10A }
    Object.defineProperty(flippingOuterPermitA, 'permitId', {
      enumerable: true,
      get() {
        flipPermitIdReads += 1
        return flipPermitIdReads === 1 ? `${permR10A.permitId} ` : permR10A.permitId
      },
    })
    const flipConsumeRes = p106R10Sup.permitGate.consumeOutboundPermit({
      permit: flippingOuterPermitA,
      request: { ...reqR10A, permitId: 'corrupt-perm', requestId: 'corrupt-req' },
      expectedCapability: 'epistemic.search',
    })
    expect(flipConsumeRes).toEqual({ ok: false, reason: 'permit_field_tampered' })
    expect(flipPermitIdReads).toBe(1)
    expect(p106R10Sup.sandbox.getActiveConcurrencyCount()).toBe(2)

    let flipAbandonReads = 0
    const flippingAbandonPermitA = { ...permR10A }
    Object.defineProperty(flippingAbandonPermitA, 'permitId', {
      enumerable: true,
      get() {
        flipAbandonReads += 1
        return flipAbandonReads === 1 ? `${permR10A.permitId} ` : permR10A.permitId
      },
    })
    expect(
      p106R10Sup.permitGate.abandonUnconsumedPermit({
        permit: flippingAbandonPermitA,
        requestPermitId: 'corrupt-perm',
        requestId: 'corrupt-req',
        fromToolPayload: true,
        reason: 'stateful_flip_attack',
      }),
    ).toBe(false)
    expect(flipAbandonReads).toBe(1)
    expect(p106R10Sup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (b) Untrimmed whitespace on `releaseAbortedOutboundPermit` and programmatic `abandonUnconsumedPermit` MUST fail closed:
    expect(
      p106R10Sup.permitGate.releaseAbortedOutboundPermit({
        permitId: `${permR10A.permitId} `,
        requestId: reqR10A.requestId,
        reason: 'padded_permit_id',
      }),
    ).toBe(false)
    expect(
      p106R10Sup.permitGate.releaseAbortedOutboundPermit({
        permitId: permR10A.permitId,
        requestId: ` ${reqR10A.requestId}`,
        reason: 'padded_request_id',
      }),
    ).toBe(false)
    expect(
      p106R10Sup.permitGate.abandonUnconsumedPermit({
        permitId: `${permR10A.permitId} `,
        requestId: reqR10A.requestId,
        reason: 'padded_direct_abandon',
      }),
    ).toBe(false)
    expect(p106R10Sup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (c) Throwing `groundedTerms` getter on Read #1 for Slot B -> caught cleanly, revokes ONLY verified owner B, leaves A intact!
    let throwingTermsReads = 0
    const reqBThrowingTerms = { ...reqR10B }
    Object.defineProperty(reqBThrowingTerms, 'groundedTerms', {
      enumerable: true,
      get() {
        throwingTermsReads += 1
        throw new Error('Synthetic groundedTerms getter explosion')
      },
    })
    const threwTermsRes = p106R10Sup.permitGate.consumeOutboundPermit({
      permit: permR10B,
      request: reqBThrowingTerms,
      expectedCapability: 'epistemic.search',
    })
    expect(threwTermsRes).toEqual({ ok: false, reason: 'permit_query_digest_mismatch' })
    expect(throwingTermsReads).toBe(1)
    expect(p106R10Sup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // (d) `request.permitId`, `request.requestId`, and `groundedTerms` getters armed to throw on Read #2 for Slot A ->
    //     `consumeOutboundPermit` reads each EXACTLY ONCE (`=== 1`) and succeeds!
    let reqAPermIdReads = 0
    let reqAReqIdReads = 0
    let reqATermsReads = 0
    const reqASingleReadTrap = { ...reqR10A }
    Object.defineProperty(reqASingleReadTrap, 'permitId', {
      enumerable: true,
      get() {
        reqAPermIdReads += 1
        if (reqAPermIdReads > 1)
          throw new Error('Second read of request.permitId is forbidden!')
        return reqR10A.permitId
      },
    })
    Object.defineProperty(reqASingleReadTrap, 'requestId', {
      enumerable: true,
      get() {
        reqAReqIdReads += 1
        if (reqAReqIdReads > 1)
          throw new Error('Second read of request.requestId is forbidden!')
        return reqR10A.requestId
      },
    })
    Object.defineProperty(reqASingleReadTrap, 'groundedTerms', {
      enumerable: true,
      get() {
        reqATermsReads += 1
        if (reqATermsReads > 1)
          throw new Error('Second read of request.groundedTerms is forbidden!')
        return reqR10A.groundedTerms
      },
    })
    const cleanSingleReadConsumeA = p106R10Sup.permitGate.consumeOutboundPermit({
      permit: permR10A,
      request: reqASingleReadTrap,
      expectedCapability: 'epistemic.search',
    })
    expect(cleanSingleReadConsumeA.ok).toBe(true)
    expect(reqAPermIdReads).toBe(1)
    expect(reqAReqIdReads).toBe(1)
    expect(reqATermsReads).toBe(1)

    // =========================================================================
    // 4. P1-02 (R9 L75-92): Single-Read `createTrustedObservedEvidenceFromSurface` & Two-Stage `buildGroundedQuery`
    // =========================================================================
    let surfElementsReads = 0
    let surfTitleReads = 0
    let surfLayerV2Reads = 0
    let surfAllowedKeysReads = 0
    let surfObstacleTagReads = 0

    const surfaceObsWithGetters = {
      observationId: 'raw-surf-r10',
      surfaceHash: 'hash-surf-r10',
      viewport: { width: 1280, height: 720 },
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'DoorMechanismB requires EmblemKey' }],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: ['obs:surf-r10'],
    } as Parameters<typeof createTrustedObservedEvidenceFromSurface>[0]
    Object.defineProperty(surfaceObsWithGetters, 'title', {
      enumerable: true,
      get() {
        surfTitleReads += 1
        return surfTitleReads === 1 ? 'GameAlpha' : 'MutatedTitle'
      },
    })
    Object.defineProperty(surfaceObsWithGetters, 'layerV2', {
      enumerable: true,
      get() {
        surfLayerV2Reads += 1
        return surfLayerV2Reads === 1 ? { narrativeDelta: 'NpcElder speaks' } : { narrativeDelta: 'MutatedDelta' }
      },
    })
    Object.defineProperty(surfaceObsWithGetters, 'elements', {
      enumerable: true,
      get() {
        surfElementsReads += 1
        return [
          {
            ref: 'e1',
            source: 'dom' as const,
            role: 'button',
            tag: 'button',
            name: surfElementsReads === 1 ? 'ConsoleA' : 'MutatedElement',
            disabled: false,
            bbox: { x: 0, y: 0, width: 60, height: 30 },
          },
        ]
      },
    })

    const surfaceMetaWithGetters = {
      evidenceId: 'obs:surf-r10',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 22,
    } as Parameters<typeof createTrustedObservedEvidenceFromSurface>[1]
    Object.defineProperty(surfaceMetaWithGetters, 'allowedKeys', {
      enumerable: true,
      get() {
        surfAllowedKeysReads += 1
        return surfAllowedKeysReads === 1 ? ['Escape'] : ['Enter']
      },
    })
    Object.defineProperty(surfaceMetaWithGetters, 'obstacleContextTag', {
      enumerable: true,
      get() {
        surfObstacleTagReads += 1
        return surfObstacleTagReads === 1 ? 'goal_two_stage_r10' : 'goal_mutated_r10'
      },
    })

    const snappedSurfaceRec = createTrustedObservedEvidenceFromSurface(surfaceObsWithGetters, surfaceMetaWithGetters)
    expect(surfElementsReads).toBe(1)
    expect(surfTitleReads).toBe(1)
    expect(surfLayerV2Reads).toBe(1)
    expect(surfAllowedKeysReads).toBe(1)
    expect(surfObstacleTagReads).toBe(1)
    expect(snappedSurfaceRec.allowedKeys).toEqual(['Escape'])
    expect(snappedSurfaceRec.obstacleContextTag).toBe('goal_two_stage_r10')
    expect(snappedSurfaceRec.title).toBe('GameAlpha')

    // Two-stage `detectAndAuthorize` -> `buildGroundedQuery` single-read & colliding normalized keys check:
    const { supervisor: twoStageSup } = createEpistemicSupervisorWithAuditor({ initialStep: 22 })
    registerExhaustedProbesOnSandbox({ supervisor: twoStageSup, targetObstacleId: 'goal_two_stage_r10', stepIndex: 22 })
    const tktCollisionDec = twoStageSup.detectAndAuthorize({
      stepIndex: 22,
      policy: r10Policy,
      blockedGoalId: 'goal_two_stage_r10',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
      evidenceRefs: ['obs:surf-r10'],
      observedEvidenceById: { 'obs:surf-r10': snappedSurfaceRec },
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(tktCollisionDec.authorized).toBe(true)

    const collidingTwoStageRes = twoStageSup.buildGroundedQuery({
      requestId: 'req-two-stage-collide',
      authorizationTicketId: tktCollisionDec.authorizationTicketId!,
      observedEvidenceById: {
        'obs:surf-r10': snappedSurfaceRec,
        ' obs:surf-r10 ': { ...snappedSurfaceRec, visibleTexts: ['Tampered duplicate'] },
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:surf-r10'], confidence: 0.9 }],
    })
    expect(collidingTwoStageRes.ok).toBe(false)
    expect(collidingTwoStageRes.failureReason).toBe('authorized_snapshot_tampered')
    expect(twoStageSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // Valid two-stage `buildGroundedQuery` reads `callerRec.evidenceId` and `callerRec.allowedKeys` AT MOST ONCE (`=== 1`)!
    registerExhaustedProbesOnSandbox({ supervisor: twoStageSup, targetObstacleId: 'goal_two_stage_single', stepIndex: 23 })
    const baseTwoStageObs = makeEvidenceMap([
      { evidenceId: 'obs:two-single-23', stepIndex: 23, obstacleContextTag: 'goal_two_stage_single', allowedKeys: ['Enter'] },
    ])['obs:two-single-23']!
    const tktSingleDec = twoStageSup.detectAndAuthorize({
      stepIndex: 23,
      policy: r10Policy,
      blockedGoalId: 'goal_two_stage_single',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
      evidenceRefs: ['obs:two-single-23'],
      observedEvidenceById: { 'obs:two-single-23': baseTwoStageObs },
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(tktSingleDec.authorized).toBe(true)

    let callerEvidenceIdReads = 0
    let callerAllowedKeysReads = 0
    const callerRecWithTrapGetters = { ...baseTwoStageObs }
    Object.defineProperty(callerRecWithTrapGetters, 'evidenceId', {
      enumerable: true,
      get() {
        callerEvidenceIdReads += 1
        return callerEvidenceIdReads === 1 ? 'obs:two-single-23' : 'obs:tampered'
      },
    })
    Object.defineProperty(callerRecWithTrapGetters, 'allowedKeys', {
      enumerable: true,
      get() {
        callerAllowedKeysReads += 1
        return callerAllowedKeysReads === 1 ? ['Enter'] : ['Escape']
      },
    })
    const validTwoStageBuilt = twoStageSup.buildGroundedQuery({
      requestId: 'req-two-stage-single-read-ok',
      authorizationTicketId: tktSingleDec.authorizationTicketId!,
      observedEvidenceById: { 'obs:two-single-23': callerRecWithTrapGetters },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:two-single-23'], confidence: 0.9 }],
    })
    expect(validTwoStageBuilt.ok).toBe(true)
    expect(callerEvidenceIdReads).toBe(1)
    expect(callerAllowedKeysReads).toBe(1)

    // =========================================================================
    // 5. P1-Mentor Privacy (R9 L204-230): Quoted Keys With Internal Spaces & Escapes
    // =========================================================================
    for (const spacedQuotedSecret of [
      'cfg={"service API Key":"plainserviceval"}',
      '{"provider Private Key":"plainproviderval"}',
      '{"client\\u0020secret":"plainclientval"}',
      'meta={\'oauth refresh token\':\'plainrefreshval\'}',
    ]) {
      const violation = inspectEpistemicRequestEgressPrivacy({
        ...reqR10A,
        knownConstraints: [spacedQuotedSecret],
      })
      expect(violation?.kind).toBe('credential_or_email_pii')
    }
    expect(
      inspectEpistemicRequestEgressPrivacy({
        ...reqR10A,
        knownConstraints: ['cfg={"scene Key":"town","door Key":"brass","room key count":2}'],
      }),
    ).toBeUndefined()

    // =========================================================================
    // 6. P2-A (R9 L231-251): Mid-Operation Fault-Injection Atomicity Across All 4 Composite Operations
    // =========================================================================
    let shouldLeakGuardThrow = false
    let shouldProofHookThrow = false
    let seenFrozenCandidateProof = false
    let mailboxClockReads = 0
    let failOnSecondMailboxClockRead = false

    const { supervisor: faultSup } = createEpistemicSupervisorWithAuditor({
      initialStep: 30,
      hostLeakGuard: {
        findMatchedForbiddenToken: () => {
          if (shouldLeakGuardThrow)
            throw new Error('Synthetic query-stage hostLeakGuard failure')
          return undefined
        },
      },
      proofValidationHook: (candidateProof) => {
        seenFrozenCandidateProof = Object.isFrozen(candidateProof)
        if (shouldProofHookThrow)
          throw new Error('Synthetic proofValidationHook failure')
        return true
      },
      clockMs: () => {
        mailboxClockReads += 1
        if (failOnSecondMailboxClockRead && mailboxClockReads >= 2)
          throw new Error('Second clockMs() read inside consumeMailboxAndAdmitQuarantined is forbidden!')
        return 9_000_000
      },
    })

    // Seed 1 live permit at step 30 (`expiresAtStep: 36`):
    registerExhaustedProbesOnSandbox({ supervisor: faultSup, targetObstacleId: 'goal_fault_live', stepIndex: 30 })
    const faultLiveAff: RegisteredObstacleAffordance = {
      affordanceId: 'aff_fault_live',
      blockedGoalId: 'goal_fault_live',
      probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
      preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
      expectedObservableSignal: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' } },
      ],
      falsificationSignals: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } },
      ],
    }
    const faultLive1 = faultSup.authorizeAndIssuePermit({
      requestId: 'req-fault-live-1',
      escalation: {
        stepIndex: 30,
        policy: r10Policy,
        blockedGoalId: 'goal_fault_live',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:fault-30'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:fault-30', stepIndex: 30, obstacleContextTag: 'goal_fault_live' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        registeredAffordances: [faultLiveAff],
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:fault-30'], confidence: 0.95 }],
    })
    expect(faultLive1.escalationDecision.authorizationTicketId).toBe('auth-tkt-1-tl-primary-e1')
    const baseReqsUsed = faultSup.sandbox.getCampaignRequestsUsed()
    const baseCostMicros = faultSup.sandbox.getCampaignCostMicros()

    // (1) `authorizeAndIssuePermit` throwing AND rejecting during query building at future step 50 -> ZERO budget, ticket, history, or clock commit!
    registerExhaustedProbesOnSandbox({ supervisor: faultSup, targetObstacleId: 'goal_fault_query', stepIndex: 30 })
    shouldLeakGuardThrow = true
    expect(() =>
      faultSup.authorizeAndIssuePermit({
        requestId: 'req-fault-query-throw',
        escalation: {
          stepIndex: 50,
          policy: r10Policy,
          blockedGoalId: 'goal_fault_query',
          isGoalBlocked: true,
          category: 'unknown_mechanic',
          unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
          evidenceRefs: ['obs:fq-50'],
          observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:fq-50', stepIndex: 30, obstacleContextTag: 'goal_fault_query' }]),
          distinctLocalProbes: 2,
          contradictedPredictions: 2,
          localAffordableActionsExhausted: true,
        },
        candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:fq-50'], confidence: 0.95 }],
      }),
    ).toThrow(/Synthetic query-stage hostLeakGuard failure/)
    shouldLeakGuardThrow = false

    expect(faultSup.sandbox.getWorldlineStep()).toBe(30)
    expect(faultSup.sandbox.getCampaignStep()).toBe(30)
    expect(faultSup.sandbox.getCampaignRequestsUsed()).toBe(baseReqsUsed)
    expect(faultSup.sandbox.getCampaignCostMicros()).toBe(baseCostMicros)
    expect(faultSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    const rejectedPrivacyAt50 = faultSup.authorizeAndIssuePermit({
      requestId: 'req-fault-query-privacy',
      escalation: {
        stepIndex: 50,
        policy: r10Policy,
        blockedGoalId: 'goal_fault_query',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:fq-50'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:fq-50', stepIndex: 30, obstacleContextTag: 'goal_fault_query' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:fq-50'], confidence: 0.95 }],
      knownConstraints: ['cfg={"service API Key":"plainserviceval"}'],
    })
    expect(rejectedPrivacyAt50.escalationDecision.authorized).toBe(false)
    expect(rejectedPrivacyAt50.queryResult?.failureReason).toBe('egress_privacy_violation')
    expect(faultSup.sandbox.getWorldlineStep()).toBe(30)
    expect(faultSup.sandbox.getCampaignRequestsUsed()).toBe(baseReqsUsed)
    expect(faultSup.sandbox.getCampaignCostMicros()).toBe(baseCostMicros)

    // (4) `consumeMailboxAndAdmitQuarantined`: single `clockMs()` read + atomic batch rollback if 2nd draft throws!
    const consumedFault1 = faultSup.permitGate.consumeOutboundPermit({
      permit: faultLive1.queryResult!.permit,
      request: faultLive1.queryResult!.request!,
      expectedCapability: 'epistemic.search',
    })
    if (!consumedFault1.ok)
      throw new Error('Expected consumedFault1.ok')

    const validDraft1: ExternalHypothesisCandidateDraft = {
      claim: 'Click ConsoleA to unseal DoorMechanismB',
      proposedProbe: 'Click ConsoleA',
      probeContract: faultLiveAff.probeContract,
      preconditions: faultLiveAff.preconditions,
      expectedObservableSignal: faultLiveAff.expectedObservableSignal,
      falsificationSignals: faultLiveAff.falsificationSignals,
    }
    const throwingDraft2 = { ...validDraft1 }
    Object.defineProperty(throwingDraft2, 'claim', {
      enumerable: true,
      get() {
        throw new Error('Synthetic 2nd draft getter failure before mailbox commit')
      },
    })

    expect(() =>
      faultSup.quarantine.ingestExternalEvidenceWithSettlement({
        request: consumedFault1.canonicalRequest,
        executionToken: consumedFault1.executionToken,
        rawDocuments: [{ sourceId: 'doc-fault', bodyText: 'Click ConsoleA to unseal DoorMechanismB.' }],
        candidateDrafts: [validDraft1, throwingDraft2],
      }),
    ).toThrow(/Synthetic 2nd draft getter failure/)
    // Zero partial commit: Draft #1 was NOT admitted, `hypothesisSeq` stayed 0, and in-flight slot stayed open for retry!
    expect(faultSup.sandbox.listWorldlineHypotheses()).toHaveLength(0)
    expect(faultSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    failOnSecondMailboxClockRead = true
    mailboxClockReads = 0
    const cleanMailboxSettle = faultSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: consumedFault1.canonicalRequest,
      executionToken: consumedFault1.executionToken,
      rawDocuments: [{ sourceId: 'doc-fault', bodyText: 'Click ConsoleA to unseal DoorMechanismB.' }],
      candidateDrafts: [validDraft1],
    })
    failOnSecondMailboxClockRead = false
    expect(mailboxClockReads).toBe(1)
    expect(cleanMailboxSettle.receipt.hypothesisIds).toEqual(['hyp-1-tl-primary-e1'])
    expect(faultSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // (3) `recordTrustedProbeOutcomeAndDispatch` throwing during final `deepFreeze` at future step 45 -> ZERO partial commit!
    faultSup.sandbox.recordTrustedObservation({
      observationId: 'obs-fault-b31',
      stepIndex: 31,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-fault-b31', hash: 'hfb31', elementNames: ['ConsoleA'], texts: ['Sealed'] }),
      evidenceRefs: ['ev:fault-b31'],
    })
    faultSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-fault-31',
      stepIndex: 31,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-fault-b31',
    })
    const throwingNestedArgs = { nested: {} as Record<string, string> }
    Object.defineProperty(throwingNestedArgs.nested, 'trap', {
      enumerable: true,
      get() {
        throw new Error('Synthetic nested return-freeze failure')
      },
    })
    expect(() =>
      faultSup.sandbox.recordTrustedProbeOutcomeAndDispatch({
        afterObservation: {
          observationId: 'obs-fault-a31',
          stepIndex: 31,
          timelineEpoch: 1,
          observation: makeMockObservation({ id: 'obs-fault-a31', hash: 'hfa31', elementNames: ['ConsoleA'], texts: ['Aborted'] }),
          evidenceRefs: ['ev:fault-a31'],
        },
        dispatch: {
          receiptId: 'tx-fault-31',
          stepIndex: 45,
          timelineId: 'tl-primary',
          timelineEpoch: 1,
          actionOp: 'click',
          targetLabel: 'ConsoleA',
          normalizedArgs: throwingNestedArgs as unknown as Record<string, string | number | boolean>,
          dispatched: true,
          beforeObservationId: 'obs-fault-b31',
        },
      }),
    ).toThrow(/Synthetic nested return-freeze failure/)
    expect(faultSup.sandbox.getWorldlineStep()).toBe(31)

    // Complete `tx-fault-31` cleanly with `'obs-fault-a31'` (proving `'obs-fault-a31'` was NOT partially committed!):
    faultSup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-fault-a31',
        stepIndex: 31,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'obs-fault-a31', hash: 'hfa31-clean', elementNames: ['ConsoleA'], texts: ['DoorMechanismB unsealed'] }),
        evidenceRefs: ['ev:fault-a31'],
      },
      dispatch: {
        receiptId: 'tx-fault-31',
        stepIndex: 31,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-fault-b31',
      },
    })
    faultSup.sandbox.recordTrustedMilestone({
      milestoneId: 'ms-fault-31',
      stepIndex: 31,
      timelineEpoch: 1,
      blockedGoalId: 'goal_fault_live',
      impasseFingerprint: faultSup.sandbox.getHypothesis('hyp-1-tl-primary-e1')!.impasseFingerprint,
      predicate: { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' },
    })

    // (2) `evaluateHypothesisStep` throwing inside `proofValidationHook` at step 34 -> candidate proof WAS frozen,
    //     AND clock stayed 31, receipt `'tx-fault-31'` was NOT consumed, `probesUsed` stayed 0, status stayed `'quarantined'`!
    shouldProofHookThrow = true
    seenFrozenCandidateProof = false
    expect(() =>
      faultSup.sandbox.evaluateHypothesisStep({
        hypothesisId: 'hyp-1-tl-primary-e1',
        currentStep: 34,
        timelineEpoch: 1,
        dispatchReceiptId: 'tx-fault-31',
        blockedObstacleResolved: true,
        resolvedGoalIds: ['goal_fault_live'],
        resolvedImpasseFingerprints: [faultSup.sandbox.getHypothesis('hyp-1-tl-primary-e1')!.impasseFingerprint],
        verifiedMilestoneId: 'ms-fault-31',
      }),
    ).toThrow(/Synthetic proofValidationHook failure/)
    shouldProofHookThrow = false

    expect(seenFrozenCandidateProof).toBe(true)
    expect(faultSup.sandbox.getWorldlineStep()).toBe(31)
    expect(faultSup.sandbox.getHypothesis('hyp-1-tl-primary-e1')?.status).toBe('quarantined')
    expect(faultSup.sandbox.listVerificationProofs()).toHaveLength(0)

    // Retrying with the EXACT SAME `dispatchReceiptId: 'tx-fault-31'` succeeds cleanly and mints `proof-1`!
    const retryAfterHookThrow = faultSup.sandbox.evaluateHypothesisStep({
      hypothesisId: 'hyp-1-tl-primary-e1',
      currentStep: 32,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-fault-31',
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_fault_live'],
      resolvedImpasseFingerprints: [faultSup.sandbox.getHypothesis('hyp-1-tl-primary-e1')!.impasseFingerprint],
      verifiedMilestoneId: 'ms-fault-31',
    })
    expect(retryAfterHookThrow.attributionAccepted).toBe(true)
    expect(retryAfterHookThrow.proof?.proofId).toBe('proof-1-tl-primary-e1')
    expect(faultSup.sandbox.getWorldlineStep()).toBe(32)
  })

  it('m13-3-r11 closures: enforces synchronous re-entrancy lock on permit consumption & issuance (P0-01), authoritative pending baseline against beforeObservationId getter swap (P0-02), ambiguous baseline rejection (P1-07), outer permit/release single-read isolation (P1-06), non-enumerable/prototype observation & single-read query options (P1-02), single-pass escaped credential keys (P1-Mentor), and full pre-commit atomicity (P2-A)', () => {
    const r11Policy: EpistemicPolicy = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 2,
      maxRequestsPerCampaign: 24,
      escalationCooldownSteps: 1,
      permitTtlSteps: 6,
      allowVisualEvidence: true,
      persistVerifiedKnowledge: true,
    })

    // =========================================================================
    // 1. P0-01 (R10 L34-56): Synchronous Re-Entrancy Lock + Pre-Check Input Capture + Pre-Commit State Re-Verification
    // =========================================================================
    // (a) `consumeOutboundPermit` stateful `currentStep` getter attempting synchronous re-entrant consumption:
    const { supervisor: reentStepSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    registerExhaustedProbesOnSandbox({ supervisor: reentStepSup, targetObstacleId: 'goal_r11_reent_step', stepIndex: 10 })
    const issuedReentStep = reentStepSup.authorizeAndIssuePermit({
      requestId: 'req-r11-reent-step',
      escalation: {
        stepIndex: 10,
        policy: r11Policy,
        blockedGoalId: 'goal_r11_reent_step',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r11-rs-10'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r11-rs-10', stepIndex: 10, obstacleContextTag: 'goal_r11_reent_step' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r11-rs-10'], confidence: 0.95 }],
    })
    const permitReentStep = issuedReentStep.queryResult!.permit!
    const reqReentStep = issuedReentStep.queryResult!.request!

    let currentStepGetterReads = 0
    let innerStepConsumeSuccesses = 0
    let innerStepReentrancyErrors = 0
    const outerStepConsume = reentStepSup.permitGate.consumeOutboundPermit({
      permit: permitReentStep,
      request: reqReentStep,
      expectedCapability: 'epistemic.search',
      get currentStep() {
        currentStepGetterReads += 1
        const innerRes = reentStepSup.permitGate.consumeOutboundPermit({
          permit: permitReentStep,
          request: reqReentStep,
          expectedCapability: 'epistemic.search',
          currentStep: 10,
        })
        if (innerRes.ok)
          innerStepConsumeSuccesses += 1
        else if (innerRes.reason === 'permit_already_consumed_or_revoked')
          innerStepReentrancyErrors += 1
        return 10
      },
    })
    expect(currentStepGetterReads).toBe(1)
    expect(innerStepConsumeSuccesses).toBe(0)
    expect(innerStepReentrancyErrors).toBe(1)
    expect(outerStepConsume.ok).toBe(true)
    if (!outerStepConsume.ok)
      throw new Error('Expected outerStepConsume.ok')

    // Subsequent replay fails closed, and outer `executionToken` was NEVER overwritten:
    expect(
      reentStepSup.permitGate.consumeOutboundPermit({
        permit: permitReentStep,
        request: reqReentStep,
        expectedCapability: 'epistemic.search',
        currentStep: 10,
      }),
    ).toEqual({ ok: false, reason: 'permit_already_consumed_or_revoked' })
    const settledOuterStepToken = reentStepSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: outerStepConsume.canonicalRequest,
      executionToken: outerStepConsume.executionToken,
      candidateDrafts: [],
    })
    expect(settledOuterStepToken.settlement).toEqual({ permitTerminated: true, slotReleased: true })
    expect(reentStepSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // (b) `consumeOutboundPermit` & `authorizeAndIssuePermit` synchronous re-entrancy via `hostLeakGuard`:
    let activeHookMode: 'none' | 'reenter_consume' | 'reenter_issue' = 'none'
    let hookInnerConsumeSuccesses = 0
    let hookInnerIssueSuccesses = 0
    let hookReentrancyRejections = 0
    let targetPermitForHookConsume: typeof permitReentStep | undefined
    let targetReqForHookConsume: typeof reqReentStep | undefined

    const { supervisor: reentHookSup } = createEpistemicSupervisorWithAuditor({
      initialStep: 10,
      hostLeakGuard: {
        findMatchedForbiddenToken: () => {
          if (activeHookMode === 'reenter_consume' && targetPermitForHookConsume && targetReqForHookConsume) {
            // Switch mode off before re-entering so infinite recursion cannot mask a missing lock!
            activeHookMode = 'none'
            const innerConsume = reentHookSup.permitGate.consumeOutboundPermit({
              permit: targetPermitForHookConsume,
              request: targetReqForHookConsume,
              expectedCapability: 'epistemic.search',
              currentStep: 10,
            })
            if (innerConsume.ok)
              hookInnerConsumeSuccesses += 1
            else if (innerConsume.reason === 'permit_already_consumed_or_revoked')
              hookReentrancyRejections += 1
          }
          else if (activeHookMode === 'reenter_issue') {
            activeHookMode = 'none'
            try {
              const innerIssued = reentHookSup.authorizeAndIssuePermit({
                requestId: 'req-r11-inner-reent-issue',
                escalation: {
                  stepIndex: 10,
                  policy: r11Policy,
                  blockedGoalId: 'goal_r11_reent_issue_2',
                  isGoalBlocked: true,
                  category: 'unknown_mechanic',
                  unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
                  evidenceRefs: ['obs:r11-ri-2'],
                  observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r11-ri-2', stepIndex: 10, obstacleContextTag: 'goal_r11_reent_issue_2' }]),
                  distinctLocalProbes: 2,
                  contradictedPredictions: 2,
                  localAffordableActionsExhausted: true,
                },
                candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r11-ri-2'], confidence: 0.95 }],
              })
              if (innerIssued.escalationDecision.authorized)
                hookInnerIssueSuccesses += 1
            }
            catch (err) {
              if (err instanceof Error && /Synchronous re-entrant/i.test(err.message))
                hookReentrancyRejections += 1
            }
          }
          return undefined
        },
      },
    })

    registerExhaustedProbesOnSandbox({ supervisor: reentHookSup, targetObstacleId: 'goal_r11_reent_issue_1', stepIndex: 10 })
    registerExhaustedProbesOnSandbox({ supervisor: reentHookSup, targetObstacleId: 'goal_r11_reent_issue_2', stepIndex: 10 })

    activeHookMode = 'reenter_issue'
    const outerIssued1 = reentHookSup.authorizeAndIssuePermit({
      requestId: 'req-r11-outer-issue-1',
      escalation: {
        stepIndex: 10,
        policy: r11Policy,
        blockedGoalId: 'goal_r11_reent_issue_1',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r11-ri-1'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r11-ri-1', stepIndex: 10, obstacleContextTag: 'goal_r11_reent_issue_1' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r11-ri-1'], confidence: 0.95 }],
    })
    expect(hookInnerIssueSuccesses).toBe(0)
    expect(hookReentrancyRejections).toBe(1)
    expect(outerIssued1.escalationDecision.authorized).toBe(true)
    expect(outerIssued1.escalationDecision.authorizationTicketId).toBe('auth-tkt-1-tl-primary-e1')
    expect(outerIssued1.queryResult?.permit?.permitId).toBe('perm-1-tl-primary-e1')
    expect(reentHookSup.sandbox.getCampaignRequestsUsed()).toBe(1)
    expect(reentHookSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // Subsequent clean issuance gets distinct non-colliding `auth-tkt-2` / `perm-2`:
    const cleanIssued2 = reentHookSup.authorizeAndIssuePermit({
      requestId: 'req-r11-clean-issue-2',
      escalation: {
        stepIndex: 10,
        policy: r11Policy,
        blockedGoalId: 'goal_r11_reent_issue_2',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r11-ri-2'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r11-ri-2', stepIndex: 10, obstacleContextTag: 'goal_r11_reent_issue_2' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r11-ri-2'], confidence: 0.95 }],
    })
    expect(cleanIssued2.escalationDecision.authorizationTicketId).toBe('auth-tkt-2-tl-primary-e1')
    expect(cleanIssued2.queryResult?.permit?.permitId).toBe('perm-2-tl-primary-e1')
    expect(reentHookSup.sandbox.getCampaignRequestsUsed()).toBe(2)

    // Now test re-entrant `consumeOutboundPermit` from inside `hostLeakGuard`:
    targetPermitForHookConsume = outerIssued1.queryResult!.permit!
    targetReqForHookConsume = outerIssued1.queryResult!.request!
    activeHookMode = 'reenter_consume'
    const outerHookConsume = reentHookSup.permitGate.consumeOutboundPermit({
      permit: targetPermitForHookConsume,
      request: targetReqForHookConsume,
      expectedCapability: 'epistemic.search',
      currentStep: 10,
    })
    expect(hookInnerConsumeSuccesses).toBe(0)
    expect(hookReentrancyRejections).toBe(2)
    expect(outerHookConsume.ok).toBe(true)
    if (!outerHookConsume.ok)
      throw new Error('Expected outerHookConsume.ok')
    expect(
      reentHookSup.quarantine.ingestExternalEvidenceWithSettlement({
        request: outerHookConsume.canonicalRequest,
        executionToken: outerHookConsume.executionToken,
        candidateDrafts: [],
      }).settlement,
    ).toEqual({ permitTerminated: true, slotReleased: true })

    // =========================================================================
    // 2. P0-02 (R10 L57-80): Authoritative `pending.beforeObservationId` Against Stateful Getter Swap
    // =========================================================================
    const { supervisor: p002SwapSup } = createEpistemicSupervisorWithAuditor({ initialStep: 12 })
    const hypCapSwap = admitHypothesisViaFullPipeline({
      supervisor: p002SwapSup,
      stepIndex: 12,
      goalId: 'goal_r11_p002_swap',
      requestId: 'req-r11-p002-swap',
      draft: {
        claim: 'Click ConsoleA to unlock DoorMechanismB capability.',
        proposedProbe: 'Click ConsoleA',
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
        expectedObservableSignal: [{ kind: 'capability_unlocked', capabilityKey: 'cap_door_b' }],
        falsificationSignals: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB shattered' } },
        ],
        maximumProbes: 3,
      },
    })

    // `obs-swap-A` ALREADY has `'cap_door_b'`; `obs-swap-B` has `[]`!
    p002SwapSup.sandbox.recordTrustedObservation({
      observationId: 'obs-swap-A',
      stepIndex: 12,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-swap-A', hash: 'hswapa', elementNames: ['ConsoleA'], texts: ['Sealed'] }),
      evidenceRefs: ['ev:swap-A'],
      unlockedCapabilities: ['cap_door_b'],
    })
    p002SwapSup.sandbox.recordTrustedObservation({
      observationId: 'obs-swap-B',
      stepIndex: 12,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-swap-B', hash: 'hswapb', elementNames: ['ConsoleA'], texts: ['Sealed'] }),
      evidenceRefs: ['ev:swap-B'],
      unlockedCapabilities: [],
    })

    // (a) `recordTrustedProbeDispatch` with `beforeObservationId` getter swapping `'obs-swap-A'` -> `'obs-swap-B'`:
    p002SwapSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-p002-swap-regular',
      stepIndex: 12,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-swap-A',
    })
    p002SwapSup.sandbox.recordTrustedObservation({
      observationId: 'obs-swap-after-1',
      stepIndex: 12,
      timelineEpoch: 1,
      originDispatchReceiptId: 'tx-p002-swap-regular',
      observation: makeMockObservation({ id: 'obs-swap-after-1', hash: 'hswapaft1', elementNames: ['ConsoleA'], texts: ['Still sealed'] }),
      evidenceRefs: ['ev:swap-after-1'],
      unlockedCapabilities: ['cap_door_b'],
    })
    let regularBeforeGetterReads = 0
    const frozenRegularDispatch = p002SwapSup.sandbox.recordTrustedProbeDispatch({
      receiptId: 'tx-p002-swap-regular',
      stepIndex: 12,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      actionOp: 'click',
      targetLabel: 'ConsoleA',
      dispatched: true,
      get beforeObservationId() {
        regularBeforeGetterReads += 1
        return regularBeforeGetterReads === 1 ? 'obs-swap-A' : 'obs-swap-B'
      },
      afterObservationId: 'obs-swap-after-1',
    })
    expect(regularBeforeGetterReads).toBe(1)
    expect(frozenRegularDispatch.beforeObservationId).toBe('obs-swap-A')

    const evalRegularSwap = p002SwapSup.sandbox.evaluateHypothesisStep({
      hypothesisId: hypCapSwap.hypothesisId,
      currentStep: 12,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-p002-swap-regular',
      blockedObstacleResolved: false,
    })
    // Relative to `obs-swap-A`, `'cap_door_b'` was NOT newly unlocked -> MUST NOT enter `'supported'`!
    expect(evalRegularSwap.nextStatus).toBe('testing')
    expect(evalRegularSwap.matchedExpectedSignals).toEqual([])

    // (b) `recordTrustedProbeOutcomeAndDispatch` with `beforeObservationId` AND `stepIndex` stateful getters:
    p002SwapSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-p002-swap-composite',
      stepIndex: 12,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-swap-A',
    })
    let compositeBeforeGetterReads = 0
    let compositeStepGetterReads = 0
    const frozenCompositeSwap = p002SwapSup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-swap-after-2',
        stepIndex: 13,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'obs-swap-after-2', hash: 'hswapaft2', elementNames: ['ConsoleA'], texts: ['Still sealed'] }),
        evidenceRefs: ['ev:swap-after-2'],
        unlockedCapabilities: ['cap_door_b'],
      },
      dispatch: {
        receiptId: 'tx-p002-swap-composite',
        get stepIndex() {
          compositeStepGetterReads += 1
          if (compositeStepGetterReads > 1)
            throw new Error('Second dispatch.stepIndex read forbidden!')
          return 13
        },
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        get beforeObservationId() {
          compositeBeforeGetterReads += 1
          return compositeBeforeGetterReads === 1 ? 'obs-swap-A' : 'obs-swap-B'
        },
      },
    })
    expect(compositeBeforeGetterReads).toBe(1)
    expect(compositeStepGetterReads).toBe(1)
    expect(frozenCompositeSwap.dispatch.beforeObservationId).toBe('obs-swap-A')
    expect(frozenCompositeSwap.dispatch.stepIndex).toBe(13)
    expect(p002SwapSup.sandbox.getWorldlineStep()).toBe(13)

    const evalCompositeSwap = p002SwapSup.sandbox.evaluateHypothesisStep({
      hypothesisId: hypCapSwap.hypothesisId,
      currentStep: 13,
      timelineEpoch: 1,
      dispatchReceiptId: 'tx-p002-swap-composite',
      blockedObstacleResolved: false,
    })
    expect(evalCompositeSwap.nextStatus).toBe('testing')
    expect(evalCompositeSwap.matchedExpectedSignals).toEqual([])
    expect(p002SwapSup.sandbox.listVerificationProofs()).toHaveLength(0)

    // =========================================================================
    // 3. P1-07 (R10 L95-111): Ambiguous Observations Rejected as `beforeObservationId` (Single & Multi Pending)
    // =========================================================================
    const { supervisor: ambBaseSup } = createEpistemicSupervisorWithAuditor({ initialStep: 15 })
    const hypAmbBase = admitHypothesisViaFullPipeline({
      supervisor: ambBaseSup,
      stepIndex: 15,
      goalId: 'goal_r11_amb_baseline',
      requestId: 'req-r11-amb-baseline',
      draft: {
        claim: 'Click ConsoleA to unseal DoorMechanismB.',
        proposedProbe: 'Click ConsoleA',
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
        expectedObservableSignal: [{ kind: 'capability_unlocked', capabilityKey: 'cap_door_b' }],
        falsificationSignals: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB shattered' } },
        ],
        maximumProbes: 3,
      },
    })
    ambBaseSup.sandbox.recordTrustedObservation({
      observationId: 'obs-r11-clean-root',
      stepIndex: 15,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-r11-clean-root', hash: 'hr11cr', elementNames: ['ConsoleA'], texts: ['Sealed'] }),
      evidenceRefs: ['ev:r11-clean-root'],
      unlockedCapabilities: [],
    })

    // (a) Single pending dispatch open -> record unattributed `obs-r11-amb-single-base` -> settle pending -> rejected as `beforeObservationId`!
    ambBaseSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r11-pend-single',
      stepIndex: 15,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r11-clean-root',
    })
    ambBaseSup.sandbox.recordTrustedObservation({
      observationId: 'obs-r11-amb-single-base',
      stepIndex: 15,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-r11-amb-single-base', hash: 'hr11asb', elementNames: ['ConsoleA'], texts: ['Sealed'] }),
      evidenceRefs: ['ev:r11-amb-single-base'],
      unlockedCapabilities: [],
    })
    ambBaseSup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-r11-pend-single-done',
        stepIndex: 15,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'obs-r11-pend-single-done', hash: 'hr11psd', elementNames: ['ConsoleA'], texts: ['Sealed'] }),
        evidenceRefs: ['ev:r11-pend-single-done'],
        unlockedCapabilities: [],
      },
      dispatch: {
        receiptId: 'tx-r11-pend-single',
        stepIndex: 15,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-r11-clean-root',
      },
    })
    expect(() =>
      ambBaseSup.sandbox.beginTrustedProbeDispatch({
        receiptId: 'tx-r11-from-amb-single',
        stepIndex: 16,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        beforeObservationId: 'obs-r11-amb-single-base',
      }),
    ).toThrow(/Cannot use unattributed or ambiguous observation/)

    // (b) Multi pending dispatches open -> record unattributed `obs-r11-amb-multi-base` -> settle both -> rejected as `beforeObservationId`!
    ambBaseSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r11-pend-m1',
      stepIndex: 16,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r11-pend-single-done',
    })
    ambBaseSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r11-pend-m2',
      stepIndex: 16,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r11-pend-single-done',
    })
    ambBaseSup.sandbox.recordTrustedObservation({
      observationId: 'obs-r11-amb-multi-base',
      stepIndex: 16,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-r11-amb-multi-base', hash: 'hr11amb', elementNames: ['ConsoleA'], texts: ['Sealed'] }),
      evidenceRefs: ['ev:r11-amb-multi-base'],
      unlockedCapabilities: [],
    })
    for (const [idx, txId] of (['tx-r11-pend-m1', 'tx-r11-pend-m2'] as const).entries()) {
      ambBaseSup.sandbox.recordTrustedProbeOutcomeAndDispatch({
        afterObservation: {
          observationId: `obs-r11-pend-m-done-${idx}`,
          stepIndex: 16,
          timelineEpoch: 1,
          observation: makeMockObservation({ id: `obs-r11-pend-m-done-${idx}`, hash: `hr11pmd${idx}`, elementNames: ['ConsoleA'], texts: ['Sealed'] }),
          evidenceRefs: [`ev:r11-pend-m-done-${idx}`],
          unlockedCapabilities: [],
        },
        dispatch: {
          receiptId: txId,
          stepIndex: 16,
          timelineId: 'tl-primary',
          timelineEpoch: 1,
          actionOp: 'click',
          targetLabel: 'ConsoleA',
          dispatched: true,
          beforeObservationId: 'obs-r11-pend-single-done',
        },
      })
    }
    expect(() =>
      ambBaseSup.sandbox.beginTrustedProbeDispatch({
        receiptId: 'tx-r11-from-amb-multi',
        stepIndex: 16,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        beforeObservationId: 'obs-r11-amb-multi-base',
      }),
    ).toThrow(/Cannot use unattributed or ambiguous observation/)
    expect(ambBaseSup.sandbox.getHypothesis(hypAmbBase.hypothesisId)?.status).toBe('quarantined')
    expect(ambBaseSup.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(0)

    // =========================================================================
    // 4. P1-06 (R10 L118-131): Single-Read Outer `params.permit`, Independent `permit` vs `request` Capture,
    //    & Single-Read `releaseAbortedOutboundPermit` IDs
    // =========================================================================
    const { supervisor: p106R11Sup } = createEpistemicSupervisorWithAuditor({ initialStep: 20 })
    registerExhaustedProbesOnSandbox({ supervisor: p106R11Sup, targetObstacleId: 'goal_r11_slot_a', stepIndex: 20 })
    registerExhaustedProbesOnSandbox({ supervisor: p106R11Sup, targetObstacleId: 'goal_r11_slot_b', stepIndex: 20 })

    const r11IssuedA = p106R11Sup.authorizeAndIssuePermit({
      requestId: 'req-r11-slot-a',
      escalation: {
        stepIndex: 20,
        policy: r11Policy,
        blockedGoalId: 'goal_r11_slot_a',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r11-sa'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r11-sa', stepIndex: 20, obstacleContextTag: 'goal_r11_slot_a' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r11-sa'], confidence: 0.95 }],
    })
    const r11IssuedB = p106R11Sup.authorizeAndIssuePermit({
      requestId: 'req-r11-slot-b',
      escalation: {
        stepIndex: 20,
        policy: r11Policy,
        blockedGoalId: 'goal_r11_slot_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r11-sb'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r11-sb', stepIndex: 20, obstacleContextTag: 'goal_r11_slot_b' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r11-sb'], confidence: 0.95 }],
    })
    const permitR11A = r11IssuedA.queryResult!.permit!
    const reqR11A = r11IssuedA.queryResult!.request!
    const permitR11B = r11IssuedB.queryResult!.permit!
    const reqR11B = r11IssuedB.queryResult!.request!
    expect(permitR11B.permitId).toBe(reqR11B.permitId)
    expect(p106R11Sup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (a) Outer `params.permit` getter flip (Read #1 padded invalid -> Read #2 valid `permitR11A`): read ONCE, `permitR11A` NOT released!
    let outerPermitGetterReads = 0
    const outerFlipConsume = p106R11Sup.permitGate.consumeOutboundPermit({
      get permit() {
        outerPermitGetterReads += 1
        return outerPermitGetterReads === 1
          ? { ...permitR11A, permitId: `${permitR11A.permitId} ` }
          : permitR11A
      },
      request: { requestId: 'corrupt-req' } as unknown as typeof reqR11A,
      expectedCapability: 'epistemic.search',
    })
    expect(outerPermitGetterReads).toBe(1)
    expect(outerFlipConsume.ok).toBe(false)
    expect(p106R11Sup.sandbox.getActiveConcurrencyCount()).toBe(2)

    // (b) Throwing outer `params.permit` getter while `params.request` carries valid `(permitR11B.permitId, reqR11B.requestId)`:
    //     `permitR11B` IS cleanly released via independent `request` capture, while `permitR11A` stays intact!
    const outerThrowRes = p106R11Sup.permitGate.consumeOutboundPermit({
      get permit(): typeof permitR11B {
        throw new Error('Outer params.permit getter exploded')
      },
      request: reqR11B,
      expectedCapability: 'epistemic.search',
    })
    expect(outerThrowRes.ok).toBe(false)
    expect(p106R11Sup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // (c) `releaseAbortedOutboundPermit` stateful `permitId` & `requestId` getter flips:
    const consumedR11A = p106R11Sup.permitGate.consumeOutboundPermit({
      permit: permitR11A,
      request: reqR11A,
      expectedCapability: 'epistemic.search',
      currentStep: 20,
    })
    if (!consumedR11A.ok)
      throw new Error('Expected consumedR11A.ok')

    let releasePermitIdReads = 0
    let releaseRequestIdReads = 0
    const flippedRelease = p106R11Sup.permitGate.releaseAbortedOutboundPermit({
      get permitId() {
        releasePermitIdReads += 1
        return releasePermitIdReads === 1 ? `${permitR11A.permitId} ` : permitR11A.permitId
      },
      get requestId() {
        releaseRequestIdReads += 1
        return releaseRequestIdReads === 1 ? `${reqR11A.requestId} ` : reqR11A.requestId
      },
      executionToken: consumedR11A.executionToken,
      reason: 'test_getter_flip',
    })
    expect(flippedRelease).toBe(false)
    expect(releasePermitIdReads).toBe(1)
    expect(releaseRequestIdReads).toBe(1)
    expect(p106R11Sup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // Clean exact release succeeds:
    expect(
      p106R11Sup.permitGate.releaseAbortedOutboundPermit({
        permitId: permitR11A.permitId,
        requestId: reqR11A.requestId,
        executionToken: consumedR11A.executionToken,
        reason: 'test_clean_abort',
      }),
    ).toBe(true)
    expect(p106R11Sup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // =========================================================================
    // 5. P1-02 (R10 L140-150): Non-Enumerable Own Colliding Key, Prototype-Inherited Observation Rejection,
    //    & Single-Read Optional Query Wrapper Properties
    // =========================================================================
    const { supervisor: p102R11Sup } = createEpistemicSupervisorWithAuditor({ initialStep: 22 })
    registerExhaustedProbesOnSandbox({ supervisor: p102R11Sup, targetObstacleId: 'goal_r11_p102', stepIndex: 22 })
    const cleanObsRec22 = makeEvidenceMap([{ evidenceId: 'obs:r11-22', stepIndex: 22, obstacleContextTag: 'goal_r11_p102' }])['obs:r11-22']!

    // (a) Non-enumerable own key `' obs:r11-22 '` colliding with `'obs:r11-22'` after NFC + `.trim()`:
    const nonEnumCollidingMap: Record<string, TrustedObservedEvidenceRecord> = {
      'obs:r11-22': cleanObsRec22,
    }
    Object.defineProperty(nonEnumCollidingMap, ' obs:r11-22 ', {
      value: cleanObsRec22,
      enumerable: false,
      configurable: true,
    })
    expect(
      p102R11Sup.detectAndAuthorize({
        stepIndex: 22,
        policy: r11Policy,
        blockedGoalId: 'goal_r11_p102',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r11-22'],
        observedEvidenceById: nonEnumCollidingMap,
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      }),
    ).toMatchObject({ authorized: false, rejectionReason: 'missing_trusted_observations' })

    // (b) Prototype-inherited observation (`Object.create(protoObs)`) MUST NOT be resolved:
    const protoInheritedObsMap = Object.create({
      'obs:r11-22': cleanObsRec22,
    }) as Record<string, TrustedObservedEvidenceRecord>
    expect(
      p102R11Sup.detectAndAuthorize({
        stepIndex: 22,
        policy: r11Policy,
        blockedGoalId: 'goal_r11_p102',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r11-22'],
        observedEvidenceById: protoInheritedObsMap,
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      }),
    ).toMatchObject({ authorized: false, rejectionReason: 'missing_trusted_observations' })

    // (c) Single-read optional query wrapper fields (`failedProbes`, `knownConstraints`, `currentObservationRefs`, `filmstripRefs`)
    //     throwing on Read #2 across `authorizeAndIssuePermit`, two-stage `supervisor.buildGroundedQuery`, and `buildGroundedEpistemicQuery`:
    const makeSingleReadQueryOptions = () => {
      const counts = {
        failedProbes: 0,
        knownConstraints: 0,
        currentObservationRefs: 0,
        filmstripRefs: 0,
      }
      const makeGetter = <T>(key: keyof typeof counts, val: T) => {
        counts[key] += 1
        if (counts[key] > 1)
          throw new Error(`Second read of ${key} is forbidden!`)
        return val
      }
      return {
        counts,
        options: {
          get failedProbes() {
            return makeGetter('failedProbes', [
              {
                actionSummary: 'Clicked ConsoleA once',
                expectedEffect: 'DoorMechanismB unseals',
                observedEffect: 'DoorMechanismB stayed locked',
                evidenceRefs: ['obs:r11-22'],
              },
            ])
          },
          get knownConstraints() {
            return makeGetter('knownConstraints', ['No spare EmblemKey available'])
          },
          get currentObservationRefs() {
            return makeGetter('currentObservationRefs', ['obs:r11-22'])
          },
          get filmstripRefs() {
            return makeGetter('filmstripRefs', ['obs:r11-22'])
          },
        },
      }
    }

    const atomicSingleOpts = makeSingleReadQueryOptions()
    const atomicSingleIssued = p102R11Sup.authorizeAndIssuePermit({
      requestId: 'req-r11-single-opts-atomic',
      escalation: {
        stepIndex: 22,
        policy: r11Policy,
        blockedGoalId: 'goal_r11_p102',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r11-22'],
        authorizedFilmstripRefs: ['obs:r11-22'],
        observedEvidenceById: { 'obs:r11-22': cleanObsRec22 },
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r11-22'], confidence: 0.95 }],
      get failedProbes() {
        return atomicSingleOpts.options.failedProbes
      },
      get knownConstraints() {
        return atomicSingleOpts.options.knownConstraints
      },
      get currentObservationRefs() {
        return atomicSingleOpts.options.currentObservationRefs
      },
      get filmstripRefs() {
        return atomicSingleOpts.options.filmstripRefs
      },
    })
    expect(atomicSingleIssued.queryResult?.ok).toBe(true)
    expect(atomicSingleOpts.counts).toEqual({
      failedProbes: 1,
      knownConstraints: 1,
      currentObservationRefs: 1,
      filmstripRefs: 1,
    })

    registerExhaustedProbesOnSandbox({ supervisor: p102R11Sup, targetObstacleId: 'goal_r11_p102_twostage', stepIndex: 23 })
    const cleanObsRec23 = makeEvidenceMap([{ evidenceId: 'obs:r11-23', stepIndex: 23, obstacleContextTag: 'goal_r11_p102_twostage' }])['obs:r11-23']!
    const twoStageTicket = p102R11Sup.detectAndAuthorize({
      stepIndex: 23,
      policy: r11Policy,
      blockedGoalId: 'goal_r11_p102_twostage',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
      evidenceRefs: ['obs:r11-23'],
      authorizedFilmstripRefs: ['obs:r11-23'],
      observedEvidenceById: { 'obs:r11-23': cleanObsRec23 },
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(twoStageTicket.authorized).toBe(true)

    // Non-enumerable colliding key also fails two-stage `buildGroundedQuery` with `'authorized_snapshot_tampered'`:
    const nonEnum23: Record<string, TrustedObservedEvidenceRecord> = { 'obs:r11-23': cleanObsRec23 }
    Object.defineProperty(nonEnum23, ' obs:r11-23 ', { value: cleanObsRec23, enumerable: false })
    expect(
      p102R11Sup.buildGroundedQuery({
        requestId: 'req-r11-nonenum-23',
        authorizationTicketId: twoStageTicket.authorizationTicketId!,
        observedEvidenceById: nonEnum23,
        candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r11-23'], confidence: 0.95 }],
      }),
    ).toMatchObject({ ok: false, failureReason: 'authorized_snapshot_tampered' })

    registerExhaustedProbesOnSandbox({ supervisor: p102R11Sup, targetObstacleId: 'goal_r11_p102_twostage_ok', stepIndex: 23 })
    const cleanObsRec23Ok = makeEvidenceMap([{ evidenceId: 'obs:r11-23-ok', stepIndex: 23, obstacleContextTag: 'goal_r11_p102_twostage_ok' }])['obs:r11-23-ok']!
    const twoStageTicketClean = p102R11Sup.detectAndAuthorize({
      stepIndex: 23,
      policy: r11Policy,
      blockedGoalId: 'goal_r11_p102_twostage_ok',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
      evidenceRefs: ['obs:r11-23-ok'],
      authorizedFilmstripRefs: ['obs:r11-23-ok'],
      observedEvidenceById: { 'obs:r11-23-ok': cleanObsRec23Ok },
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(twoStageTicketClean.authorized).toBe(true)

    const twoStageCounts = { failedProbes: 0, knownConstraints: 0, currentObservationRefs: 0, filmstripRefs: 0 }
    const twoStageBuilt = p102R11Sup.buildGroundedQuery({
      requestId: 'req-r11-twostage-single-opts',
      authorizationTicketId: twoStageTicketClean.authorizationTicketId!,
      observedEvidenceById: { 'obs:r11-23-ok': cleanObsRec23Ok },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r11-23-ok'], confidence: 0.95 }],
      get failedProbes() {
        twoStageCounts.failedProbes += 1
        if (twoStageCounts.failedProbes > 1)
          throw new Error('Second read of failedProbes')
        return [
          {
            actionSummary: 'Clicked ConsoleA',
            expectedEffect: 'DoorMechanismB opens',
            observedEffect: 'No change',
            evidenceRefs: ['obs:r11-23-ok'],
          },
        ]
      },
      get knownConstraints() {
        twoStageCounts.knownConstraints += 1
        if (twoStageCounts.knownConstraints > 1)
          throw new Error('Second read of knownConstraints')
        return ['DoorMechanismB stays sealed']
      },
      get currentObservationRefs() {
        twoStageCounts.currentObservationRefs += 1
        if (twoStageCounts.currentObservationRefs > 1)
          throw new Error('Second read of currentObservationRefs')
        return ['obs:r11-23-ok']
      },
      get filmstripRefs() {
        twoStageCounts.filmstripRefs += 1
        if (twoStageCounts.filmstripRefs > 1)
          throw new Error('Second read of filmstripRefs')
        return ['obs:r11-23-ok']
      },
    })
    expect(twoStageBuilt.ok).toBe(true)
    expect(twoStageCounts).toEqual({
      failedProbes: 1,
      knownConstraints: 1,
      currentObservationRefs: 1,
      filmstripRefs: 1,
    })

    // =========================================================================
    // 6. P1-Mentor Privacy (R10 L180-203): Single-Pass Quoted LHS Key Escape Decoder
    // =========================================================================
    const baseReqForEscapedKeys = atomicSingleIssued.queryResult!.request!
    for (const escapedSecretConstraint of [
      'cfg={"service\\\\token":"plainserviceval"}',
      'cfg={"provider\\\\api_key":"plainproviderval"}',
      '{"oauth\\\\u0020refresh\\\\token":"plainrefreshval"}',
      '{"api\\u005fkey":"plainapival"}',
      '{"client\\x20secret":"plainclientval"}',
    ]) {
      const violation = inspectEpistemicRequestEgressPrivacy({
        ...baseReqForEscapedKeys,
        knownConstraints: [escapedSecretConstraint],
      })
      expect(violation?.kind).toBe('credential_or_email_pii')
    }
    expect(
      inspectEpistemicRequestEgressPrivacy({
        ...baseReqForEscapedKeys,
        knownConstraints: ['cfg={"scene\\\\Key":"town","door\\\\Key":"brass"}'],
      }),
    ).toBeUndefined()

    // =========================================================================
    // 7. P2-A (R10 L204-224): Confounded `evaluateHypothesisStep` Pre-Commit Atomicity
    //    & True Inside-Mailbox `consumeMailboxAndAdmitQuarantined` Mid-Batch Fault Rollback
    // =========================================================================
    let controllableWallMs = 5_000_000
    const { supervisor: p2aR11Sup, quarantineAuditor: p2aR11Auditor } = createEpistemicSupervisorWithAuditor({
      initialStep: 30,
      clockMs: () => controllableWallMs,
    })

    // (a) `authorizeAndIssuePermit` rejection branch: pre-commit throw at future step 45 leaves clock at 30,
    //     and clean rejection freezes decision outcome BEFORE committing clock:
    expect(() =>
      p2aR11Sup.authorizeAndIssuePermit({
        requestId: 'req-r11-p2a-rej-throw',
        escalation: {
          stepIndex: 45,
          policy: r11Policy,
          blockedGoalId: 'goal_r11_not_blocked',
          isGoalBlocked: false,
          category: 'unknown_mechanic',
          unresolvedQuestion: 'Not blocked',
          evidenceRefs: ['obs:r11-30'],
          observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r11-30', stepIndex: 30, obstacleContextTag: 'goal_r11_not_blocked' }]),
          distinctLocalProbes: 2,
          contradictedPredictions: 2,
          localAffordableActionsExhausted: true,
        },
        candidateTerms: [],
        get knownConstraints(): readonly string[] {
          throw new Error('Synthetic rejection-branch pre-commit getter throw')
        },
      }),
    ).toThrow(/Synthetic rejection-branch pre-commit getter throw/)
    expect(p2aR11Sup.sandbox.getWorldlineStep()).toBe(30)

    const rejectedNotBlocked = p2aR11Sup.authorizeAndIssuePermit({
      requestId: 'req-r11-p2a-rej',
      escalation: {
        stepIndex: 30,
        policy: r11Policy,
        blockedGoalId: 'goal_r11_not_blocked',
        isGoalBlocked: false,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'Not blocked',
        evidenceRefs: ['obs:r11-30'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r11-30', stepIndex: 30, obstacleContextTag: 'goal_r11_not_blocked' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [],
    })
    expect(Object.isFrozen(rejectedNotBlocked)).toBe(true)
    expect(Object.isFrozen(rejectedNotBlocked.escalationDecision)).toBe(true)
    expect(p2aR11Sup.sandbox.getWorldlineStep()).toBe(30)

    // (b) Confounded `evaluateHypothesisStep` at future step 55 with throwing `dispatchReceiptId` getter:
    const hypP2aConf = admitHypothesisViaFullPipeline({
      supervisor: p2aR11Sup,
      stepIndex: 30,
      goalId: 'goal_r11_p2a_conf',
      requestId: 'req-r11-p2a-conf',
      draft: {
        claim: 'Click ConsoleA to unseal DoorMechanismB.',
        proposedProbe: 'Click ConsoleA',
        probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
        preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
        expectedObservableSignal: [{ kind: 'capability_unlocked', capabilityKey: 'cap_door_b' }],
        falsificationSignals: [
          { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } },
        ],
      },
    })
    p2aR11Sup.sandbox.recordTrustedObservation({
      observationId: 'obs-r11-p2a-b30',
      stepIndex: 30,
      timelineEpoch: 1,
      observation: makeMockObservation({ id: 'obs-r11-p2a-b30', hash: 'hp2ab30', elementNames: ['ConsoleA'], texts: ['Sealed'] }),
      evidenceRefs: ['ev:r11-p2a-b30'],
      unlockedCapabilities: [],
    })
    p2aR11Sup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r11-p2a-supp',
      stepIndex: 30,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r11-p2a-b30',
    })
    p2aR11Sup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-r11-p2a-a30',
        stepIndex: 30,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'obs-r11-p2a-a30', hash: 'hp2aa30', elementNames: ['ConsoleA'], texts: ['DoorMechanismB unsealed'] }),
        evidenceRefs: ['ev:r11-p2a-a30'],
        unlockedCapabilities: ['cap_door_b'],
      },
      dispatch: {
        receiptId: 'tx-r11-p2a-supp',
        stepIndex: 30,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-r11-p2a-b30',
      },
    })
    expect(
      p2aR11Sup.sandbox.evaluateHypothesisStep({
        hypothesisId: hypP2aConf.hypothesisId,
        currentStep: 30,
        timelineEpoch: 1,
        dispatchReceiptId: 'tx-r11-p2a-supp',
        blockedObstacleResolved: false,
      }).nextStatus,
    ).toBe('supported')

    // Open a clean pending dispatch `'tx-r11-p2a-open'` so we can verify throwing confounded call does NOT taint it:
    p2aR11Sup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'tx-r11-p2a-open',
      stepIndex: 30,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r11-p2a-a30',
    })

    expect(() =>
      p2aR11Sup.sandbox.evaluateHypothesisStep({
        hypothesisId: hypP2aConf.hypothesisId,
        currentStep: 55,
        timelineEpoch: 1,
        blockedObstacleResolved: false,
        confounders: { enteredUnrelatedRoom: true },
        get dispatchReceiptId(): string {
          throw new Error('Synthetic confounded dispatchReceiptId getter crash')
        },
      }),
    ).toThrow(/Synthetic confounded dispatchReceiptId getter crash/)

    // ZERO state mutation occurred on the aborted confounded call:
    expect(p2aR11Sup.sandbox.getWorldlineStep()).toBe(30)
    expect(p2aR11Sup.sandbox.getCampaignStep()).toBe(30)
    expect(p2aR11Sup.sandbox.getHypothesis(hypP2aConf.hypothesisId)?.status).toBe('supported')

    // Settle `'tx-r11-p2a-open'` cleanly to confirm it was NOT prematurely marked tainted:
    p2aR11Sup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-r11-p2a-open-done',
        stepIndex: 30,
        timelineEpoch: 1,
        observation: makeMockObservation({ id: 'obs-r11-p2a-open-done', hash: 'hp2aod', elementNames: ['ConsoleA'], texts: ['Done'] }),
        evidenceRefs: ['ev:r11-p2a-open-done'],
        unlockedCapabilities: ['cap_door_b'],
      },
      dispatch: {
        receiptId: 'tx-r11-p2a-open',
        stepIndex: 30,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-r11-p2a-a30',
      },
    })

    // (c) True inside-mailbox `consumeMailboxAndAdmitQuarantinedInLock` mid-batch fault (`R10 L213, L219`):
    //     Draft #2's `sourceEvidenceRefs` getter is preserved across outer `quarantine` preprocessing and throws
    //     directly inside `prepareQuarantinedHypothesisCandidate` AFTER Draft #1 was staged!
    const mailboxAff: RegisteredObstacleAffordance = {
      affordanceId: 'aff_r11_inside_mailbox',
      blockedGoalId: 'goal_r11_inside_mb_live',
      probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
      preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
      expectedObservableSignal: [{ kind: 'capability_unlocked', capabilityKey: 'cap_door_b' }],
      falsificationSignals: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } },
      ],
    }
    registerExhaustedProbesOnSandbox({ supervisor: p2aR11Sup, targetObstacleId: 'goal_r11_inside_mb_expiring', stepIndex: 30 })
    registerExhaustedProbesOnSandbox({ supervisor: p2aR11Sup, targetObstacleId: 'goal_r11_inside_mb_live', stepIndex: 30 })

    // Sibling Permit #1 (`in_flight_outbound` with short `inFlightWatchdogMs: 1_000`) vs Live Permit #2 (`inFlightWatchdogMs: 60_000`):
    const shortSiblingWatchdogPolicy: EpistemicPolicy = resolveEpistemicPolicy({
      ...r11Policy,
      inFlightWatchdogMs: 1_000,
    })
    const longLiveWatchdogPolicy: EpistemicPolicy = resolveEpistemicPolicy({
      ...r11Policy,
      inFlightWatchdogMs: 60_000,
    })
    const siblingIssued = p2aR11Sup.authorizeAndIssuePermit({
      requestId: 'req-r11-mb-sibling-expiring',
      escalation: {
        stepIndex: 30,
        policy: shortSiblingWatchdogPolicy,
        blockedGoalId: 'goal_r11_inside_mb_expiring',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r11-mbe'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r11-mbe', stepIndex: 30, obstacleContextTag: 'goal_r11_inside_mb_expiring' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r11-mbe'], confidence: 0.95 }],
    })
    const consumedSiblingMb = p2aR11Sup.permitGate.consumeOutboundPermit({
      permit: siblingIssued.queryResult!.permit!,
      request: siblingIssued.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 30,
    })
    if (!consumedSiblingMb.ok)
      throw new Error('Expected consumedSiblingMb.ok')

    const liveMailboxIssued = p2aR11Sup.authorizeAndIssuePermit({
      requestId: 'req-r11-mb-live',
      escalation: {
        stepIndex: 30,
        policy: longLiveWatchdogPolicy,
        blockedGoalId: 'goal_r11_inside_mb_live',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r11-mbl'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r11-mbl', stepIndex: 30, obstacleContextTag: 'goal_r11_inside_mb_live' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        registeredAffordances: [mailboxAff],
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r11-mbl'], confidence: 0.95 }],
    })
    const consumedLiveMb = p2aR11Sup.permitGate.consumeOutboundPermit({
      permit: liveMailboxIssued.queryResult!.permit!,
      request: liveMailboxIssued.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 30,
    })
    if (!consumedLiveMb.ok)
      throw new Error('Expected consumedLiveMb.ok')

    const hypsBeforeInsideFault = p2aR11Sup.sandbox.listWorldlineHypotheses().length
    const auditsBeforeInsideFault = p2aR11Auditor.listQuarantineAuditRecords().length

    // Advance wall clock by 2,500ms (past sibling's 1,000ms watchdog, well within live's 60,000ms watchdog):
    controllableWallMs += 2_500

    const insideValidDraft1: ExternalHypothesisCandidateDraft = {
      claim: 'Click ConsoleA to unseal DoorMechanismB',
      proposedProbe: 'Click ConsoleA',
      probeContract: mailboxAff.probeContract,
      preconditions: mailboxAff.preconditions,
      expectedObservableSignal: mailboxAff.expectedObservableSignal,
      falsificationSignals: mailboxAff.falsificationSignals,
    }
    const insideFaultDraft2: ExternalHypothesisCandidateDraft = {
      ...insideValidDraft1,
    }
    let draft2RefsReadInsideMailbox = 0
    Object.defineProperty(insideFaultDraft2, 'sourceEvidenceRefs', {
      enumerable: true,
      configurable: true,
      get() {
        draft2RefsReadInsideMailbox += 1
        throw new Error('Synthetic inside-mailbox 2nd draft sourceEvidenceRefs fault')
      },
    })

    expect(() =>
      p2aR11Sup.quarantine.ingestExternalEvidenceWithSettlement({
        request: consumedLiveMb.canonicalRequest,
        executionToken: consumedLiveMb.executionToken,
        rawDocuments: [{ sourceId: 'doc-r11-mb', bodyText: 'Click ConsoleA to unseal DoorMechanismB.' }],
        candidateDrafts: [insideValidDraft1, insideFaultDraft2],
      }),
    ).toThrow(/Synthetic inside-mailbox 2nd draft sourceEvidenceRefs fault/)

    // Prove the exception threw INSIDE `consumeMailboxAndAdmitQuarantinedInLock` AND committed ZERO partial state
    // (including NOT prematurely reclaiming `consumedSiblingMb` before pre-commit staging completed!):
    expect(draft2RefsReadInsideMailbox).toBe(1)
    controllableWallMs -= 2_000
    expect(p2aR11Sup.sandbox.getActiveConcurrencyCount()).toBe(2)
    expect(p2aR11Sup.sandbox.listWorldlineHypotheses()).toHaveLength(hypsBeforeInsideFault)
    expect(p2aR11Auditor.listQuarantineAuditRecords()).toHaveLength(auditsBeforeInsideFault)

    // Advance clock back to +2,500ms and retry `[insideValidDraft1]` using the exact same `executionToken` ->
    // succeeds cleanly, mints `hyp-2` (proving Draft #1 was NOT partially numbered!), writes 1 audit record, and reclaims expired sibling!
    controllableWallMs += 2_000
    const cleanInsideRetry = p2aR11Sup.quarantine.ingestExternalEvidenceWithSettlement({
      request: consumedLiveMb.canonicalRequest,
      executionToken: consumedLiveMb.executionToken,
      rawDocuments: [{ sourceId: 'doc-r11-mb', bodyText: 'Click ConsoleA to unseal DoorMechanismB.' }],
      candidateDrafts: [insideValidDraft1],
    })
    expect(cleanInsideRetry.settlement).toEqual({ permitTerminated: true, slotReleased: true })
    expect(cleanInsideRetry.receipt.hypothesisIds).toEqual(['hyp-2-tl-primary-e1'])
    expect(p2aR11Auditor.listQuarantineAuditRecords()).toHaveLength(auditsBeforeInsideFault + 1)
    expect(p2aR11Sup.sandbox.getActiveConcurrencyCount()).toBe(0)
  })

  it('m13-3-r12 closures: enforces pure read-only public queries & promotion lock (P0-01-A, P1-08), single-read policy & plain-data observation/AST materialization (P0-01-B, P0-02-A, P2-04), nested request throw cleanup (P1-06-A), __proto__ & metadata integrity (P1-02), mailbox identity & single-read sourceEvidenceRefs (P1-Mailbox, P2-A-1), non-enumerable security/affordance fields (P1-01, P1-04), and >80-char quoted LHS credential blocking (P1-Mentor)', () => {
    // 1. P0-01-A & P2-A-1: All 8 public query methods are 100% pure read-only (zero hidden `reclaimExpiredAuthorizations` mutation)
    //    AND controlled `mailboxBatchCandidateHook` mid-batch fault calling public queries leaves sibling slots untouched in memory!
    let r12WallMs = 200_000
    let hookArmed = false
    let hookObservedActiveCount = -1
    const { supervisor: r12PureSup, quarantineAuditor: r12PureAuditor } = createEpistemicSupervisorWithAuditor({
      initialStep: 10,
      clockMs: () => r12WallMs,
      mailboxBatchCandidateHook: (_cand, batchIndex) => {
        if (hookArmed && batchIndex === 1) {
          // Call ALL 8 public query methods inside an active mutation lock while sibling is past its 1,000ms watchdog:
          hookObservedActiveCount = r12PureSup.sandbox.getActiveConcurrencyCount()
          void r12PureSup.sandbox.getInFlightFingerprints()
          void r12PureSup.sandbox.hasInFlightForFingerprint('fp-probe')
          void r12PureSup.sandbox.getCampaignRequestsUsed()
          void r12PureSup.sandbox.getCampaignCostMicros()
          void r12PureSup.sandbox.getCampaignCostUsed()
          void r12PureSup.sandbox.getHypothesis('hyp-1-tl-primary-e1')
          void r12PureSup.sandbox.listWorldlineHypotheses()
          throw new Error('Controlled inside-lock mid-batch fault after read-only query calls')
        }
      },
    })

    const shortWatchdogPol = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 3,
      maxRequestsPerCampaign: 20,
      maxCampaignCost: 20,
      escalationCooldownSteps: 1,
      permitTtlSteps: 6,
      inFlightWatchdogMs: 1_000,
    })
    const longWatchdogPol = resolveEpistemicPolicy({
      ...shortWatchdogPol,
      inFlightWatchdogMs: 60_000,
    })

    registerExhaustedProbesOnSandbox({ supervisor: r12PureSup, targetObstacleId: 'goal_r12_pure_sib', stepIndex: 10 })
    registerExhaustedProbesOnSandbox({ supervisor: r12PureSup, targetObstacleId: 'goal_r12_pure_live', stepIndex: 10 })

    const r12Aff: RegisteredObstacleAffordance = {
      affordanceId: 'aff_r12_pure_live',
      blockedGoalId: 'goal_r12_pure_live',
      probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
      preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
      expectedObservableSignal: [{ kind: 'capability_unlocked', capabilityKey: 'cap_r12_door' }],
      falsificationSignals: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } },
      ],
    }

    const sibPermitRes = r12PureSup.authorizeAndIssuePermit({
      requestId: 'req-r12-pure-sib',
      escalation: {
        stepIndex: 10,
        policy: shortWatchdogPol,
        blockedGoalId: 'goal_r12_pure_sib',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r12-psib'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r12-psib', stepIndex: 10, obstacleContextTag: 'goal_r12_pure_sib' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r12-psib'], confidence: 0.95 }],
    })
    const sibConsumed = r12PureSup.permitGate.consumeOutboundPermit({
      permit: sibPermitRes.queryResult!.permit!,
      request: sibPermitRes.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 10,
    })
    if (!sibConsumed.ok)
      throw new Error('Expected sibConsumed.ok')

    const livePermitRes = r12PureSup.authorizeAndIssuePermit({
      requestId: 'req-r12-pure-live',
      escalation: {
        stepIndex: 10,
        policy: longWatchdogPol,
        blockedGoalId: 'goal_r12_pure_live',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r12-plive'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r12-plive', stepIndex: 10, obstacleContextTag: 'goal_r12_pure_live' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        registeredAffordances: [r12Aff],
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r12-plive'], confidence: 0.95 }],
    })
    const liveConsumed = r12PureSup.permitGate.consumeOutboundPermit({
      permit: livePermitRes.queryResult!.permit!,
      request: livePermitRes.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 10,
    })
    if (!liveConsumed.ok)
      throw new Error('Expected liveConsumed.ok')

    // Advance wall clock past sibling's 1,000ms watchdog and invoke ALL 8 public query methods directly:
    r12WallMs += 2_500
    expect(r12PureSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    expect([...r12PureSup.sandbox.getInFlightFingerprints()]).toEqual([livePermitRes.escalationDecision.semanticFingerprint])
    expect(r12PureSup.sandbox.hasInFlightForFingerprint(sibPermitRes.escalationDecision.semanticFingerprint)).toBe(false)
    expect(r12PureSup.sandbox.getCampaignRequestsUsed()).toBe(2)
    expect(r12PureSup.sandbox.getCampaignCostMicros()).toBeGreaterThanOrEqual(0)
    expect(r12PureSup.sandbox.getCampaignCostUsed()).toBeGreaterThanOrEqual(0)
    expect(r12PureSup.sandbox.getHypothesis('nonexistent')).toBeUndefined()
    expect(r12PureSup.sandbox.listWorldlineHypotheses()).toHaveLength(0)

    // Winding wall clock back proves NONE of the 8 query methods mutated or reclaimed `sibConsumed`!
    r12WallMs -= 2_000
    expect(r12PureSup.sandbox.getActiveConcurrencyCount()).toBe(2)
    expect(r12PureSup.sandbox.hasInFlightForFingerprint(sibPermitRes.escalationDecision.semanticFingerprint)).toBe(true)

    // Now test mid-batch fault inside `consumeMailboxAndAdmitQuarantinedInLock` while `r12WallMs` is at +2,500ms:
    r12WallMs += 2_000
    hookArmed = true
    const draftAlpha: ExternalHypothesisCandidateDraft = {
      claim: 'Click ConsoleA first to unseal DoorMechanismB',
      proposedProbe: 'Click ConsoleA',
      probeContract: r12Aff.probeContract,
      preconditions: r12Aff.preconditions,
      expectedObservableSignal: r12Aff.expectedObservableSignal,
      falsificationSignals: r12Aff.falsificationSignals,
    }
    const draftBeta: ExternalHypothesisCandidateDraft = {
      ...draftAlpha,
      claim: 'Second ConsoleA hypothesis for DoorMechanismB',
    }
    expect(() =>
      r12PureSup.quarantine.ingestExternalEvidenceWithSettlement({
        request: liveConsumed.canonicalRequest,
        executionToken: liveConsumed.executionToken,
        rawDocuments: [{ sourceId: 'doc-r12-mb', bodyText: 'Click ConsoleA to unseal DoorMechanismB.' }],
        candidateDrafts: [draftAlpha, draftBeta],
      }),
    ).toThrow(/Controlled inside-lock mid-batch fault/)
    expect(hookObservedActiveCount).toBe(1)
    hookArmed = false

    // Winding wall clock back after the mid-lock throw proves `sibConsumed` was STILL never mutated in-memory!
    r12WallMs -= 2_000
    expect(r12PureSup.sandbox.getActiveConcurrencyCount()).toBe(2)
    expect(r12PureSup.sandbox.listWorldlineHypotheses()).toHaveLength(0)
    expect(r12PureAuditor.listQuarantineAuditRecords()).toHaveLength(0)

    // Also test P2-A-1 (`sourceEvidenceRefs` single-read on NORMAL SUCCESSFUL admission) & P1-Mailbox (flipping `requestId`/`incidentId` getters):
    let successSourceRefsReads = 0
    const draftWithSingleReadRefs: ExternalHypothesisCandidateDraft = {
      ...draftAlpha,
    }
    Object.defineProperty(draftWithSingleReadRefs, 'sourceEvidenceRefs', {
      enumerable: true,
      get() {
        successSourceRefsReads += 1
        return ['obs:r12-plive']
      },
    })

    let callerReqIdReads = 0
    let callerIncIdReads = 0
    const flippingMailboxRequest = {
      ...liveConsumed.canonicalRequest,
    }
    Object.defineProperty(flippingMailboxRequest, 'requestId', {
      enumerable: true,
      get() {
        callerReqIdReads += 1
        return callerReqIdReads === 1 ? liveConsumed.canonicalRequest.requestId : 'req-r12-forged-b'
      },
    })
    Object.defineProperty(flippingMailboxRequest, 'incidentId', {
      enumerable: true,
      get() {
        callerIncIdReads += 1
        return callerIncIdReads === 1 ? liveConsumed.canonicalRequest.incidentId : 'inc-r12-forged-b'
      },
    })

    const settledLive = r12PureSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: flippingMailboxRequest as typeof liveConsumed.canonicalRequest,
      executionToken: liveConsumed.executionToken,
      rawDocuments: [{ sourceId: 'doc-r12-mb', bodyText: 'Click ConsoleA to unseal DoorMechanismB.' }],
      candidateDrafts: [draftWithSingleReadRefs],
    })
    expect(successSourceRefsReads).toBe(1)
    expect(callerReqIdReads).toBe(1)
    expect(callerIncIdReads).toBe(1)
    expect(settledLive.settlement).toEqual({ permitTerminated: true, slotReleased: true })
    expect(settledLive.receipt.status).toBe('hypothesis_available')
    expect(settledLive.receipt.requestId).toBe(liveConsumed.canonicalRequest.requestId)
    expect(settledLive.receipt.incidentId).toBe(liveConsumed.canonicalRequest.incidentId)
    const latestAudit = r12PureAuditor.listQuarantineAuditRecords().at(-1)!
    expect(latestAudit.requestId).toBe(liveConsumed.canonicalRequest.requestId)
    expect(latestAudit.incidentId).toBe(liveConsumed.canonicalRequest.incidentId)

    // 2. P0-01-B: Single-read `policy` & `capabilities` snapshot across `resolveEpistemicPolicy` and `authorizeAndIssuePermit`:
    const policyReadCounts: Record<string, number> = {}
    const bumpPolicyRead = (k: string) => {
      policyReadCounts[k] = (policyReadCounts[k] ?? 0) + 1
      return policyReadCounts[k]!
    }
    const flippingPolicy = {} as Record<string, unknown>
    Object.defineProperties(flippingPolicy, {
      mode: { enumerable: true, get: () => (bumpPolicyRead('mode') === 1 ? 'on_impasse' : 'off') },
      capabilities: {
        enumerable: true,
        get: () => (bumpPolicyRead('capabilities') === 1 ? ['epistemic.search', 'epistemic.consult'] : []),
      },
      maxConcurrentRequests: { enumerable: true, get: () => (bumpPolicyRead('maxConcurrentRequests') === 1 ? 2 : 0) },
      maxRequestsPerCampaign: { enumerable: true, get: () => (bumpPolicyRead('maxRequestsPerCampaign') === 1 ? 10 : 0) },
      maxCampaignCost: { enumerable: true, get: () => (bumpPolicyRead('maxCampaignCost') === 1 ? 5 : 0) },
      minDistinctLocalProbes: { enumerable: true, get: () => (bumpPolicyRead('minDistinctLocalProbes') === 1 ? 2 : 64) },
      escalationCooldownSteps: { enumerable: true, get: () => (bumpPolicyRead('escalationCooldownSteps') === 1 ? 2 : 256) },
      permitTtlSteps: { enumerable: true, get: () => (bumpPolicyRead('permitTtlSteps') === 1 ? 6 : 1) },
      inFlightWatchdogSteps: { enumerable: true, get: () => (bumpPolicyRead('inFlightWatchdogSteps') === 1 ? 16 : 1) },
      inFlightWatchdogMs: { enumerable: true, get: () => (bumpPolicyRead('inFlightWatchdogMs') === 1 ? 15_000 : 1_000) },
      allowVisualEvidence: { enumerable: true, get: () => (bumpPolicyRead('allowVisualEvidence') === 1) },
      persistVerifiedKnowledge: { enumerable: true, get: () => (bumpPolicyRead('persistVerifiedKnowledge') === 1) },
    })

    const { supervisor: r12PolSup } = createEpistemicSupervisorWithAuditor({ initialStep: 20 })
    registerExhaustedProbesOnSandbox({ supervisor: r12PolSup, targetObstacleId: 'goal_r12_pol_single', stepIndex: 20 })
    const polAuth = r12PolSup.authorizeAndIssuePermit({
      requestId: 'req-r12-pol-single',
      escalation: {
        stepIndex: 20,
        policy: flippingPolicy as unknown as EpistemicPolicy,
        blockedGoalId: 'goal_r12_pol_single',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r12-pol'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r12-pol', stepIndex: 20, obstacleContextTag: 'goal_r12_pol_single' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r12-pol'], confidence: 0.95 }],
    })
    expect(polAuth.escalationDecision.authorized).toBe(true)
    expect(polAuth.queryResult?.ok).toBe(true)
    for (const key of [
      'mode',
      'capabilities',
      'maxConcurrentRequests',
      'maxRequestsPerCampaign',
      'maxCampaignCost',
      'minDistinctLocalProbes',
      'escalationCooldownSteps',
      'permitTtlSteps',
      'inFlightWatchdogSteps',
      'inFlightWatchdogMs',
      'allowVisualEvidence',
      'persistVerifiedKnowledge',
    ]) {
      expect(policyReadCounts[key]).toBe(1)
    }

    let resolveCapReads = 0
    const resolvedOverrides = resolveEpistemicPolicy({
      get capabilities(): EpistemicPolicy['capabilities'] {
        resolveCapReads += 1
        return resolveCapReads === 1 ? ['epistemic.search'] : []
      },
    })
    expect(resolveCapReads).toBe(1)
    expect(resolvedOverrides.capabilities).toEqual(['epistemic.search'])

    // 3. P0-02-A: Plain-data detachment on `recordTrustedObservation` & `recordTrustedProbeOutcomeAndDispatch`
    //    (post-registration getters on `visibleTextBlocks`, `elements`, `capturedAt`, `evalState`, `entityTable` NEVER drift):
    const { supervisor: r12ObsSup } = createEpistemicSupervisorWithAuditor({ initialStep: 30 })
    registerExhaustedProbesOnSandbox({ supervisor: r12ObsSup, targetObstacleId: 'goal_r12_obs_plain', stepIndex: 30 })
    const r12ObsAff: RegisteredObstacleAffordance = {
      affordanceId: 'aff_r12_obs_plain',
      blockedGoalId: 'goal_r12_obs_plain',
      probeContract: { actionOp: 'click', targetNameIncludes: 'ConsoleA' },
      preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA' }],
      expectedObservableSignal: [
        {
          kind: 'predicate_became_true',
          predicate: {
            kind: 'all',
            predicates: [
              { kind: 'text_matches', pattern: 'DoorMechanismB unsealed' },
              { kind: 'score_at_least', minScore: 10 },
            ],
          },
        },
      ],
      falsificationSignals: [
        { kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } },
      ],
    }
    const r12ObsAuth = r12ObsSup.authorizeAndIssuePermit({
      requestId: 'req-r12-obs-plain',
      escalation: {
        stepIndex: 30,
        policy: longWatchdogPol,
        blockedGoalId: 'goal_r12_obs_plain',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r12-op0'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r12-op0', stepIndex: 30, obstacleContextTag: 'goal_r12_obs_plain' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        registeredAffordances: [r12ObsAff],
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r12-op0'], confidence: 0.95 }],
    })
    const r12ObsConsumed = r12ObsSup.permitGate.consumeOutboundPermit({
      permit: r12ObsAuth.queryResult!.permit!,
      request: r12ObsAuth.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 30,
    })
    if (!r12ObsConsumed.ok)
      throw new Error('Expected r12ObsConsumed.ok')
    const r12ObsAdmitted = r12ObsSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: r12ObsConsumed.canonicalRequest,
      executionToken: r12ObsConsumed.executionToken,
      rawDocuments: [{ sourceId: 'doc-r12-op', bodyText: 'Click ConsoleA to unseal DoorMechanismB.' }],
      candidateDrafts: [
        {
          claim: 'Click ConsoleA to unseal DoorMechanismB',
          proposedProbe: 'Click ConsoleA',
          probeContract: r12ObsAff.probeContract,
          preconditions: r12ObsAff.preconditions,
          expectedObservableSignal: r12ObsAff.expectedObservableSignal,
          falsificationSignals: r12ObsAff.falsificationSignals,
        },
      ],
    })
    const r12HypId = r12ObsAdmitted.receipt.hypothesisIds[0]!

    let beforeElemNameReads = 0
    let beforeCapturedAtReads = 0
    const beforeBlock = { region: 'dlg', text: 'DoorMechanismB sealed' }
    const beforeElem = {
      ref: 'e1',
      source: 'dom' as const,
      role: 'button',
      tag: 'button',
      disabled: false,
      bbox: { x: 10, y: 10, width: 60, height: 24 },
      get name() {
        beforeElemNameReads += 1
        return beforeElemNameReads === 1 ? 'ConsoleA' : 'VanishedElement'
      },
    }
    const beforeSurface = {
      ...makeMockObservation({ id: 'obs-r12-before', hash: 'h-r12-b' }),
      visibleTextBlocks: [beforeBlock],
      elements: [beforeElem],
      get capturedAt() {
        beforeCapturedAtReads += 1
        return beforeCapturedAtReads === 1 ? '2026-12-13T00:00:01.000Z' : 'INVALID-DATE'
      },
    }
    r12ObsSup.sandbox.recordTrustedObservation({
      observationId: 'obs-r12-before',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 31,
      evidenceRefs: ['ev:r12-before'],
      observation: beforeSurface,
      evalState: { isTerminal: false, objectiveScore: 0 },
    })
    expect(beforeElemNameReads).toBe(1)
    expect(beforeCapturedAtReads).toBe(1)

    // Reject cyclic/throwing observation without advancing trusted step clock:
    const cyclicObs: Record<string, unknown> = { ...makeMockObservation({ id: 'obs-r12-cyclic', hash: 'hc' }) }
    cyclicObs.self = cyclicObs
    expect(() =>
      r12ObsSup.sandbox.recordTrustedObservation({
        observationId: 'obs-r12-cyclic',
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 99,
        evidenceRefs: ['ev:r12-cyclic'],
        observation: cyclicObs as unknown as AtomicSurfaceObservation,
      }),
    ).toThrow(/Invalid or cyclic structure in snapshot\.observation/)

    r12ObsSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'rcpt-r12-plain-1',
      stepIndex: 31,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      beforeObservationId: 'obs-r12-before',
    })

    let afterTextReads = 0
    let afterScoreReads = 0
    const afterBlock = {
      region: 'dlg',
      get text() {
        afterTextReads += 1
        // Flips to falsification text if ever re-read after registration!
        return afterTextReads === 1 ? 'DoorMechanismB unsealed' : 'DoorMechanismB jammed'
      },
    }
    const afterEvalState = {
      isTerminal: false,
      get objectiveScore() {
        afterScoreReads += 1
        return afterScoreReads === 1 ? 15 : 0
      },
    }
    const afterSurface = {
      ...makeMockObservation({ id: 'obs-r12-after', hash: 'h-r12-a', elementNames: ['ConsoleA'] }),
      visibleTextBlocks: [afterBlock],
    }
    r12ObsSup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-r12-after',
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 32,
        evidenceRefs: ['ev:r12-after'],
        observation: afterSurface,
        evalState: afterEvalState,
      },
      dispatch: {
        receiptId: 'rcpt-r12-plain-1',
        stepIndex: 32,
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        actionOp: 'click',
        targetLabel: 'ConsoleA',
        targetRef: 'e1',
        dispatched: true,
        beforeObservationId: 'obs-r12-before',
      },
    })
    expect(afterTextReads).toBe(1)
    expect(afterScoreReads).toBe(1)

    r12ObsSup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-r12-plain-r3',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 32,
      incidentId: r12ObsAuth.escalationDecision.incident!.incidentId,
      grade: 'R3',
      blockedGoalId: 'goal_r12_obs_plain',
      impasseFingerprint: r12ObsAuth.escalationDecision.semanticFingerprint,
    })

    const plainEval = r12ObsSup.sandbox.evaluateHypothesisStep({
      hypothesisId: r12HypId,
      currentStep: 32,
      timelineEpoch: 1,
      dispatchReceiptId: 'rcpt-r12-plain-1',
      blockedObstacleResolved: true,
      resolvedGoalIds: ['goal_r12_obs_plain'],
      resolvedImpasseFingerprints: [r12ObsAuth.escalationDecision.semanticFingerprint],
      recoveryEventId: 'rec-r12-plain-r3',
    })
    expect(plainEval.nextStatus).toBe('verified')
    expect(plainEval.proof?.attributionAccepted).toBe(true)
    // Zero re-reads during `evaluateHypothesisStep` & proof minting!
    expect(beforeElemNameReads).toBe(1)
    expect(beforeCapturedAtReads).toBe(1)
    expect(afterTextReads).toBe(1)
    expect(afterScoreReads).toBe(1)

    // 4. P1-06-A: Direct Core `permitGate.consumeOutboundPermit` with throwing nested predicate getter (both `Error` and `throw undefined`)
    //    fails closed AND releases ONLY the verified owner's unconsumed slot!
    const { supervisor: r12GateSup } = createEpistemicSupervisorWithAuditor({ initialStep: 40 })
    registerExhaustedProbesOnSandbox({ supervisor: r12GateSup, targetObstacleId: 'goal_r12_gate_a', stepIndex: 40 })
    registerExhaustedProbesOnSandbox({ supervisor: r12GateSup, targetObstacleId: 'goal_r12_gate_b', stepIndex: 40 })
    registerExhaustedProbesOnSandbox({ supervisor: r12GateSup, targetObstacleId: 'goal_r12_gate_c', stepIndex: 40 })

    const gatePol3 = resolveEpistemicPolicy({ ...longWatchdogPol, maxConcurrentRequests: 3 })
    const gPermitA = r12GateSup.authorizeAndIssuePermit({
      requestId: 'req-r12-gate-a',
      escalation: {
        stepIndex: 40,
        policy: gatePol3,
        blockedGoalId: 'goal_r12_gate_a',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r12-ga'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r12-ga', stepIndex: 40, obstacleContextTag: 'goal_r12_gate_a' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r12-ga'], confidence: 0.95 }],
    })
    const gPermitB = r12GateSup.authorizeAndIssuePermit({
      requestId: 'req-r12-gate-b',
      escalation: {
        stepIndex: 40,
        policy: gatePol3,
        blockedGoalId: 'goal_r12_gate_b',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r12-gb'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r12-gb', stepIndex: 40, obstacleContextTag: 'goal_r12_gate_b' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r12-gb'], confidence: 0.95 }],
    })
    const gPermitC = r12GateSup.authorizeAndIssuePermit({
      requestId: 'req-r12-gate-c',
      escalation: {
        stepIndex: 40,
        policy: gatePol3,
        blockedGoalId: 'goal_r12_gate_c',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r12-gc'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r12-gc', stepIndex: 40, obstacleContextTag: 'goal_r12_gate_c' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r12-gc'], confidence: 0.95 }],
    })
    expect(r12GateSup.sandbox.getActiveConcurrencyCount()).toBe(3)

    const poisonedPreconditionErr = {
      kind: 'text_matches',
      get pattern(): string {
        throw new Error('Nested precondition getter threw Error inside direct Core Gate call')
      },
    }
    const poisonedReqB = {
      ...gPermitB.queryResult!.request!,
      registeredAffordances: [
        {
          ...r12Aff,
          preconditions: [poisonedPreconditionErr as unknown as SemanticPredicate],
        },
      ],
    }
    const gateResB = r12GateSup.permitGate.consumeOutboundPermit({
      permit: gPermitB.queryResult!.permit!,
      request: poisonedReqB,
      expectedCapability: 'epistemic.search',
      currentStep: 40,
    })
    expect(gateResB.ok).toBe(false)
    expect(r12GateSup.sandbox.getActiveConcurrencyCount()).toBe(2)

    const poisonedPreconditionUndef = {
      kind: 'text_matches',
      get pattern(): string {
        // eslint-disable-next-line no-throw-literal
        throw undefined
      },
    }
    const poisonedReqC = {
      ...gPermitC.queryResult!.request!,
      registeredAffordances: [
        {
          ...r12Aff,
          preconditions: [poisonedPreconditionUndef as unknown as SemanticPredicate],
        },
      ],
    }
    const gateResC = r12GateSup.permitGate.consumeOutboundPermit({
      permit: gPermitC.queryResult!.permit!,
      request: poisonedReqC,
      expectedCapability: 'epistemic.search',
      currentStep: 40,
    })
    expect(gateResC.ok).toBe(false)
    expect(r12GateSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // Sibling `gPermitA` remained untouched and consumes cleanly!
    const gateResA = r12GateSup.permitGate.consumeOutboundPermit({
      permit: gPermitA.queryResult!.permit!,
      request: gPermitA.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 40,
    })
    expect(gateResA.ok).toBe(true)

    // 5. P1-02: Own key `'__proto__'` preserved in null-prototype ticket maps + cross-epoch/step/timeline identical-content tamper rejected!
    const { supervisor: r12ProtoSup } = createEpistemicSupervisorWithAuditor({ initialStep: 50 })
    registerExhaustedProbesOnSandbox({ supervisor: r12ProtoSup, targetObstacleId: 'goal_r12_proto_key', stepIndex: 50 })
    const protoObsRec = createTrustedObservedEvidenceFromSurface(
      makeMockObservation({ id: '__proto__', hash: 'h-proto', texts: ['NpcElder mentions DoorMechanismB'] }),
      { evidenceId: '__proto__', timelineId: 'tl-primary', timelineEpoch: 1, stepIndex: 50, obstacleContextTag: 'goal_r12_proto_key' },
    )
    const protoMap: Record<string, TrustedObservedEvidenceRecord> = {}
    Object.defineProperty(protoMap, '__proto__', {
      value: protoObsRec,
      enumerable: true,
      configurable: true,
      writable: true,
    })
    const protoDec = r12ProtoSup.detectAndAuthorize({
      stepIndex: 50,
      policy: longWatchdogPol,
      blockedGoalId: 'goal_r12_proto_key',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does DoorMechanismB open?',
      evidenceRefs: ['__proto__'],
      observedEvidenceById: protoMap,
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(protoDec.authorized).toBe(true)
    const protoQuery = r12ProtoSup.buildGroundedQuery({
      requestId: 'req-r12-proto-key',
      authorizationTicketId: protoDec.authorizationTicketId!,
      incident: protoDec.incident!,
      observedEvidenceById: protoMap,
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_dialogue', evidenceRefs: ['__proto__'], confidence: 0.95 }],
    })
    expect(protoQuery.ok).toBe(true)
    expect(protoQuery.request?.currentObservationRefs).toEqual(['__proto__'])

    // Cross-step / cross-epoch / cross-timeline identical-content tamper in two-stage `buildGroundedQuery`:
    for (const [idx, tamperedMeta] of [
      { timelineId: 'tl-primary', timelineEpoch: 1, stepIndex: 49 },
      { timelineId: 'tl-primary', timelineEpoch: 2, stepIndex: 52 },
      { timelineId: 'tl-forked', timelineEpoch: 1, stepIndex: 52 },
    ].entries()) {
      const goalId = `goal_r12_meta_tamper_${idx}`
      const step = 52 + idx
      registerExhaustedProbesOnSandbox({ supervisor: r12ProtoSup, targetObstacleId: goalId, stepIndex: step })
      const cleanObsMap = makeEvidenceMap([{ evidenceId: `obs:r12-mt-${idx}`, stepIndex: step, obstacleContextTag: goalId }])
      const dec = r12ProtoSup.detectAndAuthorize({
        stepIndex: step,
        policy: longWatchdogPol,
        blockedGoalId: goalId,
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: [`obs:r12-mt-${idx}`],
        observedEvidenceById: cleanObsMap,
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      })
      expect(dec.authorized).toBe(true)
      const baseRec = cleanObsMap[`obs:r12-mt-${idx}`]!
      const tamperedObsMap: Record<string, TrustedObservedEvidenceRecord> = {
        [`obs:r12-mt-${idx}`]: {
          ...baseRec,
          timelineId: tamperedMeta.timelineId,
          timelineEpoch: tamperedMeta.timelineEpoch,
          stepIndex: tamperedMeta.stepIndex === 49 ? step - 1 : step,
        },
      }
      const qRes = r12ProtoSup.buildGroundedQuery({
        requestId: `req-r12-mt-${idx}`,
        authorizationTicketId: dec.authorizationTicketId!,
        incident: dec.incident!,
        observedEvidenceById: tamperedObsMap,
        candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: [`obs:r12-mt-${idx}`], confidence: 0.95 }],
      })
      expect(qRes.ok).toBe(false)
      expect(qRes.failureReason).toBe('authorized_snapshot_tampered')
    }

    // 6. P1-01 & P1-04: Non-enumerable preemption security flags & non-enumerable `probeContract.targetRef` preserved:
    const { supervisor: r12NonEnumSup } = createEpistemicSupervisorWithAuditor({ initialStep: 60 })
    registerExhaustedProbesOnSandbox({ supervisor: r12NonEnumSup, targetObstacleId: 'goal_r12_nonenum_sec', stepIndex: 60 })
    for (const secFlag of ['isEmergencySurvival', 'isLockedResupplyOrRetreat', 'isTerminalRecoveryActive'] as const) {
      const escInput: Record<string, unknown> = {
        stepIndex: 60,
        policy: longWatchdogPol,
        blockedGoalId: 'goal_r12_nonenum_sec',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:r12-nes'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r12-nes', stepIndex: 60, obstacleContextTag: 'goal_r12_nonenum_sec' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      }
      Object.defineProperty(escInput, secFlag, {
        value: true,
        enumerable: false,
      })
      const secAuth = r12NonEnumSup.authorizeAndIssuePermit({
        requestId: `req-r12-nonenum-${secFlag}`,
        escalation: escInput as unknown as Parameters<typeof r12NonEnumSup.authorizeAndIssuePermit>[0]['escalation'],
        candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r12-nes'], confidence: 0.95 }],
      })
      expect(secAuth.escalationDecision.authorized).toBe(false)
      expect(secAuth.escalationDecision.rejectionReason).toBe('preempted_by_survival_or_resupply')
    }

    // Non-enumerable `targetRef: 'e99'` on `probeContract` is NOT dropped (so observation having only `e1: ConsoleA` rejects mismatch):
    let normArgsReads = 0
    const nonEnumContract: Record<string, unknown> = {
      actionOp: 'click',
      targetNameIncludes: 'ConsoleA',
      get normalizedArgs() {
        normArgsReads += 1
        return { slot: 1 }
      },
    }
    Object.defineProperty(nonEnumContract, 'targetRef', {
      value: 'e99',
      enumerable: false,
    })
    const parsedNonEnumContract = v.parse(EpistemicProbeContractSchema, nonEnumContract)
    expect(parsedNonEnumContract.targetRef).toBe('e99')
    expect(normArgsReads).toBe(1)

    const nonEnumAff: RegisteredObstacleAffordance = {
      affordanceId: 'aff_r12_nonenum_ref',
      blockedGoalId: 'goal_r12_nonenum_sec',
      probeContract: nonEnumContract as unknown as RegisteredObstacleAffordance['probeContract'],
      preconditions: [],
      expectedObservableSignal: [{ kind: 'capability_unlocked', capabilityKey: 'cap_r12_ref' }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } }],
    }
    const onlyE1Obs = makeEvidenceMap([{ evidenceId: 'obs:r12-e1', stepIndex: 60, obstacleContextTag: 'goal_r12_nonenum_sec', elementNames: ['ConsoleA'] }])
    expect(isAffordanceGroundedInAuthorizedObservations(parsedNonEnumContract ? { ...nonEnumAff, probeContract: parsedNonEnumContract } : nonEnumAff, Object.values(onlyE1Obs))).toBe(false)
    normArgsReads = 0
    const refMismatchAuth = r12NonEnumSup.authorizeAndIssuePermit({
      requestId: 'req-r12-nonenum-ref',
      escalation: {
        stepIndex: 60,
        policy: longWatchdogPol,
        blockedGoalId: 'goal_r12_nonenum_sec',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r12-e1'],
        observedEvidenceById: onlyE1Obs,
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        registeredAffordances: [nonEnumAff],
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r12-e1'], confidence: 0.95 }],
    })
    expect(normArgsReads).toBe(1)
    expect(refMismatchAuth.queryResult?.ok).toBe(true)
    // Because non-enumerable `targetRef: 'e99'` was preserved (`P1-04`), `onlyE1Obs` (`e1: ConsoleA`) did NOT satisfy `e99`, so `registeredAffordances` excluded it!
    expect(refMismatchAuth.queryResult?.request?.registeredAffordances).toEqual([])

    // 7. P1-08: `canPromoteToPersistentMemory` blocks synchronous `onCheckpointRestore` inside `crossTimelineApplicabilityVerified`!
    //    First transition `r12ObsSup` to epoch 2 so `plainEval.proof!` requires `crossTimelineApplicabilityVerified`,
    //    verify a clean cross-timeline callback returns `true`, then verify a callback attempting re-entrant `onCheckpointRestore` returns `false`!
    r12ObsSup.sandbox.onCheckpointRestore(2, 'tl-fork-2', 32)
    const r12PromoProvenance = {
      origin: 'verified_external_learning' as const,
      derivedFrom: [r12HypId],
      ancestors: [{ id: r12HypId, kind: 'external_hypothesis' as const }],
      verificationProofIds: [plainEval.proof!.proofId, plainEval.proof!.proofId],
    }
    expect(
      r12ObsSup.sandbox.canPromoteToPersistentMemory(r12PromoProvenance, {
        crossTimelineApplicabilityVerified: () => true,
      }),
    ).toBe(true)

    let reentrantRestoreThrew = false
    const promoAllowed = r12ObsSup.sandbox.canPromoteToPersistentMemory(r12PromoProvenance, {
      crossTimelineApplicabilityVerified: () => {
        try {
          r12ObsSup.sandbox.onCheckpointRestore(3, 'tl-primary', 30)
        }
        catch {
          reentrantRestoreThrew = true
        }
        return true
      },
    })
    expect(reentrantRestoreThrew).toBe(true)
    expect(promoAllowed).toBe(false)

    // 8. P2-04: Single-pass AST materialization + parse (stateful getter flipping from strong `text_matches` to weak `no_active_dialog` on Read #2):
    let predKindReads = 0
    let predPatternReads = 0
    const flippingPred = {
      get kind() {
        predKindReads += 1
        return predKindReads === 1 ? 'text_matches' : 'no_active_dialog'
      },
      get pattern() {
        predPatternReads += 1
        return predPatternReads === 1 ? 'DoorMechanismB' : 'x'
      },
    }
    const parsedPred = v.parse(SafeSemanticPredicateSchema, flippingPred)
    expect(predKindReads).toBe(1)
    expect(predPatternReads).toBe(1)
    expect(parsedPred).toEqual({ kind: 'text_matches', pattern: 'DoorMechanismB' })
    expect(isStrongVerificationPredicate(parsedPred)).toBe(true)

    // 9. P1-Mentor Privacy: Bounded linear quoted-LHS key scanner blocks 79, 80, 81, and 240-char quoted credential keys
    //    (using non-hex `'g'` padding so `[0-9a-f]{32,128}` cannot mask scanner behavior!) while allowing <=80-char benign game keys!
    const baseCleanReq = liveConsumed.canonicalRequest
    for (const keyLen of [79, 80, 81, 240]) {
      const longCredKey = `${'g'.repeat(keyLen - 6)} token`
      expect(longCredKey).toHaveLength(keyLen)
      const violation = inspectEpistemicRequestEgressPrivacy({
        ...baseCleanReq,
        knownConstraints: [`cfg={"${longCredKey}":"plainval"}`],
      })
      expect(violation?.kind).toBe('credential_or_email_pii')
    }
    // 81-char quoted LHS key even with benign words fails closed (`> 80` chars):
    const oversized81BenignKey = `${'g'.repeat(71)} scene Key`
    expect(oversized81BenignKey).toHaveLength(81)
    expect(
      inspectEpistemicRequestEgressPrivacy({
        ...baseCleanReq,
        knownConstraints: [`cfg={"${oversized81BenignKey}":"town"}`],
      })?.kind,
    ).toBe('credential_or_email_pii')

    // 80-char benign game key + 90-char benign non-hex RHS value remains ALLOWED (`undefined`):
    const exact80BenignKey = `${'g'.repeat(70)} scene Key`
    expect(exact80BenignKey).toHaveLength(80)
    expect(
      inspectEpistemicRequestEgressPrivacy({
        ...baseCleanReq,
        knownConstraints: [`cfg={"${exact80BenignKey}":"${'w'.repeat(90)}"}`],
      }),
    ).toBeUndefined()
  })

  it('m13-3-r13 closures: post-callback commit TTL, read-only query re-entrancy lock, immediate policy snapshot, shared-object DAG memoization, lossless integrity digest, unified mailbox plan & nested privacy', () => {
    const r13BasePol = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 5,
      maxRequestsPerCampaign: 80,
      maxCampaignCost: 50,
      escalationCooldownSteps: 1,
      permitTtlSteps: 10,
      inFlightWatchdogSteps: 10,
      inFlightWatchdogMs: 60_000,
      allowVisualEvidence: true,
    })

    const makeR13Affordance = (goalId: string): RegisteredObstacleAffordance => ({
      affordanceId: `aff_${goalId}`,
      blockedGoalId: goalId,
      probeContract: {
        actionOp: 'click',
        targetRef: 'e1',
        targetNameIncludes: 'ConsoleA',
      },
      preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA', enabledOnly: true }],
      expectedObservableSignal: [{ kind: 'capability_unlocked', capabilityKey: `cap_${goalId}` }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } }],
    })

    // -------------------------------------------------------------------------
    // Row 1 (P0-01-A): Current ticket/permit expiring during a SUCCESSFUL callback
    // in (a) two-stage bind, (b) consumeOutboundPermit (+ post-callback deadline anchor),
    // and (c) mailbox ingestExternalEvidenceWithSettlement!
    // -------------------------------------------------------------------------
    let r13WallMs = 1_000_000
    let advanceMsDuringHostLeakGuard = 0
    let advanceMsDuringMailboxBatchHook = 0
    const { supervisor: r13TtlSup, quarantineAuditor: r13TtlAuditor } = createEpistemicSupervisorWithAuditor({
      initialStep: 10,
      clockMs: () => r13WallMs,
      hostLeakGuard: {
        findMatchedForbiddenToken: () => {
          if (advanceMsDuringHostLeakGuard > 0) {
            r13WallMs += advanceMsDuringHostLeakGuard
            advanceMsDuringHostLeakGuard = 0
          }
          return undefined
        },
      },
      mailboxBatchCandidateHook: () => {
        if (advanceMsDuringMailboxBatchHook > 0) {
          r13WallMs += advanceMsDuringMailboxBatchHook
          advanceMsDuringMailboxBatchHook = 0
        }
      },
    })

    // (1a) Two-stage `buildGroundedQuery` expires during successful `hostLeakGuard`:
    registerExhaustedProbesOnSandbox({ supervisor: r13TtlSup, targetObstacleId: 'goal_r13_bind_ttl', stepIndex: 10 })
    const bindTtlObs = makeEvidenceMap([
      { evidenceId: 'obs:r13-bind-ttl', stepIndex: 10, obstacleContextTag: 'goal_r13_bind_ttl', elementNames: ['ConsoleA'] },
    ])
    const bindTtlDec = r13TtlSup.detectAndAuthorize({
      stepIndex: 10,
      policy: r13BasePol,
      blockedGoalId: 'goal_r13_bind_ttl',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
      evidenceRefs: ['obs:r13-bind-ttl'],
      observedEvidenceById: bindTtlObs,
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(bindTtlDec.authorized).toBe(true)
    expect(r13TtlSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    advanceMsDuringHostLeakGuard = 65_000 // `1_000_000 + 65_000 > unconsumedExpiresAtWallMs (1_060_000)`
    const expiredBindRes = r13TtlSup.buildGroundedQuery({
      requestId: 'req-r13-bind-ttl',
      authorizationTicketId: bindTtlDec.authorizationTicketId!,
      incident: bindTtlDec.incident!,
      observedEvidenceById: bindTtlObs,
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r13-bind-ttl'], confidence: 0.95 }],
    })
    advanceMsDuringHostLeakGuard = 0
    expect(expiredBindRes.ok).toBe(false)
    expect(expiredBindRes.failureReason).toBe('missing_or_consumed_authorization')
    expect(expiredBindRes.permit).toBeUndefined()
    expect(r13TtlSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // (1b) `consumeOutboundPermit` expires during successful `hostLeakGuard`:
    r13WallMs = 2_000_000
    registerExhaustedProbesOnSandbox({ supervisor: r13TtlSup, targetObstacleId: 'goal_r13_consume_ttl', stepIndex: 11 })
    const consumeTtlAuth = r13TtlSup.authorizeAndIssuePermit({
      requestId: 'req-r13-consume-ttl',
      escalation: {
        stepIndex: 11,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_consume_ttl',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r13-cons-ttl'],
        observedEvidenceById: makeEvidenceMap([
          { evidenceId: 'obs:r13-cons-ttl', stepIndex: 11, obstacleContextTag: 'goal_r13_consume_ttl', elementNames: ['ConsoleA'] },
        ]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r13-cons-ttl'], confidence: 0.95 }],
    })
    expect(consumeTtlAuth.queryResult?.ok).toBe(true)
    advanceMsDuringHostLeakGuard = 65_000
    const expiredConsumeRes = r13TtlSup.permitGate.consumeOutboundPermit({
      permit: consumeTtlAuth.queryResult!.permit!,
      request: consumeTtlAuth.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 11,
    })
    advanceMsDuringHostLeakGuard = 0
    expect(expiredConsumeRes).toEqual({ ok: false, reason: 'permit_expired' })
    expect(r13TtlSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // Non-expiring callback delay (`+25_000ms` <= `60_000ms`) anchors `inFlightExpiresAtWallMs` to fresh post-callback `commitWallMs`:
    r13WallMs = 3_000_000
    registerExhaustedProbesOnSandbox({ supervisor: r13TtlSup, targetObstacleId: 'goal_r13_anchor_ttl', stepIndex: 12 })
    const anchorAuth = r13TtlSup.authorizeAndIssuePermit({
      requestId: 'req-r13-anchor-ttl',
      escalation: {
        stepIndex: 12,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_anchor_ttl',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r13-anc-ttl'],
        observedEvidenceById: makeEvidenceMap([
          { evidenceId: 'obs:r13-anc-ttl', stepIndex: 12, obstacleContextTag: 'goal_r13_anchor_ttl', elementNames: ['ConsoleA'] },
        ]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r13-anc-ttl'], confidence: 0.95 }],
    })
    advanceMsDuringHostLeakGuard = 25_000 // `commitWallMs = 3_025_000` -> `inFlightExpiresAtWallMs = 3_085_000`
    const anchoredConsumed = r13TtlSup.permitGate.consumeOutboundPermit({
      permit: anchorAuth.queryResult!.permit!,
      request: anchorAuth.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 12,
    })
    advanceMsDuringHostLeakGuard = 0
    expect(anchoredConsumed.ok).toBe(true)
    r13WallMs = 3_075_000 // Past `3_000_000 + 60_000`, but still `<= 3_085_000`!
    expect(r13TtlSup.sandbox.getActiveConcurrencyCount()).toBe(1)
    const anchoredSettled = r13TtlSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: anchoredConsumed.ok ? anchoredConsumed.canonicalRequest : anchorAuth.queryResult!.request!,
      executionToken: anchoredConsumed.ok ? anchoredConsumed.executionToken : '',
      responseTimelineId: 'tl-primary',
      responseTimelineEpoch: 1,
      currentStep: 12,
      rawDocuments: [],
      candidateDrafts: [],
    })
    expect(anchoredSettled.receipt.status).toBe('no_actionable_hypothesis')
    expect(anchoredSettled.settlement).toEqual({ permitTerminated: true, slotReleased: true })

    // (1c) Mailbox `ingestExternalEvidenceWithSettlement` expires during successful `mailboxBatchCandidateHook`:
    r13WallMs = 4_000_000
    const mboxTtlAff = makeR13Affordance('goal_r13_mbox_ttl')
    registerExhaustedProbesOnSandbox({ supervisor: r13TtlSup, targetObstacleId: 'goal_r13_mbox_ttl', stepIndex: 13 })
    const mboxTtlAuth = r13TtlSup.authorizeAndIssuePermit({
      requestId: 'req-r13-mbox-ttl',
      escalation: {
        stepIndex: 13,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_mbox_ttl',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r13-mb-ttl'],
        observedEvidenceById: makeEvidenceMap([
          { evidenceId: 'obs:r13-mb-ttl', stepIndex: 13, obstacleContextTag: 'goal_r13_mbox_ttl', elementNames: ['ConsoleA'] },
        ]),
        registeredAffordances: [mboxTtlAff],
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r13-mb-ttl'], confidence: 0.95 }],
    })
    const mboxTtlConsumed = r13TtlSup.permitGate.consumeOutboundPermit({
      permit: mboxTtlAuth.queryResult!.permit!,
      request: mboxTtlAuth.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 13,
    })
    expect(mboxTtlConsumed.ok).toBe(true)
    const auditRecordsBeforeExpiredMbox = r13TtlAuditor.listQuarantineAuditRecords().length

    advanceMsDuringMailboxBatchHook = 65_000 // `4_065_000 > inFlightExpiresAtWallMs (4_060_000)`
    const expiredMboxRes = r13TtlSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: mboxTtlConsumed.ok ? mboxTtlConsumed.canonicalRequest : mboxTtlAuth.queryResult!.request!,
      executionToken: mboxTtlConsumed.ok ? mboxTtlConsumed.executionToken : '',
      responseTimelineId: 'tl-primary',
      responseTimelineEpoch: 1,
      currentStep: 13,
      rawDocuments: [{ sourceId: 'doc-ttl', title: 'ConsoleA Guide', bodyText: 'Click ConsoleA to unlock DoorMechanismB.' }],
      candidateDrafts: [
        {
          claim: 'Click ConsoleA to unlock cap_goal_r13_mbox_ttl',
          proposedProbe: 'click ConsoleA',
          probeContract: mboxTtlAff.probeContract,
          preconditions: mboxTtlAff.preconditions,
          expectedObservableSignal: mboxTtlAff.expectedObservableSignal,
          falsificationSignals: mboxTtlAff.falsificationSignals,
        },
      ],
    })
    advanceMsDuringMailboxBatchHook = 0
    expect(expiredMboxRes.receipt.status).toBe('skipped')
    expect(expiredMboxRes.receipt.skippedReason).toBe('permit_expired')
    expect(expiredMboxRes.receipt.hypothesisIds).toEqual([])
    expect(expiredMboxRes.settlement).toEqual({ permitTerminated: true, slotReleased: true })
    expect(r13TtlSup.sandbox.listWorldlineHypotheses()).toEqual([])
    expect(r13TtlAuditor.listQuarantineAuditRecords()).toHaveLength(auditRecordsBeforeExpiredMbox)

    // -------------------------------------------------------------------------
    // Row 2 (P0-01-A): Standalone read-only query `clockMs()` attempting `onCheckpointRestore`
    // and direct-return mutations -> blocked by `inReadOnlyQueryDepth`, worldline & slots unchanged!
    // -------------------------------------------------------------------------
    let queryClockAttackArmed = false
    const queryClockBlockedResults: string[] = []
    let r13QuerySupRef!: EpistemicSupervisor
    let activeQueryTicketId = ''
    let activeQueryPermitRef!: NonNullable<ReturnType<EpistemicSupervisor['authorizeAndIssuePermit']>['queryResult']>
    const { supervisor: r13QuerySup } = createEpistemicSupervisorWithAuditor({
      initialStep: 20,
      clockMs: () => {
        if (queryClockAttackArmed) {
          try {
            r13QuerySupRef.sandbox.onCheckpointRestore(2, 'tl-hijack', 5)
          }
          catch {
            queryClockBlockedResults.push('restore_blocked')
          }
          if (!r13QuerySupRef.cancelAuthorization(activeQueryTicketId))
            queryClockBlockedResults.push('cancel_blocked')
          const cRes = r13QuerySupRef.permitGate.consumeOutboundPermit({
            permit: activeQueryPermitRef.permit!,
            request: activeQueryPermitRef.request!,
            expectedCapability: 'epistemic.search',
            currentStep: 20,
          })
          if (!cRes.ok && cRes.reason === 'permit_already_consumed_or_revoked')
            queryClockBlockedResults.push('consume_blocked')
          if (!r13QuerySupRef.permitGate.abandonUnconsumedPermit({ permitId: activeQueryPermitRef.permit!.permitId, requestId: activeQueryPermitRef.request!.requestId, reason: 'reentrant_query_attack' }))
            queryClockBlockedResults.push('abandon_blocked')
          if (!r13QuerySupRef.permitGate.releaseAbortedOutboundPermit({ permitId: activeQueryPermitRef.permit!.permitId, requestId: activeQueryPermitRef.request!.requestId, executionToken: 'tok', reason: 'reentrant_query_attack' }))
            queryClockBlockedResults.push('release_blocked')
        }
        return 5_000_000
      },
    })
    r13QuerySupRef = r13QuerySup
    registerExhaustedProbesOnSandbox({ supervisor: r13QuerySup, targetObstacleId: 'goal_r13_query_lock', stepIndex: 20 })
    const queryLockAuth = r13QuerySup.authorizeAndIssuePermit({
      requestId: 'req-r13-query-lock',
      escalation: {
        stepIndex: 20,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_query_lock',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r13-ql'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r13-ql', stepIndex: 20, obstacleContextTag: 'goal_r13_query_lock', elementNames: ['ConsoleA'], texts: ['goal_r13_query_lock DoorMechanismB'] }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_dialogue', evidenceRefs: ['obs:r13-ql'], confidence: 0.95 }],
    })
    expect(queryLockAuth.escalationDecision.authorized).toBe(true)
    expect(queryLockAuth.queryResult?.ok).toBe(true)
    activeQueryTicketId = queryLockAuth.escalationDecision.authorizationTicketId!
    activeQueryPermitRef = queryLockAuth.queryResult!
    queryClockAttackArmed = true
    expect(r13QuerySup.sandbox.getActiveConcurrencyCount()).toBe(1)
    expect([...r13QuerySup.sandbox.getInFlightFingerprints()]).toEqual([queryLockAuth.escalationDecision.semanticFingerprint])
    expect(r13QuerySup.sandbox.hasInFlightForFingerprint(queryLockAuth.escalationDecision.semanticFingerprint)).toBe(true)
    queryClockAttackArmed = false
    expect(queryClockBlockedResults.length).toBeGreaterThanOrEqual(15)
    expect(r13QuerySup.sandbox.getTimelineId()).toBe('tl-primary')
    expect(r13QuerySup.sandbox.getTimelineEpoch()).toBe(1)
    expect(
      r13QuerySup.permitGate.consumeOutboundPermit({
        permit: activeQueryPermitRef.permit!,
        request: activeQueryPermitRef.request!,
        expectedCapability: 'epistemic.search',
        currentStep: 20,
      }).ok,
    ).toBe(true)

    // -------------------------------------------------------------------------
    // Row 3 (P0-01-B): Sibling field getters (`blockedGoalId`, `requestId`, `clockMs`)
    // mutating an already-fetched plain `policy` object CANNOT promote `'off'` or `capabilities: []`!
    // -------------------------------------------------------------------------
    let policyUpgradeFromClockArmed = false
    let activeMutablePolicyRef: EpistemicPolicy | undefined
    const { supervisor: r13PolSup } = createEpistemicSupervisorWithAuditor({
      initialStep: 30,
      clockMs: () => {
        if (policyUpgradeFromClockArmed && activeMutablePolicyRef) {
          ;(activeMutablePolicyRef as { mode: string }).mode = 'on_impasse'
          ;(activeMutablePolicyRef.capabilities as string[]).push('epistemic.search', 'epistemic.consult')
        }
        return 6_000_000
      },
    })
    registerExhaustedProbesOnSandbox({ supervisor: r13PolSup, targetObstacleId: 'goal_r13_pol_order', stepIndex: 30 })
    const polObs = makeEvidenceMap([{ evidenceId: 'obs:r13-pol', stepIndex: 30, obstacleContextTag: 'goal_r13_pol_order' }])

    // (3a) Standalone `detectAndAuthorizeEpistemicEscalation`:
    const mutableOffPolicy1: EpistemicPolicy = {
      ...r13BasePol,
      mode: 'off',
      capabilities: [],
    }
    const standaloneEscObj = {
      stepIndex: 30,
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      policy: mutableOffPolicy1,
      get blockedGoalId(): string {
        ;(mutableOffPolicy1 as { mode: string }).mode = 'on_impasse'
        ;(mutableOffPolicy1.capabilities as string[]).push('epistemic.search')
        return 'goal_r13_pol_order'
      },
      isGoalBlocked: true,
      category: 'unknown_mechanic' as const,
      unresolvedQuestion: 'How does DoorMechanismB open?',
      evidenceRefs: ['obs:r13-pol'],
      observedEvidenceById: polObs,
      attemptedLocalProbes: [
        {
          attemptId: 'lp-r13-1',
          timelineId: 'tl-primary',
          timelineEpoch: 1,
          stepIndex: 30,
          targetObstacleId: 'goal_r13_pol_order',
          probeSignature: 'click:a',
          outcome: 'contradicted' as const,
        },
        {
          attemptId: 'lp-r13-2',
          timelineId: 'tl-primary',
          timelineEpoch: 1,
          stepIndex: 30,
          targetObstacleId: 'goal_r13_pol_order',
          probeSignature: 'click:b',
          outcome: 'contradicted' as const,
        },
      ],
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    }
    const standaloneRes = detectAndAuthorizeEpistemicEscalation(standaloneEscObj)
    expect(standaloneRes.authorized).toBe(false)
    expect(standaloneRes.rejectionReason).toBe('epistemic_policy_off')

    // (3b) `supervisor.detectAndAuthorize` (mutated by both `blockedGoalId` and `clockMs`):
    const mutableOffPolicy2: EpistemicPolicy = {
      ...r13BasePol,
      mode: 'off',
      capabilities: [],
    }
    activeMutablePolicyRef = mutableOffPolicy2
    policyUpgradeFromClockArmed = true
    const supDetRes = r13PolSup.detectAndAuthorize({
      stepIndex: 30,
      policy: mutableOffPolicy2,
      get blockedGoalId(): string {
        ;(mutableOffPolicy2 as { mode: string }).mode = 'on_impasse'
        ;(mutableOffPolicy2.capabilities as string[]).push('epistemic.search')
        return 'goal_r13_pol_order'
      },
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does DoorMechanismB open?',
      evidenceRefs: ['obs:r13-pol'],
      observedEvidenceById: polObs,
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(supDetRes.authorized).toBe(false)
    expect(supDetRes.rejectionReason).toBe('epistemic_policy_off')

    // (3c) `supervisor.authorizeAndIssuePermit` (mutated inside wrapper `requestId` getter, `blockedGoalId` getter, and `clockMs`):
    const mutableOffPolicy3: EpistemicPolicy = {
      ...r13BasePol,
      mode: 'off',
      capabilities: [],
    }
    activeMutablePolicyRef = mutableOffPolicy3
    const supAuthRes = r13PolSup.authorizeAndIssuePermit({
      get requestId(): string {
        ;(mutableOffPolicy3 as { mode: string }).mode = 'on_impasse'
        ;(mutableOffPolicy3.capabilities as string[]).push('epistemic.search')
        return 'req-r13-pol-mut'
      },
      escalation: {
        stepIndex: 30,
        policy: mutableOffPolicy3,
        get blockedGoalId(): string {
          ;(mutableOffPolicy3 as { mode: string }).mode = 'on_impasse'
          ;(mutableOffPolicy3.capabilities as string[]).push('epistemic.search')
          return 'goal_r13_pol_order'
        },
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:r13-pol'],
        observedEvidenceById: polObs,
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r13-pol'], confidence: 0.95 }],
    })
    policyUpgradeFromClockArmed = false
    activeMutablePolicyRef = undefined
    expect(supAuthRes.escalationDecision.authorized).toBe(false)
    expect(supAuthRes.escalationDecision.rejectionReason).toBe('epistemic_policy_off')
    expect(supAuthRes.queryResult).toBeUndefined()
    expect(r13PolSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // -------------------------------------------------------------------------
    // Row 4 (P0-02-A): Shared object referenced multiple times across/within observation fields
    // executes every source getter AT MOST ONCE (plus exponential diamond DAG node budget cap)!
    // -------------------------------------------------------------------------
    const { supervisor: r13DagSup } = createEpistemicSupervisorWithAuditor({ initialStep: 40 })
    let sharedBlockTextReads = 0
    let sharedBlockRegionReads = 0
    const sharedTextBlock = {
      get region(): string {
        sharedBlockRegionReads += 1
        return sharedBlockRegionReads === 1 ? 'hud' : 'corrupted_region'
      },
      get text(): string {
        sharedBlockTextReads += 1
        return sharedBlockTextReads === 1 ? 'DoorMechanismB unsealed' : 'DoorMechanismB jammed'
      },
    }

    let sharedEntityAttrReads = 0
    const sharedStateLeaf = {
      get gateOpen(): boolean {
        sharedEntityAttrReads += 1
        return sharedEntityAttrReads === 1
      },
    }

    let evRefElemReads = 0
    const singleReadEvRefs: string[] = []
    Object.defineProperty(singleReadEvRefs, '0', {
      enumerable: true,
      get(): string {
        evRefElemReads += 1
        return 'ev:r13-shared-1'
      },
    })

    const recordedSharedObs = r13DagSup.sandbox.recordTrustedObservation({
      observationId: 'obs-r13-shared-1',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 40,
      evidenceRefs: singleReadEvRefs,
      unlockedCapabilities: singleReadEvRefs,
      observation: {
        ...makeMockObservation({ id: 'obs-r13-shared-1', hash: 'h-r13-s1' }),
        visibleTextBlocks: [sharedTextBlock, sharedTextBlock],
      },
      evalState: {
        canonicalScore: 10,
        sharedView: sharedStateLeaf,
      } as unknown as Parameters<typeof r13DagSup.sandbox.recordTrustedObservation>[0]['evalState'],
      entityTable: {
        entities: {
          door: sharedStateLeaf,
        },
      } as unknown as Parameters<typeof r13DagSup.sandbox.recordTrustedObservation>[0]['entityTable'],
    })
    expect(sharedBlockRegionReads).toBe(1)
    expect(sharedBlockTextReads).toBe(1)
    expect(sharedEntityAttrReads).toBe(1)
    expect(evRefElemReads).toBe(1)
    expect(recordedSharedObs.observation.visibleTextBlocks).toEqual([
      { region: 'hud', text: 'DoorMechanismB unsealed' },
      { region: 'hud', text: 'DoorMechanismB unsealed' },
    ])
    expect(recordedSharedObs.unlockedCapabilities).toEqual(['ev:r13-shared-1'])

    // Same single-read guarantee across `recordTrustedProbeOutcomeAndDispatch` (sharing object between `afterObservation` & `dispatch.normalizedArgs`):
    let compositeSharedReads = 0
    const sharedCompositePayload = {
      get slotKey(): string {
        compositeSharedReads += 1
        return compositeSharedReads === 1 ? 'ConsoleA' : 'TamperedSlot'
      },
    }
    r13DagSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'rcpt-r13-shared-comp',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 41,
      beforeObservationId: 'obs-r13-shared-1',
    })
    r13DagSup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-r13-shared-2',
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 41,
        evidenceRefs: ['ev:r13-shared-2'],
        observation: makeMockObservation({ id: 'obs-r13-shared-2', hash: 'h-r13-s2', elementNames: ['ConsoleA'] }),
        entityTable: {
          entities: { active: sharedCompositePayload },
        } as unknown as Parameters<typeof r13DagSup.sandbox.recordTrustedObservation>[0]['entityTable'],
      },
      dispatch: {
        receiptId: 'rcpt-r13-shared-comp',
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 41,
        dispatchedAtStep: 41,
        actionOp: 'click',
        targetRef: 'e1',
        targetLabel: 'ConsoleA',
        dispatched: true,
        normalizedArgs: { payload: sharedCompositePayload } as unknown as Record<string, string | number | boolean>,
        beforeObservationId: 'obs-r13-shared-1',
      },
    })
    expect(compositeSharedReads).toBe(1)

    // 14-level binary diamond DAG (`2^14 > 8192` expanded nodes from 15 objects) MUST reject with `/max_nodes_exceeded/`:
    let diamondNode: Record<string, unknown> = { leaf: 1 }
    for (let level = 0; level < 14; level++)
      diamondNode = { left: diamondNode, right: diamondNode }
    expect(() =>
      r13DagSup.sandbox.recordTrustedObservation({
        observationId: 'obs-r13-diamond-bomb',
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 41,
        evidenceRefs: ['ev:r13-bomb'],
        observation: makeMockObservation({ id: 'obs-r13-diamond-bomb', hash: 'h-r13-bomb' }),
        entityTable: diamondNode as unknown as Parameters<typeof r13DagSup.sandbox.recordTrustedObservation>[0]['entityTable'],
      }),
    ).toThrow(/max_nodes_exceeded/)

    // Shared deep subtree (`height = 10`) reused at depth 6 (`6 + 10 = 16 > maxDepth 14`) MUST reject with `/max_depth_exceeded/`:
    let deepSubtree: Record<string, unknown> = { leaf: 1 }
    for (let level = 0; level < 10; level++)
      deepSubtree = { child: deepSubtree }
    expect(() =>
      r13DagSup.sandbox.recordTrustedObservation({
        observationId: 'obs-r13-depth-reuse-bomb',
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 41,
        evidenceRefs: ['ev:r13-depth-bomb'],
        observation: makeMockObservation({ id: 'obs-r13-depth-reuse-bomb', hash: 'h-r13-depth-bomb' }),
        entityTable: {
          shallowRef: deepSubtree,
          a: { b: { c: { d: { e: { f: deepSubtree } } } } },
        } as unknown as Parameters<typeof r13DagSup.sandbox.recordTrustedObservation>[0]['entityTable'],
      }),
    ).toThrow(/max_depth_exceeded/)

    // -------------------------------------------------------------------------
    // Row 5 (P1-08): `canPromoteToPersistentMemory` blocks ALL direct-return re-entrant
    // entrypoints (`cancelAuthorization`, `consumeOutboundPermit`, `abandonUnconsumedPermit`,
    // `releaseAbortedOutboundPermit`, nested `canPromoteToPersistentMemory`) AND non-boolean truthy returns!
    // -------------------------------------------------------------------------
    const { supervisor: r13PromoSup } = createEpistemicSupervisorWithAuditor({ initialStep: 50 })
    const promoGoal = 'goal_r13_promo'
    const promoAff = makeR13Affordance(promoGoal)
    registerExhaustedProbesOnSandbox({ supervisor: r13PromoSup, targetObstacleId: promoGoal, stepIndex: 50 })
    const promoAuth = r13PromoSup.authorizeAndIssuePermit({
      requestId: 'req-r13-promo',
      escalation: {
        stepIndex: 50,
        policy: r13BasePol,
        blockedGoalId: promoGoal,
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:r13-pr'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r13-pr', stepIndex: 50, obstacleContextTag: promoGoal, elementNames: ['ConsoleA'] }]),
        registeredAffordances: [promoAff],
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r13-pr'], confidence: 0.95 }],
    })
    const promoConsumed = r13PromoSup.permitGate.consumeOutboundPermit({
      permit: promoAuth.queryResult!.permit!,
      request: promoAuth.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 50,
    })
    expect(promoConsumed.ok).toBe(true)
    const promoIngested = r13PromoSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: promoConsumed.ok ? promoConsumed.canonicalRequest : promoAuth.queryResult!.request!,
      executionToken: promoConsumed.ok ? promoConsumed.executionToken : '',
      responseTimelineId: 'tl-primary',
      responseTimelineEpoch: 1,
      currentStep: 50,
      rawDocuments: [],
      candidateDrafts: [
        {
          claim: `Click ConsoleA to unlock cap_${promoGoal}`,
          proposedProbe: 'click ConsoleA',
          probeContract: promoAff.probeContract,
          preconditions: promoAff.preconditions,
          expectedObservableSignal: promoAff.expectedObservableSignal,
          falsificationSignals: promoAff.falsificationSignals,
        },
      ],
    })
    const promoHypId = promoIngested.receipt.hypothesisIds[0]!
    r13PromoSup.sandbox.recordTrustedObservation({
      observationId: 'obs-r13-pr-before',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 51,
      evidenceRefs: ['ev:r13-pr-b'],
      observation: makeMockObservation({ id: 'obs-r13-pr-before', hash: 'h-pr-b', elementNames: ['ConsoleA'] }),
      unlockedCapabilities: [],
    })
    r13PromoSup.sandbox.beginTrustedProbeDispatch({
      receiptId: 'rcpt-r13-pr-1',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 51,
      beforeObservationId: 'obs-r13-pr-before',
    })
    r13PromoSup.sandbox.recordTrustedProbeOutcomeAndDispatch({
      afterObservation: {
        observationId: 'obs-r13-pr-after',
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 51,
        evidenceRefs: ['ev:r13-pr-a'],
        observation: makeMockObservation({ id: 'obs-r13-pr-after', hash: 'h-pr-a', elementNames: ['ConsoleA'] }),
        unlockedCapabilities: [`cap_${promoGoal}`],
      },
      dispatch: {
        receiptId: 'rcpt-r13-pr-1',
        timelineId: 'tl-primary',
        timelineEpoch: 1,
        stepIndex: 51,
        dispatchedAtStep: 51,
        actionOp: 'click',
        targetRef: 'e1',
        targetLabel: 'ConsoleA',
        dispatched: true,
        beforeObservationId: 'obs-r13-pr-before',
      },
    })
    r13PromoSup.sandbox.recordTrustedRecoveryEvent({
      eventId: 'rec-r13-pr-r3',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: 51,
      incidentId: promoAuth.escalationDecision.incident!.incidentId,
      grade: 'R3',
      blockedGoalId: promoGoal,
      impasseFingerprint: promoAuth.escalationDecision.semanticFingerprint,
    })
    const prVerified = r13PromoSup.sandbox.evaluateHypothesisStep({
      hypothesisId: promoHypId,
      currentStep: 51,
      timelineEpoch: 1,
      dispatchReceiptId: 'rcpt-r13-pr-1',
      blockedObstacleResolved: true,
      resolvedGoalIds: [promoGoal],
      resolvedImpasseFingerprints: [promoAuth.escalationDecision.semanticFingerprint],
      recoveryEventId: 'rec-r13-pr-r3',
    })
    expect(prVerified.nextStatus).toBe('verified')

    // Switch timeline epoch so `crossTimelineApplicabilityVerified` is invoked:
    r13PromoSup.sandbox.onCheckpointRestore(2, 'tl-fork-r13', 51)
    const r13Provenance = deriveKnowledgeProvenance({
      parents: [
        {
          origin: 'verified_external_learning',
          derivedFrom: [promoHypId],
          ancestors: [{ id: promoHypId, kind: 'external_hypothesis' }],
          verificationProofIds: [prVerified.proof!.proofId],
        },
      ],
      requestedOrigin: 'verified_external_learning',
    })

    for (const directReentrantAttempt of [
      () => { r13PromoSup.cancelAuthorization('auth-tkt-reentrant') },
      () => {
        r13PromoSup.permitGate.consumeOutboundPermit({
          permit: promoAuth.queryResult!.permit!,
          request: promoAuth.queryResult!.request!,
          expectedCapability: 'epistemic.search',
          currentStep: 51,
        })
      },
      () => { r13PromoSup.permitGate.abandonUnconsumedPermit({ permitId: 'p', requestId: 'r', reason: 'reentrant_promo' }) },
      () => { r13PromoSup.permitGate.releaseAbortedOutboundPermit({ permitId: 'p', requestId: 'r', executionToken: 't', reason: 'reentrant_promo' }) },
      () => { r13PromoSup.sandbox.canPromoteToPersistentMemory(r13Provenance, { crossTimelineApplicabilityVerified: () => true }) },
    ]) {
      expect(
        r13PromoSup.sandbox.canPromoteToPersistentMemory(r13Provenance, {
          crossTimelineApplicabilityVerified: () => {
            directReentrantAttempt()
            return true
          },
        }),
      ).toBe(false)
    }

    // Re-entrant call inside `options.crossTimelineApplicabilityVerified` getter BEFORE callback executes -> rejected (`false`):
    const poisonedPromoOpts = {} as Parameters<typeof r13PromoSup.sandbox.canPromoteToPersistentMemory>[1]
    Object.defineProperty(poisonedPromoOpts!, 'crossTimelineApplicabilityVerified', {
      enumerable: true,
      get() {
        r13PromoSup.cancelAuthorization('auth-tkt-reentrant')
        return () => true
      },
    })
    expect(r13PromoSup.sandbox.canPromoteToPersistentMemory(r13Provenance, poisonedPromoOpts)).toBe(false)

    // Non-boolean truthy callback returns (`1`, `'yes'`) -> rejected (`false`):
    expect(
      r13PromoSup.sandbox.canPromoteToPersistentMemory(r13Provenance, {
        crossTimelineApplicabilityVerified: () => 1 as unknown as boolean,
      }),
    ).toBe(false)
    expect(
      r13PromoSup.sandbox.canPromoteToPersistentMemory(r13Provenance, {
        crossTimelineApplicabilityVerified: () => 'yes' as unknown as boolean,
      }),
    ).toBe(false)

    // Clean strict `true` callback -> succeeds (`true`):
    expect(
      r13PromoSup.sandbox.canPromoteToPersistentMemory(r13Provenance, {
        crossTimelineApplicabilityVerified: () => true,
      }),
    ).toBe(true)

    // -------------------------------------------------------------------------
    // Row 6 (P1-06-A) & Row 13 (P2-A):
    // - Throwing `attachingVisualEvidence` getter on a visual-permitted & visual-registered permit fails closed
    //   and revokes ONLY the verified owner;
    // - Throwing `hostLeakGuard` revokes ONLY the verified owner;
    // - Sibling expired slot is NOT mutated/reclaimed when prep or `hostLeakGuard` fails!
    // -------------------------------------------------------------------------
    let p2aWallMs = 7_000_000
    let throwInsideHostLeakGuard: 'none' | 'error' | 'undefined' = 'none'
    const { supervisor: r13P2aSup } = createEpistemicSupervisorWithAuditor({
      initialStep: 60,
      clockMs: () => p2aWallMs,
      hostLeakGuard: {
        findMatchedForbiddenToken: () => {
          if (throwInsideHostLeakGuard === 'error')
            throw new Error('Synthetic hostLeakGuard explosion')
          if (throwInsideHostLeakGuard === 'undefined')
            // eslint-disable-next-line no-throw-literal
            throw undefined
          return undefined
        },
      },
    })

    // Issue Sibling Permit S at `7_000_000` (`unconsumedExpiresAtWallMs = 7_060_000`):
    registerExhaustedProbesOnSandbox({ supervisor: r13P2aSup, targetObstacleId: 'goal_r13_p2a_sib', stepIndex: 60 })
    const p2aSib = r13P2aSup.authorizeAndIssuePermit({
      requestId: 'req-r13-p2a-sib',
      escalation: {
        stepIndex: 60,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_p2a_sib',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:r13-p2a-sib'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r13-p2a-sib', stepIndex: 60, obstacleContextTag: 'goal_r13_p2a_sib' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r13-p2a-sib'], confidence: 0.95 }],
    })

    // At `7_050_000`, issue Visual Permit V, Guard Permit H, and Two-Stage Ticket T (`unconsumedExpiresAtWallMs = 7_110_000`):
    p2aWallMs = 7_050_000
    const visCropDigest = `vcrop-sha256:${'a'.repeat(64)}`
    r13P2aSup.sandbox.recordTrustedVisualCapture({
      captureId: 'cap-r13-p2a-vis',
      sourceObservationId: 'obs:r13-p2a-vis',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      fullViewport: { width: 1280, height: 720 },
      cropRect: { x: 10, y: 10, width: 32, height: 32 },
      pixelSha256: 'b'.repeat(64),
      visualCropDigest: visCropDigest,
    })
    registerExhaustedProbesOnSandbox({ supervisor: r13P2aSup, targetObstacleId: 'goal_r13_p2a_vis', stepIndex: 60 })
    const p2aVis = r13P2aSup.authorizeAndIssuePermit({
      requestId: 'req-r13-p2a-vis',
      escalation: {
        stepIndex: 60,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_p2a_vis',
        isGoalBlocked: true,
        category: 'perception_failure',
        requiresVisualConsultation: true,
        hasMentorAdapter: true,
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r13-p2a-vis'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r13-p2a-vis', stepIndex: 60, obstacleContextTag: 'goal_r13_p2a_vis', elementNames: ['ConsoleA'] }]),
        registeredAffordances: [makeR13Affordance('goal_r13_p2a_vis')],
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r13-p2a-vis'], confidence: 0.95 }],
      visualCropDigest: visCropDigest,
    })

    registerExhaustedProbesOnSandbox({ supervisor: r13P2aSup, targetObstacleId: 'goal_r13_p2a_guard', stepIndex: 60 })
    const p2aGuard = r13P2aSup.authorizeAndIssuePermit({
      requestId: 'req-r13-p2a-guard',
      escalation: {
        stepIndex: 60,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_p2a_guard',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:r13-p2a-guard'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r13-p2a-guard', stepIndex: 60, obstacleContextTag: 'goal_r13_p2a_guard' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r13-p2a-guard'], confidence: 0.95 }],
    })

    registerExhaustedProbesOnSandbox({ supervisor: r13P2aSup, targetObstacleId: 'goal_r13_p2a_guard2', stepIndex: 60 })
    const p2aGuardUndef = r13P2aSup.authorizeAndIssuePermit({
      requestId: 'req-r13-p2a-guard-undef',
      escalation: {
        stepIndex: 60,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_p2a_guard2',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:r13-p2a-guard2'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r13-p2a-guard2', stepIndex: 60, obstacleContextTag: 'goal_r13_p2a_guard2' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r13-p2a-guard2'], confidence: 0.95 }],
    })

    registerExhaustedProbesOnSandbox({ supervisor: r13P2aSup, targetObstacleId: 'goal_r13_p2a_tkt', stepIndex: 60 })
    const p2aTktObs = makeEvidenceMap([{ evidenceId: 'obs:r13-p2a-tkt', stepIndex: 60, obstacleContextTag: 'goal_r13_p2a_tkt' }])
    const p2aTktDec = r13P2aSup.detectAndAuthorize({
      stepIndex: 60,
      policy: r13BasePol,
      blockedGoalId: 'goal_r13_p2a_tkt',
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does DoorMechanismB open?',
      evidenceRefs: ['obs:r13-p2a-tkt'],
      observedEvidenceById: p2aTktObs,
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(p2aTktDec.authorized).toBe(true)

    // Advance clock to `7_070_000` so Sibling S (`7_060_000`) is expired in preview, while V/H/T (`7_110_000`) are live:
    p2aWallMs = 7_070_000

    // (a) Throwing `attachingVisualEvidence` getter on visual-permitted V:
    const throwingVisConsumeParams = {
      permit: p2aVis.queryResult!.permit!,
      request: p2aVis.queryResult!.request!,
      expectedCapability: 'epistemic.consult' as const,
      currentStep: 60,
    }
    Object.defineProperty(throwingVisConsumeParams, 'attachingVisualEvidence', {
      enumerable: true,
      get(): boolean {
        throw new Error('attachingVisualEvidence getter exploded')
      },
    })
    const visThrowRes = r13P2aSup.permitGate.consumeOutboundPermit(throwingVisConsumeParams)
    expect(visThrowRes).toEqual({ ok: false, reason: 'visual_evidence_not_permitted' })
    // V itself was revoked:
    expect(
      r13P2aSup.permitGate.consumeOutboundPermit({
        permit: p2aVis.queryResult!.permit!,
        request: p2aVis.queryResult!.request!,
        expectedCapability: 'epistemic.consult',
        currentStep: 60,
        attachingVisualEvidence: true,
      }).ok,
    ).toBe(false)

    // (b) Throwing `hostLeakGuard` (both `Error` and `throw undefined`) on Guard Permits H & H2:
    throwInsideHostLeakGuard = 'error'
    const guardThrowRes = r13P2aSup.permitGate.consumeOutboundPermit({
      permit: p2aGuard.queryResult!.permit!,
      request: p2aGuard.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 60,
    })
    throwInsideHostLeakGuard = 'none'
    expect(guardThrowRes).toEqual({ ok: false, reason: 'egress_privacy_violation' })
    expect(
      r13P2aSup.permitGate.consumeOutboundPermit({
        permit: p2aGuard.queryResult!.permit!,
        request: p2aGuard.queryResult!.request!,
        expectedCapability: 'epistemic.search',
        currentStep: 60,
      }).ok,
    ).toBe(false)

    throwInsideHostLeakGuard = 'undefined'
    const guardUndefRes = r13P2aSup.permitGate.consumeOutboundPermit({
      permit: p2aGuardUndef.queryResult!.permit!,
      request: p2aGuardUndef.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 60,
    })
    throwInsideHostLeakGuard = 'none'
    expect(guardUndefRes).toEqual({ ok: false, reason: 'egress_privacy_violation' })
    expect(
      r13P2aSup.permitGate.consumeOutboundPermit({
        permit: p2aGuardUndef.queryResult!.permit!,
        request: p2aGuardUndef.queryResult!.request!,
        expectedCapability: 'epistemic.search',
        currentStep: 60,
      }).ok,
    ).toBe(false)

    // (c) Throwing getter during two-stage `buildGroundedQuery` on Ticket T:
    const throwingObsMap: Record<string, TrustedObservedEvidenceRecord> = {}
    Object.defineProperty(throwingObsMap, 'obs:r13-p2a-tkt', {
      enumerable: true,
      get() {
        throw new Error('Two-stage observedEvidenceById getter threw')
      },
    })
    expect(() =>
      r13P2aSup.buildGroundedQuery({
        requestId: 'req-r13-p2a-tkt',
        authorizationTicketId: p2aTktDec.authorizationTicketId!,
        incident: p2aTktDec.incident!,
        observedEvidenceById: throwingObsMap,
        candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r13-p2a-tkt'], confidence: 0.95 }],
      }),
    ).toThrow(/Two-stage observedEvidenceById getter threw/)

    // Proof of `P2-A` zero collateral mutation: rewind `p2aWallMs` to `7_055_000` (`<= 7_060_000`)!
    // Because none of the 3 failed calls ran pre-prep `reclaimExpiredAuthorizations`, Sibling S is STILL intact and consumes cleanly!
    p2aWallMs = 7_055_000
    const sibStillAlive = r13P2aSup.permitGate.consumeOutboundPermit({
      permit: p2aSib.queryResult!.permit!,
      request: p2aSib.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 60,
    })
    expect(sibStillAlive.ok).toBe(true)

    // -------------------------------------------------------------------------
    // Row 7 (P1-02): Content-dedup digest equivalence vs lossless canonical integrity digest
    // (rejects `["A|B"]` vs `["A", "B"]`, `["GateA"]` vs `["gatea"]`, and `["A"]` vs `["A", ""]` in two-stage bind!)
    // -------------------------------------------------------------------------
    const { supervisor: r13DigestSup } = createEpistemicSupervisorWithAuditor({ initialStep: 70 })
    const integrityCollisionPairs: ReadonlyArray<{
      readonly origTexts: readonly string[]
      readonly tamperedTexts: readonly string[]
    }> = [
      { origTexts: ['DoorMechanismB|ConsoleA'], tamperedTexts: ['DoorMechanismB', 'ConsoleA'] },
      { origTexts: ['DoorMechanismB GateA'], tamperedTexts: ['doormechanismb gatea'] },
      { origTexts: ['DoorMechanismB'], tamperedTexts: ['DoorMechanismB', ''] },
    ]
    for (const [idx, pair] of integrityCollisionPairs.entries()) {
      const step = 70 + idx
      const goalId = `goal_r13_integrity_${idx}`
      const obsId = `obs:r13-int-${idx}`
      registerExhaustedProbesOnSandbox({ supervisor: r13DigestSup, targetObstacleId: goalId, stepIndex: step })
      const origRec: TrustedObservedEvidenceRecord = {
        ...createTrustedObservedEvidenceFromSurface(
          makeMockObservation({ id: obsId, hash: `h-int-${idx}`, texts: [...pair.origTexts] }),
          { evidenceId: obsId, timelineId: 'tl-primary', timelineEpoch: 1, stepIndex: step, obstacleContextTag: goalId },
        ),
        visibleTexts: [...pair.origTexts],
      }
      const tamperedRec: TrustedObservedEvidenceRecord = {
        ...origRec,
        visibleTexts: [...pair.tamperedTexts],
      }
      expect(computeObservationContentDigest(origRec)).toBe(computeObservationContentDigest(tamperedRec))
      expect(computeObservationIntegrityDigest(origRec)).not.toBe(computeObservationIntegrityDigest(tamperedRec))

      const dec = r13DigestSup.detectAndAuthorize({
        stepIndex: step,
        policy: r13BasePol,
        blockedGoalId: goalId,
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: [obsId],
        observedEvidenceById: { [obsId]: origRec },
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      })
      expect(dec.authorized).toBe(true)
      const bindTampered = r13DigestSup.buildGroundedQuery({
        requestId: `req-r13-int-${idx}`,
        authorizationTicketId: dec.authorizationTicketId!,
        incident: dec.incident!,
        observedEvidenceById: { [obsId]: tamperedRec },
        candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_dialogue', evidenceRefs: [obsId], confidence: 0.95 }],
      })
      expect(bindTampered.ok).toBe(false)
      expect(bindTampered.failureReason).toBe('authorized_snapshot_tampered')
    }

    // -------------------------------------------------------------------------
    // Row 8 (P1-Mailbox): Single-read bounded `rawDocuments` & `candidateDrafts` getters
    // + expired `in_flight_outbound` slot with wrong `executionToken` consistency (`slotReleased: false` === untouched slot)!
    // -------------------------------------------------------------------------
    let mboxPlanWallMs = 8_000_000
    const { supervisor: r13MboxSup } = createEpistemicSupervisorWithAuditor({
      initialStep: 80,
      clockMs: () => mboxPlanWallMs,
    })
    registerExhaustedProbesOnSandbox({ supervisor: r13MboxSup, targetObstacleId: 'goal_r13_mbox_arr', stepIndex: 80 })
    const mboxArrAuth = r13MboxSup.authorizeAndIssuePermit({
      requestId: 'req-r13-mbox-arr',
      escalation: {
        stepIndex: 80,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_mbox_arr',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:r13-mba'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r13-mba', stepIndex: 80, obstacleContextTag: 'goal_r13_mbox_arr' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r13-mba'], confidence: 0.95 }],
    })
    const mboxArrConsumed = r13MboxSup.permitGate.consumeOutboundPermit({
      permit: mboxArrAuth.queryResult!.permit!,
      request: mboxArrAuth.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 80,
    })
    expect(mboxArrConsumed.ok).toBe(true)

    // Oversized 33-element `candidateDrafts` array rejected BEFORE reading element `[0]`:
    let elemZeroReads = 0
    const oversizedDrafts = Array.from({ length: 33 }, () => ({}))
    Object.defineProperty(oversizedDrafts, '0', {
      enumerable: true,
      get() {
        elemZeroReads += 1
        throw new Error('Element 0 should never be accessed when length > 32')
      },
    })
    expect(() =>
      r13MboxSup.quarantine.ingestExternalEvidenceWithSettlement({
        request: mboxArrConsumed.ok ? mboxArrConsumed.canonicalRequest : mboxArrAuth.queryResult!.request!,
        executionToken: mboxArrConsumed.ok ? mboxArrConsumed.executionToken : '',
        responseTimelineId: 'tl-primary',
        responseTimelineEpoch: 1,
        currentStep: 80,
        candidateDrafts: oversizedDrafts as unknown as ExternalHypothesisCandidateDraft[],
      }),
    ).toThrow(/exceeds maximum bounded length \(32\)/)
    expect(elemZeroReads).toBe(0)

    // Flipping `rawDocuments` & `candidateDrafts` getters read `=== 1` time each:
    let rawDocsPropReads = 0
    let candidateDraftsPropReads = 0
    const singleReadIngestParams = {
      request: mboxArrConsumed.ok ? mboxArrConsumed.canonicalRequest : mboxArrAuth.queryResult!.request!,
      executionToken: mboxArrConsumed.ok ? mboxArrConsumed.executionToken : '',
      responseTimelineId: 'tl-primary',
      responseTimelineEpoch: 1,
      currentStep: 80,
    } as Parameters<typeof r13MboxSup.quarantine.ingestExternalEvidenceWithSettlement>[0]
    Object.defineProperties(singleReadIngestParams, {
      rawDocuments: {
        enumerable: true,
        get() {
          rawDocsPropReads += 1
          if (rawDocsPropReads > 1)
            throw new Error('rawDocuments read a second time')
          return [{ sourceId: 'doc-1', title: 'Guide', bodyText: 'DoorMechanismB overview.' }]
        },
      },
      candidateDrafts: {
        enumerable: true,
        get() {
          candidateDraftsPropReads += 1
          if (candidateDraftsPropReads > 1)
            throw new Error('candidateDrafts read a second time')
          return []
        },
      },
    })
    const arrFlipOut = r13MboxSup.quarantine.ingestExternalEvidenceWithSettlement(singleReadIngestParams)
    expect(rawDocsPropReads).toBe(1)
    expect(candidateDraftsPropReads).toBe(1)
    expect(arrFlipOut.settlement).toEqual({ permitTerminated: true, slotReleased: true })

    // Expired `in_flight_outbound` slot + wrong `executionToken` consistency:
    mboxPlanWallMs = 9_000_000
    registerExhaustedProbesOnSandbox({ supervisor: r13MboxSup, targetObstacleId: 'goal_r13_mbox_tok_exp', stepIndex: 81 })
    const tokExpAuth = r13MboxSup.authorizeAndIssuePermit({
      requestId: 'req-r13-mbox-tok-exp',
      escalation: {
        stepIndex: 81,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_mbox_tok_exp',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:r13-mte'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r13-mte', stepIndex: 81, obstacleContextTag: 'goal_r13_mbox_tok_exp' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r13-mte'], confidence: 0.95 }],
    })
    const tokExpConsumed = r13MboxSup.permitGate.consumeOutboundPermit({
      permit: tokExpAuth.queryResult!.permit!,
      request: tokExpAuth.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 81,
    })
    expect(tokExpConsumed.ok).toBe(true)

    mboxPlanWallMs = 9_070_000 // Past `9_060_000` expiry!
    const forgedTokOnExpired = r13MboxSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: tokExpConsumed.ok ? tokExpConsumed.canonicalRequest : tokExpAuth.queryResult!.request!,
      executionToken: 'exec-tok-forged-unauthenticated',
      responseTimelineId: 'tl-primary',
      responseTimelineEpoch: 1,
      currentStep: 81,
    })
    expect(forgedTokOnExpired.receipt.status).toBe('skipped')
    expect(forgedTokOnExpired.receipt.skippedReason).toBe('execution_token_mismatch')
    expect(forgedTokOnExpired.settlement).toEqual({ permitTerminated: false, slotReleased: false })

    // Rewind clock to `9_050_000` to prove the unauthenticated call did NOT terminate the slot behind `slotReleased: false`:
    mboxPlanWallMs = 9_050_000
    expect(r13MboxSup.sandbox.getActiveConcurrencyCount()).toBe(1)

    // Advance back to `9_070_000` and deliver with the authentic `executionToken` -> cleanly expires & releases `{ true, true }`:
    mboxPlanWallMs = 9_070_000
    const authenticExpired = r13MboxSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: tokExpConsumed.ok ? tokExpConsumed.canonicalRequest : tokExpAuth.queryResult!.request!,
      executionToken: tokExpConsumed.ok ? tokExpConsumed.executionToken : '',
      responseTimelineId: 'tl-primary',
      responseTimelineEpoch: 1,
      currentStep: 81,
    })
    expect(authenticExpired.receipt.skippedReason).toBe('permit_expired')
    expect(authenticExpired.settlement).toEqual({ permitTerminated: true, slotReleased: true })
    mboxPlanWallMs = 9_050_000
    expect(r13MboxSup.sandbox.getActiveConcurrencyCount()).toBe(0)

    // -------------------------------------------------------------------------
    // Row 9 (P1-04): `RegisteredObstacleAffordance` requires explicit own array `preconditions`
    // (rejecting missing, `undefined`, prototype-inherited, or non-array `preconditions`)!
    // -------------------------------------------------------------------------
    const validAffTemplate = makeR13Affordance('goal_r13_aff_pre')
    const { preconditions: _omittedPre, ...affWithoutPreconditions } = validAffTemplate
    const protoPreAff = Object.assign(Object.create({ preconditions: [] }), affWithoutPreconditions)
    const undefPreAff = { ...affWithoutPreconditions, preconditions: undefined }
    const nonArrayPreAff = { ...affWithoutPreconditions, preconditions: 'none' }

    for (const badAff of [affWithoutPreconditions, protoPreAff, undefPreAff, nonArrayPreAff]) {
      expect(materializeBoundedRegisteredAffordanceAst(badAff).ok).toBe(false)
      expect(v.safeParse(RegisteredObstacleAffordanceSchema, badAff).success).toBe(false)
    }
    const explicitEmptyPreAff = { ...affWithoutPreconditions, preconditions: [] }
    expect(materializeBoundedRegisteredAffordanceAst(explicitEmptyPreAff).ok).toBe(true)
    expect(v.safeParse(RegisteredObstacleAffordanceSchema, explicitEmptyPreAff).success).toBe(true)

    const { supervisor: r13AffSup } = createEpistemicSupervisorWithAuditor({ initialStep: 90 })
    registerExhaustedProbesOnSandbox({ supervisor: r13AffSup, targetObstacleId: 'goal_r13_aff_pre', stepIndex: 90 })
    const affCheckAuth = r13AffSup.authorizeAndIssuePermit({
      requestId: 'req-r13-aff-pre',
      escalation: {
        stepIndex: 90,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_aff_pre',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:r13-ap'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r13-ap', stepIndex: 90, obstacleContextTag: 'goal_r13_aff_pre', elementNames: ['ConsoleA'] }]),
        registeredAffordances: [
          affWithoutPreconditions as unknown as RegisteredObstacleAffordance,
          protoPreAff as unknown as RegisteredObstacleAffordance,
          undefPreAff as unknown as RegisteredObstacleAffordance,
        ],
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:r13-ap'], confidence: 0.95 }],
    })
    expect(affCheckAuth.queryResult?.request?.registeredAffordances).toEqual([])

    // -------------------------------------------------------------------------
    // Row 11 (P1-Mentor Privacy): Nested serialized quoted config strings (`cfg="{\"service token\":\"plainval\"}"`)
    // blocked in Core `inspectEpistemicRequestEgressPrivacy` and `authorizeAndIssuePermit`!
    // -------------------------------------------------------------------------
    const cleanBaseReq = mboxArrAuth.queryResult!.request!
    for (const secretNestedConstraint of [
      'cfg="{\\"service token\\":\\"plainserviceval\\"}"',
      'outer="inner=\\"{\\\\\\"client secret\\\\\\":\\\\\\"plainsecretval\\\\\\"}\\""',
      'a="b=\\"c=\\\\\\"d=\\\\\\\\\\\\\\"service token\\\\\\\\\\\\\\":\\\\\\\\\\\\\\"val\\\\\\\\\\\\\\"\\\\\\"\\""',
      '"{\\"service token\\":\\"plainval\\"}":1',
      `cfg="{\\"${'g'.repeat(75)} token\\":\\"plainval\\"}"`,
      `cfg="{\\"${'g'.repeat(71)} scene Key\\":\\"town\\"}"`,
      '{\\"provider api key\\":\\"plainval\\"}',
    ]) {
      expect(
        inspectEpistemicRequestEgressPrivacy({
          ...cleanBaseReq,
          knownConstraints: [secretNestedConstraint],
        })?.kind,
      ).toBe('credential_or_email_pii')
    }

    // Benign nested serialized game config keys (`<= 80` chars) remain allowed (`undefined`):
    for (const benignNestedConstraint of [
      'cfg="{\\"scene Key\\":\\"town\\",\\"door Key\\":\\"brass\\"}"',
      `cfg="{\\"${'g'.repeat(70)} scene Key\\":\\"${'w'.repeat(90)}\\"}"`,
    ]) {
      expect(
        inspectEpistemicRequestEgressPrivacy({
          ...cleanBaseReq,
          knownConstraints: [benignNestedConstraint],
        }),
      ).toBeUndefined()
    }

    registerExhaustedProbesOnSandbox({ supervisor: r13AffSup, targetObstacleId: 'goal_r13_nested_priv', stepIndex: 91 })
    const blockedNestedAuth = r13AffSup.authorizeAndIssuePermit({
      requestId: 'req-r13-nested-priv',
      escalation: {
        stepIndex: 91,
        policy: r13BasePol,
        blockedGoalId: 'goal_r13_nested_priv',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does DoorMechanismB open?',
        evidenceRefs: ['obs:r13-np'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:r13-np', stepIndex: 91, obstacleContextTag: 'goal_r13_nested_priv' }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'DoorMechanismB', origin: 'observed_ui', evidenceRefs: ['obs:r13-np'], confidence: 0.95 }],
      knownConstraints: ['cfg="{\\"service token\\":\\"plainserviceval\\"}"'],
    })
    expect(blockedNestedAuth.queryResult?.ok).toBe(false)
    expect(blockedNestedAuth.queryResult?.failureReason).toBe('egress_privacy_violation')

    // -------------------------------------------------------------------------
    // Row 12 (P2-04): Direct calls to `isSafeBoundedSemanticPredicate`,
    // `isStrongVerificationPredicate`, and `isStrongObservableSignal` materialize ONCE
    // and analyze ONLY the materialized plain snapshot!
    // -------------------------------------------------------------------------
    let directSafeKindReads = 0
    let directSafePatReads = 0
    const flipSafeToReDoS = {
      get kind() {
        directSafeKindReads += 1
        return 'text_matches'
      },
      get pattern() {
        directSafePatReads += 1
        return directSafePatReads === 1 ? 'DoorMechanismB' : '/(a+)+$/'
      },
    } as unknown as SemanticPredicate
    expect(isSafeBoundedSemanticPredicate(flipSafeToReDoS)).toBe(true)
    expect(directSafeKindReads).toBe(1)
    expect(directSafePatReads).toBe(1)

    let directStrongKindReads = 0
    let directStrongPatReads = 0
    const flipStrongToWeak = {
      get kind() {
        directStrongKindReads += 1
        return directStrongKindReads === 1 ? 'text_matches' : 'no_active_dialog'
      },
      get pattern() {
        directStrongPatReads += 1
        return directStrongPatReads === 1 ? 'DoorMechanismB' : 'x'
      },
    } as unknown as SemanticPredicate
    expect(isStrongVerificationPredicate(flipStrongToWeak)).toBe(true)
    expect(directStrongKindReads).toBe(1)
    expect(directStrongPatReads).toBe(1)

    let directWeakKindReads = 0
    const flipWeakToStrong = {
      get kind() {
        directWeakKindReads += 1
        return directWeakKindReads === 1 ? 'no_active_dialog' : 'score_increased'
      },
    } as unknown as SemanticPredicate
    expect(isStrongVerificationPredicate(flipWeakToStrong)).toBe(false)
    expect(directWeakKindReads).toBe(1)

    let directSigPredKindReads = 0
    const flipSignal = {
      kind: 'predicate_became_true' as const,
      predicate: {
        get kind() {
          directSigPredKindReads += 1
          return directSigPredKindReads === 1 ? 'text_matches' : 'canonical_progress'
        },
        pattern: 'DoorMechanismB',
      } as unknown as SemanticPredicate,
    }
    expect(isStrongObservableSignal(flipSignal)).toBe(true)
    expect(directSigPredKindReads).toBe(1)
  })

  it('m13-3-final closures: execution token revocation/abort signal (P0-R13-01), plain-text multi-word credentials (P1-R13-02), ID-free Gate-5 content digest (P1-R13-03), unified hypothesis TTL across activation & Gate-5 (P1-R13-04), and post-query atomic permit clock (P2-R13-01)', () => {
    const finalPolicy = resolveEpistemicPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search', 'epistemic.consult'],
      maxConcurrentRequests: 3,
      maxRequestsPerCampaign: 40,
      maxCampaignCost: 40,
      escalationCooldownSteps: 4,
      permitTtlSteps: 4,
      inFlightWatchdogSteps: 4,
      inFlightWatchdogMs: 30_000,
      allowVisualEvidence: true,
    })

    const makeFinalAffordance = (goalId: string): RegisteredObstacleAffordance => ({
      affordanceId: `aff_final_${goalId}`,
      blockedGoalId: goalId,
      probeContract: {
        actionOp: 'click',
        targetRef: 'e1',
        targetNameIncludes: 'ConsoleA',
      },
      preconditions: [{ kind: 'element_present', nameIncludes: 'ConsoleA', enabledOnly: true }],
      expectedObservableSignal: [{ kind: 'capability_unlocked', capabilityKey: `cap_${goalId}` }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'DoorMechanismB jammed' } }],
    })

    // -------------------------------------------------------------------------
    // 1. P0-R13-01: Execution token liveness & AbortSignal on worldline restore and watchdog expiry
    // -------------------------------------------------------------------------
    let tokWallMs = 1_000_000
    const { supervisor: tokSup } = createEpistemicSupervisorWithAuditor({
      initialStep: 10,
      clockMs: () => tokWallMs,
    })

    // (1a) `onCheckpointRestore` immediately marks execution token inactive & aborts signal:
    registerExhaustedProbesOnSandbox({ supervisor: tokSup, targetObstacleId: 'goal_final_tok_restore', stepIndex: 10 })
    const tokRestoreAuth = tokSup.authorizeAndIssuePermit({
      requestId: 'req-final-tok-restore',
      escalation: {
        stepIndex: 10,
        policy: finalPolicy,
        blockedGoalId: 'goal_final_tok_restore',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:final-tr'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:final-tr', stepIndex: 10, obstacleContextTag: 'goal_final_tok_restore', elementNames: ['ConsoleA'] }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:final-tr'], confidence: 0.95 }],
    })
    const tokRestoreCons = tokSup.permitGate.consumeOutboundPermit({
      permit: tokRestoreAuth.queryResult!.permit!,
      request: tokRestoreAuth.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 10,
    })
    expect(tokRestoreCons.ok).toBe(true)
    const restoreToken = tokRestoreCons.ok ? tokRestoreCons.executionToken : ''
    const restoreSignal = tokSup.permitGate.getExecutionAbortSignal(restoreToken)
    expect(restoreSignal).toBeDefined()
    expect(restoreSignal?.aborted).toBe(false)
    expect(tokSup.permitGate.isExecutionTokenActive(restoreToken)).toBe(true)

    tokSup.sandbox.onCheckpointRestore(2, 'tl-restore-final', 10)
    expect(restoreSignal?.aborted).toBe(true)
    expect(tokSup.permitGate.isExecutionTokenActive(restoreToken)).toBe(false)
    expect(tokSup.permitGate.getExecutionAbortSignal(restoreToken)).toBeUndefined()

    // (1b) Watchdog step expiry (`advanceTrustedStep`) AND passive wall-clock expiry:
    registerExhaustedProbesOnSandbox({ supervisor: tokSup, targetObstacleId: 'goal_final_tok_wd', stepIndex: 10 })
    const tokWdAuth = tokSup.authorizeAndIssuePermit({
      requestId: 'req-final-tok-wd',
      escalation: {
        stepIndex: 10,
        policy: finalPolicy,
        blockedGoalId: 'goal_final_tok_wd',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA unseal DoorMechanismB?',
        evidenceRefs: ['obs:final-wd'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:final-wd', stepIndex: 10, timelineId: 'tl-restore-final', timelineEpoch: 2, obstacleContextTag: 'goal_final_tok_wd', elementNames: ['ConsoleA'] }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:final-wd'], confidence: 0.95 }],
    })
    const tokWdCons = tokSup.permitGate.consumeOutboundPermit({
      permit: tokWdAuth.queryResult!.permit!,
      request: tokWdAuth.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 10,
    })
    expect(tokWdCons.ok).toBe(true)
    const wdToken = tokWdCons.ok ? tokWdCons.executionToken : ''
    const wdSignal = tokSup.permitGate.getExecutionAbortSignal(wdToken)
    expect(tokSup.permitGate.isExecutionTokenActive(wdToken)).toBe(true)
    // Passive wall-clock cross (`+35_000 > 30_000`) immediately makes `isExecutionTokenActive` false:
    tokWallMs += 35_000
    expect(tokSup.permitGate.isExecutionTokenActive(wdToken)).toBe(false)
    // Rewind clock and advance step past `inFlightWatchdogSteps` (`+5 > 4`) -> aborts `wdSignal` immediately:
    tokWallMs -= 35_000
    expect(tokSup.permitGate.isExecutionTokenActive(wdToken)).toBe(true)
    tokSup.sandbox.advanceTrustedStep(15)
    expect(wdSignal?.aborted).toBe(true)
    expect(tokSup.permitGate.isExecutionTokenActive(wdToken)).toBe(false)

    // -------------------------------------------------------------------------
    // 2. P1-R13-02: Plain-text multi-word sensitive credential labels vs benign game keys
    // -------------------------------------------------------------------------
    const baseCleanReqFinal = tokRestoreAuth.queryResult!.request!
    for (const badPlaintextLabel of [
      'API Key: plainval',
      'Access Token: plainval',
      'Access Token = mysecret',
      'Secret Key = alpha99',
      'Auth Token: plainval',
      'Client Secret: plainval',
      'Private Key: plainval',
      'Bearer Token: plainval',
      'Provider API Key = plainval',
    ]) {
      expect(
        inspectEpistemicRequestEgressPrivacy({
          ...baseCleanReqFinal,
          knownConstraints: [badPlaintextLabel],
        })?.kind,
      ).toBe('credential_or_email_pii')

      expect(
        inspectEpistemicRequestEgressPrivacy({
          ...baseCleanReqFinal,
          failedProbes: [
            {
              actionSummary: `Entered ${badPlaintextLabel}`,
              expectedEffect: 'door opens',
              observedEffect: 'no change',
              evidenceRefs: ['obs:final-tr'],
            },
          ],
        })?.kind,
      ).toBe('credential_or_email_pii')
    }

    for (const benignGameLabel of [
      'scene key: north_hall',
      'door key = bronze',
      'door key: silver',
      'iron key: 1',
      'master key: chest',
      'The secret door key: bronze',
    ]) {
      expect(
        inspectEpistemicRequestEgressPrivacy({
          ...baseCleanReqFinal,
          knownConstraints: [benignGameLabel],
        }),
      ).toBeUndefined()
    }

    // -------------------------------------------------------------------------
    // 3. P1-R13-03: Gate-5 content digest excludes `evidenceId` while integrity digest keeps it
    // -------------------------------------------------------------------------
    const { supervisor: dedupSup } = createEpistemicSupervisorWithAuditor({ initialStep: 10 })
    const dedupGoal = 'goal_final_dedup'
    registerExhaustedProbesOnSandbox({ supervisor: dedupSup, targetObstacleId: dedupGoal, stepIndex: 10 })

    const frame10Rec = createTrustedObservedEvidenceFromSurface(
      makeMockObservation({ id: 'raw-frame-10', hash: 'same-surface-hash', texts: ['DoorMechanismB sealed by ConsoleA'], elementNames: ['ConsoleA'] }),
      { evidenceId: 'obs:frame-10', timelineId: 'tl-primary', timelineEpoch: 1, stepIndex: 10, obstacleContextTag: dedupGoal },
    )
    const frame20SameContentRec = createTrustedObservedEvidenceFromSurface(
      makeMockObservation({ id: 'raw-frame-20', hash: 'same-surface-hash', texts: ['DoorMechanismB sealed by ConsoleA'], elementNames: ['ConsoleA'] }),
      { evidenceId: 'obs:frame-20', timelineId: 'tl-primary', timelineEpoch: 1, stepIndex: 20, obstacleContextTag: dedupGoal },
    )
    const frame25ChangedContentRec = createTrustedObservedEvidenceFromSurface(
      makeMockObservation({ id: 'raw-frame-25', hash: 'new-surface-hash-25', texts: ['DoorMechanismB glow changed to blue'], elementNames: ['ConsoleA', 'BlueSwitch'] }),
      { evidenceId: 'obs:frame-25', timelineId: 'tl-primary', timelineEpoch: 1, stepIndex: 25, obstacleContextTag: dedupGoal },
    )

    // Content digest ignores `evidenceId` (same content -> same digest), while lossless integrity digest STILL distinguishes them (`P1-02`)!
    expect(computeObservationContentDigest(frame10Rec)).toBe(computeObservationContentDigest(frame20SameContentRec))
    expect(computeObservationIntegrityDigest(frame10Rec)).not.toBe(computeObservationIntegrityDigest(frame20SameContentRec))
    expect(computeObservationContentDigest(frame10Rec)).not.toBe(computeObservationContentDigest(frame25ChangedContentRec))

    const firstDedupAuth = dedupSup.authorizeAndIssuePermit({
      requestId: 'req-final-dedup-1',
      escalation: {
        stepIndex: 10,
        policy: finalPolicy,
        blockedGoalId: dedupGoal,
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:frame-10'],
        observedEvidenceById: { 'obs:frame-10': frame10Rec },
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:frame-10'], confidence: 0.95 }],
    })
    expect(firstDedupAuth.escalationDecision.authorized).toBe(true)
    // Settle first request with zero hypotheses so no active hypothesis blocks Gate 5:
    const firstDedupCons = dedupSup.permitGate.consumeOutboundPermit({
      permit: firstDedupAuth.queryResult!.permit!,
      request: firstDedupAuth.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 10,
    })
    expect(firstDedupCons.ok).toBe(true)
    dedupSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: firstDedupCons.ok ? firstDedupCons.canonicalRequest : firstDedupAuth.queryResult!.request!,
      executionToken: firstDedupCons.ok ? firstDedupCons.executionToken : '',
      responseTimelineId: 'tl-primary',
      responseTimelineEpoch: 1,
      currentStep: 10,
      rawDocuments: [],
      candidateDrafts: [],
    })
    const requestsUsedAfterFirst = dedupSup.sandbox.getCampaignRequestsUsed()
    const costUsedAfterFirst = dedupSup.sandbox.getCampaignCostMicros()

    // After cooldown (`20 - 10 >= 4`), new `evidenceId` with identical obstacle content MUST be rejected by Gate 5 without spending budget!
    const repeatSameContentRes = dedupSup.authorizeAndIssuePermit({
      requestId: 'req-final-dedup-2-repeat',
      escalation: {
        stepIndex: 20,
        policy: finalPolicy,
        blockedGoalId: dedupGoal,
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:frame-20'],
        observedEvidenceById: { 'obs:frame-20': frame20SameContentRec },
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:frame-20'], confidence: 0.95 }],
    })
    expect(repeatSameContentRes.escalationDecision.authorized).toBe(false)
    expect(repeatSameContentRes.escalationDecision.rejectionReason).toBe('duplicate_incident_without_new_evidence')
    expect(dedupSup.sandbox.getCampaignRequestsUsed()).toBe(requestsUsedAfterFirst)
    expect(dedupSup.sandbox.getCampaignCostMicros()).toBe(costUsedAfterFirst)

    // When actual obstacle content changes at step 25, Gate 5 authorizes cleanly:
    const genuinelyChangedRes = dedupSup.authorizeAndIssuePermit({
      requestId: 'req-final-dedup-3-changed',
      escalation: {
        stepIndex: 25,
        policy: finalPolicy,
        blockedGoalId: dedupGoal,
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:frame-25'],
        observedEvidenceById: { 'obs:frame-25': frame25ChangedContentRec },
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'BlueSwitch', origin: 'observed_ui', evidenceRefs: ['obs:frame-25'], confidence: 0.95 }],
    })
    expect(genuinelyChangedRes.escalationDecision.authorized).toBe(true)
    expect(dedupSup.sandbox.getCampaignRequestsUsed()).toBe(requestsUsedAfterFirst + 1)

    // -------------------------------------------------------------------------
    // 4. P1-R13-04: Unified hypothesis TTL enforced in `activateHypothesisForTesting` & Gate-5 preview
    // -------------------------------------------------------------------------
    const { supervisor: ttlHypSup } = createEpistemicSupervisorWithAuditor({ initialStep: 30 })
    const ttlHypGoal = 'goal_final_hyp_ttl'
    const ttlHypAff = makeFinalAffordance(ttlHypGoal)
    registerExhaustedProbesOnSandbox({ supervisor: ttlHypSup, targetObstacleId: ttlHypGoal, stepIndex: 30 })
    const ttlObs30 = makeEvidenceMap([{ evidenceId: 'obs:ttl-30', stepIndex: 30, obstacleContextTag: ttlHypGoal, elementNames: ['ConsoleA'] }])
    const ttlAuth1 = ttlHypSup.authorizeAndIssuePermit({
      requestId: 'req-final-hyp-ttl-1',
      escalation: {
        stepIndex: 30,
        policy: finalPolicy,
        blockedGoalId: ttlHypGoal,
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:ttl-30'],
        observedEvidenceById: ttlObs30,
        registeredAffordances: [ttlHypAff],
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:ttl-30'], confidence: 0.95 }],
    })
    const ttlCons1 = ttlHypSup.permitGate.consumeOutboundPermit({
      permit: ttlAuth1.queryResult!.permit!,
      request: ttlAuth1.queryResult!.request!,
      expectedCapability: 'epistemic.search',
      currentStep: 30,
    })
    expect(ttlCons1.ok).toBe(true)
    const ttlIng1 = ttlHypSup.quarantine.ingestExternalEvidenceWithSettlement({
      request: ttlCons1.ok ? ttlCons1.canonicalRequest : ttlAuth1.queryResult!.request!,
      executionToken: ttlCons1.ok ? ttlCons1.executionToken : '',
      responseTimelineId: 'tl-primary',
      responseTimelineEpoch: 1,
      currentStep: 30,
      rawDocuments: [],
      candidateDrafts: [
        {
          claim: `Click ConsoleA to unlock cap_${ttlHypGoal}`,
          proposedProbe: 'click ConsoleA',
          probeContract: ttlHypAff.probeContract,
          preconditions: ttlHypAff.preconditions,
          expectedObservableSignal: ttlHypAff.expectedObservableSignal,
          falsificationSignals: ttlHypAff.falsificationSignals,
          estimatedStepsToVerificationPoint: 1,
          maximumProbes: 1,
        },
      ],
    })
    const expiredHypId = ttlIng1.receipt.hypothesisIds[0]!
    const expiredHyp = ttlHypSup.sandbox.getHypothesis(expiredHypId)!
    expect(expiredHyp.status).toBe('quarantined')
    const pastTtlStep = expiredHyp.expiresAtStep + 5

    // Advance directly past `expiresAtStep` WITHOUT calling `evaluateHypothesisStep`:
    ttlHypSup.sandbox.recordTrustedObservation({
      observationId: 'obs-ttl-past',
      timelineId: 'tl-primary',
      timelineEpoch: 1,
      stepIndex: pastTtlStep,
      evidenceRefs: ['ev:ttl-past'],
      observation: makeMockObservation({ id: 'obs-ttl-past', hash: 'h-ttl-past', elementNames: ['ConsoleA'] }),
    })

    // (4a) Gate-5 preview MUST NOT be blocked by the stale expired hypothesis (even BEFORE calling `activateHypothesisForTesting`)!
    const ttlObsFresh = makeEvidenceMap([
      { evidenceId: 'obs:ttl-fresh', stepIndex: pastTtlStep, obstacleContextTag: ttlHypGoal, hash: 'h-ttl-fresh', elementNames: ['ConsoleA', 'LeverB'], texts: ['New clue LeverB'] },
    ])
    const reAuthPreview = ttlHypSup.detectAndAuthorize({
      stepIndex: pastTtlStep,
      policy: finalPolicy,
      blockedGoalId: ttlHypGoal,
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'How does LeverB open DoorMechanismB?',
      evidenceRefs: ['obs:ttl-fresh'],
      observedEvidenceById: ttlObsFresh,
      distinctLocalProbes: 2,
      contradictedPredictions: 2,
      localAffordableActionsExhausted: true,
    })
    expect(reAuthPreview.authorized).toBe(true)
    expect(ttlHypSup.cancelAuthorization(reAuthPreview.authorizationTicketId!)).toBe(true)

    // (4b) Direct `activateHypothesisForTesting` on the expired quarantined hypothesis MUST reject (`undefined`) & retire it without Layer B pollution!
    expect(ttlHypSup.sandbox.activateHypothesisForTesting(expiredHypId, { observationId: 'obs-ttl-past' })).toBeUndefined()
    expect(ttlHypSup.sandbox.getHypothesis(expiredHypId)?.status).toBe('falsified')
    expect(ttlHypSup.sandbox.getHypothesis(expiredHypId)?.falsificationReason).toBe('ttl_exhausted')
    expect(ttlHypSup.sandbox.listLayerBFalsifiedHypotheses()).toHaveLength(0)

    // -------------------------------------------------------------------------
    // 5. P2-R13-01: `authorizeAndIssuePermit` anchors unconsumed TTL to post-query commit clock with single `clockMs()` read
    // -------------------------------------------------------------------------
    let p2FinalWallMs = 5_000_000
    let p2FinalClockReads = 0
    const { supervisor: p2FinalSup } = createEpistemicSupervisorWithAuditor({
      initialStep: 40,
      clockMs: () => {
        p2FinalClockReads += 1
        return p2FinalWallMs
      },
      hostLeakGuard: {
        findMatchedForbiddenToken: () => {
          // Simulate slow query privacy check advancing clock by 20s BEFORE commit:
          if (p2FinalWallMs === 5_000_000)
            p2FinalWallMs += 20_000
          return undefined
        },
      },
    })
    registerExhaustedProbesOnSandbox({ supervisor: p2FinalSup, targetObstacleId: 'goal_final_p2_clock', stepIndex: 40 })
    p2FinalClockReads = 0
    const p2Issued = p2FinalSup.authorizeAndIssuePermit({
      requestId: 'req-final-p2-clock',
      escalation: {
        stepIndex: 40,
        policy: finalPolicy,
        blockedGoalId: 'goal_final_p2_clock',
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How does ConsoleA open DoorMechanismB?',
        evidenceRefs: ['obs:final-p2c'],
        observedEvidenceById: makeEvidenceMap([{ evidenceId: 'obs:final-p2c', stepIndex: 40, obstacleContextTag: 'goal_final_p2_clock', elementNames: ['ConsoleA'] }]),
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
      },
      candidateTerms: [{ text: 'ConsoleA', origin: 'observed_ui', evidenceRefs: ['obs:final-p2c'], confidence: 0.95 }],
    })
    expect(p2Issued.queryResult?.ok).toBe(true)
    expect(p2FinalClockReads).toBe(1) // Single `clockMs()` read preserved!
    // Unconsumed TTL (`30_000ms`) was anchored to post-query commit clock `5_020_000` (`expiresAt = 5_050_000`),
    // so at `5_040_000` (past `5_000_000 + 30_000`) consumption STILL succeeds!
    p2FinalWallMs = 5_040_000
    expect(
      p2FinalSup.permitGate.consumeOutboundPermit({
        permit: p2Issued.queryResult!.permit!,
        request: p2Issued.queryResult!.request!,
        expectedCapability: 'epistemic.search',
        currentStep: 40,
      }).ok,
    ).toBe(true)
  })
})
