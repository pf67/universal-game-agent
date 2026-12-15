// Offline contract test. Python sends synthesized JSON over stdin. No tool adapter runs.
import type { EpistemicHypothesis } from '../../../packages/game-agent-core/src/epistemic/epistemic-contracts'
import type { LocalProbeAttemptRecord, TrustedObservedEvidenceRecord } from '../../../packages/game-agent-core/src/epistemic/epistemic-supervisor'

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

import { resolveEpistemicPolicy } from '../../../packages/game-agent-core/src/epistemic/epistemic-contracts'
import {
  createEpistemicSupervisorWithAuditor,
  detectAndAuthorizeEpistemicEscalation,
} from '../../../packages/game-agent-core/src/epistemic/epistemic-supervisor'

interface FollowUp {
  two_hop_authorized: boolean
  gate5: {
    location: string
    blockedGoalId: string
    category: 'unknown_mechanic'
    unresolvedQuestion: string
    attemptedLocalProbes: LocalProbeAttemptRecord[]
    localAffordableActionsExhausted: boolean
    priorCapability: 'epistemic.search'
    settled: boolean
    hypotheses: EpistemicHypothesis[]
    prior: TrustedObservedEvidenceRecord
    current: TrustedObservedEvidenceRecord
    escalationCooldownSteps: number
    requiresVisualConsultation: boolean
    hasMentorAdapter: boolean
    rejectionReason: string | null
  }
}

const samples: FollowUp[] = JSON.parse(readFileSync(0, 'utf8'))
assert.ok(samples.length > 0)
for (const { gate5: trace, two_hop_authorized: authorized } of samples) {
  const { prior, current, blockedGoalId } = trace
  const { supervisor } = createEpistemicSupervisorWithAuditor()
  const { sandbox, permitGate, quarantine } = supervisor
  const policy = resolveEpistemicPolicy({
    mode: 'on_impasse',
    capabilities: ['epistemic.search', 'epistemic.consult'],
    allowVisualEvidence: true,
    escalationCooldownSteps: trace.escalationCooldownSteps,
    maxRequestsPerCampaign: 2,
    maxConcurrentRequests: 1,
  })
  for (const attempt of trace.attemptedLocalProbes)
    sandbox.recordTrustedLocalProbeAttempt(attempt)
  function input(obs: TrustedObservedEvidenceRecord, visual: boolean) {
    return {
      requestId: `req-${obs.stepIndex}`,
      escalation: {
        policy,
        blockedGoalId,
        stepIndex: obs.stepIndex,
        isGoalBlocked: true,
        category: trace.category,
        unresolvedQuestion: trace.unresolvedQuestion,
        evidenceRefs: [obs.evidenceId],
        observedEvidenceById: { [obs.evidenceId]: obs },
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: trace.localAffordableActionsExhausted,
        requiresVisualConsultation: visual,
        hasMentorAdapter: trace.hasMentorAdapter,
      },
      candidateTerms: [{ text: trace.location, origin: 'observed_ui' as const, evidenceRefs: [obs.evidenceId], confidence: 1 }],
    }
  }
  const first = supervisor.authorizeAndIssuePermit(input(prior, false))
  assert.equal(first.escalationDecision.selectedCapability, 'epistemic.search')
  const consumed = permitGate.consumeOutboundPermit({
    permit: first.queryResult!.permit!,
    request: first.queryResult!.request!,
    expectedCapability: trace.priorCapability,
    currentStep: prior.stepIndex,
  })
  assert.ok(consumed.ok)
  const result = quarantine.ingestExternalEvidenceWithSettlement({
    request: consumed.canonicalRequest,
    executionToken: consumed.executionToken,
    currentStep: prior.stepIndex,
    candidateDrafts: [],
    rawDocuments: [],
  })
  assert.equal(result.settlement.slotReleased && result.settlement.permitTerminated, trace.settled)
  assert.deepEqual(sandbox.listWorldlineHypotheses(), trace.hypotheses)
  const second = input(current, trace.requiresVisualConsultation)
  const priorEscalations = sandbox.getPriorEscalations()
  const { escalationDecision: decision, queryResult } = supervisor.authorizeAndIssuePermit(second)
  assert.equal(decision.semanticFingerprint, first.escalationDecision.semanticFingerprint)
  assert.equal(decision.authorized, authorized)
  assert.equal(decision.rejectionReason ?? null, trace.rejectionReason)
  assert.equal(sandbox.getCampaignRequestsUsed(), authorized ? 2 : 1)
  if (!authorized) {
    assert.equal(queryResult?.permit, undefined)
    continue
  }
  assert.equal(queryResult?.permit?.capability, 'epistemic.consult')
  assert.equal(queryResult?.request?.canonicalSearchQuery, trace.location)

  // Reuse the real first-hop ledger and vary only Gate 5's blocking state.
  const replay = {
    ...second.escalation,
    timelineEpoch: sandbox.getTimelineEpoch(),
    priorEscalations,
    attemptedLocalProbes: sandbox.listTrustedLocalProbeAttempts(),
  }
  assert.equal(detectAndAuthorizeEpistemicEscalation(replay).authorized, true)
  for (const status of ['quarantined', 'testing', 'supported', 'verified']) {
    const hypothesis = {
      timelineId: current.timelineId,
      timelineEpoch: current.timelineEpoch,
      incidentId: priorEscalations[0]!.incidentId,
      status,
      expiresAtStep: status === 'verified' ? prior.stepIndex : current.stepIndex,
    } as EpistemicHypothesis
    const denied = detectAndAuthorizeEpistemicEscalation({ ...replay, existingHypotheses: [hypothesis] })
    assert.equal(denied.rejectionReason, 'untested_or_active_hypothesis_exists')
  }
  for (const patch of [{ stepIndex: prior.stepIndex }, { timelineEpoch: 2 }, { obstacleContextTag: 'unrelated' }]) {
    const denied = detectAndAuthorizeEpistemicEscalation({
      ...replay,
      evidenceRefs: [prior.evidenceId, current.evidenceId],
      observedEvidenceById: { [prior.evidenceId]: prior, [current.evidenceId]: { ...current, ...patch } },
    })
    assert.equal(denied.rejectionReason, 'duplicate_incident_without_new_evidence')
  }
}
