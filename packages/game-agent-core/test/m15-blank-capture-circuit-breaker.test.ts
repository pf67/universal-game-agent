import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  EpistemicMentorToolAdapter,
  EpistemicSearchToolAdapter,
  GameValidationProfile,
  PromptRenderMode,
  RegisteredObstacleAffordance,
} from '../src'

import { describe, expect, it, vi } from 'vitest'

import {
  buildAtomicGameAgentPrompt,
  buildEpistemicAdvisoryPromptBlock,
  computeTuningHash,
  createAutonomousCampaignRunPolicy,
  createEpistemicSupervisor,
  createTrustedObservedEvidenceFromSurface,
  DEFAULT_EPISTEMIC_BLANK_CAPTURE_CIRCUIT_THRESHOLD,
  detectAndAuthorizeEpistemicEscalation,
  isBlankCaptureEvidenceRef,
  isBlankCaptureObservation,
  isBlankCaptureSurfaceHash,
  resolveEpistemicSandboxPolicy,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
} from '../src'

function makeBlankObservation(params: {
  step: number
  mode?: 'evidence_tag' | 'legacy_hash' | 'frame_metric' | 'white_stats'
  surfaceHash?: string
  obsId?: string
}): AtomicSurfaceObservation {
  const mode = params.mode ?? 'evidence_tag'
  const surfaceHash = params.surfaceHash
    ?? (mode === 'legacy_hash' ? 'win32-000000' : 'win32-00000000-ffffffff')
  const observationId = params.obsId ?? `obs-blank-s${params.step}`
  return {
    observationId,
    surfaceHash,
    surfaceMode: 'mixed',
    title: 'Sample Window',
    viewport: { width: 1280, height: 720 },
    hasCanvas: true,
    hasActiveDialog: false,
    frameMetrics: {
      frameNumber: params.step,
      meanLuminance: 255,
      isDarkFrame: false,
      ...(mode === 'frame_metric' ? { isBlankFrame: true } : {}),
      perceptualHash: '0000000000000000',
      diffFromStart: 0,
    },
    visibleTextBlocks: [],
    elements: [],
    diffFromPrevious: {
      changed: false,
      addedElements: [],
      removedElements: [],
      changedElements: [],
      addedTextSnippets: [],
      removedTextSnippets: [],
      screenshotChanged: false,
      pixelDiffRatio: 0,
    },
    capturedAt: `2026-12-15T00:00:${String(params.step).padStart(2, '0')}.000Z`,
    evidenceRefs: mode === 'evidence_tag'
      ? [`win32:0x100:${surfaceHash}`, 'win32:capture_backend:printwindow', 'win32:capture_solid_white_blank']
      : [`win32:0x100:${surfaceHash}`, 'win32:capture_backend:printwindow'],
  }
}

function makeNormalObservation(params: {
  step: number
  surfaceHash?: string
  obsId?: string
  changed?: boolean
}): AtomicSurfaceObservation {
  const surfaceHash = params.surfaceHash ?? `win32-a1b2c3d4-${String(params.step).padStart(8, '0')}`
  const observationId = params.obsId ?? `obs-normal-s${params.step}`
  return {
    observationId,
    surfaceHash,
    surfaceMode: 'mixed',
    title: 'Sample Window',
    viewport: { width: 1280, height: 720 },
    hasCanvas: true,
    hasActiveDialog: false,
    frameMetrics: {
      frameNumber: params.step,
      meanLuminance: 128,
      isDarkFrame: false,
      perceptualHash: 'a1b2c3d4e5f60718',
      diffFromStart: 0.25,
    },
    visibleTextBlocks: [
      { region: 'main', text: 'Sealed gate puzzle requires rune key' },
    ],
    elements: [
      {
        ref: 'e1',
        role: 'button',
        tag: 'button',
        name: 'Inspect Gate',
        disabled: false,
        bbox: { x: 120, y: 200, width: 140, height: 40 },
      },
      {
        ref: 'e2',
        role: 'button',
        tag: 'button',
        name: 'Pull Lever',
        disabled: false,
        bbox: { x: 300, y: 200, width: 140, height: 40 },
      },
    ],
    diffFromPrevious: {
      changed: params.changed ?? true,
      addedElements: [],
      removedElements: [],
      changedElements: [],
      addedTextSnippets: [],
      removedTextSnippets: [],
      screenshotChanged: params.changed ?? true,
      pixelDiffRatio: params.changed === false ? 0 : 0.18,
    },
    capturedAt: `2026-12-15T00:01:${String(params.step).padStart(2, '0')}.000Z`,
    evidenceRefs: [`win32:0x100:${surfaceHash}`, 'win32:capture_backend:wgc'],
  }
}

function makeDarkLoadingObservation(step: number): AtomicSurfaceObservation {
  return {
    observationId: `obs-dark-s${step}`,
    surfaceHash: 'win32-00000000-00000000',
    surfaceMode: 'mixed',
    title: 'Sample Window',
    viewport: { width: 1280, height: 720 },
    hasCanvas: true,
    hasActiveDialog: false,
    frameMetrics: {
      frameNumber: step,
      meanLuminance: 0,
      isDarkFrame: true,
      perceptualHash: '0000000000000000',
      diffFromStart: 0,
    },
    visibleTextBlocks: [],
    elements: [],
    capturedAt: `2026-12-15T00:02:${String(step).padStart(2, '0')}.000Z`,
    evidenceRefs: ['win32:0x100:win32-00000000-00000000', 'win32:capture_backend:wgc'],
  }
}

function makeReadyAffordances(blockedGoalId: string): RegisteredObstacleAffordance[] {
  return [
    {
      affordanceId: 'aff:e1',
      blockedGoalId,
      probeContract: { actionOp: 'click', targetRef: 'e1', targetNameIncludes: 'Inspect Gate' },
      preconditions: [],
      expectedObservableSignal: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'unlocked' } }],
      falsificationSignals: [{ kind: 'predicate_became_true', predicate: { kind: 'text_matches', pattern: 'BLOCKED' } }],
    },
  ]
}

describe('m15-blank-circuit: generic blank-capture detection helpers (I2 = 0)', () => {
  it('detects all supported solid-white/blank capture signals while excluding dark loading and normal frames', () => {
    expect(isBlankCaptureEvidenceRef('win32:capture_solid_white_blank')).toBe(true)
    expect(isBlankCaptureEvidenceRef('driver:capture_blank_frame')).toBe(true)
    expect(isBlankCaptureEvidenceRef('win32:capture_backend:wgc')).toBe(false)

    expect(isBlankCaptureSurfaceHash('win32-000000')).toBe(true)
    expect(isBlankCaptureSurfaceHash('WIN32-000000')).toBe(true)
    expect(isBlankCaptureSurfaceHash('win32-a1b2c3d4-12345678')).toBe(false)

    expect(isBlankCaptureObservation(makeBlankObservation({ step: 1, mode: 'evidence_tag' }))).toBe(true)
    expect(isBlankCaptureObservation(makeBlankObservation({ step: 1, mode: 'legacy_hash' }))).toBe(true)
    expect(isBlankCaptureObservation(makeBlankObservation({ step: 1, mode: 'frame_metric' }))).toBe(true)
    expect(isBlankCaptureObservation(makeBlankObservation({ step: 1, mode: 'white_stats' }))).toBe(true)

    expect(isBlankCaptureObservation(makeDarkLoadingObservation(1))).toBe(false)
    expect(isBlankCaptureObservation(makeNormalObservation({ step: 1 }))).toBe(false)
  })
})

describe('m15-blank-circuit: EpistemicSupervisor fail-closed blank-capture circuit breaker', () => {
  const blockedGoalId = 'goal-open-sealed-gate'

  function seedExhaustedLocalProbes(
    supervisor: ReturnType<typeof createEpistemicSupervisor>,
    obsRef: string,
    stepIndex: number,
  ) {
    supervisor.sandbox.recordTrustedLocalProbeAttempt({
      attemptId: `probe-1-s${stepIndex}`,
      probeSignature: 'click:e1',
      affordanceId: 'aff:e1',
      targetObstacleId: blockedGoalId,
      timelineId: 'tl-blank-test',
      timelineEpoch: 1,
      stepIndex,
      outcome: 'contradicted',
      evidenceRef: obsRef,
    })
    supervisor.sandbox.recordTrustedLocalProbeAttempt({
      attemptId: `probe-2-s${stepIndex}`,
      probeSignature: 'click:e2',
      targetObstacleId: blockedGoalId,
      timelineId: 'tl-blank-test',
      timelineEpoch: 1,
      stepIndex,
      outcome: 'contradicted',
      evidenceRef: obsRef,
    })
  }

  it('opens fail-closed at default threshold (>= 3 consecutive blank steps) for both epistemic.consult and epistemic.search, then auto-resets on normal frame recovery', () => {
    expect(DEFAULT_EPISTEMIC_BLANK_CAPTURE_CIRCUIT_THRESHOLD).toBe(3)
    const supervisor = createEpistemicSupervisor({
      initialTimelineId: 'tl-blank-test',
      initialTimelineEpoch: 1,
      initialStep: 0,
    })

    // Step 1: record TWO blank observations at the same step (before + after) -> must count as 1 step, not 2!
    const blank1Before = makeBlankObservation({ step: 1, mode: 'evidence_tag', obsId: 'obs-b1-before' })
    const blank1After = makeBlankObservation({ step: 1, mode: 'evidence_tag', obsId: 'obs-b1-after' })
    supervisor.sandbox.recordTrustedObservation({
      observationId: blank1Before.observationId,
      timelineId: 'tl-blank-test',
      timelineEpoch: 1,
      stepIndex: 1,
      observation: blank1Before,
      evidenceRefs: [blank1Before.observationId],
    })
    supervisor.sandbox.recordTrustedObservation({
      observationId: blank1After.observationId,
      timelineId: 'tl-blank-test',
      timelineEpoch: 1,
      stepIndex: 1,
      observation: blank1After,
      evidenceRefs: [blank1After.observationId],
    })
    expect(supervisor.sandbox.getConsecutiveBlankCaptureSteps()).toBe(1)
    expect(supervisor.sandbox.isBlankCaptureCircuitOpen()).toBe(false)

    // Step 2: second consecutive blank step (legacy surfaceHash === 'win32-000000') -> still below threshold 3
    const blank2 = makeBlankObservation({ step: 2, mode: 'legacy_hash', obsId: 'obs-b2' })
    supervisor.sandbox.recordTrustedObservation({
      observationId: blank2.observationId,
      timelineId: 'tl-blank-test',
      timelineEpoch: 1,
      stepIndex: 2,
      observation: blank2,
      evidenceRefs: [blank2.observationId],
    })
    expect(supervisor.sandbox.getConsecutiveBlankCaptureSteps()).toBe(2)
    expect(supervisor.sandbox.isBlankCaptureCircuitOpen()).toBe(false)

    // Step 3: third consecutive blank step -> CIRCUIT OPENS!
    const blank3 = makeBlankObservation({ step: 3, mode: 'evidence_tag', obsId: 'obs-b3' })
    supervisor.sandbox.recordTrustedObservation({
      observationId: blank3.observationId,
      timelineId: 'tl-blank-test',
      timelineEpoch: 1,
      stepIndex: 3,
      observation: blank3,
      evidenceRefs: [blank3.observationId],
    })
    expect(supervisor.sandbox.getConsecutiveBlankCaptureSteps()).toBe(3)
    expect(supervisor.sandbox.isBlankCaptureCircuitOpen()).toBe(true)

    seedExhaustedLocalProbes(supervisor, 'obs-b3', 3)
    const blank3Rec = createTrustedObservedEvidenceFromSurface(blank3, {
      evidenceId: 'obs-b3',
      timelineId: 'tl-blank-test',
      timelineEpoch: 1,
      stepIndex: 3,
      obstacleContextTag: blockedGoalId,
    })
    expect(blank3Rec.isCaptureBlank).toBe(true)

    // Both `epistemic.consult` AND `epistemic.search` MUST be fail-closed rejected with `capture_blank_circuit_open`!
    const consultPolicy = resolveEpistemicSandboxPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.consult'],
      allowVisualEvidence: true,
    })
    const searchPolicy = resolveEpistemicSandboxPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search'],
      allowVisualEvidence: false,
    })

    const consultBlocked = supervisor.authorizeAndIssuePermit({
      escalation: {
        stepIndex: 3,
        policy: consultPolicy,
        blockedGoalId,
        isGoalBlocked: true,
        category: 'perception_failure',
        unresolvedQuestion: 'Why is the gate still blocked?',
        evidenceRefs: ['obs-b3'],
        observedEvidenceById: { 'obs-b3': blank3Rec },
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        registeredAffordances: makeReadyAffordances(blockedGoalId),
        consecutiveNoEffectSteps: 3,
        hasMentorAdapter: true,
        requiresVisualConsultation: true,
      },
      requestId: 'req-consult-blank-3',
      candidateTerms: [{ text: 'Sample Window', origin: 'observed_ui', evidenceRefs: ['obs-b3'], confidence: 0.9 }],
      currentObservationRefs: ['obs-b3'],
    })
    expect(consultBlocked.escalationDecision.authorized).toBe(false)
    expect(consultBlocked.escalationDecision.rejectionReason).toBe('capture_blank_circuit_open')
    expect(consultBlocked.queryResult).toBeUndefined()

    const searchBlocked = supervisor.authorizeAndIssuePermit({
      escalation: {
        stepIndex: 3,
        policy: searchPolicy,
        blockedGoalId,
        isGoalBlocked: true,
        category: 'unknown_mechanic',
        unresolvedQuestion: 'How do I unlock the gate?',
        evidenceRefs: ['obs-b3'],
        observedEvidenceById: { 'obs-b3': blank3Rec },
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        registeredAffordances: makeReadyAffordances(blockedGoalId),
        consecutiveNoEffectSteps: 3,
      },
      requestId: 'req-search-blank-3',
      candidateTerms: [{ text: 'Sample Window', origin: 'observed_ui', evidenceRefs: ['obs-b3'], confidence: 0.9 }],
      currentObservationRefs: ['obs-b3'],
    })
    expect(searchBlocked.escalationDecision.authorized).toBe(false)
    expect(searchBlocked.escalationDecision.rejectionReason).toBe('capture_blank_circuit_open')
    expect(searchBlocked.queryResult).toBeUndefined()
    expect(supervisor.sandbox.getCampaignRequestsUsed()).toBe(0)
    expect(supervisor.sandbox.getCampaignCostMicros()).toBe(0)

    // Step 4: capture recovers to a normal frame -> circuit breaker AUTO-RESETS!
    const normal4 = makeNormalObservation({ step: 4, obsId: 'obs-normal-4' })
    supervisor.sandbox.recordTrustedObservation({
      observationId: normal4.observationId,
      timelineId: 'tl-blank-test',
      timelineEpoch: 1,
      stepIndex: 4,
      observation: normal4,
      evidenceRefs: [normal4.observationId],
    })
    expect(supervisor.sandbox.getConsecutiveBlankCaptureSteps()).toBe(0)
    expect(supervisor.sandbox.isBlankCaptureCircuitOpen()).toBe(false)

    const normal4Rec = createTrustedObservedEvidenceFromSurface(normal4, {
      evidenceId: 'obs-normal-4',
      timelineId: 'tl-blank-test',
      timelineEpoch: 1,
      stepIndex: 4,
      obstacleContextTag: blockedGoalId,
    })
    expect(normal4Rec.isCaptureBlank).toBeUndefined()
    seedExhaustedLocalProbes(supervisor, 'obs-normal-4', 4)

    const consultRecovered = supervisor.authorizeAndIssuePermit({
      escalation: {
        stepIndex: 4,
        policy: consultPolicy,
        blockedGoalId,
        isGoalBlocked: true,
        category: 'perception_failure',
        unresolvedQuestion: 'How do I open the sealed gate?',
        evidenceRefs: ['obs-normal-4'],
        observedEvidenceById: { 'obs-normal-4': normal4Rec },
        distinctLocalProbes: 2,
        contradictedPredictions: 2,
        localAffordableActionsExhausted: true,
        registeredAffordances: makeReadyAffordances(blockedGoalId),
        consecutiveNoEffectSteps: 3,
        hasMentorAdapter: true,
        requiresVisualConsultation: false,
      },
      requestId: 'req-consult-recovered-4',
      candidateTerms: [{ text: 'Inspect Gate', origin: 'observed_ui', evidenceRefs: ['obs-normal-4'], confidence: 0.9 }],
      currentObservationRefs: ['obs-normal-4'],
    })
    expect(consultRecovered.escalationDecision.authorized).toBe(true)
    expect(consultRecovered.escalationDecision.selectedCapability).toBe('epistemic.consult')
    expect(consultRecovered.queryResult?.ok).toBe(true)
  })

  it('supports configurable blankCaptureCircuitThreshold (custom N and 0 to disable) in pure gate evaluation', () => {
    const policy = resolveEpistemicSandboxPolicy({
      mode: 'on_impasse',
      capabilities: ['epistemic.search'],
      allowVisualEvidence: false,
    })
    const obs1 = createTrustedObservedEvidenceFromSurface(makeBlankObservation({ step: 1, mode: 'legacy_hash' }), {
      evidenceId: 'obs-1',
      timelineId: 'tl-cfg',
      timelineEpoch: 1,
      stepIndex: 1,
      obstacleContextTag: blockedGoalId,
    })
    const obs2 = createTrustedObservedEvidenceFromSurface(makeBlankObservation({ step: 2, mode: 'legacy_hash' }), {
      evidenceId: 'obs-2',
      timelineId: 'tl-cfg',
      timelineEpoch: 1,
      stepIndex: 2,
      obstacleContextTag: blockedGoalId,
    })

    // Threshold = 2 -> 2 trailing blank observations open the circuit
    const blockedAt2 = detectAndAuthorizeEpistemicEscalation({
      stepIndex: 2,
      timelineId: 'tl-cfg',
      timelineEpoch: 1,
      policy: { ...policy, blankCaptureCircuitThreshold: 2 },
      blockedGoalId,
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'Why is the gate locked?',
      evidenceRefs: ['obs-1', 'obs-2'],
      observedEvidenceById: { 'obs-1': obs1, 'obs-2': obs2 },
      distinctLocalProbes: 2,
      contradictedPredictions: 1,
      localAffordableActionsExhausted: true,
      consecutiveNoEffectSteps: 2,
    })
    expect(blockedAt2.authorized).toBe(false)
    expect(blockedAt2.rejectionReason).toBe('capture_blank_circuit_open')

    // Threshold = 0 -> circuit disabled (proceeds past blank-capture check)
    const disabledAt0 = detectAndAuthorizeEpistemicEscalation({
      stepIndex: 2,
      timelineId: 'tl-cfg',
      timelineEpoch: 1,
      policy: { ...policy, blankCaptureCircuitThreshold: 0 },
      blockedGoalId,
      isGoalBlocked: true,
      category: 'unknown_mechanic',
      unresolvedQuestion: 'Why is the gate locked?',
      evidenceRefs: ['obs-1', 'obs-2'],
      observedEvidenceById: { 'obs-1': obs1, 'obs-2': obs2 },
      distinctLocalProbes: 2,
      contradictedPredictions: 1,
      localAffordableActionsExhausted: true,
      consecutiveNoEffectSteps: 2,
    })
    expect(disabledAt0.rejectionReason).not.toBe('capture_blank_circuit_open')
  })
})

describe('m15-blank-circuit: session-level epistemic suppression & sustained blank-capture early abort', () => {
  const baseProfile: GameValidationProfile = {
    profileId: 'blank-circuit-test-profile',
    gameId: 'generic-blank-test',
    displayName: 'Generic Blank Test',
    entryUrl: 'win32://window/0x100',
    goal: 'Advance past the start screen',
    safetyPolicy: { forbiddenTextPatterns: [] },
  }

  it('blocks outbound mentor/search calls once epistemic circuit opens and early-aborts at maxConsecutiveBlankFrames with structured outcome', async () => {
    let obsSeq = 0
    const driver: AtomicSurfaceDriver = {
      observe: async () => {
        obsSeq += 1
        return makeBlankObservation({ step: obsSeq, mode: 'evidence_tag', obsId: `blank-driver-${obsSeq}` })
      },
      executeAction: async () => {
        obsSeq += 1
        const afterObservation = makeBlankObservation({ step: obsSeq, mode: 'evidence_tag', obsId: `blank-driver-${obsSeq}` })
        return {
          dispatched: true,
          actionSummary: 'press_key Enter',
          afterObservation,
          evidenceRefs: [...afterObservation.evidenceRefs],
        }
      },
    }

    const mentorSpy = vi.fn<EpistemicMentorToolAdapter['consult']>(async () => ({
      receipt: {
        requestId: 'req-never',
        incidentId: 'inc-never',
        timelineId: 'tl',
        timelineEpoch: 1,
        status: 'skipped',
        skippedReason: 'should_never_be_called',
        hypothesisIds: [],
      },
      hypotheses: [],
    }))
    const searchSpy = vi.fn<EpistemicSearchToolAdapter['search']>(async () => ({
      receipt: {
        requestId: 'req-never',
        incidentId: 'inc-never',
        timelineId: 'tl',
        timelineEpoch: 1,
        status: 'skipped',
        skippedReason: 'should_never_be_called',
        hypothesisIds: [],
      },
      hypotheses: [],
    }))

    let modelTurn = 0
    const promptsSeen: string[] = []
    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        modelTurn += 1
        const input = inv.input as { user: string }
        promptsSeen.push(input.user)
        // On steps >= 3, model aggressively attempts to call epistemic.consult and epistemic.search!
        if (modelTurn === 4) {
          return {
            requestId: inv.requestId,
            adapterId: 'stub',
            model: 'stub-model',
            output: JSON.stringify({
              mode: 'tool_call',
              capability: 'epistemic.consult',
              input: { question: 'Why is the screen solid white?' },
              rationale: 'Ask mentor',
            }),
            latencyMs: 1,
          }
        }
        if (modelTurn === 5) {
          return {
            requestId: inv.requestId,
            adapterId: 'stub',
            model: 'stub-model',
            output: JSON.stringify({
              mode: 'tool_call',
              capability: 'epistemic.search',
              input: { query: 'blank screen', question: 'Why is the screen white?' },
              rationale: 'Search web',
            }),
            latencyMs: 1,
          }
        }
        return {
          requestId: inv.requestId,
          adapterId: 'stub',
          model: 'stub-model',
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'press_key', key: 'Enter' },
            goalStatus: 'in_progress',
            rationale: 'Probe keyboard input',
            memoryNotes: [],
          }),
          latencyMs: 1,
        }
      },
    }

    const runPolicy = createAutonomousCampaignRunPolicy({
      epistemic: {
        mode: 'on_impasse',
        capabilities: ['epistemic.search', 'epistemic.consult'],
        maxConcurrentRequests: 1,
        allowVisualEvidence: true,
        persistVerifiedKnowledge: true,
        blankCaptureCircuitThreshold: 3,
      },
    })

    const result = await runAtomicGameAgentSession({
      profile: baseProfile,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 20,
      maxConsecutiveBlankFrames: 6,
      tuning: { promptMode: 'v3.2' },
      runPolicy,
      campaignMode: true,
      epistemicMentorAdapter: { consult: mentorSpy },
      epistemicSearchAdapter: { search: searchSpy },
    })

    expect(result.outcome).toBe('capture_blank_unsupported')
    expect(result.abortReason).toBe('sustained_blank_capture_circuit_breaker')
    expect(result.steps).toBe(6)
    expect(result.diagnosticTriggers).toContain('capture_blank_circuit_breaker')
    expect(result.campaignContinuationState).toBeUndefined()
    expect(mentorSpy).not.toHaveBeenCalled()
    expect(searchSpy).not.toHaveBeenCalled()
    // Ensure `[Epistemic Advisory]` was suppressed once blank circuit opened
    expect(promptsSeen.some(p => p.includes('[Epistemic Advisory]'))).toBe(false)
    // Verify the tool scratchpad surfaced the structured `capture_blank_circuit_open` reason!
    expect(promptsSeen.some(p => p.includes('capture_blank_circuit_open'))).toBe(true)
  })

  it('does not early-abort when maxConsecutiveBlankFrames is 0 (disabled) or when frames recover with real UI change', async () => {
    let obsSeq = 0
    const blankDriver: AtomicSurfaceDriver = {
      observe: async () => {
        obsSeq += 1
        return makeBlankObservation({ step: obsSeq, mode: 'legacy_hash', obsId: `disabled-blank-${obsSeq}` })
      },
      executeAction: async () => {
        obsSeq += 1
        const afterObservation = makeBlankObservation({ step: obsSeq, mode: 'legacy_hash', obsId: `disabled-blank-${obsSeq}` })
        return { dispatched: true, actionSummary: 'wait 100', afterObservation, evidenceRefs: [...afterObservation.evidenceRefs] }
      },
    }

    const disabledResult = await runAtomicGameAgentSession({
      profile: baseProfile,
      driver: blankDriver,
      arm: 'heuristic-smoke',
      maxSteps: 8,
      maxConsecutiveBlankFrames: 0,
      tuning: { promptMode: 'v3.2' },
    })
    expect(disabledResult.outcome).toBe('max_steps')
    expect(disabledResult.abortReason).toBeUndefined()
    expect(disabledResult.steps).toBe(8)

    // Recovery after 2 blank frames -> real frame appears -> continues cleanly without abort!
    let recSeq = 0
    const recoveringDriver: AtomicSurfaceDriver = {
      observe: async () => {
        recSeq += 1
        return recSeq <= 2
          ? makeBlankObservation({ step: recSeq, mode: 'evidence_tag', obsId: `rec-blank-${recSeq}` })
          : makeNormalObservation({ step: recSeq, obsId: `rec-normal-${recSeq}`, changed: true })
      },
      executeAction: async () => {
        recSeq += 1
        const afterObservation = recSeq <= 2
          ? makeBlankObservation({ step: recSeq, mode: 'evidence_tag', obsId: `rec-blank-${recSeq}` })
          : makeNormalObservation({ step: recSeq, obsId: `rec-normal-${recSeq}`, changed: true })
        return { dispatched: true, actionSummary: 'click e1', afterObservation, evidenceRefs: [...afterObservation.evidenceRefs] }
      },
    }

    const recoveredResult = await runAtomicGameAgentSession({
      profile: baseProfile,
      driver: recoveringDriver,
      arm: 'heuristic-smoke',
      maxSteps: 6,
      maxConsecutiveBlankFrames: 4,
      tuning: { promptMode: 'v3.2' },
    })
    expect(recoveredResult.outcome).toBe('max_steps')
    expect(recoveredResult.abortReason).toBeUndefined()
    expect(recoveredResult.steps).toBe(6)
  })
})

describe('m15-blank-circuit: frozen v1..v3.1 prompt & RuntimeTuning byte-for-byte preservation', () => {
  const frozenModes: readonly PromptRenderMode[] = ['v1-sft-compat', 'v2.2', 'v3.0', 'v3.1']

  it('preserves v1..v3.1 prompt rendering byte-for-byte and RuntimeTuning hashes identically', () => {
    const profile: GameValidationProfile = {
      profileId: 'freeze-check',
      gameId: 'freeze-check-game',
      displayName: 'Freeze Check',
      entryUrl: 'http://localhost/game',
      goal: 'Complete objective',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }
    const baseObs = makeNormalObservation({ step: 1 })
    const obsWithBlankFlag: AtomicSurfaceObservation = {
      ...baseObs,
      frameMetrics: {
        ...baseObs.frameMetrics,
        isBlankFrame: true,
      },
    }
    const supervisor = createEpistemicSupervisor({ initialTimelineId: 'tl-freeze', initialTimelineEpoch: 1 })
    const policy = createAutonomousCampaignRunPolicy()

    for (const promptMode of frozenModes) {
      const tuningA = resolveRuntimeTuning({ promptMode })
      const tuningB = resolveRuntimeTuning({ promptMode })
      expect(computeTuningHash(tuningA)).toBe(computeTuningHash(tuningB))

      const promptWithoutFlag = buildAtomicGameAgentPrompt({
        profile,
        toolDescriptors: [],
        observation: baseObs,
        memoryDigest: '',
        scratchpad: [],
        stepIndex: 1,
        enableThinking: false,
        tuning: tuningA,
      })
      const promptWithFlag = buildAtomicGameAgentPrompt({
        profile,
        toolDescriptors: [],
        observation: obsWithBlankFlag,
        memoryDigest: '',
        scratchpad: [],
        stepIndex: 1,
        enableThinking: false,
        tuning: tuningA,
      })
      expect(promptWithFlag.system).toBe(promptWithoutFlag.system)
      expect(promptWithFlag.user).toBe(promptWithoutFlag.user)

      // `buildEpistemicAdvisoryPromptBlock` MUST strictly return undefined for v1..v3.1
      const advisory = buildEpistemicAdvisoryPromptBlock({
        promptMode,
        runPolicy: policy,
        epistemicSupervisor: supervisor,
        hasSearchAdapter: true,
        hasMentorAdapter: true,
        timelineId: 'tl-freeze',
        timelineEpoch: 1,
        stepIndex: 5,
        goalId: 'g1',
        goalInstanceId: 'inst-g1',
        consecutiveNonProgressSteps: 5,
        isPreemptedBySurvivalOrLogisticsOrTerminal: false,
      })
      expect(advisory).toBeUndefined()
    }
  })
})
