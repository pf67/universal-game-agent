import type {
  AgentDecisionAudit,
  AgentDiagnosticAssessment,
  AgentDiagnosticLayer,
  AgentDiagnosticTrigger,
  AgentDiagnosticTriggerKind,
} from '../contracts/diagnostics'
import type { AtomicSurfaceObservation } from '../contracts/surface'
import type { PromptRenderMode } from '../contracts/tuning'
import type { MemoryLifetime } from '../memory/memory-ledger-tool'

import { computeGenericTextDigest } from '../contracts/surface'

const DIAGNOSTIC_LAYERS = new Set<AgentDiagnosticLayer>([
  'perception',
  'state',
  'strategy',
  'tool',
  'executor',
  'orchestrator',
  'provider',
  'environment',
])

const DIRECTIONAL_MOVEMENT_KEYS = new Set([
  'up',
  'down',
  'left',
  'right',
  'arrowup',
  'arrowdown',
  'arrowleft',
  'arrowright',
])

const NON_KEY_ACTION_PREFIXES = [
  'click:',
  'select:',
  'type:',
  'drag:',
  'scroll:',
  'hover:',
  'wait:',
  'op:',
  'macro:',
  'run_macro:',
  'category:',
]

const SESSION_LOCAL_ID_RE = /\b(?:place-\d{3,}|rev-[0-9a-f]{8})\b/gi

export interface AgentProgressObservation {
  frameId: string
  stateRevision: number
  screenKind?: string
  surfaceSignature?: string
  sceneSignatureBefore?: string
  sceneSignatureAfter?: string
  rawSurfaceHashBefore?: string
  rawSurfaceHashAfter?: string
  /** Stable capability + request kind used to detect ownership stalls despite changing request prose. */
  taskOwnerSignature?: string
  /** Full task contract used to reject exact retries and preserve forensic detail. */
  taskSignature?: string
  actionSignature?: string
  dispatchedActionCount: number
  progress: boolean
  /** Node-level completion/progress, excluding ordinary controller motion. */
  objectiveProgress?: boolean
  /**
   * Distinguishes a conclusive lack of progress from an action whose visual
   * effect is still settling. Diagnostics must not turn pending evidence into
   * a strategy failure.
   */
  progressStatus?: 'verified_progress' | 'verified_no_progress' | 'pending'
  /** False for observation-only work whose contract intentionally forbids input. */
  dispatchExpected?: boolean
  /** True when the owning node returned because its signed budget is exhausted. */
  budgetExhausted?: boolean
  /** Policy bit for tasks that must change approach rather than renew the same budget. */
  budgetExhaustionRequiresReplan?: boolean
  boundarySuppressed?: boolean
  blockedReason?: string
  expectedEffects?: string[]
  observedEffects?: string[]
  unexpectedEffects?: string[]
  stateConflict?: string
  providerAvailable?: boolean
  providerMessage?: string
  domainId?: string
  actionCategory?: string
  availableActionCategories?: string[]
  isPassOrNoop?: boolean
  targetKey?: string
  availableTargetKeys?: string[]
  objectiveScore?: number
  opponentObjectiveScore?: number
  domainMetrics?: Record<string, unknown>
  evidenceRefs: string[]
}

export type DomainDiagnosticDetector = (
  history: readonly AgentProgressObservation[],
) => AgentDiagnosticTrigger | undefined

export interface DiagnosticDetectionOptions {
  cycleDetector?: DomainDiagnosticDetector
  domainDetectors?: readonly DomainDiagnosticDetector[]
  enableStructuralStrategicDetectors?: boolean
}

export interface DiagnosticDecisionAuditResult {
  allowed: boolean
  reasons: string[]
}

export interface DiagnosticRecoveryTransition {
  diagnosis: AgentDiagnosticAssessment
  action: 'unchanged' | 'resolved' | 'replan' | 'safe_stop'
}

/**
 * Computes a structural DOM scene scope key (`url + activeDialog + enabled dialog/board button names + drawer/panel toggle states`)
 * that captures card drawers, detail panels, and modal sub-states while ignoring volatile text counters and timers.
 */
export function computeDomSceneScopeKey(
  obs: Pick<AtomicSurfaceObservation, 'url' | 'hasActiveDialog' | 'elements'>,
): string {
  const enabledButtons = obs.elements.filter(
    el => !el.disabled
      && !el.inNavigation
      && (el.role === 'button' || el.tag === 'button'),
  )
  const dialogNames = [...new Set(
    enabledButtons
      .filter(el => el.inDialog)
      .map(el => el.name.trim())
      .filter(Boolean),
  )].sort()
  const boardNames = [...new Set(
    enabledButtons
      .filter(el => !el.inDialog)
      .map(el => el.name.trim())
      .filter(Boolean),
  )].sort()
  const panelStates = [...new Set(
    obs.elements
      .filter(el => !el.inNavigation && (el.expanded !== undefined || el.role === 'summary' || el.checked !== undefined || el.pressed !== undefined))
      .map((el) => {
        const flags: string[] = []
        if (el.expanded !== undefined)
          flags.push(`exp=${el.expanded}`)
        if (el.checked !== undefined)
          flags.push(`chk=${el.checked}`)
        if (el.pressed !== undefined)
          flags.push(`prs=${el.pressed}`)
        return `${el.role}:${el.name.trim()}[${flags.join(',')}]`
      }),
  )].sort()

  return `domscope-${computeGenericTextDigest(JSON.stringify({
    u: obs.url ?? '',
    d: Boolean(obs.hasActiveDialog),
    dlg: dialogNames,
    btn: boardNames,
    pnl: panelStates,
  }))}`
}

/**
 * Produces a human-readable semantic context summary without session-local
 * `place-xxx` or `rev-xxxxxxxx` identifiers for v2 diagnostics and learned rules.
 */
export function describeSemanticContextScope(
  obs: Pick<AtomicSurfaceObservation, 'surfaceMode' | 'title' | 'hasActiveDialog' | 'elements'>,
): string {
  if (obs.surfaceMode === 'pixel')
    return obs.title?.trim() ? `pixel(${obs.title.trim().slice(0, 32)})` : 'pixel_scene'

  const activeNames = obs.elements
    .filter(el => !el.disabled && !el.inNavigation && (obs.hasActiveDialog ? el.inDialog : true))
    .map(el => el.name.trim())
    .filter(Boolean)
    .slice(0, 3)

  if (obs.hasActiveDialog)
    return `dialog(${activeNames.join(', ') || 'modal'})`
  if (activeNames.length > 0)
    return `controls(${activeNames.join(', ')})`
  return obs.title?.trim() ? `screen(${obs.title.trim().slice(0, 32)})` : 'dom_surface'
}

export function containsSessionLocalId(text: string): boolean {
  SESSION_LOCAL_ID_RE.lastIndex = 0
  return SESSION_LOCAL_ID_RE.test(text)
}

/**
 * Returns true ONLY when a diagnosis represents a pure directional movement stall
 * (`repeated_action_no_progress` whose failed action signatures are exclusively
 * directional keys `up/down/left/right/Arrow*`). Non-movement actions (`press_key a`,
 * DOM clicks, waits) and strategic/tool diagnoses must go through `advanceDiagnosticRecovery`.
 */
export function isDirectionalMovementDiagnosis(
  diagnosis: AgentDiagnosticAssessment | undefined,
): boolean {
  if (
    !diagnosis
    || (diagnosis.trigger.kind !== 'repeated_action_no_progress' && diagnosis.trigger.kind !== 'loop_no_progress')
  ) {
    return false
  }

  const extractedKeys: string[] = []
  for (const sig of diagnosis.failedApproachSignatures) {
    const normalized = sig.trim().toLowerCase()
    if (NON_KEY_ACTION_PREFIXES.some(prefix => normalized.startsWith(prefix)))
      return false
    if (normalized.startsWith('press_key:key:')) {
      extractedKeys.push(normalized.slice('press_key:key:'.length))
    }
    else if (normalized.startsWith('target:key:')) {
      extractedKeys.push(normalized.slice('target:key:'.length))
    }
    else if (normalized.startsWith('target:')) {
      return false
    }
  }

  return extractedKeys.length > 0
    && extractedKeys.every(key => DIRECTIONAL_MOVEMENT_KEYS.has(key))
}

/**
 * Credits a typed surface transition to the immediately preceding dispatch.
 */
export function admitCausalSurfaceTransitionProgress(params: {
  previous?: AgentProgressObservation
  current: AgentProgressObservation
}): AgentProgressObservation {
  if (
    params.current.progress
    || !params.previous
    || params.previous.dispatchedActionCount === 0
    || !params.previous.surfaceSignature
    || !params.current.surfaceSignature
    || params.previous.surfaceSignature === params.current.surfaceSignature
  ) {
    return params.current
  }

  return {
    ...params.current,
    progress: true,
    progressStatus: 'verified_progress',
    evidenceRefs: unique([
      ...params.current.evidenceRefs,
      `surface-transition:${params.previous.surfaceSignature}->${params.current.surfaceSignature}`,
    ]),
  }
}

/**
 * Detects a stalled or contradictory control loop without asking a model.
 * The monitor reports symptoms only; a diagnostician may refine root cause.
 */
export function detectAgentDiagnosticTrigger(
  history: readonly AgentProgressObservation[],
  options: DiagnosticDetectionOptions = {},
): AgentDiagnosticTrigger | undefined {
  const latest = history.at(-1)
  if (!latest)
    return undefined

  const providerWindow = trailing(history, 2)
  if (
    providerWindow.length === 2
    && providerWindow.every(observation => observation.providerAvailable === false)
  ) {
    return trigger(
      'provider_unavailable',
      providerWindow,
      `The configured model provider failed ${providerWindow.length} consecutive health or invocation checks.`,
    )
  }

  if ((latest.unexpectedEffects?.length ?? 0) > 0) {
    return trigger(
      'unexpected_effect',
      [latest],
      `The tool produced effects outside its prepared contract: ${latest.unexpectedEffects!.join(', ')}.`,
    )
  }

  if (latest.stateConflict) {
    return trigger(
      'state_conflict',
      [latest],
      `Observed and canonical state conflict: ${latest.stateConflict}.`,
    )
  }

  if (latest.budgetExhausted && latest.budgetExhaustionRequiresReplan) {
    return trigger(
      'task_budget_exhausted',
      [latest],
      'The delegated task exhausted its signed budget without completing its objective; renewing the same task contract would only reset the counter.',
    )
  }

  const boundaryWindow = trailing(history, 3)
  if (
    boundaryWindow.length === 3
    && boundaryWindow.every(observation =>
      observation.boundarySuppressed === true
      && observation.dispatchedActionCount === 0
      && sameOptionalString(observation.blockedReason, latest.blockedReason),
    )
  ) {
    return trigger(
      'boundary_suppression_loop',
      boundaryWindow,
      `The same control boundary suppressed dispatch ${boundaryWindow.length} times without new evidence.`,
    )
  }

  const repeatedActionWindow = trailing(history, 3)
  if (
    repeatedActionWindow.length === 3
    && !!latest.actionSignature
    && repeatedActionWindow.every(observation =>
      hasVerifiedNoProgress(observation)
      && observation.dispatchedActionCount > 0
      && observation.actionSignature === latest.actionSignature
      && sameOptionalString(observation.taskSignature, latest.taskSignature),
    )
  ) {
    return trigger(
      'repeated_action_no_progress',
      repeatedActionWindow,
      `The same action ${latest.actionSignature} was dispatched ${repeatedActionWindow.length} times without verified progress.`,
    )
  }

  const oscillationWindow = trailing(history, 4)
  const oscillatingTaskOwnerSignatures = oscillationWindow.map(taskOwnerSignature)
  if (
    oscillationWindow.length === 4
    && oscillationWindow.every(observation =>
      observation.progress === false
      && observation.dispatchedActionCount === 0
      && !!taskOwnerSignature(observation),
    )
    && oscillatingTaskOwnerSignatures[0] === oscillatingTaskOwnerSignatures[2]
    && oscillatingTaskOwnerSignatures[1] === oscillatingTaskOwnerSignatures[3]
    && oscillatingTaskOwnerSignatures[0] !== oscillatingTaskOwnerSignatures[1]
    && oscillationWindow.every(observation => observation.screenKind === latest.screenKind)
  ) {
    return trigger(
      'task_oscillation_no_progress',
      oscillationWindow,
      `The orchestrator alternated between two task contracts for ${oscillationWindow.length} observations on the same screen without dispatch or verified progress.`,
    )
  }

  const noActionWindow = trailing(history, 3)
  if (
    noActionWindow.length === 3
    && noActionWindow.every(observation =>
      observation.progress === false
      && observation.dispatchedActionCount === 0
      && observation.dispatchExpected !== false
      && sameOptionalString(taskOwnerSignature(observation), taskOwnerSignature(latest)),
    )
  ) {
    return trigger(
      'no_action_stall',
      noActionWindow,
      `The active task produced no dispatch and no progress for ${noActionWindow.length} consecutive observations.`,
    )
  }

  if (options.cycleDetector) {
    const cycleTrigger = options.cycleDetector(history)
    if (cycleTrigger)
      return cycleTrigger
  }

  if (options.enableStructuralStrategicDetectors !== false) {
    const structuralTrigger = detectStructuralStrategicRegression(history)
    if (structuralTrigger)
      return structuralTrigger
  }

  if (options.domainDetectors?.length) {
    for (const detector of options.domainDetectors) {
      const domainTrigger = detector(history)
      if (domainTrigger)
        return domainTrigger
    }
  }

  return undefined
}

/**
 * Creates a bounded deterministic diagnosis so self-correction still works
 * when a separate diagnostician model is unavailable.
 */
export function createDeterministicDiagnosticAssessment(params: {
  timelineId: string
  stateRevision: number
  trigger: AgentDiagnosticTrigger
  failedApproachSignatures?: string[]
  surfaceScope?: string
}): AgentDiagnosticAssessment {
  const seed = diagnosticSeed(params.trigger.kind)
  const evidenceRefs = unique(params.trigger.evidenceRefs)
  return {
    diagnosisId: `diagnosis:${params.timelineId}:${params.trigger.frameId}:${params.trigger.kind}`,
    timelineId: params.timelineId,
    frameId: params.trigger.frameId,
    basedOnStateRevision: params.stateRevision,
    status: 'open',
    ...(params.surfaceScope ? { surfaceScope: params.surfaceScope } : {}),
    trigger: {
      ...params.trigger,
      evidenceRefs,
    },
    primaryLayer: seed.layer,
    hypotheses: [{
      hypothesisId: `hypothesis:${params.trigger.kind}:deterministic`,
      layer: seed.layer,
      claim: seed.claim,
      confidence: seed.confidence,
      evidenceRefs,
      falsificationCheck: seed.falsificationCheck,
      recommendedCheck: seed.recommendedCheck,
    }],
    ruledOutHypothesisIds: [],
    failedApproachSignatures: unique([
      ...params.trigger.approachSignatures,
      ...(params.failedApproachSignatures ?? []),
    ]),
    correctionRequirements: unique([
      seed.correctionRequirement,
      'Do not repeat an unchanged failed approach without new evidence.',
      'Verify the correction through a typed tool receipt or canonical state transition.',
    ]),
    retryBudget: 2,
    evidenceRefs,
  }
}

/**
 * Checks whether a context-scoped diagnosis (`surfaceScope` encoding one or more
 * pipe-separated stuck surface/place IDs) is outside `currentSurfaceId`.
 */
export function isOutsideDiagnosisSurfaceScope(
  diagnosis: AgentDiagnosticAssessment | undefined,
  currentSurfaceId: string | undefined,
): boolean {
  if (!diagnosis?.surfaceScope || !currentSurfaceId)
    return false
  const stuckScopes = diagnosis.surfaceScope.split('|').map(s => s.trim()).filter(Boolean)
  if (stuckScopes.length === 0)
    return false
  return !stuckScopes.includes(currentSurfaceId)
}

/**
 * Formats an episode-scoped learned rule when a diagnosis resolves:
 * - In `'v1-sft-compat'` mode, preserves exact v1 `correctionRequirements.join(' ')` text.
 * - In `'v2-structured'` mode, emits an ID-free semantic causal rule triple.
 * Always assigns `lifetime: 'episode'` so session-specific rules never pollute persistent storage.
 */
export function formatCausalResolutionRule(params: {
  diagnosis: AgentDiagnosticAssessment
  effectiveActionSummary: string
  semanticContext?: string
  promptMode?: PromptRenderMode
}): {
  ruleId: string
  title: string
  summary: string
  sourceRef: string
  lifetime: MemoryLifetime
} {
  const mode = params.promptMode ?? 'v1-sft-compat'
  if (mode === 'v1-sft-compat') {
    return {
      ruleId: `lesson:${params.diagnosis.trigger.kind}:${params.diagnosis.diagnosisId}`,
      title: `Verified Correction (${params.diagnosis.trigger.kind})`,
      summary: params.diagnosis.correctionRequirements.join(' '),
      sourceRef: params.diagnosis.diagnosisId,
      lifetime: 'episode',
    }
  }

  const cleanContext = (params.semanticContext ?? 'active_scene')
    .replace(SESSION_LOCAL_ID_RE, 'local_scene')
    .trim() || 'active_scene'
  const cleanFailed = params.diagnosis.failedApproachSignatures
    .filter(sig => !sig.includes(':atomic') && !SESSION_LOCAL_ID_RE.test(sig))
    .slice(0, 4)
    .join(', ') || 'stalled_approach'
  const cleanAction = params.effectiveActionSummary.replace(SESSION_LOCAL_ID_RE, 'target').trim()

  return {
    ruleId: `lesson:${params.diagnosis.trigger.kind}:${cleanFailed}`,
    title: `Verified Correction (${params.diagnosis.trigger.kind})`,
    summary: `[context=${cleanContext}] Avoid (${cleanFailed}) -> "${cleanAction}" succeeded.`,
    sourceRef: params.diagnosis.diagnosisId,
    lifetime: 'episode',
  }
}

/**
 * Admits a model diagnosis only as an evidence-bounded advisory refinement.
 * Unknown evidence references and malformed hypotheses are removed.
 */
export function normalizeDiagnosticAssessment(params: {
  value: unknown
  baseline: AgentDiagnosticAssessment
  allowedEvidenceRefs: readonly string[]
}): AgentDiagnosticAssessment {
  const record = asRecord(params.value)
  const allowedEvidenceRefs = new Set([
    ...params.allowedEvidenceRefs,
    ...params.baseline.evidenceRefs,
  ])
  const hypotheses = (Array.isArray(record.hypotheses) ? record.hypotheses : [])
    .map((value, index) => normalizeHypothesis(value, index, allowedEvidenceRefs))
    .filter((value): value is NonNullable<typeof value> => !!value)
    .slice(0, 5)
  const primaryLayer = asDiagnosticLayer(record.primaryLayer)
    ?? hypotheses[0]?.layer
    ?? params.baseline.primaryLayer
  const evidenceRefs = unique([
    ...params.baseline.evidenceRefs,
    ...allowedStringArray(record.evidenceRefs, allowedEvidenceRefs),
    ...hypotheses.flatMap(hypothesis => hypothesis.evidenceRefs),
  ])

  return {
    ...params.baseline,
    status: asDiagnosticStatus(record.status) ?? params.baseline.status,
    primaryLayer,
    hypotheses: hypotheses.length > 0 ? hypotheses : params.baseline.hypotheses,
    ruledOutHypothesisIds: unique(asStringArray(record.ruledOutHypothesisIds)).slice(0, 12),
    failedApproachSignatures: unique([
      ...params.baseline.failedApproachSignatures,
      ...asStringArray(record.failedApproachSignatures),
    ]).slice(0, 12),
    correctionRequirements: unique([
      ...params.baseline.correctionRequirements,
      ...asStringArray(record.correctionRequirements),
    ]).slice(0, 12),
    retryBudget: clampInteger(asNumber(record.retryBudget) ?? params.baseline.retryBudget, 0, 3),
    evidenceRefs,
  }
}

/**
 * Prevents a strategist from acknowledging a diagnosis while silently
 * returning the same failed approach signature.
 */
export function evaluateDiagnosticDecisionAudit(
  diagnosis: AgentDiagnosticAssessment | undefined,
  decision: {
    decisionAudit?: AgentDecisionAudit
    candidateApproachSignature?: string
    candidateApproachSignatures?: readonly string[]
  },
): DiagnosticDecisionAuditResult {
  if (!diagnosis || diagnosis.status === 'resolved' || diagnosis.status === 'inconclusive')
    return { allowed: true, reasons: [] }

  const audit = decision.decisionAudit
  const reasons: string[] = []
  if (!audit) {
    reasons.push(`Decision must include decisionAudit for ${diagnosis.diagnosisId}.`)
    return { allowed: false, reasons }
  }
  if (audit.diagnosisId !== diagnosis.diagnosisId)
    reasons.push(`decisionAudit.diagnosisId must equal ${diagnosis.diagnosisId}.`)
  if (!diagnosis.hypotheses.some(hypothesis => hypothesis.hypothesisId === audit.acknowledgedHypothesisId))
    reasons.push('decisionAudit must acknowledge one admitted diagnostic hypothesis.')
  if (!audit.changedApproach)
    reasons.push('A correction decision must materially change the failed approach.')
  if (!audit.correctionSummary.trim())
    reasons.push('decisionAudit.correctionSummary must explain the changed approach.')
  if (audit.verificationPlan.length === 0)
    reasons.push('decisionAudit.verificationPlan must define observable correction evidence.')

  const candidateSignatures = unique([
    ...(decision.candidateApproachSignature ? [decision.candidateApproachSignature] : []),
    ...(decision.candidateApproachSignatures ?? []),
  ])
  if (candidateSignatures.some(sig => diagnosis.failedApproachSignatures.includes(sig)))
    reasons.push('A correction decision must not reissue the exact failed task contract with a fresh budget.')

  return {
    allowed: reasons.length === 0,
    reasons,
  }
}

export function diagnosticRecoveryMadeProgress(
  diagnosis: AgentDiagnosticAssessment,
  observation: AgentProgressObservation,
) {
  if (diagnosis.trigger.kind === 'task_budget_exhausted')
    return observation.objectiveProgress === true
  if (diagnosis.trigger.kind === 'strategic_regression' || diagnosis.trigger.kind === 'loop_no_progress') {
    const sigs = [
      observation.actionSignature,
      observation.targetKey ? `target:${observation.targetKey}` : undefined,
      observation.actionCategory ? `category:${observation.actionCategory}` : undefined,
    ].filter((s): s is string => Boolean(s))
    const repeatsFailed = sigs.some(sig => diagnosis.failedApproachSignatures.includes(sig))
    return observation.objectiveProgress === true
      || (observation.progress && observation.isPassOrNoop !== true && !repeatsFailed)
  }
  return observation.progress
}

export function resolveBudgetExhaustionDiagnosisWithTypedContinuation(params: {
  diagnosis: AgentDiagnosticAssessment | undefined
  continuationEvidenceRefs: string[]
}) {
  const { diagnosis } = params
  if (
    !diagnosis
    || diagnosis.trigger.kind !== 'task_budget_exhausted'
    || diagnosis.status === 'resolved'
    || diagnosis.status === 'inconclusive'
    || params.continuationEvidenceRefs.length === 0
  ) {
    return diagnosis
  }

  return {
    ...diagnosis,
    status: 'resolved' as const,
    ruledOutHypothesisIds: unique([
      ...diagnosis.ruledOutHypothesisIds,
      ...diagnosis.hypotheses
        .filter(hypothesis => hypothesis.layer === 'strategy' || hypothesis.layer === 'executor')
        .map(hypothesis => hypothesis.hypothesisId),
    ]),
    correctionRequirements: unique([
      ...diagnosis.correctionRequirements,
      'Canonical local planning produced a different bounded continuation; renew the durable task lease without changing its semantic target.',
    ]),
    evidenceRefs: unique([
      ...diagnosis.evidenceRefs,
      ...params.continuationEvidenceRefs,
    ]),
  }
}

/**
 * Advances correction verification without relying on a model. A successful
 * state transition resolves the diagnosis; a repeated symptom reopens it with
 * a smaller retry budget, and exhausted retries fail closed.
 */
export function advanceDiagnosticRecovery(params: {
  diagnosis: AgentDiagnosticAssessment
  activeTrigger?: AgentDiagnosticTrigger
  madeProgress: boolean
  verificationFramesElapsed?: number
  minimumVerificationFrames?: number
}): DiagnosticRecoveryTransition {
  if (params.diagnosis.status !== 'checking') {
    return {
      diagnosis: params.diagnosis,
      action: 'unchanged',
    }
  }
  if (params.madeProgress) {
    return {
      diagnosis: {
        ...params.diagnosis,
        status: 'resolved',
      },
      action: 'resolved',
    }
  }

  const activeTrigger = params.activeTrigger
  const minimumVerificationFrames = params.minimumVerificationFrames ?? 2
  if (
    !activeTrigger
    || activeTrigger.kind !== params.diagnosis.trigger.kind
    || (params.verificationFramesElapsed ?? 0) < minimumVerificationFrames
  ) {
    return {
      diagnosis: params.diagnosis,
      action: 'unchanged',
    }
  }

  const evidenceRefs = unique([
    ...params.diagnosis.evidenceRefs,
    ...activeTrigger.evidenceRefs,
  ])
  if (params.diagnosis.retryBudget > 0) {
    return {
      diagnosis: {
        ...params.diagnosis,
        status: 'open',
        trigger: activeTrigger,
        evidenceRefs,
        correctionRequirements: unique([
          ...params.diagnosis.correctionRequirements,
          'The previous correction failed verification; choose a different hypothesis or falsification check.',
        ]),
      },
      action: 'replan',
    }
  }

  return {
    diagnosis: {
      ...params.diagnosis,
      status: 'inconclusive',
      trigger: activeTrigger,
      evidenceRefs,
      correctionRequirements: unique([
        ...params.diagnosis.correctionRequirements,
        'Diagnostic retry budget is exhausted; stop input safely and require new evidence or operator review.',
      ]),
    },
    action: 'safe_stop',
  }
}

export function createAgentDiagnosticTrigger(params: {
  kind: AgentDiagnosticTriggerKind
  observations: readonly AgentProgressObservation[]
  summary: string
  approachSignatures?: readonly string[]
  includeObservationSignatures?: boolean
}): AgentDiagnosticTrigger {
  const latest = params.observations.at(-1)!
  const obsSignatures = params.includeObservationSignatures === false
    ? []
    : params.observations.flatMap(observation => [
        observation.taskOwnerSignature,
        observation.taskSignature,
        observation.actionSignature,
      ].filter((value): value is string => !!value))
  return {
    triggerId: `diagnostic-trigger:${latest.frameId}:${params.kind}`,
    kind: params.kind,
    frameId: latest.frameId,
    count: params.observations.length,
    summary: params.summary,
    approachSignatures: unique([
      ...(params.approachSignatures ?? []),
      ...obsSignatures,
    ]),
    evidenceRefs: unique(params.observations.flatMap(observation => observation.evidenceRefs)),
  }
}

function detectStructuralStrategicRegression(
  history: readonly AgentProgressObservation[],
): AgentDiagnosticTrigger | undefined {
  const latest = history.at(-1)
  if (!latest)
    return undefined

  const passWindow = trailing(history, 2)
  if (
    passWindow.length === 2
    && passWindow.every(obs =>
      obs.isPassOrNoop === true
      && Array.isArray(obs.availableActionCategories)
      && obs.availableActionCategories.some(cat => cat !== 'pass' && cat !== 'noop'),
    )
    && !objectiveImprovedInWindow(passWindow)
  ) {
    return createAgentDiagnosticTrigger({
      kind: 'strategic_regression',
      observations: passWindow,
      summary: `Consecutive ${passWindow.length} passive pass/no-op decisions occurred while non-pass actionable candidates were available without objective progress.`,
      approachSignatures: unique([
        'category:pass',
        ...passWindow.map(obs => obs.actionCategory ? `category:${obs.actionCategory}` : '').filter(Boolean),
      ]),
      includeObservationSignatures: false,
    })
  }

  const monoWindow = trailing(history, 3)
  if (
    monoWindow.length === 3
    && !!latest.actionCategory
    && latest.isPassOrNoop !== true
    && monoWindow.every(obs =>
      obs.actionCategory === latest.actionCategory
      && Array.isArray(obs.availableActionCategories)
      && obs.availableActionCategories.some(cat => cat !== latest.actionCategory && cat !== 'pass' && cat !== 'noop'),
    )
    && !objectiveImprovedInWindow(monoWindow)
  ) {
    return createAgentDiagnosticTrigger({
      kind: 'strategic_regression',
      observations: monoWindow,
      summary: `Monoculture action pattern repeated category "${latest.actionCategory}" ${monoWindow.length} times despite alternative actionable categories without objective score gain.`,
      approachSignatures: [`category:${latest.actionCategory}`],
      includeObservationSignatures: false,
    })
  }

  const targetWindow = trailing(history, 3)
  if (
    targetWindow.length === 3
    && !!latest.targetKey
    && targetWindow.every(obs =>
      obs.targetKey === latest.targetKey
      && Array.isArray(obs.availableTargetKeys)
      && obs.availableTargetKeys.some(key => key !== latest.targetKey),
    )
    && !objectiveImprovedInWindow(targetWindow)
  ) {
    return createAgentDiagnosticTrigger({
      kind: 'strategic_regression',
      observations: targetWindow,
      summary: `Repeated saturation on target "${latest.targetKey}" across ${targetWindow.length} actions while other targets remained available without objective gain.`,
      approachSignatures: [`target:${latest.targetKey}`],
      includeObservationSignatures: false,
    })
  }

  return undefined
}

function objectiveImprovedInWindow(window: readonly AgentProgressObservation[]) {
  const firstScore = window[0]?.objectiveScore
  const lastScore = window.at(-1)?.objectiveScore
  if (firstScore !== undefined && lastScore !== undefined)
    return lastScore > firstScore
  return window.some(obs => obs.objectiveProgress === true)
}

function trigger(
  kind: AgentDiagnosticTriggerKind,
  observations: readonly AgentProgressObservation[],
  summary: string,
): AgentDiagnosticTrigger {
  return createAgentDiagnosticTrigger({ kind, observations, summary })
}

function diagnosticSeed(kind: AgentDiagnosticTriggerKind): {
  layer: AgentDiagnosticLayer
  claim: string
  confidence: number
  falsificationCheck: string
  recommendedCheck: string
  correctionRequirement: string
} {
  switch (kind) {
    case 'task_budget_exhausted':
      return {
        layer: 'strategy',
        claim: 'The delegated task reached its signed budget boundary without completing the objective, so an unchanged renewal would repeat the same bounded approach.',
        confidence: 0.95,
        falsificationCheck: 'A materially different bounded task completes or returns new node-level evidence that changes the failed task contract.',
        recommendedCheck: 'Inspect the exhausted task signature, its terminal report, and untried evidence or task alternatives.',
        correctionRequirement: 'Do not renew the exact task contract; change the approach, gather missing evidence, or select a different bounded subgoal.',
      }
    case 'provider_unavailable':
      return {
        layer: 'provider',
        claim: 'The selected model lane is unavailable or exceeding its invocation contract.',
        confidence: 0.95,
        falsificationCheck: 'A health check and one bounded invocation succeed on the same lane.',
        recommendedCheck: 'Check adapter health, then let orchestration select the next registered fallback.',
        correctionRequirement: 'Change model lane through orchestration policy without changing the game task.',
      }
    case 'unexpected_effect':
      return {
        layer: 'tool',
        claim: 'The prepared tool contract does not match the side effect produced by execution.',
        confidence: 0.9,
        falsificationCheck: 'A transaction receipt proves the observed effect was declared and expected.',
        recommendedCheck: 'Compare prepared expected effects, delivered actions, and the post-action observation.',
        correctionRequirement: 'Reclassify or recompile the tool call before another side-effecting dispatch.',
      }
    case 'boundary_suppression_loop':
      return {
        layer: 'orchestrator',
        claim: 'A boundary policy repeatedly blocks an otherwise prepared action using stale or mis-scoped state.',
        confidence: 0.9,
        falsificationCheck: 'The boundary evidence changes between attempts or the prepared action is actually dispatched.',
        recommendedCheck: 'Compare the boundary subject, canonical event outcome, and dispatch receipt.',
        correctionRequirement: 'Resolve or invalidate the boundary before retrying the prepared action.',
      }
    case 'state_conflict':
      return {
        layer: 'state',
        claim: 'Canonical state and current typed observation disagree at a decision-critical boundary.',
        confidence: 0.85,
        falsificationCheck: 'Independent typed evidence reconciles both values to the same event subject and revision.',
        recommendedCheck: 'Audit evidence ownership, subject identity, timeline, and state revision.',
        correctionRequirement: 'Reconcile state before planning another side-effecting action.',
      }
    case 'repeated_action_no_progress':
      return {
        layer: 'strategy',
        claim: 'The strategy repeats an action whose expected progress condition is not being met.',
        confidence: 0.8,
        falsificationCheck: 'A typed receipt proves progress after the repeated action.',
        recommendedCheck: 'Compare the failed action signature with unexplored alternatives and stop conditions.',
        correctionRequirement: 'Select a materially different approach or obtain new evidence.',
      }
    case 'loop_no_progress':
      return {
        layer: 'strategy',
        claim: 'The agent is trapped in a closed multi-step state-action cycle without discovering new state-graph edges or objective progress.',
        confidence: 0.9,
        falsificationCheck: 'An untried action or target transitions out of the closed state cycle or advances objective progress.',
        recommendedCheck: 'Inspect all actions and scenes in the detected cycle and pick an untried direction, target, or control outside the loop.',
        correctionRequirement: 'Break the closed state-action loop by selecting an untried action or target outside the cycle and verify transition to a non-looping state.',
      }
    case 'task_oscillation_no_progress':
      return {
        layer: 'orchestrator',
        claim: 'The orchestrator is switching between incompatible task owners without resolving the current surface.',
        confidence: 0.9,
        falsificationCheck: 'One task owns the observed surface and produces either a typed dispatch receipt or an explicit terminal return.',
        recommendedCheck: 'Compare the alternating task contracts with the unchanged topmost screen and its owning domain state machine.',
        correctionRequirement: 'Invalidate both oscillating task signatures, establish one surface owner, and choose a non-repeated resolving task.',
      }
    case 'no_action_stall':
      return {
        layer: 'orchestrator',
        claim: 'The active task is not reaching an eligible dispatch or an explicit return boundary.',
        confidence: 0.75,
        falsificationCheck: 'A tool dispatch receipt or terminal node report appears.',
        recommendedCheck: 'Inspect task gate, tool eligibility, budgets, and boundary precedence.',
        correctionRequirement: 'Return control with a typed failure or issue an eligible, verifiable task.',
      }
    case 'strategic_regression':
      return {
        layer: 'strategy',
        claim: 'Although executed actions are syntactically legal, the tactical distribution shows a stagnant pattern (passive pass streak, action-category monoculture, or saturated single-target commitment) despite viable alternatives.',
        confidence: 0.85,
        falsificationCheck: 'Switching to an alternative action category or untried target advances objective progress.',
        recommendedCheck: 'Compare the repeated category/target against unused legal categories and untried targets.',
        correctionRequirement: 'Switch tactical category or shift commitment to an untried target and verify observable state progress.',
      }
  }
}

function normalizeHypothesis(
  value: unknown,
  index: number,
  allowedEvidenceRefs: ReadonlySet<string>,
) {
  const record = asRecord(value)
  const layer = asDiagnosticLayer(record.layer)
  const claim = asString(record.claim)
  const falsificationCheck = asString(record.falsificationCheck)
  const recommendedCheck = asString(record.recommendedCheck)
  const evidenceRefs = allowedStringArray(record.evidenceRefs, allowedEvidenceRefs)
  if (!layer || !claim || !falsificationCheck || !recommendedCheck || evidenceRefs.length === 0)
    return undefined
  return {
    hypothesisId: asString(record.hypothesisId) ?? `hypothesis:model:${index + 1}`,
    layer,
    claim,
    confidence: clamp(asNumber(record.confidence) ?? 0.5, 0, 1),
    evidenceRefs,
    falsificationCheck,
    recommendedCheck,
  }
}

function trailing<Value>(values: readonly Value[], count: number) {
  return values.slice(Math.max(0, values.length - count))
}

function sameOptionalString(left: string | undefined, right: string | undefined) {
  return left === right
}

function taskOwnerSignature(observation: AgentProgressObservation) {
  return observation.taskOwnerSignature ?? observation.taskSignature
}

function hasVerifiedNoProgress(observation: AgentProgressObservation) {
  return observation.progressStatus
    ? observation.progressStatus === 'verified_no_progress'
    : observation.progress === false
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {}
}

function asString(value: unknown) {
  return typeof value === 'string' && value.trim() ? value.trim() : undefined
}

function asStringArray(value: unknown) {
  return Array.isArray(value)
    ? value.flatMap(item => asString(item) ?? [])
    : []
}

function allowedStringArray(value: unknown, allowed: ReadonlySet<string>) {
  return asStringArray(value).filter(item => allowed.has(item))
}

function asNumber(value: unknown) {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

function asDiagnosticLayer(value: unknown) {
  return typeof value === 'string' && DIAGNOSTIC_LAYERS.has(value as AgentDiagnosticLayer)
    ? value as AgentDiagnosticLayer
    : undefined
}

function asDiagnosticStatus(value: unknown): AgentDiagnosticAssessment['status'] | undefined {
  return value === 'open' || value === 'checking' || value === 'resolved' || value === 'inconclusive'
    ? value
    : undefined
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value))
}

function clampInteger(value: number, min: number, max: number) {
  return Math.round(clamp(value, min, max))
}

function unique(values: readonly string[]) {
  return [...new Set(values)]
}
