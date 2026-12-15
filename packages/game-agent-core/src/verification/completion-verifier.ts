import type {
  AtomicSurfaceObservation,
  GameValidationProfile,
  OfflineEvaluatedState,
  SuccessCriteriaConfig,
} from '../contracts/surface'
import type {
  CompletionCriticAdapter,
  CompletionCriticRequest,
  CompletionSource,
  CompletionVerificationRecord,
  NarrativeEvidenceEntry,
} from '../contracts/trace'
import type { RuntimeTuning } from '../contracts/tuning'

import { DEFAULT_RUNTIME_TUNING } from '../contracts/tuning'
import { hammingDistanceHex } from '../memory/visual-place-memory'

export const COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION = 'critic-goal-verifier.v2'

export const FORBIDDEN_UNCALIBRATED_CRITIC_MODELS = [
  'gemini-2.5-flash',
  'gemini-2.5-flash-lite',
  'gemini-2.0-flash',
  'gemini-1.5-flash',
] as const

export const COMPLETION_CRITIC_SYSTEM_PROMPT = [
  'You are AIRI Completion Critic, a blind, objective visual & narrative referee verifying whether a game agent has genuinely completed its assigned scenario goal on CURRENT_FRAME.',
  'Judge ONLY from observable visual facts in the attached frames (START_FRAME, optional PREV_FRAME, and CURRENT_FRAME) and concrete entries in Episode Key Text Evidence Log.',
  '',
  'Mandatory Verification Rules:',
  '1. Cite concrete visual evidence visible in CURRENT_FRAME (contrasting with START_FRAME / PREV_FRAME when relevant) AND/OR cite specific [step N] entries from Episode Key Text Evidence Log.',
  '2. History-Dependent Goals Gate (CRITICAL): When the goal requires completing a prior interaction, healing, item pickup, or winning (not fleeing) a battle before reaching a calm screen, an end-looking CURRENT_FRAME alone (e.g. standing in front of a counter with no dialogue open, or standing on a tile where an item may be occluded) is NOT sufficient. The required event MUST be proven either visually across START_FRAME/PREV_FRAME/CURRENT_FRAME or by a concrete [step N] entry in Episode Key Text Evidence Log:',
  '   - If Episode Key Text Evidence Log or frames show the interaction never happened, only reached an opening greeting, fled ("逃脱") instead of winning, or the target item remains uncollected, output verdict="not_achieved".',
  '   - If Episode Key Text Evidence Log is unavailable (status=unavailable_no_ocr) and the attached frames alone cannot distinguish true completion from an uncompleted look-alike state, output verdict="unverified".',
  '3. Active Dialogue / Menu / Animation Gate (CRITICAL): In pixel/RPG or story games, if an active dialogue box, battle text box, menu/map overlay, continuation cursor (▼), or mid-animation prompt (e.g. "请耐心等待", "获得了...经验值") is still open on CURRENT_FRAME when the goal requires finishing the interaction/healing/battle or returning to free map control, you MUST output verdict="not_achieved".',
  '4. Transition / Dark Frame Gate: If CURRENT_FRAME is black/fading or mid-screen-transition, output verdict="not_achieved".',
  '5. If the frames and evidence log are corrupted or insufficient to tell whether the goal is met, output verdict="unverified".',
  '',
  'Output ONE strict JSON object only (no markdown fences):',
  '{"verdict":"achieved"|"not_achieved"|"unverified","evidence":"concise factual justification citing CURRENT_FRAME/START_FRAME/PREV_FRAME visuals and [step N] log entries when used"}',
].join('\n')

function cleanNarrativeDisplayText(text: string): string {
  return text.replace(/\s+/g, ' ').trim().slice(0, 220)
}

function normalizeNarrativeDedupKey(text: string): string {
  return cleanNarrativeDisplayText(text)
    .replace(/([\u3000-\u9FFF\uFF00-\uFFEF])\s+(?=[\u3000-\u9FFF\uFF00-\uFFEF])/g, '$1')
    .toLowerCase()
}

export function appendNarrativeEvidence(
  log: readonly NarrativeEvidenceEntry[],
  candidate: NarrativeEvidenceEntry,
): NarrativeEvidenceEntry[] {
  const cleaned = cleanNarrativeDisplayText(candidate.text)
  const dedupKey = normalizeNarrativeDedupKey(cleaned)
  if (dedupKey.length < 2)
    return [...log]
  const last = log.at(-1)
  if (last && normalizeNarrativeDedupKey(last.text) === dedupKey)
    return [...log]
  return [
    ...log,
    {
      stepIndex: candidate.stepIndex,
      source: candidate.source,
      text: cleaned,
    },
  ]
}

export function selectBudgetedNarrativeEvidence(
  entries: readonly NarrativeEvidenceEntry[],
  options: {
    maxItems?: number
    maxChars?: number
  } = {},
): NarrativeEvidenceEntry[] {
  const maxItems = Math.max(1, options.maxItems ?? DEFAULT_RUNTIME_TUNING.budgets.maxNarrativeEvidenceItems)
  const maxChars = Math.max(80, options.maxChars ?? DEFAULT_RUNTIME_TUNING.budgets.maxNarrativeEvidenceChars)

  // Deduplicate identical normalized lines while preserving chronological milestone order
  const dedupedReverse: NarrativeEvidenceEntry[] = []
  const seen = new Set<string>()
  for (let i = entries.length - 1; i >= 0; i--) {
    const item = entries[i]!
    const cleaned = cleanNarrativeDisplayText(item.text)
    const dedupKey = normalizeNarrativeDedupKey(cleaned)
    if (dedupKey.length < 2 || seen.has(dedupKey))
      continue
    seen.add(dedupKey)
    dedupedReverse.push({
      stepIndex: item.stepIndex,
      source: item.source,
      text: cleaned,
    })
  }

  const selectedReverse: NarrativeEvidenceEntry[] = []
  let usedChars = 0
  for (const item of dedupedReverse) {
    if (selectedReverse.length >= maxItems)
      break
    const formattedLen = `- [step ${item.stepIndex}] (${item.source}) ${item.text}`.length + 1
    if (selectedReverse.length > 0 && usedChars + formattedLen > maxChars)
      break
    selectedReverse.push(item)
    usedChars += formattedLen
  }

  return selectedReverse.reverse()
}

export function buildCompletionCriticPrompts(params: {
  gameId: string
  goal: string
  stepIndex: number
  trigger: CompletionCriticRequest['trigger']
  frameLabels: readonly string[]
  narrativeEvidence?: readonly NarrativeEvidenceEntry[]
  narrativeCollectionEnabled?: boolean
  maxNarrativeEvidenceItems?: number
  maxNarrativeEvidenceChars?: number
}): {
  system: string
  user: string
} {
  const budgeted = selectBudgetedNarrativeEvidence(params.narrativeEvidence ?? [], {
    maxItems: params.maxNarrativeEvidenceItems,
    maxChars: params.maxNarrativeEvidenceChars,
  })
  const logStatus = budgeted.length > 0
    ? 'collected_readonly'
    : (params.narrativeCollectionEnabled ? 'collected_readonly_empty' : 'unavailable_no_ocr')
  const logBody = budgeted.length > 0
    ? budgeted.map(item => `- [step ${item.stepIndex}] (${item.source}) ${item.text}`).join('\n')
    : (params.narrativeCollectionEnabled
        ? '(no dialogue or narrative text has appeared in this episode so far)'
        : '(text/OCR log unavailable for this run; rely strictly on attached frames, and output verdict="unverified" if historical proof outside the attached frames is required)')

  return {
    system: COMPLETION_CRITIC_SYSTEM_PROMPT,
    user: [
      `Game ID: ${params.gameId}`,
      `Scenario Goal: ${params.goal}`,
      `Step Index: ${params.stepIndex}`,
      `Verification Trigger: ${params.trigger}`,
      `Attached Frames: ${params.frameLabels.join(' -> ')}`,
      `Episode Key Text Evidence Log (status=${logStatus}):\n${logBody}`,
      '',
      'Verify whether Scenario Goal is ALREADY completely satisfied on CURRENT_FRAME under all Mandatory Verification Rules. Output JSON only.',
    ].join('\n'),
  }
}

/**
 * Formats the frozen `v2.1` scratchpad feedback line injected into the next step
 * whenever a model's `goalStatus="achieved"` claim is rejected by the runtime verifier.
 */
export function formatCompletionRejectionScratchpad(record: CompletionVerificationRecord): string {
  return `[Completion Verifier Rejected goalStatus="achieved" (${record.verifier.kind})]: ${record.evidence} Do NOT claim goalStatus="achieved" yet; complete the remaining interaction/closing steps first.`
}

export function isObservationFrameStable(
  obs: AtomicSurfaceObservation,
  tuning: RuntimeTuning = DEFAULT_RUNTIME_TUNING,
): { stable: boolean, reason?: string } {
  const fm = obs.frameMetrics
  if (fm?.isDarkFrame)
    return { stable: false, reason: 'Current frame is dark/transitioning (isDarkFrame=true).' }
  if (fm?.meanLuminance !== undefined && fm.meanLuminance < tuning.perception.darkFrameLuminance) {
    return {
      stable: false,
      reason: `Current frame luminance (${fm.meanLuminance.toFixed(1)}) is below dark-frame threshold (${tuning.perception.darkFrameLuminance}).`,
    }
  }
  const diffPrev = obs.diffFromPrevious?.pixelDiffRatio
  if (diffPrev !== undefined && diffPrev > tuning.perception.pixelSceneCutDiff) {
    return {
      stable: false,
      reason: `Current frame just experienced a large scene transition (pixelDiffRatio=${diffPrev.toFixed(4)} > ${tuning.perception.pixelSceneCutDiff}); wait 1 settled frame.`,
    }
  }
  return { stable: true }
}

function extractActiveDialogTextFromObservation(
  obs: AtomicSurfaceObservation,
  bottomOcrText?: string,
): string | undefined {
  if (bottomOcrText && bottomOcrText.trim().length >= 2)
    return bottomOcrText.replace(/\s+/g, ' ').trim().slice(0, 140)

  for (const block of obs.visibleTextBlocks) {
    const region = block.region.toLowerCase()
    const txt = block.text.replace(/\s+/g, ' ').trim()
    if (!txt)
      continue
    if (region.includes('dialog') || region.includes('bottom') || region.includes('message') || region.includes('textbox'))
      return txt.slice(0, 140)
  }

  if (obs.hasActiveDialog)
    return 'hasActiveDialog=true'

  return undefined
}

/**
 * Evaluates universal pixel-surface preconditions before admitting completion:
 * 1. Frame must be settled and non-dark;
 * 2. Unless `allowActiveDialog` is explicitly set, no active dialogue/typewriter box may be open.
 */
export function evaluatePixelCompletionPreconditions(params: {
  observation: AtomicSurfaceObservation
  tuning?: RuntimeTuning
  bottomOcrText?: string
  allowActiveDialog?: boolean
}): { passed: boolean, reason?: string } {
  const tuning = params.tuning ?? DEFAULT_RUNTIME_TUNING
  const stability = isObservationFrameStable(params.observation, tuning)
  if (!stability.stable)
    return { passed: false, reason: stability.reason }

  if (!params.allowActiveDialog) {
    const dialogText = extractActiveDialogTextFromObservation(params.observation, params.bottomOcrText)
    if (dialogText) {
      return {
        passed: false,
        reason: `Active dialogue/text box is still open on screen (${dialogText}).`,
      }
    }
  }

  return { passed: true }
}

function matchesExpectedTextPattern(haystack: string, pattern: string): boolean {
  const trimmed = pattern.trim()
  if (!trimmed)
    return true
  if (trimmed.startsWith('/') && trimmed.lastIndexOf('/') > 0) {
    const lastSlash = trimmed.lastIndexOf('/')
    const body = trimmed.slice(1, lastSlash)
    const flags = trimmed.slice(lastSlash + 1) || 'i'
    try {
      return new RegExp(body, flags).test(haystack)
    }
    catch {
      return haystack.toLowerCase().includes(trimmed.toLowerCase())
    }
  }
  return haystack.toLowerCase().includes(trimmed.toLowerCase())
}

export function hasPositiveCompletionTarget(criteria: SuccessCriteriaConfig): boolean {
  const hasNonEmptyText = criteria.text !== undefined && (
    Array.isArray(criteria.text)
      ? criteria.text.some(t => typeof t === 'string' && t.trim().length > 0)
      : (typeof criteria.text === 'string' && criteria.text.trim().length > 0)
  )
  return hasNonEmptyText
    || (criteria.scene_reached !== undefined && criteria.scene_reached !== false)
}

/**
 * Evaluates declarative `SuccessCriteriaConfig` (`stableFrames`, `noActiveDialog`, `text`, `scene_reached`).
 */
export function evaluateDeclarativeSuccessCriteria(params: {
  criteria: SuccessCriteriaConfig
  observation: AtomicSurfaceObservation
  consecutiveStableFrames: number
  bottomOcrText?: string
  tuning?: RuntimeTuning
}): { passed: boolean, evidence: string } {
  const tuning = params.tuning ?? DEFAULT_RUNTIME_TUNING
  const { criteria, observation } = params
  const unmet: string[] = []
  const met: string[] = []

  if (criteria.stableFrames !== undefined) {
    const required = Math.max(1, Math.round(criteria.stableFrames))
    if (params.consecutiveStableFrames < required)
      unmet.push(`stableFrames ${params.consecutiveStableFrames} < required ${required}`)
    else
      met.push(`stableFrames=${params.consecutiveStableFrames}>=${required}`)
  }

  if (criteria.noActiveDialog === true) {
    const dialogText = extractActiveDialogTextFromObservation(observation, params.bottomOcrText)
    if (dialogText)
      unmet.push(`active dialog still open (${dialogText})`)
    else
      met.push('noActiveDialog=true')
  }

  if (criteria.text !== undefined) {
    const patterns = Array.isArray(criteria.text) ? criteria.text : [criteria.text]
    const allVisibleText = [
      ...observation.visibleTextBlocks.map(b => b.text),
      ...observation.elements.map(e => `${e.name} ${e.description ?? ''}`),
      params.bottomOcrText ?? '',
    ].join('\n')
    for (const pat of patterns) {
      if (!matchesExpectedTextPattern(allVisibleText, pat))
        unmet.push(`missing required text "${pat}"`)
      else
        met.push(`matched text "${pat}"`)
    }
  }

  if (criteria.scene_reached !== undefined && criteria.scene_reached !== false) {
    const spec = typeof criteria.scene_reached === 'object' ? criteria.scene_reached : {}
    const minDiff = spec.minDiffFromStart ?? (spec.perceptualHash || spec.urlIncludes || spec.titleIncludes ? undefined : 0.3)
    if (minDiff !== undefined) {
      const actualDiff = observation.frameMetrics?.diffFromStart ?? 0
      if (actualDiff < minDiff)
        unmet.push(`diffFromStart ${actualDiff.toFixed(4)} < required ${minDiff}`)
      else
        met.push(`diffFromStart=${actualDiff.toFixed(4)}>=${minDiff}`)
    }
    if (spec.perceptualHash) {
      const actualPh = observation.frameMetrics?.perceptualHash ?? ''
      const maxDist = spec.maxHammingDistance ?? tuning.perception.placeMatchThreshold
      const dist = hammingDistanceHex(actualPh, spec.perceptualHash)
      if (!Number.isFinite(dist) || dist > maxDist)
        unmet.push(`perceptualHash distance ${dist} > max ${maxDist}`)
      else
        met.push(`scene perceptualHash matched (dist=${dist}<=${maxDist})`)
    }
    if (spec.urlIncludes) {
      const url = observation.url ?? ''
      if (!url.toLowerCase().includes(spec.urlIncludes.toLowerCase()))
        unmet.push(`URL "${url}" does not include "${spec.urlIncludes}"`)
      else
        met.push(`urlIncludes="${spec.urlIncludes}"`)
    }
    if (spec.titleIncludes) {
      const title = observation.title ?? ''
      if (!title.toLowerCase().includes(spec.titleIncludes.toLowerCase()))
        unmet.push(`title "${title}" does not include "${spec.titleIncludes}"`)
      else
        met.push(`titleIncludes="${spec.titleIncludes}"`)
    }
  }

  if (unmet.length > 0) {
    return {
      passed: false,
      evidence: `Success criteria unmet: ${unmet.join('; ')}.`,
    }
  }

  return {
    passed: true,
    evidence: `Success criteria satisfied: ${met.join(', ') || 'all conditions met'}.`,
  }
}

export async function verifyStepCompletion(params: {
  sessionId: string
  stepIndex: number
  profile: GameValidationProfile
  afterEval: OfflineEvaluatedState
  afterObs: AtomicSurfaceObservation
  isPixelObs: boolean
  chosenGoalStatus: 'in_progress' | 'achieved' | 'need_long_horizon'
  actionDispatchedCleanly?: boolean
  enableModelGoalCompletion?: boolean
  isProactiveCandidate: boolean
  triggerMode?: 'model_claim' | 'proactive_candidate' | 'pending_clear_candidate' | 'rescore'
  consecutiveStableFrames: number
  tuning?: RuntimeTuning
  narrativeEvidence?: readonly NarrativeEvidenceEntry[]
  narrativeCollectionEnabled?: boolean
  readBottomOcrText?: () => Promise<string | undefined>
  criticAdapter?: CompletionCriticAdapter
  startFrame?: { base64?: string, path?: string }
  previousFrame?: { base64?: string, path?: string }
  currentFrame: { base64?: string, path?: string }
}): Promise<{
  record?: CompletionVerificationRecord
  completed: boolean
  terminalOutcome?: 'win' | 'loss' | 'draw' | 'completed' | 'completed_provisional'
  completionSource?: CompletionSource
  rejectedModelClaim: boolean
}> {
  const tuning = params.tuning ?? DEFAULT_RUNTIME_TUNING
  const isPendingClearVerification = params.triggerMode === 'pending_clear_candidate'
  const rawModelClaimed = params.chosenGoalStatus === 'achieved'
  const dispatchedCleanly = params.actionDispatchedCleanly ?? true
  const goalCompletionEnabled = params.enableModelGoalCompletion ?? true
  // `M13-1-R4 P1-10B`: `pending_clear_candidate` runs an independent verification path that NEVER trusts
  // model self-claim and NEVER short-circuits on `enableModelGoalCompletion === false`!
  const modelClaimed = !isPendingClearVerification
    && rawModelClaimed
    && (goalCompletionEnabled || params.triggerMode === 'rescore')
  const hasTerminalEvaluator = Boolean(params.profile.evaluator?.terminalPatterns)

  // 1. Evaluator Terminal Rules (authoritative when `terminalOutcome` is known; provisional across BOTH
  //    declarative and custom evaluators when `isTerminal && terminalOutcome === undefined`, `M13-1-R5 P0-04 A`!)
  if (params.afterEval.isTerminal && params.afterEval.terminalOutcome !== undefined) {
    const resolvedTerminalOutcome = params.afterEval.terminalOutcome
    const record: CompletionVerificationRecord = {
      stepIndex: params.stepIndex,
      trigger: 'evaluator',
      verdict: 'achieved',
      evidence: `Evaluator matched terminal outcome "${params.afterEval.terminalOutcome}".`,
      verifier: { kind: 'evaluator' },
      completionSource: 'evaluator',
    }
    return {
      record,
      completed: true,
      terminalOutcome: resolvedTerminalOutcome,
      completionSource: 'evaluator',
      rejectedModelClaim: false,
    }
  }
  if (params.afterEval.isTerminal && params.afterEval.terminalOutcome === undefined && !isPendingClearVerification) {
    const record: CompletionVerificationRecord = {
      stepIndex: params.stepIndex,
      trigger: 'evaluator',
      verdict: 'achieved',
      evidence: 'Evaluator signaled terminal state with unspecified outcome; holding as provisional clear candidate.',
      verifier: { kind: 'evaluator' },
      completionSource: 'evaluator',
    }
    return {
      record,
      completed: true,
      terminalOutcome: 'completed_provisional',
      completionSource: 'evaluator',
      rejectedModelClaim: false,
    }
  }
  if (hasTerminalEvaluator) {
    // When `isPendingClearVerification` is active and declarative evaluator did NOT fire an authoritative
    // terminal outcome yet, fall through to independent `successCriteria` / `criticAdapter` verification if configured!
    const hasIndependentSecondaryVerifier = isPendingClearVerification
      && Boolean(
        params.criticAdapter
        || (params.profile.successCriteria && hasPositiveCompletionTarget(params.profile.successCriteria)),
      )
    if (!hasIndependentSecondaryVerifier) {
      if (rawModelClaimed && !isPendingClearVerification) {
        const record: CompletionVerificationRecord = {
          stepIndex: params.stepIndex,
          trigger: 'model_claim',
          verdict: 'not_achieved',
          evidence: 'Declarative terminal evaluator pattern has not been reached yet.',
          verifier: { kind: 'evaluator' },
        }
        return {
          record,
          completed: false,
          rejectedModelClaim: true,
        }
      }
      return { completed: false, rejectedModelClaim: false }
    }
  }

  if (modelClaimed && !dispatchedCleanly && params.triggerMode !== 'rescore') {
    const record: CompletionVerificationRecord = {
      stepIndex: params.stepIndex,
      trigger: 'model_claim',
      verdict: 'not_achieved',
      evidence: 'Action on the completion-claiming step was blocked or experienced unexpected effects.',
      verifier: { kind: 'pixel_precondition' },
    }
    return {
      record,
      completed: false,
      rejectedModelClaim: true,
    }
  }

  const hasPositiveCriteriaTarget = Boolean(
    params.profile.successCriteria && hasPositiveCompletionTarget(params.profile.successCriteria),
  )
  const shouldCheckThisStep = isPendingClearVerification
    || modelClaimed
    || (goalCompletionEnabled && params.isProactiveCandidate)
    || params.triggerMode === 'rescore'
    || (goalCompletionEnabled && hasPositiveCriteriaTarget)
  if (!shouldCheckThisStep)
    return { completed: false, rejectedModelClaim: false }

  const allowActiveDialog = params.profile.successCriteria?.noActiveDialog === false
    || params.profile.successCriteria?.text !== undefined

  let bottomOcrText: string | undefined
  if (params.isPixelObs && !allowActiveDialog && (modelClaimed || params.triggerMode === 'rescore') && params.readBottomOcrText) {
    try {
      bottomOcrText = await params.readBottomOcrText()
    }
    catch {
      bottomOcrText = undefined
    }
  }

  // Pixel universal stability & closed-dialog preconditions
  if (params.isPixelObs) {
    // Notice: for `rescore` or `model_claim` where `afterObs` has `pixelDiffRatio > pixelSceneCutDiff`
    // only on the exact transition step, `evaluatePixelCompletionPreconditions` rejects premature claims
    // during dark/cut frames; for `rescore` on a settled final frame, `pixelDiffRatio` is small.
    const pre = evaluatePixelCompletionPreconditions({
      observation: params.afterObs,
      tuning,
      bottomOcrText,
      allowActiveDialog,
    })
    if (!pre.passed) {
      if (modelClaimed || params.triggerMode === 'rescore') {
        const record: CompletionVerificationRecord = {
          stepIndex: params.stepIndex,
          trigger: params.triggerMode ?? 'model_claim',
          verdict: 'not_achieved',
          evidence: pre.reason ?? 'Pixel stability/dialog precondition failed.',
          verifier: { kind: 'pixel_precondition' },
        }
        return {
          record,
          completed: false,
          rejectedModelClaim: modelClaimed,
        }
      }
      return { completed: false, rejectedModelClaim: false }
    }
  }

  // 2. Declarative `successCriteria` (when provided by profile or knowledge pack)
  if (params.profile.successCriteria) {
    const hasPositiveTarget = hasPositiveCompletionTarget(params.profile.successCriteria)
    const critEval = evaluateDeclarativeSuccessCriteria({
      criteria: params.profile.successCriteria,
      observation: params.afterObs,
      consecutiveStableFrames: params.consecutiveStableFrames,
      bottomOcrText,
      tuning,
    })
    if (critEval.passed && hasPositiveTarget) {
      const source: CompletionSource = modelClaimed ? 'success_criteria' : 'verifier_detected'
      const record: CompletionVerificationRecord = {
        stepIndex: params.stepIndex,
        trigger: params.triggerMode ?? (modelClaimed ? 'model_claim' : 'proactive_candidate'),
        verdict: 'achieved',
        evidence: critEval.evidence,
        verifier: { kind: 'success_criteria' },
        completionSource: source,
      }
      return {
        record,
        completed: true,
        terminalOutcome: 'completed',
        completionSource: source,
        rejectedModelClaim: false,
      }
    }
    if (!critEval.passed) {
      if (modelClaimed || params.triggerMode === 'rescore') {
        const record: CompletionVerificationRecord = {
          stepIndex: params.stepIndex,
          trigger: params.triggerMode ?? 'model_claim',
          verdict: 'not_achieved',
          evidence: critEval.evidence,
          verifier: { kind: 'success_criteria' },
        }
        return {
          record,
          completed: false,
          rejectedModelClaim: modelClaimed,
        }
      }
      return { completed: false, rejectedModelClaim: false }
    }
    // Preconditions-only `successCriteria` (e.g. `stableFrames` / `noActiveDialog` with no positive target)
    // passed its stability gate: fall through to Step 3 (Visual Critic Role) instead of granting blind completion!
  }

  // 3. Visual Critic Role (invoked on model `achieved` claim, settled proactive milestone, independent pending-clear follow-up, or rescore)
  if (!isPendingClearVerification && !modelClaimed && !params.isProactiveCandidate && params.triggerMode !== 'rescore')
    return { completed: false, rejectedModelClaim: false }

  const trigger = params.triggerMode ?? (modelClaimed ? 'model_claim' : 'proactive_candidate')
  if (!params.criticAdapter) {
    const record: CompletionVerificationRecord = {
      stepIndex: params.stepIndex,
      trigger,
      verdict: 'unverified',
      evidence: 'No completion critic adapter configured; refusing unverified completion claim.',
      verifier: { kind: 'fallback_unverified' },
    }
    return {
      record,
      completed: false,
      rejectedModelClaim: false,
    }
  }

  try {
    const budgetedEvidence = selectBudgetedNarrativeEvidence(params.narrativeEvidence ?? [], {
      maxItems: tuning.budgets.maxNarrativeEvidenceItems,
      maxChars: tuning.budgets.maxNarrativeEvidenceChars,
    })
    const criticRes = await params.criticAdapter.verifyCompletion({
      sessionId: params.sessionId,
      gameId: params.profile.gameId,
      goal: params.profile.goal,
      stepIndex: params.stepIndex,
      trigger,
      modelClaimedGoalStatus: params.chosenGoalStatus,
      narrativeEvidence: budgetedEvidence,
      narrativeCollectionEnabled: params.narrativeCollectionEnabled,
      startFrame: params.startFrame,
      previousFrame: params.previousFrame,
      currentFrame: params.currentFrame,
    })

    const verifierMeta: CompletionVerificationRecord['verifier'] = {
      kind: 'critic',
      model: criticRes.model,
      promptTemplateVersion: criticRes.promptTemplateVersion ?? COMPLETION_CRITIC_PROMPT_TEMPLATE_VERSION,
      ...(criticRes.calibrationRunId ? { calibrationRunId: criticRes.calibrationRunId } : {}),
      ...(criticRes.provisionalCalibration !== undefined ? { provisionalCalibration: criticRes.provisionalCalibration } : {}),
      ...(criticRes.fallbackFromModel ? { fallbackFromModel: criticRes.fallbackFromModel } : {}),
      ...(criticRes.fallbackReason ? { fallbackReason: criticRes.fallbackReason } : {}),
      latencyMs: criticRes.latencyMs,
      estimatedCostUsd: criticRes.estimatedCostUsd,
      inputTokens: criticRes.inputTokens,
      outputTokens: criticRes.outputTokens,
    }

    if (criticRes.verdict === 'achieved') {
      const source: CompletionSource = modelClaimed ? 'critic' : 'verifier_detected'
      const terminalOutcome = criticRes.provisionalCalibration ? 'completed_provisional' : 'completed'
      const record: CompletionVerificationRecord = {
        stepIndex: params.stepIndex,
        trigger,
        verdict: 'achieved',
        evidence: criticRes.evidence,
        verifier: verifierMeta,
        completionSource: source,
      }
      return {
        record,
        completed: true,
        terminalOutcome,
        completionSource: source,
        rejectedModelClaim: false,
      }
    }

    const record: CompletionVerificationRecord = {
      stepIndex: params.stepIndex,
      trigger,
      verdict: criticRes.verdict,
      evidence: criticRes.evidence,
      verifier: verifierMeta,
    }
    return {
      record,
      completed: false,
      rejectedModelClaim: modelClaimed && criticRes.verdict === 'not_achieved',
    }
  }
  catch (err) {
    // Fail-closed rule: critic failure/timeout MUST return `unverified`, never `completed`.
    const record: CompletionVerificationRecord = {
      stepIndex: params.stepIndex,
      trigger,
      verdict: 'unverified',
      evidence: `Completion critic failed or timed out: ${err instanceof Error ? err.message : String(err)}`,
      verifier: { kind: 'critic' },
    }
    return {
      record,
      completed: false,
      rejectedModelClaim: false,
    }
  }
}
