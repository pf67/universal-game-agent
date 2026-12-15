import type { ConsequenceLexicon } from '../contracts/consequence-policy'
import type { AtomicSurfaceObservation, AtomicUiElement } from '../contracts/surface'
import type { AtomicDecisionPayload } from '../contracts/trace'
import type { RuntimeTuning } from '../contracts/tuning'
import type {
  ActionCoolingRule,
  RecoveryInterventionKind,
  SemanticObservationSketch,
} from '../diagnostics/reflection/reflection-contracts'

import {
  isNonDestructiveActionButton,
  isReversibleNavigationButton,
  isSafeFallbackDomElement,
} from '../contracts/consequence-policy'
import { normalizeTextForNgrams } from '../diagnostics/reflection/information-gain'
import {
  buildCanonicalActionSignature,
  inferActionExpectation,
  isCancelKeyName,
  isConfirmActionSignature,
  isConfirmKeyName,
  matchesCoolingHub,
  normalizeCanonicalKeyName,
  normalizeCoolingSignature,
} from '../diagnostics/reflection/temporal-evidence'

const DIRECTIONAL_ROTATION = ['up', 'left', 'down', 'right'] as const

function isSafeNonNavControl(
  el: AtomicUiElement,
  navHeaderSafeTopPx: number,
  lexicon?: ConsequenceLexicon,
): boolean {
  if (!isSafeFallbackDomElement(el, navHeaderSafeTopPx))
    return false
  return isNonDestructiveActionButton(el, lexicon) || isReversibleNavigationButton(el, lexicon)
}

function isConfirmKeyProposal(proposedPayload: AtomicDecisionPayload): boolean {
  return proposedPayload.kind === 'act'
    && proposedPayload.action.op === 'press_key'
    && isConfirmKeyName(proposedPayload.action.key)
}

function parseCoordinateCoolingSignature(normSig: string): { x: number, y: number } | undefined {
  const m = /^click:xy\((-?\d+),(-?\d+)\)$/i.exec(normSig)
  if (!m)
    return undefined
  return { x: Number(m[1]), y: Number(m[2]) }
}

/**
 * Crucial invariant: Confirming/closing a modal prompt or dialogue feedback screen
 * (`dismiss_feedback`) is NEVER cooled or redirected, so `press_key a` / `click OK`
 * can always dismiss error popups and return cleanly to the decision hub!
 */
export function isNecessaryDismissAction(
  currentSketch: SemanticObservationSketch,
  proposedPayload: AtomicDecisionPayload,
  elements?: readonly AtomicUiElement[],
): boolean {
  if (currentSketch.interactionRole === 'modal_prompt' || currentSketch.interactionRole === 'dialogue_advance')
    return true
  const exp = inferActionExpectation(currentSketch, proposedPayload, elements)
  return exp.intent === 'dismiss_feedback'
}

/**
 * Shared cooling-edge equivalence predicate (`P1-F1-01` / `V1-05`) used identically by BOTH
 * decision-time arbitration (`doesProposalHitCoolingRule`) and post-step recovery grading (`sameCooledEdge`).
 * Unifies canonical signature normalization, `<= 24px` coordinate bucket tolerance, confirm-key semantics,
 * and focused-target / cursor-shift gating.
 */
export function doesActionMatchCooledSignature(params: {
  cooledActionSignature: string
  payload: AtomicDecisionPayload
  beforeSketch: SemanticObservationSketch
  beforeElements?: readonly AtomicUiElement[]
  originFocusedTarget?: string
  cursorShiftedSinceLastConfirm?: boolean
}): boolean {
  const normalizedRuleSig = normalizeCoolingSignature(params.cooledActionSignature)
  if (!normalizedRuleSig)
    return false

  const isConfirmProposal = isConfirmKeyProposal(params.payload)
  const isRuleConfirmAction = isConfirmActionSignature(normalizedRuleSig)

  if (params.originFocusedTarget && params.beforeSketch.focusedTarget) {
    if (normalizeTextForNgrams(params.beforeSketch.focusedTarget) !== normalizeTextForNgrams(params.originFocusedTarget))
      return false
  }
  else {
    if (params.originFocusedTarget) {
      const normRuleFocus = normalizeTextForNgrams(params.originFocusedTarget)
      const optionPool = params.beforeSketch.optionLabels.map(o => normalizeTextForNgrams(o)).join('|')
      if (normRuleFocus && optionPool && !optionPool.includes(normRuleFocus))
        return false
    }
    // `R1-06`: `cursorShiftedSinceLastConfirm` ONLY exempts a single confirm-key proposal
    // against a confirm-key cooling rule at this hub (never exempting DOM click/scroll/type/macro!).
    if (isConfirmProposal && isRuleConfirmAction && params.cursorShiftedSinceLastConfirm)
      return false
  }

  const proposedSig = normalizeCoolingSignature(
    buildCanonicalActionSignature(params.payload, params.beforeSketch, params.beforeElements),
  )
  if (proposedSig && proposedSig === normalizedRuleSig)
    return true

  // Coordinate bucket boundary tolerance (`R1-05` + `P1-F1-01`: e.g. `x=96 -> x=112` across a 32px bucket boundary)
  if (
    params.payload.kind === 'act'
    && params.payload.action.op === 'click'
    && !params.payload.action.ref
    && params.payload.action.x !== undefined
    && params.payload.action.y !== undefined
  ) {
    const ruleCoord = parseCoordinateCoolingSignature(normalizedRuleSig)
    if (ruleCoord) {
      const dist = Math.hypot(params.payload.action.x - ruleCoord.x, params.payload.action.y - ruleCoord.y)
      if (dist <= 24)
        return true
    }
  }

  if (isRuleConfirmAction && isConfirmProposal)
    return true

  return false
}

export function doesProposalHitCoolingRule(params: {
  rule: ActionCoolingRule
  currentSketch: SemanticObservationSketch
  proposedPayload: AtomicDecisionPayload
  stepIndex: number
  elements?: readonly AtomicUiElement[]
}): boolean {
  const { rule, currentSketch, proposedPayload } = params
  if (rule.timelineEpoch !== currentSketch.timelineEpoch)
    return false
  if (params.stepIndex > rule.expiresAtStep)
    return false
  if (currentSketch.interactionRole !== 'decision_hub')
    return false

  // `R1-04`: Verify hub structural identity FIRST using ONLY the rule's frozen historical fields
  // (never self-comparing `currentSketch` against a backfilled `fakeHubSketch`, and never letting
  // a matching `focusedTarget` label bypass hub identity across different menus/dialogs!).
  if (!matchesCoolingHub(currentSketch, rule))
    return false

  return doesActionMatchCooledSignature({
    cooledActionSignature: rule.actionSignature,
    payload: proposedPayload,
    beforeSketch: currentSketch,
    beforeElements: params.elements,
    originFocusedTarget: rule.focusedTarget,
    cursorShiftedSinceLastConfirm: rule.cursorShiftedSinceLastConfirm,
  })
}

function selectReversibleHubAlternative(params: {
  observation: AtomicSurfaceObservation
  currentSketch: SemanticObservationSketch
  matchedRule: ActionCoolingRule
  allActiveRules: readonly ActionCoolingRule[]
  consequenceLexicon?: ConsequenceLexicon
  tuning: RuntimeTuning
}): { payload: AtomicDecisionPayload } | undefined {
  const keyAliasMap = new Map<string, string>()
  for (const k of (params.observation.availableKeys ?? [])) {
    const canon = normalizeCanonicalKeyName(k)
    if (!keyAliasMap.has(canon))
      keyAliasMap.set(canon, k)
  }

  // `M8.1-2` + `R1-05` + `R1-15`: Compute active DOM modal scope FIRST so `inDialog` DOM controls
  // take precedence over bare directional keys, and normalize all `cooledSigs` so `click:Alpha`
  // never self-redirects onto `click:alpha`!
  const hasActiveModalScope = Boolean(params.observation.hasActiveDialog)
    || params.observation.elements.some(el =>
      !el.disabled && el.source !== 'ocr' && el.tag !== 'canvas-ocr' && Boolean(el.inDialog),
    )
  const hasDomModalControls = hasActiveModalScope && params.observation.elements.some(el =>
    !el.disabled && el.source !== 'ocr' && el.tag !== 'canvas-ocr' && Boolean(el.inDialog),
  )

  const cooledSigs = new Set(
    params.allActiveRules
      .filter(r => matchesCoolingHub(params.currentSketch, r))
      .map(r => normalizeCoolingSignature(r.actionSignature)),
  )
  const candidates = params.observation.elements.filter((el) => {
    if (el.source === 'ocr' || el.tag === 'canvas-ocr')
      return false
    if (hasActiveModalScope && !el.inDialog)
      return false
    if (!isSafeNonNavControl(el, params.tuning.perception.navHeaderSafeTopPx, params.consequenceLexicon))
      return false
    if (
      params.matchedRule.focusedTarget
      && normalizeTextForNgrams(el.name) === normalizeTextForNgrams(params.matchedRule.focusedTarget)
    ) {
      return false
    }
    const candidatePayload: AtomicDecisionPayload = {
      kind: 'act',
      action: { op: 'click', ref: el.ref },
      targetKey: el.name || el.ref,
      summary: `click ${el.name || el.ref}`,
    }
    const sig = normalizeCoolingSignature(
      buildCanonicalActionSignature(candidatePayload, params.currentSketch, params.observation.elements),
    )
    return !cooledSigs.has(sig)
  })

  const pickDomCandidate = (): { payload: AtomicDecisionPayload } | undefined => {
    if (candidates.length === 0)
      return undefined
    const picked = candidates[params.matchedRule.triggerCount % candidates.length]!
    const label = picked.name || picked.ref
    return {
      payload: {
        kind: 'act',
        action: { op: 'click', ref: picked.ref },
        targetKey: label,
        summary: `click ${label}`,
      },
    }
  }

  const pickDirectionalCandidate = (): { payload: AtomicDecisionPayload } | undefined => {
    const availableDirs = DIRECTIONAL_ROTATION
      .filter(dir => keyAliasMap.has(dir) && !cooledSigs.has(`press_key:${dir}`))
      .map(dir => keyAliasMap.get(dir)!)
    if (availableDirs.length === 0 || params.currentSketch.interactionRole !== 'decision_hub')
      return undefined
    const chosenKey = availableDirs[params.matchedRule.triggerCount % availableDirs.length]!
    return {
      payload: {
        kind: 'act',
        action: { op: 'press_key', key: chosenKey },
        targetKey: chosenKey,
        summary: `press_key ${chosenKey}`,
      },
    }
  }

  if (hasDomModalControls) {
    const domAlt = pickDomCandidate()
    if (domAlt)
      return domAlt
  }
  else {
    const dirAlt = pickDirectionalCandidate()
    if (dirAlt)
      return dirAlt
    const domAlt = pickDomCandidate()
    if (domAlt)
      return domAlt
  }

  // Cancel / back key fallback (only when not inside a locked DOM modal, or if cancel key is uncooled)
  const cancelKey = (params.observation.availableKeys ?? []).find(k =>
    isCancelKeyName(k) && !cooledSigs.has(`press_key:${normalizeCanonicalKeyName(k)}`),
  )
  if (cancelKey && !hasDomModalControls) {
    return {
      payload: {
        kind: 'act',
        action: { op: 'press_key', key: cancelKey },
        targetKey: cancelKey,
        summary: `press_key ${cancelKey}`,
      },
    }
  }

  return undefined
}

export interface RecoveryArbitrationResult {
  intervention: RecoveryInterventionKind
  chosenPayload: AtomicDecisionPayload
  matchedCoolingRuleId?: string
  exemptedDismissAction: boolean
  cursorShiftExempted?: boolean
  discardProposedStrategyNotes: boolean
  forceGoalStatusInProgress: boolean
  rationalePrefix?: string
}

/**
 * Arbitrates the executor's proposed action against active decision-edge `ActionCoolingRule`s.
 */
export function arbitrateRecoveryAction(params: {
  proposedPayload: AtomicDecisionPayload
  observation: AtomicSurfaceObservation
  currentSketch: SemanticObservationSketch
  coolingRules: ActionCoolingRule[]
  stepIndex: number
  consequenceLexicon?: ConsequenceLexicon
  tuning: RuntimeTuning
}): RecoveryArbitrationResult {
  const activeRules = params.coolingRules.filter(r =>
    r.timelineEpoch === params.currentSketch.timelineEpoch && params.stepIndex <= r.expiresAtStep,
  )
  if (activeRules.length === 0) {
    return {
      intervention: 'none',
      chosenPayload: params.proposedPayload,
      exemptedDismissAction: false,
      discardProposedStrategyNotes: false,
      forceGoalStatusInProgress: false,
    }
  }

  if (isNecessaryDismissAction(params.currentSketch, params.proposedPayload, params.observation.elements)) {
    return {
      intervention: 'none',
      chosenPayload: params.proposedPayload,
      exemptedDismissAction: true,
      discardProposedStrategyNotes: false,
      forceGoalStatusInProgress: false,
    }
  }

  // Track all same-hub confirm rules holding `cursorShiftedSinceLastConfirm` so ANY allowed confirm-key
  // proposal at this hub (including when shifted focus `B` was visible!) consumes the stale shift token (`R1-06`).
  const confirmShiftEligibleRules = isConfirmKeyProposal(params.proposedPayload)
    ? activeRules.filter(r =>
        Boolean(r.cursorShiftedSinceLastConfirm)
        && isConfirmActionSignature(r.actionSignature)
        && matchesCoolingHub(params.currentSketch, r),
      )
    : []

  const matchedRule = activeRules.find(rule =>
    doesProposalHitCoolingRule({
      rule,
      currentSketch: params.currentSketch,
      proposedPayload: params.proposedPayload,
      stepIndex: params.stepIndex,
      elements: params.observation.elements,
    }),
  )

  if (!matchedRule) {
    // `R1-06` + `P1-F1-01`: Freeze `cursorShiftExempted` BEFORE consuming `cursorShiftedSinceLastConfirm`
    // so Stage 6 recovery grading (`sameCooledEdge`) sees the exact same exemption decision!
    const cursorShiftExempted = confirmShiftEligibleRules.length > 0
    for (const r of confirmShiftEligibleRules)
      r.cursorShiftedSinceLastConfirm = false
    return {
      intervention: 'none',
      chosenPayload: params.proposedPayload,
      exemptedDismissAction: false,
      cursorShiftExempted,
      discardProposedStrategyNotes: false,
      forceGoalStatusInProgress: false,
    }
  }

  const redirected = selectReversibleHubAlternative({
    observation: params.observation,
    currentSketch: params.currentSketch,
    matchedRule,
    allActiveRules: activeRules,
    consequenceLexicon: params.consequenceLexicon,
    tuning: params.tuning,
  })

  if (!redirected) {
    return {
      intervention: 'advisory_only',
      chosenPayload: params.proposedPayload,
      matchedCoolingRuleId: matchedRule.ruleId,
      exemptedDismissAction: false,
      discardProposedStrategyNotes: true,
      forceGoalStatusInProgress: true,
    }
  }

  matchedRule.triggerCount += 1
  matchedRule.expiresAtStep = Math.max(matchedRule.expiresAtStep, params.stepIndex + 3)

  return {
    intervention: 'redirect',
    chosenPayload: redirected.payload,
    matchedCoolingRuleId: matchedRule.ruleId,
    exemptedDismissAction: false,
    discardProposedStrategyNotes: true,
    forceGoalStatusInProgress: true,
    rationalePrefix: `[MRS Kernel Redirect (${matchedRule.ruleId}): cooled "${params.proposedPayload.summary}" -> "${redirected.payload.summary}"]`,
  }
}
