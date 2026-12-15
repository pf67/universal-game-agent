import type { ConsequenceLexicon } from '../contracts/consequence-policy'
import type { AtomicSurfaceObservation, OfflineEvaluatedState } from '../contracts/surface'

import {
  classifyElementConsequence,
  DEFAULT_COMMON_UI_LEXICON,
} from '../contracts/consequence-policy'
import { computeGenericTextDigest } from '../contracts/surface'
import { hammingDistanceHex } from '../memory/visual-place-memory'
import { detectGenericModalPanelState } from './modal-state'

export type CanonicalProgressClassification
  = | 'canonical_progress'
    | 'reversible_ui_inspection'
    | 'no_surface_change'

export interface CanonicalLocalStateRecord {
  stateId: string
  firstSeenSeq: number
  surfaceHash: string
  perceptualHash?: string
  focusKey: string
  textDigest: string
  nonProgressActionCounts: Record<string, number>
  nonProgressTargetCounts: Record<string, number>
  lastOutgoingAction?: {
    summary: string
    targetKey?: string
  }
}

export interface CanonicalProgressState {
  windowSize: number
  seededInitial: boolean
  nextLocalStateSeq: number
  recentSurfaceHashes: string[]
  recentDomScopeKeys: string[]
  recentPerceptualHashes: string[]
  recentLocalStateIds: string[]
  localStates: CanonicalLocalStateRecord[]
  bestObjectiveScore?: number
  bestNetScoreDiff?: number
  maxUniqueVisitedPlaces: number
  maxUniqueNarrativeKeys: number
  seenNarrativeKeys: Record<string, true>
  irreversibleSceneAdvances: number
  consecutiveNonProgressSteps: number
  consecutiveReversibleInspectionSteps: number
  consecutiveDarkWaitSteps?: number
}

export interface CanonicalProgressStepInput {
  observationBefore: AtomicSurfaceObservation
  observationAfter: AtomicSurfaceObservation
  isPixelObs: boolean
  dispatched: boolean
  uiChanged: boolean
  waitDuringDark?: boolean
  actionOp?: string
  actionSummary?: string
  actionTargetKey?: string
  domScopeBefore?: string
  domScopeAfter?: string
  sceneKeyBefore?: string
  sceneKeyAfter?: string
  evalBefore?: OfflineEvaluatedState
  evalAfter?: OfflineEvaluatedState
  uniqueVisitedPlacesBefore: number
  uniqueVisitedPlacesAfter: number
  narrativeTextsBefore?: readonly string[]
  narrativeTextsAfter?: readonly string[]
  consequenceLexicon?: ConsequenceLexicon
}

export interface CanonicalProgressStepResult {
  state: CanonicalProgressState
  canonicalProgress: boolean
  classification: CanonicalProgressClassification
  revisitedWindow: boolean
  readOnlyInspectionModal: boolean
  scoreImproved: boolean
  newPlaceDiscovered: boolean
  newUniqueNarrativeCount: number
}

const PIXEL_IDLE_BOB_MAX_HAMMING = 3
const MAX_TRACKED_LOCAL_STATES = 16
const MAX_CONSECUTIVE_DARK_WAIT_PROGRESS_STEPS = 4

function pushSlidingWindow(list: readonly string[], item: string | undefined, cap: number): string[] {
  if (!item)
    return [...list]
  const next = [...list, item]
  return next.length > cap ? next.slice(next.length - cap) : next
}

function stripWhitespaceAndPunctuation(raw: string): string {
  return raw
    .replace(/[\s\p{P}\p{S}]+/gu, '')
    .trim()
    .toLowerCase()
}

function normalizeNarrativeFingerprint(raw: string): string | undefined {
  const cleaned = stripWhitespaceAndPunctuation(raw)
  if (cleaned.length < 2)
    return undefined
  return computeGenericTextDigest(cleaned)
}

function computeObservationFocusAndTextKey(obs: AtomicSurfaceObservation): {
  focusKey: string
  textDigest: string
} {
  const focusKey = (obs.layerV2?.focus?.description ?? '').trim().toLowerCase()
  let rawJoined = ''
  if (obs.layerV2?.ocrBlocks && obs.layerV2.ocrBlocks.length > 0) {
    const dialogOrStage = obs.layerV2.ocrBlocks.filter(
      b => b.zone === 'bottom_dialog' || b.zone === 'center_stage' || b.zone === 'screen',
    )
    const source = dialogOrStage.length > 0 ? dialogOrStage : obs.layerV2.ocrBlocks
    rawJoined = source.map(b => b.text).join('')
  }
  else if (obs.visibleTextBlocks.length > 0) {
    rawJoined = obs.visibleTextBlocks.slice(0, 8).map(b => b.text).join('')
  }
  const stripped = stripWhitespaceAndPunctuation(rawJoined)
  return {
    focusKey,
    textDigest: stripped.length >= 2 ? computeGenericTextDigest(stripped) : 'notext',
  }
}

function usesVisualPerceptualStateMatching(obs: AtomicSurfaceObservation, isPixelObs: boolean): boolean {
  return isPixelObs || obs.surfaceMode === 'mixed' || Boolean(obs.hasCanvas)
}

function findMatchingLocalStateIndex(
  states: readonly CanonicalLocalStateRecord[],
  obs: AtomicSurfaceObservation,
  isPixelObs: boolean,
): number {
  const { focusKey, textDigest } = computeObservationFocusAndTextKey(obs)
  const phash = obs.frameMetrics?.perceptualHash
  const allowVisualMatch = usesVisualPerceptualStateMatching(obs, isPixelObs)
  for (let i = states.length - 1; i >= 0; i--) {
    const rec = states[i]!
    if (!allowVisualMatch) {
      if (rec.surfaceHash === obs.surfaceHash)
        return i
      continue
    }
    if (rec.focusKey !== focusKey || rec.textDigest !== textDigest)
      continue
    if (phash && rec.perceptualHash) {
      if (hammingDistanceHex(phash, rec.perceptualHash) <= PIXEL_IDLE_BOB_MAX_HAMMING)
        return i
    }
    else if (rec.surfaceHash === obs.surfaceHash) {
      return i
    }
  }
  return -1
}

function ensureLocalStateRecord(
  states: CanonicalLocalStateRecord[],
  nextSeq: number,
  obs: AtomicSurfaceObservation,
  isPixelObs: boolean,
): { index: number, nextSeq: number, isExisting: boolean } {
  const existingIdx = findMatchingLocalStateIndex(states, obs, isPixelObs)
  if (existingIdx >= 0) {
    return { index: existingIdx, nextSeq, isExisting: true }
  }
  const { focusKey, textDigest } = computeObservationFocusAndTextKey(obs)
  const seq = nextSeq + 1
  const created: CanonicalLocalStateRecord = {
    stateId: `ls-${seq}`,
    firstSeenSeq: seq,
    surfaceHash: obs.surfaceHash,
    ...(obs.frameMetrics?.perceptualHash ? { perceptualHash: obs.frameMetrics.perceptualHash } : {}),
    focusKey,
    textDigest,
    nonProgressActionCounts: {},
    nonProgressTargetCounts: {},
  }
  states.push(created)
  if (states.length > MAX_TRACKED_LOCAL_STATES) {
    states.shift()
    return { index: states.length - 1, nextSeq: seq, isExisting: false }
  }
  return { index: states.length - 1, nextSeq: seq, isExisting: false }
}

/**
 * Detects whether a newly opened overlay dialog (`!beforeObs.hasActiveDialog && afterObs.hasActiveDialog`)
 * is a pure read-only inspection/help popup whose enabled dialog controls are exclusively
 * `reversible_nav` dismissal controls (e.g., `关闭卡牌详情`, `Close`, `Cancel`, `Back`)
 * with zero commit/choice/input affordances inside the dialog.
 */
export function isReadOnlyInspectionDialog(
  beforeObs: AtomicSurfaceObservation,
  afterObs: AtomicSurfaceObservation,
  lexicon: ConsequenceLexicon = DEFAULT_COMMON_UI_LEXICON,
): boolean {
  if (beforeObs.hasActiveDialog || !afterObs.hasActiveDialog)
    return false

  const enabledInDialog = afterObs.elements.filter(el => !el.disabled && el.inDialog)
  if (enabledInDialog.length === 0)
    return false

  const hasTextInput = enabledInDialog.some(el =>
    el.role.toLowerCase() === 'textbox'
    || el.role.toLowerCase() === 'searchbox'
    || el.tag.toLowerCase() === 'input'
    || el.tag.toLowerCase() === 'textarea'
    || el.tag.toLowerCase() === 'select',
  )
  if (hasTextInput)
    return false

  return enabledInDialog.every(el => classifyElementConsequence(el, lexicon) === 'reversible_nav')
}

export function createCanonicalProgressState(windowSize = 6): CanonicalProgressState {
  return {
    windowSize: Math.max(2, Math.min(20, Math.floor(windowSize))),
    seededInitial: false,
    nextLocalStateSeq: 0,
    recentSurfaceHashes: [],
    recentDomScopeKeys: [],
    recentPerceptualHashes: [],
    recentLocalStateIds: [],
    localStates: [],
    maxUniqueVisitedPlaces: 0,
    maxUniqueNarrativeKeys: 0,
    seenNarrativeKeys: {},
    irreversibleSceneAdvances: 0,
    consecutiveNonProgressSteps: 0,
    consecutiveReversibleInspectionSteps: 0,
    consecutiveDarkWaitSteps: 0,
  }
}

/**
 * Evaluates whether a step achieved genuine game progression (`canonical_progress`)
 * versus reversible UI inspection/fidgeting (`reversible_ui_inspection`, e.g. opening/closing
 * detail popups, toggling switches, idle sprite bobbing, or cycling unavailable menu options
 * within a `K = 6` state window) or no surface mutation (`no_surface_change`).
 */
export function evaluateAndRecordCanonicalProgress(
  prevState: CanonicalProgressState,
  input: CanonicalProgressStepInput,
): CanonicalProgressStepResult {
  const lexicon = input.consequenceLexicon ?? DEFAULT_COMMON_UI_LEXICON
  const cap = prevState.windowSize
  let nextLocalStateSeq = prevState.nextLocalStateSeq
  let recentSurfaceHashes = [...prevState.recentSurfaceHashes]
  let recentDomScopeKeys = [...prevState.recentDomScopeKeys]
  let recentPerceptualHashes = [...prevState.recentPerceptualHashes]
  let recentLocalStateIds = [...prevState.recentLocalStateIds]
  const localStates: CanonicalLocalStateRecord[] = structuredClone(prevState.localStates)
  const seenNarrativeKeys: Record<string, true> = { ...prevState.seenNarrativeKeys }
  let bestObjectiveScore = prevState.bestObjectiveScore
  let bestNetScoreDiff = prevState.bestNetScoreDiff
  let maxUniqueVisitedPlaces = Math.max(prevState.maxUniqueVisitedPlaces, input.uniqueVisitedPlacesBefore)

  const beforeEnsured = ensureLocalStateRecord(localStates, nextLocalStateSeq, input.observationBefore, input.isPixelObs)
  nextLocalStateSeq = beforeEnsured.nextSeq
  const beforeStateId = localStates[beforeEnsured.index]!.stateId

  if (!prevState.seededInitial) {
    recentSurfaceHashes = pushSlidingWindow(recentSurfaceHashes, input.observationBefore.surfaceHash, cap)
    recentLocalStateIds = pushSlidingWindow(recentLocalStateIds, beforeStateId, cap)
    if (!input.isPixelObs)
      recentDomScopeKeys = pushSlidingWindow(recentDomScopeKeys, input.domScopeBefore, cap)
    if (input.observationBefore.frameMetrics?.perceptualHash)
      recentPerceptualHashes = pushSlidingWindow(recentPerceptualHashes, input.observationBefore.frameMetrics.perceptualHash, cap)
    if (input.evalBefore?.objectiveScore !== undefined)
      bestObjectiveScore = input.evalBefore.objectiveScore
    if (input.evalBefore?.objectiveScore !== undefined && input.evalBefore?.opponentObjectiveScore !== undefined)
      bestNetScoreDiff = input.evalBefore.objectiveScore - input.evalBefore.opponentObjectiveScore
    for (const txt of input.narrativeTextsBefore ?? []) {
      const fp = normalizeNarrativeFingerprint(txt)
      if (fp)
        seenNarrativeKeys[fp] = true
    }
  }

  const readOnlyInspectionModal = !input.isPixelObs
    && isReadOnlyInspectionDialog(input.observationBefore, input.observationAfter, lexicon)

  const afterScore = input.evalAfter?.objectiveScore
  const afterOppScore = input.evalAfter?.opponentObjectiveScore
  const afterNetDiff = (afterScore !== undefined && afterOppScore !== undefined)
    ? afterScore - afterOppScore
    : undefined

  const scoreImproved = Boolean(
    (afterScore !== undefined && (bestObjectiveScore === undefined ? afterScore > (input.evalBefore?.objectiveScore ?? 0) : afterScore > bestObjectiveScore))
    || (afterNetDiff !== undefined && bestNetScoreDiff !== undefined && afterNetDiff > bestNetScoreDiff),
  )
  const newPlaceDiscovered = input.uniqueVisitedPlacesAfter > maxUniqueVisitedPlaces

  let newUniqueNarrativeCount = 0
  if (!readOnlyInspectionModal) {
    for (const txt of input.narrativeTextsAfter ?? []) {
      const fp = normalizeNarrativeFingerprint(txt)
      if (fp && !seenNarrativeKeys[fp]) {
        seenNarrativeKeys[fp] = true
        newUniqueNarrativeCount += 1
      }
    }
  }

  const afterMatchingIdxBeforeInsert = findMatchingLocalStateIndex(localStates, input.observationAfter, input.isPixelObs)
  const existingAfterState = afterMatchingIdxBeforeInsert >= 0 ? localStates[afterMatchingIdxBeforeInsert] : undefined

  const afterSurfaceHash = input.observationAfter.surfaceHash
  const afterPerceptualHash = input.observationAfter.frameMetrics?.perceptualHash
  const revisitedSurfaceHash = recentSurfaceHashes.includes(afterSurfaceHash)
  const revisitedDomScope = !input.isPixelObs
    && Boolean(input.domScopeAfter && input.domScopeBefore && input.domScopeAfter !== input.domScopeBefore)
    && recentDomScopeKeys.includes(input.domScopeAfter!)
  const revisitedPixelLocalState = usesVisualPerceptualStateMatching(input.observationAfter, input.isPixelObs)
    && existingAfterState !== undefined
    && recentLocalStateIds.includes(existingAfterState.stateId)

  const revisitedWindow = revisitedSurfaceHash || revisitedDomScope || revisitedPixelLocalState
  const hasMonotonicAdvance = Boolean(
    input.evalAfter?.isTerminal
    || scoreImproved
    || newPlaceDiscovered
    || newUniqueNarrativeCount > 0,
  )

  const isDarkWaitNoChange = Boolean(input.dispatched && !input.uiChanged && input.waitDuringDark)
  const consecutiveDarkWaitSteps = isDarkWaitNoChange
    ? (prevState.consecutiveDarkWaitSteps ?? 0) + 1
    : 0

  let classification: CanonicalProgressClassification
  let canonicalProgress: boolean

  if (!input.dispatched) {
    classification = 'no_surface_change'
    canonicalProgress = false
  }
  else if (!input.uiChanged) {
    if (hasMonotonicAdvance) {
      classification = 'canonical_progress'
      canonicalProgress = true
    }
    else {
      classification = 'no_surface_change'
      canonicalProgress = isDarkWaitNoChange && consecutiveDarkWaitSteps <= MAX_CONSECUTIVE_DARK_WAIT_PROGRESS_STEPS
    }
  }
  else if ((readOnlyInspectionModal || revisitedWindow) && !hasMonotonicAdvance) {
    classification = 'reversible_ui_inspection'
    canonicalProgress = false
  }
  else {
    classification = 'canonical_progress'
    canonicalProgress = true
  }

  const afterEnsured = ensureLocalStateRecord(localStates, nextLocalStateSeq, input.observationAfter, input.isPixelObs)
  nextLocalStateSeq = afterEnsured.nextSeq
  const beforeRec = localStates.find(s => s.stateId === beforeStateId)
  const afterRec = localStates[afterEnsured.index]!

  const actionSummary = input.actionSummary?.trim()
  const actionTargetKey = input.actionTargetKey?.trim()
  const isWaitAction = input.actionOp === 'wait'

  if (beforeRec && actionSummary && !isWaitAction && !input.waitDuringDark) {
    const bumpStateFailure = (rec: CanonicalLocalStateRecord, summary: string, targetKey?: string) => {
      rec.nonProgressActionCounts[summary] = (rec.nonProgressActionCounts[summary] ?? 0) + 1
      if (targetKey)
        rec.nonProgressTargetCounts[targetKey] = (rec.nonProgressTargetCounts[targetKey] ?? 0) + 1
    }

    if (canonicalProgress) {
      if (beforeRec.stateId !== afterRec.stateId && beforeRec.firstSeenSeq <= afterRec.firstSeenSeq) {
        beforeRec.lastOutgoingAction = {
          summary: actionSummary,
          ...(actionTargetKey ? { targetKey: actionTargetKey } : {}),
        }
      }
    }
    else if (classification === 'no_surface_change' || beforeRec.stateId === afterRec.stateId) {
      bumpStateFailure(beforeRec, actionSummary, actionTargetKey)
    }
    else if (classification === 'reversible_ui_inspection') {
      if (beforeRec.firstSeenSeq < afterRec.firstSeenSeq) {
        // Forward excursion from older decision hub A into younger dead-end/detail view B
        bumpStateFailure(beforeRec, actionSummary, actionTargetKey)
        beforeRec.lastOutgoingAction = undefined
      }
      else if (afterRec.firstSeenSeq < beforeRec.firstSeenSeq && afterRec.lastOutgoingAction) {
        // Return edge B -> A back to decision hub A with zero net progress: credit hub A's outgoing branch once, never penalize B's close/dismiss action!
        bumpStateFailure(afterRec, afterRec.lastOutgoingAction.summary, afterRec.lastOutgoingAction.targetKey)
        afterRec.lastOutgoingAction = undefined
      }
    }
  }

  recentSurfaceHashes = pushSlidingWindow(recentSurfaceHashes, afterSurfaceHash, cap)
  recentLocalStateIds = pushSlidingWindow(recentLocalStateIds, afterRec.stateId, cap)
  if (!input.isPixelObs)
    recentDomScopeKeys = pushSlidingWindow(recentDomScopeKeys, input.domScopeAfter, cap)
  if (afterPerceptualHash)
    recentPerceptualHashes = pushSlidingWindow(recentPerceptualHashes, afterPerceptualHash, cap)

  if (input.dispatched) {
    if (afterScore !== undefined && (bestObjectiveScore === undefined || afterScore > bestObjectiveScore))
      bestObjectiveScore = afterScore
    if (afterNetDiff !== undefined && (bestNetScoreDiff === undefined || afterNetDiff > bestNetScoreDiff))
      bestNetScoreDiff = afterNetDiff
    if (input.uniqueVisitedPlacesAfter > maxUniqueVisitedPlaces)
      maxUniqueVisitedPlaces = input.uniqueVisitedPlacesAfter
  }

  const maxUniqueNarrativeKeys = Object.keys(seenNarrativeKeys).length
  const irreversibleSceneAdvances = prevState.irreversibleSceneAdvances + (
    canonicalProgress
    && input.sceneKeyBefore
    && input.sceneKeyAfter
    && input.sceneKeyAfter !== input.sceneKeyBefore
      ? 1
      : 0
  )

  const consecutiveNonProgressSteps = canonicalProgress
    ? 0
    : prevState.consecutiveNonProgressSteps + 1
  const consecutiveReversibleInspectionSteps = classification === 'reversible_ui_inspection'
    ? prevState.consecutiveReversibleInspectionSteps + 1
    : 0

  const nextState: CanonicalProgressState = {
    windowSize: cap,
    seededInitial: true,
    nextLocalStateSeq,
    recentSurfaceHashes,
    recentDomScopeKeys,
    recentPerceptualHashes,
    recentLocalStateIds,
    localStates,
    ...(bestObjectiveScore !== undefined ? { bestObjectiveScore } : {}),
    ...(bestNetScoreDiff !== undefined ? { bestNetScoreDiff } : {}),
    maxUniqueVisitedPlaces,
    maxUniqueNarrativeKeys,
    seenNarrativeKeys,
    irreversibleSceneAdvances,
    consecutiveNonProgressSteps,
    consecutiveReversibleInspectionSteps,
    consecutiveDarkWaitSteps,
  }

  return {
    state: nextState,
    canonicalProgress,
    classification,
    revisitedWindow,
    readOnlyInspectionModal,
    scoreImproved,
    newPlaceDiscovered,
    newUniqueNarrativeCount,
  }
}

export interface StateLocalExhaustedActions {
  exhaustedSummaries: Array<{ summary: string, count: number }>
  exhaustedTargetKeys: Set<string>
  targetSignatures: string[]
  untriedKeyCandidates: string[]
}

/**
 * Returns actions/targets that have already produced zero canonical progression at least
 * `minFailures` times at the EXACT current visual+focus+text local state (never on popup
 * dismissal/return states).
 */
export function getExhaustedActionsForObservation(
  state: CanonicalProgressState,
  observation: AtomicSurfaceObservation,
  isPixelObs: boolean,
  minFailures = 2,
): StateLocalExhaustedActions {
  const idx = findMatchingLocalStateIndex(state.localStates, observation, isPixelObs)
  if (idx < 0) {
    return {
      exhaustedSummaries: [],
      exhaustedTargetKeys: new Set(),
      targetSignatures: [],
      untriedKeyCandidates: observation.availableKeys ? [...observation.availableKeys] : [],
    }
  }
  const rec = state.localStates[idx]!
  const exhaustedSummaries = Object.entries(rec.nonProgressActionCounts)
    .filter(([, count]) => count >= minFailures)
    .sort((a, b) => b[1] - a[1])
    .map(([summary, count]) => ({ summary, count }))

  const exhaustedTargetKeys = new Set<string>(
    Object.entries(rec.nonProgressTargetCounts)
      .filter(([, count]) => count >= minFailures)
      .map(([tk]) => tk),
  )

  const targetSignatures: string[] = []
  for (const tk of exhaustedTargetKeys) {
    targetSignatures.push(`target:${tk}`)
    if (tk.startsWith('key:'))
      targetSignatures.push(`press_key:${tk}`)
  }

  const untriedKeyCandidates = (observation.availableKeys ?? [])
    .filter(k => !exhaustedTargetKeys.has(`key:${k}`))

  return {
    exhaustedSummaries,
    exhaustedTargetKeys,
    targetSignatures,
    untriedKeyCandidates,
  }
}

/**
 * Formats at most ONE concise, objective environmental feedback line when `>= 3`
 * consecutive steps produced zero canonical game progression. Never demands
 * `decisionAudit` boilerplate.
 */
export function formatCanonicalProgressAdvisory(
  state: CanonicalProgressState,
  observation?: AtomicSurfaceObservation,
): string | undefined {
  if (state.consecutiveNonProgressSteps < 3)
    return undefined

  const isPixelObs = Boolean(
    observation && (observation.surfaceMode === 'pixel' || (observation.elements.length === 0 && observation.availableKeys?.length)),
  )
  const localExhausted = observation
    ? getExhaustedActionsForObservation(state, observation, isPixelObs, 2)
    : undefined
  const exhaustedHint = localExhausted && localExhausted.exhaustedSummaries.length > 0
    ? ` At this exact screen state, [${localExhausted.exhaustedSummaries.slice(0, 4).map(e => `${e.summary} (${e.count}x)`).join(', ')}] already failed/cycled without progress${localExhausted.untriedKeyCandidates.length > 0 ? ` — interact with any adjacent object in front of you or shift cursor/position using [${localExhausted.untriedKeyCandidates.slice(0, 6).join(', ')}]` : ' — pick a different option/control'}.`
    : ''

  const modalState = observation ? detectGenericModalPanelState(observation) : undefined
  if (modalState?.panelKind === 'forced_submission_modal') {
    const submitNames = modalState.primarySubmitControls.slice(0, 3).map(s => `"${s}"`).join(', ') || 'submit'
    return `[Progress Advisory]: Recent ${state.consecutiveNonProgressSteps} steps produced no net game progression inside a mandatory selection/submission modal with NO close/exit control. Do NOT attempt to close or exit this panel; select the matching slot/option and click the primary submit control (${submitNames}).${exhaustedHint}`
  }

  if (state.consecutiveReversibleInspectionSteps >= 1) {
    return `[Progress Advisory]: Recent ${state.consecutiveNonProgressSteps} steps produced no net game progression (toggling reversible UI/detail panels or revisiting recent states); commit a concrete progression action rather than inspecting/toggling panels.${exhaustedHint}`
  }

  return `[Progress Advisory]: Recent ${state.consecutiveNonProgressSteps} steps produced no net game progression (unchanged screen or animation still settling); try an alternative progression action, alignment, or wait if an animation is active.${exhaustedHint}`
}
