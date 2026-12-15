import type { ConsequenceLexicon } from '../contracts/consequence-policy'
import type {
  AtomicSurfaceCapabilities,
  AtomicSurfaceObservation,
  OfflineEvaluatedState,
} from '../contracts/surface'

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
  semanticLayoutDigest?: string
  hasSemanticLayoutEvidence?: boolean
  hasAmbientStagnationFailures?: boolean
  nonProgressActionCounts: Record<string, number>
  nonProgressTargetCounts: Record<string, number>
  lastOutgoingAction?: {
    summary: string
    targetKey?: string
  }
}

export interface AmbientStaticActionRecord {
  actionKey: string
  op: string
  point?: { x: number, y: number }
  semanticDigest: string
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
  consecutivePointerNoProgressSteps?: number
  recentStaticSemanticActions?: AmbientStaticActionRecord[]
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
  ambientAnimationStagnation?: boolean
}

export const DEFAULT_CANVAS_KEYBOARD_EXPLORATION_KEYS = [
  'ArrowDown',
  'ArrowUp',
  'Enter',
  'Space',
  'ArrowRight',
  'ArrowLeft',
  'Escape',
] as const

const PIXEL_IDLE_BOB_MAX_HAMMING = 3
const AMBIENT_SEMANTIC_MATCH_MAX_HAMMING = 16
const AMBIENT_POINT_PROXIMITY_PX = 16
const AMBIENT_SCENE_CUT_DIFF_THRESHOLD = 0.25
const AMBIENT_TEXTLESS_POINTER_MAX_DIFF = 0.08
const AMBIENT_TEXTLESS_POINTER_MAX_HAMMING = 10
const AMBIENT_DIRECTIONAL_HUD_MAX_DIFF = 0.03
const AMBIENT_DIRECTIONAL_HUD_MAX_HAMMING = 6
const MAX_AMBIENT_STATIC_ACTION_WINDOW = 4
const MAX_TRACKED_LOCAL_STATES = 16
const MAX_CONSECUTIVE_DARK_WAIT_PROGRESS_STEPS = 4

export function isPureCanvasSurfaceObservation(
  obs?: Pick<AtomicSurfaceObservation, 'hasCanvas' | 'elements' | 'surfaceMode'>,
): boolean {
  if (!obs || !obs.hasCanvas || obs.surfaceMode === 'pixel')
    return false
  return obs.elements.every(
    el => el.tag.toLowerCase() === 'canvas' || el.source === 'ocr' || el.source === 'detector',
  )
}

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

interface ObservationSemanticLayoutSummary {
  digest: string
  focusKey: string
  hasSemanticLayoutEvidence: boolean
  hasInteractiveControls: boolean
}

const DIRECTIONAL_KEY_TOKENS = new Set([
  'up',
  'down',
  'left',
  'right',
  'arrowup',
  'arrowdown',
  'arrowleft',
  'arrowright',
  'w',
  'a',
  's',
  'd',
])

function isSimpleDirectionalKeyTarget(actionOp?: string, actionTargetKey?: string, actionSummary?: string): boolean {
  if ((actionOp ?? '').trim().toLowerCase() !== 'press_key')
    return false
  const rawTarget = (actionTargetKey ?? '').trim().toLowerCase()
  if (rawTarget.startsWith('key:'))
    return DIRECTIONAL_KEY_TOKENS.has(rawTarget.slice(4))
  if (rawTarget)
    return DIRECTIONAL_KEY_TOKENS.has(rawTarget)
  const summaryMatch = /^press_key[\s(]+([a-z]+)/i.exec((actionSummary ?? '').trim())
  return summaryMatch ? DIRECTIONAL_KEY_TOKENS.has(summaryMatch[1]!.toLowerCase()) : false
}

function parseCoordinatePair(raw?: string): { x: number, y: number } | undefined {
  if (!raw)
    return undefined
  const trimmed = raw.trim()
  const directMatch = /^(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)$/.exec(trimmed)
  if (directMatch)
    return { x: Math.round(Number(directMatch[1])), y: Math.round(Number(directMatch[2])) }
  const wrappedMatch = /(?:xy)?\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)/i.exec(trimmed)
  if (wrappedMatch)
    return { x: Math.round(Number(wrappedMatch[1])), y: Math.round(Number(wrappedMatch[2])) }
  return undefined
}

function parseActionRepeatSignature(input: Pick<CanonicalProgressStepInput, 'actionOp' | 'actionSummary' | 'actionTargetKey'>): {
  op: string
  actionKey: string
  point?: { x: number, y: number }
} | undefined {
  const op = (input.actionOp ?? '').trim().toLowerCase()
  if (op === 'wait')
    return undefined
  const rawTarget = input.actionTargetKey?.trim()
  const rawSummary = input.actionSummary?.trim()
  if (!rawTarget && !rawSummary)
    return undefined

  const targetPoint = parseCoordinatePair(rawTarget)
  const summaryPoint = parseCoordinatePair(rawSummary)
  if (targetPoint || (!rawTarget && summaryPoint)) {
    const pt = targetPoint ?? summaryPoint!
    const effOp = op || 'click'
    return {
      op: effOp,
      actionKey: `${effOp}:xy(${pt.x},${pt.y})`,
      point: pt,
    }
  }

  const normalized = (rawTarget || rawSummary || '').toLowerCase()
  return {
    op: op || 'act',
    actionKey: `${op || 'act'}:${normalized}`,
  }
}

function doesActionRecordMatch(
  a: Pick<AmbientStaticActionRecord, 'op' | 'actionKey' | 'point'>,
  b: Pick<AmbientStaticActionRecord, 'op' | 'actionKey' | 'point'>,
): boolean {
  if (a.op !== b.op)
    return false
  if (a.point && b.point)
    return Math.hypot(a.point.x - b.point.x, a.point.y - b.point.y) <= AMBIENT_POINT_PROXIMITY_PX
  return a.actionKey === b.actionKey
}

/**
 * Computes a deterministic semantic + interactive UI layout digest that preserves
 * numeric/text tokens and interactive control structure while remaining invariant to
 * raw background animation pixel noise (clouds, waterfalls, Live2D breathing, shaders).
 */
export function computeObservationSemanticLayoutDigest(obs: AtomicSurfaceObservation): ObservationSemanticLayoutSummary {
  const focusKey = (obs.layerV2?.focus?.description ?? obs.layerV2?.focus?.label ?? '').trim().toLowerCase()
  const urlKey = (obs.url ?? '').trim().toLowerCase()
  const dialogKey = obs.hasActiveDialog ? '1' : '0'

  const ocrTokens = new Set<string>()
  if (obs.layerV2?.ocrBlocks && obs.layerV2.ocrBlocks.length > 0) {
    for (const block of obs.layerV2.ocrBlocks) {
      const cleaned = stripWhitespaceAndPunctuation(block.text)
      if (cleaned.length >= 1)
        ocrTokens.add(cleaned)
    }
  }

  const visibleTokens = new Set<string>()
  for (const block of obs.visibleTextBlocks.slice(0, 16)) {
    const cleaned = stripWhitespaceAndPunctuation(block.text)
    if (cleaned.length >= 1)
      visibleTokens.add(`${block.region.trim().toLowerCase()}:${cleaned}`)
  }

  const layoutEntries: string[] = []
  for (const el of obs.elements) {
    const tag = el.tag.trim().toLowerCase()
    if (tag === 'canvas')
      continue
    const source = el.source ?? 'dom'
    const role = el.role.trim().toLowerCase()
    const name = stripWhitespaceAndPunctuation(el.name)
    const cx = Math.round((el.bbox.x + el.bbox.width / 2) / 32)
    const cy = Math.round((el.bbox.y + el.bbox.height / 2) / 32)
    layoutEntries.push([
      source,
      role,
      tag,
      name,
      el.disabled ? '1' : '0',
      el.checked === undefined ? '' : (el.checked ? 'c1' : 'c0'),
      el.pressed === undefined ? '' : (el.pressed ? 'p1' : 'p0'),
      el.expanded === undefined ? '' : (el.expanded ? 'e1' : 'e0'),
      el.value ?? '',
      el.inDialog ? 'd' : 'b',
      `${cx},${cy}`,
    ].join('|'))
  }
  layoutEntries.sort()

  const semanticEntries: string[] = []
  if (obs.layerV2?.semantic) {
    for (const [k, v] of Object.entries(obs.layerV2.semantic)) {
      semanticEntries.push(`${k}=${String(v)}`)
    }
    semanticEntries.sort()
  }

  const sortedOcr = [...ocrTokens].sort()
  const sortedVisible = [...visibleTokens].sort()
  const hasSemanticLayoutEvidence = sortedOcr.length > 0
    || sortedVisible.length > 0
    || layoutEntries.length > 0
    || focusKey.length > 0
    || semanticEntries.length > 0

  const payload = [
    `url:${urlKey}`,
    `dlg:${dialogKey}`,
    `focus:${focusKey}`,
    `ocr:${sortedOcr.join('\u001F')}`,
    `vis:${sortedVisible.join('\u001F')}`,
    `els:${layoutEntries.join('\u001F')}`,
    `sem:${semanticEntries.join('\u001F')}`,
  ].join('\n')

  return {
    digest: computeGenericTextDigest(payload),
    focusKey,
    hasSemanticLayoutEvidence,
    hasInteractiveControls: layoutEntries.length > 0,
  }
}

function computeObservationFocusAndTextKey(obs: AtomicSurfaceObservation): {
  focusKey: string
  textDigest: string
} {
  const focusKey = (obs.layerV2?.focus?.description ?? obs.layerV2?.focus?.label ?? '').trim().toLowerCase()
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
  options?: {
    allowAmbientSemanticMatch?: boolean
    requireAmbientFailures?: boolean
  },
): number {
  const { focusKey, textDigest } = computeObservationFocusAndTextKey(obs)
  const phash = obs.frameMetrics?.perceptualHash
  const allowVisualMatch = usesVisualPerceptualStateMatching(obs, isPixelObs)
  const semanticLayout = options?.allowAmbientSemanticMatch
    ? computeObservationSemanticLayoutDigest(obs)
    : undefined

  for (let i = states.length - 1; i >= 0; i--) {
    const rec = states[i]!
    if (!allowVisualMatch) {
      if (rec.surfaceHash === obs.surfaceHash)
        return i
      continue
    }
    if (rec.focusKey !== focusKey || rec.textDigest !== textDigest)
      continue
    if (!options?.allowAmbientSemanticMatch) {
      if (phash && rec.perceptualHash) {
        if (hammingDistanceHex(phash, rec.perceptualHash) <= PIXEL_IDLE_BOB_MAX_HAMMING)
          return i
      }
      else if (rec.surfaceHash === obs.surfaceHash) {
        return i
      }
      continue
    }
    if (options.requireAmbientFailures && !rec.hasAmbientStagnationFailures)
      continue
    if (!semanticLayout || rec.semanticLayoutDigest !== semanticLayout.digest)
      continue
    if (semanticLayout.hasSemanticLayoutEvidence && rec.hasSemanticLayoutEvidence) {
      if (!phash || !rec.perceptualHash || semanticLayout.hasInteractiveControls || hammingDistanceHex(phash, rec.perceptualHash) <= AMBIENT_SEMANTIC_MATCH_MAX_HAMMING)
        return i
    }
    else if (!phash || !rec.perceptualHash || hammingDistanceHex(phash, rec.perceptualHash) <= AMBIENT_TEXTLESS_POINTER_MAX_HAMMING) {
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
  options?: { allowAmbientSemanticMatch?: boolean },
): { index: number, nextSeq: number, isExisting: boolean } {
  let existingIdx = findMatchingLocalStateIndex(states, obs, isPixelObs)
  if (existingIdx < 0 && options?.allowAmbientSemanticMatch) {
    existingIdx = findMatchingLocalStateIndex(states, obs, isPixelObs, { allowAmbientSemanticMatch: true })
  }
  if (existingIdx >= 0) {
    const existing = states[existingIdx]!
    if (!existing.semanticLayoutDigest) {
      const sem = computeObservationSemanticLayoutDigest(obs)
      existing.semanticLayoutDigest = sem.digest
      existing.hasSemanticLayoutEvidence = sem.hasSemanticLayoutEvidence
    }
    return { index: existingIdx, nextSeq, isExisting: true }
  }
  const { focusKey, textDigest } = computeObservationFocusAndTextKey(obs)
  const sem = computeObservationSemanticLayoutDigest(obs)
  const seq = nextSeq + 1
  const created: CanonicalLocalStateRecord = {
    stateId: `ls-${seq}`,
    firstSeenSeq: seq,
    surfaceHash: obs.surfaceHash,
    ...(obs.frameMetrics?.perceptualHash ? { perceptualHash: obs.frameMetrics.perceptualHash } : {}),
    focusKey,
    textDigest,
    semanticLayoutDigest: sem.digest,
    hasSemanticLayoutEvidence: sem.hasSemanticLayoutEvidence,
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
    consecutivePointerNoProgressSteps: 0,
    recentStaticSemanticActions: [],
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
  const rawNewPlaceDiscovered = input.uniqueVisitedPlacesAfter > maxUniqueVisitedPlaces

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

  const evalScoreChanged = (
    input.evalBefore?.objectiveScore !== undefined
    || input.evalAfter?.objectiveScore !== undefined
  )
    ? input.evalBefore?.objectiveScore !== input.evalAfter?.objectiveScore
    : false
  const evalOppScoreChanged = (
    input.evalBefore?.opponentObjectiveScore !== undefined
    || input.evalAfter?.opponentObjectiveScore !== undefined
  )
    ? input.evalBefore?.opponentObjectiveScore !== input.evalAfter?.opponentObjectiveScore
    : false

  const beforeLayout = computeObservationSemanticLayoutDigest(input.observationBefore)
  const afterLayout = computeObservationSemanticLayoutDigest(input.observationAfter)
  const actionRepeatSig = parseActionRepeatSignature(input)
  const afterDiff = input.observationAfter.diffFromPrevious
  const diffHasNoSemanticMutation = !afterDiff || (
    afterDiff.addedElements.length === 0
    && afterDiff.removedElements.length === 0
    && afterDiff.changedElements.length === 0
    && afterDiff.addedTextSnippets.length === 0
    && (afterDiff.removedTextSnippets?.length ?? 0) === 0
  )
  const visualAmbientSurface = usesVisualPerceptualStateMatching(input.observationBefore, input.isPixelObs)
    && usesVisualPerceptualStateMatching(input.observationAfter, input.isPixelObs)
  const beforePhash = input.observationBefore.frameMetrics?.perceptualHash
  const pHashDist = (beforePhash && afterPerceptualHash)
    ? hammingDistanceHex(beforePhash, afterPerceptualHash)
    : undefined
  const pixelDiffRatio = afterDiff?.pixelDiffRatio
  const isMajorVisualSceneCut = pixelDiffRatio !== undefined && pixelDiffRatio >= AMBIENT_SCENE_CUT_DIFF_THRESHOLD
  const isDirectionalKeyAction = isSimpleDirectionalKeyTarget(input.actionOp, input.actionTargetKey, input.actionSummary)
  const isPointerAction = input.actionOp === 'click' || input.actionOp === 'hover'

  let passesAmbientVisualMotionBound = !isMajorVisualSceneCut
  if (passesAmbientVisualMotionBound) {
    if (!afterLayout.hasSemanticLayoutEvidence) {
      // Textless/elementless visual surfaces: only guard repeated pointer clicks with mild ambient pixel drift
      // so textless pixel-world directional exploration is never falsely suppressed.
      passesAmbientVisualMotionBound = isPointerAction
        && (pixelDiffRatio === undefined || pixelDiffRatio < AMBIENT_TEXTLESS_POINTER_MAX_DIFF)
        && (pHashDist === undefined || pHashDist <= AMBIENT_TEXTLESS_POINTER_MAX_HAMMING)
    }
    else if (!afterLayout.hasInteractiveControls && isDirectionalKeyAction) {
      // Constant HUD text + directional movement without UI buttons: only guard when visual shift is tiny idle motion.
      passesAmbientVisualMotionBound = (pixelDiffRatio !== undefined && pixelDiffRatio < AMBIENT_DIRECTIONAL_HUD_MAX_DIFF)
        || (pHashDist !== undefined && pHashDist <= AMBIENT_DIRECTIONAL_HUD_MAX_HAMMING)
    }
  }

  // On ambient-animated UI/mixed screens (unchanged OCR, visible text, controls, and sub-scene-cut pixel diff),
  // background animation (clouds, shaders, Live2D breathing) can drift perceptualHash past `placeMatchThreshold`
  // and mint a new visual-place anchor without any genuine room/screen transition. Do not let spurious place drift
  // mask repeated dead clicks as monotonic spatial progress.
  const spuriousAmbientPlaceDrift = Boolean(
    rawNewPlaceDiscovered
    && visualAmbientSurface
    && beforeLayout.digest === afterLayout.digest
    && diffHasNoSemanticMutation
    && passesAmbientVisualMotionBound
    && (
      (!input.isPixelObs && afterLayout.hasSemanticLayoutEvidence)
      || (input.isPixelObs && isPointerAction && pixelDiffRatio !== undefined && pixelDiffRatio < AMBIENT_TEXTLESS_POINTER_MAX_DIFF)
    ),
  )
  const newPlaceDiscovered = rawNewPlaceDiscovered && !spuriousAmbientPlaceDrift

  const hasMonotonicAdvance = Boolean(
    input.evalAfter?.isTerminal
    || scoreImproved
    || newPlaceDiscovered
    || newUniqueNarrativeCount > 0,
  )

  const isCandidateAmbientStaticStep = Boolean(
    input.dispatched
    && input.uiChanged
    && visualAmbientSurface
    && !hasMonotonicAdvance
    && !evalScoreChanged
    && !evalOppScoreChanged
    && !readOnlyInspectionModal
    && !revisitedWindow
    && actionRepeatSig
    && beforeLayout.digest === afterLayout.digest
    && diffHasNoSemanticMutation
    && passesAmbientVisualMotionBound,
  )

  const prevStaticActions = (prevState.recentStaticSemanticActions ?? []).filter(
    rec => rec.semanticDigest === afterLayout.digest,
  )
  const matchedPriorStaticAction = isCandidateAmbientStaticStep && actionRepeatSig
    ? prevStaticActions.some(rec => doesActionRecordMatch(rec, actionRepeatSig))
    : false
  const ambientAnimationStagnation = Boolean(isCandidateAmbientStaticStep && matchedPriorStaticAction)

  let nextRecentStaticSemanticActions: AmbientStaticActionRecord[] = []
  if (isCandidateAmbientStaticStep && actionRepeatSig) {
    const nextEntry: AmbientStaticActionRecord = {
      op: actionRepeatSig.op,
      actionKey: actionRepeatSig.actionKey,
      ...(actionRepeatSig.point ? { point: actionRepeatSig.point } : {}),
      semanticDigest: afterLayout.digest,
    }
    nextRecentStaticSemanticActions = [...prevStaticActions, nextEntry]
    if (nextRecentStaticSemanticActions.length > MAX_AMBIENT_STATIC_ACTION_WINDOW)
      nextRecentStaticSemanticActions = nextRecentStaticSemanticActions.slice(-MAX_AMBIENT_STATIC_ACTION_WINDOW)
  }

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
  else if (ambientAnimationStagnation) {
    classification = 'no_surface_change'
    canonicalProgress = false
  }
  else {
    classification = 'canonical_progress'
    canonicalProgress = true
  }

  const afterEnsured = ensureLocalStateRecord(
    localStates,
    nextLocalStateSeq,
    input.observationAfter,
    input.isPixelObs,
    { allowAmbientSemanticMatch: ambientAnimationStagnation },
  )
  nextLocalStateSeq = afterEnsured.nextSeq
  let beforeRec = localStates.find(s => s.stateId === beforeStateId)
  const afterRec = localStates[afterEnsured.index]!

  if (ambientAnimationStagnation) {
    // Aggregate ambient-animation failures onto the earliest semantic-matched hub state so
    // `getExhaustedActionsForObservation` and v3.2 dead-loop advisories see cumulative counts
    // even as background animation continuously mutates `surfaceHash` and `perceptualHash`.
    const ambientIdx = findMatchingLocalStateIndex(localStates, input.observationAfter, input.isPixelObs, {
      allowAmbientSemanticMatch: true,
    })
    const canonicalAmbientRec = ambientIdx >= 0 ? localStates[ambientIdx]! : afterRec
    canonicalAmbientRec.hasAmbientStagnationFailures = true
    canonicalAmbientRec.surfaceHash = afterSurfaceHash
    if (afterPerceptualHash)
      canonicalAmbientRec.perceptualHash = afterPerceptualHash
    beforeRec = canonicalAmbientRec
  }

  const actionSummary = input.actionSummary?.trim()
  const actionTargetKey = input.actionTargetKey?.trim()
  const isWaitAction = input.actionOp === 'wait'

  if (beforeRec && actionSummary && !isWaitAction && !input.waitDuringDark) {
    const bumpStateFailure = (rec: CanonicalLocalStateRecord, summary: string, targetKey?: string) => {
      let summaryKey = summary
      let targetCountKey = targetKey
      if (ambientAnimationStagnation && actionRepeatSig?.point) {
        const pt = actionRepeatSig.point
        const existingNearbySummary = Object.keys(rec.nonProgressActionCounts).find((k) => {
          const parsed = parseCoordinatePair(k)
          return parsed ? Math.hypot(parsed.x - pt.x, parsed.y - pt.y) <= AMBIENT_POINT_PROXIMITY_PX : false
        })
        if (existingNearbySummary)
          summaryKey = existingNearbySummary
        if (targetKey) {
          const existingNearbyTarget = Object.keys(rec.nonProgressTargetCounts).find((k) => {
            const parsed = parseCoordinatePair(k)
            return parsed ? Math.hypot(parsed.x - pt.x, parsed.y - pt.y) <= AMBIENT_POINT_PROXIMITY_PX : false
          })
          if (existingNearbyTarget)
            targetCountKey = existingNearbyTarget
        }
      }
      rec.nonProgressActionCounts[summaryKey] = (rec.nonProgressActionCounts[summaryKey] ?? 0) + 1
      if (targetCountKey)
        rec.nonProgressTargetCounts[targetCountKey] = (rec.nonProgressTargetCounts[targetCountKey] ?? 0) + 1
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
  const consecutivePointerNoProgressSteps = canonicalProgress
    ? 0
    : isPointerAction
      ? (prevState.consecutivePointerNoProgressSteps ?? 0) + 1
      : (input.actionOp === 'wait' || !input.actionOp)
          ? (prevState.consecutivePointerNoProgressSteps ?? 0)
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
    consecutivePointerNoProgressSteps,
    recentStaticSemanticActions: nextRecentStaticSemanticActions,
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
    ...(ambientAnimationStagnation ? { ambientAnimationStagnation } : {}),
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
  let idx = findMatchingLocalStateIndex(state.localStates, observation, isPixelObs)
  if (idx < 0) {
    idx = findMatchingLocalStateIndex(state.localStates, observation, isPixelObs, {
      allowAmbientSemanticMatch: true,
      requireAmbientFailures: true,
    })
  }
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
  options?: {
    capabilities?: AtomicSurfaceCapabilities
  },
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

  const supportsKeyboard = Boolean(options?.capabilities?.inputModes?.includes('keyboard'))
  const hasExplicitKeys = Boolean(
    (observation?.availableKeys && observation.availableKeys.length > 0)
    || (options?.capabilities?.declaredKeys && options.capabilities.declaredKeys.length > 0),
  )
  const hasFailedPointerLoop = Boolean(
    (state.consecutivePointerNoProgressSteps ?? 0) >= 2
    || localExhausted?.exhaustedSummaries.some(e => e.summary.toLowerCase().startsWith('click'))
    || observation?.evidenceRefs?.includes('canvas:suggest_keyboard_probe'),
  )
  const untriedCanvasKeyboardKeys = (
    !isPixelObs
    && supportsKeyboard
    && !hasExplicitKeys
    && isPureCanvasSurfaceObservation(observation)
    && hasFailedPointerLoop
  )
    ? DEFAULT_CANVAS_KEYBOARD_EXPLORATION_KEYS.filter(k => !localExhausted?.exhaustedTargetKeys.has(`key:${k}`))
    : []
  const canvasKeyboardHint = untriedCanvasKeyboardKeys.length > 0
    ? ` This pure-canvas surface also accepts keyboard input; if pointer clicks on canvas/OCR targets produce no effect, probe keyboard navigation/confirm via press_key [${untriedCanvasKeyboardKeys.slice(0, 5).join(', ')}].`
    : ''

  const modalState = observation ? detectGenericModalPanelState(observation) : undefined
  if (modalState?.panelKind === 'forced_submission_modal') {
    const submitNames = modalState.primarySubmitControls.slice(0, 3).map(s => `"${s}"`).join(', ') || 'submit'
    return `[Progress Advisory]: Recent ${state.consecutiveNonProgressSteps} steps produced no net game progression inside a mandatory selection/submission modal with NO close/exit control. Do NOT attempt to close or exit this panel; select the matching slot/option and click the primary submit control (${submitNames}).${exhaustedHint}${canvasKeyboardHint}`
  }

  if (state.consecutiveReversibleInspectionSteps >= 1) {
    return `[Progress Advisory]: Recent ${state.consecutiveNonProgressSteps} steps produced no net game progression (toggling reversible UI/detail panels or revisiting recent states); commit a concrete progression action rather than inspecting/toggling panels.${exhaustedHint}${canvasKeyboardHint}`
  }

  return `[Progress Advisory]: Recent ${state.consecutiveNonProgressSteps} steps produced no net game progression (unchanged screen or animation still settling); try an alternative progression action, alignment, or wait if an animation is active.${exhaustedHint}${canvasKeyboardHint}`
}
