import type { AtomicSurfaceObservation, AtomicUiElement } from '../../contracts/surface'
import type { AtomicDecisionPayload } from '../../contracts/trace'
import type {
  ActionCoolingRule,
  ActionExpectation,
  ActionExpectationIntent,
  InteractionRole,
  MetaStepEvidence,
  SemanticActionOutcome,
  SemanticObservationSketch,
} from './reflection-contracts'

import {
  computeHexHammingDistance,
  computeStepTextNovelty,
  computeTextNgramSimilarity,
  extractStructuredNumericTokens,
  normalizeTextForNgrams,
} from './information-gain'

const CURSOR_PREFIX_RE = /^[►▶>→*●■◆]\s*(\S[\s\S]*)$/u
const PROSE_PUNCT_RE = /[。！？.!?，,；;：:—…]/u
const DIRECTIONAL_KEYS = new Set(['up', 'down', 'left', 'right'])
const CONFIRM_KEYS = new Set(['a', 'z', 'enter', 'return', 'space'])
const CANCEL_KEYS = new Set(['b', 'x', 'escape', 'esc', 'backspace'])

export function normalizeCanonicalKeyName(rawKey: string): string {
  const lower = rawKey.trim().toLowerCase()
  switch (lower) {
    case 'arrowup':
      return 'up'
    case 'arrowdown':
      return 'down'
    case 'arrowleft':
      return 'left'
    case 'arrowright':
      return 'right'
    case 'esc':
      return 'escape'
    case 'return':
      return 'enter'
    case 'spacebar':
    case ' ':
      return 'space'
    default:
      return lower
  }
}

export function isConfirmKeyName(rawKey: string): boolean {
  return CONFIRM_KEYS.has(normalizeCanonicalKeyName(rawKey))
}

export function isDirectionalKeyName(rawKey: string): boolean {
  return DIRECTIONAL_KEYS.has(normalizeCanonicalKeyName(rawKey))
}

export function isCancelKeyName(rawKey: string): boolean {
  return CANCEL_KEYS.has(normalizeCanonicalKeyName(rawKey))
}

export function isConfirmActionSignature(rawSig: string): boolean {
  const compact = rawSig.trim().toLowerCase().replace(/\s+/g, ':')
  const match = /^(?:press_key:)?([^@:\s]+)(?:@focus:[\s\S]*)?$/i.exec(compact)
  if (!match?.[1])
    return false
  return isConfirmKeyName(match[1])
}

function normalizeSelectValueToken(rawValue: string): string {
  // `R1-05`: Preserve semantic signs and punctuation (`-1` vs `1`, `v1.2`, etc.) on `select` option values!
  const trimmed = rawValue.trim().toLowerCase().replace(/\s+/g, '_')
  return trimmed || 'empty'
}

export function normalizeCoolingSignature(rawSig: string): string {
  const trimmed = rawSig.trim()
  if (!trimmed)
    return ''
  const lower = trimmed.toLowerCase()
  if (lower === 'wait' || lower.startsWith('wait('))
    return 'wait'

  const splitMatch = /^([a-z_]+)[:\s]+([^\s:][\s\S]*)$/i.exec(trimmed)
  if (!splitMatch) {
    const keyCandidate = normalizeCanonicalKeyName(trimmed)
    if (CONFIRM_KEYS.has(keyCandidate) || DIRECTIONAL_KEYS.has(keyCandidate) || CANCEL_KEYS.has(keyCandidate))
      return `press_key:${keyCandidate}`
    return normalizeTextForNgrams(trimmed) || lower
  }

  const rawOp = splitMatch[1]!.toLowerCase()
  const rest = splitMatch[2]!.trim()

  if (rawOp === 'run_macro' || rawOp === 'macro')
    return `macro:${normalizeTextForNgrams(rest) || rest.toLowerCase()}`

  if (rawOp === 'press_key') {
    const focusIdx = rest.toLowerCase().indexOf('@focus:')
    if (focusIdx >= 0) {
      const keyPart = normalizeCanonicalKeyName(rest.slice(0, focusIdx))
      const focusRaw = rest.slice(focusIdx + 7).trim()
      const normFocus = normalizeTextForNgrams(focusRaw) || focusRaw.toLowerCase()
      return normFocus ? `press_key:${keyPart}@focus:${normFocus}` : `press_key:${keyPart}`
    }
    return `press_key:${normalizeCanonicalKeyName(rest)}`
  }

  if (rawOp === 'scroll') {
    const trailingTokenMatch = /(?:^|[:\s])(up|down|left|right)$/i.exec(rest)
    if (trailingTokenMatch?.[1]) {
      const dir = trailingTokenMatch[1].toLowerCase()
      const rawTarget = rest.slice(0, trailingTokenMatch.index).replace(/[:\s]+$/, '').trim() || 'viewport'
      return `scroll:${normalizeTextForNgrams(rawTarget) || 'viewport'}:${dir}`
    }
    return `scroll:${normalizeTextForNgrams(rest) || 'viewport'}:down`
  }

  if (rawOp === 'select') {
    const eqIdx = rest.indexOf('=')
    if (eqIdx >= 0) {
      const targetPart = rest.slice(0, eqIdx).trim() || 'select'
      const valPart = rest.slice(eqIdx + 1).trim()
      return `select:${normalizeTextForNgrams(targetPart) || targetPart.toLowerCase()}=${normalizeSelectValueToken(valPart)}`
    }
    return `select:${normalizeTextForNgrams(rest) || rest.toLowerCase()}`
  }

  if (rawOp === 'click' && /^xy\(\s*-?\d+\s*,\s*-?\d+\s*\)$/i.test(rest))
    return `click:${rest.replace(/\s+/g, '').toLowerCase()}`

  if (rawOp === 'click' && rest.toLowerCase() === 'dialogue_advance')
    return 'click:dialogue_advance'

  return `${rawOp}:${normalizeTextForNgrams(rest) || rest.toLowerCase()}`
}

function simpleDigest8(input: string): string {
  let h = 0x811C9DC5
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i)
    h = Math.imul(h, 0x01000193)
  }
  return (h >>> 0).toString(16).padStart(8, '0')
}

interface NormalizedTextBlockItem {
  text: string
  confidence: number
  zone?: 'top_hud' | 'center_stage' | 'bottom_dialog'
  /** Normalized `[x0, y0, x1, y1]` in `0..1` */
  normBox?: [number, number, number, number]
}

function extractNormalizedTextBlocks(obs: AtomicSurfaceObservation): NormalizedTextBlockItem[] {
  const items: NormalizedTextBlockItem[] = []
  const v2Ocr = obs.layerV2?.ocrBlocks ?? []
  if (v2Ocr.length > 0) {
    for (const b of v2Ocr) {
      const txt = b.text.trim()
      if (!txt)
        continue
      const z = (b.zone === 'top_hud' || b.zone === 'center_stage' || b.zone === 'bottom_dialog')
        ? b.zone
        : undefined
      items.push({
        text: txt,
        confidence: b.confidence ?? 0.9,
        zone: z,
        normBox: b.bbox,
      })
    }
    return items
  }

  for (const block of (obs.visibleTextBlocks ?? [])) {
    const txt = block.text.trim()
    if (!txt)
      continue
    const r = block.region.toLowerCase()
    const zone: NormalizedTextBlockItem['zone'] = r.includes('top') || r.includes('hud')
      ? 'top_hud'
      : (r.includes('bottom') || r.includes('dialog') ? 'bottom_dialog' : 'center_stage')
    items.push({
      text: txt,
      confidence: 0.9,
      zone,
    })
  }
  return items
}

function collectObservationTextAndFocus(obs: AtomicSurfaceObservation): {
  reliableText: string
  narrativeText: string
  textConfidence: number
  cursorFocusedLabel?: string
  optionLabels: string[]
  hasBottomTextRegion: boolean
  hasGeometricMenuGrid: boolean
  hasLongBottomProse: boolean
} {
  const reliableLines: string[] = []
  const narrativeLines: string[] = []
  const optionLabels: string[] = []
  let cursorFocusedLabel: string | undefined
  let confSum = 0
  let confCount = 0
  let hasBottomTextRegion = false
  let hasLongBottomProse = false

  if (obs.layerV2?.focus?.label) {
    const cleanFocus = obs.layerV2.focus.label.trim()
    if (cleanFocus)
      cursorFocusedLabel = cleanFocus
  }

  const blocks = extractNormalizedTextBlocks(obs)
  const shortMenuCandidates: NormalizedTextBlockItem[] = []

  for (const block of blocks) {
    const txt = block.text
    const conf = block.confidence
    confSum += conf
    confCount += 1

    const isBottom = block.zone === 'bottom_dialog' || (block.normBox ? block.normBox[1] >= 0.63 : false)
    if (isBottom) {
      hasBottomTextRegion = true
      if (normalizeTextForNgrams(txt).length >= 9 || PROSE_PUNCT_RE.test(txt))
        hasLongBottomProse = true
    }

    const cursorMatch = txt.match(CURSOR_PREFIX_RE)
    if (cursorMatch?.[1]) {
      const label = cursorMatch[1].trim()
      if (!cursorFocusedLabel && label)
        cursorFocusedLabel = label
      if (label)
        optionLabels.push(label)
    }
    else if (
      conf >= 0.72
      && block.zone !== 'top_hud'
      && txt.length >= 1
      && txt.length <= 12
      && !PROSE_PUNCT_RE.test(txt)
    ) {
      shortMenuCandidates.push(block)
    }

    if (conf >= 0.68 && block.zone !== 'top_hud') {
      reliableLines.push(txt.replace(/^\s*[►▶>→*●■◆]\s*/u, ''))
      if (isBottom || txt.length >= 6 || PROSE_PUNCT_RE.test(txt))
        narrativeLines.push(txt)
    }
  }

  // Fallback if all OCR blocks were in `top_hud`
  if (reliableLines.length === 0) {
    for (const block of blocks) {
      if (block.confidence >= 0.68)
        reliableLines.push(block.text)
    }
  }

  // Geometric menu grid detection (100% domain-agnostic layout geometry):
  // A right-hand or multi-column menu panel in `bottom_dialog` (`>= 2` short items with `x0 >= 0.45`
  // or distinct horizontal columns `|x0_a - x0_b| >= 0.14` at similar `y`) OR `>= 3` centered short choice bars.
  const rightMenuBlocks = shortMenuCandidates.filter(b =>
    b.zone === 'bottom_dialog' && b.normBox && b.normBox[0] >= 0.45,
  )
  const centerChoiceBars = shortMenuCandidates.filter(b =>
    b.zone === 'center_stage'
    && b.normBox
    && b.normBox[0] >= 0.18
    && (b.normBox[2] - b.normBox[0]) <= 0.64
    && b.normBox[1] >= 0.22
    && b.normBox[3] <= 0.66,
  )
  let hasMultiColumnBottom = false
  const bottomShort = shortMenuCandidates.filter(b => b.zone === 'bottom_dialog' && b.normBox)
  for (let i = 0; i < bottomShort.length; i++) {
    for (let j = i + 1; j < bottomShort.length; j++) {
      const a = bottomShort[i]!.normBox!
      const b = bottomShort[j]!.normBox!
      if (Math.abs(a[0] - b[0]) >= 0.14 && Math.abs(a[1] - b[1]) <= 0.14) {
        hasMultiColumnBottom = true
        break
      }
    }
    if (hasMultiColumnBottom)
      break
  }

  const hasGeometricMenuGrid = rightMenuBlocks.length >= 2
    || hasMultiColumnBottom
    || (centerChoiceBars.length >= 3 && !hasLongBottomProse)

  if (rightMenuBlocks.length >= 2) {
    for (const b of rightMenuBlocks)
      optionLabels.push(b.text)
  }
  else if (hasMultiColumnBottom) {
    for (const b of bottomShort)
      optionLabels.push(b.text)
  }
  else if (centerChoiceBars.length >= 3 && !hasLongBottomProse) {
    for (const b of centerChoiceBars)
      optionLabels.push(b.text)
  }

  // Include genuine DOM / non-OCR interactive controls (excluding synthesized `source === 'ocr'` prose/HUD lines)
  for (const el of obs.elements) {
    if (el.disabled)
      continue
    const isSynthesizedOcr = el.source === 'ocr' || el.tag === 'canvas-ocr'
    if (isSynthesizedOcr) {
      // Only count synthesized OCR elements in `choices` zone when there isn't just a single speaker nameplate above long prose
      if (el.zone === 'choices' && !hasLongBottomProse && el.name.trim().length <= 18)
        optionLabels.push(el.name.trim())
      continue
    }
    const name = el.name.trim()
    if (!name)
      continue
    if ((el.highlighted || el.checked) && !cursorFocusedLabel)
      cursorFocusedLabel = name
    if (el.role === 'button' || el.role === 'menuitem' || el.role === 'option' || el.role === 'tab')
      optionLabels.push(name)
  }

  const uniqOptions = [...new Set(optionLabels.map(o => o.trim()).filter(Boolean))].slice(0, 16)
  const reliableText = reliableLines.join(' | ').slice(0, 800)
  const narrativeText = (narrativeLines.length > 0 ? narrativeLines : reliableLines).join(' ').slice(0, 800)
  const textConfidence = confCount > 0 ? Math.max(0, Math.min(1, confSum / confCount)) : (reliableText ? 0.9 : 0.5)

  return {
    reliableText,
    narrativeText,
    textConfidence,
    cursorFocusedLabel,
    optionLabels: uniqOptions,
    hasBottomTextRegion,
    hasGeometricMenuGrid,
    hasLongBottomProse,
  }
}

function classifyInteractionRole(params: {
  obs: AtomicSurfaceObservation
  cursorFocusedLabel?: string
  optionLabels: string[]
  narrativeText: string
  hasBottomTextRegion: boolean
  hasGeometricMenuGrid: boolean
  hasLongBottomProse: boolean
}): { role: InteractionRole, hasModalOrPrompt: boolean, enabledControlCount: number } {
  const enabledEls = params.obs.elements.filter(el => !el.disabled)
  const domEls = enabledEls.filter(el => el.source !== 'ocr' && el.tag !== 'canvas-ocr')
  const dialogButtons = domEls.filter(el =>
    Boolean(el.inDialog) && (el.role === 'button' || el.role === 'menuitem' || el.role === 'option'),
  )
  const textboxes = domEls.filter(el =>
    el.role === 'textbox' || el.role === 'searchbox' || el.role === 'combobox',
  )
  const domActionButtons = domEls.filter(el =>
    el.role === 'button' || el.role === 'menuitem' || el.role === 'option' || el.role === 'tab',
  )

  if (textboxes.length === 1 && domActionButtons.length <= 2) {
    return {
      role: 'form_input',
      hasModalOrPrompt: dialogButtons.length > 0,
      enabledControlCount: enabledEls.length,
    }
  }

  if (dialogButtons.length === 1) {
    return {
      role: 'modal_prompt',
      hasModalOrPrompt: true,
      enabledControlCount: enabledEls.length,
    }
  }

  if (dialogButtons.length >= 2) {
    return {
      role: 'decision_hub',
      hasModalOrPrompt: true,
      enabledControlCount: enabledEls.length,
    }
  }

  if (
    params.cursorFocusedLabel
    || params.hasGeometricMenuGrid
    || params.optionLabels.length >= 2
    || domActionButtons.length >= 2
  ) {
    return {
      role: 'decision_hub',
      hasModalOrPrompt: false,
      enabledControlCount: Math.max(domEls.length, params.optionLabels.length),
    }
  }

  const normalizedNarrativeLen = normalizeTextForNgrams(params.narrativeText).length
  if (
    params.hasLongBottomProse
    || (params.hasBottomTextRegion && normalizedNarrativeLen >= 4)
    || (normalizedNarrativeLen >= 8 && domActionButtons.length <= 1)
  ) {
    return {
      role: 'dialogue_advance',
      hasModalOrPrompt: true,
      enabledControlCount: enabledEls.length,
    }
  }

  if (params.obs.surfaceMode === 'pixel') {
    return {
      role: 'navigation',
      hasModalOrPrompt: false,
      enabledControlCount: enabledEls.length,
    }
  }

  if (params.obs.hasCanvas) {
    return {
      role: 'canvas_playfield',
      hasModalOrPrompt: false,
      enabledControlCount: enabledEls.length,
    }
  }

  return {
    role: domEls.length > 0 ? 'decision_hub' : 'unknown',
    hasModalOrPrompt: false,
    enabledControlCount: enabledEls.length,
  }
}

export function buildSemanticObservationSketch(params: {
  observation: AtomicSurfaceObservation
  stepIndex: number
  timelineEpoch: number
  sceneKey?: string
  placeId?: string
  objectiveScore?: number
  frameRef?: string
}): SemanticObservationSketch {
  const { observation } = params
  const textAndFocus = collectObservationTextAndFocus(observation)
  const roleInfo = classifyInteractionRole({
    obs: observation,
    cursorFocusedLabel: textAndFocus.cursorFocusedLabel,
    optionLabels: textAndFocus.optionLabels,
    narrativeText: textAndFocus.narrativeText,
    hasBottomTextRegion: textAndFocus.hasBottomTextRegion,
    hasGeometricMenuGrid: textAndFocus.hasGeometricMenuGrid,
    hasLongBottomProse: textAndFocus.hasLongBottomProse,
  })

  const pHash = observation.frameMetrics?.perceptualHash
  const isDarkFrame = Boolean(observation.frameMetrics?.isDarkFrame)
  const visualClusterKey = isDarkFrame
    ? 'dark-frame'
    : (pHash
        ? `ph:${pHash.slice(0, 8)}`
        : (params.placeId ?? `sh:${observation.surfaceHash.slice(0, 10)}`))

  const sortedOptions = [...textAndFocus.optionLabels]
    .map(l => normalizeTextForNgrams(l))
    .filter(Boolean)
    .sort()
  const affordanceSignature = simpleDigest8(
    `${roleInfo.role}|${sortedOptions.join(',')}|keys:${(observation.availableKeys ?? []).join(',')}`,
  )
  const hubScope = params.sceneKey ?? observation.layerV2?.sceneKey ?? params.placeId ?? visualClusterKey
  const decisionHubId = `${hubScope}|${roleInfo.role}|${affordanceSignature}`

  return {
    stepIndex: params.stepIndex,
    timelineEpoch: params.timelineEpoch,
    sceneKey: params.sceneKey ?? observation.layerV2?.sceneKey,
    placeId: params.placeId,
    visualClusterKey,
    pHash,
    isDarkFrame,
    interactionRole: roleInfo.role,
    focusedTarget: textAndFocus.cursorFocusedLabel,
    optionLabels: textAndFocus.optionLabels,
    affordanceSignature,
    decisionHubId,
    narrativeText: textAndFocus.narrativeText,
    reliableText: textAndFocus.reliableText,
    numericTokens: extractStructuredNumericTokens(textAndFocus.reliableText),
    textConfidence: Number(textAndFocus.textConfidence.toFixed(3)),
    hasModalOrPrompt: roleInfo.hasModalOrPrompt,
    enabledControlCount: roleInfo.enabledControlCount,
    availableKeys: [...(observation.availableKeys ?? [])],
    objectiveScore: params.objectiveScore,
    frameRef: params.frameRef ?? observation.screenshotPath,
  }
}

export function buildCanonicalActionSignature(
  payload: AtomicDecisionPayload,
  before: SemanticObservationSketch,
  elements?: readonly AtomicUiElement[],
): string {
  if (payload.kind === 'run_macro')
    return `macro:${normalizeTextForNgrams(payload.macroId) || payload.macroId.trim().toLowerCase()}`
  const act = payload.action
  if (act.op === 'press_key') {
    const key = normalizeCanonicalKeyName(act.key)
    if (before.interactionRole === 'decision_hub' && CONFIRM_KEYS.has(key) && before.focusedTarget) {
      return `press_key:${key}@focus:${normalizeTextForNgrams(before.focusedTarget) || before.focusedTarget.toLowerCase()}`
    }
    return `press_key:${key}`
  }
  if (act.op === 'wait')
    return 'wait'
  if (act.op === 'scroll') {
    const dx = act.deltaX ?? 0
    const dy = act.deltaY ?? 320
    const dir = Math.abs(dy) >= Math.abs(dx)
      ? (dy >= 0 ? 'down' : 'up')
      : (dx >= 0 ? 'right' : 'left')
    const rawTarget = (payload.targetKey ?? act.ref ?? 'viewport').trim() || 'viewport'
    return `scroll:${normalizeTextForNgrams(rawTarget) || 'viewport'}:${dir}`
  }
  if (act.op === 'select') {
    const rawTarget = (payload.targetKey ?? act.ref ?? 'select').trim() || 'select'
    const normTarget = normalizeTextForNgrams(rawTarget) || rawTarget.toLowerCase()
    const normVal = normalizeSelectValueToken(act.value)
    return `select:${normTarget}=${normVal}`
  }
  if (act.op === 'click' && (act.x !== undefined && act.y !== undefined) && !act.ref) {
    if (elements && elements.length > 0) {
      const hits = elements.filter(el =>
        !el.disabled
        && el.source !== 'ocr'
        && el.tag !== 'canvas'
        && el.tag !== 'canvas-ocr'
        && act.x! >= el.bbox.x
        && act.x! <= el.bbox.x + el.bbox.width
        && act.y! >= el.bbox.y
        && act.y! <= el.bbox.y + el.bbox.height,
      )
      if (hits.length === 1) {
        const sole = hits[0]!
        const label = sole.name.trim() || sole.ref
        return `click:${normalizeTextForNgrams(label) || label.toLowerCase()}`
      }
    }
    return `click:xy(${Math.round(act.x / 32) * 32},${Math.round(act.y / 32) * 32})`
  }
  const target = (payload.targetKey ?? payload.summary).trim()
  // For dialogue clicks whose `targetKey` is the changing dialogue line text itself, canonicalize to `click:dialogue_advance`
  if (act.op === 'click' && before.interactionRole === 'dialogue_advance')
    return 'click:dialogue_advance'
  return `${act.op}:${normalizeTextForNgrams(target) || target.toLowerCase()}`
}

export function inferActionExpectation(
  before: SemanticObservationSketch,
  payload: AtomicDecisionPayload,
  elements?: readonly AtomicUiElement[],
): ActionExpectation {
  const actionSignature = buildCanonicalActionSignature(payload, before, elements)
  const actionOp = payload.kind === 'run_macro' ? 'run_macro' : payload.action.op
  const key = payload.kind === 'act' && payload.action.op === 'press_key'
    ? normalizeCanonicalKeyName(payload.action.key)
    : undefined

  let intent: ActionExpectationIntent = 'exploratory_act'
  if (actionOp === 'wait') {
    intent = 'state_wait'
  }
  else if (actionOp === 'type') {
    intent = 'form_commit'
  }
  else if (key && DIRECTIONAL_KEYS.has(key)) {
    intent = before.interactionRole === 'decision_hub' ? 'exploratory_act' : 'spatial_move'
  }
  else if (before.interactionRole === 'modal_prompt' || before.interactionRole === 'dialogue_advance') {
    if (!key || CONFIRM_KEYS.has(key) || CANCEL_KEYS.has(key) || actionOp === 'click')
      intent = 'dismiss_feedback'
  }
  else if (before.interactionRole === 'decision_hub') {
    if ((key && CONFIRM_KEYS.has(key)) || actionOp === 'click' || actionOp === 'select')
      intent = 'branch_selection'
  }

  return {
    intent,
    actionSignature,
    actionOp,
    targetKey: payload.targetKey,
    key,
    fromHubId: before.decisionHubId,
    fromInteractionRole: before.interactionRole,
    fromFocusedTarget: before.focusedTarget,
    fromVisualCluster: before.visualClusterKey,
    expectedMaxReturnSteps: 3,
  }
}

/**
 * Unified hard structural conflict predicate (`P1-F1-03` / `R1-04`):
 * Rejects cross-hub identity matching whenever explicit `sceneKey` or `placeId` conflicts,
 * or whenever BOTH hubs expose `>= 2` normalized options with zero intersection — BEFORE
 * any `decisionHubId` shortcut or `pHash <= 6` visual similarity check!
 */
export function hasHardHubStructuralConflict(
  a: { sceneKey?: string, placeId?: string, optionLabels?: readonly string[] },
  b: { sceneKey?: string, placeId?: string, optionLabels?: readonly string[] },
): boolean {
  if (a.sceneKey && b.sceneKey && a.sceneKey !== b.sceneKey)
    return true
  if (a.placeId && b.placeId && a.placeId !== b.placeId)
    return true
  const optsA = (a.optionLabels ?? []).map(o => normalizeTextForNgrams(o)).filter(Boolean)
  const optsB = (b.optionLabels ?? []).map(o => normalizeTextForNgrams(o)).filter(Boolean)
  if (optsA.length >= 2 && optsB.length >= 2) {
    const setA = new Set(optsA)
    let shared = 0
    for (const optB of optsB) {
      if (setA.has(optB)) {
        shared += 1
        break
      }
    }
    if (shared === 0)
      return true
  }
  return false
}

/**
 * Matches `currentSketch` against a cooling rule's FROZEN historical hub identity (`R1-04`).
 * Strictly prohibits filling missing historical fields from `currentSketch` (zero self-comparison tautology).
 */
export function matchesCoolingHub(
  currentSketch: SemanticObservationSketch,
  rule: Pick<
    ActionCoolingRule,
    | 'decisionHubId'
    | 'hubSceneKey'
    | 'hubPlaceId'
    | 'hubOptionLabels'
    | 'hubAffordanceSignature'
    | 'hubVisualClusterKey'
    | 'hubPhash'
  >,
): boolean {
  if (currentSketch.interactionRole !== 'decision_hub')
    return false
  if (hasHardHubStructuralConflict(currentSketch, {
    sceneKey: rule.hubSceneKey,
    placeId: rule.hubPlaceId,
    optionLabels: rule.hubOptionLabels,
  })) {
    return false
  }
  if (currentSketch.decisionHubId === rule.decisionHubId)
    return true

  const pHashClose = Boolean(
    rule.hubPhash && currentSketch.pHash && computeHexHammingDistance(rule.hubPhash, currentSketch.pHash) <= 6,
  )
  const sameVisualCluster = Boolean(
    rule.hubVisualClusterKey
    && rule.hubVisualClusterKey !== 'dark-frame'
    && currentSketch.visualClusterKey === rule.hubVisualClusterKey,
  )

  const normRuleOpts = (rule.hubOptionLabels ?? []).map(o => normalizeTextForNgrams(o)).filter(Boolean)
  const normCurrOpts = currentSketch.optionLabels.map(o => normalizeTextForNgrams(o)).filter(Boolean)
  let sharedOpts = 0
  if (normRuleOpts.length >= 2 && normCurrOpts.length >= 2) {
    const ruleSet = new Set(normRuleOpts)
    for (const opt of normCurrOpts) {
      if (ruleSet.has(opt))
        sharedOpts += 1
    }
  }

  if (pHashClose)
    return true

  const sameExplicitScope = Boolean(
    (rule.hubSceneKey && rule.hubSceneKey === currentSketch.sceneKey)
    || (rule.hubPlaceId && rule.hubPlaceId === currentSketch.placeId)
    || sameVisualCluster,
  )

  if (normRuleOpts.length >= 2 && normCurrOpts.length >= 2) {
    const minLen = Math.min(normRuleOpts.length, normCurrOpts.length)
    if (minLen >= 3 && sharedOpts >= minLen - 1)
      return true
    if (
      minLen === 2
      && sameExplicitScope
      && (
        sharedOpts === 2
        || (sharedOpts >= 1 && computeTextNgramSimilarity(normRuleOpts.join('|'), normCurrOpts.join('|')) >= 0.55)
      )
    ) {
      return true
    }
  }

  return Boolean(
    rule.hubAffordanceSignature
    && sameVisualCluster
    && currentSketch.affordanceSignature === rule.hubAffordanceSignature,
  )
}

export function areSketchesSameDecisionHub(
  a: SemanticObservationSketch,
  b: SemanticObservationSketch,
): boolean {
  if (a.interactionRole !== 'decision_hub' || b.interactionRole !== 'decision_hub')
    return false
  if (hasHardHubStructuralConflict(a, b))
    return false
  if (a.decisionHubId === b.decisionHubId)
    return true
  const focusMatches = (!a.focusedTarget && !b.focusedTarget)
    || (
      Boolean(a.focusedTarget && b.focusedTarget)
      && normalizeTextForNgrams(a.focusedTarget!) === normalizeTextForNgrams(b.focusedTarget!)
    )
  if (!focusMatches)
    return false
  if (a.pHash && b.pHash && computeHexHammingDistance(a.pHash, b.pHash) <= 6)
    return true
  if (a.optionLabels.length >= 2 && b.optionLabels.length >= 2) {
    const setA = new Set(a.optionLabels.map(o => normalizeTextForNgrams(o)))
    let shared = 0
    for (const optB of b.optionLabels) {
      if (setA.has(normalizeTextForNgrams(optB)))
        shared += 1
    }
    if (shared >= Math.min(a.optionLabels.length, b.optionLabels.length) - 1 && shared >= 2)
      return true
  }
  return a.affordanceSignature === b.affordanceSignature && a.visualClusterKey === b.visualClusterKey
}

/**
 * Evaluates a step's causal expectation and updates the 48-step `MetaStepEvidence` ring buffer.
 */
export function appendStepEvidenceToRingBuffer(params: {
  ringBuffer: readonly MetaStepEvidence[]
  ringCapacity: number
  stepIndex: number
  timelineEpoch: number
  before: SemanticObservationSketch
  after: SemanticObservationSketch
  beforeElements?: readonly AtomicUiElement[]
  beforeViewport?: { width: number, height: number }
  payload: AtomicDecisionPayload
  uiChanged: boolean
  canonicalProgress: boolean
  certifiedMilestone?: string
  suppressPositiveCredit?: boolean
  isMaintenanceStep?: boolean
  strategyWriteClusters: readonly string[]
}): {
  ringBuffer: MetaStepEvidence[]
  latestEvidence: MetaStepEvidence
} {
  if (
    params.before.timelineEpoch !== params.timelineEpoch
    || params.after.timelineEpoch !== params.timelineEpoch
  ) {
    throw new Error('Cross-epoch reflection evidence')
  }

  const sameEpochHistory = params.ringBuffer.filter(ev => ev.timelineEpoch === params.timelineEpoch)
  const historyTexts = sameEpochHistory
    .slice(-32)
    .flatMap(ev => [ev.before.reliableText, ev.after.reliableText])
    .filter(t => normalizeTextForNgrams(t).length >= 2)

  const textNovelty = computeStepTextNovelty(params.after.reliableText, historyTexts)
  const historyNumerics = new Set(sameEpochHistory.flatMap(ev => ev.after.numericTokens))
  const numericNovelty = params.after.numericTokens.some(tok => !historyNumerics.has(tok))

  const expectation = inferActionExpectation(params.before, params.payload, params.beforeElements)
  const suppressPositiveProgressCredit = Boolean(params.suppressPositiveCredit || params.isMaintenanceStep)
  const scoreImproved = !suppressPositiveProgressCredit
    && params.before.objectiveScore !== undefined
    && params.after.objectiveScore !== undefined
    && params.after.objectiveScore > params.before.objectiveScore
  // `M13-1-R4 P0-01.2` & `M13-1-R7 P1-10 D`: `certifiedMilestone` MUST NOT participate in computing `expectationStatus`,
  // and `isMaintenanceStep` suppresses positive `netProgress` credit WITHOUT falsifying `expectationStatus` into `'contradicted'`!
  const independentScoreProgress = !suppressPositiveProgressCredit
    && params.uiChanged
    && scoreImproved

  const nextBuffer = params.ringBuffer.map(ev => ({ ...ev, outcome: { ...ev.outcome } }))

  let outcome: SemanticActionOutcome
  if (params.suppressPositiveCredit) {
    outcome = {
      expectationStatus: 'contradicted',
      outcomeTag: 'rejected',
      netProgress: 'none',
      summaryTag: 'failure_transition (netProgress=none)',
    }
  }
  else if (!params.uiChanged && expectation.intent !== 'state_wait') {
    outcome = {
      expectationStatus: 'contradicted',
      outcomeTag: 'no_effect',
      netProgress: 'none',
      summaryTag: 'no_effect (netProgress=none)',
    }
  }
  else if (expectation.intent === 'dismiss_feedback') {
    const returnedToHub = params.after.interactionRole === 'decision_hub'
    if (returnedToHub) {
      for (let idx = nextBuffer.length - 1; idx >= Math.max(0, nextBuffer.length - 2); idx--) {
        const prev = nextBuffer[idx]!
        if (prev.timelineEpoch !== params.timelineEpoch)
          break
        if (prev.outcome.netProgress === 'verified')
          break
        if (
          prev.expectation.intent === 'branch_selection'
          && areSketchesSameDecisionHub(prev.before, params.after)
        ) {
          prev.outcome = {
            expectationStatus: 'contradicted',
            outcomeTag: 'rejected',
            netProgress: 'none',
            summaryTag: 'rejected->bounced_to_hub (netProgress=none)',
          }
          break
        }
      }
    }
    outcome = independentScoreProgress
      ? {
          expectationStatus: 'satisfied',
          outcomeTag: 'advanced',
          netProgress: 'verified',
          summaryTag: 'advanced (netProgress=verified)',
        }
      : {
          expectationStatus: params.uiChanged ? 'satisfied' : 'contradicted',
          outcomeTag: returnedToHub ? 'dismissed' : (params.uiChanged ? 'accepted' : 'no_effect'),
          netProgress: (!suppressPositiveProgressCredit && textNovelty >= 0.42) ? 'unknown' : 'none',
          summaryTag: returnedToHub
            ? 'dismissed->returned_to_hub (netProgress=none)'
            : ((!suppressPositiveProgressCredit && textNovelty >= 0.42) ? 'dialogue_advanced (novel_text)' : 'dismissed (netProgress=none)'),
        }
  }
  else if (expectation.intent === 'branch_selection') {
    const priorRejectedSameBranch = sameEpochHistory.some(prev =>
      prev.expectation.intent === 'branch_selection'
      && prev.expectation.actionSignature === expectation.actionSignature
      && areSketchesSameDecisionHub(prev.before, params.before)
      && prev.outcome.expectationStatus === 'contradicted',
    )
    const bouncedImmediately = areSketchesSameDecisionHub(params.before, params.after) && textNovelty < 0.3
    const repeatedRejectionPopup = priorRejectedSameBranch
      && (params.after.interactionRole === 'modal_prompt' || params.after.interactionRole === 'dialogue_advance')
      && textNovelty < 0.38

    if ((bouncedImmediately || repeatedRejectionPopup) && !independentScoreProgress) {
      outcome = {
        expectationStatus: 'contradicted',
        outcomeTag: 'rejected',
        netProgress: 'none',
        summaryTag: 'rejected->repeat_feedback (netProgress=none)',
      }
    }
    else {
      const prevStep = sameEpochHistory.at(-1)
      const toggledBack = !independentScoreProgress && Boolean(
        prevStep
        && prevStep.before.visualClusterKey === params.after.visualClusterKey
        && prevStep.before.affordanceSignature === params.after.affordanceSignature
        && textNovelty < 0.25,
      )
      outcome = toggledBack
        ? {
            expectationStatus: 'contradicted',
            outcomeTag: 'returned_to_hub',
            netProgress: 'none',
            summaryTag: 'returned_to_prior_state (netProgress=none)',
          }
        : (independentScoreProgress
            ? {
                expectationStatus: 'satisfied',
                outcomeTag: 'advanced',
                netProgress: 'verified',
                summaryTag: 'advanced (netProgress=verified)',
              }
            : {
                expectationStatus: params.canonicalProgress ? 'satisfied' : 'pending',
                outcomeTag: params.canonicalProgress ? 'accepted' : 'pending',
                netProgress: (!suppressPositiveProgressCredit && params.canonicalProgress) ? 'unknown' : 'none',
                summaryTag: params.canonicalProgress ? 'accepted' : 'pending_feedback',
              })
    }
  }
  else if (independentScoreProgress) {
    outcome = {
      expectationStatus: 'satisfied',
      outcomeTag: 'advanced',
      netProgress: 'verified',
      summaryTag: 'advanced (netProgress=verified)',
    }
  }
  else if (expectation.intent === 'state_wait') {
    outcome = {
      expectationStatus: params.uiChanged ? 'satisfied' : 'inconclusive',
      outcomeTag: params.uiChanged ? 'accepted' : 'pending',
      netProgress: 'none',
      summaryTag: params.uiChanged ? 'wait->changed' : 'wait->unchanged',
    }
  }
  else {
    const prevStep = sameEpochHistory.at(-1)
    const oscillatedBack = Boolean(
      prevStep
      && prevStep.before.visualClusterKey === params.after.visualClusterKey
      && prevStep.before.affordanceSignature === params.after.affordanceSignature
      && params.before.visualClusterKey !== params.after.visualClusterKey
      && textNovelty < 0.25,
    )
    outcome = oscillatedBack
      ? {
          expectationStatus: 'contradicted',
          outcomeTag: 'returned_to_hub',
          netProgress: 'none',
          summaryTag: 'oscillated_back (netProgress=none)',
        }
      : {
          expectationStatus: params.uiChanged ? 'satisfied' : 'contradicted',
          outcomeTag: params.uiChanged ? 'accepted' : 'no_effect',
          netProgress: (!suppressPositiveProgressCredit && textNovelty >= 0.42) ? 'unknown' : 'none',
          summaryTag: params.uiChanged ? 'changed' : 'no_effect (netProgress=none)',
        }
  }

  // Post-hoc milestone netProgress annotation (`M13-1-R4 P0-01.2`): NEVER modifies `expectationStatus`,
  // and ONLY upgrades `netProgress` when independent expectation evaluation already landed on `'satisfied'`.
  if (
    !params.suppressPositiveCredit
    && params.uiChanged
    && Boolean(params.certifiedMilestone)
    && outcome.expectationStatus === 'satisfied'
    && outcome.netProgress !== 'verified'
  ) {
    outcome = {
      ...outcome,
      outcomeTag: 'advanced',
      netProgress: 'verified',
      summaryTag: 'advanced (netProgress=verified)',
    }
  }

  const latestEvidence: MetaStepEvidence = {
    stepIndex: params.stepIndex,
    timelineEpoch: params.timelineEpoch,
    before: params.before,
    after: params.after,
    ...(params.beforeElements ? { beforeElements: structuredClone([...params.beforeElements]) } : {}),
    ...(
      params.beforeViewport
      && Number.isInteger(params.beforeViewport.width)
      && Number.isInteger(params.beforeViewport.height)
      && params.beforeViewport.width > 2
      && params.beforeViewport.height > 2
        ? { beforeViewport: { width: params.beforeViewport.width, height: params.beforeViewport.height } }
        : {}
    ),
    expectation,
    outcome,
    textNovelty: Number(textNovelty.toFixed(4)),
    numericNovelty,
    uiChanged: params.uiChanged,
    canonicalProgress: params.canonicalProgress,
    certifiedMilestone: params.certifiedMilestone,
    strategyWriteClusters: [...params.strategyWriteClusters],
  }

  nextBuffer.push(latestEvidence)
  const trimmed = nextBuffer.length > params.ringCapacity
    ? nextBuffer.slice(nextBuffer.length - params.ringCapacity)
    : nextBuffer

  return {
    ringBuffer: trimmed,
    latestEvidence,
  }
}
