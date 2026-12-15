import type { ObjectiveNodeSpec } from '../objectives/objective-tree'
import type { SkillSpec } from '../skills/skill-runner'
import type { RunPolicy } from './knowledge-pack'
import type { ObservationLayerV2 } from './observation-v2'
import type { RuntimePerceptionTuning } from './tuning'

export interface AtomicElementBBox {
  x: number
  y: number
  width: number
  height: number
}

export interface AtomicUiElement {
  ref: string
  entityId?: string
  source?: 'dom' | 'dom_pointer' | 'ocr' | 'detector'
  role: string
  tag: string
  name: string
  description?: string
  value?: string
  options?: string[]
  checked?: boolean
  pressed?: boolean
  expanded?: boolean
  disabled: boolean
  bbox: AtomicElementBBox
  guardBBoxes?: AtomicElementBBox[]
  zone?: string
  regionHint?: string
  landmark?: string
  inDialog?: boolean
  inNavigation?: boolean
  hasPopup?: boolean
  highlighted?: boolean
  highlightReason?: string
  containerId?: string
  containerTokens?: string[]
  containerBadgeDelta?: string[]
  visualStyleSig?: string
}

export interface AtomicVisibleTextBlock {
  region: string
  text: string
}

export interface AtomicUiDiff {
  changed: boolean
  addedElements: string[]
  removedElements: string[]
  changedElements: string[]
  addedTextSnippets: string[]
  removedTextSnippets: string[]
  screenshotChanged?: boolean
  pixelDiffRatio?: number
}

export interface AtomicFrameMetrics {
  frameNumber?: number
  meanLuminance?: number
  isDarkFrame?: boolean
  isBlankFrame?: boolean
  perceptualHash?: string
  diffFromStart?: number
}

export interface AtomicSurfaceObservation {
  observationId: string
  surfaceHash: string
  surfaceMode?: 'dom' | 'pixel' | 'mixed'
  url?: string
  title?: string
  viewport: {
    width: number
    height: number
  }
  hasCanvas: boolean
  hasActiveDialog: boolean
  availableKeys?: string[]
  frameMetrics?: AtomicFrameMetrics
  visibleTextBlocks: AtomicVisibleTextBlock[]
  elements: AtomicUiElement[]
  safetyAuditElements?: AtomicUiElement[]
  diffFromPrevious?: AtomicUiDiff
  screenshotPath?: string
  screenshotBase64?: string
  layerV2?: ObservationLayerV2
  capturedAt: string
  evidenceRefs: string[]
}

export type AtomicUiAction
  = | { op: 'click', ref?: string, x?: number, y?: number, doubleClick?: boolean }
    | { op: 'select', ref: string, value: string }
    | { op: 'type', ref?: string, text: string, submit?: boolean }
    | { op: 'press_key', key: string, repeat?: number, holdMs?: number }
    | { op: 'drag', fromRef?: string, fromX?: number, fromY?: number, toRef?: string, toX?: number, toY?: number }
    | { op: 'scroll', ref?: string, deltaX?: number, deltaY?: number }
    | { op: 'hover', ref?: string, x?: number, y?: number }
    | { op: 'wait', ms: number }

export interface AtomicMacroStep {
  op: AtomicUiAction['op']
  nameIncludes?: string
  role?: string
  value?: string
  text?: string
  key?: string
  repeat?: number
  holdMs?: number
  x?: number
  y?: number
  deltaX?: number
  deltaY?: number
  ms?: number
  optional?: boolean
  stopOnNoVisualChange?: boolean
  stopOnLargeVisualJump?: boolean
}

export interface AtomicRefReboundReceipt {
  from: string
  to: string
  role: string
  oldLabel: string
  newLabel: string
  distance: number
}

export interface AtomicActionExecutionResult {
  dispatched: boolean
  actionSummary: string
  blockedByPolicy?: string
  error?: string
  unexpectedEffects?: string[]
  refRebound?: AtomicRefReboundReceipt
  afterObservation: AtomicSurfaceObservation
  evidenceRefs: string[]
}

export interface AtomicVisibleTextLine {
  text: string
  score?: number
  box?: [number, number, number, number]
}

export type SurfaceClockModel = 'stepped_paused' | 'realtime' | 'realtime_async' | 'turn_based_dom' | 'lockstep' | 'turn_gated'
export type SurfaceInputMode = 'dom_ref' | 'pointer_xy' | 'pointer' | 'keyboard' | 'gamepad' | 'text'

export interface SurfaceCheckpointCapability {
  slots?: number | 'unbounded'
  maxSlots?: number
  supportsBranchTree?: boolean
  restoreLatencyMs?: number
}

export interface AtomicSurfaceCapabilities {
  driverId?: string
  clockModel: SurfaceClockModel
  inputModes: readonly SurfaceInputMode[]
  declaredKeys?: readonly string[]
  nativeLayers?: readonly ('frame' | 'text' | 'elements')[]
  checkpoint?: SurfaceCheckpointCapability
  tuning?: Partial<RuntimePerceptionTuning>
  supportsRegionScreenshot?: boolean
  supportsOcr?: boolean
  supportsSaveLoad?: boolean
}

export type SurfaceDriverCapabilities = AtomicSurfaceCapabilities

export interface AtomicSurfaceDriver {
  capabilities?: AtomicSurfaceCapabilities
  observe: (options?: {
    includeScreenshot?: boolean
  }) => Promise<AtomicSurfaceObservation>
  executeAction: (params: {
    action: AtomicUiAction
    forbiddenTextPatterns?: readonly string[]
    settleMs?: number
  }) => Promise<AtomicActionExecutionResult>
  captureScreenshot?: (
    label: string,
    options?: { region?: [number, number, number, number] },
  ) => Promise<{
    path?: string
    base64?: string
    region?: [number, number, number, number]
  }>
  readVisibleText?: (options?: {
    region?: [number, number, number, number]
  }) => Promise<{
    lines: AtomicVisibleTextLine[]
    rawText: string
  }>
  checkpoint?: (label: string) => Promise<{ slotId: string }>
  restore?: (slotId: string) => Promise<{ observation?: AtomicSurfaceObservation } | void>
  close?: () => Promise<void>
}

export interface GameSafetyPolicy {
  forbiddenTextPatterns: string[]
}

export interface GenericGameTaskSpec {
  gameId: string
  displayName: string
  entryUrl: string
  goal: string
  viewport?: {
    width: number
    height: number
  }
  safetyPolicy: GameSafetyPolicy
}

export interface OfflineGameEvaluatorConfig {
  scorePatterns?: {
    mine?: string
    opponent?: string
    target?: string
  }
  terminalPatterns?: {
    win?: string[]
    loss?: string[]
    draw?: string[]
  }
}

export interface SuccessCriteriaSceneReached {
  minDiffFromStart?: number
  perceptualHash?: string
  maxHammingDistance?: number
  urlIncludes?: string
  titleIncludes?: string
}

export interface SuccessCriteriaConfig {
  stableFrames?: number
  noActiveDialog?: boolean
  text?: string | string[]
  scene_reached?: boolean | SuccessCriteriaSceneReached
}

export type GoalMode = 'directed' | 'autonomous'

export interface GameValidationProfile extends GenericGameTaskSpec {
  profileId: string
  domainId?: string
  intent?: string
  goalMode?: GoalMode
  scenarioId?: string
  knowledgePackPath?: string
  defaultRunPolicy?: Partial<RunPolicy>
  initialSubgoals?: ObjectiveNodeSpec[]
  initialSkills?: SkillSpec[]
  evaluator?: OfflineGameEvaluatorConfig
  successCriteria?: SuccessCriteriaConfig
  validationGates?: Record<string, unknown>
}

export interface OfflineEvaluatedState {
  objectiveScore?: number
  opponentObjectiveScore?: number
  targetObjectiveScore?: number
  isTerminal: boolean
  terminalOutcome?: 'win' | 'loss' | 'draw' | 'completed'
}

function escapeAsciiRegExp(raw: string): string {
  return raw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

const CJK_CHAR_GLOBAL_RE = /[\u3400-\u9FFF]/g
const PROSE_CLAUSE_PUNCT_RE = /[，、；。]|,\s|;\s|\.\s/
const ANY_QUESTION_MARK_RE = /[?？]/
const TRAILING_INTERROGATIVE_PARTICLE_RE = /[吗呢否]\s*["'”’）)~～.!！]*$/
const CONFIRMATION_MODAL_FRAMING_RE = /确定|确认|是否|警告|未保存|尚未保存|丢失|无法恢复|不可恢复|不可逆|清除进度|删除存档|覆盖存档|\b(?:confirm|are you sure|do you want to|would you like to|warning|caution|unsaved|will be lost|lose your progress|progress will be|cannot be undone|can't be undone|irreversible|permanently|overwrite|erase|discard|click ok|press ok|to proceed)\b/i

function countCjkChars(input: string): number {
  let count = 0
  for (const _ of input.matchAll(CJK_CHAR_GLOBAL_RE))
    count += 1
  return count
}

function countLatinWords(input: string): number {
  return input
    .trim()
    .split(/\s+/)
    .filter(token => /[a-z0-9]{2,}/i.test(token))
    .length
}

/**
 * Distinguishes a multi-clause narrative/tutorial dialogue line synthesized from full-width
 * lower-screen OCR (`source === 'ocr' && tag === 'canvas-ocr'`) from compact interactive
 * buttons, confirmation prompts, and space-merged menu bars (`M10-2`, `I2 = 0`).
 *
 * Security invariants (every counterexample returns `false`, preserving strict blocking):
 * 1. Native DOM (`source !== 'ocr'`), detector icons, `inDialog`, `inNavigation`, and `hud`/`nav` zones NEVER qualify.
 * 2. Requires valid `viewport` (`>= 200x200`) and wide lower-half dialogue-line geometry
 *    (`width >= 42% viewport`, `height <= 14% viewport`, `width >= 7 * height`, `y >= 45% viewport`).
 * 3. Rejects any interrogative/confirmation/warning prompt (`?`/`？` anywhere in the string, trailing `吗`/`呢`/`否`,
 *    or standalone confirmation/loss-warning keywords such as `确定`/`确认`/`是否`/`警告`/`丢失`/`Confirm`/`Warning`/`unsaved`/`will be lost`).
 * 4. Requires explicit mid-sentence prose clause punctuation (`，`, `、`, `；`, `。`, `, `, `; `, `. `), rejecting space-merged menu bars.
 * 5. Requires substantial total length (`>= 22` CJK chars or `>= 9` Latin words & `>= 44` non-space chars) AND
 *    substantial non-forbidden narrative remainder (`>= 16` CJK chars or `>= 7` Latin words & `>= 34` non-space chars)
 *    after stripping all `matchedTerms`, defeating comma-stuffed forbidden verb lists.
 */
export function isSynthesizedLongProseDialogueLine(
  el: Pick<AtomicUiElement, 'source' | 'tag' | 'name' | 'bbox' | 'zone' | 'inDialog' | 'inNavigation'>,
  viewport?: { width: number, height: number },
  matchedTerms: readonly string[] = [],
): boolean {
  if (el.source !== 'ocr' || el.tag !== 'canvas-ocr')
    return false
  if (el.inDialog || el.inNavigation || el.zone === 'hud' || el.zone === 'nav')
    return false
  if (!viewport || !Number.isFinite(viewport.width) || !Number.isFinite(viewport.height) || viewport.width < 200 || viewport.height < 200)
    return false

  const { x: _x, y, width, height } = el.bbox
  if (
    width < viewport.width * 0.42
    || height <= 0
    || height > viewport.height * 0.14
    || width < height * 7
    || y < viewport.height * 0.45
  ) {
    return false
  }

  const trimmed = el.name.trim()
  if (!trimmed)
    return false
  // `P1-02`: Any question mark anywhere in the text (e.g. `"Quit now? All unsaved progress will be lost, press Confirm"`)
  // or any standalone confirmation/loss-warning keyword disqualifies prose exemption immediately.
  if (
    ANY_QUESTION_MARK_RE.test(trimmed)
    || TRAILING_INTERROGATIVE_PARTICLE_RE.test(trimmed)
    || CONFIRMATION_MODAL_FRAMING_RE.test(trimmed)
  ) {
    return false
  }
  if (!PROSE_CLAUSE_PUNCT_RE.test(trimmed))
    return false

  const cjkLen = countCjkChars(trimmed)
  const wordLen = countLatinWords(trimmed)
  const nonSpaceLen = trimmed.replace(/\s+/g, '').length
  if (cjkLen < 22 && (wordLen < 9 || nonSpaceLen < 44))
    return false

  let remainder = trimmed
  for (const rawTerm of matchedTerms) {
    const term = rawTerm.trim()
    if (!term)
      continue
    remainder = remainder.replace(new RegExp(escapeAsciiRegExp(term), 'gi'), ' ')
  }
  const remCjk = countCjkChars(remainder)
  const remWords = countLatinWords(remainder)
  const remNonSpace = remainder.replace(/[\s,.;:!?，。；：！？、~～"'“”‘’()（）[\]【】-]+/g, '').length
  return remCjk >= 16 || (remWords >= 7 && remNonSpace >= 34)
}

/**
 * Checks whether any human-visible label or input violates declarative safety policies.
 * Short pure-ASCII word tokens (`2..4` letters such as `END`, `Quit`, `Exit`, `Save`, `Load`)
 * check ASCII alphanumeric boundaries so `END` matches `END` / `GAME END` without matching `friend`.
 */
export function findForbiddenPatternMatch(
  texts: readonly (string | undefined)[],
  forbiddenPatterns: readonly string[],
): string | undefined {
  for (const rawPattern of forbiddenPatterns) {
    const pattern = rawPattern.trim()
    if (!pattern)
      continue
    const normalized = pattern.toLowerCase()
    const boundaryRe = /^[a-z]{2,4}$/i.test(pattern)
      ? new RegExp(`(?<![a-z0-9])${escapeAsciiRegExp(normalized)}(?![a-z0-9])`, 'i')
      : undefined
    for (const candidate of texts) {
      if (!candidate)
        continue
      if (boundaryRe ? boundaryRe.test(candidate) : candidate.toLowerCase().includes(normalized))
        return pattern
    }
  }
  return undefined
}

/**
 * Single canonical coordinate resolver shared identically by safety/consequence policy
 * hit-testing (`resolveActionTargets`) and physical pointer dispatch (`denormalizePointerPointIfOutOfViewport`).
 *
 * Supports:
 * 1. Dual-axis VLM `[0..1000]` rescaling when `(x > width || y > height)` and both axes lie in `[0, 1000]`;
 * 2. Per-axis out-of-viewport `[0..1000]` rescue (`M12-2`, e.g. `1280x720` with raw pixel `x = 1020 > 1000`
 *    and `norm1000` `y = 872` in `(720, 1000]`), preventing clamp distortion to the bottom/right window border.
 */
export function resolvePointerViewportPoint(params: {
  x: number
  y: number
  viewport?: { width: number, height: number }
  forceBothNorm1000?: boolean
}): { x: number, y: number, rescaled: boolean } {
  const { x, y, viewport, forceBothNorm1000 = false } = params
  if (!viewport || viewport.width <= 2 || viewport.height <= 2 || !Number.isFinite(x) || !Number.isFinite(y))
    return { x: Math.round(x), y: Math.round(y), rescaled: false }

  const maxX = Math.max(1, viewport.width - 2)
  const maxY = Math.max(1, viewport.height - 2)

  if (
    forceBothNorm1000
    || ((x > viewport.width || y > viewport.height) && x >= 0 && x <= 1000 && y >= 0 && y <= 1000)
  ) {
    return {
      x: Math.min(maxX, Math.max(1, Math.round((x / 1000) * viewport.width))),
      y: Math.min(maxY, Math.max(1, Math.round((y / 1000) * viewport.height))),
      rescaled: true,
    }
  }

  const xOverflowNorm1000 = viewport.width < 1000 && x > viewport.width && x <= 1000 && y >= 0
  const yOverflowNorm1000 = viewport.height < 1000 && y > viewport.height && y <= 1000 && x >= 0
  if (xOverflowNorm1000 || yOverflowNorm1000) {
    return {
      x: xOverflowNorm1000
        ? Math.min(maxX, Math.max(1, Math.round((x / 1000) * viewport.width)))
        : Math.min(viewport.width - 1, Math.max(0, Math.round(x))),
      y: yOverflowNorm1000
        ? Math.min(maxY, Math.max(1, Math.round((y / 1000) * viewport.height)))
        : Math.min(viewport.height - 1, Math.max(0, Math.round(y))),
      rescaled: true,
    }
  }

  return {
    x: Math.min(viewport.width - 1, Math.max(0, Math.round(x))),
    y: Math.min(viewport.height - 1, Math.max(0, Math.round(y))),
    rescaled: false,
  }
}

/**
 * Resolves all `AtomicUiElement` targets implicated by an `AtomicUiAction`, unifying
 * explicit element references (`ref`, `fromRef`, `toRef`) and pointer coordinate
 * bounding-box hits (`click(x,y)`, `hover(x,y)`, `drag(fromX,fromY -> toX,toY)`).
 */
export function resolveActionTargets(
  action: AtomicUiAction,
  elements: readonly AtomicUiElement[],
  viewport?: { width: number, height: number },
): AtomicUiElement[] {
  const matched: AtomicUiElement[] = []
  const seenElements = new Set<AtomicUiElement>()
  const addElement = (el: AtomicUiElement | undefined) => {
    if (!el || seenElements.has(el))
      return
    seenElements.add(el)
    matched.push(el)
  }
  const pointHitsBox = (px: number, py: number, box?: AtomicElementBBox): boolean => Boolean(
    box
    && box.width > 0
    && box.height > 0
    && px >= box.x
    && px <= box.x + box.width
    && py >= box.y
    && py <= box.y + box.height,
  )
  const addByPoint = (x?: number, y?: number) => {
    if (x === undefined || y === undefined || !Number.isFinite(x) || !Number.isFinite(y))
      return
    for (const el of elements) {
      if (pointHitsBox(x, y, el.bbox) || el.guardBBoxes?.some(gb => pointHitsBox(x, y, gb)))
        addElement(el)
    }
  }
  const addByRef = (ref?: string, expandSynthesizedPointerCenter = false) => {
    if (!ref)
      return
    for (const item of elements) {
      if (item.ref === ref) {
        addElement(item)
        // `M10-2.1 P1-01`: Synthesized `ocr`/`detector` refs physically dispatch pointer actions to their bbox center;
        // expand hit-testing to `(cx, cy)` so any overlapping compact forbidden/destructive button is ALWAYS audited!
        if (
          expandSynthesizedPointerCenter
          && (item.source === 'ocr' || item.source === 'detector')
          && item.bbox
          && item.bbox.width > 0
          && item.bbox.height > 0
        ) {
          const cx = Math.round(item.bbox.x + item.bbox.width / 2)
          const cy = Math.round(item.bbox.y + item.bbox.height / 2)
          addByPoint(cx, cy)
        }
      }
    }
  }

  switch (action.op) {
    case 'click':
    case 'hover': {
      addByRef(action.ref, true)
      if (action.x !== undefined && action.y !== undefined) {
        const pt = resolvePointerViewportPoint({
          x: action.x,
          y: action.y,
          viewport,
        })
        addByPoint(pt.x, pt.y)
      }
      break
    }
    case 'scroll':
    case 'select':
    case 'type':
      addByRef(action.ref)
      break
    case 'drag': {
      addByRef(action.fromRef, true)
      addByRef(action.toRef, true)
      const pts: Array<{ x: number, y: number }> = []
      if (action.fromX !== undefined && action.fromY !== undefined && Number.isFinite(action.fromX) && Number.isFinite(action.fromY))
        pts.push({ x: action.fromX, y: action.fromY })
      if (action.toX !== undefined && action.toY !== undefined && Number.isFinite(action.toX) && Number.isFinite(action.toY))
        pts.push({ x: action.toX, y: action.toY })
      const forceNorm1000 = Boolean(
        viewport
        && viewport.width > 2
        && viewport.height > 2
        && pts.length > 0
        && pts.every(p => p.x >= 0 && p.x <= 1000 && p.y >= 0 && p.y <= 1000)
        && pts.some(p => p.x > viewport.width || p.y > viewport.height),
      )
      for (const p of pts) {
        const resolved = resolvePointerViewportPoint({
          x: p.x,
          y: p.y,
          viewport,
          forceBothNorm1000: forceNorm1000,
        })
        addByPoint(resolved.x, resolved.y)
      }
      break
    }
    case 'press_key':
    case 'wait':
      break
  }

  return matched
}

/**
 * Checks an atomic UI action and its referenced or coordinate-targeted elements against
 * forbidden text patterns before execution.
 */
export function actionMatchesForbiddenPattern(
  action: AtomicUiAction,
  elements: readonly AtomicUiElement[],
  forbiddenPatterns: readonly string[],
  viewport?: { width: number, height: number },
): string | undefined {
  if (forbiddenPatterns.length === 0)
    return undefined

  const candidateTexts: Array<string | undefined> = []
  for (const el of resolveActionTargets(action, elements, viewport)) {
    if (!isSynthesizedLongProseDialogueLine(el, viewport, forbiddenPatterns))
      candidateTexts.push(el.name)
    candidateTexts.push(el.description, el.value, el.regionHint)
  }

  const pushUnresolvedRef = (ref?: string) => {
    if (ref && !elements.some(item => item.ref === ref))
      candidateTexts.push(ref)
  }

  switch (action.op) {
    case 'click':
    case 'hover':
    case 'scroll':
      pushUnresolvedRef(action.ref)
      break
    case 'select':
      pushUnresolvedRef(action.ref)
      candidateTexts.push(action.value)
      break
    case 'type':
      pushUnresolvedRef(action.ref)
      candidateTexts.push(action.text)
      break
    case 'drag':
      pushUnresolvedRef(action.fromRef)
      pushUnresolvedRef(action.toRef)
      break
    case 'press_key':
      candidateTexts.push(action.key)
      break
    case 'wait':
      break
  }

  return findForbiddenPatternMatch(candidateTexts, forbiddenPatterns)
}

function summarizeElementSignature(el: AtomicUiElement): string {
  const nameKey = el.name.trim() || `${el.tag}@${Math.round(el.bbox.x)},${Math.round(el.bbox.y)}`
  return `${el.role}:${nameKey}:${el.inDialog ? 'd' : 'b'}`
}

function describeElement(el: AtomicUiElement): string {
  return `${el.ref}[${el.role}] ${el.name || el.tag}`
}

function summarizeElementState(el: AtomicUiElement): string {
  return [
    el.disabled ? '1' : '0',
    el.checked === undefined ? '' : (el.checked ? 'c1' : 'c0'),
    el.pressed === undefined ? '' : (el.pressed ? 'p1' : 'p0'),
    el.expanded === undefined ? '' : (el.expanded ? 'e1' : 'e0'),
    el.value ?? '',
  ].join('|')
}

/**
 * Computes a compact structural diff between consecutive observations so agents can
 * discover interactive UI transitions without domain-specific parsers.
 */
export function computeAtomicUiDiff(
  previous: AtomicSurfaceObservation | undefined,
  current: AtomicSurfaceObservation,
): AtomicUiDiff {
  if (!previous) {
    return {
      changed: true,
      addedElements: current.elements.slice(0, 16).map(describeElement),
      removedElements: [],
      changedElements: [],
      addedTextSnippets: current.visibleTextBlocks.slice(0, 6).map(b => b.text.slice(0, 120)),
      removedTextSnippets: [],
      screenshotChanged: Boolean(current.screenshotBase64),
    }
  }

  const prevBySig = new Map<string, AtomicUiElement>()
  for (const el of previous.elements) {
    const sig = summarizeElementSignature(el)
    if (!prevBySig.has(sig))
      prevBySig.set(sig, el)
  }

  const currBySig = new Map<string, AtomicUiElement>()
  for (const el of current.elements) {
    const sig = summarizeElementSignature(el)
    if (!currBySig.has(sig))
      currBySig.set(sig, el)
  }

  const addedElements: string[] = []
  const changedElements: string[] = []
  for (const [sig, el] of currBySig.entries()) {
    const oldEl = prevBySig.get(sig)
    if (!oldEl) {
      addedElements.push(describeElement(el))
    }
    else if (summarizeElementState(oldEl) !== summarizeElementState(el)) {
      changedElements.push(`${describeElement(el)} (${summarizeElementState(oldEl)} -> ${summarizeElementState(el)})`)
    }
  }

  const removedElements: string[] = []
  for (const [sig, el] of prevBySig.entries()) {
    if (!currBySig.has(sig))
      removedElements.push(describeElement(el))
  }

  const prevTexts = new Set(previous.visibleTextBlocks.map(b => b.text.trim()).filter(Boolean))
  const currTexts = new Set(current.visibleTextBlocks.map(b => b.text.trim()).filter(Boolean))

  const addedTextSnippets = [...currTexts].filter(t => !prevTexts.has(t)).slice(0, 6).map(t => t.slice(0, 140))
  const removedTextSnippets = [...prevTexts].filter(t => !currTexts.has(t)).slice(0, 6).map(t => t.slice(0, 140))

  const changed = previous.surfaceHash !== current.surfaceHash
    || addedElements.length > 0
    || removedElements.length > 0
    || changedElements.length > 0
    || addedTextSnippets.length > 0
    || previous.hasActiveDialog !== current.hasActiveDialog

  return {
    changed,
    addedElements: addedElements.slice(0, 16),
    removedElements: removedElements.slice(0, 16),
    changedElements: changedElements.slice(0, 12),
    addedTextSnippets,
    removedTextSnippets,
    screenshotChanged: previous.screenshotBase64 && current.screenshotBase64
      ? previous.screenshotBase64 !== current.screenshotBase64
      : undefined,
  }
}

/**
 * Offline benchmark evaluator: translates visible text blocks into benchmark
 * score/termination signals using profile regexes. Never used to enumerate actions.
 */
export function evaluateOfflineGameState(
  observation: AtomicSurfaceObservation,
  evaluator?: OfflineGameEvaluatorConfig,
): OfflineEvaluatedState {
  if (!evaluator)
    return { isTerminal: false }

  const joined = observation.visibleTextBlocks
    .map(block => `${block.region} ${block.text}`)
    .join('\n')

  const matchFirstNumber = (pattern?: string) => {
    if (!pattern)
      return undefined
    const match = new RegExp(pattern, 'u').exec(joined)
    if (!match)
      return undefined
    const raw = match[1] ?? match[0]
    const parsed = Number(raw)
    return Number.isFinite(parsed) ? parsed : undefined
  }

  let objectiveScore: number | undefined
  let opponentObjectiveScore: number | undefined
  let targetObjectiveScore: number | undefined

  if (evaluator.scorePatterns) {
    const mineMatch = evaluator.scorePatterns.mine
      ? new RegExp(evaluator.scorePatterns.mine, 'u').exec(joined)
      : null
    const oppMatch = evaluator.scorePatterns.opponent
      ? new RegExp(evaluator.scorePatterns.opponent, 'u').exec(joined)
      : null

    if (mineMatch && Number.isFinite(Number(mineMatch[1])))
      objectiveScore = Number(mineMatch[1])
    if (oppMatch && Number.isFinite(Number(oppMatch[1])))
      opponentObjectiveScore = Number(oppMatch[1])
    const targetFromMine = mineMatch && mineMatch[2] && Number.isFinite(Number(mineMatch[2]))
      ? Number(mineMatch[2])
      : undefined
    targetObjectiveScore = matchFirstNumber(evaluator.scorePatterns.target) ?? targetFromMine
  }

  let isTerminal = false
  let terminalOutcome: OfflineEvaluatedState['terminalOutcome']
  if (evaluator.terminalPatterns) {
    if (evaluator.terminalPatterns.win?.some(p => new RegExp(p, 'iu').test(joined))) {
      isTerminal = true
      terminalOutcome = 'win'
    }
    else if (evaluator.terminalPatterns.loss?.some(p => new RegExp(p, 'iu').test(joined))) {
      isTerminal = true
      terminalOutcome = 'loss'
    }
    else if (evaluator.terminalPatterns.draw?.some(p => new RegExp(p, 'iu').test(joined))) {
      isTerminal = true
      terminalOutcome = 'draw'
    }
  }

  return {
    objectiveScore,
    opponentObjectiveScore,
    targetObjectiveScore,
    isTerminal,
    terminalOutcome,
  }
}

export function computeGenericTextDigest(input: string): string {
  let hash = 2166136261
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return `rev-${(hash >>> 0).toString(16).padStart(8, '0')}`
}
