import type { AtomicSurfaceObservation, AtomicUiElement } from '../contracts/surface'

import { computeGenericTextDigest } from '../contracts/surface'
import { computeDomSceneScopeKey } from '../diagnostics/progress-diagnostics'

function normalizeEntityToken(raw: string | undefined): string {
  return (raw ?? '')
    .replace(/\b\d+\s*:\s*\d+\b/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .toLowerCase()
}

/**
 * Canonical normalized group key shared identically by duplicate clustering and
 * `computeStableEntityId` (`P2-7`), ensuring clock/timer stripping (`01:00` vs `02:00`)
 * and anonymous spatial buckets (`anon@gridX,gridY`) never diverge between grouping and hashing.
 */
export function computeCanonicalEntityGroupKey(
  el: Pick<AtomicUiElement, 'role' | 'tag' | 'name' | 'landmark' | 'inDialog' | 'inNavigation' | 'bbox'>,
): string {
  const role = el.role.trim().toLowerCase()
  const tag = el.tag.trim().toLowerCase()
  const name = normalizeEntityToken(el.name)
  const gridX = Math.round((el.bbox.x + el.bbox.width / 2) / 120)
  const gridY = Math.round((el.bbox.y + el.bbox.height / 2) / 120)
  const scope = el.inDialog ? 'dlg' : (el.inNavigation ? 'nav' : (el.landmark ?? 'body'))
  return [
    role,
    tag,
    name || `anon@${gridX},${gridY}`,
    scope,
  ].join('|')
}

/**
 * Computes a cross-step stable `entityId` for a `UiEntity` / `AtomicUiElement`
 * combining normalized role, tag, primary label, structural zone/landmark, and
 * coarse spatial bucket (120px grid) so identical controls keep the same identity
 * even when ephemeral `e\d+` indices shift across DOM re-renders.
 */
export function computeStableEntityId(
  el: Pick<AtomicUiElement, 'role' | 'tag' | 'name' | 'landmark' | 'inDialog' | 'inNavigation' | 'bbox' | 'description'>,
  duplicateOrdinal = 0,
): string {
  const instanceMatch = /#i\d+/i.exec(el.description ?? '')
  const rawKey = `${computeCanonicalEntityGroupKey(el)}|${instanceMatch ? instanceMatch[0].toLowerCase() : `ord${duplicateOrdinal}`}`
  return `ent-${computeGenericTextDigest(rawKey).slice(4)}`
}

/**
 * Assigns mathematically collision-free `entityId`s in deterministic spatial (`y` asc, `x` asc)
 * order using the exact `computeCanonicalEntityGroupKey` equivalence relation (`P2-7`), plus a
 * post-hash `usedEntityIds` bijection check across the entire frame.
 */
export function assignCollisionFreeSpatialEntityIds(
  elements: AtomicUiElement[],
  options: {
    globalOffset?: number
    usedEntityIds?: Set<string>
  } = {},
): void {
  const globalOffset = options.globalOffset ?? 0
  const used = options.usedEntityIds ?? new Set<string>()
  const spatialOrder = elements
    .map((el, index) => ({ el, index }))
    .sort((a, b) => (a.el.bbox.y - b.el.bbox.y) || (a.el.bbox.x - b.el.bbox.x) || (a.index - b.index))

  const totals = new Map<string, number>()
  const sigKeys = spatialOrder.map(({ el }) => {
    const sigKey = computeCanonicalEntityGroupKey(el)
    totals.set(sigKey, (totals.get(sigKey) ?? 0) + 1)
    return sigKey
  })

  const counts = new Map<string, number>()
  let nextUniqueMarker = globalOffset + spatialOrder.length + 1
  for (let sIdx = 0; sIdx < spatialOrder.length; sIdx++) {
    const { el } = spatialOrder[sIdx]!
    const sigKey = sigKeys[sIdx]!
    const ord = counts.get(sigKey) ?? 0
    counts.set(sigKey, ord + 1)
    if (el.description)
      el.description = el.description.replace(/#i(\d+)/gi, '#idx$1')
    if ((totals.get(sigKey) ?? 0) > 1) {
      const globalTag = `#i${globalOffset + sIdx + 1}`
      el.description = el.description ? `${el.description} ${globalTag}` : globalTag
    }
    let entityId = computeStableEntityId(el, ord)
    while (used.has(entityId)) {
      const fallbackTag = `#i${nextUniqueMarker++}`
      el.description = el.description
        ? `${el.description.replace(/#i\d+/gi, '').trim()} ${fallbackTag}`.trim()
        : fallbackTag
      entityId = computeStableEntityId(el, ord)
    }
    used.add(entityId)
    el.entityId = entityId
  }
}

/**
 * Assigns a universal structural `zone` to an interactive element without any
 * game-specific vocabulary, enabling balanced per-zone prompt budgeting.
 */
export function classifyElementZone(
  el: Pick<AtomicUiElement, 'role' | 'tag' | 'inDialog' | 'inNavigation' | 'landmark' | 'regionHint' | 'bbox'>,
  viewport: { width: number, height: number },
): string {
  if (el.inDialog || el.landmark === 'dialog')
    return 'dialog'
  if (el.inNavigation || el.landmark === 'header' || el.landmark === 'nav' || el.landmark === 'banner' || el.landmark === 'contentinfo')
    return 'nav'
  if (el.role === 'textbox' || el.tag === 'input' || el.tag === 'textarea' || el.role === 'combobox' || el.tag === 'select') {
    if (el.role !== 'switch' && el.role !== 'checkbox' && el.role !== 'radio')
      return 'input'
  }
  if (el.regionHint && el.regionHint.trim().length > 0) {
    // Group controls sharing an explicit accessible section/panel label when it differs from their own button name
    const hint = el.regionHint.trim().slice(0, 28)
    if (el.landmark === 'aside' || el.landmark === 'complementary')
      return `aside:${hint}`
  }
  if (el.landmark === 'aside' || el.landmark === 'complementary')
    return 'action_panel'

  const centerY = el.bbox.y + el.bbox.height / 2
  const centerX = el.bbox.x + el.bbox.width / 2
  if (viewport.width > 0 && centerX > viewport.width * 0.72)
    return 'side_panel'
  if (viewport.height > 0 && centerY > viewport.height * 0.76)
    return 'bottom_bar'
  return 'main_board'
}

/**
 * Computes a cross-genre `sceneKey` unifying 2D RPG rooms (`place-xxx`),
 * DOM screens/phases (`domscope-*`), Canvas AVG choice points (`avg-choice-*`),
 * and Parser Interactive Fiction rooms (`if-room:*`) onto one `StateGraph` space.
 */
export function computeUnifiedSceneKey(params: {
  observation: AtomicSurfaceObservation
  placeId?: string
}): string {
  const { observation, placeId } = params
  if (observation.surfaceMode === 'pixel')
    return placeId ?? (observation.frameMetrics?.perceptualHash ? `px-${observation.frameMetrics.perceptualHash}` : observation.surfaceHash)

  const enabledNonNav = observation.elements.filter(el => !el.disabled && !el.inNavigation)
  const textInputs = enabledNonNav.filter(
    el => el.role === 'textbox' || (el.tag === 'input' && el.role !== 'switch' && el.role !== 'checkbox') || el.tag === 'textarea',
  )
  const nonInputButtons = enabledNonNav.filter(el => !textInputs.includes(el))

  // Parser Interactive Fiction surface: single text command box + narrative log, 0 action buttons
  if (textInputs.length >= 1 && nonInputButtons.length === 0 && observation.visibleTextBlocks.length > 0) {
    const headingBlock = observation.visibleTextBlocks.find(
      b => ['h1', 'h2', 'h3', 'room', 'location', 'header', 'banner', 'status'].includes(b.region.toLowerCase()) && b.text.trim().length > 0,
    ) ?? observation.visibleTextBlocks[0]!
    const firstLine = headingBlock.text.split(/\r?\n|[|·—]/)[0]?.trim().slice(0, 40) || 'room'
    return `if-room:${computeGenericTextDigest(firstLine).slice(4)}`
  }

  // Pure Canvas / OCR-synthesized choice surface (e.g., Canvas Visual Novel)
  const ocrChoices = enabledNonNav.filter(el => el.source === 'ocr')
  if (observation.hasCanvas && ocrChoices.length > 0 && ocrChoices.length === enabledNonNav.length) {
    const choiceSig = ocrChoices.map(c => c.name.trim().toLowerCase()).sort().join('|')
    return `canvas-choice:${computeGenericTextDigest(choiceSig).slice(4)}`
  }

  return computeDomSceneScopeKey(observation)
}
