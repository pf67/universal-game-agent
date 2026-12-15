import type { AtomicElementBBox, AtomicUiElement } from '../../contracts/surface'
import type { PerceptionProvider } from '../pipeline'

import { driverSupportsPointerInput } from '../../contracts/observation-v2'
import { assignCollisionFreeSpatialEntityIds, computeStableEntityId } from '../scene-key'

function computeElementBBoxIoU(a: AtomicElementBBox, b: AtomicElementBBox): number {
  if (a.width <= 0 || a.height <= 0 || b.width <= 0 || b.height <= 0)
    return 0
  const ix1 = Math.max(a.x, b.x)
  const iy1 = Math.max(a.y, b.y)
  const ix2 = Math.min(a.x + a.width, b.x + b.width)
  const iy2 = Math.min(a.y + a.height, b.y + b.height)
  const iw = ix2 - ix1
  const ih = iy2 - iy1
  if (iw <= 0 || ih <= 0)
    return 0
  const inter = iw * ih
  const union = a.width * a.height + b.width * b.height - inter
  return union > 0 ? inter / union : 0
}

/**
 * Merges semantic/consequence description strings by splitting on `|` and `;`
 * and deduplicating strictly on exact normalized segment equality (`seenLower.has(lower)`),
 * NEVER substring `.includes(...)` (`M12-2.3 P0-N03`: prevents plural `"purchases"` from
 * swallowing whole-word `"purchase"`).
 */
export function mergePipeSeparatedDescriptions(
  base: string | undefined,
  extra: string | undefined,
): string | undefined {
  const segments: string[] = []
  const seenLower = new Set<string>()
  for (const raw of [base, extra]) {
    if (!raw)
      continue
    for (const part of raw.split(/[;|]/)) {
      const trimmed = part.trim()
      if (!trimmed)
        continue
      const lower = trimmed.toLowerCase()
      if (!seenLower.has(lower)) {
        seenLower.add(lower)
        segments.push(trimmed)
      }
    }
  }
  return segments.length > 0 ? segments.join(' | ') : undefined
}

function seedUsedEntityIds(elements: readonly AtomicUiElement[]): Set<string> {
  const used = new Set<string>()
  for (let i = 0; i < elements.length; i++) {
    const el = elements[i]!
    used.add(el.entityId ?? computeStableEntityId(el, i))
  }
  return used
}

/**
 * Universal Pointer Element-Synthesis Provider (`M3-1`, Guardrail 3 + `M9-1.1` detector coexistence):
 * - STRICTLY gated on `driverSupportsPointerInput(capabilities, surfaceMode)`:
 *   NEVER runs on gamepad-only drivers (`emulator-vbam`), preventing synthetic `e\d+`
 *   refs from ever inducing invalid `click` actions on GBA.
 * - `P2-8`: Skips synthesis whenever native DOM elements OR pre-existing `source: 'ocr'` elements
 *   are already present (preserving any pre-existing `ocr` element attributes such as `disabled`).
 * - On pointer-capable Canvas / AVG / Desktop Win32 surfaces without native DOM buttons,
 *   converts spatially grounded OCR blocks into clickable `AtomicUiElement` (`source: 'ocr'`)
 *   while deduplicating & capping (`<= 6`) non-overlapping textless icon detections (`source: 'detector'`, `d1..dK`)
 *   appended at the end of `observation.elements`.
 */
export const elementSynthesisProvider: PerceptionProvider = {
  providerId: 'element-synthesis',
  produces: ['elements'],
  when: (ctx) => {
    if (!driverSupportsPointerInput(ctx.capabilities, ctx.observation.surfaceMode))
      return false
    const nonCanvasNonDetectorElements = ctx.observation.elements.filter(
      el => el.tag !== 'canvas' && el.source !== 'detector',
    )
    if (nonCanvasNonDetectorElements.length > 0)
      return false
    return Boolean(ctx.observation.layerV2?.ocrBlocks && ctx.observation.layerV2.ocrBlocks.length > 0)
  },
  run: async (ctx) => {
    const { viewport } = ctx.observation
    const ocrBlocks = ctx.observation.layerV2?.ocrBlocks ?? []
    const baseElements = ctx.observation.elements.filter(el => el.source !== 'detector')
    const priorDetectorElements = ctx.observation.elements.filter(el => el.source === 'detector')
    const safetyAuditOnlyElements = ctx.observation.safetyAuditElements ?? []
    const synthesized: AtomicUiElement[] = []
    let refCounter = baseElements.length + 1

    for (const block of ocrBlocks) {
      if (!block.bbox)
        continue
      const [nx1, ny1, nx2, ny2] = block.bbox
      const x = Math.max(0, Math.round(Math.min(nx1, nx2) * viewport.width))
      const y = Math.max(0, Math.round(Math.min(ny1, ny2) * viewport.height))
      const width = Math.max(8, Math.round(Math.abs(nx2 - nx1) * viewport.width))
      const height = Math.max(8, Math.round(Math.abs(ny2 - ny1) * viewport.height))
      const text = block.text.trim()
      if (!text || text.length > 72)
        continue

      const ref = `e${refCounter++}`
      const candidate: AtomicUiElement = {
        ref,
        source: 'ocr',
        role: 'button',
        tag: 'canvas-ocr',
        name: text,
        disabled: false,
        bbox: { x, y, width, height },
        zone: block.zone === 'top_hud' ? 'hud' : 'choices',
      }
      synthesized.push(candidate)
    }
    const usedEntityIds = seedUsedEntityIds(baseElements)
    assignCollisionFreeSpatialEntityIds(synthesized, { usedEntityIds })

    // `M12-2.5 P0-01`: Propagate Stage-1 verified `safetyAuditElements` (e.g. DINO `purchase` when Stage-2 SAM3 failed/rejected)
    // onto overlapping synthesized OCR elements without ever exposing unrefined `safetyAuditElements` as standalone clickable `ov*` targets!
    for (const auditEl of safetyAuditOnlyElements) {
      const cx = auditEl.bbox.x + auditEl.bbox.width / 2
      const cy = auditEl.bbox.y + auditEl.bbox.height / 2
      for (const ocrEl of synthesized) {
        const overlaps = computeElementBBoxIoU(auditEl.bbox, ocrEl.bbox) >= 0.15
          || (
            cx >= ocrEl.bbox.x - 2
            && cx <= ocrEl.bbox.x + ocrEl.bbox.width + 2
            && cy >= ocrEl.bbox.y - 2
            && cy <= ocrEl.bbox.y + ocrEl.bbox.height + 2
          )
        if (!overlaps)
          continue
        const extraDesc = auditEl.description?.trim()
          || (auditEl.tag === 'open-vocab' && auditEl.name.trim() ? `open-vocab:${auditEl.name.trim()}` : undefined)
        if (extraDesc)
          ocrEl.description = mergePipeSeparatedDescriptions(ocrEl.description, extraDesc)
        const nextGuards = ocrEl.guardBBoxes ? [...ocrEl.guardBBoxes] : []
        nextGuards.push({ ...auditEl.bbox })
        if (auditEl.guardBBoxes) {
          for (const gb of auditEl.guardBBoxes)
            nextGuards.push({ ...gb })
        }
        ocrEl.guardBBoxes = nextGuards
      }
    }

    let detIdx = 0
    let ovIdx = 0
    const nonOverlappingDetectors = priorDetectorElements
      .filter((det) => {
        const cx = det.bbox.x + det.bbox.width / 2
        const cy = det.bbox.y + det.bbox.height / 2
        let overlappedAny = false
        for (const ocrEl of synthesized) {
          const overlaps = computeElementBBoxIoU(det.bbox, ocrEl.bbox) >= 0.15
            || (
              cx >= ocrEl.bbox.x - 2
              && cx <= ocrEl.bbox.x + ocrEl.bbox.width + 2
              && cy >= ocrEl.bbox.y - 2
              && cy <= ocrEl.bbox.y + ocrEl.bbox.height + 2
            )
          if (!overlaps)
            continue
          overlappedAny = true
          // `P0-01` + `P0-02` + `M12-2.3 P0-N03`: Unconditionally propagate semantic/forbidden/risk descriptions
          // via exact pipe-segment deduplication (never substring `.includes(...)`) AND original guard bboxes!
          const extraDesc = det.description?.trim()
            || (det.tag === 'open-vocab' && det.name.trim() ? `open-vocab:${det.name.trim()}` : undefined)
          if (extraDesc)
            ocrEl.description = mergePipeSeparatedDescriptions(ocrEl.description, extraDesc)
          const nextGuards = ocrEl.guardBBoxes ? [...ocrEl.guardBBoxes] : []
          nextGuards.push({ ...det.bbox })
          if (det.guardBBoxes) {
            for (const gb of det.guardBBoxes)
              nextGuards.push({ ...gb })
          }
          ocrEl.guardBBoxes = nextGuards
        }
        return !overlappedAny
      })
    const filteredDetectors = nonOverlappingDetectors
      .slice(0, 14)
      .map((det): AtomicUiElement => ({
        ...det,
        ref: det.tag === 'open-vocab' ? `ov${++ovIdx}` : `d${++detIdx}`,
      }))
    const overflowDetectors = nonOverlappingDetectors.slice(14)
    assignCollisionFreeSpatialEntityIds(filteredDetectors, {
      globalOffset: synthesized.length,
      usedEntityIds,
    })

    if (synthesized.length === 0 && filteredDetectors.length === priorDetectorElements.length && safetyAuditOnlyElements.length === 0)
      return {}

    const nextSafetyAuditElements = [...safetyAuditOnlyElements, ...overflowDetectors]
    return {
      patch: {
        elements: [...baseElements, ...synthesized, ...filteredDetectors],
        ...(nextSafetyAuditElements.length > 0 ? { safetyAuditElements: nextSafetyAuditElements } : {}),
      },
    }
  },
}
