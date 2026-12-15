import type { AtomicElementBBox, AtomicUiElement } from '@proj-airi/game-agent-core'

import { Buffer } from 'node:buffer'

import { assignCollisionFreeSpatialEntityIds } from '@proj-airi/game-agent-core'

import { loadWorkspaceSharp } from './image-utils'

export interface DetectHighSalienceTextlessIconsParams {
  pngBuffer?: Buffer
  rgbRaw?: Uint8Array
  viewport: { width: number, height: number }
  existingOcrElements?: readonly AtomicUiElement[]
  maxCandidates?: number
  enableGridSlots?: boolean
  externalDetectorUrl?: string
  externalDetectorTimeoutMs?: number
}

interface RawVisualIconDetection {
  cx: number
  cy: number
  radius: number
  score: number
  kind: 'close_cross' | 'corner_badge' | 'grid_slot'
  cornerZone?: 'top-left' | 'top-right' | 'bottom-left' | 'bottom-right'
  gridSlotOrdinal?: number
  externalLabels?: string[]
  bbox: AtomicElementBBox
}

const MAX_DETECTOR_SCAN_LONG_EDGE = 1600
const MAX_PRE_NMS_CANDIDATES = 256
const MAX_EXTERNAL_RESPONSE_BYTES = 256 * 1024
const MAX_EXTERNAL_DETECTIONS = 64

const DIAG_DIRS = [
  [1, 1],
  [1, -1],
  [-1, 1],
  [-1, -1],
] as const

const UNIT_8_DIRS = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
  [0.70710678, 0.70710678],
  [0.70710678, -0.70710678],
  [-0.70710678, 0.70710678],
  [-0.70710678, -0.70710678],
] as const

const RING_16_DIRS: ReadonlyArray<readonly [number, number]> = Array.from(
  { length: 16 },
  (_, k) => [Math.cos((k * Math.PI) / 8), Math.sin((k * Math.PI) / 8)] as const,
)

const MOAT_12_DIRS: ReadonlyArray<readonly [number, number]> = Array.from(
  { length: 12 },
  (_, k) => [Math.cos((k * Math.PI) / 6), Math.sin((k * Math.PI) / 6)] as const,
)

export function computeRectIoUScalar(
  ax: number,
  ay: number,
  aw: number,
  ah: number,
  bx: number,
  by: number,
  bw: number,
  bh: number,
): number {
  if (aw <= 0 || ah <= 0 || bw <= 0 || bh <= 0)
    return 0
  const ix1 = Math.max(ax, bx)
  const iy1 = Math.max(ay, by)
  const ix2 = Math.min(ax + aw, bx + bw)
  const iy2 = Math.min(ay + ah, by + bh)
  const iw = ix2 - ix1
  const ih = iy2 - iy1
  if (iw <= 0 || ih <= 0)
    return 0
  const inter = iw * ih
  const union = aw * ah + bw * bh - inter
  return union > 0 ? inter / union : 0
}

export function computeBBoxIoU(a: AtomicElementBBox, b: AtomicElementBBox): number {
  return computeRectIoUScalar(a.x, a.y, a.width, a.height, b.x, b.y, b.width, b.height)
}

function doesRectConflictWithExistingElementsScalar(
  x: number,
  y: number,
  w: number,
  h: number,
  cx: number,
  cy: number,
  existingElements: readonly AtomicUiElement[],
): boolean {
  for (let i = 0; i < existingElements.length; i++) {
    const el = existingElements[i]!
    if (el.tag === 'canvas')
      continue
    const eb = el.bbox
    if (!eb || eb.width <= 0 || eb.height <= 0)
      continue
    if (computeRectIoUScalar(x, y, w, h, eb.x, eb.y, eb.width, eb.height) >= 0.15)
      return true
    if (
      cx >= eb.x - 2
      && cx <= eb.x + eb.width + 2
      && cy >= eb.y - 2
      && cy <= eb.y + eb.height + 2
    ) {
      return true
    }
  }
  return false
}

function doesCandidateConflictWithExistingElements(
  bbox: AtomicElementBBox,
  cx: number,
  cy: number,
  existingElements: readonly AtomicUiElement[],
): boolean {
  return doesRectConflictWithExistingElementsScalar(bbox.x, bbox.y, bbox.width, bbox.height, cx, cy, existingElements)
}

function classifyScreenCornerZone(
  cx: number,
  cy: number,
  width: number,
  height: number,
): 'top-left' | 'top-right' | 'bottom-left' | 'bottom-right' | undefined {
  const isLeft = cx <= width * 0.14
  const isRight = cx >= width * 0.86
  const isTop = cy <= height * 0.18
  const isBottom = cy >= height * 0.82
  if (isTop && isLeft)
    return 'top-left'
  if (isTop && isRight)
    return 'top-right'
  if (isBottom && isLeft)
    return 'bottom-left'
  if (isBottom && isRight)
    return 'bottom-right'
  return undefined
}

function formatIconControlLabel(det: RawVisualIconDetection): string {
  let baseName: string
  if (det.kind === 'grid_slot') {
    baseName = `grid item slot #${det.gridSlotOrdinal ?? 1}`
  }
  else if (det.kind === 'close_cross') {
    switch (det.cornerZone) {
      case 'top-right':
        baseName = 'top-right close/dismiss icon'
        break
      case 'top-left':
        baseName = 'top-left close/dismiss icon'
        break
      case 'bottom-right':
        baseName = 'bottom-right close/dismiss icon'
        break
      case 'bottom-left':
        baseName = 'bottom-left close/dismiss icon'
        break
      default:
        baseName = 'panel-corner close/dismiss icon'
        break
    }
  }
  else {
    switch (det.cornerZone) {
      case 'top-left':
        baseName = 'top-left icon control'
        break
      case 'top-right':
        baseName = 'top-right icon control'
        break
      case 'bottom-left':
        baseName = 'bottom-left nav icon'
        break
      case 'bottom-right':
        baseName = 'bottom-right nav icon'
        break
      default:
        baseName = 'center-panel icon control'
        break
    }
  }

  const semanticExts = (det.externalLabels ?? [])
    .map(s => s.trim())
    .filter(ext => Boolean(ext) && !/^(?:(?:icon|nav|close|dismiss|back)\s*)?(?:button|icon|control)?$/i.test(ext))
  if (semanticExts.length > 0)
    return `${baseName} (${semanticExts.join(' | ')})`
  return baseName
}

function clampIconBBox(
  cx: number,
  cy: number,
  radius: number,
  viewWidth: number,
  viewHeight: number,
): AtomicElementBBox {
  const x1 = Math.max(0, Math.min(viewWidth, Math.round(cx - radius)))
  const y1 = Math.max(0, Math.min(viewHeight, Math.round(cy - radius)))
  const x2 = Math.max(0, Math.min(viewWidth, Math.round(cx + radius)))
  const y2 = Math.max(0, Math.min(viewHeight, Math.round(cy + radius)))
  return {
    x: x1,
    y: y1,
    width: Math.max(0, x2 - x1),
    height: Math.max(0, y2 - y1),
  }
}

/**
 * Strictly transitive global weak order (`P2-10`):
 * `score` desc -> `close_cross` before `corner_badge` before `grid_slot` -> `cy` asc -> `cx` asc -> `radius` asc.
 */
function compareDetectionsDeterministic(a: RawVisualIconDetection, b: RawVisualIconDetection): number {
  if (b.score !== a.score)
    return b.score - a.score
  const kindRankA = a.kind === 'close_cross' ? 0 : (a.kind === 'corner_badge' ? 1 : 2)
  const kindRankB = b.kind === 'close_cross' ? 0 : (b.kind === 'corner_badge' ? 1 : 2)
  if (kindRankA !== kindRankB)
    return kindRankA - kindRankB
  if (a.cy !== b.cy)
    return a.cy - b.cy
  if (a.cx !== b.cx)
    return a.cx - b.cx
  return a.radius - b.radius
}

function mergeExternalLabelsInto(target: RawVisualIconDetection, source: RawVisualIconDetection): void {
  if (!source.externalLabels || source.externalLabels.length === 0)
    return
  const merged = target.externalLabels ? [...target.externalLabels] : []
  for (const lbl of source.externalLabels) {
    if (lbl && !merged.includes(lbl))
      merged.push(lbl)
  }
  target.externalLabels = merged
}

function runDeterministicIconNms(candidates: readonly RawVisualIconDetection[]): RawVisualIconDetection[] {
  const sorted = candidates
    .map(c => ({
      ...c,
      ...(c.externalLabels ? { externalLabels: [...c.externalLabels] } : {}),
    }))
    .sort(compareDetectionsDeterministic)
    .slice(0, MAX_PRE_NMS_CANDIDATES)
  const kept: RawVisualIconDetection[] = []

  for (const det of sorted) {
    const overlappingCornerBadgeIndices: number[] = []
    const overlappingBlockingIndices: number[] = []

    for (let i = 0; i < kept.length; i++) {
      const k = kept[i]!
      const overlaps = Math.hypot(k.cx - det.cx, k.cy - det.cy) <= Math.max(k.radius, det.radius) * 1.5
        || computeBBoxIoU(k.bbox, det.bbox) >= 0.25
      if (!overlaps)
        continue
      if (det.kind === 'close_cross' && k.kind === 'corner_badge')
        overlappingCornerBadgeIndices.push(i)
      else
        overlappingBlockingIndices.push(i)
    }

    if (overlappingBlockingIndices.length > 0) {
      // `P1-3`: Propagate suppressed candidate's external risk labels onto every overlapping survivor!
      for (const idx of overlappingBlockingIndices)
        mergeExternalLabelsInto(kept[idx]!, det)
      for (const idx of overlappingCornerBadgeIndices)
        mergeExternalLabelsInto(kept[idx]!, det)
      continue
    }

    if (overlappingCornerBadgeIndices.length > 0) {
      // `P1-3`: Upgrade `corner_badge` to `close_cross` while inheriting all overlapped `externalLabels`!
      for (const idx of overlappingCornerBadgeIndices)
        mergeExternalLabelsInto(det, kept[idx]!)
      const primaryIdx = overlappingCornerBadgeIndices[0]!
      kept[primaryIdx] = det
      for (let r = overlappingCornerBadgeIndices.length - 1; r >= 1; r--)
        kept.splice(overlappingCornerBadgeIndices[r]!, 1)
    }
    else {
      kept.push(det)
    }
  }

  return kept.sort(compareDetectionsDeterministic)
}

function measureSubpixelMirrorSymmetry(
  luminance: Float32Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  halfRadius: number,
): { bestCx: number, bestCy: number, minAxisCorr: number, maxAxisCorr: number } {
  let bestCx = cx
  let bestCy = cy
  let bestMinAxis = -1
  let bestMaxAxis = -1

  for (let oy = -1; oy <= 1; oy++) {
    const y0 = cy + oy
    if (y0 - halfRadius < 0 || y0 + halfRadius >= height)
      continue
    for (let ox = -1; ox <= 1; ox++) {
      const x0 = cx + ox
      if (x0 - halfRadius < 0 || x0 + halfRadius >= width)
        continue
      let mean = 0
      let count = 0
      for (let dy = -halfRadius; dy <= halfRadius; dy++) {
        const rowOff = (y0 + dy) * width + x0
        for (let dx = -halfRadius; dx <= halfRadius; dx++) {
          mean += luminance[rowOff + dx]!
          count += 1
        }
      }
      mean /= Math.max(1, count)

      let varSum = 0
      let covH = 0
      let covV = 0
      for (let dy = -halfRadius; dy <= halfRadius; dy++) {
        const rowPos = (y0 + dy) * width + x0
        const rowNeg = (y0 - dy) * width + x0
        for (let dx = -halfRadius; dx <= halfRadius; dx++) {
          const v0 = luminance[rowPos + dx]! - mean
          const vh = luminance[rowPos - dx]! - mean
          const vv = luminance[rowNeg + dx]! - mean
          varSum += v0 * v0
          covH += v0 * vh
          covV += v0 * vv
        }
      }
      if (varSum < 1)
        continue
      const rH = covH / varSum
      const rV = covV / varSum
      const minAxis = Math.min(rH, rV)
      const maxAxis = Math.max(rH, rV)
      if (minAxis > bestMinAxis || (minAxis === bestMinAxis && maxAxis > bestMaxAxis)) {
        bestMinAxis = minAxis
        bestMaxAxis = maxAxis
        bestCx = x0
        bestCy = y0
      }
    }
  }

  return {
    bestCx,
    bestCy,
    minAxisCorr: bestMinAxis,
    maxAxisCorr: bestMaxAxis,
  }
}

function scanLocalVisualIconsFromRgb(
  rgb: Uint8Array,
  width: number,
  height: number,
  existingElementsInScanSpace: readonly AtomicUiElement[],
  enableGridSlots = false,
): RawVisualIconDetection[] {
  const pixelCount = width * height
  if (width < 48 || height < 48 || rgb.length < pixelCount * 3)
    return []

  const L = new Float32Array(pixelCount)
  for (let i = 0, p = 0; i < pixelCount; i++, p += 3)
    L[i] = 0.299 * rgb[p]! + 0.587 * rgb[p + 1]! + 0.114 * rgb[p + 2]!

  const stride = width + 1
  const sum = new Float64Array((width + 1) * (height + 1))
  const sum2 = new Float64Array((width + 1) * (height + 1))
  for (let y = 1; y <= height; y++) {
    let rowS = 0
    let rowS2 = 0
    const srcRow = (y - 1) * width
    const dstRow = y * stride
    const prevRow = (y - 1) * stride
    for (let x = 1; x <= width; x++) {
      const v = L[srcRow + (x - 1)]!
      rowS += v
      rowS2 += v * v
      sum[dstRow + x] = sum[prevRow + x]! + rowS
      sum2[dstRow + x] = sum2[prevRow + x]! + rowS2
    }
  }

  // Pre-allocated scalar scratch buffer (`[0]=mean, [1]=std, [2]=dHits, [3]=bHits, [4]=dAvg, [5]=bAvg`)
  // eliminating 100% of inner-loop `{ ... }` heap allocations across Family A and Family C (`M12-2.1`).
  const statsScratch = new Float64Array(6)
  const fillRectStats = (x1: number, y1: number, x2: number, y2: number): void => {
    const ax1 = Math.max(0, x1)
    const ay1 = Math.max(0, y1)
    const ax2 = Math.min(width - 1, x2)
    const ay2 = Math.min(height - 1, y2)
    if (ax2 < ax1 || ay2 < ay1) {
      statsScratch[0] = 0
      statsScratch[1] = 0
      return
    }
    const n = (ax2 - ax1 + 1) * (ay2 - ay1 + 1)
    const s = sum[(ay2 + 1) * stride + (ax2 + 1)]!
      - sum[ay1 * stride + (ax2 + 1)]!
      - sum[(ay2 + 1) * stride + ax1]!
      + sum[ay1 * stride + ax1]!
    const s2 = sum2[(ay2 + 1) * stride + (ax2 + 1)]!
      - sum2[ay1 * stride + (ax2 + 1)]!
      - sum2[(ay2 + 1) * stride + ax1]!
      + sum2[ay1 * stride + ax1]!
    const mean = s / n
    const variance = Math.max(0, s2 / n - mean * mean)
    statsScratch[0] = mean
    statsScratch[1] = Math.sqrt(variance)
  }

  const scale = Math.max(0.6, Math.min(2.2, Math.min(width, height) / 720))
  const rawDetections: RawVisualIconDetection[] = []

  // Family A: Polarity-invariant symmetric cross (`×` / stencil `><`) close/dismiss icon detector
  const crossRadii = [...new Set([11, 14, 16, 18, 20, 22, 25].map(r => Math.max(9, Math.min(44, Math.round(r * scale)))))]
  for (const R of crossRadii) {
    const rg = Math.max(5, Math.round(R * 0.56))
    const cardStart = Math.max(3, Math.round(R * 0.34))
    const cardEnd = Math.max(cardStart + 1, rg)
    const armStart = Math.max(2, Math.round(R * 0.16))
    const armEnd = Math.max(armStart + 2, Math.floor(R * 0.50))
    const stepsC = cardEnd - cardStart + 1
    const rDisc = Math.max(rg, R - 3)
    const rDisc2 = rDisc * rDisc
    const tDiagMoat = Math.max(armEnd + 1, Math.floor((R - 2.2) * 0.70710678))

    for (let cy = R + 2; cy < height - R - 2; cy += 2) {
      for (let cx = R + 2; cx < width - R - 2; cx += 2) {
        fillRectStats(cx - rg, cy - rg, cx + rg, cy + rg)
        if (statsScratch[1]! < 34)
          continue

        let c0 = 0
        let c1 = 0
        let c2 = 0
        let c3 = 0
        for (let t = cardStart; t <= cardEnd; t++) {
          c0 += L[(cy - t) * width + cx]!
          c1 += L[(cy + t) * width + cx]!
          c2 += L[cy * width + (cx - t)]!
          c3 += L[cy * width + (cx + t)]!
        }
        c0 /= stepsC
        c1 /= stepsC
        c2 /= stepsC
        c3 /= stepsC
        const bgMean = (c0 + c1 + c2 + c3) * 0.25
        const maxCardSpread = Math.max(
          Math.abs(c0 - bgMean),
          Math.abs(c1 - bgMean),
          Math.abs(c2 - bgMean),
          Math.abs(c3 - bgMean),
        )
        if (maxCardSpread > 22)
          continue

        const tm = Math.round((armStart + armEnd) * 0.5)
        const probeMean = 0.25 * (
          L[(cy + tm) * width + (cx + tm)]!
          + L[(cy - tm) * width + (cx + tm)]!
          + L[(cy + tm) * width + (cx - tm)]!
          + L[(cy - tm) * width + (cx - tm)]!
        )
        if (Math.abs(probeMean - bgMean) < 38)
          continue
        const pol = probeMean > bgMean ? 1 : -1

        let moatOk = 0
        for (const [dx, dy] of DIAG_DIRS) {
          const mv = L[(cy + dy * tDiagMoat) * width + (cx + dx * tDiagMoat)]!
          if (Math.abs(mv - bgMean) <= 26)
            moatOk += 1
        }
        if (moatOk < 4)
          continue

        let minArm = Number.POSITIVE_INFINITY
        let maxArm = Number.NEGATIVE_INFINITY
        let badArm = false
        const armCnt = armEnd - armStart + 1
        const minHitPixels = Math.ceil(armCnt * 0.75)
        for (const [dx, dy] of DIAG_DIRS) {
          let acc = 0
          let hitPixels = 0
          for (let t = armStart; t <= armEnd; t++) {
            const px = cx + dx * t
            const py = cy + dy * t
            const v0 = L[py * width + px]!
            const v1 = L[py * width + (px - dy)]!
            const v2 = L[(py + dx) * width + px]!
            const best = pol > 0 ? Math.max(v0, v1, v2) : Math.min(v0, v1, v2)
            const resp = pol * (best - bgMean)
            acc += resp
            if (resp >= 42)
              hitPixels += 1
          }
          const meanArm = acc / armCnt
          if (meanArm < 54 || hitPixels < minHitPixels) {
            badArm = true
            break
          }
          if (meanArm < minArm)
            minArm = meanArm
          if (meanArm > maxArm)
            maxArm = meanArm
        }
        if (badArm || maxArm > minArm * 1.55 + 14)
          continue

        const fgThresh = minArm * 0.45
        let fgDisc = 0
        let discN = 0
        for (let dy = -rDisc; dy <= rDisc; dy++) {
          const rowOff = (cy + dy) * width + cx
          for (let dx = -rDisc; dx <= rDisc; dx++) {
            if (dx * dx + dy * dy > rDisc2)
              continue
            discN += 1
            if (pol * (L[rowOff + dx]! - bgMean) >= fgThresh)
              fgDisc += 1
          }
        }
        const fgDiscFrac = fgDisc / Math.max(1, discN)
        if (fgDiscFrac < 0.08 || fgDiscFrac > 0.46)
          continue

        fillRectStats(cx - 1, cy - 1, cx + 1, cy + 1)
        const centerMean = statsScratch[0]!
        if (pol * (centerMean - bgMean) < -16)
          continue

        let ringHitCount = 0
        let ringRespSum = 0
        let plateMaxDev = 0
        for (const [ux, uy] of UNIT_8_DIRS) {
          let bestRingResp = Number.NEGATIVE_INFINITY
          let midVal = 0
          for (let dr = -1; dr <= 1; dr++) {
            const rr = R + dr
            const px = Math.round(cx + ux * rr)
            const py = Math.round(cy + uy * rr)
            const rv = L[py * width + px]!
            if (dr === 0)
              midVal = rv
            const resp = pol * (rv - bgMean)
            if (resp > bestRingResp)
              bestRingResp = resp
          }
          if (bestRingResp >= 30)
            ringHitCount += 1
          ringRespSum += Math.max(0, bestRingResp)
          plateMaxDev = Math.max(plateMaxDev, Math.abs(midVal - bgMean))
        }
        const hasCircularBadgeRing = ringHitCount >= 7 && (ringRespSum / 8) >= 38
        const hasUniformButtonPlate = plateMaxDev <= 16
        if (!hasCircularBadgeRing && !hasUniformButtonPlate)
          continue

        const sym = measureSubpixelMirrorSymmetry(L, width, height, cx, cy, rg)
        if (sym.minAxisCorr < 0.62)
          continue

        const bbox = clampIconBBox(sym.bestCx, sym.bestCy, R + 2, width, height)
        if (bbox.width < 16 || bbox.height < 16 || bbox.width > 92 || bbox.height > 92)
          continue
        if (doesCandidateConflictWithExistingElements(bbox, sym.bestCx, sym.bestCy, existingElementsInScanSpace))
          continue

        const cornerZone = classifyScreenCornerZone(sym.bestCx, sym.bestCy, width, height)
        const score = minArm - maxCardSpread + (hasCircularBadgeRing ? 30 : 0) + sym.minAxisCorr * 25
        rawDetections.push({
          cx: sym.bestCx,
          cy: sym.bestCy,
          radius: R + 2,
          score,
          kind: 'close_cross',
          cornerZone,
          bbox,
        })
      }
    }
  }

  // Family B: Screen-corner closed-ring circular/badge icon controls (menu/settings/back/nav icons)
  // Pre-allocate 16-element scratch buffers outside loops (`P1-4` zero inner-loop GC allocations)
  const ringPeaksPos = new Float32Array(16)
  const ringPeaksNeg = new Float32Array(16)
  const outVals = new Float32Array(16)

  const cornerBands = [
    { zone: 'top-left' as const, x1: 0, y1: 0, x2: Math.round(width * 0.14), y2: Math.round(height * 0.18) },
    { zone: 'top-right' as const, x1: Math.round(width * 0.86), y1: 0, x2: width - 1, y2: Math.round(height * 0.18) },
    { zone: 'bottom-left' as const, x1: 0, y1: Math.round(height * 0.82), x2: Math.round(width * 0.14), y2: height - 1 },
    { zone: 'bottom-right' as const, x1: Math.round(width * 0.86), y1: Math.round(height * 0.82), x2: width - 1, y2: height - 1 },
  ]
  const badgeRadii = [...new Set([13, 17, 21, 25].map(r => Math.max(10, Math.min(42, Math.round(r * scale)))))]

  for (const band of cornerBands) {
    for (const R of badgeRadii) {
      const rIn = Math.max(6, Math.round(R * 0.74))
      const rGlyph = Math.max(4, Math.round(R * 0.52))
      const rOut = R + 4
      const yMin = Math.max(rOut + 1, band.y1)
      const yMax = Math.min(height - rOut - 2, band.y2)
      const xMin = Math.max(rOut + 1, band.x1)
      const xMax = Math.min(width - rOut - 2, band.x2)

      for (let cy = yMin; cy <= yMax; cy += 2) {
        for (let cx = xMin; cx <= xMax; cx += 2) {
          let mSum = 0
          let mSum2 = 0
          for (const [ux, uy] of MOAT_12_DIRS) {
            const v = L[Math.round(cy + uy * rIn) * width + Math.round(cx + ux * rIn)]!
            mSum += v
            mSum2 += v * v
          }
          const mMean = mSum / 12
          const mStd = Math.sqrt(Math.max(0, mSum2 / 12 - mMean * mMean))
          if (mStd > 24)
            continue

          let rPosHits = 0
          let rNegHits = 0
          let rPosSum = 0
          let rNegSum = 0
          for (let k = 0; k < 16; k++) {
            const [ux, uy] = RING_16_DIRS[k]!
            let maxV = Number.NEGATIVE_INFINITY
            let minV = Number.POSITIVE_INFINITY
            for (let dr = -1; dr <= 1; dr++) {
              const v = L[Math.round(cy + uy * (R + dr)) * width + Math.round(cx + ux * (R + dr))]!
              if (v > maxV)
                maxV = v
              if (v < minV)
                minV = v
            }
            ringPeaksPos[k] = maxV
            ringPeaksNeg[k] = minV
            outVals[k] = L[Math.round(cy + uy * rOut) * width + Math.round(cx + ux * rOut)]!
            if (maxV - mMean >= 28) {
              rPosHits += 1
              rPosSum += maxV - mMean
            }
            if (mMean - minV >= 28) {
              rNegHits += 1
              rNegSum += mMean - minV
            }
          }
          const ringPol = rPosHits >= rNegHits ? 1 : -1
          const ringHits = ringPol > 0 ? rPosHits : rNegHits
          const ringContrast = (ringPol > 0 ? rPosSum : rNegSum) / 16
          if (ringHits < 14 || ringContrast < 36)
            continue

          let outDropHits = 0
          for (let k = 0; k < 16; k++) {
            const peak = ringPol > 0 ? ringPeaksPos[k]! : ringPeaksNeg[k]!
            if (ringPol * (peak - outVals[k]!) >= 16)
              outDropHits += 1
          }
          if (outDropHits < 11)
            continue

          let gSum = 0
          let gSum2 = 0
          let gFg = 0
          let gN = 0
          for (let dy = -rGlyph; dy <= rGlyph; dy++) {
            const rowOff = (cy + dy) * width + cx
            for (let dx = -rGlyph; dx <= rGlyph; dx++) {
              const v = L[rowOff + dx]!
              gSum += v
              gSum2 += v * v
              gN += 1
              if (ringPol * (v - mMean) >= 30)
                gFg += 1
            }
          }
          const gMean = gSum / Math.max(1, gN)
          const gStd = Math.sqrt(Math.max(0, gSum2 / Math.max(1, gN) - gMean * gMean))
          const gFrac = gFg / Math.max(1, gN)
          if (gStd < 24 || gFrac < 0.08 || gFrac > 0.56)
            continue

          const sym = measureSubpixelMirrorSymmetry(L, width, height, cx, cy, rGlyph)
          if (sym.maxAxisCorr < 0.58)
            continue

          const bbox = clampIconBBox(sym.bestCx, sym.bestCy, R + 1, width, height)
          if (bbox.width < 16 || bbox.height < 16 || bbox.width > 92 || bbox.height > 92)
            continue
          if (doesCandidateConflictWithExistingElements(bbox, sym.bestCx, sym.bestCy, existingElementsInScanSpace))
            continue

          const score = ringContrast + gStd * 0.6 + sym.maxAxisCorr * 22
          rawDetections.push({
            cx: sym.bestCx,
            cy: sym.bestCy,
            radius: R + 1,
            score,
            kind: 'corner_badge',
            cornerZone: band.zone,
            bbox,
          })
        }
      }
    }
  }

  const iconSurvivors = runDeterministicIconNms(rawDetections)
  // `P1-01`: Gate Family C grid-slot scanning behind explicit `enableGridSlots` (`false` by default / on `v1..v3.1`)
  // to guarantee zero prompt drift on legacy frozen prompt versions.
  if (!enableGridSlots)
    return iconSurvivors

  // Family C (`M12-2` + `M12-2.1` zero-allocation hot loop): Framed populated grid-slot / inventory-thumbnail scanner.
  // Detects aligned (`>= 2` collinear row/column neighbors) square framed item thumbnails
  // (`coreStd >= 28` + 4-sided high-contrast border rays against cohesive outer panel moats)
  // while rejecting empty flat gray placeholder slots (`coreStd ~ 0`) and isolated single portraits.
  const slotSizes = [...new Set([56, 68, 80, 92, 104, 116].map(s => Math.max(44, Math.min(148, Math.round(s * scale)))))]
  const xScanMin = Math.round(width * 0.06)
  const xScanMax = Math.round(width * 0.94)
  const yScanMin = Math.round(height * 0.12)
  const yScanMax = Math.round(height * 0.88)
  const slotStride = Math.max(3, Math.round(4 * scale))
  const edgeTol = Math.max(4, Math.round(6 * scale))
  const moatIn = edgeTol + 2
  const moatOut = edgeTol + Math.max(6, Math.round(9 * scale))
  const rayOffsets = new Int32Array(3)
  // `M12-2.2 P1-01`: Pre-allocated typed scalar pool (`MAX_GRID_POOL = 300`) so the entire `(side, cy, cx)`
  // pixel scan loop performs 100% scalar filtering, conflict exclusion, and top-K buffering with ZERO `{ ... }` object allocations!
  const MAX_GRID_POOL = 300
  const poolCx = new Int32Array(MAX_GRID_POOL)
  const poolCy = new Int32Array(MAX_GRID_POOL)
  const poolX1 = new Int32Array(MAX_GRID_POOL)
  const poolY1 = new Int32Array(MAX_GRID_POOL)
  const poolW = new Int32Array(MAX_GRID_POOL)
  const poolH = new Int32Array(MAX_GRID_POOL)
  const poolHalf = new Int32Array(MAX_GRID_POOL)
  const poolScore = new Float64Array(MAX_GRID_POOL)
  let poolCount = 0

  const probeHorizontalSideInto = (
    cx: number,
    edgeY: number,
    outerMean: number,
  ): void => {
    let dHits = 0
    let bHits = 0
    let dSum = 0
    let bSum = 0
    for (let r = 0; r < 3; r++) {
      const px = cx + rayOffsets[r]!
      let mn = Number.POSITIVE_INFINITY
      let mx = Number.NEGATIVE_INFINITY
      for (let d = -edgeTol; d <= edgeTol; d++) {
        const v = L[(edgeY + d) * width + px]!
        if (v < mn)
          mn = v
        if (v > mx)
          mx = v
      }
      if (outerMean - mn >= 42) {
        dHits += 1
        dSum += outerMean - mn
      }
      if (mx - outerMean >= 42) {
        bHits += 1
        bSum += mx - outerMean
      }
    }
    statsScratch[2] = dHits >= 2 ? 1 : 0
    statsScratch[3] = bHits >= 2 ? 1 : 0
    statsScratch[4] = dSum / 3
    statsScratch[5] = bSum / 3
  }

  const probeVerticalSideInto = (
    edgeX: number,
    cy: number,
    outerMean: number,
  ): void => {
    let dHits = 0
    let bHits = 0
    let dSum = 0
    let bSum = 0
    for (let r = 0; r < 3; r++) {
      const py = cy + rayOffsets[r]!
      const rowOff = py * width
      let mn = Number.POSITIVE_INFINITY
      let mx = Number.NEGATIVE_INFINITY
      for (let d = -edgeTol; d <= edgeTol; d++) {
        const v = L[rowOff + (edgeX + d)]!
        if (v < mn)
          mn = v
        if (v > mx)
          mx = v
      }
      if (outerMean - mn >= 42) {
        dHits += 1
        dSum += outerMean - mn
      }
      if (mx - outerMean >= 42) {
        bHits += 1
        bSum += mx - outerMean
      }
    }
    statsScratch[2] = dHits >= 2 ? 1 : 0
    statsScratch[3] = bHits >= 2 ? 1 : 0
    statsScratch[4] = dSum / 3
    statsScratch[5] = bSum / 3
  }

  for (const side of slotSizes) {
    const half = Math.floor(side / 2)
    const inner = Math.max(10, Math.round(half * 0.62))
    const span = Math.max(8, Math.round(half * 0.55))
    const uOff = Math.round(half * 0.48)
    rayOffsets[0] = -uOff
    rayOffsets[1] = 0
    rayOffsets[2] = uOff

    const cyStart = Math.max(yScanMin, half + moatOut + 2)
    const cyEnd = Math.min(yScanMax, height - half - moatOut - 2)
    const cxStart = Math.max(xScanMin, half + moatOut + 2)
    const cxEnd = Math.min(xScanMax, width - half - moatOut - 2)

    for (let cy = cyStart; cy < cyEnd; cy += slotStride) {
      for (let cx = cxStart; cx < cxEnd; cx += slotStride) {
        fillRectStats(cx - inner, cy - inner, cx + inner, cy + inner)
        const coreStd = statsScratch[1]!
        if (coreStd < 28)
          continue

        const x1 = cx - half
        const y1 = cy - half
        const x2 = cx + half
        const y2 = cy + half

        fillRectStats(cx - span, y1 - moatOut, cx + span, y1 - moatIn)
        if (statsScratch[1]! > 28)
          continue
        const otMean = statsScratch[0]!

        fillRectStats(cx - span, y2 + moatIn, cx + span, y2 + moatOut)
        if (statsScratch[1]! > 28)
          continue
        const obMean = statsScratch[0]!

        fillRectStats(x1 - moatOut, cy - span, x1 - moatIn, cy + span)
        if (statsScratch[1]! > 28)
          continue
        const olMean = statsScratch[0]!

        fillRectStats(x2 + moatIn, cy - span, x2 + moatOut, cy + span)
        if (statsScratch[1]! > 28)
          continue
        const orMean = statsScratch[0]!

        const minOuter = Math.min(otMean, obMean, olMean, orMean)
        const maxOuter = Math.max(otMean, obMean, olMean, orMean)
        if (maxOuter - minOuter > 42)
          continue

        probeHorizontalSideInto(cx, y1, otMean)
        const topDark = statsScratch[2]! === 1
        const topBright = statsScratch[3]! === 1
        if (!topDark && !topBright)
          continue
        const topDarkAvg = statsScratch[4]!
        const topBrightAvg = statsScratch[5]!

        probeHorizontalSideInto(cx, y2, obMean)
        const botDark = statsScratch[2]! === 1
        const botBright = statsScratch[3]! === 1
        if (!botDark && !botBright)
          continue
        const botDarkAvg = statsScratch[4]!
        const botBrightAvg = statsScratch[5]!

        probeVerticalSideInto(x1, cy, olMean)
        const leftDark = statsScratch[2]! === 1
        const leftBright = statsScratch[3]! === 1
        if (!leftDark && !leftBright)
          continue
        const leftDarkAvg = statsScratch[4]!
        const leftBrightAvg = statsScratch[5]!

        probeVerticalSideInto(x2, cy, orMean)
        const rightDark = statsScratch[2]! === 1
        const rightBright = statsScratch[3]! === 1
        if (!rightDark && !rightBright)
          continue
        const rightDarkAvg = statsScratch[4]!
        const rightBrightAvg = statsScratch[5]!

        const allDark = topDark && botDark && leftDark && rightDark
        const allBright = topBright && botBright && leftBright && rightBright
        if (!allDark && !allBright)
          continue

        const bw = x2 - x1
        const bh = y2 - y1
        if (doesRectConflictWithExistingElementsScalar(x1, y1, bw, bh, cx, cy, existingElementsInScanSpace))
          continue
        let overlapsIconSurvivor = false
        for (let k = 0; k < iconSurvivors.length; k++) {
          const ic = iconSurvivors[k]!
          if (
            computeRectIoUScalar(x1, y1, bw, bh, ic.bbox.x, ic.bbox.y, ic.bbox.width, ic.bbox.height) >= 0.20
            || (ic.cx >= x1 && ic.cx <= x2 && ic.cy >= y1 && ic.cy <= y2)
          ) {
            overlapsIconSurvivor = true
            break
          }
        }
        if (overlapsIconSurvivor)
          continue

        const contrast = allDark
          ? (topDarkAvg + botDarkAvg + leftDarkAvg + rightDarkAvg) * 0.25
          : (topBrightAvg + botBrightAvg + leftBrightAvg + rightBrightAvg) * 0.25
        const rawScore = 35 + Math.min(45, contrast * 0.18 + coreStd * 0.22)

        let writeSlot = -1
        if (poolCount < MAX_GRID_POOL) {
          writeSlot = poolCount
          poolCount += 1
        }
        else {
          let worstIdx = 0
          let worstScore = poolScore[0]!
          for (let p = 1; p < MAX_GRID_POOL; p++) {
            const ps = poolScore[p]!
            if (ps < worstScore) {
              worstScore = ps
              worstIdx = p
            }
          }
          if (rawScore > worstScore)
            writeSlot = worstIdx
        }
        if (writeSlot >= 0) {
          poolCx[writeSlot] = cx
          poolCy[writeSlot] = cy
          poolX1[writeSlot] = x1
          poolY1[writeSlot] = y1
          poolW[writeSlot] = bw
          poolH[writeSlot] = bh
          poolHalf[writeSlot] = half
          poolScore[writeSlot] = rawScore
        }
      }
    }
  }

  if (poolCount < 2)
    return iconSurvivors

  // Sort scalar pool indices deterministically (`score` desc -> `cy` asc -> `cx` asc -> `half` asc)
  // and run scalar NMS + collinear `>= 2` sibling alignment BEFORE allocating final `RawVisualIconDetection` objects!
  const sortedPoolOrder = Array.from({ length: poolCount }, (_, i) => i).sort((ia, ib) => {
    const ds = poolScore[ib]! - poolScore[ia]!
    if (ds !== 0)
      return ds
    const dcy = poolCy[ia]! - poolCy[ib]!
    if (dcy !== 0)
      return dcy
    const dcx = poolCx[ia]! - poolCx[ib]!
    if (dcx !== 0)
      return dcx
    return poolHalf[ia]! - poolHalf[ib]!
  })

  const keptPoolIndices: number[] = []
  for (let oi = 0; oi < sortedPoolOrder.length; oi++) {
    const idx = sortedPoolOrder[oi]!
    const cxA = poolCx[idx]!
    const cyA = poolCy[idx]!
    const x1A = poolX1[idx]!
    const y1A = poolY1[idx]!
    const wA = poolW[idx]!
    const hA = poolH[idx]!
    let clash = false
    for (let ki = 0; ki < keptPoolIndices.length; ki++) {
      const kIdx = keptPoolIndices[ki]!
      const wB = poolW[kIdx]!
      if (
        computeRectIoUScalar(x1A, y1A, wA, hA, poolX1[kIdx]!, poolY1[kIdx]!, wB, poolH[kIdx]!) >= 0.25
        || Math.hypot(cxA - poolCx[kIdx]!, cyA - poolCy[kIdx]!) < Math.max(wA, wB) * 0.78
      ) {
        clash = true
        break
      }
    }
    if (!clash)
      keptPoolIndices.push(idx)
  }

  const alignedGrid: RawVisualIconDetection[] = []
  for (let i = 0; i < keptPoolIndices.length; i++) {
    const idxA = keptPoolIndices[i]!
    const cxA = poolCx[idxA]!
    const cyA = poolCy[idxA]!
    const sideA = poolW[idxA]!
    let hasAlignedSibling = false
    for (let j = 0; j < keptPoolIndices.length; j++) {
      if (i === j)
        continue
      const idxB = keptPoolIndices[j]!
      const sideB = poolW[idxB]!
      if (Math.max(sideA, sideB) / Math.max(1, Math.min(sideA, sideB)) > 1.25)
        continue
      const avgS = 0.5 * (sideA + sideB)
      const dx = Math.abs(cxA - poolCx[idxB]!)
      const dy = Math.abs(cyA - poolCy[idxB]!)
      const isHorizNeighbor = dx >= 0.95 * avgS && dx <= 1.75 * avgS && dy <= 0.28 * avgS
      const isVertNeighbor = dy >= 0.95 * avgS && dy <= 1.75 * avgS && dx <= 0.28 * avgS
      if (isHorizNeighbor || isVertNeighbor) {
        hasAlignedSibling = true
        break
      }
    }
    if (hasAlignedSibling) {
      alignedGrid.push({
        cx: cxA,
        cy: cyA,
        radius: poolHalf[idxA]!,
        score: poolScore[idxA]!,
        kind: 'grid_slot',
        bbox: {
          x: poolX1[idxA]!,
          y: poolY1[idxA]!,
          width: sideA,
          height: poolH[idxA]!,
        },
      })
    }
  }

  if (alignedGrid.length < 2)
    return iconSurvivors

  // Group into connected horizontal/slightly-tilted rows so tilted rows (`dy ~ 16px/slot`)
  // sort cleanly top-to-bottom by row mean `cy` and left-to-right by `cx` within each row.
  const visitedRow = new Uint8Array(alignedGrid.length)
  const rowClusters: Array<{ meanCy: number, members: RawVisualIconDetection[] }> = []
  for (let i = 0; i < alignedGrid.length; i++) {
    if (visitedRow[i])
      continue
    visitedRow[i] = 1
    const members: RawVisualIconDetection[] = [alignedGrid[i]!]
    let queueIdx = 0
    while (queueIdx < members.length) {
      const cur = members[queueIdx++]!
      for (let j = 0; j < alignedGrid.length; j++) {
        if (visitedRow[j])
          continue
        const other = alignedGrid[j]!
        const minSide = Math.min(cur.bbox.width, other.bbox.width)
        if (Math.abs(cur.cy - other.cy) <= 0.45 * minSide) {
          visitedRow[j] = 1
          members.push(other)
        }
      }
    }
    members.sort((a, b) => a.cx - b.cx || a.cy - b.cy)
    const meanCy = members.reduce((s, m) => s + m.cy, 0) / members.length
    rowClusters.push({ meanCy, members })
  }
  rowClusters.sort((a, b) => a.meanCy - b.meanCy)

  const orderedSlots: RawVisualIconDetection[] = []
  let ordinal = 0
  for (const row of rowClusters) {
    for (const slot of row.members) {
      ordinal += 1
      orderedSlots.push({
        ...slot,
        gridSlotOrdinal: ordinal,
        // Keep `grid_slot` score strictly below `close_cross` / `corner_badge` (`>= 88`) while preserving exact reading order
        score: Number(Math.max(10, 82 - (ordinal - 1) * 0.5).toFixed(3)),
      })
    }
  }

  return [...iconSurvivors, ...orderedSlots]
}

/**
 * Validates that an optional `externalDetectorUrl` points strictly to a loopback or RFC1918
 * private LAN host (`P2-5` SSRF / screenshot-exfiltration boundary).
 */
export function isAllowedExternalDetectorEndpoint(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:')
      return false
    if (parsed.username || parsed.password)
      return false
    const host = parsed.hostname.replace(/^\[|\]$/g, '').toLowerCase()
    if (host === 'localhost' || host === '::1')
      return true

    const ipv4Match = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host)
    if (!ipv4Match)
      return false
    const octets = [
      Number(ipv4Match[1]),
      Number(ipv4Match[2]),
      Number(ipv4Match[3]),
      Number(ipv4Match[4]),
    ]
    if (octets.some(o => !Number.isInteger(o) || o < 0 || o > 255))
      return false

    const [a, b] = octets as [number, number, number, number]
    if (a === 127)
      return true
    if (a === 10)
      return true
    if (a === 192 && b === 168)
      return true
    if (a === 172 && b >= 16 && b <= 31)
      return true
    return false
  }
  catch {
    return false
  }
}

async function readBoundedResponseJson(res: Response, maxBytes: number): Promise<unknown> {
  const declaredLen = res.headers.get('content-length')
  if (declaredLen !== null) {
    const parsedLen = Number(declaredLen)
    if (!Number.isFinite(parsedLen) || parsedLen < 0 || parsedLen > maxBytes)
      return undefined
  }
  if (!res.body)
    return undefined

  const reader = res.body.getReader()
  const chunks: Uint8Array[] = []
  let totalBytes = 0
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done)
        break
      if (!value)
        continue
      totalBytes += value.byteLength
      if (totalBytes > maxBytes) {
        await reader.cancel()
        return undefined
      }
      chunks.push(value)
    }
  }
  finally {
    reader.releaseLock()
  }

  const text = Buffer.concat(chunks.map(c => Buffer.from(c.buffer, c.byteOffset, c.byteLength))).toString('utf8')
  return JSON.parse(text) as unknown
}

async function queryOptionalExternalIconDetector(params: {
  url: string
  pngBuffer?: Buffer
  viewport: { width: number, height: number }
  timeoutMs: number
}): Promise<RawVisualIconDetection[]> {
  if (!params.pngBuffer || params.pngBuffer.length === 0)
    return []
  if (!isAllowedExternalDetectorEndpoint(params.url))
    return []

  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), Math.max(100, params.timeoutMs))
  try {
    const res = await fetch(params.url, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      redirect: 'error',
      body: JSON.stringify({
        image_base64: params.pngBuffer.toString('base64'),
        prompt: 'close button . icon button . back button',
        box_threshold: 0.32,
      }),
      signal: controller.signal,
    })
    if (!res.ok)
      return []

    const rawJson = await readBoundedResponseJson(res, MAX_EXTERNAL_RESPONSE_BYTES)
    if (!rawJson || typeof rawJson !== 'object' || Array.isArray(rawJson))
      return []
    const payload = rawJson as {
      boxes?: unknown[]
      detections?: unknown[]
    }

    const items: Array<{ rawBox: unknown, label: string, score: number }> = []
    if (Array.isArray(payload.detections)) {
      for (const rawEntry of payload.detections.slice(0, MAX_EXTERNAL_DETECTIONS)) {
        if (!rawEntry || typeof rawEntry !== 'object' || Array.isArray(rawEntry))
          continue
        const d = rawEntry as { bbox?: unknown, label?: unknown, score?: unknown, disabled?: unknown }
        if (d.disabled === true || (typeof d.disabled === 'string' && d.disabled.trim().toLowerCase() === 'true'))
          continue
        if (d.label !== undefined && typeof d.label !== 'string')
          continue
        if (d.score !== undefined && (typeof d.score !== 'number' || !Number.isFinite(d.score)))
          continue
        const cleanedLabel = typeof d.label === 'string'
          ? d.label.replace(/#i(\d+)/gi, '#idx$1').replace(/\s+/g, ' ').trim().slice(0, 120)
          : ''
        items.push({
          rawBox: d.bbox,
          label: cleanedLabel,
          score: typeof d.score === 'number' ? Math.max(0, Math.min(1, d.score)) : 0.5,
        })
      }
    }
    else if (Array.isArray(payload.boxes)) {
      for (const b of payload.boxes.slice(0, MAX_EXTERNAL_DETECTIONS))
        items.push({ rawBox: b, label: '', score: 0.5 })
    }

    const parsed: RawVisualIconDetection[] = []
    const { width: W, height: H } = params.viewport
    for (const item of items) {
      if (!Array.isArray(item.rawBox) || item.rawBox.length !== 4)
        continue
      // `P1-2`: Strictly require 4 finite numbers (never coercing `null` / `boolean` / `string`)
      if (!item.rawBox.every((v): v is number => typeof v === 'number' && Number.isFinite(v)))
        continue
      let [x1, y1, x2, y2] = item.rawBox
      // `P1-2`: Reject reversed / zero-area boxes BEFORE any normalization or clamping
      if (x2 <= x1 || y2 <= y1)
        continue

      if (x1 >= 0 && y1 >= 0 && x2 <= 1 && y2 <= 1) {
        x1 *= W
        x2 *= W
        y1 *= H
        y2 *= H
      }

      const rawArea = (x2 - x1) * (y2 - y1)
      const cx1 = Math.max(0, Math.min(W, x1))
      const cy1 = Math.max(0, Math.min(H, y1))
      const cx2 = Math.max(0, Math.min(W, x2))
      const cy2 = Math.max(0, Math.min(H, y2))
      if (cx2 <= cx1 || cy2 <= cy1)
        continue
      const clampedArea = (cx2 - cx1) * (cy2 - cy1)
      if (rawArea <= 0 || clampedArea / rawArea < 0.5)
        continue

      const bx = Math.round(cx1)
      const by = Math.round(cy1)
      const bw = Math.round(cx2) - bx
      const bh = Math.round(cy2) - by
      if (bw < 16 || bh < 16 || bw > 140 || bh > 140)
        continue
      const aspect = bw / bh
      if (aspect < 0.55 || aspect > 1.8)
        continue
      const cx = Math.round(bx + bw / 2)
      const cy = Math.round(by + bh / 2)
      const isClose = /\b(?:close|dismiss)\b/i.test(item.label)
      parsed.push({
        cx,
        cy,
        radius: Math.round(Math.max(bw, bh) / 2),
        score: 120 + item.score * 100,
        kind: isClose ? 'close_cross' : 'corner_badge',
        cornerZone: classifyScreenCornerZone(cx, cy, W, H),
        ...(item.label ? { externalLabels: [item.label] } : {}),
        bbox: { x: bx, y: by, width: bw, height: bh },
      })
    }
    return parsed
  }
  catch {
    return []
  }
  finally {
    clearTimeout(timer)
  }
}

function scaleDetectionToViewport(
  det: RawVisualIconDetection,
  scaleX: number,
  scaleY: number,
  viewW: number,
  viewH: number,
): RawVisualIconDetection | undefined {
  if (scaleX === 1 && scaleY === 1)
    return det
  const bx1 = Math.max(0, Math.min(viewW, Math.round(det.bbox.x * scaleX)))
  const by1 = Math.max(0, Math.min(viewH, Math.round(det.bbox.y * scaleY)))
  const bx2 = Math.max(0, Math.min(viewW, Math.round((det.bbox.x + det.bbox.width) * scaleX)))
  const by2 = Math.max(0, Math.min(viewH, Math.round((det.bbox.y + det.bbox.height) * scaleY)))
  const bw = bx2 - bx1
  const bh = by2 - by1
  if (bw < 18 || bh < 18)
    return undefined
  const cx = Math.round(bx1 + bw / 2)
  const cy = Math.round(by1 + bh / 2)
  return {
    ...det,
    cx,
    cy,
    radius: Math.round(Math.max(bw, bh) / 2),
    cornerZone: classifyScreenCornerZone(cx, cy, viewW, viewH),
    bbox: { x: bx1, y: by1, width: bw, height: bh },
  }
}

/**
 * Assigns collision-free `entityId`s across multiple same-named or clock-variant icon/UI elements
 * by delegating directly to `assignCollisionFreeSpatialEntityIds` (`P2-7`).
 */
export function assignSpatialDuplicateEntityIds(elements: AtomicUiElement[]): void {
  assignCollisionFreeSpatialEntityIds(elements)
}

/**
 * Pure-local, domain-agnostic high-salience textless UI icon detector (`M9-1` + `M9-1.1`):
 * - Caps synchronous integral-image memory via proportional downsampling when long edge `> 1600px` (`P1-4`)
 *   while preserving 1:1 pixel accuracy on `<= 1600px` frames (`1280x720`);
 * - Uses `sharp` RGB luminance integral images + radial/mirror symmetry invariants to locate
 *   textless `×` close/dismiss buttons and closed-ring screen-corner icon badges;
 * - Excludes all candidates overlapping `existingOcrElements` (`IoU >= 0.15` or center containment)
 *   BEFORE applying `maxCandidates` truncation (`P2-9`);
 * - Optionally merges validated detections from a loopback/RFC1918 `externalDetectorUrl` (`P1-2`, `P1-3`, `P2-5`).
 */
export async function detectHighSalienceTextlessIcons(
  params: DetectHighSalienceTextlessIconsParams,
): Promise<AtomicUiElement[]> {
  const viewW = Math.round(params.viewport.width)
  const viewH = Math.round(params.viewport.height)
  if (!Number.isFinite(viewW) || !Number.isFinite(viewH) || viewW < 48 || viewH < 48)
    return []

  const maxCandidates = Math.max(0, Math.min(16, Math.trunc(params.maxCandidates ?? 6)))
  if (maxCandidates === 0)
    return []

  const existingElements = params.existingOcrElements ?? []
  const longEdge = Math.max(viewW, viewH)
  const downscale = longEdge > MAX_DETECTOR_SCAN_LONG_EDGE
    ? MAX_DETECTOR_SCAN_LONG_EDGE / longEdge
    : 1
  const scanW = downscale < 1 ? Math.max(48, Math.round(viewW * downscale)) : viewW
  const scanH = downscale < 1 ? Math.max(48, Math.round(viewH * downscale)) : viewH

  let scanRgb: Uint8Array | undefined
  try {
    if (downscale === 1 && params.rgbRaw && params.rgbRaw.length === viewW * viewH * 3) {
      scanRgb = params.rgbRaw
    }
    else if (params.rgbRaw && params.rgbRaw.length === viewW * viewH * 3) {
      const sharpRaw = loadWorkspaceSharp() as unknown as (
        input: Buffer,
        options: { raw: { width: number, height: number, channels: 3 } },
      ) => {
        resize: (w: number, h: number, opts?: { fit?: string }) => {
          raw: () => { toBuffer: () => Promise<Buffer> }
        }
      }
      const rawBuf = Buffer.from(params.rgbRaw.buffer, params.rgbRaw.byteOffset, params.rgbRaw.byteLength)
      const resized = await sharpRaw(rawBuf, { raw: { width: viewW, height: viewH, channels: 3 } })
        .resize(scanW, scanH, { fit: 'fill' })
        .raw()
        .toBuffer()
      if (resized.byteLength === scanW * scanH * 3)
        scanRgb = new Uint8Array(resized.buffer, resized.byteOffset, resized.byteLength)
    }
    else if (params.pngBuffer && params.pngBuffer.length > 0) {
      const sharp = loadWorkspaceSharp()
      let pipeline = sharp(params.pngBuffer).removeAlpha().toColourspace('srgb')
      const meta = await sharp(params.pngBuffer).metadata()
      if (!meta.width || !meta.height)
        return []
      if (meta.width !== scanW || meta.height !== scanH)
        pipeline = pipeline.resize(scanW, scanH, { fit: 'fill' })
      const decoded = await pipeline.raw().toBuffer({ resolveWithObject: true })
      if (decoded.info.width !== scanW || decoded.info.height !== scanH)
        return []
      scanRgb = new Uint8Array(decoded.data.buffer, decoded.data.byteOffset, decoded.data.byteLength)
    }
  }
  catch {
    // `P2-6`: Truncated or corrupted PNG/image input returns empty candidates safely
    return []
  }

  if (!scanRgb)
    return []

  const existingInScanSpace: AtomicUiElement[] = downscale === 1
    ? [...existingElements]
    : existingElements.map(el => ({
        ...el,
        bbox: {
          x: Math.round(el.bbox.x * (scanW / viewW)),
          y: Math.round(el.bbox.y * (scanH / viewH)),
          width: Math.max(1, Math.round(el.bbox.width * (scanW / viewW))),
          height: Math.max(1, Math.round(el.bbox.height * (scanH / viewH))),
        },
      }))

  const invScaleX = viewW / scanW
  const invScaleY = viewH / scanH
  const localHitsInViewSpace = scanLocalVisualIconsFromRgb(
    scanRgb,
    scanW,
    scanH,
    existingInScanSpace,
    Boolean(params.enableGridSlots),
  )
    .map(hit => scaleDetectionToViewport(hit, invScaleX, invScaleY, viewW, viewH))
    .filter((hit): hit is RawVisualIconDetection => {
      if (!hit || hit.bbox.width < 18 || hit.bbox.height < 18)
        return false
      const maxWidth = hit.kind === 'grid_slot'
        ? Math.max(156, Math.round(156 * invScaleX))
        : Math.max(76, Math.round(76 * invScaleX))
      const maxHeight = hit.kind === 'grid_slot'
        ? Math.max(156, Math.round(156 * invScaleY))
        : Math.max(76, Math.round(76 * invScaleY))
      return (
        hit.bbox.width <= maxWidth
        && hit.bbox.height <= maxHeight
        && !doesCandidateConflictWithExistingElements(hit.bbox, hit.cx, hit.cy, existingElements)
      )
    })

  let mergedHits = [...localHitsInViewSpace]

  if (params.externalDetectorUrl && params.externalDetectorUrl.trim().length > 0) {
    const extHits = await queryOptionalExternalIconDetector({
      url: params.externalDetectorUrl.trim(),
      pngBuffer: params.pngBuffer,
      viewport: { width: viewW, height: viewH },
      timeoutMs: params.externalDetectorTimeoutMs ?? 1200,
    })
    for (const ext of extHits) {
      if (doesCandidateConflictWithExistingElements(ext.bbox, ext.cx, ext.cy, existingElements))
        continue
      mergedHits.push(ext)
    }
    mergedHits = runDeterministicIconNms(mergedHits)
  }

  const finalHits = mergedHits.slice(0, maxCandidates)
  const elements: AtomicUiElement[] = finalHits.map((det, idx) => {
    const isScreenCorner = det.kind !== 'grid_slot' && Boolean(det.cornerZone)
    const isEmbeddedClose = det.kind === 'close_cross' && !isScreenCorner
    const joinedLabels = det.externalLabels && det.externalLabels.length > 0
      ? det.externalLabels.join(' | ')
      : undefined
    return {
      ref: `d${idx + 1}`,
      source: 'detector',
      role: 'button',
      tag: 'icon',
      name: formatIconControlLabel(det),
      ...(joinedLabels ? { description: `detector:${joinedLabels}` } : {}),
      disabled: false,
      bbox: det.bbox,
      zone: isScreenCorner ? 'hud' : (isEmbeddedClose ? 'dialog' : 'choices'),
      ...(isEmbeddedClose ? { inDialog: true } : {}),
    }
  })

  assignSpatialDuplicateEntityIds(elements)
  return elements
}
