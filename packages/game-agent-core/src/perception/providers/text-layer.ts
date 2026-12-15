import type { ObservationOcrTextBlock } from '../../contracts/observation-v2'
import type { AtomicVisibleTextBlock, AtomicVisibleTextLine } from '../../contracts/surface'
import type { PerceptionProvider } from '../pipeline'

import { isObservationFrameStable } from '../../verification/completion-verifier'

function normalizeTextDedupKey(raw: string): string {
  return raw
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/([\u3000-\u9FFF\uFF00-\uFFEF])\s+(?=[\u3000-\u9FFF\uFF00-\uFFEF])/g, '$1')
    .toLowerCase()
}

function classifyOcrLineZone(box?: [number, number, number, number]): string {
  if (!box)
    return 'screen'
  const [, y1, , y2] = box
  const cy = (y1 + y2) / 2
  if (cy >= 0.65)
    return 'bottom_dialog'
  if (cy <= 0.22)
    return 'top_hud'
  return 'center_stage'
}

const SINGLE_CHAR_CJK_IDEOGRAPH_RE = /^[\u3400-\u9FFF\uF900-\uFAFF]$/u
const SINGLE_CHAR_HIGH_CONF_SYMBOL_RE = /^[A-Z0-9×✕]$/iu

/**
 * Determines whether a trimmed OCR text line should be retained for perception & pointer synthesis.
 * Keeps multi-character text (`score >= 0.70`), single-character CJK ideograph buttons (`是`, `否`, `好`, `开`, `关`, `戻`),
 * and high-confidence (`score >= 0.88`) single alphanumeric / modal-close controls while filtering single-char punctuation noise.
 */
export function isKeepableOcrLine(text: string, score?: number): boolean {
  if (!text)
    return false
  if (score !== undefined && score < 0.70)
    return false
  if (text.length >= 2)
    return true
  if (SINGLE_CHAR_CJK_IDEOGRAPH_RE.test(text))
    return true
  if (SINGLE_CHAR_HIGH_CONF_SYMBOL_RE.test(text) && (score === undefined || score >= 0.88))
    return true
  return false
}

function convertLinesToBlocks(
  lines: readonly AtomicVisibleTextLine[],
  prevSeenKeys: ReadonlySet<string>,
): {
  ocrBlocks: ObservationOcrTextBlock[]
  visibleBlocks: AtomicVisibleTextBlock[]
  narrativeDelta: string
  seenKeys: Set<string>
} {
  const ocrBlocks: ObservationOcrTextBlock[] = []
  const byZone = new Map<string, string[]>()
  const deltaParts: string[] = []
  const seenKeys = new Set<string>()

  let seq = 0
  for (const line of lines) {
    const text = line.text.replace(/\s+/g, ' ').trim()
    if (!isKeepableOcrLine(text, line.score))
      continue
    const key = normalizeTextDedupKey(text)
    if (!key || seenKeys.has(key))
      continue
    seenKeys.add(key)

    const isNew = !prevSeenKeys.has(key)
    const zone = classifyOcrLineZone(line.box)
    ocrBlocks.push({
      blockId: `ocr-${++seq}`,
      text,
      zone,
      bbox: line.box,
      confidence: line.score,
      isNew,
    })
    const list = byZone.get(zone) ?? []
    list.push(text)
    byZone.set(zone, list)
    if (isNew)
      deltaParts.push(text)
  }

  const visibleBlocks: AtomicVisibleTextBlock[] = [...byZone.entries()].map(([region, texts]) => ({
    region,
    text: texts.join(' '),
  }))

  return {
    ocrBlocks,
    visibleBlocks,
    narrativeDelta: deltaParts.join(' | ').slice(0, 360),
    seenKeys,
  }
}

/**
 * Incremental OCR Text-Layer Provider (`M3-1`):
 * - Runs ONLY on settled frames when native DOM text is absent (Pixel, Canvas, Win32);
 * - Caches OCR output by `surfaceHash` (and reuses previous lines when `pixelDiffRatio < pixelStaticDiff`),
 *   keeping static-frame latency `< 1ms`;
 * - Produces structured `ocrBlocks`, `visibleTextBlocks`, and deduplicated `narrativeDelta`.
 */
export const textLayerProvider: PerceptionProvider = {
  providerId: 'text-layer',
  produces: ['text'],
  when: (ctx) => {
    if (!ctx.driver.readVisibleText)
      return false
    const lacksNativeText = ctx.observation.visibleTextBlocks.length === 0
      || ctx.observation.surfaceMode === 'pixel'
      || (ctx.observation.hasCanvas && ctx.observation.elements.every(el => el.tag === 'canvas'))
    if (!lacksNativeText)
      return false
    if (ctx.driver.capabilities?.clockModel === 'realtime_async') {
      const fm = ctx.observation.frameMetrics
      if (fm?.isDarkFrame)
        return false
      if (fm?.meanLuminance !== undefined && fm.meanLuminance < ctx.tuning.perception.darkFrameLuminance)
        return false
      return true
    }
    return isObservationFrameStable(ctx.observation, ctx.tuning).stable
  },
  run: async (ctx) => {
    const { observation, previousObservation, cache } = ctx
    const cacheKey = observation.frameMetrics?.perceptualHash
      ? `${observation.surfaceHash}:${observation.frameMetrics.perceptualHash}`
      : observation.surfaceHash

    const prevKeys = cache.lastOcrTextKeys
    let lines: AtomicVisibleTextLine[] | undefined = cache.ocrBySurfaceKey.get(cacheKey)
    let cacheHit = lines !== undefined

    // Static pixel frame fast-path: reuse cached last lines only on genuinely unchanged frames (< 0.05% diff)
    // so subtle 0.08%..0.49% gamepad menu cursor shifts never reuse stale cursor positions.
    const pixelDiff = observation.diffFromPrevious?.pixelDiffRatio
    if (
      !lines
      && pixelDiff !== undefined
      && pixelDiff < Math.min(ctx.tuning.perception.pixelStaticDiff, 0.0005)
      && cache.lastOcrLines !== undefined
    ) {
      lines = cache.lastOcrLines
      cacheHit = true
    }

    if (!lines) {
      const ocrRes = await ctx.driver.readVisibleText!()
      lines = ocrRes.lines.length > 0
        ? ocrRes.lines
        : (ocrRes.rawText.trim() ? [{ text: ocrRes.rawText.trim(), score: 1 }] : [])
      if (cache.ocrBySurfaceKey.size >= 128) {
        const oldest = cache.ocrBySurfaceKey.keys().next().value
        if (oldest !== undefined)
          cache.ocrBySurfaceKey.delete(oldest)
      }
      cache.ocrBySurfaceKey.set(cacheKey, lines)
    }

    const effectivePrevKeys = previousObservation ? prevKeys : new Set<string>()
    const converted = convertLinesToBlocks(lines, effectivePrevKeys)
    cache.lastOcrLines = lines
    cache.lastOcrTextKeys = converted.seenKeys

    const existingBlocks = observation.visibleTextBlocks
    const seenBlockKeys = new Set(existingBlocks.map(b => `${b.region}:${b.text}`))
    const mergedVisibleBlocks = [
      ...existingBlocks,
      ...converted.visibleBlocks.filter(b => !seenBlockKeys.has(`${b.region}:${b.text}`)),
    ]

    const nextDiff = observation.diffFromPrevious && converted.narrativeDelta
      ? {
          ...observation.diffFromPrevious,
          addedTextSnippets: [...new Set([
            ...observation.diffFromPrevious.addedTextSnippets,
            converted.narrativeDelta,
          ])].slice(0, 6),
        }
      : observation.diffFromPrevious

    return {
      cacheHit,
      patch: {
        visibleTextBlocks: mergedVisibleBlocks,
        ...(nextDiff ? { diffFromPrevious: nextDiff } : {}),
        layerV2: {
          ...observation.layerV2,
          textSource: 'ocr',
          ocrBlocks: converted.ocrBlocks,
          ...(converted.narrativeDelta ? { narrativeDelta: converted.narrativeDelta } : {}),
        },
      },
    }
  },
}
