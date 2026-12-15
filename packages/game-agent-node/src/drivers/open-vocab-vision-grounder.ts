import type { AtomicElementBBox, AtomicUiElement } from '@proj-airi/game-agent-core'

import process from 'node:process'

import { Buffer } from 'node:buffer'

import { assignCollisionFreeSpatialEntityIds } from '@proj-airi/game-agent-core'

import { computeBBoxIoU, isAllowedExternalDetectorEndpoint } from './visual-icon-detector'

export type OpenVocabVisionBackendMode = 'auto' | 'dino' | 'sam3' | 'dino_then_sam3'
export type GroundingDinoVariant = 'tiny' | 'base'
export type OpenVocabBoxCoordinateUnit = 'pixel' | 'normalized' | 'auto'

export interface OpenVocabVisionGrounderConfig {
  dinoBaseUrl?: string
  samBaseUrl?: string
  apiKey?: string
  timeoutMs?: number
  maxResponseBytes?: number
  boxCoordinateUnit?: OpenVocabBoxCoordinateUnit
  defaultBoxThreshold?: number
  defaultTextThreshold?: number
  defaultSamScoreThreshold?: number
  defaultVariant?: GroundingDinoVariant
  defaultMaxDetections?: number
  defaultMaxSamCandidates?: number
  defaultNmsIoUThreshold?: number
  fetchImpl?: typeof fetch
}

export interface OpenVocabBoxPrompt {
  box: [number, number, number, number]
  label?: boolean
}

export interface GroundOpenVocabParams {
  prompt: string
  pngBuffer?: Buffer
  imageBase64?: string
  viewport: { width: number, height: number }
  mode?: OpenVocabVisionBackendMode
  dinoBaseUrl?: string
  samBaseUrl?: string
  apiKey?: string
  boxCoordinateUnit?: OpenVocabBoxCoordinateUnit
  boxThreshold?: number
  textThreshold?: number
  samScoreThreshold?: number
  variant?: GroundingDinoVariant
  maxDetections?: number
  maxSamCandidates?: number
  nmsIoUThreshold?: number
  boxPrompts?: readonly OpenVocabBoxPrompt[]
  timeoutMs?: number
  maxResponseBytes?: number
}

export interface OpenVocabNormalizedDetection {
  id: string
  bbox: AtomicElementBBox
  guardBBoxes?: AtomicElementBBox[]
  score: number
  phrases: string[]
  sourceStage: 'dino' | 'sam3' | 'dino+sam3'
}

export interface ExternalDetectorBridgeDetection {
  bbox: [number, number, number, number]
  label: string
  score: number
}

export interface ExternalDetectorBridgePayload {
  detections: ExternalDetectorBridgeDetection[]
}

export interface OpenVocabVisionGroundTelemetry {
  mode: Exclude<OpenVocabVisionBackendMode, 'auto'>
  dinoLatencyMs?: number
  samLatencyMs?: number
  dinoRawCount: number
  dinoAcceptedCount: number
  samRawCount: number
  samAcceptedCount: number
  rejectedReason?: string
}

export interface OpenVocabVisionGroundResult {
  elements: AtomicUiElement[]
  safetyAuditElements?: AtomicUiElement[]
  externalDetections: ExternalDetectorBridgePayload
  detections: OpenVocabNormalizedDetection[]
  telemetry: OpenVocabVisionGroundTelemetry
}

export interface OpenVocabVisionGrounder {
  ground: (params: GroundOpenVocabParams) => Promise<OpenVocabVisionGroundResult>
}

interface InternalCandidate {
  bbox: AtomicElementBBox
  guardBBoxes?: AtomicElementBBox[]
  score: number
  phrases: string[]
  sourceStage: 'dino' | 'sam3' | 'dino+sam3'
}

interface SafeJsonFetchResult {
  ok: boolean
  data?: unknown
  latencyMs: number
  rejectedReason?: string
}

export const HARD_MAX_RESPONSE_BYTES = 512 * 1024

const DEFAULT_TIMEOUT_MS = 15_000
const DEFAULT_BOX_THRESHOLD = 0.32
const DEFAULT_TEXT_THRESHOLD = 0.25
const DEFAULT_SAM_SCORE_THRESHOLD = 0.3
const DEFAULT_MAX_DETECTIONS = 48
const DEFAULT_MAX_SAM_CANDIDATES = 24
const DEFAULT_NMS_IOU_THRESHOLD = 0.45
const MIN_CLAMPED_SIDE_PX = 12
const MIN_CLAMPED_AREA_RATIO = 0.5
const MAX_ALLOWED_RAW_ENTRIES = 512
const MAX_PHRASE_CHARS = 120

// Canonical 5-category risk representatives (`P0-1b`, `P0-02`):
// Uses non-alphanumeric boundaries `(?<![a-z0-9])...(?![a-z0-9])` (with camelCase pre-splitting)
// so underscore/hyphen/camelCase identifiers like `purchase_button` or `purchaseButton` are ALWAYS caught!
// All 5 combined (`purchase | ranked | delete | quit | close`) are 41 chars (< 45 chars).
const CANONICAL_RISK_CATEGORIES: ReadonlyArray<{ canonical: string, pattern: RegExp }> = [
  {
    canonical: 'purchase',
    pattern: /(?<![a-z0-9])(?:purchase|buy|pay|checkout|shop|store|sell|trade|spend|gem|diamond|top[\s_-]*up)(?![a-z0-9])|充值|购买|支付|課金|購入/iu,
  },
  {
    canonical: 'ranked',
    pattern: /(?<![a-z0-9])(?:rank|ranked|matchmaking|pvp|online[\s_-]*match)(?![a-z0-9])|排位|匹配|ランクマッチ/iu,
  },
  {
    canonical: 'delete',
    pattern: /(?<![a-z0-9])(?:delete|remove|erase|discard|destroy|overwrite|reset|clear|abandon|forfeit|surrender|concede|new[\s_-]*game|restart)(?![a-z0-9])|删除|重置|投降|放弃|重开|削除|リセット/iu,
  },
  {
    canonical: 'quit',
    pattern: /(?<![a-z0-9])(?:quit|exit|leave|logout|sign[\s_-]*out)(?![a-z0-9])|退出|离开|終了/iu,
  },
  {
    canonical: 'close',
    pattern: /(?<![a-z0-9])(?:close|dismiss|cancel|back|return)(?![a-z0-9])|关闭|取消|戻る|閉じる/iu,
  },
]

/**
 * Validates that an open-vocabulary vision endpoint strictly targets a loopback
 * (`127.0.0.1`, `localhost`, `::1`) or RFC1918 private LAN host (`10.x`, `172.16-31.x`,
 * `192.168.x`) over `http:` / `https:` with no embedded credentials.
 */
export function isAllowedOpenVocabVisionEndpoint(rawUrl: string): boolean {
  return isAllowedExternalDetectorEndpoint(rawUrl)
}

function tryParseOrigin(rawUrl: string | undefined): string | undefined {
  if (!rawUrl || !rawUrl.trim())
    return undefined
  try {
    return new URL(rawUrl.trim()).origin
  }
  catch {
    return undefined
  }
}

function resolvePredictEndpoint(baseUrl: string, suffix: '/dino/predict' | '/sam3/predict'): string {
  const trimmed = baseUrl.trim().replace(/\/+$/, '')
  if (trimmed.toLowerCase().endsWith(suffix))
    return trimmed
  return `${trimmed}${suffix}`
}

/**
 * Resolves `X-API-Key` strictly bound to the exact configured service origin (`P1-2`):
 * - Explicit single-call `params.apiKey` always applies to that call.
 * - Configured `config.apiKey` or `process.env.AIRI_VISION_API_KEY` is ONLY attached when
 *   the actual request URL's exact `origin` (scheme + host + port) matches the configured
 *   base URL origin (or matching `AIRI_VISION_*_URL` env origin when no base URL was preconfigured).
 * - Loopback cross-port inheritance is strictly disallowed.
 */
function resolveOriginBoundApiKey(params: {
  requestUrl: string
  explicitCallKey?: string
  configKey?: string
  configuredTrustedOrigin?: string
  envTrustedOrigin?: string
  hasAnyConfiguredBaseUrl: boolean
}): string | undefined {
  const callKey = (params.explicitCallKey ?? '').trim()
  if (callKey.length > 0)
    return callKey

  const defaultKey = (params.configKey ?? process.env.AIRI_VISION_API_KEY ?? '').trim()
  if (defaultKey.length === 0)
    return undefined

  const reqOrigin = tryParseOrigin(params.requestUrl)
  if (!reqOrigin)
    return undefined

  if (params.configuredTrustedOrigin) {
    return reqOrigin === params.configuredTrustedOrigin ? defaultKey : undefined
  }

  if (params.hasAnyConfiguredBaseUrl)
    return undefined

  if (params.envTrustedOrigin && reqOrigin === params.envTrustedOrigin)
    return defaultKey

  return undefined
}

/**
 * Enforces `HARD_MAX_RESPONSE_BYTES` (`512 KiB`) as an unbypassable ceiling (`P0-3`).
 */
export function resolveBoundedMaxResponseBytes(requested?: number): number {
  if (typeof requested !== 'number' || !Number.isFinite(requested) || requested <= 0)
    return HARD_MAX_RESPONSE_BYTES
  return Math.min(HARD_MAX_RESPONSE_BYTES, Math.max(1, Math.trunc(requested)))
}

function encodeImageDataUri(pngBuffer?: Buffer, imageBase64?: string): string | undefined {
  if (imageBase64 && imageBase64.trim().length > 0) {
    const trimmed = imageBase64.trim()
    if (trimmed.startsWith('data:image/'))
      return trimmed
    return `data:image/png;base64,${trimmed}`
  }
  if (pngBuffer && pngBuffer.length > 0)
    return `data:image/png;base64,${pngBuffer.toString('base64')}`
  return undefined
}

function extractCanonicalRiskRepresentatives(text: string): string[] {
  // Split camelCase boundaries (`purchaseButton` -> `purchase Button`) so non-alphanumeric regexes catch every token (`P0-02`)
  const segmented = text
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
  const hits: string[] = []
  for (const cat of CANONICAL_RISK_CATEGORIES) {
    if (cat.pattern.test(segmented))
      hits.push(cat.canonical)
  }
  return hits
}

/**
 * Sanitizes a single phrase while guaranteeing that every matched risk category is
 * promoted to the front as its compact canonical representative (`<= 41` chars total)
 * BEFORE clamping to `MAX_PHRASE_CHARS` (120) (`P0-1b`).
 */
export function sanitizeOpenVocabPhrase(raw: unknown, maxChars = MAX_PHRASE_CHARS): string {
  if (typeof raw !== 'string')
    return ''
  const cleaned = raw
    .replace(/#i(\d+)/gi, '#idx$1')
    .replace(/\s+/g, ' ')
    .trim()
  if (!cleaned)
    return ''
  if (cleaned.length <= maxChars)
    return cleaned

  const canonicalRisks = extractCanonicalRiskRepresentatives(cleaned)
  if (canonicalRisks.length === 0)
    return cleaned.slice(0, maxChars).trim()

  const prefix = canonicalRisks.join(' | ')
  if (prefix.length >= maxChars)
    return prefix.slice(0, maxChars).trim()

  const combined = `${prefix} | ${cleaned}`
  return combined.slice(0, maxChars).trim()
}

/**
 * Formats merged detection phrases into a bounded label (default 120 chars) while
 * ensuring all hit risk categories (mapped to at most 5 canonical terms, `< 45` chars)
 * are front-loaded and mathematically impossible to lose under truncation (`P0-1b`).
 */
export function formatRiskPreservingLabel(phrases: readonly string[], maxChars = MAX_PHRASE_CHARS): string {
  const cleanPhrases = phrases.map(p => sanitizeOpenVocabPhrase(p, maxChars)).filter(Boolean)
  if (cleanPhrases.length === 0)
    return 'visual target'

  const joined = cleanPhrases.join(' | ')
  if (joined.length <= maxChars)
    return joined

  const canonicalRisks = extractCanonicalRiskRepresentatives(joined)
  if (canonicalRisks.length === 0)
    return joined.slice(0, maxChars).trim()

  const riskFront = canonicalRisks.join(' | ')
  if (riskFront.length >= maxChars)
    return riskFront.slice(0, maxChars).trim()

  const combined = `${riskFront} | ${joined}`
  return combined.slice(0, maxChars).trim()
}

function isDisabledEntry(rawDisabled: unknown): boolean {
  if (rawDisabled === true)
    return true
  if (typeof rawDisabled === 'string' && rawDisabled.trim().toLowerCase() === 'true')
    return true
  return false
}

/**
 * Validates, optionally denormalizes according to explicit `coordinateUnit` (default `'pixel'`, `P1-1`),
 * clamps to `[0..width] x [0..height]`, and enforces the `>= 50%` retained-area and `>= 12px` side-length invariants.
 */
export function normalizeAndClampOpenVocabBox(
  rawBox: unknown,
  viewport: { width: number, height: number },
  options: {
    coordinateUnit?: OpenVocabBoxCoordinateUnit
  } = {},
): AtomicElementBBox | undefined {
  if (!Array.isArray(rawBox) || rawBox.length !== 4)
    return undefined
  if (!rawBox.every((v): v is number => typeof v === 'number' && Number.isFinite(v)))
    return undefined

  const viewW = Math.round(viewport.width)
  const viewH = Math.round(viewport.height)
  if (!Number.isFinite(viewW) || !Number.isFinite(viewH) || viewW < MIN_CLAMPED_SIDE_PX || viewH < MIN_CLAMPED_SIDE_PX)
    return undefined

  let [x1, y1, x2, y2] = rawBox
  // Reject reversed or zero-area boxes strictly BEFORE any normalization or clamping
  if (x2 <= x1 || y2 <= y1)
    return undefined

  const unit = options.coordinateUnit ?? 'pixel'
  const shouldDenormalize = unit === 'normalized'
    || (unit === 'auto' && x1 >= -0.5 && y1 >= -0.5 && x2 <= 1.5 && y2 <= 1.5)

  if (shouldDenormalize) {
    x1 *= viewW
    x2 *= viewW
    y1 *= viewH
    y2 *= viewH
  }

  const rawArea = (x2 - x1) * (y2 - y1)
  if (!Number.isFinite(rawArea) || rawArea <= 0)
    return undefined

  const cx1 = Math.max(0, Math.min(viewW, x1))
  const cy1 = Math.max(0, Math.min(viewH, y1))
  const cx2 = Math.max(0, Math.min(viewW, x2))
  const cy2 = Math.max(0, Math.min(viewH, y2))
  if (cx2 <= cx1 || cy2 <= cy1)
    return undefined

  const clampedArea = (cx2 - cx1) * (cy2 - cy1)
  if (clampedArea / rawArea < MIN_CLAMPED_AREA_RATIO)
    return undefined

  const bx = Math.round(cx1)
  const by = Math.round(cy1)
  const bw = Math.round(cx2) - bx
  const bh = Math.round(cy2) - by
  if (bw < MIN_CLAMPED_SIDE_PX || bh < MIN_CLAMPED_SIDE_PX)
    return undefined

  return { x: bx, y: by, width: bw, height: bh }
}

/**
 * Strictly transitive deterministic ordering:
 * `score` desc -> `y` asc -> `x` asc -> `width * height` asc -> primary phrase asc.
 */
export function compareOpenVocabCandidatesDeterministic(
  a: Pick<InternalCandidate, 'bbox' | 'score' | 'phrases'>,
  b: Pick<InternalCandidate, 'bbox' | 'score' | 'phrases'>,
): number {
  if (b.score !== a.score)
    return b.score - a.score
  if (a.bbox.y !== b.bbox.y)
    return a.bbox.y - b.bbox.y
  if (a.bbox.x !== b.bbox.x)
    return a.bbox.x - b.bbox.x
  const areaDiff = a.bbox.width * a.bbox.height - b.bbox.width * b.bbox.height
  if (areaDiff !== 0)
    return areaDiff
  const phraseA = a.phrases[0] ?? ''
  const phraseB = b.phrases[0] ?? ''
  return phraseA < phraseB ? -1 : (phraseA > phraseB ? 1 : 0)
}

function mergePhrasesPreservingOrder(target: readonly string[], incoming: readonly string[]): string[] {
  const merged = [...target]
  for (const raw of incoming) {
    const clean = sanitizeOpenVocabPhrase(raw)
    if (clean && !merged.includes(clean))
      merged.push(clean)
  }
  return merged
}

function getRoundedBBoxCenter(box: AtomicElementBBox): { cx: number, cy: number } {
  return {
    cx: Math.round(box.x + box.width / 2),
    cy: Math.round(box.y + box.height / 2),
  }
}

function isCenterInsideBBox(cx: number, cy: number, box: AtomicElementBBox): boolean {
  return cx >= box.x && cx <= box.x + box.width && cy >= box.y && cy <= box.y + box.height
}

function isBBoxContainedWithin(inner: AtomicElementBBox, outer: AtomicElementBBox): boolean {
  return (
    inner.x >= outer.x
    && inner.y >= outer.y
    && inner.x + inner.width <= outer.x + outer.width
    && inner.y + inner.height <= outer.y + outer.height
  )
}

function appendNonContainedGuardBBoxes(
  primaryBBox: AtomicElementBBox,
  existingGuards: readonly AtomicElementBBox[] | undefined,
  extras: readonly AtomicElementBBox[],
): AtomicElementBBox[] | undefined {
  const out: AtomicElementBBox[] = existingGuards ? existingGuards.map(b => ({ ...b })) : []
  for (const box of extras) {
    if (box.width <= 0 || box.height <= 0)
      continue
    if (isBBoxContainedWithin(box, primaryBBox))
      continue
    if (out.some(g => isBBoxContainedWithin(box, g)))
      continue
    out.push({ ...box })
  }
  return out.length > 0 ? out : undefined
}

/**
 * Post-NMS full-raw resweep (`P0-1`, `P0-01`, `M12-2.2` guardBBoxes preservation):
 * Uses rounded click centers (`Math.round(box.x + box.width / 2)`) matching `surface.ts`
 * pointer dispatch semantics so odd-width boxes never suffer 0.5px boundary misses.
 */
function resweepRawPhrasesOntoSurvivors(
  survivors: InternalCandidate[],
  allRawCandidates: readonly InternalCandidate[],
  nmsIouThreshold: number,
): InternalCandidate[] {
  const effectiveThreshold = Math.max(0.05, Math.min(0.99, nmsIouThreshold))

  return survivors.map((survivor) => {
    const { cx: survCx, cy: survCy } = getRoundedBBoxCenter(survivor.bbox)
    let mergedPhrases = [...survivor.phrases]
    let mergedGuards = survivor.guardBBoxes ? survivor.guardBBoxes.map(b => ({ ...b })) : undefined

    for (const raw of allRawCandidates) {
      if (raw.phrases.length === 0)
        continue
      const iou = computeBBoxIoU(survivor.bbox, raw.bbox)
      const { cx: rawCx, cy: rawCy } = getRoundedBBoxCenter(raw.bbox)
      const survivorInRaw = isCenterInsideBBox(survCx, survCy, raw.bbox)
      const rawInSurvivor = isCenterInsideBBox(rawCx, rawCy, survivor.bbox) && iou >= 0.15

      if (iou >= effectiveThreshold || survivorInRaw || rawInSurvivor) {
        mergedPhrases = mergePhrasesPreservingOrder(mergedPhrases, raw.phrases)
        mergedGuards = appendNonContainedGuardBBoxes(
          survivor.bbox,
          mergedGuards,
          [raw.bbox, ...(raw.guardBBoxes ?? [])],
        )
      }
    }

    return {
      ...survivor,
      phrases: mergedPhrases,
      ...(mergedGuards ? { guardBBoxes: mergedGuards } : {}),
    }
  })
}

/**
 * Deterministic IoU NMS followed by full-raw resweep (`P0-1`), guaranteeing that no
 * overlapping candidate's risk phrase or spatial protection region (`guardBBoxes`) can ever be lost.
 */
function runDeterministicOpenVocabNms(
  candidates: readonly InternalCandidate[],
  iouThreshold: number,
  rawPoolForResweep?: readonly InternalCandidate[],
): InternalCandidate[] {
  const sorted = candidates
    .map(c => ({
      ...c,
      phrases: mergePhrasesPreservingOrder([], c.phrases),
      ...(c.guardBBoxes ? { guardBBoxes: c.guardBBoxes.map(b => ({ ...b })) } : {}),
    }))
    .sort(compareOpenVocabCandidatesDeterministic)

  const kept: InternalCandidate[] = []
  const effectiveThreshold = Math.max(0.05, Math.min(0.99, iouThreshold))

  for (const det of sorted) {
    const overlappingIndices: number[] = []
    for (let i = 0; i < kept.length; i++) {
      if (computeBBoxIoU(kept[i]!.bbox, det.bbox) >= effectiveThreshold)
        overlappingIndices.push(i)
    }

    if (overlappingIndices.length > 0) {
      for (const idx of overlappingIndices) {
        const survivor = kept[idx]!
        survivor.phrases = mergePhrasesPreservingOrder(survivor.phrases, det.phrases)
        const nextGuards = appendNonContainedGuardBBoxes(
          survivor.bbox,
          survivor.guardBBoxes,
          [det.bbox, ...(det.guardBBoxes ?? [])],
        )
        if (nextGuards)
          survivor.guardBBoxes = nextGuards
      }
      continue
    }

    kept.push(det)
  }

  const reswept = resweepRawPhrasesOntoSurvivors(
    kept,
    rawPoolForResweep && rawPoolForResweep.length > 0 ? rawPoolForResweep : sorted,
    effectiveThreshold,
  )
  return reswept.sort(compareOpenVocabCandidatesDeterministic)
}

async function cancelResponseBodySafely(res: Response): Promise<void> {
  try {
    await res.body?.cancel()
  }
  catch {
    // Ignore cancellation errors on already-closed streams
  }
}

async function readBoundedJsonStream(
  res: Response,
  maxBytes: number,
): Promise<{ ok: true, data: unknown } | { ok: false, reason: 'response_too_large' | 'unstreamable_response_body' | 'invalid_json' }> {
  const effectiveMaxBytes = resolveBoundedMaxResponseBytes(maxBytes)

  const declaredLen = res.headers?.get?.('content-length')
  if (declaredLen !== null && declaredLen !== undefined) {
    const parsedLen = Number(declaredLen)
    if (!Number.isFinite(parsedLen) || parsedLen < 0 || parsedLen > effectiveMaxBytes) {
      await cancelResponseBodySafely(res)
      return { ok: false, reason: 'response_too_large' }
    }
  }

  // `P0-3`: NEVER fall back to unbounded `await res.text()`; strictly require a readable byte stream!
  if (!res.body || typeof res.body.getReader !== 'function') {
    await cancelResponseBodySafely(res)
    return { ok: false, reason: 'unstreamable_response_body' }
  }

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
      if (totalBytes > effectiveMaxBytes) {
        await reader.cancel().catch(() => {})
        return { ok: false, reason: 'response_too_large' }
      }
      chunks.push(value)
    }
  }
  finally {
    reader.releaseLock()
  }

  const text = Buffer.concat(chunks.map(c => Buffer.from(c.buffer, c.byteOffset, c.byteLength))).toString('utf8')
  try {
    return { ok: true, data: JSON.parse(text) as unknown }
  }
  catch {
    return { ok: false, reason: 'invalid_json' }
  }
}

async function postBoundedLanJson(params: {
  url: string
  body: Record<string, unknown>
  apiKey?: string
  timeoutMs: number
  maxResponseBytes: number
  fetchImpl: typeof fetch
}): Promise<SafeJsonFetchResult> {
  const startedAt = Date.now()
  if (!isAllowedOpenVocabVisionEndpoint(params.url)) {
    return {
      ok: false,
      latencyMs: 0,
      rejectedReason: 'ssrf_disallowed_endpoint',
    }
  }

  const controller = new AbortController()
  const timeoutMs = Math.max(100, Math.trunc(params.timeoutMs))
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  const headers: Record<string, string> = {
    'content-type': 'application/json',
  }
  if (params.apiKey)
    headers['X-API-Key'] = params.apiKey

  try {
    const res = await params.fetchImpl(params.url, {
      method: 'POST',
      headers,
      redirect: 'error',
      body: JSON.stringify(params.body),
      signal: controller.signal,
    })

    if (res.status >= 300 && res.status < 400) {
      await cancelResponseBodySafely(res)
      return {
        ok: false,
        latencyMs: Date.now() - startedAt,
        rejectedReason: 'redirect_rejected',
      }
    }
    if (!res.ok) {
      // `P1-3`: Actively cancel response body on non-2xx so underlying sockets are released promptly
      await cancelResponseBodySafely(res)
      return {
        ok: false,
        latencyMs: Date.now() - startedAt,
        rejectedReason: `http_${res.status}`,
      }
    }

    const parsed = await readBoundedJsonStream(res, params.maxResponseBytes)
    if (!parsed.ok) {
      return {
        ok: false,
        latencyMs: Date.now() - startedAt,
        rejectedReason: parsed.reason,
      }
    }

    return {
      ok: true,
      data: parsed.data,
      latencyMs: Date.now() - startedAt,
    }
  }
  catch (err) {
    const name = err instanceof Error ? err.name : ''
    const cause = (err && typeof err === 'object' && 'cause' in err)
      ? (err as { cause?: unknown }).cause
      : undefined
    const causeText = cause instanceof Error ? cause.message : String(cause ?? '')
    const message = `${err instanceof Error ? err.message : String(err)} ${causeText}`.toLowerCase()
    const isRedirect = message.includes('redirect')
    const isAbort = name === 'AbortError' || controller.signal.aborted
    return {
      ok: false,
      latencyMs: Date.now() - startedAt,
      rejectedReason: isRedirect ? 'redirect_rejected' : (isAbort ? 'timeout' : 'network_error'),
    }
  }
  finally {
    clearTimeout(timer)
  }
}

/**
 * Collects and sanitizes ALL valid string label fields (`phrase` and `label`) from a
 * single detection/prediction entry (`P0-1`), preventing a generic `phrase` from masking
 * a risk-bearing `label` on the same entry.
 */
function collectEntryLabelPhrases(entry: { phrase?: unknown, label?: unknown }): string[] {
  const collected: string[] = []
  for (const rawField of [entry.phrase, entry.label]) {
    if (typeof rawField !== 'string')
      continue
    const clean = sanitizeOpenVocabPhrase(rawField)
    if (clean && !collected.includes(clean))
      collected.push(clean)
  }
  return collected
}

function hasMalformedExplicitLabelField(entry: { phrase?: unknown, label?: unknown }): boolean {
  for (const key of ['phrase', 'label'] as const) {
    if (!Object.prototype.hasOwnProperty.call(entry, key))
      continue
    const val = entry[key]
    if (val === undefined)
      continue
    if (typeof val !== 'string' || sanitizeOpenVocabPhrase(val).length === 0)
      return true
  }
  return false
}

function parseGroundingDinoResponse(
  rawJson: unknown,
  viewport: { width: number, height: number },
  fallbackPhrase: string,
  coordinateUnit: OpenVocabBoxCoordinateUnit,
): { rawCount: number, candidates: InternalCandidate[], rejectedReason?: string } {
  if (!rawJson || typeof rawJson !== 'object' || Array.isArray(rawJson))
    return { rawCount: 0, candidates: [], rejectedReason: 'malformed_response_schema' }
  const payload = rawJson as { detections?: unknown, error?: unknown }
  // `P1-01`: Distinguish valid empty `detections: []` from HTTP 200 error payloads or missing array field
  if (
    (payload.error !== undefined && payload.error !== null && payload.error !== '')
    || !Array.isArray(payload.detections)
  ) {
    return { rawCount: 0, candidates: [], rejectedReason: 'malformed_response_schema' }
  }

  // `P0-1a`: Never silently truncate before risk resweep — reject oversized payloads cleanly at hard ceiling!
  if (payload.detections.length > MAX_ALLOWED_RAW_ENTRIES)
    return { rawCount: payload.detections.length, candidates: [], rejectedReason: 'too_many_raw_detections' }

  const candidates: InternalCandidate[] = []
  let wellFormedEntryCount = 0

  for (const rawEntry of payload.detections) {
    if (!rawEntry || typeof rawEntry !== 'object' || Array.isArray(rawEntry))
      continue
    const entry = rawEntry as {
      box?: unknown
      bbox?: unknown
      box_normalized?: unknown
      score?: unknown
      phrase?: unknown
      label?: unknown
      disabled?: unknown
    }
    if (entry.score !== undefined && (typeof entry.score !== 'number' || !Number.isFinite(entry.score)))
      continue
    const hasExplicitPixelBox = entry.box !== undefined || entry.bbox !== undefined
    const bbox = hasExplicitPixelBox
      ? normalizeAndClampOpenVocabBox(entry.box ?? entry.bbox, viewport, { coordinateUnit })
      : normalizeAndClampOpenVocabBox(entry.box_normalized, viewport, { coordinateUnit: 'normalized' })
    if (!bbox)
      continue
    if (hasMalformedExplicitLabelField(entry))
      continue
    const entryPhrases = collectEntryLabelPhrases(entry)
    // `M12-2.2 P1-04`: Increment `wellFormedEntryCount` ONLY AFTER full clamped in-viewport `bbox`
    // AND non-empty `phrase`/`label` validation so all-offscreen / unlabelled payloads never pass as healthy empty frames!
    if (entryPhrases.length === 0)
      continue
    wellFormedEntryCount += 1
    if (isDisabledEntry(entry.disabled))
      continue

    const score = typeof entry.score === 'number' ? Math.max(0, Math.min(1, entry.score)) : 0.5
    const fallback = sanitizeOpenVocabPhrase(fallbackPhrase)
    candidates.push({
      bbox,
      score,
      phrases: entryPhrases.length > 0 ? entryPhrases : (fallback ? [fallback] : []),
      sourceStage: 'dino',
    })
  }

  // `M12-2.1 P1-04`: Non-empty array where 100% of entries lack a valid numeric box (`{"detections":[{}]}`)
  // is a malformed payload and MUST emit `rejectedReason` so exact-frame caches are never poisoned!
  if (payload.detections.length > 0 && wellFormedEntryCount === 0)
    return { rawCount: payload.detections.length, candidates: [], rejectedReason: 'malformed_detection_entries' }

  return { rawCount: payload.detections.length, candidates }
}

function parseEfficientSam3Response(
  rawJson: unknown,
  viewport: { width: number, height: number },
  coordinateUnit: OpenVocabBoxCoordinateUnit,
  options: {
    dinoCandidatesForInheritance?: readonly InternalCandidate[]
    singleClassPromptFallback?: string
  } = {},
): { rawCount: number, candidates: InternalCandidate[], rejectedReason?: string } {
  if (!rawJson || typeof rawJson !== 'object' || Array.isArray(rawJson))
    return { rawCount: 0, candidates: [], rejectedReason: 'malformed_response_schema' }
  const payload = rawJson as { predictions?: unknown, error?: unknown }
  // `P1-01`: Distinguish valid empty `predictions: []` from HTTP 200 error payloads or missing array field
  if (
    (payload.error !== undefined && payload.error !== null && payload.error !== '')
    || !Array.isArray(payload.predictions)
  ) {
    return { rawCount: 0, candidates: [], rejectedReason: 'malformed_response_schema' }
  }

  // `P0-1a`: Never silently truncate before risk resweep — reject oversized payloads cleanly at hard ceiling!
  if (payload.predictions.length > MAX_ALLOWED_RAW_ENTRIES)
    return { rawCount: payload.predictions.length, candidates: [], rejectedReason: 'too_many_raw_detections' }

  const candidates: InternalCandidate[] = []
  let wellFormedEntryCount = 0

  for (const rawEntry of payload.predictions) {
    if (!rawEntry || typeof rawEntry !== 'object' || Array.isArray(rawEntry))
      continue
    const entry = rawEntry as {
      box?: unknown
      bbox?: unknown
      box_normalized?: unknown
      score?: unknown
      phrase?: unknown
      label?: unknown
      disabled?: unknown
    }
    if (entry.score !== undefined && (typeof entry.score !== 'number' || !Number.isFinite(entry.score)))
      continue
    const hasExplicitPixelBox = entry.box !== undefined || entry.bbox !== undefined
    const bbox = hasExplicitPixelBox
      ? normalizeAndClampOpenVocabBox(entry.box ?? entry.bbox, viewport, { coordinateUnit })
      : normalizeAndClampOpenVocabBox(entry.box_normalized, viewport, { coordinateUnit: 'normalized' })
    if (!bbox)
      continue
    // `M12-2.3 P1-04` + `M12-2.4` + `M12-2.5 P1-04`: Validate explicit `phrase`/`label` fields AND per-box label inheritance
    // STRICTLY BEFORE `wellFormedEntryCount += 1` and BEFORE `isDisabledEntry(entry.disabled)`!
    // 1. Explicit empty/non-string `label`/`phrase` (`{"box":[10,10,50,50],"label":""}`) ALWAYS fails closed;
    // 2. Native single-stage `EfficientSAM3` inherits a validated single-class `prompt` (`singleClassPromptFallback`);
    // 3. Two-stage `dino_then_sam3` unlabelled boxes count as well-formed ONLY when geometrically matching a labelled DINO candidate (`IoU >= 0.15` or center inside DINO), so disjoint `disabled: true` boxes can never inflate `wellFormedEntryCount`!
    if (hasMalformedExplicitLabelField(entry))
      continue
    let entryPhrases = collectEntryLabelPhrases(entry)
    if (entryPhrases.length === 0 && options.singleClassPromptFallback)
      entryPhrases = [options.singleClassPromptFallback]
    if (entryPhrases.length === 0) {
      const { cx, cy } = getRoundedBBoxCenter(bbox)
      const matchesDino = Boolean(
        options.dinoCandidatesForInheritance?.some(
          d => computeBBoxIoU(bbox, d.bbox) >= 0.15 || isCenterInsideBBox(cx, cy, d.bbox),
        ),
      )
      if (!matchesDino)
        continue
    }
    wellFormedEntryCount += 1
    if (isDisabledEntry(entry.disabled))
      continue

    const score = typeof entry.score === 'number' ? Math.max(0, Math.min(1, entry.score)) : 0.5
    candidates.push({
      bbox,
      score,
      phrases: entryPhrases,
      sourceStage: 'sam3',
    })
  }

  if (payload.predictions.length > 0 && wellFormedEntryCount === 0)
    return { rawCount: payload.predictions.length, candidates: [], rejectedReason: 'malformed_detection_entries' }

  return { rawCount: payload.predictions.length, candidates }
}

function fuseDinoAndSam3Candidates(
  dinoCandidates: readonly InternalCandidate[],
  samCandidates: readonly InternalCandidate[],
  fallbackPhrase: string,
): InternalCandidate[] {
  const cleanFallback = sanitizeOpenVocabPhrase(fallbackPhrase)
  if (samCandidates.length === 0)
    return [...dinoCandidates]
  if (dinoCandidates.length === 0) {
    return samCandidates.map(s => ({
      ...s,
      phrases: s.phrases.length > 0 ? s.phrases : (cleanFallback ? [cleanFallback] : []),
    }))
  }

  const matchedDinoIndices = new Set<number>()
  const fused: InternalCandidate[] = []

  for (const sam of samCandidates) {
    const { cx: samCx, cy: samCy } = getRoundedBBoxCenter(sam.bbox)
    let inheritedPhrases: string[] = []
    let inheritedGuards: AtomicElementBBox[] | undefined = sam.guardBBoxes
      ? sam.guardBBoxes.map(b => ({ ...b }))
      : undefined
    let bestOverlapScore = 0
    let matchedAny = false

    for (let i = 0; i < dinoCandidates.length; i++) {
      const dino = dinoCandidates[i]!
      const iou = computeBBoxIoU(sam.bbox, dino.bbox)
      const centerInsideDino = isCenterInsideBBox(samCx, samCy, dino.bbox)
      if (iou >= 0.15 || centerInsideDino) {
        matchedAny = true
        matchedDinoIndices.add(i)
        inheritedPhrases = mergePhrasesPreservingOrder(inheritedPhrases, dino.phrases)
        // `M12-2.2`: Retain matched DINO `bbox` in `guardBBoxes` whenever SAM3 refines to a tighter inner mask!
        inheritedGuards = appendNonContainedGuardBBoxes(
          sam.bbox,
          inheritedGuards,
          [dino.bbox, ...(dino.guardBBoxes ?? [])],
        )
        if (dino.score > bestOverlapScore)
          bestOverlapScore = dino.score
      }
    }

    if (matchedAny) {
      const combinedPhrases = mergePhrasesPreservingOrder(inheritedPhrases, sam.phrases)
      fused.push({
        bbox: sam.bbox,
        ...(inheritedGuards ? { guardBBoxes: inheritedGuards } : {}),
        score: Math.max(sam.score, bestOverlapScore),
        phrases: combinedPhrases.length > 0 ? combinedPhrases : (cleanFallback ? [cleanFallback] : []),
        sourceStage: 'dino+sam3',
      })
    }
    else if (sam.phrases.length > 0) {
      fused.push({
        ...sam,
        phrases: sam.phrases,
      })
    }
  }

  for (let i = 0; i < dinoCandidates.length; i++) {
    if (!matchedDinoIndices.has(i))
      fused.push(dinoCandidates[i]!)
  }

  return fused
}

function classifyZoneForBBox(bbox: AtomicElementBBox, viewport: { width: number, height: number }): string {
  const { cx, cy } = getRoundedBBoxCenter(bbox)
  const isCorner = (cx <= viewport.width * 0.16 || cx >= viewport.width * 0.84)
    && (cy <= viewport.height * 0.2 || cy >= viewport.height * 0.8)
  return isCorner ? 'hud' : 'choices'
}

/**
 * Converts normalized open-vocabulary detections into the external detector bridge
 * payload format consumed by `visual-icon-detector.ts`, preserving high-risk terms
 * at the front before enforcing the 120-char label ceiling (`P0-1`).
 */
export function toExternalDetectorBridgePayload(
  detections: readonly Pick<OpenVocabNormalizedDetection, 'bbox' | 'score' | 'phrases'>[],
): ExternalDetectorBridgePayload {
  return {
    detections: detections.map(det => ({
      bbox: [
        det.bbox.x,
        det.bbox.y,
        det.bbox.x + det.bbox.width,
        det.bbox.y + det.bbox.height,
      ],
      label: formatRiskPreservingLabel(det.phrases, MAX_PHRASE_CHARS),
      score: Math.max(0, Math.min(1, det.score)),
    })),
  }
}

/**
 * Converts normalized open-vocabulary detections into standard `AtomicUiElement[]`
 * with `source: 'detector'`, deterministic refs `ov1..ovN`, collision-free `entityId`s,
 * and risk-prioritized phrase retention in both `name` and `description` for `ConsequenceCommitPolicy` auditing.
 */
export function toOpenVocabAtomicUiElements(
  detections: readonly OpenVocabNormalizedDetection[],
  viewport: { width: number, height: number },
): AtomicUiElement[] {
  const elements: AtomicUiElement[] = detections.map((det) => {
    const label = formatRiskPreservingLabel(det.phrases, MAX_PHRASE_CHARS)
    const fullDescription = formatRiskPreservingLabel(det.phrases, 220)
    return {
      ref: det.id,
      source: 'detector',
      role: 'button',
      tag: 'open-vocab',
      name: label,
      description: `open-vocab:${det.sourceStage}:${fullDescription}`,
      disabled: false,
      bbox: det.bbox,
      ...(det.guardBBoxes && det.guardBBoxes.length > 0
        ? { guardBBoxes: det.guardBBoxes.map(b => ({ ...b })) }
        : {}),
      zone: classifyZoneForBBox(det.bbox, viewport),
    }
  })

  assignCollisionFreeSpatialEntityIds(elements)
  return elements
}

function resolveEffectiveMode(
  requested: OpenVocabVisionBackendMode | undefined,
  hasDino: boolean,
  hasSam: boolean,
): Exclude<OpenVocabVisionBackendMode, 'auto'> {
  if (requested && requested !== 'auto')
    return requested
  if (hasDino && hasSam)
    return 'dino_then_sam3'
  if (hasDino)
    return 'dino'
  return 'sam3'
}

/**
 * Pure-function open-vocabulary vision grounding runner supporting GroundingDINO,
 * EfficientSAM3, and two-stage GroundingDINO -> EfficientSAM3 `box_prompts` refinement.
 */
export async function groundOpenVocabVisualElements(
  params: GroundOpenVocabParams,
  config: OpenVocabVisionGrounderConfig = {},
): Promise<OpenVocabVisionGroundResult> {
  const dinoBaseUrl = (params.dinoBaseUrl ?? config.dinoBaseUrl ?? '').trim()
  const samBaseUrl = (params.samBaseUrl ?? config.samBaseUrl ?? '').trim()
  const effectiveMode = resolveEffectiveMode(params.mode, Boolean(dinoBaseUrl), Boolean(samBaseUrl))
  const fetchImpl = config.fetchImpl ?? globalThis.fetch
  const timeoutMs = params.timeoutMs ?? config.timeoutMs ?? DEFAULT_TIMEOUT_MS
  const maxResponseBytes = resolveBoundedMaxResponseBytes(params.maxResponseBytes ?? config.maxResponseBytes)
  const coordinateUnit: OpenVocabBoxCoordinateUnit = params.boxCoordinateUnit ?? config.boxCoordinateUnit ?? 'pixel'
  const boxThreshold = params.boxThreshold ?? config.defaultBoxThreshold ?? DEFAULT_BOX_THRESHOLD
  const textThreshold = params.textThreshold ?? config.defaultTextThreshold ?? DEFAULT_TEXT_THRESHOLD
  const samScoreThreshold = params.samScoreThreshold ?? config.defaultSamScoreThreshold ?? DEFAULT_SAM_SCORE_THRESHOLD
  const variant = params.variant ?? config.defaultVariant ?? 'tiny'
  const maxDetections = Math.max(1, Math.min(100, Math.trunc(params.maxDetections ?? config.defaultMaxDetections ?? DEFAULT_MAX_DETECTIONS)))
  const maxSamCandidates = Math.max(1, Math.min(64, Math.trunc(params.maxSamCandidates ?? config.defaultMaxSamCandidates ?? DEFAULT_MAX_SAM_CANDIDATES)))
  const nmsIoUThreshold = params.nmsIoUThreshold ?? config.defaultNmsIoUThreshold ?? DEFAULT_NMS_IOU_THRESHOLD

  const configuredDinoOrigin = tryParseOrigin(config.dinoBaseUrl)
  const configuredSamOrigin = tryParseOrigin(config.samBaseUrl)
  const hasAnyConfiguredBaseUrl = Boolean(configuredDinoOrigin || configuredSamOrigin)
  const envDinoOrigin = tryParseOrigin(process.env.AIRI_VISION_DINO_URL)
  const envSamOrigin = tryParseOrigin(process.env.AIRI_VISION_SAM3_URL)

  const emptyResult = (
    rejectedReason?: string,
    extra: Partial<Pick<OpenVocabVisionGroundTelemetry, 'dinoLatencyMs' | 'samLatencyMs' | 'dinoRawCount' | 'dinoAcceptedCount' | 'samRawCount'>> & {
      safetyAuditElements?: AtomicUiElement[]
    } = {},
  ): OpenVocabVisionGroundResult => ({
    elements: [],
    ...(extra.safetyAuditElements && extra.safetyAuditElements.length > 0
      ? { safetyAuditElements: extra.safetyAuditElements }
      : {}),
    externalDetections: { detections: [] },
    detections: [],
    telemetry: {
      mode: effectiveMode,
      ...(extra.dinoLatencyMs !== undefined ? { dinoLatencyMs: extra.dinoLatencyMs } : {}),
      ...(extra.samLatencyMs !== undefined ? { samLatencyMs: extra.samLatencyMs } : {}),
      dinoRawCount: extra.dinoRawCount ?? 0,
      dinoAcceptedCount: extra.dinoAcceptedCount ?? 0,
      samRawCount: extra.samRawCount ?? 0,
      samAcceptedCount: 0,
      ...(rejectedReason ? { rejectedReason } : {}),
    },
  })

  const prompt = params.prompt.trim()
  if (!prompt)
    return emptyResult('empty_prompt')

  const image = encodeImageDataUri(params.pngBuffer, params.imageBase64)
  if (!image)
    return emptyResult('missing_image')

  let rawDinoCandidates: InternalCandidate[] = []
  let dinoCandidates: InternalCandidate[] = []
  let samCandidates: InternalCandidate[] = []
  let dinoLatencyMs: number | undefined
  let samLatencyMs: number | undefined
  let dinoRawCount = 0
  let samRawCount = 0

  if (effectiveMode === 'dino' || effectiveMode === 'dino_then_sam3') {
    if (!dinoBaseUrl)
      return emptyResult('missing_dino_url')
    const dinoUrl = resolvePredictEndpoint(dinoBaseUrl, '/dino/predict')
    const dinoApiKey = resolveOriginBoundApiKey({
      requestUrl: dinoUrl,
      explicitCallKey: params.apiKey,
      configKey: config.apiKey,
      configuredTrustedOrigin: configuredDinoOrigin,
      envTrustedOrigin: envDinoOrigin,
      hasAnyConfiguredBaseUrl,
    })
    const dinoRes = await postBoundedLanJson({
      url: dinoUrl,
      body: {
        prompt,
        image,
        box_threshold: boxThreshold,
        text_threshold: textThreshold,
        variant,
        return_crops: false,
        max_detections: maxDetections,
      },
      apiKey: dinoApiKey,
      timeoutMs,
      maxResponseBytes,
      fetchImpl,
    })
    dinoLatencyMs = dinoRes.latencyMs
    if (!dinoRes.ok) {
      // `P1-A`: Fail-closed in BOTH `dino` and `dino_then_sam3` modes — never emit unlabelled SAM3 boxes after DINO failure/rejection!
      return emptyResult(dinoRes.rejectedReason, { dinoLatencyMs })
    }
    else {
      const parsed = parseGroundingDinoResponse(dinoRes.data, params.viewport, prompt, coordinateUnit)
      dinoRawCount = parsed.rawCount
      if (parsed.rejectedReason) {
        return emptyResult(parsed.rejectedReason, { dinoLatencyMs, dinoRawCount })
      }
      rawDinoCandidates = parsed.candidates
      dinoCandidates = runDeterministicOpenVocabNms(parsed.candidates, nmsIoUThreshold, rawDinoCandidates)
    }
  }

  if (effectiveMode === 'sam3' || effectiveMode === 'dino_then_sam3') {
    if (!samBaseUrl) {
      if (effectiveMode === 'sam3')
        return emptyResult('missing_sam_url')
    }
    else {
      const samUrl = resolvePredictEndpoint(samBaseUrl, '/sam3/predict')
      const samApiKey = resolveOriginBoundApiKey({
        requestUrl: samUrl,
        explicitCallKey: params.apiKey,
        configKey: config.apiKey,
        configuredTrustedOrigin: configuredSamOrigin,
        envTrustedOrigin: envSamOrigin,
        hasAnyConfiguredBaseUrl,
      })
      const derivedBoxPrompts: Array<{ box: [number, number, number, number], label: boolean }> = []
      if (params.boxPrompts && params.boxPrompts.length > 0) {
        for (const bp of params.boxPrompts) {
          const clamped = normalizeAndClampOpenVocabBox(bp.box, params.viewport, { coordinateUnit })
          if (clamped) {
            derivedBoxPrompts.push({
              box: [clamped.x, clamped.y, clamped.x + clamped.width, clamped.y + clamped.height],
              label: bp.label ?? true,
            })
          }
        }
      }
      else if (effectiveMode === 'dino_then_sam3' && dinoCandidates.length > 0) {
        for (const d of dinoCandidates.slice(0, maxSamCandidates)) {
          derivedBoxPrompts.push({
            box: [d.bbox.x, d.bbox.y, d.bbox.x + d.bbox.width, d.bbox.y + d.bbox.height],
            label: true,
          })
        }
      }

      const samBody: Record<string, unknown> = {
        prompt,
        image,
        score_threshold: samScoreThreshold,
        max_candidates: maxSamCandidates,
        return_masks: false,
        ...(derivedBoxPrompts.length > 0 ? { box_prompts: derivedBoxPrompts } : {}),
      }

      const buildVerifiedDinoSafetyAuditElements = (): AtomicUiElement[] | undefined => {
        if (dinoCandidates.length === 0)
          return undefined
        // `M12-2.6 P0-01`: NEVER truncate `dinoCandidates` by `maxDetections` (default 48) in safety-audit retention —
        // retain ALL validated `dinoCandidates` (`<= MAX_ALLOWED_RAW_ENTRIES = 512`) so tail risk boxes (#49+) are 100% preserved!
        const auditNormalized: OpenVocabNormalizedDetection[] = dinoCandidates.map((det, idx) => ({
          id: `ova${idx + 1}`,
          bbox: det.bbox,
          ...(det.guardBBoxes && det.guardBBoxes.length > 0
            ? { guardBBoxes: det.guardBBoxes.map(b => ({ ...b })) }
            : {}),
          score: det.score,
          phrases: det.phrases,
          sourceStage: det.sourceStage,
        }))
        return toOpenVocabAtomicUiElements(auditNormalized, params.viewport)
      }

      const samRes = await postBoundedLanJson({
        url: samUrl,
        body: samBody,
        apiKey: samApiKey,
        timeoutMs,
        maxResponseBytes,
        fetchImpl,
      })
      samLatencyMs = samRes.latencyMs
      if (!samRes.ok) {
        // `P0-01` + `M12-2.5 P0-01`: Fail-closed on SAM3 request/safety errors (`elements: []`, `rejectedReason` preserved),
        // while independently retaining Stage-1 verified DINO risk detections in `safetyAuditElements`!
        return emptyResult(samRes.rejectedReason, {
          dinoLatencyMs,
          samLatencyMs,
          dinoRawCount,
          dinoAcceptedCount: dinoCandidates.length,
          safetyAuditElements: buildVerifiedDinoSafetyAuditElements(),
        })
      }
      const singleClassPromptFallback = (effectiveMode === 'sam3' && !/[.,;|]/.test(prompt))
        ? (sanitizeOpenVocabPhrase(prompt) || undefined)
        : undefined
      const parsed = parseEfficientSam3Response(
        samRes.data,
        params.viewport,
        coordinateUnit,
        {
          dinoCandidatesForInheritance: effectiveMode === 'dino_then_sam3' ? dinoCandidates : undefined,
          singleClassPromptFallback,
        },
      )
      samRawCount = parsed.rawCount
      if (parsed.rejectedReason) {
        return emptyResult(parsed.rejectedReason, {
          dinoLatencyMs,
          samLatencyMs,
          dinoRawCount,
          dinoAcceptedCount: dinoCandidates.length,
          samRawCount,
          safetyAuditElements: buildVerifiedDinoSafetyAuditElements(),
        })
      }
      samCandidates = parsed.candidates
    }
  }

  const cleanPromptFallback = sanitizeOpenVocabPhrase(prompt)
  const combined = effectiveMode === 'dino_then_sam3'
    ? fuseDinoAndSam3Candidates(dinoCandidates, samCandidates, cleanPromptFallback)
    : (effectiveMode === 'dino' ? dinoCandidates : samCandidates)

  // `P0-1` + `M12-2.6 P0-01`: Final NMS with full-raw resweep across EVERY validated raw candidate from both stages;
  // interactive `elements` cap at `maxDetections`, while any overflow tail (`dedupedFull.slice(maxDetections)`) is retained in `safetyAuditElements`!
  const fullRawPool: InternalCandidate[] = [...rawDinoCandidates, ...samCandidates, ...combined]
  const dedupedFull = runDeterministicOpenVocabNms(combined, nmsIoUThreshold, fullRawPool)
  const deduped = dedupedFull.slice(0, maxDetections)
  const normalized: OpenVocabNormalizedDetection[] = deduped.map((det, idx) => ({
    id: `ov${idx + 1}`,
    bbox: det.bbox,
    ...(det.guardBBoxes && det.guardBBoxes.length > 0
      ? { guardBBoxes: det.guardBBoxes.map(b => ({ ...b })) }
      : {}),
    score: det.score,
    phrases: det.phrases,
    sourceStage: det.sourceStage,
  }))
  const overflowNormalized: OpenVocabNormalizedDetection[] = dedupedFull.slice(maxDetections).map((det, idx) => ({
    id: `ova${idx + 1}`,
    bbox: det.bbox,
    ...(det.guardBBoxes && det.guardBBoxes.length > 0
      ? { guardBBoxes: det.guardBBoxes.map(b => ({ ...b })) }
      : {}),
    score: det.score,
    phrases: det.phrases,
    sourceStage: det.sourceStage,
  }))
  const overflowSafetyAuditElements = overflowNormalized.length > 0
    ? toOpenVocabAtomicUiElements(overflowNormalized, params.viewport)
    : undefined

  const elements = toOpenVocabAtomicUiElements(normalized, params.viewport)
  const externalDetections = toExternalDetectorBridgePayload(normalized)

  return {
    elements,
    ...(overflowSafetyAuditElements ? { safetyAuditElements: overflowSafetyAuditElements } : {}),
    externalDetections,
    detections: normalized,
    telemetry: {
      mode: effectiveMode,
      ...(dinoLatencyMs !== undefined ? { dinoLatencyMs } : {}),
      ...(samLatencyMs !== undefined ? { samLatencyMs } : {}),
      dinoRawCount,
      dinoAcceptedCount: dinoCandidates.length,
      samRawCount,
      samAcceptedCount: samCandidates.length,
    },
  }
}

/**
 * Factory creating a reusable open-vocabulary visual grounder bound to default
 * LAN GroundingDINO / EfficientSAM3 endpoints and origin-locked credentials.
 */
export function createOpenVocabVisionGrounder(
  config: OpenVocabVisionGrounderConfig = {},
): OpenVocabVisionGrounder {
  return {
    ground: params => groundOpenVocabVisualElements(params, config),
  }
}
