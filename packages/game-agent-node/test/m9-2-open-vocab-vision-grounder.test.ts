import type { AddressInfo } from 'node:net'

import process from 'node:process'

import { Buffer } from 'node:buffer'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  checkActionConsequenceViolation,
  computeStableEntityId,
  DEFAULT_COMMON_UI_LEXICON,
} from '@proj-airi/game-agent-core'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { loadWorkspaceSharp } from '../src/drivers/image-utils'
import {
  compareOpenVocabCandidatesDeterministic,
  createOpenVocabVisionGrounder,
  formatRiskPreservingLabel,
  groundOpenVocabVisualElements,
  HARD_MAX_RESPONSE_BYTES,
  isAllowedOpenVocabVisionEndpoint,
  normalizeAndClampOpenVocabBox,
  resolveBoundedMaxResponseBytes,
  sanitizeOpenVocabPhrase,
  toExternalDetectorBridgePayload,
} from '../src/drivers/open-vocab-vision-grounder'

const SAMPLE_PNG_BUFFER = Buffer.from('fake-png-bytes-for-unit-test', 'utf8')
const VIEWPORT = { width: 1280, height: 720 }

function createStreamingJsonResponse(payload: unknown, init: { status?: number, headers?: Record<string, string> } = {}): Response {
  const encoded = new TextEncoder().encode(JSON.stringify(payload))
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      const mid = Math.ceil(encoded.byteLength / 2)
      controller.enqueue(encoded.subarray(0, mid))
      controller.enqueue(encoded.subarray(mid))
      controller.close()
    },
  })
  return new Response(stream, {
    status: init.status ?? 200,
    headers: {
      'content-type': 'application/json',
      ...init.headers,
    },
  })
}

afterEach(() => {
  vi.unstubAllEnvs()
})

describe('m9-2 open-vocab vision grounder (GroundingDINO + EfficientSAM3)', () => {
  it('parses GroundingDINO detections (pixel `box` & explicit `box_normalized`), injects origin-bound X-API-Key, filters disabled, and exports both AtomicUiElement[] and external bridge format', async () => {
    let capturedUrl = ''
    let capturedInit: RequestInit | undefined
    const mockFetch: typeof fetch = async (input, init) => {
      capturedUrl = String(input)
      capturedInit = init
      return createStreamingJsonResponse({
        detections: [
          { box_normalized: [0.05, 0.10, 0.25, 0.30], score: 0.91, phrase: 'confirm button' },
          { box: [600, 300, 680, 350], score: 0.84, phrase: 'close icon' },
          { box: [100, 100, 180, 160], score: 0.99, phrase: 'disabled button', disabled: true },
          { box: [200, 100, 280, 160], score: 0.95, phrase: 'disabled str button', disabled: 'true' },
        ],
      })
    }

    const grounder = createOpenVocabVisionGrounder({
      dinoBaseUrl: 'http://192.168.1.3:18081/',
      apiKey: 'unit-test-token-not-real',
      fetchImpl: mockFetch,
    })

    const result = await grounder.ground({
      prompt: 'confirm button . close icon',
      pngBuffer: SAMPLE_PNG_BUFFER,
      viewport: VIEWPORT,
      variant: 'tiny',
      boxThreshold: 0.35,
      textThreshold: 0.25,
      maxDetections: 16,
    })

    expect(capturedUrl).toBe('http://192.168.1.3:18081/dino/predict')
    expect(capturedInit?.redirect).toBe('error')
    expect((capturedInit?.headers as Record<string, string>)['X-API-Key']).toBe('unit-test-token-not-real')

    const sentBody = JSON.parse(String(capturedInit?.body)) as Record<string, unknown>
    expect(sentBody.prompt).toBe('confirm button . close icon')
    expect(sentBody.box_threshold).toBe(0.35)
    expect(sentBody.text_threshold).toBe(0.25)
    expect(sentBody.variant).toBe('tiny')
    expect(sentBody.return_crops).toBe(false)
    expect(sentBody.max_detections).toBe(16)
    expect(String(sentBody.image)).toContain('data:image/png;base64,')

    expect(result.elements).toHaveLength(2)
    expect(result.elements[0]).toMatchObject({
      ref: 'ov1',
      source: 'detector',
      name: 'confirm button',
      disabled: false,
      bbox: { x: 64, y: 72, width: 256, height: 144 },
    })
    expect(result.elements[0]!.description).toContain('confirm button')
    expect(result.elements[1]).toMatchObject({
      ref: 'ov2',
      source: 'detector',
      name: 'close icon',
      bbox: { x: 600, y: 300, width: 80, height: 50 },
    })
    expect(result.externalDetections).toEqual({
      detections: [
        { bbox: [64, 72, 320, 216], label: 'confirm button', score: 0.91 },
        { bbox: [600, 300, 680, 350], label: 'close icon', score: 0.84 },
      ],
    })
    expect(toExternalDetectorBridgePayload(result.detections)).toEqual(result.externalDetections)
  })

  it('p1-2: binds default/env X-API-Key strictly to exact configured origin (including port) and rejects loopback cross-port inheritance', async () => {
    vi.stubEnv('AIRI_VISION_API_KEY', 'env-fallback-test-token')
    vi.stubEnv('AIRI_VISION_DINO_URL', 'http://127.0.0.1:18081')
    const seenHeaders: Array<{ url: string, apiKey?: string }> = []
    const mockFetch: typeof fetch = async (input, init) => {
      seenHeaders.push({
        url: String(input),
        apiKey: (init?.headers as Record<string, string>)?.['X-API-Key'],
      })
      return createStreamingJsonResponse({ detections: [] })
    }

    // 1. Standalone call matching exact `AIRI_VISION_DINO_URL` origin inherits `AIRI_VISION_API_KEY`
    await groundOpenVocabVisualElements(
      {
        prompt: 'button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
      },
      { fetchImpl: mockFetch },
    )
    expect(seenHeaders[0]?.apiKey).toBe('env-fallback-test-token')

    // 2. Loopback DIFFERENT port (`127.0.0.1:19999`) MUST NOT inherit env `AIRI_VISION_API_KEY`!
    await groundOpenVocabVisualElements(
      {
        prompt: 'button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:19999',
      },
      { fetchImpl: mockFetch },
    )
    expect(seenHeaders[1]?.apiKey).toBeUndefined()

    // 3. Configured grounder sends configured/env key ONLY to its configured origin
    const grounder = createOpenVocabVisionGrounder({
      dinoBaseUrl: 'http://192.168.1.3:18081',
      apiKey: 'configured-origin-key',
      fetchImpl: mockFetch,
    })

    await grounder.ground({
      prompt: 'button',
      pngBuffer: SAMPLE_PNG_BUFFER,
      viewport: VIEWPORT,
    })
    expect(seenHeaders[2]?.apiKey).toBe('configured-origin-key')

    // 4. Single-call override to a DIFFERENT LAN host MUST NOT leak configured or env X-API-Key!
    await grounder.ground({
      prompt: 'button',
      pngBuffer: SAMPLE_PNG_BUFFER,
      viewport: VIEWPORT,
      dinoBaseUrl: 'http://192.168.1.99:18081',
    })
    expect(seenHeaders[3]?.url).toBe('http://192.168.1.99:18081/dino/predict')
    expect(seenHeaders[3]?.apiKey).toBeUndefined()

    // 5. Single-call override to a different LAN host WITH explicit per-call apiKey uses only that explicit key
    await grounder.ground({
      prompt: 'button',
      pngBuffer: SAMPLE_PNG_BUFFER,
      viewport: VIEWPORT,
      dinoBaseUrl: 'http://192.168.1.99:18081',
      apiKey: 'explicit-override-token',
    })
    expect(seenHeaders[4]?.apiKey).toBe('explicit-override-token')
  })

  it('p1-1: defaults to pixel coordinate unit (rejecting 1x1 pixel box [0,0,1,1]) while supporting explicit normalized coordinates and clamping edge boxes', () => {
    // Under default `pixel` unit, `[0, 0, 1, 1]` is a 1x1px box -> MUST be rejected (never scaled to full viewport!)
    expect(normalizeAndClampOpenVocabBox([0, 0, 1, 1], VIEWPORT)).toBeUndefined()
    expect(normalizeAndClampOpenVocabBox([0.05, 0.1, 0.25, 0.3], VIEWPORT)).toBeUndefined()

    // Slightly negative pixel edge box (>= 50% area retained, >= 12px)
    expect(normalizeAndClampOpenVocabBox([-4, 10, 44, 58], VIEWPORT)).toEqual({
      x: 0,
      y: 10,
      width: 44,
      height: 48,
    })

    // Explicit `normalized` unit scales [0..1] (including slightly negative edge box) cleanly
    expect(normalizeAndClampOpenVocabBox([0, 0, 1, 1], VIEWPORT, { coordinateUnit: 'normalized' })).toEqual({
      x: 0,
      y: 0,
      width: 1280,
      height: 720,
    })
    expect(normalizeAndClampOpenVocabBox([-0.02, 0.05, 0.2, 0.25], VIEWPORT, { coordinateUnit: 'normalized' })).toEqual({
      x: 0,
      y: 36,
      width: 256,
      height: 144,
    })

    // Out-of-bounds box with < 50% area inside viewport -> rejected
    expect(normalizeAndClampOpenVocabBox([-80, 10, 20, 60], VIEWPORT)).toBeUndefined()
    expect(normalizeAndClampOpenVocabBox([1260, 10, 1360, 60], VIEWPORT)).toBeUndefined()
    expect(normalizeAndClampOpenVocabBox([-0.3, 0.1, 0.1, 0.4], VIEWPORT, { coordinateUnit: 'normalized' })).toBeUndefined()

    // Too small after clamping (< 12px)
    expect(normalizeAndClampOpenVocabBox([100, 100, 111, 140], VIEWPORT)).toBeUndefined()
    expect(normalizeAndClampOpenVocabBox([100, 100, 140, 111], VIEWPORT)).toBeUndefined()

    // Reversed / zero-area boxes rejected BEFORE clamping
    expect(normalizeAndClampOpenVocabBox([200, 100, 100, 200], VIEWPORT)).toBeUndefined()
    expect(normalizeAndClampOpenVocabBox([100, 200, 200, 100], VIEWPORT)).toBeUndefined()
    expect(normalizeAndClampOpenVocabBox([100, 100, 100, 200], VIEWPORT)).toBeUndefined()

    // NaN / Infinity / non-number elements rejected
    expect(normalizeAndClampOpenVocabBox([Number.NaN, 10, 100, 100], VIEWPORT)).toBeUndefined()
    expect(normalizeAndClampOpenVocabBox([10, Number.POSITIVE_INFINITY, 100, 100], VIEWPORT)).toBeUndefined()
    expect(normalizeAndClampOpenVocabBox(['10', 10, 100, 100], VIEWPORT)).toBeUndefined()
    expect(normalizeAndClampOpenVocabBox([null, 10, 100, 100], VIEWPORT)).toBeUndefined()
  })

  it('p0-3 & p1-3: hard-caps maxResponseBytes at 512 KiB, rejects non-streamable bodies without res.text(), cancels streams on non-2xx/overflow, and enforces SSRF + redirect rules', async () => {
    // Hard cap validation against bypass inputs
    expect(resolveBoundedMaxResponseBytes(Number.POSITIVE_INFINITY)).toBe(HARD_MAX_RESPONSE_BYTES)
    expect(resolveBoundedMaxResponseBytes(Number.NaN)).toBe(HARD_MAX_RESPONSE_BYTES)
    expect(resolveBoundedMaxResponseBytes(-100)).toBe(HARD_MAX_RESPONSE_BYTES)
    expect(resolveBoundedMaxResponseBytes(0)).toBe(HARD_MAX_RESPONSE_BYTES)
    expect(resolveBoundedMaxResponseBytes(10_000_000)).toBe(HARD_MAX_RESPONSE_BYTES)
    expect(resolveBoundedMaxResponseBytes(64 * 1024)).toBe(64 * 1024)

    // Allowlist checks
    expect(isAllowedOpenVocabVisionEndpoint('http://127.0.0.1:18081/dino/predict')).toBe(true)
    expect(isAllowedOpenVocabVisionEndpoint('http://localhost:18080/sam3/predict')).toBe(true)
    expect(isAllowedOpenVocabVisionEndpoint('http://[::1]:18081/dino/predict')).toBe(true)
    expect(isAllowedOpenVocabVisionEndpoint('http://10.0.0.5:18081/dino/predict')).toBe(true)
    expect(isAllowedOpenVocabVisionEndpoint('http://172.16.4.2:18080/sam3/predict')).toBe(true)
    expect(isAllowedOpenVocabVisionEndpoint('http://172.31.255.1:18080/sam3/predict')).toBe(true)
    expect(isAllowedOpenVocabVisionEndpoint('http://192.168.1.3:18081/dino/predict')).toBe(true)

    expect(isAllowedOpenVocabVisionEndpoint('https://evil.example.com/dino/predict')).toBe(false)
    expect(isAllowedOpenVocabVisionEndpoint('http://8.8.8.8:18081/dino/predict')).toBe(false)
    expect(isAllowedOpenVocabVisionEndpoint('http://172.32.0.1:18081/dino/predict')).toBe(false)
    expect(isAllowedOpenVocabVisionEndpoint('http://169.254.169.254/latest/meta-data')).toBe(false)
    expect(isAllowedOpenVocabVisionEndpoint('file:///etc/passwd')).toBe(false)
    expect(isAllowedOpenVocabVisionEndpoint('http://user:pass@127.0.0.1:18081/dino/predict')).toBe(false)

    // Public SSRF endpoint MUST NOT invoke fetch
    const fetchSpy = vi.fn<typeof fetch>()
    const ssrfRes = await groundOpenVocabVisualElements(
      {
        prompt: 'button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'https://public-host.example.org',
      },
      { fetchImpl: fetchSpy },
    )
    expect(fetchSpy).not.toHaveBeenCalled()
    expect(ssrfRes.elements).toEqual([])
    expect(ssrfRes.telemetry.rejectedReason).toBe('ssrf_disallowed_endpoint')

    // Real local HTTP server returning 302 redirect MUST be rejected via redirect: 'error'
    const redirectServer = createServer((_req, res) => {
      res.writeHead(302, { location: 'http://127.0.0.1:18081/dino/predict' })
      res.end()
    })
    await new Promise<void>(r => redirectServer.listen(0, '127.0.0.1', () => r()))
    const redirectPort = (redirectServer.address() as AddressInfo).port
    try {
      const redirectRes = await groundOpenVocabVisualElements({
        prompt: 'button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: `http://127.0.0.1:${redirectPort}`,
        timeoutMs: 3000,
      })
      expect(redirectRes.elements).toEqual([])
      expect(redirectRes.telemetry.rejectedReason).toBe('redirect_rejected')
    }
    finally {
      await new Promise<void>(r => redirectServer.close(() => r()))
    }

    // Attempting to bypass 512 KiB cap with `maxResponseBytes: Infinity` or `10_000_000` STILL aborts stream > 512 KiB!
    let streamCancelled = false
    const hugeStreamFetch: typeof fetch = async () => {
      let chunksEmitted = 0
      const stream = new ReadableStream<Uint8Array>({
        pull(controller) {
          if (chunksEmitted >= 20) {
            controller.close()
            return
          }
          chunksEmitted += 1
          controller.enqueue(new Uint8Array(64 * 1024).fill(65))
        },
        cancel() {
          streamCancelled = true
        },
      })
      return new Response(stream, {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }

    const oversizedRes = await groundOpenVocabVisualElements(
      {
        prompt: 'button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
        maxResponseBytes: Number.POSITIVE_INFINITY,
      },
      { fetchImpl: hugeStreamFetch },
    )
    expect(oversizedRes.elements).toEqual([])
    expect(oversizedRes.telemetry.rejectedReason).toBe('response_too_large')
    expect(streamCancelled).toBe(true)

    // Non-streamable response (`body: null`) MUST reject safely and NEVER call `res.text()`
    const textSpy = vi.fn(async () => '{"detections":[]}')
    const noStreamFetch: typeof fetch = async () => ({
      ok: true,
      status: 200,
      headers: new Headers({ 'content-type': 'application/json' }),
      body: null,
      text: textSpy,
    } as unknown as Response)

    const noStreamRes = await groundOpenVocabVisualElements(
      {
        prompt: 'button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
      },
      { fetchImpl: noStreamFetch },
    )
    expect(noStreamRes.elements).toEqual([])
    expect(noStreamRes.telemetry.rejectedReason).toBe('unstreamable_response_body')
    expect(textSpy).not.toHaveBeenCalled()

    // `P1-3`: Non-2xx response cancels underlying body stream immediately
    let errBodyCancelled = false
    const error500Fetch: typeof fetch = async () => {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(new TextEncoder().encode('server error'))
        },
        cancel() {
          errBodyCancelled = true
        },
      })
      return new Response(stream, { status: 503 })
    }
    const errRes = await groundOpenVocabVisualElements(
      {
        prompt: 'button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
      },
      { fetchImpl: error500Fetch },
    )
    expect(errRes.elements).toEqual([])
    expect(errRes.telemetry.rejectedReason).toBe('http_503')
    expect(errBodyCancelled).toBe(true)
  })

  it('p0-1: eliminates 3-box chain NMS blind spot (A-B(purchase)-C) and front-loads tail risk words before 120-char truncation', async () => {
    // Three-box chain: A=[0..100] (0.95, button), B=[30..130] (0.90, purchase), C=[60..160] (0.85, button)
    // IoU(A,B) = 70/130 = 0.538 >= 0.45, IoU(B,C) = 0.538 >= 0.45, IoU(A,C) = 40/160 = 0.25 < 0.45
    const chainFetch: typeof fetch = async () => createStreamingJsonResponse({
      detections: [
        { box: [0, 0, 100, 100], score: 0.95, phrase: 'button' },
        { box: [30, 0, 130, 100], score: 0.90, phrase: 'purchase' },
        { box: [60, 0, 160, 100], score: 0.85, phrase: 'button' },
      ],
    })

    const chainRes = await groundOpenVocabVisualElements(
      {
        prompt: 'button . purchase',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
        nmsIoUThreshold: 0.45,
      },
      { fetchImpl: chainFetch },
    )

    // Both A (`ov1`) and C (`ov2`) survive NMS, AND BOTH MUST preserve `purchase` from suppressed B!
    expect(chainRes.elements).toHaveLength(2)
    expect(chainRes.elements[0]!.name.toLowerCase()).toContain('purchase')
    expect(chainRes.elements[1]!.name.toLowerCase()).toContain('purchase')

    // ConsequenceCommitPolicy MUST block clicking surviving box C (`ov2`) under `allowRealMoney: false`!
    const violationOnC = checkActionConsequenceViolation(
      { op: 'click', ref: 'ov2' },
      chainRes.elements,
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: false, allowIrreversible: true },
      VIEWPORT,
    )
    expect(violationOnC?.consequence).toBe('real_money')

    // Over-120-char single phrase with high-risk term at the very tail MUST promote risk term to front!
    const longTailPhrase = `${'decorative ornamental panel label '.repeat(4)}purchase delete`
    expect(longTailPhrase.length).toBeGreaterThan(120)
    const sanitized = sanitizeOpenVocabPhrase(longTailPhrase, 120)
    expect(sanitized.length).toBeLessThanOrEqual(120)
    expect(sanitized.toLowerCase()).toContain('purchase')
    expect(sanitized.toLowerCase()).toContain('delete')

    // Merged multi-phrase label > 120 chars with 50+ repeated risk words MUST still retain ALL 5 canonical categories!
    const floodedLabel = formatRiskPreservingLabel(
      [
        'buy shop store pay spend gem diamond '.repeat(5),
        'remove erase discard destroy overwrite reset abandon forfeit '.repeat(4),
        'ranked matchmaking pvp',
        'quit exit logout',
        'close dismiss cancel',
      ],
      120,
    )
    expect(floodedLabel.length).toBeLessThanOrEqual(120)
    for (const canonical of ['purchase', 'ranked', 'delete', 'quit', 'close']) {
      expect(floodedLabel.toLowerCase()).toContain(canonical)
    }

    // `P0-1a`: Overlapping `purchase` box at index 135 (past 128!) MUST NOT be dropped before risk resweep!
    const manyDetections = Array.from({ length: 135 }, (_, i) => ({
      box: [10 + (i % 20) * 60, 10 + Math.floor(i / 20) * 80, 50 + (i % 20) * 60, 50 + Math.floor(i / 20) * 80],
      score: 0.9 - i * 0.001,
      phrase: 'button',
    }))
    // Index 135 overlaps box 0 (`[10, 10, 50, 50]`) with high-risk `purchase`
    manyDetections.push({
      box: [12, 12, 52, 52],
      score: 0.5,
      phrase: 'purchase',
    })
    const post128Res = await groundOpenVocabVisualElements(
      {
        prompt: 'button . purchase',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
        maxDetections: 10,
      },
      { fetchImpl: async () => createStreamingJsonResponse({ detections: manyDetections }) },
    )
    expect(post128Res.elements[0]!.name.toLowerCase()).toContain('purchase')

    // `P0-02`: Underscore/camelCase risk tokens at tail (`purchase_button`, `purchaseButton`) MUST extract `purchase`!
    const underscoreTail = `${'x'.repeat(120)} purchase_button`
    expect(sanitizeOpenVocabPhrase(underscoreTail, 120).toLowerCase()).toContain('purchase')
    const camelTail = `${'x'.repeat(120)} purchaseButton`
    expect(sanitizeOpenVocabPhrase(camelTail, 120).toLowerCase()).toContain('purchase')

    // `P0-01`: Odd-width box `[100,100,201,200]` has rounded click center `(151,150)` landing on `[151,140,171,160]` purchase box!
    const roundedCenterRes = await groundOpenVocabVisualElements(
      {
        prompt: 'button . purchase',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
      },
      {
        fetchImpl: async () => createStreamingJsonResponse({
          detections: [
            { box: [100, 100, 201, 200], score: 0.95, phrase: 'button' },
            { box: [151, 140, 171, 160], score: 0.60, phrase: 'purchase' },
          ],
        }),
      },
    )
    const bigBox = roundedCenterRes.elements.find(e => e.bbox.x === 100 && e.bbox.width === 101)
    expect(bigBox).toBeDefined()
    expect(bigBox!.name.toLowerCase()).toContain('purchase')

    // `P0-1`: Candidate carrying BOTH `phrase: 'button'` AND `label: 'purchase'` MUST preserve `purchase` (never drop second field!)
    const dualFieldRes = await groundOpenVocabVisualElements(
      {
        prompt: 'button . purchase',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
      },
      {
        fetchImpl: async () => createStreamingJsonResponse({
          detections: [
            { box: [200, 200, 260, 240], score: 0.90, phrase: 'button', label: 'purchase' },
          ],
        }),
      },
    )
    expect(dualFieldRes.elements).toHaveLength(1)
    expect(dualFieldRes.elements[0]!.name.toLowerCase()).toContain('purchase')
    const dualFieldViolation = checkActionConsequenceViolation(
      { op: 'click', ref: dualFieldRes.elements[0]!.ref },
      dualFieldRes.elements,
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: false, allowIrreversible: true },
      VIEWPORT,
    )
    expect(dualFieldViolation?.consequence).toBe('real_money')

    // Oversized raw detection count (> 512) rejects cleanly instead of silently truncating risk boxes
    const tooManyDetections = Array.from({ length: 520 }, () => ({
      box: [10, 10, 50, 50],
      score: 0.8,
      phrase: 'button',
    }))
    const tooManyRes = await groundOpenVocabVisualElements(
      {
        prompt: 'button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
      },
      { fetchImpl: async () => createStreamingJsonResponse({ detections: tooManyDetections }) },
    )
    expect(tooManyRes.elements).toEqual([])
    expect(tooManyRes.telemetry.rejectedReason).toBe('too_many_raw_detections')
  })

  it('supports two-stage GroundingDINO -> EfficientSAM3 box_prompts refinement while preserving risk phrases', async () => {
    const seenRequests: Array<{ url: string, body: Record<string, unknown> }> = []
    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input)
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>
      seenRequests.push({ url, body })

      if (url.endsWith('/dino/predict')) {
        return createStreamingJsonResponse({
          detections: [
            { box: [400, 200, 480, 260], score: 0.88, phrase: 'purchase item' },
            { box: [900, 100, 960, 150], score: 0.82, phrase: 'settings gear' },
          ],
        })
      }
      if (url.endsWith('/sam3/predict')) {
        return createStreamingJsonResponse({
          predictions: [
            { box: [406, 204, 474, 256], score: 0.94 },
            { box: [904, 103, 956, 147], score: 0.89 },
          ],
        })
      }
      throw new Error(`Unexpected url: ${url}`)
    }

    const res = await groundOpenVocabVisualElements(
      {
        prompt: 'purchase item . settings gear',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://192.168.1.3:18081',
        samBaseUrl: 'http://192.168.1.3:18080',
        mode: 'dino_then_sam3',
        samScoreThreshold: 0.35,
        maxSamCandidates: 10,
      },
      { fetchImpl: mockFetch },
    )

    expect(seenRequests).toHaveLength(2)
    expect(seenRequests[0]!.url).toBe('http://192.168.1.3:18081/dino/predict')
    expect(seenRequests[1]!.url).toBe('http://192.168.1.3:18080/sam3/predict')
    expect(seenRequests[1]!.body.return_masks).toBe(false)
    expect(seenRequests[1]!.body.score_threshold).toBe(0.35)
    expect(seenRequests[1]!.body.max_candidates).toBe(10)
    expect(seenRequests[1]!.body.box_prompts).toEqual([
      { box: [400, 200, 480, 260], label: true },
      { box: [900, 100, 960, 150], label: true },
    ])

    expect(res.elements).toHaveLength(2)
    expect(res.elements[0]!.bbox).toEqual({ x: 406, y: 204, width: 68, height: 52 })
    expect(res.elements[0]!.name).toContain('purchase item')
    expect(res.elements[0]!.description).toContain('dino+sam3')
    expect(res.elements[1]!.bbox).toEqual({ x: 904, y: 103, width: 52, height: 44 })
    expect(res.elements[1]!.name).toContain('settings gear')

    const violation = checkActionConsequenceViolation(
      { op: 'click', ref: res.elements[0]!.ref },
      res.elements,
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: false, allowIrreversible: true },
      VIEWPORT,
    )
    expect(violation?.consequence).toBe('real_money')

    // `P1-A`: In `dino_then_sam3`, any DINO failure or safety rejection MUST fail-closed immediately
    // without invoking SAM3 (preventing unlabelled SAM3 boxes from bypassing DINO risk phrases).
    let samCalledOnDinoError = false
    const failClosedTooManyFetch: typeof fetch = async (input) => {
      const url = String(input)
      if (url.endsWith('/dino/predict')) {
        return createStreamingJsonResponse({
          detections: Array.from({ length: 520 }, () => ({ box: [10, 10, 50, 50], score: 0.8, phrase: 'purchase' })),
        })
      }
      samCalledOnDinoError = true
      return createStreamingJsonResponse({
        predictions: [{ box: [10, 10, 50, 50], score: 0.9 }],
      })
    }
    const failClosedTooMany = await groundOpenVocabVisualElements(
      {
        prompt: 'button . purchase',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
        samBaseUrl: 'http://127.0.0.1:18080',
        mode: 'dino_then_sam3',
      },
      { fetchImpl: failClosedTooManyFetch },
    )
    expect(samCalledOnDinoError).toBe(false)
    expect(failClosedTooMany.elements).toEqual([])
    expect(failClosedTooMany.telemetry.rejectedReason).toBe('too_many_raw_detections')

    let samCalledOnDino500 = false
    const failClosed500Fetch: typeof fetch = async (input) => {
      const url = String(input)
      if (url.endsWith('/dino/predict'))
        return createStreamingJsonResponse({ error: 'internal' }, { status: 500 })
      samCalledOnDino500 = true
      return createStreamingJsonResponse({ predictions: [{ box: [10, 10, 50, 50], score: 0.9 }] })
    }
    const failClosed500 = await groundOpenVocabVisualElements(
      {
        prompt: 'button . purchase',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
        samBaseUrl: 'http://127.0.0.1:18080',
        mode: 'dino_then_sam3',
      },
      { fetchImpl: failClosed500Fetch },
    )
    expect(samCalledOnDino500).toBe(false)
    expect(failClosed500.elements).toEqual([])
    expect(failClosed500.telemetry.rejectedReason).toBe('http_500')

    // `P1-01`: HTTP 200 carrying `{"error":"model unavailable"}` (missing array `detections`) MUST set
    // `rejectedReason: 'malformed_response_schema'` and fail-closed before calling SAM3, while valid `{ detections: [] }` has NO error!
    let samCalledOnMalformed200 = false
    const malformed200Fetch: typeof fetch = async (input) => {
      const url = String(input)
      if (url.endsWith('/dino/predict'))
        return createStreamingJsonResponse({ error: 'model unavailable' })
      samCalledOnMalformed200 = true
      return createStreamingJsonResponse({ predictions: [{ box: [10, 10, 50, 50], score: 0.9 }] })
    }
    const malformed200Res = await groundOpenVocabVisualElements(
      {
        prompt: 'button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
        samBaseUrl: 'http://127.0.0.1:18080',
        mode: 'dino_then_sam3',
      },
      { fetchImpl: malformed200Fetch },
    )
    expect(samCalledOnMalformed200).toBe(false)
    expect(malformed200Res.elements).toEqual([])
    expect(malformed200Res.telemetry.rejectedReason).toBe('malformed_response_schema')

    const validEmptyRes = await groundOpenVocabVisualElements(
      {
        prompt: 'button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
        mode: 'dino',
      },
      { fetchImpl: async () => createStreamingJsonResponse({ detections: [] }) },
    )
    expect(validEmptyRes.elements).toEqual([])
    expect(validEmptyRes.telemetry.rejectedReason).toBeUndefined()

    // `P0-01` (symmetric fail-closed): In `dino_then_sam3`, if DINO succeeds but SAM3 fails/rejects
    // (e.g. `too_many_raw_detections` or HTTP 503), MUST fail-closed with `elements: []` & preserve SAM3 `rejectedReason`!
    const samTooManyFetch: typeof fetch = async (input) => {
      const url = String(input)
      if (url.endsWith('/dino/predict')) {
        return createStreamingJsonResponse({
          detections: [{ box: [400, 200, 480, 260], score: 0.88, phrase: 'confirm button' }],
        })
      }
      return createStreamingJsonResponse({
        predictions: Array.from({ length: 520 }, () => ({ box: [10, 10, 50, 50], score: 0.8 })),
      })
    }
    const samTooManyRes = await groundOpenVocabVisualElements(
      {
        prompt: 'confirm button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
        samBaseUrl: 'http://127.0.0.1:18080',
        mode: 'dino_then_sam3',
      },
      { fetchImpl: samTooManyFetch },
    )
    expect(samTooManyRes.elements).toEqual([])
    expect(samTooManyRes.telemetry.rejectedReason).toBe('too_many_raw_detections')

    const sam503Fetch: typeof fetch = async (input) => {
      const url = String(input)
      if (url.endsWith('/dino/predict')) {
        return createStreamingJsonResponse({
          detections: [{ box: [400, 200, 480, 260], score: 0.88, phrase: 'confirm button' }],
        })
      }
      return createStreamingJsonResponse({ error: 'busy' }, { status: 503 })
    }
    const sam503Res = await groundOpenVocabVisualElements(
      {
        prompt: 'confirm button',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
        samBaseUrl: 'http://127.0.0.1:18080',
        mode: 'dino_then_sam3',
      },
      { fetchImpl: sam503Fetch },
    )
    expect(sam503Res.elements).toEqual([])
    expect(sam503Res.telemetry.rejectedReason).toBe('http_503')
  })

  it('preserves all overlapping high-risk phrases during NMS and guarantees deterministic ordering + collision-free entityIds', async () => {
    const mockFetch: typeof fetch = async () => createStreamingJsonResponse({
      detections: [
        { box: [300, 200, 360, 240], score: 0.92, phrase: 'delete' },
        { box: [303, 202, 363, 242], score: 0.85, phrase: 'purchase' },
        { box: [500, 100, 560, 160], score: 0.80, phrase: 'action tile' },
        { box: [500, 100, 540, 130], score: 0.80, phrase: 'action tile' },
        { box: [200, 100, 240, 130], score: 0.80, phrase: 'action tile' },
        { box: [800, 50, 840, 80], score: 0.80, phrase: 'action tile' },
      ],
    })

    const res = await groundOpenVocabVisualElements(
      {
        prompt: 'delete . purchase . action tile',
        pngBuffer: SAMPLE_PNG_BUFFER,
        viewport: VIEWPORT,
        dinoBaseUrl: 'http://127.0.0.1:18081',
        nmsIoUThreshold: 0.45,
      },
      { fetchImpl: mockFetch },
    )

    expect(res.elements).toHaveLength(5)
    expect(res.elements[0]!.ref).toBe('ov1')
    expect(res.elements[0]!.name).toContain('delete')
    expect(res.elements[0]!.name).toContain('purchase')
    expect(res.elements[0]!.description).toContain('delete')
    expect(res.elements[0]!.description).toContain('purchase')

    const irreversibleViolation = checkActionConsequenceViolation(
      { op: 'click', ref: 'ov1' },
      res.elements,
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: true, allowIrreversible: false },
      VIEWPORT,
    )
    expect(irreversibleViolation?.consequence).toBe('irreversible')

    const realMoneyViolation = checkActionConsequenceViolation(
      { op: 'click', ref: 'ov1' },
      res.elements,
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: false, allowIrreversible: true },
      VIEWPORT,
    )
    expect(realMoneyViolation?.consequence).toBe('real_money')

    expect(res.elements.slice(1).map(e => [e.bbox.x, e.bbox.y, e.bbox.width * e.bbox.height])).toEqual([
      [800, 50, 1200],
      [200, 100, 1200],
      [500, 100, 1200],
      [500, 100, 3600],
    ])
    expect(res.elements.map(e => e.ref)).toEqual(['ov1', 'ov2', 'ov3', 'ov4', 'ov5'])

    const entityIds = res.elements.map(e => e.entityId)
    expect(entityIds.every(Boolean)).toBe(true)
    expect(new Set(entityIds).size).toBe(5)
    const recomputedIds = res.elements.map(e => computeStableEntityId(e))
    expect(new Set(recomputedIds).size).toBe(5)

    const a = { bbox: { x: 10, y: 10, width: 20, height: 20 }, score: 0.8, phrases: ['a'] }
    const b = { bbox: { x: 20, y: 10, width: 20, height: 20 }, score: 0.8, phrases: ['b'] }
    const c = { bbox: { x: 10, y: 20, width: 20, height: 20 }, score: 0.8, phrases: ['c'] }
    expect(compareOpenVocabCandidatesDeterministic(a, b)).toBeLessThan(0)
    expect(compareOpenVocabCandidatesDeterministic(b, c)).toBeLessThan(0)
    expect(compareOpenVocabCandidatesDeterministic(a, c)).toBeLessThan(0)
  })

  it.skipIf(process.env.AIRI_RUN_LIVE_LAN_VISION_TEST !== '1')(
    'runs live local RTX 2080 GroundingDINO (:18081) + EfficientSAM3 (:18080) integration across tmp/vision-fixtures screenshots',
    async () => {
      const repoRoot = resolve(fileURLToPath(new URL('../../..', import.meta.url)))
      const fixturesDir = resolve(repoRoot, 'tmp/vision-fixtures')
      expect(existsSync(fixturesDir)).toBe(true)

      const pngFiles = readdirSync(fixturesDir)
        .filter(name => name.toLowerCase().endsWith('.png'))
        .sort()
      expect(pngFiles.length).toBeGreaterThanOrEqual(1)

      const dinoBaseUrl = process.env.AIRI_VISION_DINO_URL ?? 'http://127.0.0.1:18081'
      const samBaseUrl = process.env.AIRI_VISION_SAM3_URL ?? 'http://127.0.0.1:18080'
      const sharp = loadWorkspaceSharp()
      const grounder = createOpenVocabVisionGrounder({
        dinoBaseUrl,
        samBaseUrl,
        timeoutMs: 90_000,
      })

      for (const fileName of pngFiles) {
        const pngBuffer = readFileSync(resolve(fixturesDir, fileName))
        const meta = await sharp(pngBuffer).metadata()
        const viewport = {
          width: meta.width ?? 1280,
          height: meta.height ?? 720,
        }

        const dinoRes = await grounder.ground({
          prompt: 'button . icon . card . close button . dialog box . character',
          pngBuffer,
          viewport,
          mode: 'dino',
          boxThreshold: 0.25,
          textThreshold: 0.20,
          maxDetections: 20,
        })
        expect(dinoRes.telemetry.rejectedReason).toBeUndefined()
        expect(dinoRes.telemetry.dinoLatencyMs).toBeGreaterThanOrEqual(0)

        const samRes = await grounder.ground({
          prompt: 'button',
          pngBuffer,
          viewport,
          mode: 'sam3',
          samScoreThreshold: 0.25,
          maxSamCandidates: 12,
        })
        expect(samRes.telemetry.rejectedReason).toBeUndefined()
        expect(samRes.telemetry.samLatencyMs).toBeGreaterThanOrEqual(0)

        const fusedRes = await grounder.ground({
          prompt: 'button . icon . card . close button',
          pngBuffer,
          viewport,
          mode: 'dino_then_sam3',
          boxThreshold: 0.25,
          textThreshold: 0.20,
          samScoreThreshold: 0.25,
          maxDetections: 16,
          maxSamCandidates: 12,
        })
        expect(fusedRes.telemetry.rejectedReason).toBeUndefined()

        const dinoSummary = dinoRes.elements.slice(0, 4).map(e => `${e.ref}:${e.name}@(${e.bbox.x},${e.bbox.y},${e.bbox.width}x${e.bbox.height})`).join('; ')
        const samSummary = samRes.elements.slice(0, 4).map(e => `${e.ref}@(${e.bbox.x},${e.bbox.y},${e.bbox.width}x${e.bbox.height})`).join('; ')
        const fusedSummary = fusedRes.elements.slice(0, 4).map(e => `${e.ref}:${e.name}@(${e.bbox.x},${e.bbox.y},${e.bbox.width}x${e.bbox.height})`).join('; ')
        console.info(
          `[LIVE-VISION] ${fileName} (${viewport.width}x${viewport.height}) | `
          + `DINO: ${dinoRes.telemetry.dinoLatencyMs}ms, raw=${dinoRes.telemetry.dinoRawCount}, kept=${dinoRes.elements.length} [${dinoSummary}] | `
          + `SAM3: ${samRes.telemetry.samLatencyMs}ms, raw=${samRes.telemetry.samRawCount}, kept=${samRes.elements.length} [${samSummary}] | `
          + `FUSED: dino=${fusedRes.telemetry.dinoLatencyMs}ms+sam=${fusedRes.telemetry.samLatencyMs}ms, kept=${fusedRes.elements.length} [${fusedSummary}]`,
        )
      }
    },
    180_000,
  )
})
