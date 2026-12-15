import type { AddressInfo } from 'node:net'

import type { AtomicUiElement } from '@proj-airi/game-agent-core'

import type {
  Win32BackgroundInputChannel,
  Win32WgcStreamClient,
} from '../src/index'

import process from 'node:process'

import { Buffer } from 'node:buffer'
import { existsSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { resolve } from 'node:path'

import {
  checkActionConsequenceViolation,
  checkMacroStepConsequenceViolation,
  computeStableEntityId,
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_CONSEQUENCE_COMMIT_POLICY,
  isNonDestructiveActionButton,
  isReversibleNavigationButton,
  resolveSynthesizedElementPointerAction,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  assignSpatialDuplicateEntityIds,
  computeBBoxIoU,
  createWin32WindowAtomicSurfaceDriver,
  detectHighSalienceTextlessIcons,
  isAllowedExternalDetectorEndpoint,
  loadWorkspaceSharp,
} from '../src/index'

interface SyntheticCloseIconSpec {
  cx: number
  cy: number
  radius: number
  bgRgb: [number, number, number]
  fgRgb: [number, number, number]
  hasOuterRing?: boolean
  stencilGapPx?: number
}

interface SyntheticMenuBadgeSpec {
  cx: number
  cy: number
  radius: number
  bgRgb: [number, number, number]
  fgRgb: [number, number, number]
}

async function renderSyntheticUiFramePng(params: {
  width: number
  height: number
  canvasRgb: [number, number, number]
  panelRect?: { x: number, y: number, w: number, h: number, rgb: [number, number, number] }
  closeIcons?: readonly SyntheticCloseIconSpec[]
  menuBadges?: readonly SyntheticMenuBadgeSpec[]
}): Promise<Buffer> {
  const { width, height, canvasRgb, panelRect, closeIcons = [], menuBadges = [] } = params
  const raw = Buffer.alloc(width * height * 3)

  const setPixel = (x: number, y: number, rgb: [number, number, number]) => {
    if (x < 0 || x >= width || y < 0 || y >= height)
      return
    const idx = (y * width + x) * 3
    raw[idx] = rgb[0]
    raw[idx + 1] = rgb[1]
    raw[idx + 2] = rgb[2]
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let col = canvasRgb
      if (
        panelRect
        && x >= panelRect.x
        && x < panelRect.x + panelRect.w
        && y >= panelRect.y
        && y < panelRect.y + panelRect.h
      ) {
        col = panelRect.rgb
      }
      setPixel(x, y, col)
    }
  }

  for (const icon of closeIcons) {
    const R = icon.radius
    const armLimit = Math.floor(R * 0.50)
    const gap = icon.stencilGapPx ?? 1
    for (let dy = -R - 2; dy <= R + 2; dy++) {
      for (let dx = -R - 2; dx <= R + 2; dx++) {
        const dist = Math.hypot(dx, dy)
        if (dist <= R - 1.5)
          setPixel(icon.cx + dx, icon.cy + dy, icon.bgRgb)
        if ((icon.hasOuterRing ?? true) && Math.abs(dist - R) <= 1.15)
          setPixel(icon.cx + dx, icon.cy + dy, icon.fgRgb)
      }
    }
    const strokeBudget = Math.max(1, Math.round(R / 15))
    for (let t = gap; t <= armLimit; t++) {
      for (const [sx, sy] of [[1, 1], [1, -1], [-1, 1], [-1, -1]] as const) {
        for (let oy = -strokeBudget; oy <= strokeBudget; oy++) {
          for (let ox = -strokeBudget; ox <= strokeBudget; ox++) {
            if (Math.abs(ox) + Math.abs(oy) <= strokeBudget)
              setPixel(icon.cx + sx * t + ox, icon.cy + sy * t + oy, icon.fgRgb)
          }
        }
      }
    }
  }

  for (const badge of menuBadges) {
    const R = badge.radius
    const barHalfW = Math.round(R * 0.42)
    const barSpacing = Math.max(4, Math.round(R * 0.24))
    for (let dy = -R - 2; dy <= R + 2; dy++) {
      for (let dx = -R - 2; dx <= R + 2; dx++) {
        const dist = Math.hypot(dx, dy)
        if (dist <= R - 1.5)
          setPixel(badge.cx + dx, badge.cy + dy, badge.bgRgb)
        if (Math.abs(dist - R) <= 1.2)
          setPixel(badge.cx + dx, badge.cy + dy, badge.fgRgb)
      }
    }
    for (const rowOffset of [-barSpacing, 0, barSpacing]) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -barHalfW; dx <= barHalfW; dx++)
          setPixel(badge.cx + dx, badge.cy + rowOffset + dy, badge.fgRgb)
      }
    }
  }

  const sharp = loadWorkspaceSharp() as unknown as (
    input: Buffer,
    options: { raw: { width: number, height: number, channels: 3 } },
  ) => { png: () => { toBuffer: () => Promise<Buffer> } }
  return await sharp(raw, { raw: { width, height, channels: 3 } }).png().toBuffer()
}

function getElementCenter(el: AtomicUiElement): { cx: number, cy: number } {
  return {
    cx: Math.round(el.bbox.x + el.bbox.width / 2),
    cy: Math.round(el.bbox.y + el.bbox.height / 2),
  }
}

describe('m9-1 pure-local high-salience textless visual icon detector', () => {
  it('detects top-right (1234,35), panel-corner (827,160) close (×) icons, and top-left (43,45) menu badge within <=12px error while suppressing dimmed background icons', async () => {
    // 1. Detail overlay with top-right stencil-gap `(×)` at `(1234, 35)` and top-left circular menu badge at `(43, 45)`
    const detailFrame = await renderSyntheticUiFramePng({
      width: 1280,
      height: 720,
      canvasRgb: [148, 148, 148],
      panelRect: { x: 220, y: 40, w: 840, h: 640, rgb: [236, 233, 224] },
      closeIcons: [
        { cx: 1234, cy: 35, radius: 18, bgRgb: [18, 18, 22], fgRgb: [245, 245, 245], stencilGapPx: 2 },
      ],
      menuBadges: [
        { cx: 43, cy: 45, radius: 21, bgRgb: [28, 26, 24], fgRgb: [232, 226, 218] },
      ],
    })

    const detailDetections = await detectHighSalienceTextlessIcons({
      pngBuffer: detailFrame,
      viewport: { width: 1280, height: 720 },
      existingOcrElements: [],
    })

    expect(detailDetections.length).toBeGreaterThanOrEqual(2)
    expect(detailDetections.every(el => el.source === 'detector' && el.role === 'button' && el.tag === 'icon')).toBe(true)
    expect(detailDetections.map(el => el.ref)).toEqual(detailDetections.map((_, i) => `d${i + 1}`))

    const topRightClose = detailDetections.find(el => el.name === 'top-right close/dismiss icon')!
    expect(topRightClose).toBeDefined()
    const trCenter = getElementCenter(topRightClose)
    expect(Math.hypot(trCenter.cx - 1234, trCenter.cy - 35)).toBeLessThanOrEqual(12)
    // Classified as safe `reversible_nav` (never short-circuited as `neutral`, yet available for recovery escape)
    expect(isReversibleNavigationButton(topRightClose, DEFAULT_COMMON_UI_LEXICON)).toBe(true)
    expect(isNonDestructiveActionButton(topRightClose, DEFAULT_COMMON_UI_LEXICON)).toBe(false)

    const topLeftBadge = detailDetections.find(el => el.name === 'top-left icon control')!
    expect(topLeftBadge).toBeDefined()
    const tlCenter = getElementCenter(topLeftBadge)
    expect(Math.hypot(tlCenter.cx - 43, tlCenter.cy - 45)).toBeLessThanOrEqual(12)

    // Verify `resolveSynthesizedElementPointerAction` maps `{ op: 'click', ref: topRightClose.ref }` to exact client `(cx, cy)`!
    const pointerAct = resolveSynthesizedElementPointerAction(
      { op: 'click', ref: topRightClose.ref },
      detailDetections,
      { width: 1280, height: 720 },
    )
    expect(pointerAct).toEqual({
      op: 'click',
      x: trCenter.cx,
      y: trCenter.cy,
    })

    // 2. Modal popup overlay with active `(×)` at `(827, 160)` + dimmed background `(×)` at `(1234, 35)` + dark-on-light sub-close at `(420, 160)`
    const modalFrame = await renderSyntheticUiFramePng({
      width: 1280,
      height: 720,
      canvasRgb: [52, 48, 44],
      panelRect: { x: 480, y: 150, w: 350, h: 460, rgb: [42, 40, 42] },
      closeIcons: [
        // Active bright modal close button at `(827, 160)`
        { cx: 827, cy: 160, radius: 18, bgRgb: [16, 16, 18], fgRgb: [248, 248, 248], stencilGapPx: 2 },
        // Dimmed background close button behind modal overlay (`contrast < threshold` -> must be suppressed!)
        { cx: 1234, cy: 35, radius: 18, bgRgb: [32, 30, 28], fgRgb: [68, 64, 60], stencilGapPx: 2 },
        // Dark-on-light close button (`pol = -1` polarity invariance)
        { cx: 320, cy: 180, radius: 18, bgRgb: [240, 240, 242], fgRgb: [22, 22, 26], stencilGapPx: 1 },
      ],
    })

    const modalDetections = await detectHighSalienceTextlessIcons({
      pngBuffer: modalFrame,
      viewport: { width: 1280, height: 720 },
      existingOcrElements: [],
    })

    const panelCloseHits = modalDetections.filter(el => el.name === 'panel-corner close/dismiss icon')
    expect(panelCloseHits).toHaveLength(2)
    // `P2-7`: Multiple same-named detections MUST receive distinct spatial `entityId`s!
    expect(panelCloseHits[0]!.entityId).toBeTruthy()
    expect(panelCloseHits[1]!.entityId).toBeTruthy()
    expect(panelCloseHits[0]!.entityId).not.toBe(panelCloseHits[1]!.entityId)
    expect(panelCloseHits.some((el) => {
      const c = getElementCenter(el)
      return Math.hypot(c.cx - 827, c.cy - 160) <= 12 && el.inDialog === true
    })).toBe(true)
    expect(panelCloseHits.some((el) => {
      const c = getElementCenter(el)
      return Math.hypot(c.cx - 320, c.cy - 180) <= 12
    })).toBe(true)
    // Dimmed background `(1234, 35)` MUST NOT be emitted!
    expect(modalDetections.some((el) => {
      const c = getElementCenter(el)
      return Math.hypot(c.cx - 1234, c.cy - 35) <= 24
    })).toBe(false)
  })

  it('excludes candidates overlapping existingOcrElements (IoU >= 0.15) and supports fail-safe optional externalDetectorUrl fallback & merge', async () => {
    const frame = await renderSyntheticUiFramePng({
      width: 1280,
      height: 720,
      canvasRgb: [88, 92, 98],
      closeIcons: [
        { cx: 1234, cy: 35, radius: 18, bgRgb: [18, 18, 20], fgRgb: [245, 245, 245], stencilGapPx: 1 },
        { cx: 640, cy: 360, radius: 18, bgRgb: [18, 18, 20], fgRgb: [245, 245, 245], stencilGapPx: 1 },
      ],
    })

    // Existing OCR element covering `(640, 360)` suppresses that candidate while preserving `(1234, 35)`
    const existingOcr: AtomicUiElement[] = [
      {
        ref: 'e1',
        source: 'ocr',
        role: 'button',
        tag: 'canvas-ocr',
        name: 'Text Button Label',
        disabled: false,
        bbox: { x: 615, y: 338, width: 56, height: 44 },
      },
    ]

    // 1. Offline / unreachable `externalDetectorUrl` falls back cleanly to local detections without throwing
    const offlineFallback = await detectHighSalienceTextlessIcons({
      pngBuffer: frame,
      viewport: { width: 1280, height: 720 },
      existingOcrElements: existingOcr,
      externalDetectorUrl: 'http://127.0.0.1:1/unreachable-detector',
      externalDetectorTimeoutMs: 150,
    })
    expect(offlineFallback).toHaveLength(1)
    expect(offlineFallback[0]!.name).toBe('top-right close/dismiss icon')
    expect(computeBBoxIoU(offlineFallback[0]!.bbox, existingOcr[0]!.bbox)).toBe(0)

    // 2. Live mock external detector endpoint merges non-overlapping detections while deduplicating `IoU >= 0.15`
    const server = createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({
        detections: [
          // Duplicate of `(1234, 35)` -> must be deduplicated
          { bbox: [1214, 15, 1254, 55], label: 'close button', score: 0.91 },
          // Overlaps `existingOcr[0]` -> must be excluded
          { bbox: [618, 340, 662, 380], label: 'icon button', score: 0.88 },
          // Distinct bottom-right nav icon `(1230, 675)` -> must be merged!
          { bbox: [1210, 655, 1250, 695], label: 'nav button', score: 0.86 },
        ],
      }))
    })
    await new Promise<void>(r => server.listen(0, '127.0.0.1', () => r()))
    const port = (server.address() as AddressInfo).port
    try {
      const merged = await detectHighSalienceTextlessIcons({
        pngBuffer: frame,
        viewport: { width: 1280, height: 720 },
        existingOcrElements: existingOcr,
        externalDetectorUrl: `http://127.0.0.1:${port}/detect`,
      })
      expect(merged).toHaveLength(2)
      expect(merged.map(m => m.name)).toContain('top-right close/dismiss icon')
      expect(merged.map(m => m.name)).toContain('bottom-right nav icon')
    }
    finally {
      await new Promise<void>(r => server.close(() => r()))
    }
  })

  it('integrates with createWin32WindowAtomicSurfaceDriver on pointer surfaces, gates off on gamepad-only surfaces, and hits <=12px on captured live frames when present', async () => {
    const frame = await renderSyntheticUiFramePng({
      width: 1280,
      height: 720,
      canvasRgb: [72, 76, 84],
      closeIcons: [
        { cx: 827, cy: 160, radius: 18, bgRgb: [18, 18, 20], fgRgb: [246, 246, 246], stencilGapPx: 2 },
      ],
    })

    const wgcClient: Win32WgcStreamClient = {
      capture: async () => ({
        ok: true,
        imageBase64: frame.toString('base64'),
        width: 1280,
        height: 720,
        frameFreshness: 'fresh',
      }),
      dispose: () => {},
    }
    const inputChannel: Win32BackgroundInputChannel = {
      ping: async () => ({ ok: true }),
      inspectWindow: async () => ({
        ok: true,
        windowId: '998877',
        title: 'Generic Desktop Client',
        extendedBounds: { left: 0, top: 0, width: 1280, height: 720 },
        clientScreenBounds: { left: 0, top: 0, width: 1280, height: 720 },
      }),
      clickClientPoint: async () => ({ ok: true, action: 'click', foregroundStolen: false }),
      dragClientPoints: async () => ({ ok: true, action: 'drag', foregroundStolen: false }),
      hoverClientPoint: async () => ({ ok: true, action: 'hover', foregroundStolen: false }),
      sendVirtualKey: async () => ({ ok: true, action: 'press_key', foregroundStolen: false }),
      sendTextChars: async () => ({ ok: true, action: 'type', foregroundStolen: false }),
      muteProcessAudio: async () => ({ ok: true, action: 'mute_process' }),
      launchProcessNoActivate: async () => ({ ok: true, action: 'launch' }),
      sendMenuCommand: async () => ({ ok: true, action: 'menu' }),
      dispose: () => {},
    }

    const pointerDriver = createWin32WindowAtomicSurfaceDriver({
      windowId: '998877',
      surfaceMode: 'mixed',
      inputModes: ['pointer', 'keyboard'],
      defaultSettleMs: 1,
      maxSettleWaitMs: 0,
      wgcClient,
      inputChannel,
    })
    const pointerObs1 = await pointerDriver.observe()
    expect(pointerObs1.elements).toHaveLength(1)
    expect(pointerObs1.elements[0]!.ref).toBe('d1')
    expect(pointerObs1.elements[0]!.name).toBe('panel-corner close/dismiss icon')
    const d1Center = getElementCenter(pointerObs1.elements[0]!)
    expect(Math.hypot(d1Center.cx - 827, d1Center.cy - 160)).toBeLessThanOrEqual(12)

    // Second static frame reuses cached icon elements cleanly
    const pointerObs2 = await pointerDriver.observe()
    expect(pointerObs2.elements).toEqual(pointerObs1.elements)

    // Gamepad-only pixel driver emits zero pointer elements
    const gamepadDriver = createWin32WindowAtomicSurfaceDriver({
      windowId: '998877',
      surfaceMode: 'pixel',
      inputModes: ['gamepad'],
      defaultSettleMs: 1,
      maxSettleWaitMs: 0,
      wgcClient,
      inputChannel,
    })
    const gamepadObs = await gamepadDriver.observe()
    expect(gamepadObs.elements).toEqual([])

    // Optional live-artifact regression check if captured screenshots exist in local `tmp/`
    const liveModalShot = resolve(
      process.cwd(),
      '../../tmp/long-horizon-validation/v45-3-trials-pure-local/match-01/screens/frame-0385.png',
    )
    const liveDetailShot = resolve(
      process.cwd(),
      '../../tmp/long-horizon-validation/v45-3-trials-pure-local/match-01/screens/frame-0453.png',
    )
    if (existsSync(liveModalShot) && existsSync(liveDetailShot)) {
      const liveModalEls = await detectHighSalienceTextlessIcons({
        pngBuffer: await readFile(liveModalShot),
        viewport: { width: 1280, height: 720 },
      })
      expect(liveModalEls.some((el) => {
        const c = getElementCenter(el)
        return Math.hypot(c.cx - 827, c.cy - 160) <= 12
      })).toBe(true)

      const liveDetailEls = await detectHighSalienceTextlessIcons({
        pngBuffer: await readFile(liveDetailShot),
        viewport: { width: 1280, height: 720 },
      })
      expect(liveDetailEls.some((el) => {
        const c = getElementCenter(el)
        return Math.hypot(c.cx - 1234, c.cy - 35) <= 12
      })).toBe(true)
    }
  })

  it('m9-1.1 P1-1..P1-4 & P2-5..P2-10: invalidates icon cache on <0.005 small-icon disappearance & same-byte viewport resize, enforces strict external bbox/consequence/SSRF bounds, downsamples 4K frames, handles corrupt PNGs, and deduplicates OCR before maxCandidates', async () => {
    // 1. `P2-6`: Truncated / corrupted PNG buffers fail safe to `[]` without throwing
    const brokenPng = Buffer.from([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0xFF])
    await expect(detectHighSalienceTextlessIcons({
      pngBuffer: brokenPng,
      viewport: { width: 1280, height: 720 },
    })).resolves.toEqual([])

    // 2. `P2-5`: SSRF allowlist rejects public hosts & cloud metadata IPs while allowing loopback and RFC1918 LAN
    expect(isAllowedExternalDetectorEndpoint('http://127.0.0.1:18081/detect')).toBe(true)
    expect(isAllowedExternalDetectorEndpoint('http://localhost:18081/detect')).toBe(true)
    expect(isAllowedExternalDetectorEndpoint('http://192.168.1.10:18081/detect')).toBe(true)
    expect(isAllowedExternalDetectorEndpoint('http://10.0.0.12:8080/detect')).toBe(true)
    expect(isAllowedExternalDetectorEndpoint('http://172.20.1.5:8080/detect')).toBe(true)
    expect(isAllowedExternalDetectorEndpoint('https://evil.example.com/detect')).toBe(false)
    expect(isAllowedExternalDetectorEndpoint('http://169.254.169.254/latest/meta-data')).toBe(false)
    expect(isAllowedExternalDetectorEndpoint('http://user:pass@127.0.0.1:18081/detect')).toBe(false)

    // 3. `P1-2` + `P1-3` + `P2-5`: External detector counterexamples:
    //    - completely out-of-bounds `[-60, 100, -20, 140]` MUST NOT clamp to `(20, 120)`!
    //    - reversed `[200, 100, 150, 140]` & non-numeric `[null, 100, 140, 140]` / `[true, 100, 140, 140]` dropped!
    //    - `disabled: true` dropped!
    //    - enabled `"purchase"` at `[620, 340, 660, 380]` preserves `"purchase"` semantics (`center-panel icon control (purchase)`, `inDialog` NOT forced true) and is blocked as `real_money` by `checkActionConsequenceViolation`!
    const blankFrame = await renderSyntheticUiFramePng({
      width: 1280,
      height: 720,
      canvasRgb: [80, 84, 90],
    })
    let serveOversized = false
    const extAuditServer = createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' })
      if (serveOversized) {
        res.end(JSON.stringify({ pad: 'X'.repeat(300 * 1024), detections: [{ bbox: [40, 40, 80, 80], label: 'icon', score: 0.9 }] }))
        return
      }
      res.end(JSON.stringify({
        detections: [
          { bbox: [-60, 100, -20, 140], label: 'offscreen left', score: 0.95 },
          { bbox: [200, 100, 150, 140], label: 'reversed x', score: 0.95 },
          { bbox: [null, 100, 140, 140], label: 'null coord', score: 0.95 },
          { bbox: [true, 100, 140, 140], label: 'bool coord', score: 0.95 },
          { bbox: [500, 340, 540, 380], label: 'purchase', disabled: true, score: 0.95 },
          { bbox: [620, 340, 660, 380], label: 'purchase', disabled: false, score: 0.92 },
          // `M9-1.2 P1-3` + `P2-7`: Lower-score `close button` overlapping a higher-score `"purchase #i1"` box at `(760, 360)`:
          // `close_cross` upgrades the category while MUST inheriting `"purchase"` risk label & neutralizing `#i1`!
          { bbox: [740, 340, 780, 380], label: 'purchase #i1', disabled: false, score: 0.99 },
          { bbox: [742, 342, 778, 378], label: 'close button #i1', disabled: false, score: 0.50 },
        ],
      }))
    })
    await new Promise<void>(r => extAuditServer.listen(0, '127.0.0.1', () => r()))
    const extPort = (extAuditServer.address() as AddressInfo).port
    try {
      const extSanitized = await detectHighSalienceTextlessIcons({
        pngBuffer: blankFrame,
        viewport: { width: 1280, height: 720 },
        externalDetectorUrl: `http://127.0.0.1:${extPort}/detect`,
      })
      expect(extSanitized).toHaveLength(2)
      const purchaseIcon = extSanitized.find(e => e.bbox.x >= 600 && e.bbox.x <= 640)!
      expect(purchaseIcon.name).toBe('center-panel icon control (purchase)')
      expect(purchaseIcon.description).toBe('detector:purchase')
      expect(purchaseIcon.inDialog).toBeUndefined()
      const violation = checkActionConsequenceViolation(
        { op: 'click', ref: purchaseIcon.ref },
        extSanitized,
        DEFAULT_COMMON_UI_LEXICON,
        DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        { width: 1280, height: 720 },
      )
      expect(violation?.consequence).toBe('real_money')

      // Merged `close_cross + purchase` candidate at `(760, 360)` MUST retain `"purchase"` risk classification!
      const mergedClosePurchase = extSanitized.find(e => e.bbox.x >= 735 && e.bbox.x <= 750)!
      expect(mergedClosePurchase.name).toContain('purchase')
      expect(mergedClosePurchase.description).toContain('purchase')
      const mergedViolation = checkActionConsequenceViolation(
        { op: 'click', ref: mergedClosePurchase.ref },
        extSanitized,
        DEFAULT_COMMON_UI_LEXICON,
        DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        { width: 1280, height: 720 },
      )
      expect(mergedViolation?.consequence).toBe('real_money')
      expect(purchaseIcon.entityId).not.toBe(mergedClosePurchase.entityId)

      // Oversized `> 256 KiB` external response body is aborted cleanly -> `[]`
      serveOversized = true
      const oversizedRes = await detectHighSalienceTextlessIcons({
        pngBuffer: blankFrame,
        viewport: { width: 1280, height: 720 },
        externalDetectorUrl: `http://127.0.0.1:${extPort}/detect`,
      })
      expect(oversizedRes).toEqual([])
    }
    finally {
      await new Promise<void>(r => extAuditServer.close(() => r()))
    }

    // 4. `P1-4`: 4K `3840x2160` frame downsamples internally (`longEdge <= 1600`) and accurately back-projects `(3702, 105)`
    const frame4k = await renderSyntheticUiFramePng({
      width: 3840,
      height: 2160,
      canvasRgb: [96, 100, 108],
      closeIcons: [
        { cx: 3702, cy: 105, radius: 48, bgRgb: [16, 16, 20], fgRgb: [246, 246, 246], stencilGapPx: 3 },
      ],
    })
    const detected4k = await detectHighSalienceTextlessIcons({
      pngBuffer: frame4k,
      viewport: { width: 3840, height: 2160 },
    })
    expect(detected4k).toHaveLength(1)
    expect(detected4k[0]!.name).toBe('top-right close/dismiss icon')
    const center4k = getElementCenter(detected4k[0]!)
    expect(Math.hypot(center4k.cx - 3702, center4k.cy - 105)).toBeLessThanOrEqual(18)

    // 5. `P1-1` + `P2-9`: `desktop-win32` invalidates icon cache when a small `36x36` icon disappears (`pixelDiffRatio < 0.005`)
    // OR when viewport switches from `1280x720` to same-byte-count `960x960`, AND deduplicates 6 OCR-overlapping icons via `ocrUrl`
    // BEFORE `maxVisualIconCandidates` truncation with only 1 HTTP OCR call!
    const frameWith7Icons = await renderSyntheticUiFramePng({
      width: 1280,
      height: 720,
      canvasRgb: [72, 76, 84],
      closeIcons: [
        // 6 icons that overlap OCR text boxes `[200..700, 300]`
        { cx: 220, cy: 300, radius: 18, bgRgb: [18, 18, 20], fgRgb: [245, 245, 245], stencilGapPx: 2 },
        { cx: 300, cy: 300, radius: 18, bgRgb: [18, 18, 20], fgRgb: [245, 245, 245], stencilGapPx: 2 },
        { cx: 380, cy: 300, radius: 18, bgRgb: [18, 18, 20], fgRgb: [245, 245, 245], stencilGapPx: 2 },
        { cx: 460, cy: 300, radius: 18, bgRgb: [18, 18, 20], fgRgb: [245, 245, 245], stencilGapPx: 2 },
        { cx: 540, cy: 300, radius: 18, bgRgb: [18, 18, 20], fgRgb: [245, 245, 245], stencilGapPx: 2 },
        { cx: 620, cy: 300, radius: 18, bgRgb: [18, 18, 20], fgRgb: [245, 245, 245], stencilGapPx: 2 },
        // 7th icon: genuine textless top-right `(1234, 35)` close button!
        { cx: 1234, cy: 35, radius: 18, bgRgb: [18, 18, 20], fgRgb: [242, 242, 242], stencilGapPx: 2 },
      ],
    })
    const frameIconDisappeared = await renderSyntheticUiFramePng({
      width: 1280,
      height: 720,
      canvasRgb: [72, 76, 84],
    })
    // `960 * 960 === 1280 * 720 === 921,600` pixels (exact same RGB byte count!)
    const frameSameBytes960 = await renderSyntheticUiFramePng({
      width: 960,
      height: 960,
      canvasRgb: [72, 76, 84],
    })

    let ocrHttpCalls = 0
    let simulateOcrOutage = true
    const mockOcrServer = createServer((_req, res) => {
      ocrHttpCalls += 1
      if (simulateOcrOutage) {
        res.writeHead(503, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ error: 'ocr_temporarily_unavailable' }))
        return
      }
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({
        lines: [0, 1, 2, 3, 4, 5].map(idx => ({
          text: `OptionLabel${idx + 1}`,
          score: 0.97,
          box: [
            (195 + idx * 80) / 1280,
            275 / 720,
            (245 + idx * 80) / 1280,
            325 / 720,
          ],
        })),
      }))
    })
    await new Promise<void>(r => mockOcrServer.listen(0, '127.0.0.1', () => r()))
    const ocrPort = (mockOcrServer.address() as AddressInfo).port

    let activeFrameBuf = frameWith7Icons
    let activeW = 1280
    let activeH = 720
    const seqWgc: Win32WgcStreamClient = {
      capture: async () => ({
        ok: true,
        imageBase64: activeFrameBuf.toString('base64'),
        width: activeW,
        height: activeH,
        frameFreshness: 'fresh',
      }),
      dispose: () => {},
    }
    const seqInput: Win32BackgroundInputChannel = {
      ping: async () => ({ ok: true }),
      inspectWindow: async () => ({
        ok: true,
        windowId: '112233',
        title: 'Cache & OCR Dedup Test',
        extendedBounds: { left: 0, top: 0, width: activeW, height: activeH },
        clientScreenBounds: { left: 0, top: 0, width: activeW, height: activeH },
      }),
      clickClientPoint: async () => ({ ok: true, action: 'click', foregroundStolen: false }),
      dragClientPoints: async () => ({ ok: true, action: 'drag', foregroundStolen: false }),
      hoverClientPoint: async () => ({ ok: true, action: 'hover', foregroundStolen: false }),
      sendVirtualKey: async () => ({ ok: true, action: 'press_key', foregroundStolen: false }),
      sendTextChars: async () => ({ ok: true, action: 'type', foregroundStolen: false }),
      muteProcessAudio: async () => ({ ok: true, action: 'mute_process' }),
      launchProcessNoActivate: async () => ({ ok: true, action: 'launch' }),
      sendMenuCommand: async () => ({ ok: true, action: 'menu' }),
      dispose: () => {},
    }

    try {
      const drv = createWin32WindowAtomicSurfaceDriver({
        windowId: '112233',
        surfaceMode: 'mixed',
        inputModes: ['pointer', 'keyboard'],
        ocrUrl: `http://127.0.0.1:${ocrPort}`,
        maxVisualIconCandidates: 6,
        defaultSettleMs: 1,
        maxSettleWaitMs: 0,
        wgcClient: seqWgc,
        inputChannel: seqInput,
      })

      // `M9-1.2 P2-11`: Transient HTTP 503 OCR outage MUST NOT poison exact-frame OCR or icon caches;
      // once OCR recovers on the next `observe()`, it re-fetches OCR and prunes the 6 overlapping candidates!
      const obsDuringOutage = await drv.observe()
      expect(obsDuringOutage.elements.length).toBe(6)
      expect(ocrHttpCalls).toBe(1)

      simulateOcrOutage = false
      // Step A (`P2-9` + `P2-11`): Even on the exact same PNG bytes, cache was NOT poisoned during 503 outage,
      // so `observe()` now fetches healthy OCR (`ocrHttpCalls === 2`) and deduplicates 6 overlapping icons BEFORE truncation!
      const obsA = await drv.observe()
      expect(obsA.elements).toHaveLength(1)
      expect(obsA.elements[0]!.name).toBe('top-right close/dismiss icon')
      expect(ocrHttpCalls).toBe(2)
      // Calling `readVisibleText()` on the same healthy frame reuses the cached full-frame OCR with ZERO extra HTTP call!
      const ocrTextA = await drv.readVisibleText!()
      expect(ocrTextA.lines).toHaveLength(6)
      expect(ocrHttpCalls).toBe(2)

      // Step B (`P1-1`): Only the icons disappeared (`pixelDiffRatio < 0.005`, so `surfaceHash` stays static for OCR),
      // YET `obsB.elements` MUST immediately drop to `[]` (never serving stale `d1`)!
      const drvSmallDiff = createWin32WindowAtomicSurfaceDriver({
        windowId: '112233',
        surfaceMode: 'mixed',
        inputModes: ['pointer', 'keyboard'],
        defaultSettleMs: 1,
        maxSettleWaitMs: 0,
        wgcClient: seqWgc,
        inputChannel: seqInput,
      })
      activeFrameBuf = await renderSyntheticUiFramePng({
        width: 1280,
        height: 720,
        canvasRgb: [72, 76, 84],
        closeIcons: [{ cx: 1234, cy: 35, radius: 16, bgRgb: [18, 18, 20], fgRgb: [245, 245, 245], stencilGapPx: 2 }],
      })
      const obsIconPresent = await drvSmallDiff.observe()
      expect(obsIconPresent.elements).toHaveLength(1)

      activeFrameBuf = frameIconDisappeared
      const obsIconGone = await drvSmallDiff.observe()
      expect(obsIconGone.diffFromPrevious?.pixelDiffRatio).toBeLessThan(0.005)
      expect(obsIconGone.elements).toEqual([])

      // Step C (`P1-1`): Same RGB byte count (`960x960`) resize also invalidates cache cleanly
      activeFrameBuf = frameSameBytes960
      activeW = 960
      activeH = 960
      const obsResized = await drvSmallDiff.observe()
      expect(obsResized.viewport).toEqual({ width: 960, height: 960 })
      expect(obsResized.elements).toEqual([])
    }
    finally {
      await new Promise<void>(r => mockOcrServer.close(() => r()))
    }
  })

  it('m9-1.3 P1-3 & P2-7: prevents allowed higher-ranked risk from masking disallowed lower-ranked risk on merged labels, and eliminates clock-stripped entityId collisions', async () => {
    const blankFrame = await renderSyntheticUiFramePng({
      width: 1280,
      height: 720,
      canvasRgb: [80, 84, 92],
    })
    const dualRiskServer = createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({
        detections: [
          // Overlapping `delete` (`irreversible`, higher score) + `purchase` (`real_money`, lower score)
          { bbox: [400, 200, 440, 240], score: 0.96, label: 'delete' },
          { bbox: [404, 202, 444, 242], score: 0.85, label: 'purchase' },
        ],
      }))
    })
    await new Promise<void>(r => dualRiskServer.listen(0, '127.0.0.1', () => r()))
    const dualRiskPort = (dualRiskServer.address() as AddressInfo).port

    try {
      const mergedEls = await detectHighSalienceTextlessIcons({
        pngBuffer: blankFrame,
        viewport: { width: 1280, height: 720 },
        externalDetectorUrl: `http://127.0.0.1:${dualRiskPort}/detect`,
      })
      expect(mergedEls).toHaveLength(1)
      expect(mergedEls[0]!.name).toContain('delete')
      expect(mergedEls[0]!.name).toContain('purchase')

      // Under `allowRealMoney: true, allowIrreversible: false`, `real_money` (`purchase`) MUST NOT mask `irreversible` (`delete`)!
      const actionViolation = checkActionConsequenceViolation(
        { op: 'click', ref: mergedEls[0]!.ref },
        mergedEls,
        DEFAULT_COMMON_UI_LEXICON,
        { allowRealMoney: true, allowIrreversible: false },
        { width: 1280, height: 720 },
      )
      expect(actionViolation?.consequence).toBe('irreversible')

      const macroViolation = checkMacroStepConsequenceViolation(
        { op: 'click', nameIncludes: mergedEls[0]!.name },
        DEFAULT_COMMON_UI_LEXICON,
        { allowRealMoney: true, allowIrreversible: false },
      )
      expect(macroViolation?.consequence).toBe('irreversible')
    }
    finally {
      await new Promise<void>(r => dualRiskServer.close(() => r()))
    }

    // `P2-7`: Clock-variant (`01:00` vs `02:00`) and pre-tagged (`#i1`) duplicate labels in the same 120px bucket MUST produce 100% distinct `entityId`s!
    const clockDupEls: AtomicUiElement[] = [
      {
        ref: 'd1',
        source: 'detector',
        role: 'button',
        tag: 'icon',
        name: 'Slot (2) #i1 01:00',
        description: 'detector:slot #i1',
        disabled: false,
        bbox: { x: 100, y: 120, width: 40, height: 32 },
      },
      {
        ref: 'd2',
        source: 'detector',
        role: 'button',
        tag: 'icon',
        name: 'Slot (2) #i1 02:00',
        description: 'detector:slot #i1',
        disabled: false,
        bbox: { x: 110, y: 156, width: 40, height: 32 },
      },
      {
        ref: 'd3',
        source: 'detector',
        role: 'button',
        tag: 'icon',
        name: '01:00',
        disabled: false,
        bbox: { x: 100, y: 165, width: 36, height: 24 },
      },
      {
        ref: 'd4',
        source: 'detector',
        role: 'button',
        tag: 'icon',
        name: '02:00',
        disabled: false,
        bbox: { x: 108, y: 192, width: 36, height: 24 },
      },
    ]
    assignSpatialDuplicateEntityIds(clockDupEls)
    const ids = clockDupEls.map(e => e.entityId)
    expect(new Set(ids).size).toBe(4)
    const recomputedDefaultOrdIds = clockDupEls.map(e => computeStableEntityId(e))
    expect(new Set(recomputedDefaultOrdIds).size).toBe(4)
  })
})
