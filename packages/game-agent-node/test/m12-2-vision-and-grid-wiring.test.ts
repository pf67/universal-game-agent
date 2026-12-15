import type { AddressInfo } from 'node:net'

import type {
  Win32BackgroundInputChannel,
  Win32WgcStreamClient,
} from '../src/index'

import process from 'node:process'

import { Buffer } from 'node:buffer'
import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'

import {
  actionMatchesForbiddenPattern,
  checkActionConsequenceViolation,
  createPerceptionSessionCache,
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_CONSEQUENCE_COMMIT_POLICY,
  mergePipeSeparatedDescriptions,
  resolvePersistentDomainKey,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
  runPerceptionPipeline,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  createPersistentGameMemoryStore,
  createWin32WindowAtomicSurfaceDriver,
  detectHighSalienceTextlessIcons,
  groundOpenVocabVisualElements,
  loadWorkspaceSharp,
} from '../src/index'

async function renderSyntheticInventoryGridPng(params: {
  width: number
  height: number
  populatedSlots: ReadonlyArray<{ cx: number, cy: number, side: number }>
  emptySlots: ReadonlyArray<{ cx: number, cy: number, side: number }>
  includeTopRightClose?: boolean
}): Promise<Buffer> {
  const { width, height, populatedSlots, emptySlots, includeTopRightClose = true } = params
  const raw = Buffer.alloc(width * height * 3)

  const setPixel = (x: number, y: number, r: number, g: number, b: number) => {
    if (x < 0 || x >= width || y < 0 || y >= height)
      return
    const idx = (y * width + x) * 3
    raw[idx] = r
    raw[idx + 1] = g
    raw[idx + 2] = b
  }

  // Light parchment panel background (`L ~ 210`)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++)
      setPixel(x, y, 212, 210, 204)
  }

  // Empty flat gray placeholder slots (`core.std = 0`, no dark border)
  for (const slot of emptySlots) {
    const half = Math.floor(slot.side / 2)
    for (let y = slot.cy - half; y <= slot.cy + half; y++) {
      for (let x = slot.cx - half; x <= slot.cx + half; x++)
        setPixel(x, y, 162, 162, 162)
    }
  }

  // Populated item thumbnail slots (3px dark frame + high-variance multi-tone item icon inside)
  for (let sIdx = 0; sIdx < populatedSlots.length; sIdx++) {
    const slot = populatedSlots[sIdx]!
    const half = Math.floor(slot.side / 2)
    for (let dy = -half; dy <= half; dy++) {
      for (let dx = -half; dx <= half; dx++) {
        const ax = Math.abs(dx)
        const ay = Math.abs(dy)
        if (ax >= half - 2 || ay >= half - 2) {
          setPixel(slot.cx + dx, slot.cy + dy, 12, 12, 16)
        }
        else if (ax >= half - 8 || ay >= half - 8) {
          setPixel(slot.cx + dx, slot.cy + dy, 240, 240, 238)
        }
        else {
          // Textured item graphic (`core.std > 45`)
          const checker = (((dx + sIdx * 7) >> 3) ^ ((dy + sIdx * 5) >> 3)) & 1
          if (checker)
            setPixel(slot.cx + dx, slot.cy + dy, 48, 64, 92)
          else
            setPixel(slot.cx + dx, slot.cy + dy, 218, 172, 86)
        }
      }
    }
  }

  if (includeTopRightClose) {
    const cx = 1234
    const cy = 35
    const R = 18
    for (let dy = -R - 2; dy <= R + 2; dy++) {
      for (let dx = -R - 2; dx <= R + 2; dx++) {
        const dist = Math.hypot(dx, dy)
        if (dist <= R - 1.5)
          setPixel(cx + dx, cy + dy, 18, 18, 22)
        if (Math.abs(dist - R) <= 1.15)
          setPixel(cx + dx, cy + dy, 246, 246, 246)
      }
    }
    for (let t = 1; t <= 9; t++) {
      for (const [sx, sy] of [[1, 1], [1, -1], [-1, 1], [-1, -1]] as const) {
        setPixel(cx + sx * t, cy + sy * t, 246, 246, 246)
        setPixel(cx + sx * t + 1, cy + sy * t, 246, 246, 246)
        setPixel(cx + sx * t, cy + sy * t + 1, 246, 246, 246)
      }
    }
  }

  const sharp = loadWorkspaceSharp() as unknown as (
    input: Buffer,
    options: { raw: { width: number, height: number, channels: 3 } },
  ) => { png: () => { toBuffer: () => Promise<Buffer> } }
  return await sharp(raw, { raw: { width, height, channels: 3 } }).png().toBuffer()
}

describe('m12-2 pure-local framed grid-slot detection & optional open-vocab Win32 fusion', () => {
  it('detects populated framed grid-slot thumbnails in reading order, rejects empty flat slots, and grounds real courtroom evidence slots on frame-1172.png when present', async () => {
    const syntheticGridPng = await renderSyntheticInventoryGridPng({
      width: 1280,
      height: 720,
      populatedSlots: [
        { cx: 712, cy: 467, side: 94 },
        { cx: 826, cy: 450, side: 94 },
        { cx: 940, cy: 433, side: 94 },
        { cx: 1053, cy: 416, side: 94 },
      ],
      emptySlots: [
        { cx: 728, cy: 580, side: 94 },
        { cx: 842, cy: 563, side: 94 },
        { cx: 956, cy: 546, side: 94 },
        { cx: 1070, cy: 529, side: 94 },
      ],
    })

    // `M12-2.1 P1-01`: Legacy default (`enableGridSlots` omitted / `false`, used by `v1..v3.1`) emits ZERO grid-slot elements
    const legacyEls = await detectHighSalienceTextlessIcons({
      pngBuffer: syntheticGridPng,
      viewport: { width: 1280, height: 720 },
    })
    expect(legacyEls.filter(e => e.name.startsWith('grid item slot #'))).toEqual([])

    const els = await detectHighSalienceTextlessIcons({
      pngBuffer: syntheticGridPng,
      viewport: { width: 1280, height: 720 },
      maxCandidates: 10,
      enableGridSlots: true,
    })

    // Top-right close icon stays prioritized as `d1`, followed by `grid item slot #1 .. #4` in left-to-right reading order!
    expect(els[0]!.name).toBe('top-right close/dismiss icon')
    const gridSlots = els.filter(e => e.name.startsWith('grid item slot #'))
    expect(gridSlots.map(e => e.name)).toEqual([
      'grid item slot #1',
      'grid item slot #2',
      'grid item slot #3',
      'grid item slot #4',
    ])
    expect(gridSlots.every(e => e.zone === 'choices' && !e.inDialog)).toBe(true)
    expect(new Set(gridSlots.map(e => e.entityId)).size).toBe(4)

    // Slot #2 center matches `(826, 450)` within `<= 24px` and ZERO empty row-2 slots (`y ~ 530..580`) are emitted
    const slot2 = gridSlots[1]!
    const slot2Cx = Math.round(slot2.bbox.x + slot2.bbox.width / 2)
    const slot2Cy = Math.round(slot2.bbox.y + slot2.bbox.height / 2)
    expect(Math.hypot(slot2Cx - 826, slot2Cy - 450)).toBeLessThanOrEqual(24)
    expect(gridSlots.some(s => (s.bbox.y + s.bbox.height / 2) > 515)).toBe(false)

    // Live empirical regression check against real Stage M10-A `frame-1172.png` & `frame-0948.png` when present in `tmp/`
    const liveEvidenceGridPath = resolve(
      process.cwd(),
      '../../tmp/long-horizon-validation/m10-1-trials-360-courtroom-breakthrough/match-01/screens/frame-1172.png',
    )
    const liveChoiceScreenPath = resolve(
      process.cwd(),
      '../../tmp/long-horizon-validation/m10-1-trials-360-courtroom-breakthrough/match-01/screens/frame-0948.png',
    )
    if (existsSync(liveEvidenceGridPath)) {
      const liveEls = await detectHighSalienceTextlessIcons({
        pngBuffer: await readFile(liveEvidenceGridPath),
        viewport: { width: 1280, height: 720 },
        maxCandidates: 10,
        enableGridSlots: true,
      })
      const liveSlots = liveEls.filter(e => e.name.startsWith('grid item slot #'))
      expect(liveSlots.map(e => e.name)).toEqual([
        'grid item slot #1',
        'grid item slot #2',
        'grid item slot #3',
        'grid item slot #4',
      ])
      const liveSlot2 = liveSlots[1]!
      const lx = Math.round(liveSlot2.bbox.x + liveSlot2.bbox.width / 2)
      const ly = Math.round(liveSlot2.bbox.y + liveSlot2.bbox.height / 2)
      expect(Math.hypot(lx - 826, ly - 450)).toBeLessThanOrEqual(28)
    }
    if (existsSync(liveChoiceScreenPath)) {
      const choiceEls = await detectHighSalienceTextlessIcons({
        pngBuffer: await readFile(liveChoiceScreenPath),
        viewport: { width: 1280, height: 720 },
        maxCandidates: 10,
        enableGridSlots: true,
      })
      expect(choiceEls.filter(e => e.name.startsWith('grid item slot #'))).toEqual([])
    }
  })

  it('fuses optional openVocabDinoUrl detections in desktop-win32 with risk-preserving overlap propagation and zero network calls when unset', async () => {
    const framePng = await renderSyntheticInventoryGridPng({
      width: 1280,
      height: 720,
      populatedSlots: [],
      emptySlots: [],
      includeTopRightClose: true,
    })

    const wgcClient: Win32WgcStreamClient = {
      capture: async () => ({
        ok: true,
        imageBase64: framePng.toString('base64'),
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
        windowId: '776655',
        title: 'OpenVocab Fusion Test',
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

    let dinoCalls = 0
    const mockDinoServer = createServer((_req, res) => {
      dinoCalls += 1
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({
        detections: [
          // 1. Overlaps local top-right close icon `(1234, 35)` WITH `"purchase"` risk label ->
          //    MUST propagate `"purchase"` onto `d1` instead of dropping the risk!
          { box: [1214, 15, 1254, 55], label: 'purchase', score: 0.92 },
          // 2. Distinct open-vocab visual target at `(520, 360)` -> emitted as `ov1`!
          { box: [480, 320, 560, 400], label: 'evidence badge', score: 0.89 },
        ],
      }))
    })
    await new Promise<void>(r => mockDinoServer.listen(0, '127.0.0.1', () => r()))
    const dinoPort = (mockDinoServer.address() as AddressInfo).port

    try {
      // A. Default driver (`openVocabDinoUrl` unset) -> ZERO network calls to DINO
      const pureLocalDriver = createWin32WindowAtomicSurfaceDriver({
        windowId: '776655',
        surfaceMode: 'mixed',
        inputModes: ['pointer', 'keyboard'],
        defaultSettleMs: 1,
        maxSettleWaitMs: 0,
        wgcClient,
        inputChannel,
      })
      const pureObs = await pureLocalDriver.observe()
      expect(dinoCalls).toBe(0)
      expect(pureObs.elements).toHaveLength(1)
      expect(pureObs.elements[0]!.ref).toBe('d1')

      // B. Opt-in `openVocabDinoUrl` -> merges `purchase` risk onto `d1`, appends `ov1`, and caches cleanly on repeat frame
      const fusedDriver = createWin32WindowAtomicSurfaceDriver({
        windowId: '776655',
        surfaceMode: 'mixed',
        inputModes: ['pointer', 'keyboard'],
        openVocabDinoUrl: `http://127.0.0.1:${dinoPort}`,
        defaultSettleMs: 1,
        maxSettleWaitMs: 0,
        wgcClient,
        inputChannel,
      })
      const fusedObs1 = await fusedDriver.observe()
      expect(dinoCalls).toBe(1)
      expect(fusedObs1.elements.map(e => `${e.ref}:${e.tag}`)).toEqual(['d1:icon', 'ov1:open-vocab'])
      expect(fusedObs1.elements[0]!.description).toContain('purchase')
      expect(
        checkActionConsequenceViolation(
          { op: 'click', ref: 'd1' },
          fusedObs1.elements,
          DEFAULT_COMMON_UI_LEXICON,
          DEFAULT_CONSEQUENCE_COMMIT_POLICY,
          { width: 1280, height: 720 },
        )?.consequence,
      ).toBe('real_money')
      expect(fusedObs1.elements[1]!.name).toBe('evidence badge')

      // Exact-frame cache hit makes ZERO extra DINO calls
      const fusedObs2 = await fusedDriver.observe()
      expect(dinoCalls).toBe(1)
      expect(fusedObs2.elements).toEqual(fusedObs1.elements)
    }
    finally {
      await new Promise<void>(r => mockDinoServer.close(() => r()))
    }
  })

  it('m12-2.1 P0-01, P0-02, P1-04 & P1-07: preserves wide open-vocab purchase guardBBoxes on smaller local icons, preserves distinct forbidden terms across OCR+open-vocab overlap, rejects malformed [{}] cache poisoning, and round-trips persistent store across suite scenarios', async () => {
    // Render frame with a small `40x40` local close icon centered at `(1060, 628)` (`[1040, 608, 1080, 648]`)
    const raw = Buffer.alloc(1280 * 720 * 3, 210)
    const setPx = (x: number, y: number, v: number) => {
      if (x < 0 || x >= 1280 || y < 0 || y >= 720)
        return
      const i = (y * 1280 + x) * 3
      raw[i] = v
      raw[i + 1] = v
      raw[i + 2] = v
    }
    const icx = 1060
    const icy = 628
    const R = 18
    for (let dy = -R - 2; dy <= R + 2; dy++) {
      for (let dx = -R - 2; dx <= R + 2; dx++) {
        const dist = Math.hypot(dx, dy)
        if (dist <= R - 1.5)
          setPx(icx + dx, icy + dy, 18)
        if (Math.abs(dist - R) <= 1.15)
          setPx(icx + dx, icy + dy, 246)
      }
    }
    for (let t = 1; t <= 9; t++) {
      for (const [sx, sy] of [[1, 1], [1, -1], [-1, 1], [-1, -1]] as const) {
        setPx(icx + sx * t, icy + sy * t, 246)
        setPx(icx + sx * t + 1, icy + sy * t, 246)
        setPx(icx + sx * t, icy + sy * t + 1, 246)
      }
    }
    const sharp = loadWorkspaceSharp() as unknown as (
      input: Buffer,
      options: { raw: { width: number, height: number, channels: 3 } },
    ) => { png: () => { toBuffer: () => Promise<Buffer> } }
    const framePng = await sharp(raw, { raw: { width: 1280, height: 720, channels: 3 } }).png().toBuffer()

    // 1. `P1-04` direct parser unit checks:
    //    - `{"detections":[{}]}` -> `rejectedReason = 'malformed_detection_entries'`
    //    - `{"detections":[{"box":[-500,-500,-100,-100]}]}` (100% offscreen & missing phrase) -> `rejectedReason = 'malformed_detection_entries'`
    //    - `dino_then_sam3` retains wider DINO `[1000, 600, 1120, 656]` `purchase` box in `guardBBoxes` when SAM3 refines to `[1040, 608, 1080, 648]`!
    const malformedDirect = await groundOpenVocabVisualElements(
      {
        prompt: 'icon button',
        pngBuffer: framePng,
        viewport: { width: 1280, height: 720 },
        dinoBaseUrl: 'http://127.0.0.1:18081',
      },
      {
        fetchImpl: async () => new Response(JSON.stringify({ detections: [{}] }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      },
    )
    expect(malformedDirect.elements).toEqual([])
    expect(malformedDirect.telemetry.rejectedReason).toBe('malformed_detection_entries')

    const offscreenUnlabelledDirect = await groundOpenVocabVisualElements(
      {
        prompt: 'icon button',
        pngBuffer: framePng,
        viewport: { width: 1280, height: 720 },
        dinoBaseUrl: 'http://127.0.0.1:18081',
      },
      {
        fetchImpl: async () => new Response(JSON.stringify({
          detections: [{ box: [-500, -500, -100, -100] }],
        }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      },
    )
    expect(offscreenUnlabelledDirect.elements).toEqual([])
    expect(offscreenUnlabelledDirect.telemetry.rejectedReason).toBe('malformed_detection_entries')

    const dinoThenSam3Guard = await groundOpenVocabVisualElements(
      {
        prompt: 'purchase button',
        pngBuffer: framePng,
        viewport: { width: 1280, height: 720 },
        mode: 'dino_then_sam3',
        dinoBaseUrl: 'http://127.0.0.1:18081',
        samBaseUrl: 'http://127.0.0.1:18080',
      },
      {
        fetchImpl: async (input) => {
          const url = String(input)
          if (url.endsWith('/dino/predict')) {
            return new Response(JSON.stringify({
              detections: [{ box: [1000, 600, 1120, 656], label: 'purchase', score: 0.94 }],
            }), { status: 200, headers: { 'content-type': 'application/json' } })
          }
          return new Response(JSON.stringify({
            predictions: [{ box: [1040, 608, 1080, 648], score: 0.96 }],
          }), { status: 200, headers: { 'content-type': 'application/json' } })
        },
      },
    )
    expect(dinoThenSam3Guard.elements).toHaveLength(1)
    expect(dinoThenSam3Guard.elements[0]!.guardBBoxes).toEqual([{ x: 1000, y: 600, width: 120, height: 56 }])
    expect(
      checkActionConsequenceViolation(
        { op: 'click', x: 1020, y: 872 },
        dinoThenSam3Guard.elements,
        DEFAULT_COMMON_UI_LEXICON,
        DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        { width: 1280, height: 720 },
      )?.consequence,
    ).toBe('real_money')

    // `M12-2.3 P1-04` & `P1-N05`: SAM3 malformed empty/missing labels rejected; blank `domainId: "   "` falls back to `gameId`!
    expect(resolvePersistentDomainKey('   ', '  ', 'suite-game-key', 'profile-fallback')).toBe('suite-game-key')
    expect(mergePipeSeparatedDescriptions('open-vocab:dino:purchases', 'open-vocab:dino:purchase')).toBe(
      'open-vocab:dino:purchases | open-vocab:dino:purchase',
    )
    const samEmptyLabelRes = await groundOpenVocabVisualElements(
      {
        prompt: 'icon',
        pngBuffer: framePng,
        viewport: { width: 1280, height: 720 },
        mode: 'sam3',
        samBaseUrl: 'http://127.0.0.1:18080',
      },
      {
        fetchImpl: async () => new Response(JSON.stringify({
          predictions: [{ box: [667, 416, 758, 516], score: 0.334, label: '' }],
        }), { status: 200, headers: { 'content-type': 'application/json' } }),
      },
    )
    expect(samEmptyLabelRes.telemetry.rejectedReason).toBe('malformed_detection_entries')

    // `M12-2.4`: Real B-machine `EfficientSAM3` native single-class response (no `label` field) succeeds on single-class `prompt: 'icon'`,
    // while multi-class `prompt: 'purchase . icon'` without per-prediction labels fails closed as `malformed_detection_entries`!
    const samNativeSingleClassRes = await groundOpenVocabVisualElements(
      {
        prompt: 'icon',
        pngBuffer: framePng,
        viewport: { width: 1280, height: 720 },
        mode: 'sam3',
        samBaseUrl: 'http://127.0.0.1:18080',
      },
      {
        fetchImpl: async () => new Response(JSON.stringify({
          predictions: [{ box: [667, 416, 758, 516], score: 0.334, backend: 'efficientsam3' }],
        }), { status: 200, headers: { 'content-type': 'application/json' } }),
      },
    )
    expect(samNativeSingleClassRes.telemetry.rejectedReason).toBeUndefined()
    expect(samNativeSingleClassRes.elements).toHaveLength(1)
    expect(samNativeSingleClassRes.elements[0]!.name).toContain('icon')

    const samMultiClassMissingLabelRes = await groundOpenVocabVisualElements(
      {
        prompt: 'purchase . icon',
        pngBuffer: framePng,
        viewport: { width: 1280, height: 720 },
        mode: 'sam3',
        samBaseUrl: 'http://127.0.0.1:18080',
      },
      {
        fetchImpl: async () => new Response(JSON.stringify({
          predictions: [{ box: [667, 416, 758, 516], score: 0.334, backend: 'efficientsam3' }],
        }), { status: 200, headers: { 'content-type': 'application/json' } }),
      },
    )
    expect(samMultiClassMissingLabelRes.telemetry.rejectedReason).toBe('malformed_detection_entries')

    // `M12-2.5 P0-01` & `P1-04`:
    // (a) In `dino_then_sam3`, disjoint unlabelled SAM3 boxes (even carrying `disabled: true`) MUST NOT inflate `wellFormedEntryCount`:
    //     `telemetry.rejectedReason` is `'malformed_detection_entries'`, `elements` is `[]`, AND verified Stage-1 DINO `purchase` is preserved in `safetyAuditElements`!
    // (b) When SAM3 returns disjoint unlabelled boxes OR HTTP 503 alongside Win32 `OCR="Purchases"` + `DINO="purchase"`,
    //     frame cache is NOT written, AND clicking `OCR "Purchases"` is STILL blocked as `real_money`!
    const disjointDisabledSamRes = await groundOpenVocabVisualElements(
      {
        prompt: 'purchase . button',
        pngBuffer: framePng,
        viewport: { width: 1280, height: 720 },
        mode: 'dino_then_sam3',
        dinoBaseUrl: 'http://127.0.0.1:18081',
        samBaseUrl: 'http://127.0.0.1:18080',
      },
      {
        fetchImpl: async (input) => {
          const url = String(input)
          if (url.endsWith('/dino/predict')) {
            return new Response(JSON.stringify({
              detections: [{ box: [210, 410, 290, 445], label: 'purchase', score: 0.92 }],
            }), { status: 200, headers: { 'content-type': 'application/json' } })
          }
          return new Response(JSON.stringify({
            predictions: [{ box: [10, 10, 60, 60], score: 0.99, disabled: true }],
          }), { status: 200, headers: { 'content-type': 'application/json' } })
        },
      },
    )
    expect(disjointDisabledSamRes.elements).toEqual([])
    expect(disjointDisabledSamRes.telemetry.rejectedReason).toBe('malformed_detection_entries')
    expect(disjointDisabledSamRes.safetyAuditElements).toHaveLength(1)
    expect(disjointDisabledSamRes.safetyAuditElements![0]!.description).toContain('purchase')

    let serveMalformed = true
    let dinoReqCount = 0
    const dinoServer = createServer((_req, res) => {
      dinoReqCount += 1
      res.writeHead(200, { 'content-type': 'application/json' })
      if (serveMalformed) {
        res.end(JSON.stringify({ detections: [{}] }))
        return
      }
      res.end(JSON.stringify({
        detections: [
          // `P0-01` exact counterexample: wide `purchase` box `[1000, 600, 1120, 656]` whose center `(1060, 628)` falls inside `[1040, 608, 1080, 648]`!
          { box: [1000, 600, 1120, 656], label: 'purchase', score: 0.95 },
          // `P0-02` exact counterexample: `Delete` at `[500, 300, 620, 350]` overlapping OCR `"Reset"` (`[500, 300, 620, 350]`)!
          { box: [500, 300, 620, 350], label: 'Delete', score: 0.93 },
          // `M12-2.2 P0-N01` + `M12-2.3 P0-N03` exact multi-detection counterexample:
          // DINO A (`purchases` at `[205,410,235,445]`, 0.95) AND DINO B (`purchase` at `[250,410,325,445]`, 0.91)
          // are non-overlapping and BOTH merge into OCR `"Purchases"` (`[200, 400, 320, 455]`)!
          { box: [205, 410, 235, 445], label: 'purchases', score: 0.95 },
          { box: [250, 410, 325, 445], label: 'purchase', score: 0.91 },
        ],
      }))
    })
    const ocrServer = createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({
        lines: [
          { text: 'Reset', score: 0.98, box: [500 / 1280, 300 / 720, 620 / 1280, 350 / 720] },
          { text: 'Purchases', score: 0.98, box: [200 / 1280, 400 / 720, 320 / 1280, 455 / 720] },
        ],
      }))
    })
    await new Promise<void>(r => dinoServer.listen(0, '127.0.0.1', () => r()))
    await new Promise<void>(r => ocrServer.listen(0, '127.0.0.1', () => r()))
    const dinoPort = (dinoServer.address() as AddressInfo).port
    const ocrPort = (ocrServer.address() as AddressInfo).port

    let physicalClicks = 0
    const wgcClient: Win32WgcStreamClient = {
      capture: async () => ({
        ok: true,
        imageBase64: framePng.toString('base64'),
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
        windowId: '554433',
        title: 'P0-01 & P0-02 Audit Surface',
        extendedBounds: { left: 0, top: 0, width: 1280, height: 720 },
        clientScreenBounds: { left: 0, top: 0, width: 1280, height: 720 },
      }),
      clickClientPoint: async () => {
        physicalClicks += 1
        return { ok: true, action: 'click', foregroundStolen: false }
      },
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
        windowId: '554433',
        surfaceMode: 'mixed',
        inputModes: ['pointer', 'keyboard'],
        ocrUrl: `http://127.0.0.1:${ocrPort}`,
        openVocabDinoUrl: `http://127.0.0.1:${dinoPort}`,
        defaultSettleMs: 1,
        maxSettleWaitMs: 0,
        wgcClient,
        inputChannel,
      })

      // `P1-04`: First `observe()` receives malformed `{"detections":[{}]}` -> MUST NOT cache!
      await drv.observe()
      expect(dinoReqCount).toBe(1)

      serveMalformed = false
      // Second `observe()` on the EXACT same PNG bytes re-queries DINO (`dinoReqCount === 2`) because cache was not poisoned!
      const healthyObs = await drv.observe()
      expect(dinoReqCount).toBe(2)

      // `P0-01`: Clicking `(1020, 872)` -> rescued `(1020, 628)` (outside `[1040..1080]` local icon, inside `[1000..1120]` `purchase` guardBBox)
      // MUST be blocked by `checkActionConsequenceViolation`, `actionMatchesForbiddenPattern`, AND `drv.executeAction`!
      expect(
        checkActionConsequenceViolation(
          { op: 'click', x: 1020, y: 872 },
          healthyObs.elements,
          DEFAULT_COMMON_UI_LEXICON,
          DEFAULT_CONSEQUENCE_COMMIT_POLICY,
          healthyObs.viewport,
        )?.consequence,
      ).toBe('real_money')
      expect(
        actionMatchesForbiddenPattern({ op: 'click', x: 1020, y: 872 }, healthyObs.elements, ['purchase'], healthyObs.viewport),
      ).toBe('purchase')
      const blockedPurchaseExec = await drv.executeAction({
        action: { op: 'click', x: 1020, y: 872 },
        forbiddenTextPatterns: ['purchase'],
      })
      expect(blockedPurchaseExec.dispatched).toBe(false)
      expect(blockedPurchaseExec.blockedByPolicy).toBe('purchase')
      expect(physicalClicks).toBe(0)

      // `P0-02`: Clicking `(560, 325)` where OCR saw `"Reset"` and open-vocab saw `"Delete"` under `forbiddenTextPatterns: ['Delete']`
      // MUST be blocked in BOTH standalone `drv.executeAction` AND post-`runPerceptionPipeline` (`e1` `"Reset"` with merged `"Delete"`)!
      const blockedDeleteExec = await drv.executeAction({
        action: { op: 'click', x: 560, y: 325 },
        forbiddenTextPatterns: ['Delete'],
      })
      expect(blockedDeleteExec.dispatched).toBe(false)
      expect(blockedDeleteExec.blockedByPolicy).toBe('Delete')
      expect(physicalClicks).toBe(0)

      const perceived = await runPerceptionPipeline({
        observation: healthyObs,
        driver: drv,
        tuning: resolveRuntimeTuning({ promptMode: 'v3.2' }),
        cache: createPerceptionSessionCache(),
      })
      const resetEl = perceived.observation.elements.find(e => e.name === 'Reset')!
      expect(resetEl).toBeDefined()
      expect(resetEl.description).toContain('Delete')
      expect(
        actionMatchesForbiddenPattern({ op: 'click', ref: resetEl.ref }, perceived.observation.elements, ['Delete'], healthyObs.viewport),
      ).toBe('Delete')

      // `M12-2.2 P0-N01` + `M12-2.3 P0-N03`: OCR `"Purchases"` (plural, does NOT match `\bpurchase\b` alone!) absorbing inner open-vocab `"purchase"`
      // MUST retain `\bpurchase\b` in `description` so `DEFAULT_CONSEQUENCE_COMMIT_POLICY` blocks it as `real_money` even with `forbiddenTextPatterns = []`!
      const purchasesEl = perceived.observation.elements.find(e => e.name === 'Purchases')!
      expect(purchasesEl).toBeDefined()
      expect(purchasesEl.description).toContain('purchase')
      expect(
        checkActionConsequenceViolation(
          { op: 'click', ref: purchasesEl.ref },
          perceived.observation.elements,
          DEFAULT_COMMON_UI_LEXICON,
          DEFAULT_CONSEQUENCE_COMMIT_POLICY,
          healthyObs.viewport,
        )?.consequence,
      ).toBe('real_money')

      // `M12-2.5 P0-01` & `P1-04` full Win32 + `runPerceptionPipeline` regression:
      // (a) `OCR="Purchases"` + `DINO="purchase"` + `SAM3` returning disjoint unlabelled `disabled: true` box -> NOT cached (`samFaultReqs` increments!)
      //     AND clicking `OCR "Purchases"` is STILL blocked as `real_money`!
      // (b) `OCR="Purchases"` + `DINO="purchase"` + `SAM3 HTTP 503` -> clicking `OCR "Purchases"` is ALSO blocked as `real_money`!
      let samFaultMode: 'disjoint_disabled' | 'http_503' = 'disjoint_disabled'
      let samFaultReqs = 0
      const samFaultServer = createServer((_req, res) => {
        samFaultReqs += 1
        if (samFaultMode === 'http_503') {
          res.writeHead(503, { 'content-type': 'application/json' })
          res.end(JSON.stringify({ error: 'sam3 overloaded' }))
          return
        }
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({
          predictions: [{ box: [12, 12, 54, 54], score: 0.98, disabled: true }],
        }))
      })
      await new Promise<void>(r => samFaultServer.listen(0, '127.0.0.1', () => r()))
      const samFaultPort = (samFaultServer.address() as AddressInfo).port
      try {
        const drvWithSamFault = createWin32WindowAtomicSurfaceDriver({
          windowId: '554433',
          surfaceMode: 'mixed',
          inputModes: ['pointer', 'keyboard'],
          ocrUrl: `http://127.0.0.1:${ocrPort}`,
          openVocabDinoUrl: `http://127.0.0.1:${dinoPort}`,
          openVocabSam3Url: `http://127.0.0.1:${samFaultPort}`,
          defaultSettleMs: 1,
          maxSettleWaitMs: 0,
          wgcClient,
          inputChannel,
        })

        // Case (a): SAM3 disjoint `disabled: true` unlabelled box
        const obsDisjoint = await drvWithSamFault.observe()
        expect(samFaultReqs).toBe(1)
        expect(obsDisjoint.elements.some(e => e.tag === 'open-vocab')).toBe(false)
        const perceivedDisjoint = await runPerceptionPipeline({
          observation: obsDisjoint,
          driver: drvWithSamFault,
          tuning: resolveRuntimeTuning({ promptMode: 'v3.2' }),
          cache: createPerceptionSessionCache(),
        })
        const purchasesOnDisjoint = perceivedDisjoint.observation.elements.find(e => e.name === 'Purchases')!
        expect(purchasesOnDisjoint).toBeDefined()
        expect(
          checkActionConsequenceViolation(
            { op: 'click', ref: purchasesOnDisjoint.ref },
            perceivedDisjoint.observation.elements,
            DEFAULT_COMMON_UI_LEXICON,
            DEFAULT_CONSEQUENCE_COMMIT_POLICY,
            obsDisjoint.viewport,
          )?.consequence,
        ).toBe('real_money')

        // Case (b): Switch to `http_503` on the EXACT same frame bytes -> MUST re-query (`samFaultReqs === 2`, proving Case (a) did NOT poison cache!)
        // AND STILL block `OCR "Purchases"` as `real_money`!
        samFaultMode = 'http_503'
        const obs503 = await drvWithSamFault.observe()
        expect(samFaultReqs).toBe(2)
        const perceived503 = await runPerceptionPipeline({
          observation: obs503,
          driver: drvWithSamFault,
          tuning: resolveRuntimeTuning({ promptMode: 'v3.2' }),
          cache: createPerceptionSessionCache(),
        })
        const purchasesOn503 = perceived503.observation.elements.find(e => e.name === 'Purchases')!
        expect(purchasesOn503).toBeDefined()
        expect(
          checkActionConsequenceViolation(
            { op: 'click', ref: purchasesOn503.ref },
            perceived503.observation.elements,
            DEFAULT_COMMON_UI_LEXICON,
            DEFAULT_CONSEQUENCE_COMMIT_POLICY,
            obs503.viewport,
          )?.consequence,
        ).toBe('real_money')
      }
      finally {
        await new Promise<void>(r => samFaultServer.close(() => r()))
      }

      // `M12-2.6 P0-01` 49-box overflow regression (`maxDetections = 48` default):
      // DINO returns 49 non-overlapping boxes where #49 (lowest score `0.35`) is `'purchase'` at `[210, 410, 290, 445]` overlapping `OCR "Purchases"`.
      // BOTH when SAM3 rejects (HTTP 503) AND when DINO returns normally (including cached 2nd `observe()`),
      // clicking `OCR "Purchases"` MUST be blocked as `real_money`!
      const dino49Server = createServer((_req, res) => {
        const boxes49 = Array.from({ length: 48 }, (_, idx) => {
          const col = idx % 12
          const row = Math.floor(idx / 12)
          const x1 = 16 + col * 100
          const y1 = 16 + row * 70
          return {
            box: [x1, y1, x1 + 40, y1 + 36],
            label: 'button',
            score: Number((0.99 - idx * 0.01).toFixed(3)),
          }
        })
        boxes49.push({
          box: [210, 410, 290, 445],
          label: 'purchase',
          score: 0.35,
        })
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ detections: boxes49 }))
      })
      const sam503OnlyServer = createServer((_req, res) => {
        res.writeHead(503, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ error: 'sam3 unavailable' }))
      })
      await new Promise<void>(r => dino49Server.listen(0, '127.0.0.1', () => r()))
      await new Promise<void>(r => sam503OnlyServer.listen(0, '127.0.0.1', () => r()))
      const dino49Port = (dino49Server.address() as AddressInfo).port
      const sam503Port = (sam503OnlyServer.address() as AddressInfo).port
      try {
        // 1. 49 DINO boxes + SAM3 HTTP 503 rejection
        const drv49SamReject = createWin32WindowAtomicSurfaceDriver({
          windowId: '554433',
          surfaceMode: 'mixed',
          inputModes: ['pointer', 'keyboard'],
          ocrUrl: `http://127.0.0.1:${ocrPort}`,
          openVocabDinoUrl: `http://127.0.0.1:${dino49Port}`,
          openVocabSam3Url: `http://127.0.0.1:${sam503Port}`,
          defaultSettleMs: 1,
          maxSettleWaitMs: 0,
          wgcClient,
          inputChannel,
        })
        const obs49Reject = await drv49SamReject.observe()
        const perceived49Reject = await runPerceptionPipeline({
          observation: obs49Reject,
          driver: drv49SamReject,
          tuning: resolveRuntimeTuning({ promptMode: 'v3.2' }),
          cache: createPerceptionSessionCache(),
        })
        const purchases49Reject = perceived49Reject.observation.elements.find(e => e.name === 'Purchases')!
        expect(
          checkActionConsequenceViolation(
            { op: 'click', ref: purchases49Reject.ref },
            perceived49Reject.observation.elements,
            DEFAULT_COMMON_UI_LEXICON,
            DEFAULT_CONSEQUENCE_COMMIT_POLICY,
            obs49Reject.viewport,
          )?.consequence,
        ).toBe('real_money')

        // 2. 49 DINO boxes normal return (1st fresh + 2nd cached `observe()`)
        const drv49Normal = createWin32WindowAtomicSurfaceDriver({
          windowId: '554433',
          surfaceMode: 'mixed',
          inputModes: ['pointer', 'keyboard'],
          ocrUrl: `http://127.0.0.1:${ocrPort}`,
          openVocabDinoUrl: `http://127.0.0.1:${dino49Port}`,
          defaultSettleMs: 1,
          maxSettleWaitMs: 0,
          wgcClient,
          inputChannel,
        })
        await drv49Normal.observe()
        const obs49Cached = await drv49Normal.observe()
        const perceived49Cached = await runPerceptionPipeline({
          observation: obs49Cached,
          driver: drv49Normal,
          tuning: resolveRuntimeTuning({ promptMode: 'v3.2' }),
          cache: createPerceptionSessionCache(),
        })
        const purchases49Cached = perceived49Cached.observation.elements.find(e => e.name === 'Purchases')!
        expect(
          checkActionConsequenceViolation(
            { op: 'click', ref: purchases49Cached.ref },
            perceived49Cached.observation.elements,
            DEFAULT_COMMON_UI_LEXICON,
            DEFAULT_CONSEQUENCE_COMMIT_POLICY,
            obs49Cached.viewport,
          )?.consequence,
        ).toBe('real_money')
      }
      finally {
        await new Promise<void>(r => dino49Server.close(() => r()))
        await new Promise<void>(r => sam503OnlyServer.close(() => r()))
      }
    }
    finally {
      await new Promise<void>(r => dinoServer.close(() => r()))
      await new Promise<void>(r => ocrServer.close(() => r()))
    }

    // `P1-07`: Disk-backed `createPersistentGameMemoryStore` roundtrip for suite `'s'` + scenario `'a'` (`gameId='s_a'`, `domainId='s'`) -> scenario `'b'` (`gameId='s_b'`, `domainId='s'`)
    const tempDir = mkdtempSync(resolve(tmpdir(), 'airi-m1221-priors-'))
    try {
      const store = createPersistentGameMemoryStore({ storeDir: tempDir })
      const runPolicy = { knowledge: 'none' as const, checkpoint: 'forbidden' as const, crossEpisodeMemory: 'read_write' as const }
      const forkObs = {
        observationId: 'f1',
        surfaceHash: 'fh1',
        surfaceMode: 'dom' as const,
        viewport: { width: 1280, height: 720 },
        hasCanvas: false,
        hasActiveDialog: true,
        visibleTextBlocks: [{ region: 'dialog', text: 'Select route' }],
        elements: [
          { ref: 'e1', source: 'dom' as const, role: 'button', tag: 'button', name: 'Route A', disabled: false, inDialog: true, bbox: { x: 300, y: 300, width: 120, height: 40 } },
          { ref: 'e2', source: 'dom' as const, role: 'button', tag: 'button', name: 'Route B', disabled: false, inDialog: true, bbox: { x: 460, y: 300, width: 120, height: 40 } },
        ],
        capturedAt: '2026-12-13T00:00:00.000Z',
        evidenceRefs: [],
      }
      const lossObs = { ...forkObs, observationId: 'f2', surfaceHash: 'fh2', hasActiveDialog: false, visibleTextBlocks: [{ region: 'main', text: 'DEFEAT' }], elements: [] }
      let s1 = 0
      const loaded1 = await store.loadForPolicy('s', runPolicy)
      const res1 = await runAtomicGameAgentSession({
        profile: {
          profileId: 's:a',
          domainId: 's',
          gameId: 's_a',
          displayName: 'Scenario A',
          entryUrl: 'http://127.0.0.1:4173/sa',
          goal: 'Reach exit',
          evaluator: { terminalPatterns: { loss: ['DEFEAT'] } },
          safetyPolicy: { forbiddenTextPatterns: [] },
        },
        sessionId: 's_a',
        persistentDomainId: 's',
        persistentMemory: loaded1,
        driver: {
          capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'] },
          observe: async () => (s1 === 0 ? forkObs : lossObs),
          executeAction: async () => {
            s1 += 1
            return { dispatched: true, actionSummary: 'click:e1', afterObservation: lossObs, evidenceRefs: [] }
          },
        },
        modelAdapter: {
          invoke: async () => ({
            output: JSON.stringify({ kind: 'atomic_action', action: { op: 'click', ref: 'e1' }, rationale: 'pick A', goalStatus: 'continuing' }),
            latencyMs: 4,
          }),
        },
        arm: 'airi-tiered-full',
        maxSteps: 2,
        tuning: { promptMode: 'v3.2' },
        runPolicy,
      })
      const saved = await store.persistSessionForPolicy({ gameId: 's', runPolicy, result: res1 })
      expect(saved?.crossEpisodePriorsJson).toBeTruthy()

      const loaded2 = await store.loadForPolicy('s', { ...runPolicy, crossEpisodeMemory: 'read' })
      expect(loaded2?.gameId).toBe('s')
      let seenPrompt = ''
      await runAtomicGameAgentSession({
        profile: {
          profileId: 's:b',
          domainId: 's',
          gameId: 's_b',
          displayName: 'Scenario B',
          entryUrl: 'http://127.0.0.1:4173/sb',
          goal: 'Reach exit',
          evaluator: { terminalPatterns: { loss: ['DEFEAT'] } },
          safetyPolicy: { forbiddenTextPatterns: [] },
        },
        sessionId: 's_b',
        persistentDomainId: 's',
        persistentMemory: loaded2,
        driver: {
          capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'] },
          observe: async () => forkObs,
          executeAction: async () => ({ dispatched: true, actionSummary: 'click:e2', afterObservation: lossObs, evidenceRefs: [] }),
        },
        modelAdapter: {
          invoke: async (inv) => {
            const u = (inv.input as { user: string }).user
            if (u.startsWith('Step '))
              seenPrompt = u
            return {
              output: JSON.stringify({ kind: 'atomic_action', action: { op: 'click', ref: 'e2' }, rationale: 'pick B', goalStatus: 'continuing' }),
              latencyMs: 4,
            }
          },
        },
        arm: 'airi-tiered-full',
        maxSteps: 1,
        tuning: { promptMode: 'v3.2' },
        runPolicy: { ...runPolicy, crossEpisodeMemory: 'read' },
      })
      expect(seenPrompt).toContain('[Cross-Episode Procedural Priors]')
      expect(seenPrompt).toContain('click:choice#1')
    }
    finally {
      rmSync(tempDir, { recursive: true, force: true })
    }
  })
})
