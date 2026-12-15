import type {
  Win32ActionAuditReceipt,
  Win32BackgroundInputChannel,
  Win32WgcStreamClient,
} from '../src/index'

import { Buffer } from 'node:buffer'

import {
  createPerceptionSessionCache,
  DEFAULT_RUNTIME_TUNING,
  runAtomicGameAgentSession,
  runPerceptionPipeline,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  computeClientCropRegion,
  createWin32WindowAtomicSurfaceDriver,
  loadWorkspaceSharp,
  resolveVirtualKeyToken,
  WIN32_BACKGROUND_DAEMON_SCRIPT,
} from '../src/index'

async function makeSolidOrBandedPng(params: {
  width: number
  height: number
  topBarHeight?: number
  topBarRgb?: [number, number, number]
  bodyRgb: [number, number, number]
  patchRect?: { x: number, y: number, w: number, h: number, rgb: [number, number, number] }
}): Promise<Buffer> {
  const { width, height, topBarHeight = 0, topBarRgb = [240, 20, 20], bodyRgb, patchRect } = params
  const raw = Buffer.alloc(width * height * 3)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let [r, g, b] = y < topBarHeight ? topBarRgb : bodyRgb
      if (
        patchRect
        && x >= patchRect.x
        && x < patchRect.x + patchRect.w
        && y >= patchRect.y
        && y < patchRect.y + patchRect.h
      ) {
        ;[r, g, b] = patchRect.rgb
      }
      const idx = (y * width + x) * 3
      raw[idx] = r
      raw[idx + 1] = g
      raw[idx + 2] = b
    }
  }
  const sharp = loadWorkspaceSharp() as unknown as (
    input: Buffer,
    options: { raw: { width: number, height: number, channels: 3 } },
  ) => { png: () => { toBuffer: () => Promise<Buffer> } }
  return await sharp(raw, { raw: { width, height, channels: 3 } }).png().toBuffer()
}

describe('m5-1 pure-Node desktop-win32 driver and D1-D4 guardrails', () => {
  it('enforces Guardrail D2: zero focus-stealing / physical-input / clipboard Win32 APIs in daemon script and non-extended KP_* virtual key mapping', () => {
    const forbiddenApis = [
      'SetForegroundWindow',
      'BringWindowToTop',
      'SwitchToThisWindow',
      'SetCursorPos',
      'mouse_event',
      'SendInput',
      'SendKeys',
      'Clipboard',
      'AttachThreadInput',
      'SetActiveWindow',
      /\bSetFocus\s*\(/,
    ]
    for (const api of forbiddenApis) {
      if (typeof api === 'string')
        expect(WIN32_BACKGROUND_DAEMON_SCRIPT).not.toContain(api)
      else
        expect(WIN32_BACKGROUND_DAEMON_SCRIPT).not.toMatch(api)
    }

    const keyMap = {
      up: 'KP_UP',
      a: 'KP_HOME',
      start: 'KP_ADD',
      confirm: 'ENTER',
    }
    const kpUp = resolveVirtualKeyToken('up', keyMap)
    expect(kpUp.virtualKey).toBe(0x26)
    expect(kpUp.isNumpadToken).toBe(true)
    expect(kpUp.isExtended).toBe(false)

    const arrowUp = resolveVirtualKeyToken('ArrowUp')
    expect(arrowUp.virtualKey).toBe(0x26)
    expect(arrowUp.isNumpadToken).toBe(false)
    expect(arrowUp.isExtended).toBe(true)

    const kpStart = resolveVirtualKeyToken('start', keyMap)
    expect(kpStart.virtualKey).toBe(0x6B)
    expect(kpStart.isExtended).toBe(false)

    const confirmKey = resolveVirtualKeyToken('confirm', keyMap)
    expect(confirmKey.virtualKey).toBe(0x0D)
  })

  it('enforces Guardrail D3: crops DWMWA_EXTENDED_FRAME_BOUNDS (title bar + menu bar + border) to exact 1:1 GetClientRect coordinates', async () => {
    // Outer WGC frame: 816x660 (8px left/right/bottom border + 52px top title+menu bar around 800x600 client area)
    const crop = computeClientCropRegion({
      imageWidth: 816,
      imageHeight: 660,
      extendedBounds: { left: 100, top: 100, width: 816, height: 660 },
      clientScreenBounds: { left: 108, top: 152, width: 800, height: 600 },
    })
    expect(crop).toEqual({
      left: 8,
      top: 52,
      width: 800,
      height: 600,
      applied: true,
    })

    // Build outer PNG with bright red 52px top chrome and dark blue 800x600 client interior
    const outerPng = await makeSolidOrBandedPng({
      width: 816,
      height: 660,
      topBarHeight: 52,
      topBarRgb: [250, 10, 10],
      bodyRgb: [20, 40, 80],
    })

    const clickedPoints: Array<{ x: number, y: number }> = []
    const wgcClient: Win32WgcStreamClient = {
      capture: async () => ({
        ok: true,
        imageBase64: outerPng.toString('base64'),
        width: 816,
        height: 660,
      }),
      dispose: () => {},
    }
    const inputChannel: Win32BackgroundInputChannel = {
      ping: async () => ({ ok: true }),
      inspectWindow: async () => ({
        ok: true,
        windowId: '556677',
        processId: 4242,
        title: 'Standalone Graphical Client',
        isWindow: true,
        isVisible: true,
        isMinimized: false,
        isCloaked: false,
        extendedBounds: { left: 100, top: 100, width: 816, height: 660 },
        clientScreenBounds: { left: 108, top: 152, width: 800, height: 600 },
      }),
      clickClientPoint: async (p): Promise<Win32ActionAuditReceipt> => {
        clickedPoints.push({ x: p.x, y: p.y })
        return { ok: true, action: 'click', foregroundStolen: false, cursorMoved: false }
      },
      dragClientPoints: async () => ({ ok: true, action: 'drag', foregroundStolen: false }),
      hoverClientPoint: async () => ({ ok: true, action: 'hover', foregroundStolen: false }),
      sendVirtualKey: async () => ({ ok: true, action: 'press_key', foregroundStolen: false }),
      sendTextChars: async () => ({ ok: true, action: 'type', foregroundStolen: false }),
      muteProcessAudio: async () => ({ ok: true, action: 'mute_process', mutedSessions: 1 }),
      launchProcessNoActivate: async () => ({ ok: true, action: 'launch_no_activate', launchedProcessId: 4242 }),
      sendMenuCommand: async () => ({ ok: true, action: 'send_menu_command', commandId: 1 }),
      dispose: () => {},
    }

    const baseDriver = createWin32WindowAtomicSurfaceDriver({
      windowId: '556677',
      surfaceMode: 'mixed',
      inputModes: ['pointer', 'keyboard'],
      defaultSettleMs: 1,
      maxSettleWaitMs: 0,
      wgcClient,
      inputChannel,
    })

    const obs = await baseDriver.observe()
    expect(obs.viewport).toEqual({ width: 800, height: 600 })
    expect(obs.screenshotBase64).toBeDefined()
    expect(obs.frameMetrics?.perceptualHash).toMatch(/^[0-9a-f]{16}$/)
    // Red 52px top bar was completely stripped, so mean luminance reflects only dark-blue client body (~37.5), not red bar!
    expect(obs.frameMetrics!.meanLuminance).toBeLessThan(45)

    // Verify 1:1 OCR button center click at normalized [0.4, 0.45, 0.6, 0.55] -> exact client (400, 300) with 0px title-bar drift!
    const driverWithMockOcr = {
      ...baseDriver,
      capabilities: { ...baseDriver.capabilities!, supportsOcr: true },
      readVisibleText: async () => ({
        rawText: '开始新游戏',
        lines: [{ text: '开始新游戏', score: 0.99, box: [0.4, 0.45, 0.6, 0.55] as [number, number, number, number] }],
      }),
    }

    await runAtomicGameAgentSession({
      profile: {
        profileId: 'd3-crop-align',
        gameId: 'd3_crop_test',
        displayName: 'D3 Client Crop Test',
        entryUrl: 'win32://window/556677',
        goal: 'Start game.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: driverWithMockOcr,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      tuning: { promptMode: 'v3.1' },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock',
          model: 'mock',
          latencyMs: 1,
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Click synthesized client button.',
          }),
        }),
      },
    })

    expect(clickedPoints).toEqual([{ x: 400, y: 300 }])
    expect(baseDriver.getTelemetry().foregroundStealCount).toBe(0)
    expect(baseDriver.getTelemetry().clientCropAppliedCount).toBeGreaterThanOrEqual(1)
  })

  it('enforces Guardrail D4: waits for typewriter/dark-transition frames to settle and gates pointer synthesis off in pixel gamepad mode', async () => {
    const initialFrame = await makeSolidOrBandedPng({
      width: 480,
      height: 320,
      bodyRgb: [40, 90, 50],
    })
    const darkTransitionFrame = await makeSolidOrBandedPng({
      width: 480,
      height: 320,
      bodyRgb: [3, 3, 3],
    })
    const midTypewriterFrame = await makeSolidOrBandedPng({
      width: 480,
      height: 320,
      bodyRgb: [60, 110, 160],
      patchRect: { x: 20, y: 220, w: 160, h: 60, rgb: [245, 245, 245] },
    })
    const settledDialogueFrame = await makeSolidOrBandedPng({
      width: 480,
      height: 320,
      bodyRgb: [60, 110, 160],
      patchRect: { x: 20, y: 220, w: 380, h: 60, rgb: [245, 245, 245] },
    })

    const sequence = [
      initialFrame,
      darkTransitionFrame,
      midTypewriterFrame,
      settledDialogueFrame,
      settledDialogueFrame,
    ]
    let seqIdx = 0

    const sentKeys: string[] = []
    const driver = createWin32WindowAtomicSurfaceDriver({
      windowId: '778899',
      surfaceMode: 'pixel',
      inputModes: ['gamepad'],
      declaredKeys: ['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select'],
      keyMap: { a: 'KP_HOME', b: 'KP_END', up: 'KP_UP', down: 'KP_DOWN' },
      defaultSettleMs: 5,
      maxSettleWaitMs: 120,
      settleSliceMs: 15,
      settleDiffThreshold: 0.012,
      wgcClient: {
        capture: async () => {
          const buf = sequence[Math.min(seqIdx++, sequence.length - 1)]!
          return { ok: true, imageBase64: buf.toString('base64'), width: 480, height: 320 }
        },
        dispose: () => {},
      },
      inputChannel: {
        ping: async () => ({ ok: true }),
        inspectWindow: async () => ({
          ok: true,
          windowId: '778899',
          clientScreenBounds: { left: 0, top: 0, width: 480, height: 320 },
          extendedBounds: { left: 0, top: 0, width: 480, height: 320 },
        }),
        clickClientPoint: async () => ({ ok: true, action: 'click' }),
        dragClientPoints: async () => ({ ok: true, action: 'drag' }),
        hoverClientPoint: async () => ({ ok: true, action: 'hover' }),
        sendVirtualKey: async (p) => {
          sentKeys.push(p.keyToken)
          return { ok: true, action: 'press_key', foregroundStolen: false, cursorMoved: false }
        },
        sendTextChars: async () => ({ ok: true, action: 'type' }),
        muteProcessAudio: async () => ({ ok: true, action: 'mute_process' }),
        launchProcessNoActivate: async () => ({ ok: true, action: 'launch_no_activate' }),
        sendMenuCommand: async () => ({ ok: true, action: 'send_menu_command' }),
        dispose: () => {},
      },
    })

    const obs0 = await driver.observe()
    expect(obs0.surfaceMode).toBe('pixel')
    expect(obs0.hasCanvas).toBe(false)
    expect(obs0.availableKeys).toContain('a')

    const actRes = await driver.executeAction({
      action: { op: 'press_key', key: 'a' },
    })
    expect(actRes.dispatched).toBe(true)
    expect(sentKeys).toEqual(['a'])
    expect(driver.getTelemetry().settleLoopsTriggered).toBe(1)
    expect(driver.getTelemetry().foregroundStealCount).toBe(0)
    // Confirm the driver waited past `darkTransitionFrame` (luminance ~3) until `settledDialogueFrame` (luminance > 100)!
    expect(actRes.afterObservation.frameMetrics?.isDarkFrame).toBe(false)
    expect(actRes.afterObservation.frameMetrics!.meanLuminance).toBeGreaterThan(100)
    expect(actRes.afterObservation.diffFromPrevious?.pixelDiffRatio).toBeGreaterThan(0.1)

    // Verify `pixel` + `gamepad` modality runs `text-layer` OCR for dialogue reading WITHOUT synthesizing `canvas_target` click elements
    const pixelDriverWithOcr = {
      ...driver,
      capabilities: { ...driver.capabilities!, supportsOcr: true },
      readVisibleText: async () => ({
        rawText: '欢迎来到古老镇广场！',
        lines: [{ text: '欢迎来到古老镇广场！', score: 0.98, box: [0.08, 0.72, 0.88, 0.92] as [number, number, number, number] }],
      }),
    }
    const perceived = await runPerceptionPipeline({
      observation: actRes.afterObservation,
      driver: pixelDriverWithOcr,
      tuning: { ...DEFAULT_RUNTIME_TUNING, promptMode: 'v3.1' },
      cache: createPerceptionSessionCache(),
    })
    expect(perceived.observation.visibleTextBlocks.some(b => b.text.includes('古老镇广场'))).toBe(true)
    expect(perceived.observation.elements).toHaveLength(0)
  })
})
