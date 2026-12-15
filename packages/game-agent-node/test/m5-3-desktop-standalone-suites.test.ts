import type { DesktopGameSuiteConfig } from '../src/index'

import { Buffer } from 'node:buffer'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import {
  createPerceptionSessionCache,
  DEFAULT_RUNTIME_TUNING,
  runPerceptionPipeline,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  createWin32WindowAtomicSurfaceDriver,
  loadWorkspaceSharp,
  resolveVirtualKeyToken,
} from '../src/index'

async function makeSolidPng(width: number, height: number, rgb: [number, number, number]): Promise<Buffer> {
  const raw = Buffer.alloc(width * height * 3)
  for (let i = 0; i < width * height; i++) {
    raw[i * 3] = rgb[0]
    raw[i * 3 + 1] = rgb[1]
    raw[i * 3 + 2] = rgb[2]
  }
  const sharp = loadWorkspaceSharp() as unknown as (
    input: Buffer,
    options: { raw: { width: number, height: number, channels: 3 } },
  ) => { png: () => { toBuffer: () => Promise<Buffer> } }
  return await sharp(raw, { raw: { width, height, channels: 3 } }).png().toBuffer()
}

describe('m5-3 standalone Win32 desktop suites and non-DWM client-surface capture fallback', () => {
  const repoRoot = resolve(import.meta.dirname, '..', '..', '..')

  it('validates declarative leyline_desktop_avg_suite.json and leafgreen_desktop_win32_rpg_suite.json D5/D6 guardrails', () => {
    const leyline = JSON.parse(
      readFileSync(resolve(repoRoot, 'services/game-data-flywheel/config/leyline_desktop_avg_suite.json'), 'utf8'),
    ) as DesktopGameSuiteConfig
    const leafgreen = JSON.parse(
      readFileSync(resolve(repoRoot, 'services/game-data-flywheel/config/leafgreen_desktop_win32_rpg_suite.json'), 'utf8'),
    ) as DesktopGameSuiteConfig

    expect(leyline.driver).toBe('desktop-win32')
    expect(leyline.surfaceMode).toBe('mixed')
    expect(leyline.inputModes).toEqual(['pointer', 'keyboard'])
    expect(leyline.goalMode).toBe('autonomous')
    expect(leyline.maxSteps).toBeGreaterThanOrEqual(50)
    expect(leyline.launch?.muteAudio).toBe(true)
    expect(leyline.launch?.argsTemplate).toContain('-datapath=')
    expect(leyline.launch?.argsTemplate).toContain('-mute')
    expect(leyline.launch?.isolation?.sourceReadOnlyPaths?.length).toBeGreaterThanOrEqual(1)

    expect(leafgreen.driver).toBe('desktop-win32')
    expect(leafgreen.surfaceMode).toBe('pixel')
    expect(leafgreen.inputModes).toEqual(['gamepad'])
    expect(leafgreen.goalMode).toBe('autonomous')
    expect(leafgreen.maxSteps).toBeGreaterThanOrEqual(50)
    expect(leafgreen.launch?.muteAudio).toBe(true)
    expect(leafgreen.launch?.env?.ALSOFT_DRIVERS).toBe('null')
    expect(leafgreen.launch?.env?.SDL_AUDIODRIVER).toBe('dummy')
    expect(leafgreen.launch?.isolation?.externalIniGuard?.patchInPlace).toBe(true)
    expect(leafgreen.launch?.isolation?.sourceReadOnlyPaths?.length).toBeGreaterThanOrEqual(2)

    for (const key of leafgreen.declaredKeys ?? []) {
      const spec = resolveVirtualKeyToken(key, leafgreen.keyMap)
      expect(spec.isNumpadToken).toBe(true)
      expect(spec.isExtended).toBe(false)
    }
  })

  it('falls back seamlessly to non-DWM client-surface capture when WGC reports empty item size and keeps realtime_async OCR active across full-screen CG cuts', async () => {
    const frameA = await makeSolidPng(640, 360, [25, 45, 95])
    const frameB = await makeSolidPng(640, 360, [235, 235, 240])
    let frameIdx = 0
    let wgcAttempts = 0
    let fallbackCaptures = 0

    const driver = createWin32WindowAtomicSurfaceDriver({
      windowId: '991122',
      ocrUrl: 'http://127.0.0.1:18082',
      surfaceMode: 'mixed',
      inputModes: ['pointer', 'keyboard'],
      defaultSettleMs: 1,
      maxSettleWaitMs: 0,
      wgcClient: {
        capture: async () => {
          wgcAttempts += 1
          return { ok: false, message: 'capture item size is empty' }
        },
        dispose: () => {},
      },
      inputChannel: {
        ping: async () => ({ ok: true }),
        inspectWindow: async () => ({
          ok: true,
          windowId: '991122',
          title: 'Standalone AVG',
          isWindow: true,
          isVisible: true,
          isMinimized: false,
          isCloaked: false,
          extendedBounds: { left: 10, top: 10, width: 656, height: 399 },
          clientScreenBounds: { left: 18, top: 41, width: 640, height: 360 },
        }),
        captureClientSurface: async () => {
          fallbackCaptures += 1
          const buf = frameIdx++ === 0 ? frameA : frameB
          return {
            ok: true,
            imageBase64: buf.toString('base64'),
            width: 640,
            height: 360,
            clientCropApplied: true,
            captureBackend: 'win32-printwindow-client',
          }
        },
        clickClientPoint: async () => ({ ok: true, action: 'click', foregroundStolen: false, cursorMoved: false }),
        dragClientPoints: async () => ({ ok: true, action: 'drag', foregroundStolen: false }),
        hoverClientPoint: async () => ({ ok: true, action: 'hover', foregroundStolen: false }),
        sendVirtualKey: async () => ({ ok: true, action: 'press_key', foregroundStolen: false }),
        sendTextChars: async () => ({ ok: true, action: 'type', foregroundStolen: false }),
        muteProcessAudio: async () => ({ ok: true, action: 'mute_process', mutedSessions: 1 }),
        launchProcessNoActivate: async () => ({ ok: true, action: 'launch_no_activate', launchedProcessId: 1 }),
        sendMenuCommand: async () => ({ ok: true, action: 'send_menu_command', commandId: 1 }),
        dispose: () => {},
      },
    })

    const obs1 = await driver.observe()
    expect(obs1.viewport).toEqual({ width: 640, height: 360 })

    // Second frame has >0.85 full-screen CG luminance cut from dark blue to bright white
    const actRes = await driver.executeAction({ action: { op: 'click', x: 320, y: 180 } })
    const postObs = await driver.observe()
    expect(postObs.observationId).toBe(actRes.afterObservation.observationId)
    expect(postObs.diffFromPrevious?.changed).toBe(true)
    expect(wgcAttempts).toBe(1)
    expect(fallbackCaptures).toBe(2)
    expect(driver.getTelemetry().clientCropAppliedCount).toBe(2)
    expect(driver.getTelemetry().foregroundStealCount).toBe(0)
    expect(actRes.afterObservation.diffFromPrevious?.pixelDiffRatio).toBeGreaterThan(
      DEFAULT_RUNTIME_TUNING.perception.pixelSceneCutDiff,
    )

    const driverWithMockOcr = {
      ...driver,
      readVisibleText: async () => ({
        rawText: '开始游戏',
        lines: [{ text: '开始游戏', score: 0.99, box: [0.4, 0.6, 0.6, 0.7] as [number, number, number, number] }],
      }),
    }
    const perceived = await runPerceptionPipeline({
      observation: actRes.afterObservation,
      previousObservation: obs1,
      driver: driverWithMockOcr,
      tuning: { ...DEFAULT_RUNTIME_TUNING, promptMode: 'v3.1' },
      cache: createPerceptionSessionCache(),
    })

    expect(perceived.trace.find(t => t.providerId === 'text-layer')?.executed).toBe(true)
    expect(perceived.observation.elements.some(el => el.name.includes('开始游戏'))).toBe(true)
  })
})
