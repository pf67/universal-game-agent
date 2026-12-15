import type {
  AtomicUiElement,
  GameValidationProfile,
} from '@proj-airi/game-agent-core'

import type {
  WebLocator,
  WebPage,
  Win32BackgroundInputChannel,
  Win32WgcStreamClient,
} from '../src'

import { Buffer } from 'node:buffer'
import { createHash } from 'node:crypto'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import {
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_CONSEQUENCE_COMMIT_POLICY,
  resolveSynthesizedElementPointerAction,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  applyEncodingPreservingJsonPatches,
  createPlaywrightAtomicSurfaceDriver,
  createWin32WindowAtomicSurfaceDriver,
  isSolidWhiteBlankFrame,
  loadWorkspaceSharp,
  prepareDesktopLaunchIsolation,
  resolveWebPointerPoint,
} from '../src'

function sha256File(filePath: string): string {
  return createHash('sha256').update(readFileSync(filePath)).digest('hex')
}

async function makeSolidRgbPng(
  width: number,
  height: number,
  rgb: readonly [number, number, number],
): Promise<Buffer> {
  const sharp = loadWorkspaceSharp()
  const raw = Buffer.alloc(width * height * 3)
  for (let i = 0; i < raw.length; i += 3) {
    raw[i] = rgb[0]
    raw[i + 1] = rgb[1]
    raw[i + 2] = rgb[2]
  }
  return await (sharp as unknown as (
    input: Buffer,
    options: { raw: { width: number, height: number, channels: 3 } },
  ) => { png: () => { toBuffer: () => Promise<Buffer> } })(raw, {
    raw: { width, height, channels: 3 },
  }).png().toBuffer()
}

async function makeWindowFrameWithClientContentPng(params: {
  outerW: number
  outerH: number
  clientLeft: number
  clientTop: number
  clientW: number
  clientH: number
  borderRgb: readonly [number, number, number]
  clientRgb: readonly [number, number, number]
}): Promise<Buffer> {
  const sharp = loadWorkspaceSharp()
  const { outerW, outerH, clientLeft, clientTop, clientW, clientH, borderRgb, clientRgb } = params
  const raw = Buffer.alloc(outerW * outerH * 3)
  for (let y = 0; y < outerH; y++) {
    for (let x = 0; x < outerW; x++) {
      const inClient = x >= clientLeft
        && x < clientLeft + clientW
        && y >= clientTop
        && y < clientTop + clientH
      const rgb = inClient ? clientRgb : borderRgb
      const idx = (y * outerW + x) * 3
      raw[idx] = rgb[0]
      raw[idx + 1] = rgb[1]
      raw[idx + 2] = rgb[2]
    }
  }
  return await (sharp as unknown as (
    input: Buffer,
    options: { raw: { width: number, height: number, channels: 3 } },
  ) => { png: () => { toBuffer: () => Promise<Buffer> } })(raw, {
    raw: { width: outerW, height: outerH, channels: 3 },
  }).png().toBuffer()
}

describe('m14-3 generic driver fixes: pure-canvas norm1000 alignment, blank-white WGC fallback, and two-phase WAL JSON patching', () => {
  it('maps pure-canvas norm1000 coordinates (480, 505) on 1280x800 to (614, 404) without double-scaling OCR refs or regressing DOM clicks and safety blocks', async () => {
    expect(resolveWebPointerPoint({
      x: 480,
      y: 505,
      viewport: { width: 1280, height: 800 },
      pureCanvas: true,
    })).toEqual({ x: 614, y: 404, rescaled: true })

    expect(resolveWebPointerPoint({
      x: 480,
      y: 505,
      viewport: { width: 1280, height: 800 },
      pureCanvas: false,
    })).toEqual({ x: 480, y: 505, rescaled: false })

    const mouseMoves: Array<[number, number]> = []
    const mouseClicks: Array<[number, number]> = []
    const liveHitPoints: Array<[number, number]> = []
    let mode: 'pure-canvas' | 'dom-mixed' = 'pure-canvas'
    let includeHiddenForbiddenAt614x404 = false
    let livePaymentAt614x404 = false
    let clickSeq = 0

    const makeStubLocator = (): WebLocator => {
      const loc: WebLocator = {
        first: () => loc,
        count: async () => 1,
        isVisible: async () => true,
        isEnabled: async () => true,
        scrollIntoViewIfNeeded: async () => undefined,
        click: async () => undefined,
        dblclick: async () => undefined,
        hover: async () => undefined,
        fill: async () => undefined,
        selectOption: async () => [],
        textContent: async () => 'Continue',
        getAttribute: async () => null,
        evaluate: async () => 'value' as never,
      }
      return loc
    }

    const canvasEl: AtomicUiElement = {
      ref: 'e1',
      source: 'dom',
      role: 'canvas',
      tag: 'canvas',
      name: '',
      disabled: false,
      bbox: { x: 128, y: 112, width: 1024, height: 576 },
    }
    const domButtonEl: AtomicUiElement = {
      ref: 'e2',
      source: 'dom',
      role: 'button',
      tag: 'button',
      name: 'Play',
      disabled: false,
      bbox: { x: 440, y: 480, width: 120, height: 48 },
    }
    const hiddenForbiddenEl: AtomicUiElement = {
      ref: 'policy-hidden-1',
      source: 'dom',
      role: 'button',
      tag: 'button',
      name: '危险清空存档',
      disabled: false,
      bbox: { x: 580, y: 390, width: 80, height: 32 },
    }

    const mockPage: WebPage = {
      addInitScript: async () => undefined,
      goto: async () => undefined,
      waitForTimeout: async () => undefined,
      locator: () => makeStubLocator(),
      keyboard: { press: async () => undefined, type: async () => undefined },
      mouse: {
        move: async (x, y) => { mouseMoves.push([x, y]) },
        click: async (x, y) => {
          clickSeq += 1
          mouseClicks.push([x, y])
        },
        dblclick: async () => undefined,
        down: async () => undefined,
        up: async () => undefined,
        wheel: async () => undefined,
      },
      screenshot: async () => Buffer.from('fake-png'),
      evaluate: async (_fn, arg) => {
        if (Array.isArray(arg)) {
          const visibleEls = mode === 'pure-canvas' ? [canvasEl] : [canvasEl, domButtonEl]
          const policyEls = includeHiddenForbiddenAt614x404
            ? [...visibleEls, hiddenForbiddenEl]
            : visibleEls
          return {
            url: 'http://127.0.0.1:18190/index.html',
            title: 'Canvas Sandbox',
            hasCanvas: true,
            canvasDigest: `a1b2c3d4-${clickSeq}`,
            hasActiveDialog: false,
            visibleTextBlocks: mode === 'dom-mixed' ? [{ region: 'main', text: `state-${clickSeq}` }] : [],
            elements: visibleEls,
            policyElements: policyEls,
          } as never
        }
        if (arg && typeof arg === 'object' && 'px' in (arg as Record<string, unknown>) && 'py' in (arg as Record<string, unknown>)) {
          const { px, py } = arg as { px: number, py: number }
          liveHitPoints.push([px, py])
          if (livePaymentAt614x404 && px === 614 && py === 404) {
            return {
              __livePointHit: true as const,
              empty: false as const,
              role: 'button',
              tag: 'button',
              name: 'Buy Now $9.99',
              disabled: false,
              inDialog: false,
              inNavigation: false,
              bbox: { x: 580, y: 388, width: 100, height: 36 },
            } as never
          }
          return { __livePointHit: true as const, empty: true as const } as never
        }
        return false as never
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'm14-3-pure-canvas-sim',
      gameId: 'm14_3_pure_canvas_sim',
      displayName: 'Pure Canvas Sim',
      entryUrl: 'http://127.0.0.1:18190/index.html',
      viewport: { width: 1280, height: 800 },
      goal: 'Click menu cleanly.',
      safetyPolicy: {
        forbiddenTextPatterns: ['危险清空存档'],
      },
    }

    const driver = await createPlaywrightAtomicSurfaceDriver({
      page: mockPage,
      profile,
      consequenceLexicon: DEFAULT_COMMON_UI_LEXICON,
      consequencePolicy: {
        ...DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        allowRealMoney: false,
      },
    })

    // 1. Pure-canvas norm1000 `(480, 505)` -> viewport `(614, 404)`
    await driver.observe()
    const normClickRes = await driver.executeAction({
      action: { op: 'click', x: 480, y: 505 },
      settleMs: 0,
    })
    expect(normClickRes.dispatched).toBe(true)
    expect(normClickRes.actionSummary).toBe('click(614,404)')
    expect(mouseMoves).toEqual([[614, 404]])
    expect(mouseClicks).toEqual([[614, 404]])
    expect(liveHitPoints).toEqual([[614, 404]])

    // 2. OCR `ref` resolved by `resolveSynthesizedElementPointerAction` carries raw viewport pixels `(615, 404)` and MUST NOT be double-rescaled!
    const ocrEl: AtomicUiElement = {
      ref: 'e15',
      source: 'ocr',
      role: 'button',
      tag: 'canvas-ocr',
      name: 'Option C',
      disabled: false,
      bbox: { x: 588, y: 391, width: 54, height: 25 },
    }
    const resolvedOcrAct = resolveSynthesizedElementPointerAction(
      { op: 'click', ref: 'e15' },
      [canvasEl, ocrEl],
      { width: 1280, height: 800 },
    )
    expect(resolvedOcrAct).toEqual({ op: 'click', x: 615, y: 404 })
    const ocrClickRes = await driver.executeAction({
      action: resolvedOcrAct,
      settleMs: 0,
    })
    expect(ocrClickRes.dispatched).toBe(true)
    expect(mouseClicks.at(-1)).toEqual([615, 404])

    // 3. Hidden forbidden element at viewport `(580..660, 390..422)` intercepts pure-canvas norm1000 `(480, 505)` -> `(614, 404)`!
    includeHiddenForbiddenAt614x404 = true
    await driver.observe()
    const clicksBeforeForbidden = mouseClicks.length
    const forbiddenNormRes = await driver.executeAction({
      action: { op: 'click', x: 480, y: 505 },
      settleMs: 0,
    })
    expect(forbiddenNormRes.dispatched).toBe(false)
    expect(forbiddenNormRes.blockedByPolicy).toBe('危险清空存档')
    expect(mouseClicks).toHaveLength(clicksBeforeForbidden)

    // 4. Live payment overlay hit-test at resolved viewport pixel `(614, 404)` blocks norm1000 `(480, 505)`!
    includeHiddenForbiddenAt614x404 = false
    livePaymentAt614x404 = true
    await driver.observe()
    const paymentNormRes = await driver.executeAction({
      action: { op: 'click', x: 480, y: 505 },
      settleMs: 0,
    })
    expect(paymentNormRes.dispatched).toBe(false)
    expect(paymentNormRes.unexpectedEffects).toContain('consequence_blocked:real_money')
    expect(mouseClicks).toHaveLength(clicksBeforeForbidden)

    // 5. Mixed DOM+Canvas page keeps raw viewport coordinates `(480, 505)` untouched!
    livePaymentAt614x404 = false
    mode = 'dom-mixed'
    await driver.observe()
    const domMixedRes = await driver.executeAction({
      action: { op: 'click', x: 480, y: 505 },
      settleMs: 0,
    })
    expect(domMixedRes.dispatched).toBe(true)
    expect(mouseClicks.at(-1)).toEqual([480, 505])
  })

  it('auto-falls back to WGC with 1:1 client crop on blank pure-white PrintWindow frames while leaving dark/bright real frames untouched', async () => {
    const pureWhiteRgb = new Uint8Array(64 * 64 * 3).fill(255)
    const darkRgb = new Uint8Array(64 * 64 * 3).fill(6)
    const brightCgRgb = new Uint8Array(64 * 64 * 3)
    for (let i = 0; i < brightCgRgb.length; i += 3) {
      brightCgRgb[i] = 235
      brightCgRgb[i + 1] = 235
      brightCgRgb[i + 2] = 240
    }
    const whiteWithDarkTextRgb = new Uint8Array(64 * 64 * 3).fill(255)
    for (let i = 0; i < 64 * 6 * 3; i += 3) {
      whiteWithDarkTextRgb[i] = 20
      whiteWithDarkTextRgb[i + 1] = 20
      whiteWithDarkTextRgb[i + 2] = 20
    }

    expect(isSolidWhiteBlankFrame(pureWhiteRgb)).toBe(true)
    expect(isSolidWhiteBlankFrame(darkRgb)).toBe(false)
    expect(isSolidWhiteBlankFrame(brightCgRgb)).toBe(false)
    expect(isSolidWhiteBlankFrame(whiteWithDarkTextRgb)).toBe(false)

    const blankWhitePng = await makeSolidRgbPng(640, 360, [255, 255, 255])
    const darkTransitionPng = await makeSolidRgbPng(640, 360, [5, 5, 5])
    const realWgcWindowPng = await makeWindowFrameWithClientContentPng({
      outerW: 656,
      outerH: 399,
      clientLeft: 8,
      clientTop: 31,
      clientW: 640,
      clientH: 360,
      borderRgb: [250, 250, 250],
      clientRgb: [36, 82, 148],
    })

    const makeMockInputChannel = (printWindowBuf: () => Buffer): {
      channel: Win32BackgroundInputChannel
      getPrintWindowCalls: () => number
    } => {
      let pwCalls = 0
      return {
        getPrintWindowCalls: () => pwCalls,
        channel: {
          ping: async () => ({ ok: true }),
          inspectWindow: async () => ({
            ok: true,
            windowId: '551100',
            title: 'DXGI Window',
            isWindow: true,
            isVisible: true,
            isMinimized: false,
            isCloaked: false,
            extendedBounds: { left: 100, top: 100, width: 656, height: 399 },
            clientScreenBounds: { left: 108, top: 131, width: 640, height: 360 },
          }),
          captureClientSurface: async () => {
            pwCalls += 1
            return {
              ok: true,
              imageBase64: printWindowBuf().toString('base64'),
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
      }
    }

    // 1. Blank-white `PrintWindow` automatically falls back to WGC with Guardrail D3 1:1 client crop and locks onto WGC
    let wgcCalls = 0
    let lastResetStream = false
    const wgcClient: Win32WgcStreamClient = {
      capture: async (params) => {
        wgcCalls += 1
        lastResetStream = Boolean(params.resetStream)
        return {
          ok: true,
          imageBase64: realWgcWindowPng.toString('base64'),
          width: 656,
          height: 399,
          frameFreshness: 'fresh',
        }
      },
      dispose: () => {},
    }
    const pwMock = makeMockInputChannel(() => blankWhitePng)
    const fallbackDriver = createWin32WindowAtomicSurfaceDriver({
      windowId: '551100',
      surfaceMode: 'mixed',
      inputModes: ['pointer', 'keyboard'],
      preferredCaptureBackend: 'printwindow',
      defaultSettleMs: 1,
      maxSettleWaitMs: 0,
      enableVisualIconDetector: false,
      wgcClient,
      inputChannel: pwMock.channel,
    })

    const obs1 = await fallbackDriver.observe()
    expect(pwMock.getPrintWindowCalls()).toBe(1)
    expect(wgcCalls).toBe(1)
    expect(lastResetStream).toBe(true)
    expect(obs1.viewport).toEqual({ width: 640, height: 360 })
    // Expected mean luminance of `[36, 82, 148]` = `0.299*36 + 0.587*82 + 0.114*148 = 75.77`
    expect(obs1.frameMetrics?.meanLuminance).toBeGreaterThan(70)
    expect(obs1.frameMetrics?.meanLuminance).toBeLessThan(82)
    expect(obs1.evidenceRefs).toContain('win32:capture_backend:wgc')
    expect(fallbackDriver.getTelemetry().wgcBlankFallbackCount).toBe(1)
    expect(fallbackDriver.getTelemetry().clientCropAppliedCount).toBe(1)
    expect(fallbackDriver.getTelemetry().foregroundStealCount).toBe(0)

    // Subsequent observation stays directly on WGC without re-hitting blank `PrintWindow`
    const obs2 = await fallbackDriver.observe()
    expect(pwMock.getPrintWindowCalls()).toBe(1)
    expect(wgcCalls).toBe(2)
    expect(obs2.evidenceRefs).toContain('win32:capture_backend:wgc')

    // 2. Legitimate dark transition frame on `PrintWindow` MUST NOT trigger blank-white WGC fallback
    let darkWgcCalls = 0
    const darkPwMock = makeMockInputChannel(() => darkTransitionPng)
    const darkDriver = createWin32WindowAtomicSurfaceDriver({
      windowId: '551100',
      surfaceMode: 'mixed',
      inputModes: ['pointer', 'keyboard'],
      preferredCaptureBackend: 'printwindow',
      defaultSettleMs: 1,
      maxSettleWaitMs: 0,
      enableVisualIconDetector: false,
      wgcClient: {
        capture: async () => {
          darkWgcCalls += 1
          return { ok: true, imageBase64: realWgcWindowPng.toString('base64'), width: 656, height: 399 }
        },
        dispose: () => {},
      },
      inputChannel: darkPwMock.channel,
    })

    const darkObs = await darkDriver.observe()
    expect(darkObs.frameMetrics?.isDarkFrame).toBe(true)
    expect(darkWgcCalls).toBe(0)
    expect(darkDriver.getTelemetry().wgcBlankFallbackCount).toBe(0)
    expect(darkObs.evidenceRefs).toContain('win32:capture_backend:printwindow')
  })

  it('applies generic two-phase WAL JSON key/value patches with 100% SHA-256 byte-exact restore on close, crash recovery, and createIfMissing teardown', () => {
    // Reject prototype-pollution keys fail-closed
    expect(() =>
      applyEncodingPreservingJsonPatches(
        Buffer.from('{"a":1}', 'utf8'),
        [{ set: { '__proto__.polluted': true } }],
      ),
    ).toThrow(/unsafe JSON patch path segment/i)

    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m14-3-wal-json-'))
    try {
      // 1. Existing JSON file with UTF-8 BOM + nested keys: normal rollback + crash recovery both restore 100% SHA-256 exact!
      const workDir = join(rootTmp, 'sandbox-existing')
      const saveDir = join(rootTmp, 'AppSaveDir')
      mkdirSync(join(saveDir, 'savedata'), { recursive: true })
      const configJsonPath = join(saveDir, 'savedata', 'config.json')
      const originalConfigBytes = Buffer.concat([
        Buffer.from([0xEF, 0xBB, 0xBF]),
        Buffer.from('{"BGM_VOLUME":5.0,"SE_VOLUME":5.0,"IS_GRID":0.0,"IS_FULLSCREEN":1.0,"VERSION":"1.0.0","BGM":{"TYPE":1.0,"PRIORITY":[3.0,1.0,2.0,0.0]}}', 'utf8'),
      ])
      writeFileSync(configJsonPath, originalConfigBytes)
      const expectedSha = sha256File(configJsonPath)

      const session1 = prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: saveDir,
          unexpectedNewFilePolicy: 'quarantine_and_clean',
          jsonPatches: [
            {
              relativePath: 'savedata/config.json',
              set: {
                'BGM_VOLUME': 0.0,
                'SE_VOLUME': 0.0,
                'IS_FULLSCREEN': 0.0,
                'BGM.TYPE': 0.0,
                'SANDBOX_DIR': '{{workDirPosix}}',
              },
            },
          ],
        },
      })

      // Runtime file has patched keys while preserving UTF-8 BOM & sibling keys
      const patchedRaw = readFileSync(configJsonPath)
      expect(patchedRaw[0]).toBe(0xEF)
      expect(patchedRaw[1]).toBe(0xBB)
      expect(patchedRaw[2]).toBe(0xBF)
      const patchedJson = JSON.parse(patchedRaw.subarray(3).toString('utf8')) as {
        BGM_VOLUME: number
        SE_VOLUME: number
        IS_FULLSCREEN: number
        VERSION: string
        SANDBOX_DIR: string
        BGM: { TYPE: number, PRIORITY: number[] }
      }
      expect(patchedJson.BGM_VOLUME).toBe(0)
      expect(patchedJson.SE_VOLUME).toBe(0)
      expect(patchedJson.IS_FULLSCREEN).toBe(0)
      expect(patchedJson.VERSION).toBe('1.0.0')
      expect(patchedJson.BGM.TYPE).toBe(0)
      expect(patchedJson.BGM.PRIORITY).toEqual([3, 1, 2, 0])
      expect(patchedJson.SANDBOX_DIR).toContain('sandbox-existing')

      const receipt1 = session1.rollbackAndVerify()
      expect(receipt1.dirRestoredExact).toBe(true)
      expect(receipt1.dirQuarantinedModifiedFiles).toBeUndefined()
      expect(sha256File(configJsonPath)).toBe(expectedSha)

      // 2. Crash recovery restores original JSON 100% SHA-256 byte-exact even after runtime mutation + crash drop file!
      let releaseCrashLock = () => {}
      prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: saveDir,
          unexpectedNewFilePolicy: 'quarantine_and_clean',
          jsonPatches: [
            {
              relativePath: 'savedata/config.json',
              set: { BGM_VOLUME: 0, SE_VOLUME: 0, IS_FULLSCREEN: 0 },
            },
          ],
        },
      }, process.cwd(), {
        simulatedOwnerPid: 99_999_981,
        onTargetLocksAcquired: (fn) => {
          releaseCrashLock = fn
        },
      })
      writeFileSync(configJsonPath, '{"CORRUPT_RUNTIME_WRITE":true}', 'utf8')
      writeFileSync(join(saveDir, 'savedata', 'autosave.sav'), 'temp-save', 'utf8')
      releaseCrashLock()

      const recovered = prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: saveDir,
          unexpectedNewFilePolicy: 'quarantine_and_clean',
        },
      })
      expect(recovered.walRecoveredOnStart).toBe(true)
      const recoveredReceipt = recovered.rollbackAndVerify()
      expect(recoveredReceipt.dirRestoredExact).toBe(true)
      expect(sha256File(configJsonPath)).toBe(expectedSha)
      expect(existsSync(join(saveDir, 'savedata', 'autosave.sav'))).toBe(false)

      // 3. `createIfMissing: true` on non-existent target dir writes JSON during run and restores to 0/0 non-existent on teardown!
      const freshWorkDir = join(rootTmp, 'sandbox-fresh')
      const freshSaveDir = join(rootTmp, 'NonExistentSaveDir')
      expect(existsSync(freshSaveDir)).toBe(false)

      const freshSession = prepareDesktopLaunchIsolation({
        workDir: freshWorkDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: freshSaveDir,
          unexpectedNewFilePolicy: 'quarantine_and_clean',
          jsonPatches: [
            {
              relativePath: 'savedata/config.json',
              createIfMissing: true,
              set: { BGM_VOLUME: 0.0, SE_VOLUME: 0.0, IS_FULLSCREEN: 0.0, VERSION: '1.0.0' },
            },
          ],
        },
      })

      const createdConfigPath = join(freshSaveDir, 'savedata', 'config.json')
      expect(existsSync(createdConfigPath)).toBe(true)
      const createdJson = JSON.parse(readFileSync(createdConfigPath, 'utf8')) as Record<string, unknown>
      expect(createdJson).toEqual({ BGM_VOLUME: 0, SE_VOLUME: 0, IS_FULLSCREEN: 0, VERSION: '1.0.0' })

      const freshReceipt = freshSession.rollbackAndVerify()
      expect(freshReceipt.dirRestoredExact).toBe(true)
      expect(freshReceipt.dirOriginalFileCount).toBe(0)
      expect(freshReceipt.dirDeletedNewFileCount).toBe(1)
      expect(existsSync(freshSaveDir)).toBe(false)
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }
  })
})
