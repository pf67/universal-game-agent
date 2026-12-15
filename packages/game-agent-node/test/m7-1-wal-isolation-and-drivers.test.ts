import type { ChildProcessWithoutNullStreams } from 'node:child_process'

import type { GameValidationProfile } from '@proj-airi/game-agent-core'

import type { VbamHeadlessProtocolClient, WebLocator, WebPage } from '../src/index'

import { Buffer } from 'node:buffer'
import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  utimesSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'
import { gzipSync } from 'node:zlib'

import {
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_CONSEQUENCE_COMMIT_POLICY,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  captureReadOnlyPathSnapshot,
  createHeadlessPixelGamepadDriver,
  createPlaywrightAtomicSurfaceDriver,
  createWin32BackgroundInputChannel,
  createWin32WgcStreamClient,
  diffReadOnlySnapshots,
  loadWorkspaceSharp,
  prepareDesktopLaunchIsolation,
  WIN32_BACKGROUND_DAEMON_SCRIPT,
} from '../src/index'

function sha256File(path: string): string {
  return createHash('sha256').update(readFileSync(path)).digest('hex')
}

function createFakeChildProcess(): {
  proc: ChildProcessWithoutNullStreams
  stdinLines: string[]
  emitStdoutLine: (line: string) => void
  emitClose: (code: number) => void
} {
  const emitter = new EventEmitter()
  const stdin = new PassThrough()
  const stdout = new PassThrough()
  const stderr = new PassThrough()
  const stdinLines: string[] = []
  let buf = ''

  stdin.on('data', (chunk: Buffer) => {
    buf += chunk.toString('utf8')
    const parts = buf.split('\n')
    buf = parts.pop() ?? ''
    for (const part of parts) {
      if (part.trim())
        stdinLines.push(part.trim())
    }
  })

  const fake = Object.assign(emitter, {
    stdin,
    stdout,
    stderr,
    killed: false,
    pid: Math.floor(10000 + Math.random() * 50000),
    kill: () => {
      fake.killed = true
      return true
    },
  }) as unknown as ChildProcessWithoutNullStreams

  return {
    proc: fake,
    stdinLines,
    emitStdoutLine: (line: string) => {
      stdout.write(`${line}\n`)
    },
    emitClose: (code: number) => {
      emitter.emit('close', code, null)
    },
  }
}

describe('m7-1 R03..R06: WAL crash-safe isolation, path boundaries, Win32 daemon generation safety, and Playwright real hit-testing', () => {
  it('r03 (B1-03/04): guarantees two-phase staging atomicity and self-heals unrolled INI + external dir mutations on restart after simulated SIGKILL', () => {
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m7-1-r03-'))
    try {
      const srcDir = join(rootTmp, 'readonly-source')
      const workDir = join(rootTmp, 'sandbox-workdir')
      const savesDir = join(rootTmp, 'user-saves')
      const iniPath = join(rootTmp, 'user-emulator.ini')
      mkdirSync(srcDir, { recursive: true })
      mkdirSync(savesDir, { recursive: true })

      // 1. Two-phase atomicity: corrupted `.sgm` version mismatch must abort BEFORE mutating `iniPath`
      const badPayload = Buffer.alloc(128, 0)
      badPayload.writeInt32LE(99, 0) // expects version 10, will throw
      const corruptSgmPath = join(srcDir, 'bad-slot.sgm')
      writeFileSync(corruptSgmPath, gzipSync(badPayload))

      const originalIni = '[Display]\r\nFullScreen=1\r\n[Sound]\r\nVolume=100\r\n'
      writeFileSync(iniPath, originalIni, 'utf8')
      const expectedIniSha = sha256File(iniPath)

      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir,
          cleanWorkDirOnStart: true,
          sourceReadOnlyPaths: [srcDir],
          stagedFiles: [
            {
              sourcePath: corruptSgmPath,
              destRelativePath: 'bad-slot.sgm',
              zeroGzipPayloadInt32AtOffset: {
                offset: 32,
                expectedVersionInt32AtZero: 10,
              },
            },
          ],
          externalIniGuard: {
            iniPath,
            patchInPlace: true,
            patches: [
              { section: 'Display', settings: { FullScreen: '0' } },
            ],
          },
        }),
      ).toThrow(/expected 10/)

      // `iniPath` must be 100% untouched byte-for-byte
      expect(sha256File(iniPath)).toBe(expectedIniSha)

      // 2. Crash self-healing across `cleanWorkDirOnStart: true`:
      // Prepare protected user Saves directory + INI, mutate in place, simulate SIGKILL (skip rollbackAndVerify),
      // drop a crash-time autosave file, then restart with `cleanWorkDirOnStart: true`.
      const settingsPath = join(savesDir, 'Settings.json')
      const slotSavePath = join(savesDir, 'Slot01.sav')
      writeFileSync(settingsPath, '{"fullscreen":true,"masterVolume":0.95}\n', 'utf8')
      writeFileSync(slotSavePath, Buffer.from([1, 2, 3, 4, 5, 6, 7, 8]))
      const expectedSettingsSha = sha256File(settingsPath)
      const expectedSlotSha = sha256File(slotSavePath)

      let releaseCrashLocks = () => {}
      const crashedSession = prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        externalIniGuard: {
          iniPath,
          patchInPlace: true,
          patches: [
            { section: 'Display', settings: { FullScreen: '0' } },
            { section: 'Sound', settings: { Volume: '0' } },
          ],
        },
        externalDirBackupGuard: {
          dirPath: savesDir,
          filePatches: [
            {
              relativePath: 'Settings.json',
              textReplacements: [
                { pattern: '"fullscreen"\\s*:\\s*true', replacement: '"fullscreen":false' },
                { pattern: '"masterVolume"\\s*:\\s*0\\.95', replacement: '"masterVolume":0.0' },
              ],
            },
          ],
        },
      }, process.cwd(), {
        simulatedOwnerPid: 99_999_997,
        onTargetLocksAcquired: (fn) => {
          releaseCrashLocks = fn
        },
      })
      expect(crashedSession.walRecoveredOnStart).toBe(false)
      // Confirm in-place runtime patches actually mutated both external files
      expect(sha256File(iniPath)).not.toBe(expectedIniSha)
      expect(sha256File(settingsPath)).not.toBe(expectedSettingsSha)

      // Simulate game creating an autosave right before process SIGKILL (no rollbackAndVerify called; kernel closes OS locks!)
      const crashAutosave = join(savesDir, 'CrashAutosave.sav')
      writeFileSync(crashAutosave, 'autosave-from-crashed-run', 'utf8')
      releaseCrashLocks()

      // Next session starts with `cleanWorkDirOnStart: true`: Step 0 WAL recovery MUST heal external files FIRST!
      const recoveredSession = prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        externalIniGuard: {
          iniPath,
          patchInPlace: true,
          patches: [
            { section: 'Display', settings: { FullScreen: '0' } },
          ],
        },
        externalDirBackupGuard: {
          dirPath: savesDir,
          filePatches: [
            {
              relativePath: 'Settings.json',
              textReplacements: [
                { pattern: '"fullscreen"\\s*:\\s*true', replacement: '"fullscreen":false' },
              ],
            },
          ],
        },
      })

      expect(recoveredSession.walRecoveredOnStart).toBe(true)
      const finalReceipt = recoveredSession.rollbackAndVerify()
      expect(finalReceipt.iniRestoredExact).toBe(true)
      expect(finalReceipt.dirRestoredExact).toBe(true)
      expect(sha256File(iniPath)).toBe(expectedIniSha)
      expect(sha256File(settingsPath)).toBe(expectedSettingsSha)
      expect(sha256File(slotSavePath)).toBe(expectedSlotSha)
      expect(existsSync(crashAutosave)).toBe(false)
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }
  })

  it('r04 (B1-01/02/06): enforces sandbox path containment, quarantines unexpected new external files without data loss, and recursively SHA-256 hashes read-only trees', () => {
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m7-1-r04-'))
    try {
      const readOnlyDir = join(rootTmp, 'ro-game-install')
      const nestedRoDir = join(readOnlyDir, 'Data', 'Sub')
      const workDir = join(rootTmp, 'sandbox')
      const savesDir = join(rootTmp, 'saves')
      mkdirSync(nestedRoDir, { recursive: true })
      mkdirSync(savesDir, { recursive: true })

      const nestedBin = join(nestedRoDir, 'Archive.dat')
      const originalStatTime = new Date('2025-01-01T00:00:00.000Z')
      writeFileSync(nestedBin, Buffer.from('AAAA-1234', 'utf8'))
      utimesSync(nestedBin, originalStatTime, originalStatTime)

      // 1. Overlapping `workDir` inside/containing `sourceReadOnlyPaths` or `dirPath` MUST throw before deleting anything
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: join(readOnlyDir, 'sub-workdir'),
          cleanWorkDirOnStart: true,
          sourceReadOnlyPaths: [readOnlyDir],
        }),
      ).toThrow(/overlap/i)

      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir,
          stagedFiles: [
            {
              sourcePath: nestedBin,
              destRelativePath: '../escape-outside.dat',
            },
          ],
        }),
      ).toThrow(/escapes containment|relative/i)

      // 2. Recursive streaming SHA-256 snapshot catches same-size, same-mtime nested byte tampering
      const snapBefore = captureReadOnlyPathSnapshot(readOnlyDir)
      writeFileSync(nestedBin, Buffer.from('BBBB-1234', 'utf8')) // identical 9-byte length
      utimesSync(nestedBin, originalStatTime, originalStatTime) // identical mtime
      const snapAfter = captureReadOnlyPathSnapshot(readOnlyDir)
      expect(diffReadOnlySnapshots([snapBefore], [snapAfter]).length).toBeGreaterThan(0)

      // 3. Quarantine archiving of newly created files inside backed-up `Saves` directory
      const existingSave = join(savesDir, 'Profile.json')
      writeFileSync(existingSave, '{"level":10}', 'utf8')
      const iso = prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: savesDir,
        },
      })
      const userNewSave = join(savesDir, 'ManualUserSlot99.sav')
      writeFileSync(userNewSave, 'precious-user-save-payload', 'utf8')

      const receipt = iso.rollbackAndVerify()
      expect(receipt.dirRestoredExact).toBe(true)
      expect(existsSync(userNewSave)).toBe(false)
      expect(receipt.dirQuarantinedFiles).toContain('ManualUserSlot99.sav')
      expect(receipt.dirQuarantinePath).toBeTruthy()
      const quarantinedCopy = join(receipt.dirQuarantinePath!, 'ManualUserSlot99.sav')
      expect(existsSync(quarantinedCopy)).toBe(true)
      expect(readFileSync(quarantinedCopy, 'utf8')).toBe('precious-user-save-payload')

      // 4. `unexpectedNewFilePolicy: 'preserve_in_place'` leaves new files intact in place while restoring originals
      const isoPreserve = prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: savesDir,
          unexpectedNewFilePolicy: 'preserve_in_place',
        },
      })
      const keptSave = join(savesDir, 'KeptSlot.sav')
      writeFileSync(keptSave, 'keep-me-in-place', 'utf8')
      writeFileSync(existingSave, '{"level":999}', 'utf8')
      const preserveReceipt = isoPreserve.rollbackAndVerify()
      expect(preserveReceipt.dirRestoredExact).toBe(true)
      expect(readFileSync(existingSave, 'utf8')).toBe('{"level":10}')
      expect(existsSync(keptSave)).toBe(true)
      expect(readFileSync(keptSave, 'utf8')).toBe('keep-me-in-place')
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }
  })

  it('r05 (B1-08/10/11): isolates recycled Win32 helper close callbacks, guards C# signed 16-bit DragClient mouse-up, and rejects undeclared VBA-M keys', async () => {
    // 1. WGC stream client recycle race: delayed `close` from Process A must NOT poison Process B's pending capture
    if (process.platform === 'win32') {
      const wgcProcs: ReturnType<typeof createFakeChildProcess>[] = []
      const wgcClient = createWin32WgcStreamClient({
        timeoutMs: 40,
        spawnProcess: (() => {
          const created = createFakeChildProcess()
          wgcProcs.push(created)
          return created.proc
        }) as unknown as typeof import('node:child_process').spawn,
      })

      // First capture times out -> recycles Process A
      const timedOutRes = await wgcClient.capture({ windowId: '1001', timeoutMs: 30 })
      expect(timedOutRes.ok).toBe(false)
      expect(wgcProcs).toHaveLength(1)

      // Second capture spawns Process B and stays pending while Process A emits delayed `'close'`
      const secondCapturePromise = wgcClient.capture({ windowId: '1001', timeoutMs: 2000 })
      await new Promise(resolve => setTimeout(resolve, 15))
      expect(wgcProcs).toHaveLength(2)
      wgcProcs[0]!.emitClose(1) // delayed close from old Process A!

      // Now Process B responds -> must resolve cleanly!
      const fakePngB64 = Buffer.from('fake-png-bytes').toString('base64')
      wgcProcs[1]!.emitStdoutLine(JSON.stringify({
        ok: true,
        width: 640,
        height: 360,
        imageBase64: fakePngB64,
      }))
      const secondRes = await secondCapturePromise
      expect(secondRes.ok).toBe(true)
      expect(secondRes.width).toBe(640)
      wgcClient.dispose()

      // 2. Win32 background PowerShell daemon recycle race: delayed `close` from Daemon A must NOT poison Daemon B
      const bgProcs: ReturnType<typeof createFakeChildProcess>[] = []
      const bgChannel = createWin32BackgroundInputChannel({
        commandTimeoutMs: 40,
        spawnProcess: (() => {
          const created = createFakeChildProcess()
          bgProcs.push(created)
          queueMicrotask(() => {
            created.emitStdoutLine(JSON.stringify({ ready: true }))
          })
          return created.proc
        }) as unknown as typeof import('node:child_process').spawn,
      })

      // First ping times out -> recycles Daemon A
      await expect(bgChannel.ping()).rejects.toThrow(/timed out/)
      expect(bgProcs).toHaveLength(1)

      // Second ping spawns Daemon B; while pending, emit delayed `close` from Daemon A
      const secondPingPromise = bgChannel.ping()
      await new Promise(resolve => setTimeout(resolve, 15))
      expect(bgProcs).toHaveLength(2)
      bgProcs[0]!.emitClose(1) // delayed close from old Daemon A!

      const reqJson = JSON.parse(bgProcs[1]!.stdinLines[0]!) as { requestId: string }
      bgProcs[1]!.emitStdoutLine(JSON.stringify({
        requestId: reqJson.requestId,
        ok: true,
        action: 'ping',
      }))
      const pingRes = await secondPingPromise
      expect(pingRes.ok).toBe(true)
      bgChannel.dispose()
    }

    // 3. Verify Win32 C# daemon script safety invariants (`B1-07`, `B1-10`)
    expect(WIN32_BACKGROUND_DAEMON_SCRIPT).toContain('x < short.MinValue || x > short.MaxValue')
    expect(WIN32_BACKGROUND_DAEMON_SCRIPT).toContain('if (!ClientToScreen(hWnd, ref origin)) return false;')
    expect(WIN32_BACKGROUND_DAEMON_SCRIPT).toMatch(/finally\s*\{\s*if\s*\(!PostMessageW\(leafHwnd,\s*WM_LBUTTONUP/)
    expect(WIN32_BACKGROUND_DAEMON_SCRIPT).toContain('belongs to PID $ownerPid, expected $qPid')

    // 4. Verify VBA-M emulator driver enforces `declaredKeys` (`L`/`R` rejected by default) and `forbiddenTextPatterns` (`B1-11`)
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m7-1-vbam-'))
    try {
      const sharp = loadWorkspaceSharp()
      const samplePng = join(rootTmp, 'native.png')
      const pngBuf = await sharp({
        create: {
          width: 240,
          height: 160,
          channels: 3,
          background: { r: 64, g: 128, b: 96 },
        },
      }).png().toBuffer()
      writeFileSync(samplePng, pngBuf)

      let stepCalls = 0
      const mockClient = {
        frameCount: 1,
        capture: async () => samplePng,
        step: async () => {
          stepCalls += 1
        },
        saveState: async () => join(rootTmp, 's.sgm'),
        loadState: async () => undefined,
        close: async () => undefined,
      } as unknown as VbamHeadlessProtocolClient

      const vbamDriver = await createHeadlessPixelGamepadDriver({
        client: mockClient,
        screenshotDir: join(rootTmp, 'shots'),
      })

      const undeclaredRes = await vbamDriver.executeAction({
        action: { op: 'press_key', key: 'l' },
      })
      expect(undeclaredRes.dispatched).toBe(false)
      expect(undeclaredRes.actionSummary).toBe('invalid_key:l')
      expect(stepCalls).toBe(0)

      const forbiddenRes = await vbamDriver.executeAction({
        action: { op: 'press_key', key: 'select' },
        forbiddenTextPatterns: ['select'],
      })
      expect(forbiddenRes.dispatched).toBe(false)
      expect(forbiddenRes.actionSummary).toBe('forbidden_key:select')
      expect(stepCalls).toBe(0)
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }
  })

  it('r06 (B1-13/14): blocks occluded Playwright clicks instead of bypassing via raw DOM el.click(), checks bbox ConsequencePolicy, and releases mouse.up() on drag failure', async () => {
    let domEvaluateClickCalls = 0
    let mouseUpCalls = 0
    let failMouseMove = false

    const makeLocator = (): WebLocator => {
      const loc: WebLocator = {
        first: () => loc,
        count: async () => 1,
        isVisible: async () => true,
        isEnabled: async () => true,
        scrollIntoViewIfNeeded: async () => undefined,
        click: async () => {
          throw new Error('locator.click: Timeout 2200ms exceeded. <div class="modal-backdrop"> intercepts pointer events')
        },
        dblclick: async () => undefined,
        hover: async () => undefined,
        fill: async () => undefined,
        selectOption: async () => [],
        textContent: async () => 'Confirm Turn',
        getAttribute: async () => null,
        evaluate: async () => {
          domEvaluateClickCalls += 1
          return undefined as never
        },
      }
      return loc
    }

    const mockPage: WebPage = {
      addInitScript: async () => undefined,
      goto: async () => undefined,
      waitForTimeout: async () => undefined,
      evaluate: async (_fn, arg) => {
        if (arg && typeof arg === 'object' && 'px' in (arg as Record<string, unknown>)) {
          return { __livePointHit: true, empty: true } as never
        }
        if (arg && typeof arg === 'object' && '__verifyLiveRef' in (arg as Record<string, unknown>)) {
          return {
            __liveElementIdentity: true as const,
            explicitRole: null,
            isButtonInput: false,
            role: 'button',
            tag: 'button',
            name: 'Confirm Turn',
            ariaLabel: '',
            ariaDescription: '',
            textContent: 'Confirm Turn',
            titleText: '',
            inputValue: '',
            disabled: false,
            inDialog: true,
            bbox: { x: 100, y: 100, width: 140, height: 44 },
          } as never
        }
        return {
          url: 'http://localhost:5173/game',
          title: 'Mock Strategy Game',
          hasCanvas: false,
          hasActiveDialog: true,
          visibleTextBlocks: [{ region: 'dialog', text: 'Modal Overlay Active' }],
          elements: [
            {
              ref: 'e1',
              source: 'dom' as const,
              role: 'button',
              tag: 'button',
              name: 'Confirm Turn',
              label: 'Confirm Turn',
              enabled: true,
              disabled: false,
              bbox: { x: 100, y: 100, width: 140, height: 44 },
            },
            {
              ref: 'e2',
              source: 'dom' as const,
              role: 'button',
              tag: 'button',
              name: 'Buy Now $9.99',
              label: 'Buy Now $9.99',
              enabled: true,
              disabled: false,
              bbox: { x: 400, y: 260, width: 140, height: 44 },
            },
          ],
        } as never
      },
      locator: () => makeLocator(),
      keyboard: {
        press: async () => undefined,
      },
      mouse: {
        move: async (_x, _y, opts) => {
          if (failMouseMove && opts?.steps)
            throw new Error('Simulated mid-drag renderer disconnect')
        },
        click: async () => undefined,
        dblclick: async () => undefined,
        down: async () => undefined,
        up: async () => {
          mouseUpCalls += 1
        },
        wheel: async () => undefined,
      },
      screenshot: async () => Buffer.from('fake-png'),
    }

    const profile: GameValidationProfile = {
      gameId: 'mock-r06',
      displayName: 'Mock R06',
      url: 'http://localhost:5173/game',
      viewport: { width: 1280, height: 720 },
      safetyPolicy: {
        forbiddenTextPatterns: [],
      },
      matches: [],
    } as unknown as GameValidationProfile

    const driver = await createPlaywrightAtomicSurfaceDriver({
      page: mockPage,
      profile,
      consequenceLexicon: DEFAULT_COMMON_UI_LEXICON,
      consequencePolicy: {
        ...DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        allowRealMoney: false,
      },
    })

    // 1. Occluded click MUST return `dispatched: false` + `click_occluded_or_intercepted` and NEVER call raw DOM `loc.evaluate`
    const occludedRes = await driver.executeAction({
      action: { op: 'click', ref: 'e1' },
    })
    expect(occludedRes.dispatched).toBe(false)
    expect(occludedRes.unexpectedEffects).toContain('click_occluded_or_intercepted')
    expect(domEvaluateClickCalls).toBe(0)

    // 2. Raw coordinate `click(x, y)` hitting `Buy Now $9.99` bbox MUST be blocked by `ConsequencePolicy`
    const consequenceRes = await driver.executeAction({
      action: { op: 'click', x: 450, y: 280 },
    })
    expect(consequenceRes.dispatched).toBe(false)
    expect(consequenceRes.actionSummary).toBe('blocked:consequence_blocked:real_money')
    expect(consequenceRes.unexpectedEffects).toContain('consequence_blocked:real_money')

    // 3. Mid-drag exception MUST still invoke `page.mouse.up()` via `try / finally`
    failMouseMove = true
    const dragFailRes = await driver.executeAction({
      action: { op: 'drag', fromX: 120, fromY: 120, toX: 300, toY: 300 },
    })
    expect(dragFailRes.dispatched).toBe(false)
    expect(mouseUpCalls).toBe(1)
  })
})
