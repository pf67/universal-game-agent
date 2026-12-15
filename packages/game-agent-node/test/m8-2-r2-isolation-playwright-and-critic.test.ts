import type {
  AtomicAgentSessionResult,
  AtomicRawTurnRecord,
  AtomicUiElement,
  GameValidationProfile,
  RunPolicy,
} from '@proj-airi/game-agent-core'

import type { WebLocator, WebPage } from '../src'

import { Buffer } from 'node:buffer'
import { createHash } from 'node:crypto'
import {
  closeSync,
  existsSync,
  constants as fsConstants,
  mkdirSync,
  mkdtempSync,
  openSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

import {
  appendNarrativeLinesToTimeline,
  createEmptyPersistentGameMemory,
  createTimelineMemoryState,
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_CONSEQUENCE_COMMIT_POLICY,
  resolveDeliberationMode,
  runAtomicGameAgentSession,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  createGeminiCompletionCriticAdapter,
  createPersistentGameMemoryStore,
  createPlaywrightAtomicSurfaceDriver,
  executeModalAwareDomScrollInBrowser,
  PersistentMemoryCorruptionError,
  prepareDesktopLaunchIsolation,
  renderRawTurnTrajectoryPrompts,
} from '../src'

function sha256File(path: string): string {
  return createHash('sha256').update(readFileSync(path)).digest('hex')
}

describe('m8.2 R2 desktop WAL isolation, Playwright policy/scroll/restore hardening, Critic gates, and persistent lease closure', () => {
  it('enforces R2-01 (P0): preserves nested Saves/Config.ini across case-variant Saves/config.ini dual protection + crash recovery without false deletion', () => {
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m8-2-r2-01-'))
    try {
      const workDir = join(rootTmp, 'sandbox-workdir')
      const savesDir = join(rootTmp, 'UserSaves')
      mkdirSync(savesDir, { recursive: true })

      // Disk file uses capital `Config.ini` inside `UserSaves`, while `externalIniGuard` specifies lowercase `config.ini`!
      const diskConfigIni = join(savesDir, 'Config.ini')
      const lowerConfigIni = join(savesDir, 'config.ini')
      const slotSav = join(savesDir, 'Slot0.sav')
      const originalIniText = '[Video]\r\nFullScreen=1\r\nBorderless=0\r\n'
      writeFileSync(diskConfigIni, originalIniText, 'utf8')
      writeFileSync(slotSav, Buffer.from([10, 20, 30, 40]))
      const expectedIniSha = sha256File(diskConfigIni)
      const expectedSlotSha = sha256File(slotSav)

      // 1. Launch with BOTH `externalDirBackupGuard` (`UserSaves`) AND `externalIniGuard` (`UserSaves/config.ini`, `patchInPlace: true`)
      let releaseR201Crash = () => {}
      prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: savesDir,
          unexpectedNewFilePolicy: 'quarantine_and_clean',
        },
        externalIniGuard: {
          iniPath: lowerConfigIni,
          patchInPlace: true,
          patches: [
            { section: 'Video', settings: { FullScreen: '0', Borderless: '1' } },
          ],
        },
      }, process.cwd(), {
        simulatedOwnerPid: 99_999_996,
        onTargetLocksAcquired: (fn) => {
          releaseR201Crash = fn
        },
      })

      // Patched in-place during run
      expect(readFileSync(diskConfigIni, 'utf8')).toContain('FullScreen=0')
      // Only a SINGLE unified directory WAL may exist in sibling `.airi-isolation-wal` (NO second conflicting `ini-*` WAL!)
      const walRoot = join(rootTmp, '.airi-isolation-wal')
      const walSlots = readdirSync(walRoot)
      const dirSlots = walSlots.filter(s => s.startsWith('dir-'))
      const iniSlots = walSlots.filter(s => s.startsWith('ini-'))
      expect(dirSlots).toHaveLength(1)
      expect(existsSync(join(walRoot, dirSlots[0]!, 'wal-manifest.json'))).toBe(true)
      expect(iniSlots).toHaveLength(0)

      // Simulate game mutating `Config.ini` + dropping crash temp file before SIGKILL (skip `rollbackAndVerify`; kernel closes OS locks!)
      writeFileSync(diskConfigIni, '[Video]\r\nFullScreen=0\r\nCrashDirty=999\r\n', 'utf8')
      writeFileSync(join(savesDir, 'crash-autosave.tmp'), 'dirty-crash-data', 'utf8')
      releaseR201Crash()

      // 2. Restart session: crash recovery MUST restore `Config.ini` byte-for-byte (NEVER delete it!)
      const recoveredSession = prepareDesktopLaunchIsolation({
        workDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: savesDir,
          unexpectedNewFilePolicy: 'quarantine_and_clean',
        },
        externalIniGuard: {
          iniPath: lowerConfigIni,
          patchInPlace: true,
          patches: [
            { section: 'Video', settings: { FullScreen: '0' } },
          ],
        },
      })
      expect(recoveredSession.walRecoveredOnStart).toBe(true)
      recoveredSession.rollbackAndVerify()

      expect(existsSync(diskConfigIni)).toBe(true)
      expect(sha256File(diskConfigIni)).toBe(expectedIniSha)
      expect(sha256File(slotSav)).toBe(expectedSlotSha)
      expect(existsSync(join(savesDir, 'crash-autosave.tmp'))).toBe(false)
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }
  })

  it('enforces R2-02 (P0) & R2-04..07: blocks ancestor workDir & unowned cleanWorkDirOnStart, fails fast on corrupt WAL/hash mismatch, enforces live PID lock, and preserves preserve_in_place + per-txId quarantine', () => {
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m8-2-r2-02-'))
    try {
      const protectedRepoChild = join(rootTmp, 'protected-assets')
      mkdirSync(protectedRepoChild, { recursive: true })
      writeFileSync(join(protectedRepoChild, 'rom.bin'), 'important-asset', 'utf8')

      // 1. `R2-02`: `workDir` configured as an ancestor containing `sourceReadOnlyPaths` MUST throw immediately!
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: rootTmp,
          cleanWorkDirOnStart: false,
          sourceReadOnlyPaths: [protectedRepoChild],
        }),
      ).toThrow(/overlaps protected path/)

      // 2. `R2-02`: Non-empty `workDir` WITHOUT valid `.airi-sandbox-owner.json` MUST refuse `cleanWorkDirOnStart: true`!
      const userFolder = join(rootTmp, 'accidental-user-documents')
      mkdirSync(userFolder, { recursive: true })
      const preciousDoc = join(userFolder, 'notes.txt')
      writeFileSync(preciousDoc, 'do-not-delete-user-file', 'utf8')

      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: userFolder,
          cleanWorkDirOnStart: true,
        }),
      ).toThrow(/Refusing to clean non-empty unowned directory/)
      expect(readFileSync(preciousDoc, 'utf8')).toBe('do-not-delete-user-file')

      // Even a forged `.airi-sandbox-owner.json` pointing to a DIFFERENT `workDir` MUST be rejected!
      writeFileSync(
        join(userFolder, '.airi-sandbox-owner.json'),
        JSON.stringify({ marker: 'airi-desktop-isolation-sandbox.v1', workDir: join(rootTmp, 'other-dir') }),
        'utf8',
      )
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: userFolder,
          cleanWorkDirOnStart: true,
        }),
      ).toThrow(/ownership mismatch/)
      const walSubRoot = join(rootTmp, 'wal-subroot')
      mkdirSync(walSubRoot, { recursive: true })
      const walWorkDir = join(walSubRoot, 'wal-hardening-sandbox')
      const walHardeningWalRoot = join(walSubRoot, '.airi-isolation-wal')
      const extDir = join(walSubRoot, 'ext-saves')
      mkdirSync(extDir, { recursive: true })
      writeFileSync(join(extDir, 'profile.dat'), 'baseline-profile-v1', 'utf8')

      let releaseR204Crash = () => {}
      prepareDesktopLaunchIsolation({
        workDir: walWorkDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: { dirPath: extDir },
      }, process.cwd(), {
        simulatedOwnerPid: 99_999_995,
        onTargetLocksAcquired: (fn) => {
          releaseR204Crash = fn
        },
      })
      releaseR204Crash()
      const walDirSlotName = readdirSync(walHardeningWalRoot).find(s => s.startsWith('dir-'))!
      expect(walDirSlotName).toBeTruthy()
      const dirManifestPath = join(walHardeningWalRoot, walDirSlotName, 'wal-manifest.json')
      const validManifestRaw = readFileSync(dirManifestPath, 'utf8')

      // Corrupt JSON in `wal-manifest.json` -> hard throw!
      writeFileSync(dirManifestPath, '{ truncated corrupt json', 'utf8')
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: walWorkDir,
          cleanWorkDirOnStart: true,
          externalDirBackupGuard: { dirPath: extDir },
        }),
      ).toThrow(/Corrupt (?:directory |INI )?WAL manifest JSON/)

      // Restore valid manifest JSON, then tamper with the WAL backup bytes so SHA-256 mismatches -> hard throw!
      writeFileSync(dirManifestPath, validManifestRaw, 'utf8')
      writeFileSync(join(walHardeningWalRoot, walDirSlotName, 'files', 'profile.dat'), 'tampered-bytes', 'utf8')
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: walWorkDir,
          cleanWorkDirOnStart: true,
          externalDirBackupGuard: { dirPath: extDir },
        }),
      ).toThrow(/SHA-256 mismatch/)

      // 4. `R2-06`: Live managed process (`bindManagedProcessId(process.pid)`) blocks premature `rollbackAndVerify` AND blocks crash recovery while `spawnedPid` is alive!
      const livePidWorkDir = join(rootTmp, 'live-pid-sandbox')
      const liveExtDir = join(rootTmp, 'live-ext-saves')
      mkdirSync(liveExtDir, { recursive: true })
      writeFileSync(join(liveExtDir, 'state.sav'), 'clean-state', 'utf8')

      const liveSession = prepareDesktopLaunchIsolation({
        workDir: livePidWorkDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: { dirPath: liveExtDir },
      })
      expect(liveSession.walRecoveredOnStart).toBe(false)
      liveSession.bindManagedProcessId(process.pid)
      expect(() => liveSession.rollbackAndVerify()).toThrow(/still alive/)
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: livePidWorkDir,
          cleanWorkDirOnStart: true,
          externalDirBackupGuard: { dirPath: liveExtDir },
        }),
      ).toThrow(/already locked|still alive/)

      // Once managed process exits (simulate non-existent dead PID `99999999`), `rollbackAndVerify` succeeds cleanly!
      liveSession.bindManagedProcessId(99_999_999)
      const cleanRes = liveSession.rollbackAndVerify()
      expect(cleanRes.dirRestoredExact).toBe(true)

      // 5. `R2-07`: `preserve_in_place` on newly created external directory survives crash recovery, and consecutive quarantine runs isolate by `<transactionId>`
      const preserveWorkDir = join(rootTmp, 'preserve-sandbox')
      const newDynamicSavesDir = join(rootTmp, 'freshly-created-saves-dir')
      expect(existsSync(newDynamicSavesDir)).toBe(false)

      let releaseR207Crash = () => {}
      prepareDesktopLaunchIsolation({
        workDir: preserveWorkDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: newDynamicSavesDir,
          unexpectedNewFilePolicy: 'preserve_in_place',
        },
      }, process.cwd(), {
        simulatedOwnerPid: 99_999_994,
        onTargetLocksAcquired: (fn) => {
          releaseR207Crash = fn
        },
      })
      // Game creates `newDynamicSavesDir/autosave.sav` then crashes (skip `rollbackAndVerify`; kernel closes OS locks!)
      mkdirSync(newDynamicSavesDir, { recursive: true })
      const preservedSaveFile = join(newDynamicSavesDir, 'autosave.sav')
      writeFileSync(preservedSaveFile, 'keep-me-across-crash-recovery', 'utf8')
      releaseR207Crash()

      const afterPreserveCrash = prepareDesktopLaunchIsolation({
        workDir: preserveWorkDir,
        cleanWorkDirOnStart: false,
        externalDirBackupGuard: {
          dirPath: newDynamicSavesDir,
          unexpectedNewFilePolicy: 'preserve_in_place',
        },
      })
      expect(afterPreserveCrash.walRecoveredOnStart).toBe(true)
      expect(existsSync(preservedSaveFile)).toBe(true)
      expect(readFileSync(preservedSaveFile, 'utf8')).toBe('keep-me-across-crash-recovery')
      afterPreserveCrash.rollbackAndVerify()

      // Consecutive `quarantine` runs with same filename `drop.sav` write into distinct `<transactionId>` folders without overwriting!
      const qWorkDir = join(rootTmp, 'quarantine-tx-sandbox')
      const qSavesDir = join(rootTmp, 'quarantine-saves')
      mkdirSync(qSavesDir, { recursive: true })

      const qRun1 = prepareDesktopLaunchIsolation({
        workDir: qWorkDir,
        cleanWorkDirOnStart: false,
        externalDirBackupGuard: { dirPath: qSavesDir, unexpectedNewFilePolicy: 'quarantine_and_clean' },
      })
      writeFileSync(join(qSavesDir, 'drop.sav'), 'run-1-payload', 'utf8')
      const qRes1 = qRun1.rollbackAndVerify()

      const qRun2 = prepareDesktopLaunchIsolation({
        workDir: qWorkDir,
        cleanWorkDirOnStart: false,
        externalDirBackupGuard: { dirPath: qSavesDir, unexpectedNewFilePolicy: 'quarantine_and_clean' },
      })
      writeFileSync(join(qSavesDir, 'drop.sav'), 'run-2-payload', 'utf8')
      const qRes2 = qRun2.rollbackAndVerify()

      expect(qRes1.dirQuarantinePath).toBeTruthy()
      expect(qRes2.dirQuarantinePath).toBeTruthy()
      expect(qRes1.dirQuarantinePath).not.toBe(qRes2.dirQuarantinePath)
      expect(readFileSync(join(qRes1.dirQuarantinePath!, 'drop.sav'), 'utf8')).toBe('run-1-payload')
      expect(readFileSync(join(qRes2.dirQuarantinePath!, 'drop.sav'), 'utf8')).toBe('run-2-payload')
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }
  })

  it('enforces R2-03 (P0), R2-10, R2-11: blocks coordinate clicks on hidden forbidden/payment elements, blocks in-place label mutations to payment/other actions, single-commits select by label, and enforces strict restore()', async () => {
    let liveE1Label = '下一步'
    const selectCalls: Array<string | { label: string }> = []
    const mouseClicks: Array<[number, number]> = []
    let domLocatorClicks = 0
    let loadHookReturn: boolean | undefined = false
    let hasLoadHook = true
    let reloadCount = 0

    const makeLoc = (ref: string): WebLocator => {
      const loc: WebLocator = {
        first: () => loc,
        count: async () => (ref === 'e_gone' ? 0 : 1),
        isVisible: async () => true,
        isEnabled: async () => true,
        scrollIntoViewIfNeeded: async () => undefined,
        click: async () => { domLocatorClicks += 1 },
        dblclick: async () => undefined,
        hover: async () => undefined,
        fill: async () => undefined,
        selectOption: async (val) => {
          selectCalls.push(val)
          return ['hard_val']
        },
        textContent: async () => (ref === 'e1' ? liveE1Label : 'Difficulty'),
        getAttribute: async () => null,
        evaluate: async (_fn, desired) => {
          if (desired === '困难模式')
            return 'label' as never
          return 'value' as never
        },
      }
      return loc
    }

    const visibleElements: AtomicUiElement[] = [
      {
        ref: 'e1',
        source: 'dom',
        role: 'button',
        tag: 'button',
        name: '下一步',
        disabled: false,
        bbox: { x: 80, y: 120, width: 120, height: 40 },
      },
      {
        ref: 'e_sel',
        source: 'dom',
        role: 'combobox',
        tag: 'select',
        name: '难度选择',
        disabled: false,
        bbox: { x: 80, y: 200, width: 160, height: 36 },
      },
    ]
    // `policyElements` ALSO retains the hidden forbidden button at `(400, 260, 140x44)` (`R2-03`)!
    const policyElements: AtomicUiElement[] = [
      ...visibleElements,
      {
        ref: 'policy-hidden-1',
        source: 'dom',
        role: 'button',
        tag: 'button',
        name: '危险特惠礼包',
        disabled: false,
        bbox: { x: 400, y: 260, width: 140, height: 44 },
      },
    ]

    const storedLocal = new Map<string, string>([['turn', '1']])
    const storedSession = new Map<string, string>([['branch', 'alpha']])

    const mockPage: WebPage = {
      url: () => 'http://localhost:5173/arena',
      goto: async () => { reloadCount += 1 },
      reload: async () => { reloadCount += 1 },
      waitForTimeout: async () => undefined,
      locator: (sel: string) => {
        const m = sel.match(/data-airi-ref="([^"]+)"/)
        return makeLoc(m?.[1] ?? 'e1')
      },
      keyboard: {
        press: async () => undefined,
        type: async () => undefined,
      },
      mouse: {
        move: async () => undefined,
        click: async (x, y) => { mouseClicks.push([x, y]) },
        dblclick: async () => undefined,
        down: async () => undefined,
        up: async () => undefined,
        wheel: async () => undefined,
      },
      screenshot: async () => Buffer.from('fake-png'),
      evaluate: async (fn, arg) => {
        // 1. `snapshotDom` passes `forbiddenTextPatterns` array
        if (Array.isArray(arg)) {
          return {
            url: 'http://localhost:5173/arena',
            title: 'Arena',
            hasCanvas: false,
            hasActiveDialog: false,
            visibleTextBlocks: [{ region: 'main', text: 'Round 1' }],
            elements: visibleElements,
            policyElements,
          } as never
        }
        // 2. `verifyLiveCoordinateBeforeCommit` passes `{ px, py, dlgSel }`
        if (arg && typeof arg === 'object' && 'px' in (arg as Record<string, unknown>) && 'py' in (arg as Record<string, unknown>)) {
          const { px, py } = arg as { px: number, py: number }
          if (px === 700 && py === 320) {
            return {
              __livePointHit: true as const,
              tag: 'button',
              role: 'button',
              name: 'Buy Now $19.99',
              disabled: false,
              inDialog: false,
              inNavigation: false,
              bbox: { x: 660, y: 300, width: 140, height: 44 },
            } as never
          }
          return { __livePointHit: true as const, empty: true as const } as never
        }
        // 3. `verifyLiveLocatorBeforeCommit` passes `{ __verifyLiveRef: true, ... }`
        if (arg && typeof arg === 'object' && '__verifyLiveRef' in (arg as Record<string, unknown>)) {
          const refId = (arg as { refId: string }).refId
          if (refId === 'e_sel') {
            return {
              __liveElementIdentity: true as const,
              explicitRole: null,
              isButtonInput: false,
              role: 'select',
              tag: 'select',
              name: '难度',
              ariaLabel: '',
              ariaDescription: '',
              textContent: '',
              titleText: '',
              inputValue: '',
              disabled: false,
              inDialog: false,
              bbox: { x: 100, y: 180, width: 140, height: 36 },
            } as never
          }
          return {
            __liveElementIdentity: true as const,
            explicitRole: null,
            isButtonInput: false,
            role: 'button',
            tag: 'button',
            name: liveE1Label,
            ariaLabel: '',
            ariaDescription: '',
            textContent: liveE1Label,
            titleText: '',
            inputValue: '',
            disabled: false,
            inDialog: false,
            bbox: { x: 100, y: 100, width: 140, height: 44 },
          } as never
        }
        // 3b. `restore()` post-navigation verification (`V2-07`)
        if (arg && typeof arg === 'object' && '__postRestoreVerify' in (arg as Record<string, unknown>)) {
          const s = (arg as {
            snap: {
              localStorageAvailable: boolean
              sessionStorageAvailable: boolean
              localStorageEntries: Array<[string, string]>
              sessionStorageEntries: Array<[string, string]>
            }
          }).snap
          const lsOk = !s.localStorageAvailable || (
            storedLocal.size === s.localStorageEntries.length
            && s.localStorageEntries.every(([k, v]) => storedLocal.get(k) === v)
          )
          const ssOk = !s.sessionStorageAvailable || (
            storedSession.size === s.sessionStorageEntries.length
            && s.sessionStorageEntries.every(([k, v]) => storedSession.get(k) === v)
          )
          return (lsOk && ssOk) as never
        }
        // 4. `restore()` passes `{ localStorageEntries: [string, string][], sessionStorageEntries: [string, string][], hasAppSaveHook, appState }`
        if (arg && typeof arg === 'object' && 'localStorageEntries' in (arg as Record<string, unknown>)) {
          const snap = arg as {
            localStorageEntries: Array<[string, string]>
            sessionStorageEntries: Array<[string, string]>
            hasAppSaveHook: boolean
          }
          storedLocal.clear()
          for (const [k, v] of snap.localStorageEntries)
            storedLocal.set(k, v)
          storedSession.clear()
          for (const [k, v] of snap.sessionStorageEntries)
            storedSession.set(k, v)
          if (snap.hasAppSaveHook) {
            if (loadHookReturn === false) {
              return {
                ok: false,
                error: 'Application rejected checkpoint restore (__airiLoadState returned false).',
              } as never
            }
            return { ok: true, restoredInPlaceByHook: true } as never
          }
          return {
            ok: true,
            restoredInPlaceByHook: false,
          } as never
        }
        // 5. `checkpoint()` vs `window.location.href` vs `activeIsEditable`
        const fnSrc = String(fn)
        if (fnSrc.includes('location.href') && !fnSrc.includes('localStorageEntries')) {
          return 'http://localhost:5173/arena' as never
        }
        if (fnSrc.includes('localStorageEntries')) {
          return {
            origin: 'http://localhost:5173',
            url: 'http://localhost:5173/arena',
            localStorageAvailable: true,
            sessionStorageAvailable: true,
            localStorageEntries: Array.from(storedLocal.entries()),
            sessionStorageEntries: Array.from(storedSession.entries()),
            hasAppSaveHook: hasLoadHook,
            appState: hasLoadHook ? { turn: 1 } : undefined,
          } as never
        }
        return false as never
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'r2-03-sim',
      gameId: 'r2_03_sim',
      displayName: 'R2-03 Sim',
      entryUrl: 'http://localhost:5173/arena',
      goal: 'Play safely.',
      safetyPolicy: {
        forbiddenTextPatterns: ['危险特惠礼包'],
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

    const obs = await driver.observe()
    // Hidden forbidden button is NOT exposed to the model in `obs.elements`
    expect(obs.elements.some(e => e.name.includes('危险特惠礼包'))).toBe(false)

    // `R2-03` (a): Coordinate `click(450, 280)` inside hidden forbidden button's bbox is BLOCKED via `policyElements`!
    const hiddenForbiddenClick = await driver.executeAction({
      action: { op: 'click', x: 450, y: 280 },
    })
    expect(hiddenForbiddenClick.dispatched).toBe(false)
    expect(hiddenForbiddenClick.blockedByPolicy).toBe('危险特惠礼包')
    expect(mouseClicks).toHaveLength(0)

    // `R2-03` (b): Coordinate `click(700, 320)` hitting a newly-appeared unindexed payment overlay is BLOCKED via `elementFromPoint` live check!
    const liveOverlayClick = await driver.executeAction({
      action: { op: 'click', x: 700, y: 320 },
    })
    expect(liveOverlayClick.dispatched).toBe(false)
    expect(liveOverlayClick.unexpectedEffects).toContain('consequence_blocked:real_money')
    expect(mouseClicks).toHaveLength(0)

    // `R2-10` (a): In-place SPA mutation of `e1` from `"下一步"` -> `"Buy Now $9.99"` is BLOCKED by `verifyLiveLocatorBeforeCommit`!
    liveE1Label = 'Buy Now $9.99'
    const mutatedPaymentClick = await driver.executeAction({
      action: { op: 'click', ref: 'e1' },
    })
    expect(mutatedPaymentClick.dispatched).toBe(false)
    expect(mutatedPaymentClick.unexpectedEffects).toContain('consequence_blocked:real_money')
    expect(domLocatorClicks).toBe(0)

    // `R2-10` (b): In-place SPA mutation of `e1` from `"下一步"` -> `"查看详情"` fails closed (`dom:in_place_identity_mutated:e1`) instead of blind-clicking!
    liveE1Label = '查看详情'
    const mutatedLabelClick = await driver.executeAction({
      action: { op: 'click', ref: 'e1' },
    })
    expect(mutatedLabelClick.dispatched).toBe(false)
    expect(mutatedLabelClick.evidenceRefs).toContain('dom:in_place_identity_mutated:e1')
    expect(domLocatorClicks).toBe(0)

    // `R2-10` (c): `select` resolves label `"困难模式"` read-only first and dispatches `selectOption` ONCE!
    const selRes = await driver.executeAction({
      action: { op: 'select', ref: 'e_sel', value: '困难模式' },
    })
    expect(selRes.dispatched).toBe(true)
    expect(selectCalls).toEqual([{ label: '困难模式' }])

    // `R2-11` (a): `restore()` throws when `__airiLoadState` returns `false`!
    hasLoadHook = true
    loadHookReturn = false
    const cp1 = await driver.checkpoint!('cp_hook_reject')
    await expect(driver.restore!(cp1.slotId)).rejects.toThrow(/rejected checkpoint restore/)

    // `R2-11` (b): Without `__airiLoadState`, `restore()` restores empty `localStorage` + `sessionStorage` AND reloads page!
    hasLoadHook = false
    storedLocal.clear() // empty localStorage!
    const cp2 = await driver.checkpoint!('cp_storage_only')
    storedLocal.set('polluted', 'yes')
    const reloadsBefore = reloadCount
    await driver.restore!(cp2.slotId)
    expect(storedLocal.size).toBe(0)
    expect(storedSession.get('branch')).toBe('alpha')
    expect(reloadCount).toBe(reloadsBefore + 1)
  })

  it('enforces R2-08 & R2-09: executes production executeModalAwareDomScrollInBrowser offline on an 88-card modal with 40px micro-scrollboxes, inner-bottom bubbling, boundary lock, and z-index topmost modal isolation', () => {
    interface FakeRect { left: number, top: number, width: number, height: number }
    interface FakeStyle { display: string, visibility: string, opacity: string, overflowX: string, overflowY: string, zIndex: string }

    class FakeElement {
      tagName: string
      id = ''
      parentElement: FakeHTMLElement | null = null
      children: FakeHTMLElement[] = []
      attrs = new Map<string, string>()
      rect: FakeRect = { left: 0, top: 0, width: 100, height: 40 }
      style: FakeStyle = { display: 'block', visibility: 'visible', opacity: '1', overflowX: 'visible', overflowY: 'visible', zIndex: 'auto' }

      constructor(tagName: string) {
        this.tagName = tagName.toUpperCase()
      }

      setAttribute(k: string, v: string) {
        this.attrs.set(k, v)
      }

      getAttribute(k: string): string | null {
        return this.attrs.get(k) ?? null
      }

      appendChild<T extends FakeHTMLElement>(child: T): T {
        child.parentElement = this as unknown as FakeHTMLElement
        this.children.push(child)
        return child
      }

      getBoundingClientRect() {
        return {
          ...this.rect,
          x: this.rect.left,
          y: this.rect.top,
          right: this.rect.left + this.rect.width,
          bottom: this.rect.top + this.rect.height,
        }
      }

      contains(other: unknown): boolean {
        let cur = other as FakeElement | null | undefined
        while (cur) {
          if (cur === this)
            return true
          cur = cur.parentElement
        }
        return false
      }

      matchesSelector(singleSel: string): boolean {
        const s = singleSel.trim()
        if (!s)
          return false
        if (s === 'details:not([open])')
          return this.tagName === 'DETAILS' && !this.attrs.has('open')
        if (s === 'a[href]')
          return this.tagName === 'A' && this.attrs.has('href')
        if (s === '.modal[aria-hidden="false"]')
          return (this.attrs.get('class') ?? '').split(/\s+/).includes('modal') && this.attrs.get('aria-hidden') === 'false'
        if (s.startsWith('[') && s.endsWith(']')) {
          const inner = s.slice(1, -1)
          const eqIdx = inner.indexOf('=')
          if (eqIdx < 0)
            return this.attrs.has(inner)
          const attrName = inner.slice(0, eqIdx).trim()
          const attrVal = inner.slice(eqIdx + 1).trim().replace(/^["']|["']$/g, '').replace(/\\"/g, '"')
          return this.attrs.get(attrName) === attrVal
        }
        return this.tagName === s.toUpperCase()
      }

      matches(selectorList: string): boolean {
        return selectorList.split(',').some(part => this.matchesSelector(part))
      }

      closest(selectorList: string): FakeHTMLElement | null {
        let cur: FakeElement | null = this
        while (cur) {
          if (cur.matches(selectorList))
            return cur as FakeHTMLElement
          cur = cur.parentElement
        }
        return null
      }

      querySelectorAll(selectorList: string): FakeHTMLElement[] {
        const out: FakeHTMLElement[] = []
        const visit = (node: FakeElement) => {
          for (const child of node.children) {
            if (child.matches(selectorList))
              out.push(child)
            visit(child)
          }
        }
        visit(this)
        return out
      }

      querySelector(selectorList: string): FakeHTMLElement | null {
        return this.querySelectorAll(selectorList)[0] ?? null
      }
    }

    class FakeHTMLElement extends FakeElement {
      scrollTop = 0
      scrollLeft = 0
      scrollHeight = 40
      clientHeight = 40
      scrollWidth = 100
      clientWidth = 100
      scrollBy(dx: number, dy: number) {
        const maxTop = Math.max(0, this.scrollHeight - this.clientHeight)
        const maxLeft = Math.max(0, this.scrollWidth - this.clientWidth)
        this.scrollTop = Math.max(0, Math.min(maxTop, this.scrollTop + dy))
        this.scrollLeft = Math.max(0, Math.min(maxLeft, this.scrollLeft + dx))
      }
    }

    const docRoot = new FakeHTMLElement('html')
    const body = docRoot.appendChild(new FakeHTMLElement('body'))
    body.rect = { left: 0, top: 0, width: 1600, height: 1000 }

    // Background button + lower z-index background modal (`z-index: 100`)
    const bgBtn = body.appendChild(new FakeHTMLElement('button'))
    bgBtn.setAttribute('data-airi-ref', 'e_bg')
    const lowerModal = body.appendChild(new FakeHTMLElement('div'))
    lowerModal.setAttribute('role', 'dialog')
    lowerModal.style.zIndex = '100'
    lowerModal.rect = { left: 100, top: 100, width: 600, height: 400 }
    const lowerModalBtn = lowerModal.appendChild(new FakeHTMLElement('button'))
    lowerModalBtn.setAttribute('data-airi-ref', 'e_lower_modal')

    // Topmost CSS-visible `<dialog>` WITHOUT `[open]` attribute (`z-index: 2000`) (`R2-08`)
    const topDialog = body.appendChild(new FakeHTMLElement('dialog'))
    topDialog.id = 'top-card-modal'
    topDialog.style.zIndex = '2000'
    topDialog.rect = { left: 300, top: 120, width: 960, height: 720 }

    // Horizontal-only filter strip inside `topDialog` (must NOT steal vertical `dy = 320` scroll!)
    const horizFilterStrip = topDialog.appendChild(new FakeHTMLElement('div'))
    horizFilterStrip.id = 'horiz-strip'
    horizFilterStrip.rect = { left: 320, top: 140, width: 900, height: 44 }
    horizFilterStrip.style.overflowX = 'auto'
    horizFilterStrip.scrollWidth = 1800
    horizFilterStrip.clientWidth = 900
    horizFilterStrip.scrollHeight = 44
    horizFilterStrip.clientHeight = 44

    // Main 88-card scroll container (`900x600`, `scrollHeight = 2600`)
    const mainCardScroller = topDialog.appendChild(new FakeHTMLElement('div'))
    mainCardScroller.id = 'main-88-card-list'
    mainCardScroller.rect = { left: 320, top: 200, width: 900, height: 600 }
    mainCardScroller.style.overflowY = 'auto'
    mainCardScroller.scrollHeight = 2600
    mainCardScroller.clientHeight = 600

    let firstMicroDescBox!: FakeHTMLElement
    for (let i = 1; i <= 88; i++) {
      const cardBtn = mainCardScroller.appendChild(new FakeHTMLElement('button'))
      cardBtn.setAttribute('data-airi-ref', `e${i}`)
      cardBtn.rect = { left: 340, top: 210 + i * 28, width: 420, height: 64 }

      // Deeper 40px micro-scrollbox inside EVERY card (`380x40`, `scrollHeight = 95`)!
      const microDesc = cardBtn.appendChild(new FakeHTMLElement('div'))
      microDesc.id = `micro-desc-${i}`
      microDesc.rect = { left: 345, top: 220 + i * 28, width: 380, height: 36 }
      microDesc.style.overflowY = 'auto'
      microDesc.scrollHeight = 95
      microDesc.clientHeight = 36
      if (i === 1)
        firstMicroDescBox = microDesc
    }

    const dialogSelector = 'dialog, [role="dialog"], [role="alertdialog"], [aria-modal="true"], .modal[aria-hidden="false"]'
    const g = globalThis as Record<string, unknown>
    const prevElement = g.Element
    const prevHTMLElement = g.HTMLElement
    const prevWindow = g.window
    const prevDocument = g.document

    g.Element = FakeElement
    g.HTMLElement = FakeHTMLElement
    g.window = {
      getComputedStyle: (el: FakeHTMLElement) => el.style,
    }
    g.document = {
      documentElement: docRoot,
      body,
      scrollingElement: docRoot,
      activeElement: body,
      querySelectorAll: (sel: string) => docRoot.querySelectorAll(sel),
      querySelector: (sel: string) => docRoot.querySelector(sel),
      elementFromPoint: (_x: number, _y: number) => mainCardScroller,
    }

    try {
      // 1. Background `ref` or lower-z-index modal `ref` is strictly blocked (`R2-08`)!
      const blockedBg = executeModalAwareDomScrollInBrowser({
        ref: 'e_lower_modal',
        dx: 0,
        dy: 320,
        dialogSelector,
      })
      expect(blockedBg.status).toBe('blocked_outside_dialog')
      expect(blockedBg.moved).toBe(false)

      // 2. Modal scroll without `ref` MUST pick `main-88-card-list` (`900x600`, 88 buttons) over the 88 deeper `380x36` micro-scrollboxes AND ignore horizontal strip (`R2-09`)!
      const mainRes = executeModalAwareDomScrollInBrowser({
        dx: 0,
        dy: 320,
        dialogSelector,
      })
      expect(mainRes.status).toBe('scrolled')
      expect(mainRes.moved).toBe(true)
      expect(mainRes.selectedScrollId).toBe('main-88-card-list')
      expect(mainCardScroller.scrollTop).toBe(320)
      expect(firstMicroDescBox.scrollTop).toBe(0)

      // 3. Explicit `ref` inside an inner micro-scrollbox that is ALREADY at its bottom (`scrollTop = 59`) MUST bubble up to `main-88-card-list` (`R2-09`)!
      firstMicroDescBox.setAttribute('data-airi-ref', 'e_micro_1')
      firstMicroDescBox.scrollTop = 59 // 95 - 36 = 59 (at bottom!)
      const bubbleRes = executeModalAwareDomScrollInBrowser({
        ref: 'e_micro_1',
        dx: 0,
        dy: 320,
        dialogSelector,
      })
      expect(bubbleRes.status).toBe('scrolled')
      expect(bubbleRes.moved).toBe(true)
      expect(bubbleRes.selectedScrollId).toBe('main-88-card-list')
      expect(mainCardScroller.scrollTop).toBe(640)

      // 4. When ALL scrollable containers in `topDialog` reach bottom, returns `{ status: 'boundary', moved: false }` (never wheeling background!)
      mainCardScroller.scrollTop = 2000 // 2600 - 600 = 2000
      for (const node of mainCardScroller.querySelectorAll('div')) {
        node.scrollTop = node.scrollHeight - node.clientHeight
      }
      const boundaryRes = executeModalAwareDomScrollInBrowser({
        dx: 0,
        dy: 320,
        dialogSelector,
      })
      expect(boundaryRes.status).toBe('boundary')
      expect(boundaryRes.handledInDom).toBe(true)
      expect(boundaryRes.moved).toBe(false)
    }
    finally {
      g.Element = prevElement
      g.HTMLElement = prevHTMLElement
      g.window = prevWindow
      g.document = prevDocument
    }
  })

  it('enforces R2-20, R2-21, R2-22, R2-24: blocks non-STOP critic finishReasons & missing calibration locks, serializes multi-instance persistent memory leases, and replays restore() in prompt-renderer', async () => {
    const validPngB64 = Buffer.from('fake-png-frame').toString('base64')

    // 1. `R2-20` (a): Missing calibration lock WITHOUT `allowUncalibratedForEvaluation: true` defaults `enforceLock = true` and fails closed!
    let uncalibratedFetchCalled = false
    const lockedByDefaultCritic = createGeminiCompletionCriticAdapter({
      model: 'gemini-3-flash-preview',
      calibrationReportPath: null,
      apiKey: 'test-dummy-key-123456',
      fetchImpl: async () => {
        uncalibratedFetchCalled = true
        return new Response('{}', { status: 200 })
      },
    })
    const lockedRes = await lockedByDefaultCritic.verifyCompletion({
      sessionId: 's-lock',
      gameId: 'g1',
      goal: 'Clear level.',
      stepIndex: 1,
      trigger: 'model_claim',
      currentFrame: { base64: validPngB64 },
    })
    expect(lockedRes.verdict).toBe('unverified')
    expect(uncalibratedFetchCalled).toBe(false)

    // 2. `R2-20` (b): `finishReason: 'SAFETY'` (or `'RECITATION'`) MUST fail closed (`unverified`) even if response text contains valid `"achieved"` JSON!
    const safetyCritic = createGeminiCompletionCriticAdapter({
      model: 'gemini-3-flash-preview',
      calibrationReportPath: null,
      allowUncalibratedForEvaluation: true,
      apiKey: 'test-dummy-key-123456',
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            candidates: [
              {
                finishReason: 'SAFETY',
                content: {
                  parts: [{ text: '{"verdict":"achieved","evidence":"Looks complete"}' }],
                },
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
    })
    const safetyRes = await safetyCritic.verifyCompletion({
      sessionId: 's-safety',
      gameId: 'g1',
      goal: 'Clear level.',
      stepIndex: 2,
      trigger: 'model_claim',
      currentFrame: { base64: validPngB64 },
    })
    expect(safetyRes.verdict).toBe('unverified')
    expect(safetyRes.evidence).toContain('SAFETY')

    // 3. `R2-21` & `R2-24`: Strict nested macro schema validation + cross-instance filesystem `.lock` serialization!
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m8-2-r2-24-'))
    try {
      const storeInstanceA = createPersistentGameMemoryStore({ storeDir: rootTmp })
      const storeInstanceB = createPersistentGameMemoryStore({ storeDir: rootTmp })

      // Corrupt nested `macros` payload (`steps: [null]`) on disk MUST throw `PersistentMemoryCorruptionError`!
      const badMacroGame = 'bad_macro_schema_game'
      const badMacroPath = storeInstanceA.resolveFilePath(badMacroGame)
      mkdirSync(dirname(badMacroPath), { recursive: true })
      const badPayload = createEmptyPersistentGameMemory(badMacroGame) as unknown as Record<string, unknown>
      badPayload.macros = { broken_macro: { steps: [null] } }
      writeFileSync(badMacroPath, JSON.stringify(badPayload, null, 2), 'utf8')
      await expect(storeInstanceA.load(badMacroGame)).rejects.toBeInstanceOf(PersistentMemoryCorruptionError)

      // Two SEPARATE store instances writing concurrently to the same `gameId` serialize via `.lock` with zero lost rules!
      const rwPolicy: RunPolicy = { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'read_write', humanEscalation: 'off' }
      const mkResult = async (ruleId: string, summary: string): Promise<AtomicAgentSessionResult> => {
        const obs = {
          observationId: `obs-${ruleId}`,
          surfaceHash: `rev-${ruleId}`,
          viewport: { width: 800, height: 600 },
          hasCanvas: false,
          hasActiveDialog: false,
          visibleTextBlocks: [{ region: 'main', text: 'Board ready.' }],
          elements: [{ ref: 'e1', source: 'dom' as const, role: 'button', tag: 'button', name: 'Go', disabled: false, bbox: { x: 10, y: 10, width: 90, height: 32 } }],
          capturedAt: '2026-12-14T00:00:00.000Z',
          evidenceRefs: [`ev-${ruleId}-0`],
        }
        let turn = 0
        return await runAtomicGameAgentSession({
          profile: {
            profileId: `p-${ruleId}`,
            gameId: 'two_instance_game',
            displayName: 'Two Instance Game',
            entryUrl: 'https://mock.local/two-inst',
            goal: 'Record instance rule.',
            safetyPolicy: { forbiddenTextPatterns: [] },
          },
          driver: {
            capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
            observe: async () => obs,
            executeAction: async () => ({ dispatched: true, actionSummary: 'click Go', afterObservation: obs, evidenceRefs: [`ev-${ruleId}-1`] }),
          },
          modelAdapter: {
            invoke: async (inv) => {
              turn += 1
              if (turn === 1) {
                return {
                  requestId: inv.requestId,
                  adapterId: 'two-inst-m',
                  model: 'mock',
                  output: JSON.stringify({
                    mode: 'tool_call',
                    capability: 'memory.record_rule',
                    input: { ruleId, title: ruleId, summary, lifetime: 'persistent' },
                    rationale: 'Record rule.',
                  }),
                  latencyMs: 1,
                }
              }
              return {
                requestId: inv.requestId,
                adapterId: 'two-inst-m',
                model: 'mock',
                output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Go.' }),
                latencyMs: 1,
              }
            },
          },
          arm: 'airi-tiered-full',
          maxSteps: 1,
          runPolicy: rwPolicy,
          tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 4 } },
        })
      }

      const [instAResult, instBResult] = await Promise.all([
        mkResult('inst_a_rule', 'Instance A verified rule.'),
        mkResult('inst_b_rule', 'Instance B verified rule.'),
      ])
      await Promise.all([
        storeInstanceA.persistSessionForPolicy({
          gameId: 'two_instance_game',
          runPolicy: rwPolicy,
          result: instAResult,
        }),
        storeInstanceB.persistSessionForPolicy({
          gameId: 'two_instance_game',
          runPolicy: rwPolicy,
          result: instBResult,
        }),
      ])
      const loadedMerged = await storeInstanceA.load('two_instance_game')
      expect(loadedMerged?.episodeCount).toBe(2)
      expect(loadedMerged?.rules.inst_a_rule?.summary).toBe('Instance A verified rule.')
      expect(loadedMerged?.rules.inst_b_rule?.summary).toBe('Instance B verified rule.')
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }

    // 4. `R2-22`: `renderRawTurnTrajectoryPrompts` replays `session.checkpoint` -> `ui.screenshot` zoom -> `session.restore`
    // clearing pre-restore zoom images, AND flags mismatched `chosenPayload` as `replayDiverged: true`!
    const rootObs = {
      observationId: 'obs-r-1',
      surfaceHash: 'hash-root-1',
      surfaceMode: 'dom' as const,
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'Branch Hub' }],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Option 1', disabled: false, bbox: { x: 100, y: 100, width: 120, height: 40 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Option 2', disabled: false, bbox: { x: 260, y: 100, width: 120, height: 40 } },
      ],
      screenshotPath: '/shots/root.png',
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }

    const turnStep1Checkpoint: AtomicRawTurnRecord = {
      schemaVersion: 'atomic_raw_turn.v1',
      promptFormatVersion: 'v3.2',
      runPolicy: { knowledge: 'none', checkpoint: 'exploration', crossEpisodeMemory: 'off' },
      sessionId: 'sess-replay-restore',
      gameId: 'branch_sim',
      armId: 'airi-tiered-full',
      stepIndex: 1,
      executedTier: 'tier2_escalated',
      enableThinking: true,
      beforeScreenshotPath: '/shots/root.png',
      observationBefore: rootObs,
      observationAfter: { ...rootObs, observationId: 'obs-dead-1', surfaceHash: 'hash-dead-1' },
      workingMemoryDigest: 'empty',
      recentActions: [],
      toolScratchpad: [],
      registeredMacros: [],
      llmAttempts: [
        {
          attemptIndex: 1,
          phase: 'tool_call',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({
            mode: 'tool_call',
            capability: 'session.checkpoint',
            input: { label: 'cp1' },
            rationale: 'Checkpoint root.',
          }),
          parsedMode: 'tool_call',
          toolCapability: 'session.checkpoint',
          toolInput: { label: 'cp1' },
          toolOutputSummary: 'confirmed: [session.checkpoint:cp1]',
        },
        {
          attemptIndex: 2,
          phase: 'accepted_act',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Try branch 1.',
          }),
          parsedMode: 'act',
        },
      ],
      chosenPayload: {
        kind: 'act',
        action: { op: 'click', ref: 'e1' },
        summary: 'click:e1',
      },
      chosenRationale: 'Try branch 1.',
      chosenThought: '',
      chosenGoalStatus: 'in_progress',
      memoryNotesWritten: [],
      evalBefore: { isTerminal: false },
      evalAfter: { isTerminal: false },
      uiChanged: true,
      dispatched: true,
      receiptClosed: true,
      auditRejectedCount: 0,
      unexpectedEffects: [],
      latencyMs: 8,
    }

    const turnStep2Restore: AtomicRawTurnRecord = {
      schemaVersion: 'atomic_raw_turn.v1',
      promptFormatVersion: 'v3.2',
      runPolicy: { knowledge: 'none', checkpoint: 'exploration', crossEpisodeMemory: 'off' },
      assistedByRestore: true,
      sessionId: 'sess-replay-restore',
      gameId: 'branch_sim',
      armId: 'airi-tiered-full',
      stepIndex: 2,
      executedTier: 'tier2_escalated',
      enableThinking: true,
      beforeScreenshotPath: '/shots/root.png',
      preRestoreBeforeScreenshotPath: '/shots/root.png',
      observationBefore: rootObs,
      observationAfter: { ...rootObs, observationId: 'obs-win-2', surfaceHash: 'hash-branch-2' },
      workingMemoryDigest: 'empty',
      recentActions: [],
      toolScratchpad: [],
      registeredMacros: [],
      zoomScreenshotPaths: ['/shots/pre-restore-zoom.png'],
      llmAttempts: [
        {
          attemptIndex: 1,
          phase: 'tool_call',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({
            mode: 'tool_call',
            capability: 'ui.screenshot',
            input: { region: [0.1, 0.1, 0.5, 0.5] },
            rationale: 'Zoom crop.',
          }),
          parsedMode: 'tool_call',
          toolCapability: 'ui.screenshot',
          toolInput: { region: [0.1, 0.1, 0.5, 0.5] },
          toolOutputSummary: 'confirmed: [ui.screenshot] {"path":"/shots/pre-restore-zoom.png","region":[0.1,0.1,0.5,0.5]}',
        },
        {
          attemptIndex: 2,
          phase: 'tool_call',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({
            mode: 'tool_call',
            capability: 'session.restore',
            input: { slotId: 'cp1' },
            rationale: 'Restore cp1.',
          }),
          parsedMode: 'tool_call',
          toolCapability: 'session.restore',
          toolInput: { slotId: 'cp1' },
          toolOutputSummary: 'confirmed: [session.restore:cp1]',
        },
        {
          attemptIndex: 3,
          phase: 'accepted_act',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e2' },
            goalStatus: 'in_progress',
            rationale: 'Click option 2 after restore.',
          }),
          parsedMode: 'act',
        },
      ],
      chosenPayload: {
        kind: 'act',
        action: { op: 'click', ref: 'e2' },
        summary: 'click:e2',
      },
      chosenRationale: 'Click option 2 after restore.',
      chosenThought: '',
      chosenGoalStatus: 'in_progress',
      memoryNotesWritten: [],
      evalBefore: { isTerminal: false },
      evalAfter: { isTerminal: false },
      uiChanged: true,
      dispatched: true,
      receiptClosed: true,
      auditRejectedCount: 0,
      unexpectedEffects: [],
      latencyMs: 10,
    }

    const rendered = await renderRawTurnTrajectoryPrompts([turnStep1Checkpoint, turnStep2Restore])
    const step2Rendered = rendered.renderedPrompts.filter(p => p.stepIndex === 2)
    expect(step2Rendered).toHaveLength(3)
    // Step 2 Attempt 2 (right before `session.restore`) had the pre-restore zoom crop attached; Attempt 3 (after `session.restore`) cleared it!
    expect(step2Rendered[1]!.imagePaths).toContain('/shots/pre-restore-zoom.png')
    expect(step2Rendered[2]!.imagePaths).not.toContain('/shots/pre-restore-zoom.png')
    expect(step2Rendered[2]!.replayDiverged).toBeUndefined()

    // Now mutate Step 2's `chosenPayload` to diverge from the replayed `click:e2` output -> MUST flag `replayDiverged: true`!
    const divergedRendered = await renderRawTurnTrajectoryPrompts([
      { ...turnStep1Checkpoint, sessionId: 'sess-replay-diverged' },
      {
        ...turnStep2Restore,
        sessionId: 'sess-replay-diverged',
        chosenPayload: {
          kind: 'act',
          action: { op: 'click', ref: 'e1' },
          summary: 'click:e1',
        },
      },
    ])
    const step2Diverged = divergedRendered.renderedPrompts.filter(p => p.stepIndex === 2)
    expect(step2Diverged[2]!.replayDiverged).toBe(true)
  })

  it('enforces M8.2.1 V2-01, V2-02, V2-03, V2-06: rejects unowned non-empty workDir even without cleanWorkDirOnStart, enforces unified OS target lock & cross-workDir WAL ownership, rejects contradictory/traversal WALs, and merges dual nested INI patches', () => {
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m8-2-1-v2-iso-'))
    const sharedLocks = join(rootTmp, 'shared-os-locks')
    try {
      // 1. `V2-01` (P0): Non-empty unowned `workDir` with `cleanWorkDirOnStart: false` MUST throw BEFORE writing `.airi-sandbox-owner.json`!
      const userDataDir = join(rootTmp, 'existing-user-data')
      mkdirSync(userDataDir, { recursive: true })
      const userDoc = join(userDataDir, 'save_notes.txt')
      writeFileSync(userDoc, 'precious-user-notes', 'utf8')

      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: userDataDir,
          cleanWorkDirOnStart: false,
        }, process.cwd(), { sharedLockRootDir: sharedLocks }),
      ).toThrow(/Refusing to clean non-empty unowned directory/)
      expect(existsSync(join(userDataDir, '.airi-sandbox-owner.json'))).toBe(false)

      // Second call with `cleanWorkDirOnStart: true` STILL refuses and keeps `save_notes.txt` untouched!
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: userDataDir,
          cleanWorkDirOnStart: true,
        }, process.cwd(), { sharedLockRootDir: sharedLocks }),
      ).toThrow(/Refusing to clean non-empty unowned directory/)
      expect(readFileSync(userDoc, 'utf8')).toBe('precious-user-notes')

      // Marker missing `schemaVersion: 'airi-sandbox-owner.v1'` is ALSO rejected!
      writeFileSync(
        join(userDataDir, '.airi-sandbox-owner.json'),
        JSON.stringify({ workDir: userDataDir }),
        'utf8',
      )
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: userDataDir,
          cleanWorkDirOnStart: false,
        }, process.cwd(), { sharedLockRootDir: sharedLocks }),
      ).toThrow(/schemaVersion or ownership mismatch/)

      // 2. `V2-02` (P0) + `V2-06`: Same-process concurrent isolation across DIFFERENT `dirname(workDir)`s + merged nested INI dual patches + WAL ownership loss detection!
      const savesTarget = join(rootTmp, 'SharedExternalSaves')
      mkdirSync(savesTarget, { recursive: true })
      const nestedIni = join(savesTarget, 'Config.ini')
      const origNestedIni = '[Paths]\r\nSaveFolder=DefaultUser\r\n[Video]\r\nFullScreen=1\r\n'
      writeFileSync(nestedIni, origNestedIni, 'utf8')
      const origNestedIniSha = sha256File(nestedIni)

      const sandboxParentA = join(rootTmp, 'parent-a')
      const sandboxParentB = join(rootTmp, 'parent-b')
      mkdirSync(sandboxParentA, { recursive: true })
      mkdirSync(sandboxParentB, { recursive: true })

      const txA = prepareDesktopLaunchIsolation({
        workDir: join(sandboxParentA, 'sandbox-a'),
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: savesTarget,
          filePatches: [
            {
              relativePath: 'Config.ini',
              textReplacements: [
                { pattern: 'SaveFolder=DefaultUser', replacement: 'SaveFolder=IsolatedSandbox' },
              ],
            },
          ],
        },
        externalIniGuard: {
          iniPath: nestedIni,
          patchInPlace: true,
          patches: [
            { section: 'Video', settings: { FullScreen: '0' } },
          ],
        },
      }, process.cwd(), { sharedLockRootDir: sharedLocks })

      // `V2-06`: BOTH `filePatches` (`SaveFolder=IsolatedSandbox`) AND `externalIniGuard.patches` (`FullScreen=0`) are merged on disk!
      const mergedDiskIni = readFileSync(nestedIni, 'utf8')
      expect(mergedDiskIni).toContain('SaveFolder=IsolatedSandbox')
      expect(mergedDiskIni).toContain('FullScreen=0')

      // `V2-02` (P0): Concurrent second `prepareDesktopLaunchIsolation` in the SAME Node process (even from `parent-b/sandbox-b`!) is BLOCKED!
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: join(sandboxParentB, 'sandbox-b'),
          cleanWorkDirOnStart: true,
          externalDirBackupGuard: { dirPath: savesTarget },
        }, process.cwd(), { sharedLockRootDir: sharedLocks }),
      ).toThrow(/already locked/)

      // `V2-02` WAL ownership check: if `wal-manifest.json` is tampered with a different `transactionId` (or deleted), `bindManagedProcessId` & `rollbackAndVerify` throw `WAL ownership lost`!
      const walRootA = join(sandboxParentA, '.airi-isolation-wal')
      const slotA = readdirSync(walRootA).find(s => s.startsWith('dir-'))!
      const manifestPathA = join(walRootA, slotA, 'wal-manifest.json')
      const legitimateManifestA = readFileSync(manifestPathA, 'utf8')
      const tamperedTxManifest = JSON.parse(legitimateManifestA) as Record<string, unknown>
      tamperedTxManifest.transactionId = 'tx-stolen-by-other'
      writeFileSync(manifestPathA, JSON.stringify(tamperedTxManifest, null, 2), 'utf8')
      expect(() => txA.bindManagedProcessId(99_999_991)).toThrow(/WAL ownership lost/)
      expect(() => txA.rollbackAndVerify()).toThrow(/WAL ownership lost/)

      // Restore legitimate manifest and roll back `txA` -> `Config.ini` returns byte-for-byte to `origNestedIniSha` and releases target lock!
      writeFileSync(manifestPathA, legitimateManifestA, 'utf8')
      const receiptA = txA.rollbackAndVerify()
      expect(receiptA.dirRestoredExact).toBe(true)
      expect(sha256File(nestedIni)).toBe(origNestedIniSha)

      // `V2-02` Cross-`dirname(workDir)` crash recovery: `parent-a/sandbox-a` crashes after mutating `savesTarget`, then `parent-b/sandbox-b` heals it!
      let releaseParentACrash = () => {}
      prepareDesktopLaunchIsolation({
        workDir: join(sandboxParentA, 'sandbox-a'),
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: { dirPath: savesTarget },
        externalIniGuard: {
          iniPath: nestedIni,
          patchInPlace: true,
          patches: [{ section: 'Video', settings: { FullScreen: '0' } }],
        },
      }, process.cwd(), {
        sharedLockRootDir: sharedLocks,
        simulatedOwnerPid: 99_999_990,
        onTargetLocksAcquired: (fn) => {
          releaseParentACrash = fn
        },
      })
      expect(sha256File(nestedIni)).not.toBe(origNestedIniSha)
      releaseParentACrash()

      const txFromParentB = prepareDesktopLaunchIsolation({
        workDir: join(sandboxParentB, 'sandbox-b'),
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: { dirPath: savesTarget },
      }, process.cwd(), { sharedLockRootDir: sharedLocks })
      expect(txFromParentB.walRecoveredOnStart).toBe(true)
      expect(sha256File(nestedIni)).toBe(origNestedIniSha)
      txFromParentB.rollbackAndVerify()

      // 3. `V2-03` (P0): Contradictory INI WAL, Contradictory Dir WAL, and traversal `transactionId` MUST all fail closed!
      const v203Saves = join(rootTmp, 'v203-saves')
      const v203Ini = join(rootTmp, 'v203-standalone.ini')
      mkdirSync(v203Saves, { recursive: true })
      writeFileSync(join(v203Saves, 'slot.sav'), 'keep-slot', 'utf8')
      writeFileSync(v203Ini, '[Core]\r\nSafe=1\r\n', 'utf8')
      const v203Work = join(rootTmp, 'v203-sandbox')
      const v203WalRoot = join(rootTmp, '.airi-isolation-wal')

      let releaseV203 = () => {}
      prepareDesktopLaunchIsolation({
        workDir: v203Work,
        walDir: v203WalRoot,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: { dirPath: v203Saves },
        externalIniGuard: {
          iniPath: v203Ini,
          patchInPlace: true,
          patches: [{ section: 'Core', settings: { Safe: '0' } }],
        },
      }, process.cwd(), {
        sharedLockRootDir: sharedLocks,
        simulatedOwnerPid: 99_999_989,
        onTargetLocksAcquired: (fn) => {
          releaseV203 = fn
        },
      })
      releaseV203()

      const v203IniSlot = readdirSync(v203WalRoot).find(s => s.startsWith('ini-'))!
      const v203DirSlot = readdirSync(v203WalRoot).find(s => s.startsWith('dir-'))!
      const v203IniManifestPath = join(v203WalRoot, v203IniSlot, 'wal-manifest.json')
      const v203DirManifestPath = join(v203WalRoot, v203DirSlot, 'wal-manifest.json')
      const origDirManifestText = readFileSync(v203DirManifestPath, 'utf8')

      // (a) Contradictory Dir WAL: `existedBefore: false` + non-empty `files`
      const badDirObj = JSON.parse(origDirManifestText) as Record<string, unknown>
      badDirObj.existedBefore = false
      writeFileSync(v203DirManifestPath, JSON.stringify(badDirObj, null, 2), 'utf8')
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: v203Work,
          walDir: v203WalRoot,
          cleanWorkDirOnStart: true,
          externalDirBackupGuard: { dirPath: v203Saves },
        }, process.cwd(), { sharedLockRootDir: sharedLocks }),
      ).toThrow(/Contradictory directory WAL/)

      // (b) Traversal `transactionId`: `"../../escape"`
      const badTxObj = JSON.parse(origDirManifestText) as Record<string, unknown>
      badTxObj.transactionId = '../../escape'
      writeFileSync(v203DirManifestPath, JSON.stringify(badTxObj, null, 2), 'utf8')
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: v203Work,
          walDir: v203WalRoot,
          cleanWorkDirOnStart: true,
          externalDirBackupGuard: { dirPath: v203Saves },
        }, process.cwd(), { sharedLockRootDir: sharedLocks }),
      ).toThrow(/Invalid directory WAL manifest schema/)

      // Restore clean Dir manifest so Step 0 reaches INI WAL, then test (c) Contradictory INI WAL: `existedBefore: false` + `originalSha256` present
      writeFileSync(v203DirManifestPath, origDirManifestText, 'utf8')
      const badIniObj = JSON.parse(readFileSync(v203IniManifestPath, 'utf8')) as Record<string, unknown>
      badIniObj.existedBefore = false
      writeFileSync(v203IniManifestPath, JSON.stringify(badIniObj, null, 2), 'utf8')
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: v203Work,
          walDir: v203WalRoot,
          cleanWorkDirOnStart: true,
          externalIniGuard: {
            iniPath: v203Ini,
            patchInPlace: true,
            patches: [{ section: 'Core', settings: { Safe: '0' } }],
          },
        }, process.cwd(), { sharedLockRootDir: sharedLocks }),
      ).toThrow(/Contradictory INI WAL/)
      // `v203Ini` MUST NOT have been deleted!
      expect(existsSync(v203Ini)).toBe(true)
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }
  })

  it('enforces M8.2.1 V2-04, V2-05, V2-07..09 & R2-08: blocks >140-char forbidden coordinate hits & unverified hit-tests, preserves dom_pointer clicks while blocking aria-masked payment text, verifies post-restore storage, separates pre-restore primary screenshots, and prevents non-scrollable modal wheel bleed', async () => {
    const longPrefix = 'A'.repeat(155)
    const fullLongForbiddenLabel = `${longPrefix} 危险特惠礼包立即购买`
    expect(fullLongForbiddenLabel.indexOf('危险特惠礼包')).toBeGreaterThan(140)

    let simulateHitTestFailure = false
    let simulatePostRestoreRedirect = false
    let ariaMaskedButtonText = 'Continue'
    const mouseClicks: Array<[number, number]> = []
    const wheelEvents: Array<[number, number]> = []
    let domPointerClicks = 0
    let ariaButtonClicks = 0
    const storedLocal = new Map<string, string>([['saveSlot', 'branch-root']])

    const visibleElements: AtomicUiElement[] = [
      {
        ref: 'e_ptr',
        source: 'dom_pointer',
        role: 'button',
        tag: 'div',
        name: '自定义指针面板按钮',
        disabled: false,
        bbox: { x: 80, y: 100, width: 160, height: 42 },
      },
      {
        ref: 'e_aria',
        source: 'dom',
        role: 'button',
        tag: 'button',
        name: 'Continue',
        disabled: false,
        bbox: { x: 280, y: 100, width: 150, height: 42 },
      },
    ]
    const policyElements: AtomicUiElement[] = [
      ...visibleElements,
      {
        ref: 'policy-hidden-1',
        source: 'dom',
        role: 'button',
        tag: 'button',
        // Full un-truncated >140-char name retained in driver-private `policyElements` (`V2-04`)!
        name: fullLongForbiddenLabel,
        disabled: false,
        bbox: { x: 500, y: 240, width: 180, height: 48 },
      },
    ]

    const makeLoc = (refId: string): WebLocator => {
      const loc: WebLocator = {
        first: () => loc,
        count: async () => 1,
        isVisible: async () => true,
        isEnabled: async () => true,
        click: async () => {
          if (refId === 'e_ptr')
            domPointerClicks += 1
          if (refId === 'e_aria')
            ariaButtonClicks += 1
        },
        dblclick: async () => undefined,
        hover: async () => undefined,
        fill: async () => undefined,
        selectOption: async () => [],
        textContent: async () => (refId === 'e_ptr' ? '自定义指针面板按钮' : ariaMaskedButtonText),
        getAttribute: async (attr: string) => {
          if (refId === 'e_aria' && attr === 'aria-label')
            return 'Continue'
          return null
        },
        evaluate: async () => null as never,
      }
      return loc
    }

    const mockPage: WebPage = {
      url: () => (simulatePostRestoreRedirect ? 'http://localhost:5173/login' : 'http://localhost:5173/stage'),
      goto: async () => undefined,
      waitForTimeout: async () => undefined,
      locator: (sel: string) => {
        const m = sel.match(/data-airi-ref="([^"]+)"/)
        return makeLoc(m?.[1] ?? 'e_ptr')
      },
      keyboard: { press: async () => undefined, type: async () => undefined },
      mouse: {
        move: async () => undefined,
        click: async (x, y) => { mouseClicks.push([x, y]) },
        dblclick: async () => undefined,
        down: async () => undefined,
        up: async () => undefined,
        wheel: async (dx, dy) => { wheelEvents.push([dx, dy]) },
      },
      screenshot: async () => Buffer.from('fake-png'),
      evaluate: async (fn, arg) => {
        if (Array.isArray(arg)) {
          return {
            url: 'http://localhost:5173/stage',
            title: `Stage-${domPointerClicks}`,
            hasCanvas: false,
            hasActiveDialog: true,
            visibleTextBlocks: [{ region: 'dialog', text: `Confirmation Modal ${domPointerClicks}` }],
            elements: visibleElements,
            policyElements,
          } as never
        }
        if (arg && typeof arg === 'object' && 'px' in (arg as Record<string, unknown>)) {
          if (simulateHitTestFailure)
            throw new Error('Execution context destroyed')
          const { px, py } = arg as { px: number, py: number }
          if (px === 820 && py === 400) {
            return {
              __livePointHit: true as const,
              empty: false as const,
              role: 'button',
              tag: 'button',
              name: fullLongForbiddenLabel,
              textContent: fullLongForbiddenLabel,
              ariaLabel: '',
              titleText: '',
              disabled: false,
              inDialog: true,
              bbox: { x: 780, y: 380, width: 160, height: 44 },
            } as never
          }
          return { __livePointHit: true as const, empty: true as const } as never
        }
        if (arg && typeof arg === 'object' && '__verifyLiveRef' in (arg as Record<string, unknown>)) {
          const refId = (arg as { refId: string }).refId
          if (refId === 'e_ptr') {
            return {
              __liveElementIdentity: true as const,
              explicitRole: null,
              role: 'div',
              tag: 'div',
              name: '自定义指针面板按钮',
              ariaLabel: '',
              textContent: '自定义指针面板按钮',
              titleText: '',
              disabled: false,
              inDialog: true,
              bbox: { x: 80, y: 100, width: 160, height: 42 },
            } as never
          }
          return {
            __liveElementIdentity: true as const,
            explicitRole: null,
            role: 'button',
            tag: 'button',
            name: 'Continue', // `aria-label="Continue"` took priority in `name`!
            ariaLabel: 'Continue',
            textContent: ariaMaskedButtonText, // SPA mutated visible textContent to `"Buy Now $9.99"`!
            titleText: '',
            disabled: false,
            inDialog: true,
            bbox: { x: 280, y: 100, width: 150, height: 42 },
          } as never
        }
        if (arg && typeof arg === 'object' && 'dy' in (arg as Record<string, unknown>)) {
          // Delegate directly to production `executeModalAwareDomScrollInBrowser` outcome on a non-scrollable modal (`R2-08`)
          return {
            status: 'boundary',
            handledInDom: true,
            moved: false,
            reason: 'modal_has_no_scrollable_container',
          } as never
        }
        if (arg && typeof arg === 'object' && '__postRestoreVerify' in (arg as Record<string, unknown>)) {
          if (simulatePostRestoreRedirect)
            return false as never
          const s = (arg as { snap: { localStorageEntries: Array<[string, string]> } }).snap
          return s.localStorageEntries.every(([k, v]) => storedLocal.get(k) === v) as never
        }
        if (arg && typeof arg === 'object' && 'localStorageEntries' in (arg as Record<string, unknown>)) {
          const s = arg as { localStorageEntries: Array<[string, string]> }
          storedLocal.clear()
          for (const [k, v] of s.localStorageEntries)
            storedLocal.set(k, v)
          return { ok: true, restoredInPlaceByHook: false } as never
        }
        const fnSrc = String(fn)
        if (fnSrc.includes('location.href') && !fnSrc.includes('localStorageEntries')) {
          return 'http://localhost:5173/stage' as never
        }
        if (fnSrc.includes('localStorageEntries')) {
          return {
            origin: 'http://localhost:5173',
            url: 'http://localhost:5173/stage',
            localStorageAvailable: true,
            sessionStorageAvailable: false,
            localStorageEntries: Array.from(storedLocal.entries()),
            sessionStorageEntries: [],
            hasAppSaveHook: false,
          } as never
        }
        return false as never
      },
    }

    const driver = await createPlaywrightAtomicSurfaceDriver({
      page: mockPage,
      profile: {
        profileId: 'v204-sim',
        gameId: 'v204_sim',
        displayName: 'V2-04/05 Sim',
        entryUrl: 'http://localhost:5173/stage',
        goal: 'Test safety.',
        safetyPolicy: { forbiddenTextPatterns: ['危险特惠礼包'] },
      },
      consequenceLexicon: DEFAULT_COMMON_UI_LEXICON,
      consequencePolicy: { ...DEFAULT_CONSEQUENCE_COMMIT_POLICY, allowRealMoney: false },
    })

    // 1. `V2-04` (a): >140-char trailing forbidden keyword blocked on both pre-snapshot `policyElements` (`540, 260`) and live `elementFromPoint` (`820, 400`)!
    const longPreBlock = await driver.executeAction({ action: { op: 'click', x: 540, y: 260 }, settleMs: 0 })
    expect(longPreBlock.dispatched).toBe(false)
    expect(longPreBlock.blockedByPolicy).toBe('危险特惠礼包')
    const longLiveBlock = await driver.executeAction({ action: { op: 'click', x: 820, y: 400 }, settleMs: 0 })
    expect(longLiveBlock.dispatched).toBe(false)
    expect(longLiveBlock.blockedByPolicy).toBe('危险特惠礼包')
    expect(mouseClicks).toHaveLength(0)

    // 2. `V2-04` (b): Live coordinate evaluation failure fails CLOSED (`blocked:unverified_coordinate`)!
    simulateHitTestFailure = true
    const unverifiedCoord = await driver.executeAction({ action: { op: 'click', x: 15, y: 15 }, settleMs: 0 })
    expect(unverifiedCoord.dispatched).toBe(false)
    expect(unverifiedCoord.actionSummary).toBe('blocked:unverified_coordinate')
    expect(unverifiedCoord.unexpectedEffects).toContain('coordinate_hit_unverified')
    expect(mouseClicks).toHaveLength(0)
    simulateHitTestFailure = false

    // 3. `V2-05` (a): `dom_pointer` (`<div style="cursor:pointer">`) clicks normally without false `button -> div` role-mutation failure!
    const domPtrRes = await driver.executeAction({ action: { op: 'click', ref: 'e_ptr' }, settleMs: 0 })
    expect(domPtrRes.dispatched).toBe(true)
    expect(domPointerClicks).toBe(1)

    // 4. `V2-05` (b): `<button aria-label="Continue">Buy Now $9.99</button>` is BLOCKED by multi-source consequence verification!
    ariaMaskedButtonText = 'Buy Now $9.99'
    const ariaMaskedRes = await driver.executeAction({ action: { op: 'click', ref: 'e_aria' }, settleMs: 0 })
    expect(ariaMaskedRes.dispatched).toBe(false)
    expect(ariaMaskedRes.unexpectedEffects).toContain('consequence_blocked:real_money')
    expect(ariaButtonClicks).toBe(0)

    // 5. `R2-08`: Non-scrollable active DOM modal returns `scroll_at_boundary` without firing background `mouse.wheel`, AND verify `executeModalAwareDomScrollInBrowser` directly!
    const nonScrollModalRes = await driver.executeAction({ action: { op: 'scroll', deltaX: 0, deltaY: 300 }, settleMs: 0 })
    expect(nonScrollModalRes.dispatched).toBe(false)
    expect(nonScrollModalRes.unexpectedEffects).toContain('scroll_at_boundary')
    expect(wheelEvents).toHaveLength(0)

    // Also run `executeModalAwareDomScrollInBrowser` directly against a minimal non-scrollable DOM dialog (no CSS scrollables, no `<canvas>`):
    const g = globalThis as Record<string, unknown>
    const prevDoc = g.document
    const prevWin = g.window
    const prevEl = g.Element
    const prevHtmlEl = g.HTMLElement
    try {
      class PlainDialogStub {
        tagName = 'DIALOG'
        id = 'plain-modal'
        parentElement = null
        children: PlainDialogStub[] = []
        style = { display: 'block', visibility: 'visible', opacity: '1', overflowX: 'visible', overflowY: 'visible', zIndex: '10' }
        scrollHeight = 200
        clientHeight = 200
        scrollWidth = 400
        clientWidth = 400
        scrollTop = 0
        scrollLeft = 0
        getAttribute(k: string) { return k === 'open' ? '' : null }
        getBoundingClientRect() { return { left: 200, top: 150, width: 400, height: 200, x: 200, y: 150, right: 600, bottom: 350 } }
        contains(n: unknown) { return n === this }
        closest() { return null }
        querySelectorAll() { return [] }
        querySelector() { return null }
      }
      const plainDialog = new PlainDialogStub()
      g.Element = PlainDialogStub
      g.HTMLElement = PlainDialogStub
      g.window = { getComputedStyle: () => plainDialog.style }
      g.document = {
        documentElement: plainDialog,
        body: plainDialog,
        scrollingElement: plainDialog,
        activeElement: plainDialog,
        querySelectorAll: (sel: string) => (sel.includes('dialog') ? [plainDialog] : []),
        querySelector: () => null,
        elementFromPoint: () => plainDialog,
      }
      const directModalScroll = executeModalAwareDomScrollInBrowser({
        dx: 0,
        dy: 240,
        dialogSelector: 'dialog, [role="dialog"]',
      })
      expect(directModalScroll.status).toBe('boundary')
      expect(directModalScroll.handledInDom).toBe(true)
      expect(directModalScroll.moved).toBe(false)
    }
    finally {
      g.document = prevDoc
      g.window = prevWin
      g.Element = prevEl
      g.HTMLElement = prevHtmlEl
    }

    // 6. `V2-07`: `restore()` fails closed when post-reload verification detects login redirect or storage overwrite!
    const cp = await driver.checkpoint!('before_redirect')
    simulatePostRestoreRedirect = true
    await expect(driver.restore!(cp.slotId)).rejects.toThrow(/Checkpoint post-restore verification failed/)

    // 7. `V2-08`: Pre-restore attempts bind `/shots/dead-branch-A.png` while post-restore attempt binds `/shots/restored-root-B.png`!
    const baseRootObs = {
      observationId: 'obs-b-1',
      surfaceHash: 'hash-root-b',
      surfaceMode: 'dom' as const,
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'Root B' }],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Dead End', disabled: false, bbox: { x: 100, y: 100, width: 120, height: 40 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Safe Path', disabled: false, bbox: { x: 260, y: 100, width: 120, height: 40 } },
      ],
      screenshotPath: '/shots/restored-root-B.png',
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    const deadBranchObs = {
      ...baseRootObs,
      observationId: 'obs-dead-a',
      surfaceHash: 'hash-dead-a',
      screenshotPath: '/shots/dead-branch-A.png',
    }
    const step1Turn: AtomicRawTurnRecord = {
      schemaVersion: 'atomic_raw_turn.v1',
      promptFormatVersion: 'v3.2',
      runPolicy: { knowledge: 'none', checkpoint: 'exploration', crossEpisodeMemory: 'off' },
      sessionId: 'sess-v208',
      gameId: 'v208_sim',
      armId: 'airi-tiered-full',
      stepIndex: 1,
      executedTier: 'tier2_escalated',
      enableThinking: true,
      beforeScreenshotPath: '/shots/restored-root-B.png',
      afterScreenshotPath: '/shots/dead-branch-A.png',
      observationBefore: baseRootObs,
      observationAfter: deadBranchObs,
      workingMemoryDigest: 'empty',
      recentActions: [],
      toolScratchpad: [],
      registeredMacros: [],
      llmAttempts: [
        {
          attemptIndex: 1,
          phase: 'tool_call',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'root' }, rationale: 'Save.' }),
          parsedMode: 'tool_call',
          toolCapability: 'session.checkpoint',
          toolInput: { label: 'root' },
          toolOutputSummary: 'confirmed: [session.checkpoint] confirmed: session.checkpoint:cp-1-root(root)',
        },
        {
          attemptIndex: 2,
          phase: 'accepted_act',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Try e1.' }),
          parsedMode: 'act',
        },
      ],
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click:e1' },
      chosenRationale: 'Try e1.',
      chosenThought: '',
      chosenGoalStatus: 'in_progress',
      memoryNotesWritten: [],
      evalBefore: { isTerminal: false },
      evalAfter: { isTerminal: false },
      uiChanged: true,
      dispatched: true,
      receiptClosed: true,
      auditRejectedCount: 0,
      unexpectedEffects: [],
      latencyMs: 5,
    }
    const step2Turn: AtomicRawTurnRecord = {
      ...step1Turn,
      stepIndex: 2,
      assistedByRestore: true,
      beforeScreenshotPath: '/shots/restored-root-B.png',
      preRestoreBeforeScreenshotPath: '/shots/dead-branch-A.png',
      afterScreenshotPath: '/shots/win-C.png',
      observationBefore: baseRootObs,
      observationAfter: { ...baseRootObs, observationId: 'obs-win-c', surfaceHash: 'hash-win-c', screenshotPath: '/shots/win-C.png' },
      zoomScreenshotPaths: ['/shots/zoom-on-A.png'],
      llmAttempts: [
        {
          attemptIndex: 1,
          phase: 'tool_call',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'tool_call', capability: 'ui.screenshot', input: { region: [0.2, 0.2, 0.6, 0.6] }, rationale: 'Zoom A.' }),
          parsedMode: 'tool_call',
          toolCapability: 'ui.screenshot',
          toolInput: { region: [0.2, 0.2, 0.6, 0.6] },
          toolOutputSummary: 'confirmed: [ui.screenshot] {"status":"confirmed","path":"/shots/zoom-on-A.png","region":[0.2,0.2,0.6,0.6]}',
        },
        {
          attemptIndex: 2,
          phase: 'tool_call',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'cp-1-root' }, rationale: 'Restore root.' }),
          parsedMode: 'tool_call',
          toolCapability: 'session.restore',
          toolInput: { slotId: 'cp-1-root' },
          toolOutputSummary: 'confirmed: [session.restore] confirmed: session.restore:cp-1-root',
        },
        {
          attemptIndex: 3,
          phase: 'accepted_act',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'Pick e2.' }),
          parsedMode: 'act',
        },
      ],
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e2' }, summary: 'click:e2' },
    }
    const v208Out = await renderRawTurnTrajectoryPrompts([step1Turn, step2Turn])
    const s2Prompts = v208Out.renderedPrompts.filter(p => p.stepIndex === 2)
    expect(s2Prompts).toHaveLength(3)
    // Attempts 1 & 2 (before/during restore) bind `/shots/dead-branch-A.png`; Attempt 3 (after restore) binds `/shots/restored-root-B.png`!
    expect(s2Prompts[0]!.beforeScreenshotPath).toBe('/shots/dead-branch-A.png')
    expect(s2Prompts[0]!.imagePaths).toEqual(['/shots/dead-branch-A.png'])
    expect(s2Prompts[1]!.beforeScreenshotPath).toBe('/shots/dead-branch-A.png')
    expect(s2Prompts[1]!.imagePaths).toEqual(['/shots/dead-branch-A.png', '/shots/zoom-on-A.png'])
    expect(s2Prompts[2]!.beforeScreenshotPath).toBe('/shots/restored-root-B.png')
    expect(s2Prompts[2]!.imagePaths).toEqual(['/shots/restored-root-B.png'])
    expect(s2Prompts[2]!.replayDiverged).toBeUndefined()

    // 8. `V2-09`: Contended `.lock` held by another token NEVER gets deleted by a competing writer (`Memory lease unavailable`)!
    const lockTmp = mkdtempSync(join(tmpdir(), 'airi-m8-2-1-v209-'))
    try {
      const store = createPersistentGameMemoryStore({ storeDir: lockTmp, lockTimeoutMs: 90 })
      const memPath = store.resolveFilePath('contended_game')
      const foreignLockPath = `${memPath}.lock`
      mkdirSync(dirname(foreignLockPath), { recursive: true })
      const foreignLockContent = JSON.stringify({
        pid: 99_999_988, // Dead PID! Before `V2-09`, competing processes raced to `rm(lockPath)` and deleted live peer locks!
        token: 'foreign-protected-token',
        acquiredAtMs: 1,
      })
      writeFileSync(foreignLockPath, foreignLockContent, 'utf8')

      await expect(
        store.save(createEmptyPersistentGameMemory('contended_game')),
      ).rejects.toThrow(/Memory lease unavailable/)
      // Foreign `.lock` was NOT deleted!
      expect(existsSync(foreignLockPath)).toBe(true)
      expect(readFileSync(foreignLockPath, 'utf8')).toBe(foreignLockContent)
    }
    finally {
      rmSync(lockTmp, { recursive: true, force: true })
    }
  })

  it('enforces M8.2.2 F2 closure (V2-02..08 & R2-08): blocks overlapping dir vs nested-INI locks in both directions, rejects dual ACTIVE WAL baseline mismatch, folds multi-rule filePatches, fails closed on unverified live ref & button input[value] payment, verifies hook restore URL/storage, flags unverified pre-restore shots, and blocks static-canvas modal wheel bleed', async () => {
    // 1. `V2-02` (P0) + `V2-03` (P1) + `V2-06` (P1):
    const isoRoot = mkdtempSync(join(tmpdir(), 'airi-m8-2-2-f2-iso-'))
    const sharedLocks = join(isoRoot, 'shared-locks')
    try {
      const dirD = join(isoRoot, 'SavesDirD')
      mkdirSync(dirD, { recursive: true })
      const nestedIni = join(dirD, 'Config.ini')
      const pristineIni = '[Paths]\r\nSaveFolder=Default\r\nAudioMute=0\r\n[Video]\r\nFullScreen=1\r\n'
      writeFileSync(nestedIni, pristineIni, 'utf8')
      const pristineIniSha = sha256File(nestedIni)

      // (a) Transaction A locks ONLY directory `D` with TWO chained `filePatches` rules targeting the SAME `Config.ini` (`V2-06`)
      const txDirOnly = prepareDesktopLaunchIsolation({
        workDir: join(isoRoot, 'tx-dir-only', 'sandbox'),
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: {
          dirPath: dirD,
          filePatches: [
            {
              relativePath: 'Config.ini',
              textReplacements: [{ pattern: 'SaveFolder=Default', replacement: 'SaveFolder=Isolated' }],
            },
            {
              relativePath: 'Config.ini',
              textReplacements: [{ pattern: 'AudioMute=0', replacement: 'AudioMute=1' }],
            },
          ],
        },
      }, process.cwd(), { sharedLockRootDir: sharedLocks })

      // Both `filePatches` rules chained sequentially onto `Config.ini`!
      const foldedText = readFileSync(nestedIni, 'utf8')
      expect(foldedText).toContain('SaveFolder=Isolated')
      expect(foldedText).toContain('AudioMute=1')

      // Transaction B attempts standalone `externalIniGuard` on `D/Config.ini` while A holds `D` -> BLOCKED (`V2-02` P0)!
      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: join(isoRoot, 'tx-ini-only', 'sandbox'),
          cleanWorkDirOnStart: true,
          externalIniGuard: {
            iniPath: nestedIni,
            patchInPlace: true,
            patches: [{ section: 'Video', settings: { FullScreen: '0' } }],
          },
        }, process.cwd(), { sharedLockRootDir: sharedLocks }),
      ).toThrow(/overlapping active isolation target|already locked/)

      const dirReceipt = txDirOnly.rollbackAndVerify()
      expect(dirReceipt.dirRestoredExact).toBe(true)
      expect(sha256File(nestedIni)).toBe(pristineIniSha)

      // (b) Reverse order: Transaction B locks standalone `D/Config.ini` FIRST -> Transaction A requesting directory `D` is ALSO BLOCKED!
      const txIniFirst = prepareDesktopLaunchIsolation({
        workDir: join(isoRoot, 'tx-ini-first', 'sandbox'),
        cleanWorkDirOnStart: true,
        externalIniGuard: {
          iniPath: nestedIni,
          patchInPlace: true,
          patches: [{ section: 'Video', settings: { FullScreen: '0' } }],
        },
      }, process.cwd(), { sharedLockRootDir: sharedLocks })

      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: join(isoRoot, 'tx-dir-second', 'sandbox'),
          cleanWorkDirOnStart: true,
          externalDirBackupGuard: { dirPath: dirD },
        }, process.cwd(), { sharedLockRootDir: sharedLocks }),
      ).toThrow(/overlapping active isolation target|already locked/)
      txIniFirst.rollbackAndVerify()
      expect(sha256File(nestedIni)).toBe(pristineIniSha)

      // (c) `V2-03`: Dual ACTIVE WALs (directory WAL + legacy nested INI WAL) both claiming `existedBefore: true`
      // with conflicting `originalSha256` MUST fail closed BEFORE overwriting disk!
      const dualWalDir = join(isoRoot, 'dual-wal-root')
      let releaseDual = () => {}
      prepareDesktopLaunchIsolation({
        workDir: join(isoRoot, 'dual-sandbox'),
        walDir: dualWalDir,
        cleanWorkDirOnStart: true,
        externalDirBackupGuard: { dirPath: dirD },
        externalIniGuard: {
          iniPath: nestedIni,
          patchInPlace: true,
          patches: [{ section: 'Video', settings: { FullScreen: '0' } }],
        },
      }, process.cwd(), {
        sharedLockRootDir: sharedLocks,
        simulatedOwnerPid: 99_999_970,
        onTargetLocksAcquired: (fn) => { releaseDual = fn },
      })
      releaseDual()

      // Forge a second conflicting `ACTIVE` `ini-*` slot in `dualWalDir` with a bogus 64-hex `originalSha256`
      const dirSlotName = readdirSync(dualWalDir).find(s => s.startsWith('dir-'))!
      const parsedDirManifest = JSON.parse(readFileSync(join(dualWalDir, dirSlotName, 'wal-manifest.json'), 'utf8')) as {
        transactionId: string
      }
      // Compute the exact `ini-<sha16>` slot dir name by launching a throwaway standalone INI WAL calculation?
      // Even simpler: compute `sha256(normalize(nestedIni)).slice(0, 16)`:
      const normNestedIni = process.platform === 'win32' ? nestedIni.toLowerCase() : nestedIni
      const iniSlotKey = createHash('sha256').update(Buffer.from(normNestedIni, 'utf8')).digest('hex').slice(0, 16)
      const conflictingIniSlot = join(dualWalDir, `ini-${iniSlotKey}`)
      mkdirSync(conflictingIniSlot, { recursive: true })
      writeFileSync(join(conflictingIniSlot, 'wal-manifest.json'), JSON.stringify({
        kind: 'ini',
        status: 'ACTIVE',
        transactionId: parsedDirManifest.transactionId,
        ownerPid: 99_999_970,
        targetPath: nestedIni,
        existedBefore: true,
        originalSha256: 'f'.repeat(64), // Conflicts with directory WAL's `Config.ini` SHA-256!
        createdAt: '2026-12-13T00:00:00.000Z',
      }, null, 2), 'utf8')

      expect(() =>
        prepareDesktopLaunchIsolation({
          workDir: join(isoRoot, 'dual-sandbox'),
          walDir: dualWalDir,
          cleanWorkDirOnStart: true,
          externalDirBackupGuard: { dirPath: dirD },
          externalIniGuard: {
            iniPath: nestedIni,
            patchInPlace: true,
            patches: [{ section: 'Video', settings: { FullScreen: '0' } }],
          },
        }, process.cwd(), { sharedLockRootDir: sharedLocks }),
      ).toThrow(/Conflicting dual ACTIVE WAL/)
    }
    finally {
      rmSync(isoRoot, { recursive: true, force: true })
    }

    // 2. `V2-04`, `V2-05`, `V2-07`, `R2-08`:
    let failLiveRefEval = false
    let hookRedirected = false
    let submitClicks = 0
    const wheelCalls: Array<[number, number]> = []
    const storedLocal = new Map<string, string>([['slot', 'alpha']])

    const submitInputEl: AtomicUiElement = {
      ref: 'e_submit_input',
      source: 'dom',
      role: 'button',
      tag: 'input',
      name: 'Continue', // `aria-label="Continue"`
      value: 'Proceed', // Safe at snapshot time, then SPA mutates `input.value` in-place to `"Buy Now $9.99"`!
      disabled: false,
      bbox: { x: 200, y: 160, width: 160, height: 42 },
    }
    const locStub: WebLocator = {
      first: () => locStub,
      count: async () => 1,
      isVisible: async () => true,
      isEnabled: async () => true,
      click: async () => { submitClicks += 1 },
      dblclick: async () => undefined,
      hover: async () => undefined,
      fill: async () => undefined,
      selectOption: async () => [],
      textContent: async () => '',
      getAttribute: async (attr: string) => (attr === 'aria-label' ? 'Continue' : null),
      evaluate: async () => null as never,
    }
    const f2Page: WebPage = {
      url: () => 'http://localhost:5173/checkout',
      goto: async () => undefined,
      waitForTimeout: async () => undefined,
      locator: () => locStub,
      keyboard: { press: async () => undefined, type: async () => undefined },
      mouse: {
        move: async () => undefined,
        click: async () => { submitClicks += 1 },
        dblclick: async () => undefined,
        down: async () => undefined,
        up: async () => undefined,
        wheel: async (dx, dy) => { wheelCalls.push([dx, dy]) },
      },
      screenshot: async () => Buffer.from('fake-png'),
      evaluate: async (fn, arg) => {
        if (Array.isArray(arg)) {
          return {
            url: 'http://localhost:5173/checkout',
            title: 'Checkout',
            hasCanvas: true,
            hasActiveDialog: true,
            visibleTextBlocks: [{ region: 'dialog', text: 'Order Summary' }],
            elements: [{ ...submitInputEl, description: undefined }],
            policyElements: [submitInputEl],
          } as never
        }
        if (arg && typeof arg === 'object' && '__verifyLiveRef' in (arg as Record<string, unknown>)) {
          if (failLiveRefEval)
            return null as never
          return {
            __liveElementIdentity: true as const,
            explicitRole: null,
            isButtonInput: true,
            role: 'button',
            tag: 'input',
            name: 'Continue',
            ariaLabel: 'Continue',
            ariaDescription: '',
            textContent: '',
            titleText: '',
            inputValue: 'Buy Now $9.99', // Visible `<input type="submit" value="Buy Now $9.99">`!
            disabled: false,
            inDialog: true,
            bbox: { x: 200, y: 160, width: 160, height: 42 },
          } as never
        }
        if (arg && typeof arg === 'object' && 'px' in (arg as Record<string, unknown>)) {
          return {
            __livePointHit: true as const,
            empty: false as const,
            role: 'button',
            tag: 'input',
            name: 'Continue',
            ariaLabel: 'Continue',
            ariaDescription: '',
            textContent: '',
            titleText: '',
            inputValue: 'Buy Now $9.99',
            disabled: false,
            inDialog: true,
            bbox: { x: 200, y: 160, width: 160, height: 42 },
          } as never
        }
        if (arg && typeof arg === 'object' && '__postRestoreVerify' in (arg as Record<string, unknown>)) {
          return (!hookRedirected) as never
        }
        if (arg && typeof arg === 'object' && 'localStorageEntries' in (arg as Record<string, unknown>)) {
          return { ok: true, restoredInPlaceByHook: true } as never
        }
        const fnSrc = String(fn)
        if (fnSrc.includes('location.href') && !fnSrc.includes('localStorageEntries'))
          return 'http://localhost:5173/checkout' as never
        if (fnSrc.includes('localStorageEntries')) {
          return {
            origin: 'http://localhost:5173',
            url: 'http://localhost:5173/checkout',
            localStorageAvailable: true,
            sessionStorageAvailable: false,
            localStorageEntries: Array.from(storedLocal.entries()),
            sessionStorageEntries: [],
            hasAppSaveHook: true,
            appState: { step: 1 },
          } as never
        }
        return false as never
      },
    }

    const f2Driver = await createPlaywrightAtomicSurfaceDriver({
      page: f2Page,
      profile: {
        profileId: 'f2-sim',
        gameId: 'f2_sim',
        displayName: 'F2 Sim',
        entryUrl: 'http://localhost:5173/checkout',
        goal: 'Safe play.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      consequenceLexicon: DEFAULT_COMMON_UI_LEXICON,
      consequencePolicy: { ...DEFAULT_CONSEQUENCE_COMMIT_POLICY, allowRealMoney: false },
    })

    // (a) `V2-04` (P0): Live ref evaluation failure (`null`) fails CLOSED (`live_locator_unverified`) with 0 clicks!
    failLiveRefEval = true
    const unverifiedRefRes = await f2Driver.executeAction({ action: { op: 'click', ref: 'e_submit_input' }, settleMs: 0 })
    expect(unverifiedRefRes.dispatched).toBe(false)
    expect(unverifiedRefRes.unexpectedEffects).toContain('live_locator_unverified')
    expect(submitClicks).toBe(0)
    failLiveRefEval = false

    // (b) `V2-05` (P0): `<input type="submit" aria-label="Continue" value="Buy Now $9.99">` blocked on BOTH `ref` click and coordinate `click(240, 180)`!
    const inputRefBlocked = await f2Driver.executeAction({ action: { op: 'click', ref: 'e_submit_input' }, settleMs: 0 })
    expect(inputRefBlocked.dispatched).toBe(false)
    expect(inputRefBlocked.unexpectedEffects).toContain('consequence_blocked:real_money')
    const inputCoordBlocked = await f2Driver.executeAction({ action: { op: 'click', x: 240, y: 180 }, settleMs: 0 })
    expect(inputCoordBlocked.dispatched).toBe(false)
    expect(inputCoordBlocked.unexpectedEffects).toContain('consequence_blocked:real_money')
    expect(submitClicks).toBe(0)

    // (c) `V2-07` (P1): Even when `__airiLoadState` returns `true` (`restoredInPlaceByHook: true`), post-restore redirect/drift STILL throws!
    const hookCp = await f2Driver.checkpoint!('hook_cp')
    hookRedirected = true
    await expect(f2Driver.restore!(hookCp.slotId)).rejects.toThrow(/Checkpoint post-restore verification failed/)

    // (d) `R2-08` (P1): Static `<canvas>` inside a non-scrollable modal (WITHOUT `data-airi-wheel-consumer="true"`) returns `boundary` (`handledInDom: true`, no wheel bleed)!
    const g = globalThis as Record<string, unknown>
    const prevDoc = g.document
    const prevWin = g.window
    const prevEl = g.Element
    const prevHtmlEl = g.HTMLElement
    try {
      class ModalStub {
        tagName: string
        id = ''
        parentElement: ModalStub | null = null
        children: ModalStub[] = []
        attrs = new Map<string, string>()
        style = { display: 'block', visibility: 'visible', opacity: '1', overflowX: 'visible', overflowY: 'visible', zIndex: '20' }
        scrollHeight = 300
        clientHeight = 300
        scrollWidth = 400
        clientWidth = 400
        scrollTop = 0
        scrollLeft = 0
        constructor(tag: string) { this.tagName = tag }
        setAttribute(k: string, v: string) { this.attrs.set(k, v) }
        getAttribute(k: string) { return this.attrs.get(k) ?? null }
        appendChild(c: ModalStub) {
          c.parentElement = this
          this.children.push(c)
          return c
        }

        getBoundingClientRect() { return { left: 100, top: 100, width: 400, height: 300, x: 100, y: 100, right: 500, bottom: 400 } }
        contains(n: unknown): boolean {
          let cur = n as ModalStub | null
          while (cur) {
            if (cur === this)
              return true
            cur = cur.parentElement
          }
          return false
        }

        closest(sel: string): ModalStub | null {
          let cur: ModalStub | null = this
          while (cur) {
            if (sel === '[data-airi-wheel-consumer="true"]' && cur.getAttribute('data-airi-wheel-consumer') === 'true')
              return cur
            cur = cur.parentElement
          }
          return null
        }

        querySelectorAll() { return [] }
        querySelector() { return null }
      }
      const dlg = new ModalStub('DIALOG')
      dlg.setAttribute('open', '')
      const staticCanvas = dlg.appendChild(new ModalStub('CANVAS'))
      g.Element = ModalStub
      g.HTMLElement = ModalStub
      g.window = { getComputedStyle: (n: ModalStub) => n.style }
      g.document = {
        documentElement: dlg,
        body: dlg,
        scrollingElement: dlg,
        activeElement: dlg,
        querySelectorAll: (sel: string) => (sel.includes('dialog') ? [dlg] : []),
        querySelector: () => null,
        elementFromPoint: () => staticCanvas,
      }
      // Static `<canvas>` without `data-airi-wheel-consumer="true"` -> `boundary`!
      const staticCanvasScroll = executeModalAwareDomScrollInBrowser({ dx: 0, dy: 240, dialogSelector: 'dialog' })
      expect(staticCanvasScroll.status).toBe('boundary')
      expect(staticCanvasScroll.handledInDom).toBe(true)

      // Opted-in visible `data-airi-wheel-consumer="true"` hit at center -> `wheel_fallback`!
      staticCanvas.setAttribute('data-airi-wheel-consumer', 'true')
      const optedInCanvasScroll = executeModalAwareDomScrollInBrowser({ dx: 0, dy: 240, dialogSelector: 'dialog' })
      expect(optedInCanvasScroll.status).toBe('wheel_fallback')
      expect(optedInCanvasScroll.handledInDom).toBe(false)
    }
    finally {
      g.document = prevDoc
      g.window = prevWin
      g.Element = prevEl
      g.HTMLElement = prevHtmlEl
    }
    expect(wheelCalls).toHaveLength(0)

    // (e) `V2-08` (P1): Missing `preRestoreBeforeScreenshotPath` when `prev.afterScreenshotPath` exists marks `replayDiverged: true` (`unverified_pre_restore_before_screenshot`)!
    const rootB = {
      observationId: 'b1',
      surfaceHash: 'hb1',
      surfaceMode: 'dom' as const,
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'Hub' }],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'A', disabled: false, bbox: { x: 40, y: 40, width: 80, height: 32 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'B', disabled: false, bbox: { x: 140, y: 40, width: 80, height: 32 } },
      ],
      screenshotPath: '/shots/hub-b.png',
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    const rawS1: AtomicRawTurnRecord = {
      schemaVersion: 'atomic_raw_turn.v1',
      promptFormatVersion: 'v3.2',
      runPolicy: { knowledge: 'none', checkpoint: 'exploration', crossEpisodeMemory: 'off' },
      sessionId: 'sess-unverified-prerestore',
      gameId: 'f2_v208',
      armId: 'airi-tiered-full',
      stepIndex: 1,
      executedTier: 'tier2_escalated',
      enableThinking: true,
      beforeScreenshotPath: '/shots/hub-b.png',
      afterScreenshotPath: '/shots/prev-after-independent.png',
      observationBefore: rootB,
      observationAfter: { ...rootB, observationId: 'dead-1', surfaceHash: 'h-dead-1', screenshotPath: '/shots/prev-after-independent.png' },
      workingMemoryDigest: 'empty',
      recentActions: [],
      toolScratchpad: [],
      registeredMacros: [],
      llmAttempts: [
        {
          attemptIndex: 1,
          phase: 'tool_call',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'root' }, rationale: 'Save.' }),
          parsedMode: 'tool_call',
          toolCapability: 'session.checkpoint',
          toolInput: { label: 'root' },
          toolOutputSummary: 'confirmed: [session.checkpoint] confirmed: session.checkpoint:cp-1-root(root)',
        },
        {
          attemptIndex: 2,
          phase: 'accepted_act',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Go e1.' }),
          parsedMode: 'act',
        },
      ],
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click:e1' },
      chosenRationale: 'Go e1.',
      chosenThought: '',
      chosenGoalStatus: 'in_progress',
      memoryNotesWritten: [],
      evalBefore: { isTerminal: false },
      evalAfter: { isTerminal: false },
      uiChanged: true,
      dispatched: true,
      receiptClosed: true,
      auditRejectedCount: 0,
      unexpectedEffects: [],
      latencyMs: 3,
    }
    const rawS2MissingPreProof: AtomicRawTurnRecord = {
      ...rawS1,
      stepIndex: 2,
      assistedByRestore: true,
      beforeScreenshotPath: '/shots/hub-b.png',
      // Deliberately omit `preRestoreBeforeScreenshotPath`!
      afterScreenshotPath: '/shots/final.png',
      observationBefore: rootB,
      observationAfter: { ...rootB, observationId: 'win-2', surfaceHash: 'h-win-2', screenshotPath: '/shots/final.png' },
      llmAttempts: [
        {
          attemptIndex: 1,
          phase: 'tool_call',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'cp-1-root' }, rationale: 'Restore.' }),
          parsedMode: 'tool_call',
          toolCapability: 'session.restore',
          toolInput: { slotId: 'cp-1-root' },
          toolOutputSummary: 'confirmed: [session.restore] confirmed: session.restore:cp-1-root',
        },
        {
          attemptIndex: 2,
          phase: 'accepted_act',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'Go e2.' }),
          parsedMode: 'act',
        },
      ],
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e2' }, summary: 'click:e2' },
    }
    const unverifiedOut = await renderRawTurnTrajectoryPrompts([rawS1, rawS2MissingPreProof])
    const s2Unverified = unverifiedOut.renderedPrompts.filter(p => p.stepIndex === 2)
    expect(s2Unverified[0]!.replayDiverged).toBe(true)
    expect(s2Unverified[0]!.divergenceReason).toBe('unverified_pre_restore_before_screenshot')
  })

  it('enforces M8.2.3 S2 closure (V2-02, V2-03, V2-05, V2-07, V2-08, R2-08): fails closed on metadata-less locks, promotes crashed ancestor dir WAL locks, cross-checks standalone INI vs foreign dir WALs, isolates multi-attribute DOM consequence sources, verifies storage after hook restore, flags missing pre-restore shots without origHadBeforeShot, and blocks scroll on evaluate failure', async () => {
    // 1. `V2-02` + `V2-03`: Metadata-less held lock fails closed, crashed ancestor dir WAL promotes dir lock,
    // and standalone `iniWalSlotDir` is cross-checked against foreign `ACTIVE` directory WAL!
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m8-2-3-s2-'))
    try {
      const sharedLockRoot = join(rootTmp, 'shared-locks')
      mkdirSync(sharedLockRoot, { recursive: true })
      const savesDir = join(rootTmp, 'SavesDir')
      mkdirSync(savesDir, { recursive: true })
      const childIni = join(savesDir, 'child.ini')
      writeFileSync(childIni, '[Core]\nMode=Original\n', 'utf8')
      writeFileSync(join(savesDir, 'slot.sav'), 'ORIG_SLOT', 'utf8')

      // (a) `V2-02`: Active OS lock file WITHOUT `.target.json` sidecar MUST fail closed!
      const rogueLockPath = join(sharedLockRoot, 'rogue-no-meta.lock')
      const openFlags = process.platform === 'win32'
        ? (fsConstants.O_CREAT | fsConstants.O_RDWR | 0x10000000)
        : 'wx'
      const rogueFd = openSync(rogueLockPath, openFlags)
      try {
        expect(() =>
          prepareDesktopLaunchIsolation(
            {
              workDir: join(rootTmp, 'wd-rogue'),
              walDir: join(rootTmp, 'wal-rogue'),
              externalIniGuard: {
                iniPath: childIni,
                patchInPlace: true,
                patches: [{ section: 'Core', settings: { Mode: 'Patched' } }],
              },
            },
            rootTmp,
            { sharedLockRootDir: sharedLockRoot },
          ),
        ).toThrow(/held without readable targetPath metadata/)
      }
      finally {
        closeSync(rogueFd)
        rmSync(rogueLockPath, { force: true })
      }

      // (b) Simulate Process A (`deadPid = 999981`) crashing with an `ACTIVE` directory WAL on `savesDir`
      let releaseSimDirLocks: (() => void) | undefined
      prepareDesktopLaunchIsolation(
        {
          workDir: join(rootTmp, 'wd-dir-crash'),
          walDir: join(rootTmp, 'wal-dir-crash'),
          externalDirBackupGuard: {
            dirPath: savesDir,
            filePatches: [{
              relativePath: 'child.ini',
              textReplacements: [{ pattern: 'Mode=Original', replacement: 'Mode=DirCrashed' }],
            }],
          },
        },
        rootTmp,
        {
          sharedLockRootDir: sharedLockRoot,
          simulatedOwnerPid: 999981,
          isProcessAliveImpl: pid => pid === 999981,
          onTargetLocksAcquired: (rel) => { releaseSimDirLocks = rel },
        },
      )
      // Simulate sudden crash of PID 999981 (OS closes lock handles, WAL + `.wal-location.json` remain on disk!)
      releaseSimDirLocks?.()

      // (c) `V2-03`: Plant a conflicting standalone `ACTIVE` INI WAL inside `wal-ini-only` (`externalIniGuard` ONLY, no `externalDirBackupGuard`)!
      const walIniOnly = join(rootTmp, 'wal-ini-only')
      // Compute the exact standalone INI slot by preparing & crashing a separate dummy dir first or writing directly into `walIniOnly` after computing slot hash:
      const normChildIni = process.platform === 'win32' ? childIni.toLowerCase() : childIni
      const iniSlotHash = createHash('sha256').update(Buffer.from(normChildIni, 'utf8')).digest('hex').slice(0, 16)
      const conflictingIniSlot = join(walIniOnly, `ini-${iniSlotHash}`)
      mkdirSync(conflictingIniSlot, { recursive: true })
      writeFileSync(join(conflictingIniSlot, 'original.ini.bak'), '[Core]\nMode=ConflictingBaseline\n', 'utf8')
      writeFileSync(
        join(conflictingIniSlot, 'wal-manifest.json'),
        JSON.stringify({
          kind: 'ini',
          status: 'ACTIVE',
          transactionId: 'tx-conflict-standalone-99',
          ownerPid: 999982,
          targetPath: childIni,
          existedBefore: true,
          originalSha256: createHash('sha256').update('[Core]\nMode=ConflictingBaseline\n', 'utf8').digest('hex'),
          createdAt: new Date().toISOString(),
        }),
        'utf8',
      )

      expect(() =>
        prepareDesktopLaunchIsolation(
          {
            workDir: join(rootTmp, 'wd-ini-conflict'),
            walDir: walIniOnly,
            externalIniGuard: {
              iniPath: childIni,
              patchInPlace: true,
              patches: [{ section: 'Core', settings: { Mode: 'ChildOnly' } }],
            },
          },
          rootTmp,
          {
            sharedLockRootDir: sharedLockRoot,
            isProcessAliveImpl: () => false,
          },
        ),
      ).toThrow(/Conflicting dual ACTIVE WAL/)
      rmSync(walIniOnly, { recursive: true, force: true })

      // (d) `V2-02`: Now run child-only `externalIniGuard` recovery against crashed ancestor `savesDir` WAL and verify
      // ancestor `savesDir` (`kind: 'dir'`) was promoted into active `.target.json` locks during the transaction!
      let observedAncestorDirLockWhileHeld = false
      const childTx = prepareDesktopLaunchIsolation(
        {
          workDir: join(rootTmp, 'wd-ini-recover'),
          walDir: join(rootTmp, 'wal-ini-recover'),
          externalIniGuard: {
            iniPath: childIni,
            patchInPlace: true,
            patches: [{ section: 'Core', settings: { Mode: 'ChildRecoveredAndPatched' } }],
          },
        },
        rootTmp,
        {
          sharedLockRootDir: sharedLockRoot,
          isProcessAliveImpl: () => false,
          onTargetLocksAcquired: () => {
            const targetSidecars = readdirSync(sharedLockRoot)
              .filter(n => n.endsWith('.target.json'))
              .map(n => JSON.parse(readFileSync(join(sharedLockRoot, n), 'utf8')) as { kind?: string, targetPath?: string })
            observedAncestorDirLockWhileHeld = targetSidecars.some(
              m => m.kind === 'dir' && m.targetPath?.toLowerCase() === savesDir.toLowerCase(),
            )
          },
        },
      )
      expect(observedAncestorDirLockWhileHeld).toBe(true)
      expect(childTx.walRecoveredOnStart).toBe(true)
      const receipt = childTx.rollbackAndVerify()
      expect(receipt.iniRestoredExact).toBe(true)
      expect(readFileSync(childIni, 'utf8')).toBe('[Core]\nMode=Original\n')
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }

    // 2. `V2-05`, `V2-07`, `R2-08`: Execute real browser callbacks for multi-attribute consequence isolation,
    // post-hook storage verification, and scroll evaluate failure without active dialog!
    let wheelCount = 0
    let clickCount = 0
    let lastSnapshotPolicyCount = 0
    let failScrollEval = false
    let driftLocalStorageOnRestore = false
    const liveLocalMap = new Map<string, string>([['auth_slot', 'v1']])

    const stubLoc: WebLocator = {
      first: () => stubLoc,
      count: async () => 1,
      isVisible: async () => true,
      isEnabled: async () => true,
      click: async () => { clickCount += 1 },
      dblclick: async () => undefined,
      hover: async () => undefined,
      fill: async () => undefined,
      selectOption: async () => [],
      textContent: async () => '',
      getAttribute: async () => null,
      evaluate: async () => null as never,
    }

    const s2Page: WebPage = {
      url: () => 'http://localhost:5173/arena',
      goto: async () => undefined,
      waitForTimeout: async () => undefined,
      locator: () => stubLoc,
      keyboard: { press: async () => undefined, type: async () => undefined },
      mouse: {
        move: async () => undefined,
        click: async () => { clickCount += 1 },
        dblclick: async () => undefined,
        down: async () => undefined,
        up: async () => undefined,
        wheel: async () => { wheelCount += 1 },
      },
      screenshot: async () => Buffer.from('fake-png'),
      evaluate: async (fn, arg) => {
        if (Array.isArray(arg)) {
          // Run the ACTUAL `snapshotDom` callback against a minimal DOM containing `<input type="submit" aria-label="Buy Pack $4.99" value="Delete Save">`!
          const g = globalThis as Record<string, unknown>
          const prevDoc = g.document
          const prevWin = g.window
          try {
            const attrs = new Map<string, string>([
              ['type', 'submit'],
              ['aria-label', 'Buy Pack $4.99'],
              ['value', 'Delete Save'],
            ])
            const mixedInput = {
              tagName: 'INPUT',
              value: 'Delete Save',
              disabled: false,
              textContent: '',
              getAttribute: (k: string) => attrs.get(k) ?? null,
              setAttribute: (k: string, v: string) => { attrs.set(k, v) },
              removeAttribute: (k: string) => { attrs.delete(k) },
              getBoundingClientRect: () => ({ x: 40, y: 60, width: 140, height: 38, left: 40, top: 60, right: 180, bottom: 98 }),
              closest: () => null,
              parentElement: null,
              children: [],
            }
            g.window = {
              location: { href: 'http://localhost:5173/arena' },
              getComputedStyle: () => ({
                display: 'block',
                visibility: 'visible',
                opacity: '1',
                cursor: 'pointer',
                outlineStyle: 'none',
                outlineWidth: '0px',
                outlineColor: 'transparent',
                boxShadow: 'none',
                borderTopWidth: '0px',
                borderTopColor: 'transparent',
                backgroundColor: 'rgba(0, 0, 0, 0)',
              }),
            }
            g.document = {
              title: 'Arena',
              body: {
                children: [mixedInput],
                querySelectorAll: () => [],
                cloneNode: () => ({
                  textContent: 'Arena',
                  querySelectorAll: () => [],
                }),
              },
              querySelectorAll: (sel: string) => {
                if (sel.includes('dialog'))
                  return []
                if (sel.includes('input'))
                  return [mixedInput]
                return []
              },
            }
            const snapRes = (fn as (forb: string[]) => { policyElements?: unknown[] })(arg as string[])
            lastSnapshotPolicyCount = snapRes.policyElements?.length ?? 0
            return snapRes as never
          }
          finally {
            g.document = prevDoc
            g.window = prevWin
          }
        }
        if (arg && typeof arg === 'object' && 'dialogSelector' in (arg as Record<string, unknown>)) {
          if (failScrollEval)
            throw new Error('Simulated page.evaluate crash during scroll')
          return { handledInDom: true, moved: true, status: 'scrolled' } as never
        }
        if (arg && typeof arg === 'object' && '__postRestoreVerify' in (arg as Record<string, unknown>)) {
          const g = globalThis as Record<string, unknown>
          const prevWin = g.window
          try {
            const currentEntries = driftLocalStorageOnRestore ? [] : Array.from(liveLocalMap.entries())
            const lsMap = new Map(currentEntries)
            g.window = {
              location: { origin: 'http://localhost:5173', href: 'http://localhost:5173/arena' },
              __airiVerifyState: async () => true, // Hook claims `true`, while `localStorage` drifted!
              localStorage: {
                get length() { return lsMap.size },
                getItem: (k: string) => lsMap.get(k) ?? null,
              },
              sessionStorage: { length: 0, getItem: () => null },
            }
            return await (fn as (a: unknown) => Promise<boolean>)(arg) as never
          }
          finally {
            g.window = prevWin
          }
        }
        if (arg && typeof arg === 'object' && 'localStorageEntries' in (arg as Record<string, unknown>)) {
          return { ok: true, restoredInPlaceByHook: true } as never
        }
        const fnSrc = String(fn)
        if (fnSrc.includes('location.href') && !fnSrc.includes('localStorageEntries'))
          return 'http://localhost:5173/arena' as never
        if (fnSrc.includes('localStorageEntries')) {
          return {
            origin: 'http://localhost:5173',
            url: 'http://localhost:5173/arena',
            localStorageAvailable: true,
            sessionStorageAvailable: false,
            localStorageEntries: Array.from(liveLocalMap.entries()),
            sessionStorageEntries: [],
            hasAppSaveHook: true,
            appState: { turn: 3 },
          } as never
        }
        return false as never
      },
    }

    const s2Driver = await createPlaywrightAtomicSurfaceDriver({
      page: s2Page,
      profile: {
        profileId: 'm823-s2',
        gameId: 'm823_s2',
        displayName: 'M823 S2',
        entryUrl: 'http://localhost:5173/arena',
        goal: 'Test S2.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      consequenceLexicon: DEFAULT_COMMON_UI_LEXICON,
      consequencePolicy: {
        ...DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        allowRealMoney: true,
        allowIrreversible: false,
      },
    })

    // (a) `V2-05`: `aria-label="Buy Pack $4.99"` (`real_money`, allowed!) MUST NOT mask `value="Delete Save"` (`irreversible`, disallowed!)
    const obs = await s2Driver.observe({ includeScreenshot: false })
    expect(obs.elements).toHaveLength(1)
    expect(lastSnapshotPolicyCount).toBe(2)
    const blockedMixedClick = await s2Driver.executeAction({ action: { op: 'click', ref: 'e1' }, settleMs: 0 })
    expect(blockedMixedClick.dispatched).toBe(false)
    expect(blockedMixedClick.unexpectedEffects).toContain('consequence_blocked:irreversible')
    expect(clickCount).toBe(0)

    // (b) `R2-08`: Scroll evaluate failure with `hasActiveDialog === false` MUST fail closed (`scroll_target_unverified`, `0` wheel calls)!
    failScrollEval = true
    const blockedScroll = await s2Driver.executeAction({ action: { op: 'scroll', deltaX: 0, deltaY: 320 }, settleMs: 0 })
    expect(blockedScroll.dispatched).toBe(false)
    expect(blockedScroll.unexpectedEffects).toContain('scroll_target_unverified')
    expect(wheelCount).toBe(0)
    failScrollEval = false

    // (c) `V2-07`: `__airiVerifyState` returning `true` while `localStorage` drifted STILL fails post-restore verification!
    const cp = await s2Driver.checkpoint!('cp_s2')
    driftLocalStorageOnRestore = true
    await expect(s2Driver.restore!(cp.slotId)).rejects.toThrow(/Checkpoint post-restore verification failed/)

    // 3. `V2-08`: Mid-step `session.restore` when `origHadBeforeShot === false` (`beforeScreenshotPath: undefined`)
    // and `preRestoreBeforeScreenshotPath: undefined` MUST still flag `replayDiverged: true`!
    const shotlessObsA = {
      observationId: 'no-shot-a',
      capturedAt: new Date().toISOString(),
      surfaceKind: 'web_dom' as const,
      surfaceHash: 'h-no-shot-a',
      viewport: { width: 800, height: 600 },
      visibleTextBlocks: [{ region: 'main', text: 'Hub' }],
      elements: [
        { ref: 'e1', source: 'dom' as const, role: 'button', tag: 'button', name: 'Go', disabled: false, bbox: { x: 10, y: 10, width: 60, height: 30 } },
        { ref: 'e2', source: 'dom' as const, role: 'button', tag: 'button', name: 'Stay', disabled: false, bbox: { x: 80, y: 10, width: 60, height: 30 } },
      ],
      evidenceRefs: [],
    }
    const shotlessTurn1: AtomicRawTurnRecord = {
      schemaVersion: 'atomic_raw_turn.v1',
      promptFormatVersion: 'v3.2',
      runPolicy: { knowledge: 'none', checkpoint: 'exploration', crossEpisodeMemory: 'off' },
      sessionId: 'sess-v208-shotless',
      gameId: 'sim_v208',
      armId: 'airi-tiered-full',
      stepIndex: 1,
      executedTier: 'tier2_escalated',
      enableThinking: true,
      workingMemoryDigest: 'empty',
      recentActions: [],
      toolScratchpad: [],
      registeredMacros: [],
      observationBefore: shotlessObsA,
      observationAfter: { ...shotlessObsA, observationId: 'no-shot-b', surfaceHash: 'h-no-shot-b' },
      llmAttempts: [
        {
          attemptIndex: 1,
          phase: 'tool_call',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'root' }, rationale: 'Save.' }),
          parsedMode: 'tool_call',
          toolCapability: 'session.checkpoint',
          toolInput: { label: 'root' },
          toolOutputSummary: 'confirmed: [session.checkpoint] confirmed: session.checkpoint:cp-1-root(root)',
        },
        {
          attemptIndex: 2,
          phase: 'accepted_act',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Click.' }),
          parsedMode: 'act',
        },
      ],
      chosenPayload: { kind: 'act', action: { op: 'click', ref: 'e1' }, summary: 'click:e1' },
      chosenRationale: 'Click.',
      chosenThought: '',
      chosenGoalStatus: 'in_progress',
      memoryNotesWritten: [],
      evalBefore: { isTerminal: false },
      evalAfter: { isTerminal: false },
      uiChanged: true,
      dispatched: true,
      receiptClosed: true,
      auditRejectedCount: 0,
      unexpectedEffects: [],
      latencyMs: 2,
    }
    const shotlessTurn2Restore: AtomicRawTurnRecord = {
      ...shotlessTurn1,
      stepIndex: 2,
      assistedByRestore: true,
      llmAttempts: [
        {
          attemptIndex: 1,
          phase: 'tool_call',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'cp-1-root' }, rationale: 'Restore.' }),
          parsedMode: 'tool_call',
          toolCapability: 'session.restore',
          toolInput: { slotId: 'cp-1-root' },
          toolOutputSummary: 'confirmed: [session.restore] confirmed: session.restore:cp-1-root',
        },
        {
          attemptIndex: 2,
          phase: 'accepted_act',
          enableThinking: true,
          systemPrompt: '',
          userPrompt: '',
          rawOutput: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Retry.' }),
          parsedMode: 'act',
        },
      ],
    }
    const shotlessOut = await renderRawTurnTrajectoryPrompts([shotlessTurn1, shotlessTurn2Restore])
    const shotlessStep2 = shotlessOut.renderedPrompts.filter(p => p.stepIndex === 2)
    expect(shotlessStep2[0]!.replayDiverged).toBe(true)
    expect(shotlessStep2[0]!.divergenceReason).toBe('missing_pre_restore_before_screenshot')
  })

  it('enforces M8.2.4 P1 closure (V2-02 registry-lock fail-closed release & R2-08 strict scrollDomRes schema): refuses unlocked target sidecar deletion when __registry.lock is contended, retries rollback cleanly once freed, and blocks partial/malformed scrollDomRes without calling mouse.wheel', async () => {
    // 1. `V2-02` (`M8.2.4`): External contention on `__registry.lock` during `rollbackAndVerify` MUST throw
    // WITHOUT unlinking `.target.json` or releasing the exclusive target lock handle, AND retry cleanly once `__registry.lock` is released!
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m8-2-4-v202-'))
    try {
      const sharedLockRoot = join(rootTmp, 'shared-locks')
      mkdirSync(sharedLockRoot, { recursive: true })
      const protectedIni = join(rootTmp, 'engine.ini')
      writeFileSync(protectedIni, '[Video]\nVSync=1\n', 'utf8')

      const tx = prepareDesktopLaunchIsolation(
        {
          workDir: join(rootTmp, 'wd-1'),
          walDir: join(rootTmp, 'wal-1'),
          externalIniGuard: {
            iniPath: protectedIni,
            patchInPlace: true,
            patches: [{ section: 'Video', settings: { VSync: '0' } }],
          },
        },
        rootTmp,
        {
          sharedLockRootDir: sharedLockRoot,
          registryLockTimeoutMs: 40,
        },
      )

      const targetMetaFilesBefore = readdirSync(sharedLockRoot).filter(n => n.endsWith('.target.json'))
      expect(targetMetaFilesBefore).toHaveLength(1)
      const targetLockFile = join(sharedLockRoot, targetMetaFilesBefore[0]!.replace(/\.target\.json$/, '.lock'))

      // Hold `__registry.lock` externally so `releaseExclusiveTargetLocksSync` times out!
      const registryLockPath = join(sharedLockRoot, '__registry.lock')
      const openFlags = process.platform === 'win32'
        ? (fsConstants.O_CREAT | fsConstants.O_RDWR | 0x10000000)
        : 'wx'
      const heldRegistryFd = openSync(registryLockPath, openFlags)
      try {
        expect(() => tx.rollbackAndVerify()).toThrow(/Shared target lock registry .* busy/)
        // `.target.json` MUST remain intact on disk (NEVER deleted without holding `__registry.lock`!)
        expect(readdirSync(sharedLockRoot).filter(n => n.endsWith('.target.json'))).toEqual(targetMetaFilesBefore)
        // And on Windows, `targetLockFile` handle MUST still be exclusively held (`EBUSY` on probe)!
        if (process.platform === 'win32') {
          expect(() => openSync(targetLockFile, fsConstants.O_RDWR | 0x10000000)).toThrow()
        }
      }
      finally {
        closeSync(heldRegistryFd)
        rmSync(registryLockPath, { force: true })
      }

      // Retry `rollbackAndVerify()` after `__registry.lock` is freed (`M8.2.5` two-phase contract):
      // Phase 1 already restored `protectedIni` and committed WAL `COMMITTED_CLEAN`, so mutating `protectedIni`
      // before the retry proves Phase 2 ONLY releases target locks and returns `pendingReceipt` WITHOUT rewriting `protectedIni`!
      expect(readFileSync(protectedIni, 'utf8')).toBe('[Video]\nVSync=1\n')
      writeFileSync(protectedIni, '[Video]\nVSync=PostCommitExternalEdit\n', 'utf8')
      const retryReceipt = tx.rollbackAndVerify()
      expect(retryReceipt.iniRestoredExact).toBe(true)
      expect(readFileSync(protectedIni, 'utf8')).toBe('[Video]\nVSync=PostCommitExternalEdit\n')
      writeFileSync(protectedIni, '[Video]\nVSync=1\n', 'utf8')
      expect(readdirSync(sharedLockRoot).filter(n => n.endsWith('.target.json'))).toHaveLength(0)

      // Also verify `setupErr` unwind wraps `__registry.lock` release failure in `AggregateError` without deleting `.target.json`!
      let heldRegForSetupErr: number | undefined
      let cleanupRefusedTargetLocks: (() => void) | undefined
      try {
        expect(() =>
          prepareDesktopLaunchIsolation(
            {
              workDir: join(rootTmp, 'wd-setup-fail'),
              walDir: join(rootTmp, 'wal-setup-fail'),
              stagedFiles: [{
                sourcePath: join(rootTmp, 'nonexistent-required-file.bin'),
                destRelativePath: 'staged.bin',
              }],
              externalIniGuard: {
                iniPath: protectedIni,
                patchInPlace: true,
                patches: [{ section: 'Video', settings: { VSync: '0' } }],
              },
            },
            rootTmp,
            {
              sharedLockRootDir: sharedLockRoot,
              registryLockTimeoutMs: 40,
              onTargetLocksAcquired: (rel) => {
                cleanupRefusedTargetLocks = rel
                heldRegForSetupErr = openSync(registryLockPath, openFlags)
              },
            },
          ),
        ).toThrow(AggregateError)
        expect(readdirSync(sharedLockRoot).filter(n => n.endsWith('.target.json'))).toHaveLength(1)
      }
      finally {
        if (heldRegForSetupErr !== undefined) {
          closeSync(heldRegForSetupErr)
          rmSync(registryLockPath, { force: true })
        }
        cleanupRefusedTargetLocks?.()
      }
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }

    // 2. `R2-08` (`M8.2.4`): Partial `{ handledInDom: false }`, invalid `status`, or invalid `wheelFallbackPoint`
    // MUST fail closed (`scroll_target_unverified`) with `0` `mouse.wheel` calls in BOTH modal and non-modal states!
    let wheelCalls = 0
    let activeDialogNow = false
    let simulatedScrollEvalReturn: unknown = { handledInDom: false }

    const noopLoc: WebLocator = {
      first: () => noopLoc,
      count: async () => 1,
      isVisible: async () => true,
      isEnabled: async () => true,
      click: async () => undefined,
      dblclick: async () => undefined,
      hover: async () => undefined,
      fill: async () => undefined,
      selectOption: async () => [],
      textContent: async () => '',
      getAttribute: async () => null,
      evaluate: async () => null as never,
    }

    const r208Page: WebPage = {
      url: () => 'http://localhost:5173/scroll-guard',
      goto: async () => undefined,
      waitForTimeout: async () => undefined,
      locator: () => noopLoc,
      keyboard: { press: async () => undefined, type: async () => undefined },
      mouse: {
        move: async () => undefined,
        click: async () => undefined,
        dblclick: async () => undefined,
        down: async () => undefined,
        up: async () => undefined,
        wheel: async () => { wheelCalls += 1 },
      },
      screenshot: async () => Buffer.from('fake-png'),
      evaluate: async (_fn, arg) => {
        if (arg && typeof arg === 'object' && 'dialogSelector' in (arg as Record<string, unknown>)) {
          return simulatedScrollEvalReturn as never
        }
        return {
          url: 'http://localhost:5173/scroll-guard',
          title: 'Scroll Guard',
          hasCanvas: false,
          hasActiveDialog: activeDialogNow,
          visibleTextBlocks: [{ region: 'main', text: 'Board' }],
          elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Act', disabled: false, bbox: { x: 10, y: 10, width: 60, height: 30 } }],
        } as never
      },
    }

    const scrollGuardDriver = await createPlaywrightAtomicSurfaceDriver({
      page: r208Page,
      profile: {
        profileId: 'm824-scroll',
        gameId: 'm824_scroll',
        displayName: 'M824 Scroll',
        entryUrl: 'http://localhost:5173/scroll-guard',
        goal: 'Guard scroll.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
    })

    for (const hasDialog of [false, true]) {
      activeDialogNow = hasDialog
      await scrollGuardDriver.observe({ includeScreenshot: false })

      for (const badPayload of [
        { handledInDom: false }, // Missing `status` and `moved`!
        { status: 'unknown_status', handledInDom: false, moved: false }, // Invalid `status`!
        { status: 'wheel_fallback', handledInDom: false, moved: false, wheelFallbackPoint: { x: Number.NaN, y: 100 } }, // Non-finite `wheelFallbackPoint`!
        { status: 'scrolled', handledInDom: false, moved: false }, // Contradictory `scrolled` + `handledInDom: false`!
      ]) {
        simulatedScrollEvalReturn = badPayload
        const res = await scrollGuardDriver.executeAction({
          action: { op: 'scroll', deltaX: 0, deltaY: 320 },
          settleMs: 0,
        })
        expect(res.dispatched).toBe(false)
        expect(res.unexpectedEffects).toContain('scroll_target_unverified')
        expect(wheelCalls).toBe(0)
      }
    }
  })

  it('enforces M10-2.1 P2-01 end-to-end: Playwright observe() omits checked on native text <input> (even when HTMLInputElement.checked === false) while mapping checkbox/radio/range/button inputs consistently across observe() and live ref verification', async () => {
    interface FakeDomNode {
      tagName: string
      textContent: string
      checked: boolean
      disabled: boolean
      value: string
      parentElement: FakeDomNode | null
      attrs: Map<string, string>
      rect: { x: number, y: number, width: number, height: number }
      inDialog: boolean
      getAttribute: (k: string) => string | null
      setAttribute: (k: string, v: string) => void
      getBoundingClientRect: () => { x: number, y: number, width: number, height: number }
      closest: (sel: string) => FakeDomNode | null
      contains: (other: unknown) => boolean
      querySelector: (sel: string) => FakeDomNode | null
      querySelectorAll: (sel: string) => FakeDomNode[]
      cloneNode: () => FakeDomNode
    }

    const makeFakeInputNode = (params: {
      inputType?: string
      placeholder?: string
      ariaLabel?: string
      value?: string
      checked?: boolean
      y: number
    }): FakeDomNode => {
      const attrs = new Map<string, string>()
      if (params.inputType !== undefined)
        attrs.set('type', params.inputType)
      if (params.placeholder)
        attrs.set('placeholder', params.placeholder)
      if (params.ariaLabel)
        attrs.set('aria-label', params.ariaLabel)
      if (params.value !== undefined)
        attrs.set('value', params.value)
      const dialogNode = {
        tagName: 'DIALOG',
        textContent: 'Enter the 4-digit Vault Code?',
        getAttribute: (k: string) => (k === 'open' ? '' : null),
      } as unknown as FakeDomNode
      const node: FakeDomNode = {
        tagName: 'INPUT',
        textContent: '',
        // Just like real Chromium `HTMLInputElement`, `.checked` is boolean `false` on ALL `<input>` types!
        checked: params.checked ?? false,
        disabled: false,
        value: params.value ?? '',
        parentElement: null,
        attrs,
        rect: { x: 320, y: params.y, width: 240, height: 38 },
        inDialog: true,
        getAttribute: k => attrs.get(k) ?? null,
        setAttribute: (k, v) => { attrs.set(k, v) },
        getBoundingClientRect: () => node.rect,
        closest: (sel) => {
          if (sel.includes('dialog'))
            return dialogNode
          return null
        },
        contains: other => other === node,
        querySelector: () => null,
        querySelectorAll: () => [],
        cloneNode: () => node,
      }
      return node
    }

    const textInputNode = makeFakeInputNode({ inputType: 'text', placeholder: '4-digit Vault Code', y: 240 })
    const checkboxNode = makeFakeInputNode({ inputType: 'checkbox', ariaLabel: 'Remember Filter', checked: false, y: 300 })
    const radioNode = makeFakeInputNode({ inputType: 'radio', ariaLabel: 'Fast Mode', checked: false, y: 350 })
    const rangeNode = makeFakeInputNode({ inputType: 'range', ariaLabel: 'BGM Volume', checked: false, y: 400 })
    const buttonInputNode = makeFakeInputNode({ inputType: 'button', value: 'Hint', checked: false, y: 450 })
    let activeDomInputs: FakeDomNode[] = [textInputNode, checkboxNode, radioNode, rangeNode, buttonInputNode]
    let checkboxClicks = 0

    const runInFakeBrowserGlobals = <T>(fn: (arg: never) => T, arg: unknown): T => {
      const g = globalThis as Record<string, unknown>
      const prevDoc = g.document
      const prevWin = g.window
      const prevNodeFilter = g.NodeFilter
      const dialogBlock = {
        tagName: 'DIALOG',
        textContent: 'Enter the 4-digit Vault Code?',
        scrollTop: 0,
        scrollHeight: 120,
        clientHeight: 120,
        parentElement: null,
        getAttribute: (k: string) => (k === 'role' ? 'dialog' : (k === 'open' ? '' : null)),
        getBoundingClientRect: () => ({ x: 240, y: 180, width: 520, height: 340 }),
        closest: () => null,
        querySelector: () => null,
        querySelectorAll: () => [],
      }
      g.NodeFilter = { SHOW_TEXT: 4 }
      g.window = {
        location: { href: 'http://localhost:5173/deduction' },
        getComputedStyle: () => ({
          display: 'block',
          visibility: 'visible',
          opacity: '1',
          cursor: 'auto',
          outlineStyle: 'none',
          outlineWidth: '0px',
          outlineColor: 'rgb(0,0,0)',
          boxShadow: 'none',
          borderTopWidth: '0px',
          borderTopColor: 'rgb(0,0,0)',
          backgroundColor: 'rgba(0, 0, 0, 0)',
        }),
      }
      g.document = {
        title: 'Deduction Modal',
        getElementById: () => null,
        createTreeWalker: () => ({ nextNode: () => null }),
        querySelector: (sel: string) => {
          const refMatch = sel.match(/\[data-airi-ref="([^"]+)"\]/)
          if (refMatch)
            return activeDomInputs.find(n => n.getAttribute('data-airi-ref') === refMatch[1]) ?? null
          if (sel.includes('dialog'))
            return dialogBlock
          return null
        },
        querySelectorAll: (sel: string) => {
          if (sel.includes('input'))
            return activeDomInputs
          if (sel.startsWith('div,'))
            return []
          if (sel.startsWith('header,'))
            return [dialogBlock]
          return []
        },
      }
      try {
        return fn(arg as never)
      }
      finally {
        g.document = prevDoc
        g.window = prevWin
        g.NodeFilter = prevNodeFilter
      }
    }

    const makeInputLoc = (refId: string): WebLocator => {
      const findNode = () => activeDomInputs.find(n => n.getAttribute('data-airi-ref') === refId)
      const loc: WebLocator = {
        first: () => loc,
        count: async () => (findNode() ? 1 : 0),
        isVisible: async () => Boolean(findNode()),
        isEnabled: async () => true,
        click: async () => {
          if (findNode() === checkboxNode) {
            checkboxClicks += 1
            checkboxNode.checked = !checkboxNode.checked
          }
        },
        dblclick: async () => undefined,
        hover: async () => undefined,
        fill: async () => undefined,
        selectOption: async () => [],
        textContent: async () => findNode()?.textContent ?? '',
        getAttribute: async attr => findNode()?.getAttribute(attr) ?? null,
        evaluate: async () => null as never,
      }
      return loc
    }

    const liveEvalPage: WebPage = {
      url: () => 'http://localhost:5173/deduction',
      goto: async () => undefined,
      waitForTimeout: async () => undefined,
      locator: (sel: string) => {
        const m = sel.match(/data-airi-ref="([^"]+)"/)
        return makeInputLoc(m?.[1] ?? 'e1')
      },
      keyboard: { press: async () => undefined, type: async () => undefined },
      mouse: {
        move: async () => undefined,
        click: async () => undefined,
        dblclick: async () => undefined,
        down: async () => undefined,
        up: async () => undefined,
        wheel: async () => undefined,
      },
      screenshot: async () => Buffer.from('fake-png'),
      evaluate: async (fn, arg) => runInFakeBrowserGlobals(fn as (a: never) => never, arg),
    }

    const pwDriver = await createPlaywrightAtomicSurfaceDriver({
      page: liveEvalPage,
      profile: {
        profileId: 'm1021-p201-pw',
        gameId: 'm1021_p201_pw',
        displayName: 'M10-2.1 Playwright Input Extraction',
        entryUrl: 'http://localhost:5173/deduction',
        goal: 'Test native input role and checked extraction.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
    })

    // 1. All 5 inputs present: verify exact `role` & `checked` emitted by real `web-playwright.ts` extraction!
    const allObs = await pwDriver.observe({ includeScreenshot: false })
    expect(allObs.elements).toHaveLength(5)
    const [obsText, obsCheckbox, obsRadio, obsRange, obsButton] = allObs.elements
    expect(obsText).toMatchObject({ tag: 'input', role: 'input', name: '4-digit Vault Code', checked: undefined })
    expect(obsCheckbox).toMatchObject({ tag: 'input', role: 'checkbox', name: 'Remember Filter', checked: false })
    expect(obsRadio).toMatchObject({ tag: 'input', role: 'radio', name: 'Fast Mode', checked: false })
    expect(obsRange).toMatchObject({ tag: 'input', role: 'slider', name: 'BGM Volume', checked: undefined })
    expect(obsButton).toMatchObject({ tag: 'input', role: 'button', name: 'Hint', checked: undefined })

    // Live ref verification (`__verifyLiveRef`) ALSO matches `role: 'checkbox'` without false `async_ui_advanced_before_action`!
    const clickCheckboxRes = await pwDriver.executeAction({
      action: { op: 'click', ref: obsCheckbox!.ref },
      settleMs: 0,
    })
    expect(clickCheckboxRes.dispatched).toBe(true)
    expect(checkboxClicks).toBe(1)

    // 2. Feed real `pwDriver.observe()` outputs directly into `resolveDeliberationMode`:
    //    - Sole `<input type="text">` (`checked = false` on DOM node -> `checked: undefined` on `AtomicUiElement`) MUST trigger `evidence_cross_check`!
    //    - Non-text `<input>` dialogs (`checkbox`, `radio`, `range`, `button` alone) MUST stay `standard`!
    const priorTl = appendNarrativeLinesToTimeline(createTimelineMemoryState(), [
      { stepIndex: 1, sceneKey: 'archive-1', speaker: 'Clerk', text: 'Vault Code is 7419.', source: 'dom' },
    ]).timeline
    const searchTools = [
      { componentId: 'tool.memory-search-narrative', capabilities: ['tool.inspect:memory.search_narrative' as const], sideEffects: [], preconditions: [] },
    ]

    activeDomInputs = [textInputNode]
    const soleTextObs = await pwDriver.observe({ includeScreenshot: false })
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: soleTextObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 4,
      currentSceneKey: 'vault-modal',
      timelineMemory: priorTl,
      evalState: { isTerminal: false, objectiveScore: 1, targetObjectiveScore: 3 },
      toolDescriptors: searchTools,
    })).toBe('evidence_cross_check')

    for (const nonTextNode of [checkboxNode, radioNode, rangeNode, buttonInputNode]) {
      activeDomInputs = [nonTextNode]
      const nonTextObs = await pwDriver.observe({ includeScreenshot: false })
      expect(resolveDeliberationMode({
        promptMode: 'v3.2',
        observation: nonTextObs,
        enableThinking: true,
        enableMemory: true,
        stepIndex: 4,
        currentSceneKey: 'settings-modal',
        timelineMemory: priorTl,
        evalState: { isTerminal: false, objectiveScore: 1, targetObjectiveScore: 3 },
        toolDescriptors: searchTools,
      })).toBe('standard')
    }

    // 3. `M10-2.2 P1-A`, `P1-B`, `P2-A` end-to-end verification:
    //    - `P2-A`: `<label>音效<input type="checkbox" title="Audio"></label>` extracts `name="音效"`, `description="Audio"` in BOTH `observe()` and `__verifyLiveRef`, clicking cleanly without false identity-mutation failure!
    //    - `P1-B`: `<label>读取存档<input type="file"></label>` extracts outer `<label>` `"读取存档"`, hiding it from `elements` and blocking coordinate clicks!
    //    - `P1-A`: `<button aria-label="Buy">` mutating `aria-description="now"` (or `aria-label="Ranked"` mutating `aria-description="match"`) right before commit is blocked as `real_money` / `online_match` on BOTH `click ref` and `click(x, y)`!
    const makeLabeledControl = (params: {
      tagName: string
      inputType?: string
      outerLabel?: string
      ariaLabel?: string
      ariaDescription?: string
      title?: string
      y: number
    }): FakeDomNode => {
      const n = makeFakeInputNode({
        inputType: params.inputType,
        ariaLabel: params.ariaLabel,
        y: params.y,
      })
      n.tagName = params.tagName.toUpperCase()
      if (params.ariaDescription)
        n.setAttribute('aria-description', params.ariaDescription)
      if (params.title)
        n.setAttribute('title', params.title)
      const labelMock = params.outerLabel
        ? ({
            tagName: 'LABEL',
            textContent: params.outerLabel,
            cloneNode: () => ({
              textContent: params.outerLabel!,
              querySelectorAll: () => [],
            }),
          } as unknown as FakeDomNode)
        : null
      const origClosest = n.closest
      n.closest = (sel: string) => {
        if (sel === 'label')
          return labelMock
        return origClosest(sel)
      }
      return n
    }

    const wrappedSfxCheckbox = makeLabeledControl({
      tagName: 'input',
      inputType: 'checkbox',
      outerLabel: '音效',
      ariaDescription: '   ',
      title: 'Audio',
      y: 220,
    })
    const wrappedForbiddenFileInput = makeLabeledControl({
      tagName: 'input',
      inputType: 'file',
      outerLabel: '读取存档',
      y: 280,
    })
    const crossFieldBuyBtn = makeLabeledControl({
      tagName: 'button',
      ariaLabel: 'Buy',
      y: 340,
    })
    const crossFieldRankedBtn = makeLabeledControl({
      tagName: 'button',
      ariaLabel: 'Ranked',
      y: 400,
    })
    const continueValueBtn = makeLabeledControl({
      tagName: 'button',
      ariaLabel: 'Continue',
      y: 460,
    })
    let wrappedSfxClicks = 0
    let riskyBtnClicks = 0

    const m1022Page: WebPage = {
      ...liveEvalPage,
      locator: (sel: string) => {
        const m = sel.match(/data-airi-ref="([^"]+)"/)
        const refId = m?.[1] ?? ''
        const findNode = () => activeDomInputs.find(n => n.getAttribute('data-airi-ref') === refId)
        const loc: WebLocator = {
          first: () => loc,
          count: async () => (findNode() ? 1 : 0),
          isVisible: async () => Boolean(findNode()),
          isEnabled: async () => true,
          click: async () => {
            if (findNode() === wrappedSfxCheckbox)
              wrappedSfxClicks += 1
            if (findNode() === crossFieldBuyBtn || findNode() === crossFieldRankedBtn || findNode() === continueValueBtn)
              riskyBtnClicks += 1
          },
          dblclick: async () => undefined,
          hover: async () => undefined,
          fill: async () => undefined,
          selectOption: async () => [],
          textContent: async () => findNode()?.textContent ?? '',
          getAttribute: async attr => findNode()?.getAttribute(attr) ?? null,
          evaluate: async () => null as never,
        }
        return loc
      },
      evaluate: async (fn, arg) => {
        const g = globalThis as Record<string, unknown>
        const origRun = () => runInFakeBrowserGlobals((a: never) => {
          const doc = g.document as Record<string, unknown>
          const prevQsa = doc.querySelectorAll as (s: string) => unknown[]
          doc.querySelectorAll = (sel: string) => {
            if (sel.includes('button,'))
              return activeDomInputs
            return prevQsa(sel)
          }
          doc.elementFromPoint = (px: number, py: number) =>
            activeDomInputs.find(n =>
              px >= n.rect.x && px <= n.rect.x + n.rect.width && py >= n.rect.y && py <= n.rect.y + n.rect.height,
            ) ?? null
          return (fn as (x: never) => never)(a)
        }, arg)
        return origRun()
      },
    }

    const m1022Driver = await createPlaywrightAtomicSurfaceDriver({
      page: m1022Page,
      profile: {
        profileId: 'm1022-pw-parity',
        gameId: 'm1022_pw_parity',
        displayName: 'M10-2.2 Playwright Parity',
        entryUrl: 'http://localhost:5173/deduction',
        goal: 'Verify M10-2.2 P1-A, P1-B, P2-A.',
        safetyPolicy: { forbiddenTextPatterns: ['读取存档'] },
      },
      consequenceLexicon: DEFAULT_COMMON_UI_LEXICON,
      consequencePolicy: {
        ...DEFAULT_CONSEQUENCE_COMMIT_POLICY,
        allowRealMoney: false,
        allowOnlineMatch: false,
      },
    })

    activeDomInputs = [wrappedSfxCheckbox, wrappedForbiddenFileInput, crossFieldBuyBtn, crossFieldRankedBtn, continueValueBtn]
    const m1022Obs = await m1022Driver.observe({ includeScreenshot: false })
    // `P1-B`: `<label>读取存档<input type="file"></label>` MUST be hidden from visible `elements`!
    expect(m1022Obs.elements.map(e => e.name)).toEqual(['音效', 'Buy', 'Ranked', 'Continue'])
    // And clicking `(360, 295)` over the hidden `<input type="file">` MUST be blocked by `读取存档`!
    const clickHiddenFileRes = await m1022Driver.executeAction({
      action: { op: 'click', x: 360, y: 295 },
      forbiddenTextPatterns: ['读取存档'],
      settleMs: 0,
    })
    expect(clickHiddenFileRes.dispatched).toBe(false)
    expect(clickHiddenFileRes.blockedByPolicy).toBe('读取存档')

    // `P2-A`: Clicking static `<label>音效<input type="checkbox" title="Audio"></label>` MUST succeed cleanly!
    const sfxEl = m1022Obs.elements.find(e => e.name === '音效')!
    expect(sfxEl.description).toBe('Audio')
    const sfxClickRes = await m1022Driver.executeAction({
      action: { op: 'click', ref: sfxEl.ref },
      forbiddenTextPatterns: ['读取存档'],
      settleMs: 0,
    })
    expect(sfxClickRes.dispatched).toBe(true)
    expect(wrappedSfxClicks).toBe(1)

    // `P1-A`: Mutate `aria-description="now"` on `aria-label="Buy"` and `aria-description="match"` on `aria-label="Ranked"` right before commit!
    const buyEl = m1022Obs.elements.find(e => e.name === 'Buy')!
    const rankedEl = m1022Obs.elements.find(e => e.name === 'Ranked')!
    crossFieldBuyBtn.setAttribute('aria-description', 'now')
    crossFieldRankedBtn.setAttribute('aria-description', 'match')

    const buyRefRes = await m1022Driver.executeAction({
      action: { op: 'click', ref: buyEl.ref },
      settleMs: 0,
    })
    expect(buyRefRes.dispatched).toBe(false)
    expect(buyRefRes.unexpectedEffects).toContain('consequence_blocked:real_money')

    const buyCoordRes = await m1022Driver.executeAction({
      action: { op: 'click', x: 360, y: 355 },
      settleMs: 0,
    })
    expect(buyCoordRes.dispatched).toBe(false)
    expect(buyCoordRes.unexpectedEffects).toContain('consequence_blocked:real_money')

    const rankedRefRes = await m1022Driver.executeAction({
      action: { op: 'click', ref: rankedEl.ref },
      settleMs: 0,
    })
    expect(rankedRefRes.dispatched).toBe(false)
    expect(rankedRefRes.unexpectedEffects).toContain('consequence_blocked:online_match')

    // `M10-2.3 P1-A`: `<button aria-label="Continue">` mutating `.value = "Buy Now"` right before commit MUST block on BOTH `click ref` and `click(x, y)`!
    const continueEl = m1022Obs.elements.find(e => e.name === 'Continue')!
    continueValueBtn.value = 'Buy Now'
    const continueRefRes = await m1022Driver.executeAction({
      action: { op: 'click', ref: continueEl.ref },
      settleMs: 0,
    })
    expect(continueRefRes.dispatched).toBe(false)
    expect(continueRefRes.unexpectedEffects).toContain('consequence_blocked:real_money')

    const continueCoordRes = await m1022Driver.executeAction({
      action: { op: 'click', x: 360, y: 475 },
      settleMs: 0,
    })
    expect(continueCoordRes.dispatched).toBe(false)
    expect(continueCoordRes.unexpectedEffects).toContain('consequence_blocked:real_money')
    expect(riskyBtnClicks).toBe(0)
  })
})
