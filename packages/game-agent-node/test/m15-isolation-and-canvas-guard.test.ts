import type {
  AgentModelAdapter,
  AtomicUiElement,
  GameValidationProfile,
} from '@proj-airi/game-agent-core'

import type {
  DesktopLaunchIsolationConfig,
  IsolationGuardVerificationReceipt,
  WebLocator,
  WebPage,
} from '../src'

import { Buffer } from 'node:buffer'

import { runAtomicGameAgentSession } from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  createPlaywrightAtomicSurfaceDriver,
  isPureCanvasDomObservation,
  verifyDesktopIsolationReceipts,
} from '../src'

function makeReceipt(overrides: Partial<IsolationGuardVerificationReceipt> = {}): IsolationGuardVerificationReceipt {
  return {
    workDir: 'C:/tmp/sandbox',
    stagedFileCount: 1,
    sourceReadOnlyVerified: true,
    sourceViolations: [],
    ...overrides,
  }
}

describe('m15-2: fail-closed desktop isolation receipt verification (no vacuous Array.every false-green)', () => {
  const fullIsolationConfig: DesktopLaunchIsolationConfig = {
    workDir: 'tmp/sandbox',
    sourceReadOnlyPaths: ['C:/Games/SampleTitle'],
    externalIniGuard: {
      iniPath: 'C:/Users/Test/AppData/Roaming/Sample/settings.ini',
      patchInPlace: true,
      patches: [{ section: 'Video', settings: { Windowed: '1' } }],
    },
    externalDirBackupGuard: {
      dirPath: 'C:/Users/Test/AppData/Local/Sample/saves',
    },
  }

  it('fails closed when guards are declared but isolationReceipts is empty (eliminates vacuous every() false-green)', () => {
    const res = verifyDesktopIsolationReceipts({
      isolation: fullIsolationConfig,
      receipts: [],
      expectedReceiptCount: 1,
    })

    expect(res.allSourcesReadOnlyVerified).toBe(false)
    expect(res.allIniRestoredExact).toBe(false)
    expect(res.allDirRestoredExact).toBe(false)
    expect(res.allGuardsPassed).toBe(false)
    expect(res.sourceReadOnlyStatus).toBe('failed')
    expect(res.iniRestoredStatus).toBe('failed')
    expect(res.dirRestoredStatus).toBe('failed')
    expect(res.failureReasons).toContain('missing_isolation_receipts(expected>=1,received=0)')
    expect(res.failureReasons).toContain('missing_isolation_receipts:source_read_only')
    expect(res.failureReasons).toContain('missing_isolation_receipts:external_ini')
    expect(res.failureReasons).toContain('missing_isolation_receipts:external_dir_backup')

    // Even if `expectedReceiptCount` is mistakenly passed as 0 when guards are declared, still fail closed!
    const zeroExpectedRes = verifyDesktopIsolationReceipts({
      isolation: {
        workDir: 'tmp/sandbox',
        externalDirBackupGuards: [{ dirPath: 'C:/Users/Test/Saves' }],
      },
      receipts: [undefined],
      expectedReceiptCount: 0,
    })
    expect(zeroExpectedRes.allDirRestoredExact).toBe(false)
    expect(zeroExpectedRes.allGuardsPassed).toBe(false)
    expect(zeroExpectedRes.failureReasons).toContain('missing_isolation_receipts:external_dir_backup')
  })

  it('fails closed when fewer receipts arrive than expected matches or required restoration fields are missing', () => {
    const validReceipt = makeReceipt({
      iniRestoredExact: true,
      dirRestoredExact: true,
      dirViolations: [],
    })

    // 1 of 2 matches produced a receipt -> missing receipt for match 2 MUST fail closed!
    const partial = verifyDesktopIsolationReceipts({
      isolation: fullIsolationConfig,
      receipts: [validReceipt, undefined],
      expectedReceiptCount: 2,
    })
    expect(partial.receivedReceiptCount).toBe(1)
    expect(partial.expectedReceiptCount).toBe(2)
    expect(partial.allGuardsPassed).toBe(false)
    expect(partial.allSourcesReadOnlyVerified).toBe(false)
    expect(partial.allIniRestoredExact).toBe(false)
    expect(partial.allDirRestoredExact).toBe(false)
    expect(partial.failureReasons).toContain('missing_isolation_receipts(expected>=2,received=1)')

    // Receipt present but omitted `iniRestoredExact` (under patchInPlace) and `dirRestoredExact` -> fail closed!
    const missingFields = verifyDesktopIsolationReceipts({
      isolation: fullIsolationConfig,
      receipts: [makeReceipt()],
      expectedReceiptCount: 1,
    })
    expect(missingFields.allSourcesReadOnlyVerified).toBe(true)
    expect(missingFields.allIniRestoredExact).toBe(false)
    expect(missingFields.allDirRestoredExact).toBe(false)
    expect(missingFields.failureReasons).toContain('missing_ini_restoration_field')
    expect(missingFields.failureReasons).toContain('missing_dir_restoration_field')
  })

  it('verifies cleanly when all declared guards have matching valid receipts and marks undeclared guards not_applicable', () => {
    const receiptA = makeReceipt({ iniRestoredExact: true, dirRestoredExact: true, dirViolations: [] })
    const receiptB = makeReceipt({ iniRestoredExact: true, dirRestoredExact: true, dirViolations: [] })
    const passed = verifyDesktopIsolationReceipts({
      isolation: fullIsolationConfig,
      receipts: [receiptA, receiptB],
      expectedReceiptCount: 2,
    })
    expect(passed.allGuardsPassed).toBe(true)
    expect(passed.sourceReadOnlyStatus).toBe('verified')
    expect(passed.iniRestoredStatus).toBe('verified')
    expect(passed.dirRestoredStatus).toBe('verified')
    expect(passed.failureReasons).toEqual([])

    // Profile with no declared protection guards -> explicitly not_applicable (not falsely failing)
    const noGuards = verifyDesktopIsolationReceipts({
      isolation: undefined,
      receipts: [],
      expectedReceiptCount: 0,
    })
    expect(noGuards.allGuardsPassed).toBe(true)
    expect(noGuards.sourceReadOnlyStatus).toBe('not_applicable')
    expect(noGuards.iniRestoredStatus).toBe('not_applicable')
    expect(noGuards.dirRestoredStatus).toBe('not_applicable')
    expect(noGuards.failureReasons).toEqual([])

    // Even without declared guards, an explicit failure in a supplied receipt still fails closed!
    const explicitFailure = verifyDesktopIsolationReceipts({
      isolation: undefined,
      receipts: [makeReceipt({ sourceReadOnlyVerified: false, sourceViolations: ['modified: data.pak'] })],
      expectedReceiptCount: 1,
    })
    expect(explicitFailure.allSourcesReadOnlyVerified).toBe(false)
    expect(explicitFailure.allGuardsPassed).toBe(false)
    expect(explicitFailure.sourceViolations).toEqual(['modified: data.pak'])
  })
})

describe('m15-3: web-playwright multi-layer pure-canvas ineffective click keyboard probe signal', () => {
  function createStubLocator(): WebLocator {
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
      textContent: async () => '',
      getAttribute: async () => null,
      evaluate: async () => '' as never,
    }
    return loc
  }

  it('emits canvas:suggest_keyboard_probe after >=2 ineffective clicks on multi-layer pure canvas and resets on keyboard advance', async () => {
    const bgCanvas: AtomicUiElement = {
      ref: 'e1',
      source: 'dom',
      role: 'canvas',
      tag: 'canvas',
      name: '',
      disabled: false,
      bbox: { x: 0, y: 0, width: 1280, height: 720 },
    }
    const uiCanvas: AtomicUiElement = {
      ref: 'e2',
      source: 'dom',
      role: 'canvas',
      tag: 'canvas',
      name: '',
      disabled: false,
      bbox: { x: 0, y: 0, width: 1280, height: 720 },
    }
    const domButton: AtomicUiElement = {
      ref: 'e3',
      source: 'dom',
      role: 'button',
      tag: 'button',
      name: 'Native Start',
      disabled: false,
      bbox: { x: 100, y: 100, width: 120, height: 40 },
    }

    expect(isPureCanvasDomObservation({ hasCanvas: true, elements: [bgCanvas, uiCanvas] })).toBe(true)
    expect(isPureCanvasDomObservation({ hasCanvas: true, elements: [bgCanvas, domButton] })).toBe(false)

    let canvasDigest = 'aaaa0001'
    let includeDomButton = false
    const pressedKeys: string[] = []

    const mockPage: WebPage = {
      addInitScript: async () => undefined,
      goto: async () => undefined,
      waitForTimeout: async (ms) => {
        if (ms > 0)
          await new Promise<void>(r => setTimeout(r, Math.min(ms, 40)))
      },
      locator: () => createStubLocator(),
      keyboard: {
        press: async (key) => {
          pressedKeys.push(key)
          if (key === 'ArrowDown' || key === 'Enter' || key === 'Space')
            canvasDigest = `kb-advanced-${pressedKeys.length}`
        },
        type: async () => undefined,
      },
      mouse: {
        move: async () => undefined,
        click: async () => undefined,
        dblclick: async () => undefined,
        down: async () => undefined,
        up: async () => undefined,
        wheel: async () => undefined,
      },
      screenshot: async () => Buffer.from('fake-png'),
      evaluate: async (_fn, arg) => {
        if (Array.isArray(arg)) {
          const els = includeDomButton ? [bgCanvas, uiCanvas, domButton] : [bgCanvas, uiCanvas]
          return {
            url: 'http://127.0.0.1:18200/canvas-game',
            title: 'Multi-Layer Canvas Game',
            hasCanvas: true,
            canvasDigest,
            hasActiveDialog: false,
            visibleTextBlocks: [],
            elements: els,
            policyElements: els,
          } as never
        }
        return { __livePointHit: true as const, empty: true as const } as never
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'm15-multi-canvas',
      gameId: 'm15_multi_canvas',
      displayName: 'Multi-Layer Pure Canvas',
      entryUrl: 'http://127.0.0.1:18200/canvas-game',
      viewport: { width: 1280, height: 720 },
      goal: 'Navigate modal and start.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const driver = await createPlaywrightAtomicSurfaceDriver({
      page: mockPage,
      profile,
    })

    await driver.observe()
    const click1 = await driver.executeAction({ action: { op: 'click', x: 500, y: 500 }, settleMs: 0 })
    expect(click1.dispatched).toBe(true)
    expect(click1.evidenceRefs).not.toContain('canvas:suggest_keyboard_probe')

    const click2 = await driver.executeAction({ action: { op: 'click', x: 500, y: 500 }, settleMs: 0 })
    expect(click2.dispatched).toBe(true)
    expect(click2.evidenceRefs).toContain('canvas:pointer_no_effect')
    expect(click2.evidenceRefs).toContain('canvas:suggest_keyboard_probe')
    expect(click2.afterObservation.evidenceRefs).toContain('canvas:suggest_keyboard_probe')

    // Keyboard probe advances the canvas and clears the consecutive no-effect click counter
    const kbRes = await driver.executeAction({ action: { op: 'press_key', key: 'ArrowDown' }, settleMs: 0 })
    expect(kbRes.dispatched).toBe(true)
    expect(kbRes.evidenceRefs).not.toContain('canvas:suggest_keyboard_probe')
    expect(pressedKeys).toContain('ArrowDown')

    const clickAfterKb = await driver.executeAction({ action: { op: 'click', x: 500, y: 500 }, settleMs: 0 })
    expect(clickAfterKb.evidenceRefs).not.toContain('canvas:suggest_keyboard_probe')

    // Mixed DOM+Canvas page never emits `canvas:suggest_keyboard_probe`
    includeDomButton = true
    await driver.observe()
    await driver.executeAction({ action: { op: 'click', x: 500, y: 500 }, settleMs: 0 })
    const mixedClick2 = await driver.executeAction({ action: { op: 'click', x: 500, y: 500 }, settleMs: 0 })
    expect(mixedClick2.evidenceRefs).not.toContain('canvas:suggest_keyboard_probe')
  }, 25_000)

  it('wires Playwright pure-canvas driver into v3.2 keyboard exploration advisory while keeping v3.1 strictly silent', async () => {
    const bgCanvas: AtomicUiElement = {
      ref: 'e1',
      source: 'dom',
      role: 'canvas',
      tag: 'canvas',
      name: '',
      disabled: false,
      bbox: { x: 0, y: 0, width: 1280, height: 720 },
    }
    const uiCanvas: AtomicUiElement = {
      ref: 'e2',
      source: 'dom',
      role: 'canvas',
      tag: 'canvas',
      name: '',
      disabled: false,
      bbox: { x: 0, y: 0, width: 1280, height: 720 },
    }

    const mockPage: WebPage = {
      addInitScript: async () => undefined,
      goto: async () => undefined,
      waitForTimeout: async (ms) => {
        if (ms > 0)
          await new Promise<void>(r => setTimeout(r, Math.min(ms, 40)))
      },
      locator: () => createStubLocator(),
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
      evaluate: async (_fn, arg) => {
        if (Array.isArray(arg)) {
          return {
            url: 'http://127.0.0.1:18200/canvas-game',
            title: 'Multi-Layer Canvas Game',
            hasCanvas: true,
            canvasDigest: 'stuck-modal-digest',
            hasActiveDialog: false,
            visibleTextBlocks: [],
            elements: [bgCanvas, uiCanvas],
            policyElements: [bgCanvas, uiCanvas],
          } as never
        }
        return { __livePointHit: true as const, empty: true as const } as never
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'm15-multi-canvas-parity',
      gameId: 'm15_multi_canvas_parity',
      displayName: 'Multi-Layer Pure Canvas Parity',
      entryUrl: 'http://127.0.0.1:18200/canvas-game',
      viewport: { width: 1280, height: 720 },
      goal: 'Navigate modal and start.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const capturePromptsForMode = async (promptMode: 'v3.1' | 'v3.2') => {
      const sessDriver = await createPlaywrightAtomicSurfaceDriver({
        page: mockPage,
        profile,
      })
      const prompts: string[] = []
      const adapter: AgentModelAdapter = {
        invoke: async (inv) => {
          prompts.push((inv.input as { user: string }).user)
          return {
            requestId: inv.requestId,
            adapterId: 'mock',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', x: 500, y: 500 },
              goalStatus: 'in_progress',
              rationale: 'Click center of canvas modal.',
            }),
          }
        },
      }
      await runAtomicGameAgentSession({
        profile,
        driver: sessDriver,
        modelAdapter: adapter,
        arm: 'airi-tiered-full',
        maxSteps: 4,
        tuning: { promptMode },
      })
      return prompts
    }

    const v32Prompts = await capturePromptsForMode('v3.2')
    expect(v32Prompts[3]).toContain('[Progress Advisory]:')
    expect(v32Prompts[3]).toContain('press_key')
    expect(v32Prompts[3]).toContain('ArrowDown')

    const v31Prompts = await capturePromptsForMode('v3.1')
    expect(v31Prompts.some(p => p.includes('[Progress Advisory]') || p.includes('pure-canvas'))).toBe(false)
  }, 30_000)
})
