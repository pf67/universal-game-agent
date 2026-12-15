import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiElement,
  GameValidationProfile,
} from '@proj-airi/game-agent-core'

import type { WebLocator, WebPage } from '../src/index'

import { Buffer } from 'node:buffer'
import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  buildAtomicGameAgentPrompt,
  computeGenericTextDigest,
  createPerceptionSessionCache,
  DEFAULT_RUNTIME_TUNING,
  evaluateOfflineGameState,
  runAtomicGameAgentSession,
  runPerceptionPipeline,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import { createPlaywrightAtomicSurfaceDriver, loadGameKnowledgePackSync } from '../src/index'

const repoRoot = resolve(fileURLToPath(new URL('../../..', import.meta.url)))

describe('m3-6 four-genre suite purity, hybrid canvas OCR merge, and checkpoint branch exploration', () => {
  it('validates all four target genre benchmark suites and knowledge packs remain walkthrough-free', () => {
    const hegemonySuite = JSON.parse(
      readFileSync(resolve(repoRoot, 'services/game-data-flywheel/config/hegemony_validation_suite.json'), 'utf8'),
    ) as GameValidationProfile
    const canvasVnSuite = JSON.parse(
      readFileSync(resolve(repoRoot, 'services/game-data-flywheel/config/canvas_visual_novel_suite.json'), 'utf8'),
    ) as GameValidationProfile
    const parserIfSuite = JSON.parse(
      readFileSync(resolve(repoRoot, 'services/game-data-flywheel/config/parser_text_adventure_suite.json'), 'utf8'),
    ) as GameValidationProfile
    const pixelSuite = JSON.parse(
      readFileSync(resolve(repoRoot, 'services/game-data-flywheel/config/pixel_pokemon_atomic_suite.json'), 'utf8'),
    ) as { scenarios: Array<{ id: string, goal: string }> }

    for (const suite of [hegemonySuite, canvasVnSuite, parserIfSuite]) {
      expect(suite.goal.length).toBeLessThanOrEqual(160)
      expect((suite.intent ?? suite.goal).length).toBeLessThanOrEqual(160)
    }
    for (const sc of pixelSuite.scenarios)
      expect(sc.goal.length).toBeLessThanOrEqual(160)

    const hegemonyPack = loadGameKnowledgePackSync(
      resolve(repoRoot, 'services/game-data-flywheel/config/packs/hidden-world-hegemony.json'),
    )
    const pokemonPack = loadGameKnowledgePackSync(
      resolve(repoRoot, 'services/game-data-flywheel/config/packs/pokemon-firered.json'),
    )
    expect(hegemonyPack.rules.length).toBeGreaterThanOrEqual(3)
    expect(pokemonPack.rules.length).toBeGreaterThanOrEqual(3)

    const canvasHtmlPath = resolve(repoRoot, canvasVnSuite.entryUrl)
    const parserHtmlPath = resolve(repoRoot, parserIfSuite.entryUrl)
    expect(existsSync(canvasHtmlPath)).toBe(true)
    expect(existsSync(parserHtmlPath)).toBe(true)

    const canvasHtml = readFileSync(canvasHtmlPath, 'utf8')
    expect(canvasHtml).toContain('<canvas')
    expect(canvasHtml).not.toMatch(/<button\b/i)
    expect(canvasHtml).not.toMatch(/<input\b/i)
    expect(canvasHtml).toContain('__airiSaveState')
    expect(canvasHtml).toContain('__airiLoadState')

    const parserHtml = readFileSync(parserHtmlPath, 'utf8')
    expect(parserHtml).not.toMatch(/<button\b/i)
    expect(parserHtml).toMatch(/<input\s[^>]*type="text"/i)
  })

  it('merges Canvas OCR visibleTextBlocks with existing wrapper blocks and preserves scrolled-log tails in v3.0', async () => {
    const v3Tuning = { ...DEFAULT_RUNTIME_TUNING, promptMode: 'v3.0' as const }
    const canvasObs: AtomicSurfaceObservation = {
      observationId: 'obs-hybrid-1',
      surfaceHash: 'rev-12e94fd7',
      viewport: { width: 1240, height: 790 },
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'header', text: 'Canvas Host Wrapper' }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'canvas',
          tag: 'canvas',
          name: 'vn-canvas',
          disabled: false,
          bbox: { x: 20, y: 20, width: 1200, height: 750 },
        },
      ],
      capturedAt: new Date().toISOString(),
      evidenceRefs: ['dom:obs-hybrid-1'],
    }

    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer', 'keyboard', 'text'],
        nativeLayers: ['text', 'elements'],
        supportsOcr: true,
      },
      observe: async () => canvasObs,
      executeAction: async () => ({
        dispatched: true,
        actionSummary: 'noop',
        afterObservation: canvasObs,
        evidenceRefs: [],
      }),
      readVisibleText: async () => ({
        lines: [
          {
            text: '星象银匙唤醒了星河圣殿！真结局达成 TRUE ENDING VICTORY',
            score: 0.99,
            box: [0.06, 0.70, 0.78, 0.78],
          },
        ],
        rawText: '星象银匙唤醒了星河圣殿！真结局达成 TRUE ENDING VICTORY',
      }),
    }

    const perceived = await runPerceptionPipeline({
      observation: canvasObs,
      driver,
      tuning: v3Tuning,
      cache: createPerceptionSessionCache(),
    })

    const evalRes = evaluateOfflineGameState(perceived.observation, {
      terminalPatterns: {
        win: ['真结局达成', 'TRUE ENDING VICTORY'],
      },
    })
    expect(evalRes.isTerminal).toBe(true)
    expect(evalRes.terminalOutcome).toBe('win')

    // Scrolled narrative tail preservation in v3.0
    const longScrolledNarrative = `…${'Old history line. '.repeat(18)}Click! You unlock and open the ancient oak door. The way NORTH is open!`
    const scrolledObs: AtomicSurfaceObservation = {
      ...canvasObs,
      hasCanvas: false,
      visibleTextBlocks: [{ region: 'narrative', text: longScrolledNarrative }],
      elements: [
        {
          ref: 'e1',
          source: 'dom',
          role: 'textbox',
          tag: 'input',
          name: 'Command input',
          disabled: false,
          bbox: { x: 100, y: 600, width: 900, height: 44 },
        },
      ],
    }

    const promptV3 = buildAtomicGameAgentPrompt({
      profile: {
        profileId: 'parser-if',
        gameId: 'parser_text_adventure',
        displayName: 'Parser IF',
        entryUrl: 'file:///test',
        goal: 'Enter the Astral Observatory.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      toolDescriptors: [],
      observation: scrolledObs,
      memoryDigest: 'None',
      scratchpad: [],
      enableThinking: false,
      stepIndex: 4,
      tuning: v3Tuning,
    })
    expect(promptV3.user).toContain('The way NORTH is open!')
  })

  it('executes pure-Canvas AVG branch checkpointing and session.restore under exploration policy', async () => {
    const canvasVnSuite = JSON.parse(
      readFileSync(resolve(repoRoot, 'services/game-data-flywheel/config/canvas_visual_novel_suite.json'), 'utf8'),
    ) as GameValidationProfile

    let scene: 'crossroads' | 'bad_end' | 'true_end' = 'crossroads'
    const savedSlots = new Map<string, typeof scene>()
    let obsSeq = 0

    const makeObs = (): AtomicSurfaceObservation => {
      const surfaceHash = computeGenericTextDigest(`vn-scene:${scene}`)
      return {
        observationId: `obs-${++obsSeq}-${surfaceHash}`,
        surfaceHash,
        viewport: { width: 1240, height: 790 },
        hasCanvas: true,
        hasActiveDialog: false,
        visibleTextBlocks: [],
        elements: [
          {
            ref: 'e1',
            source: 'dom',
            role: 'canvas',
            tag: 'canvas',
            name: 'vn-canvas',
            disabled: false,
            bbox: { x: 20, y: 20, width: 1200, height: 750 },
          },
        ],
        capturedAt: new Date().toISOString(),
        evidenceRefs: [`dom:${surfaceHash}`],
      }
    }

    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer', 'keyboard', 'text'],
        nativeLayers: ['text', 'elements'],
        checkpoint: { maxSlots: 4, supportsBranchTree: true },
        supportsOcr: true,
      },
      observe: async () => makeObs(),
      executeAction: async ({ action }) => {
        if (action.op === 'click' && action.x !== undefined && action.y !== undefined) {
          if (scene === 'crossroads') {
            scene = action.y < 330 ? 'true_end' : 'bad_end'
          }
        }
        const after = makeObs()
        return {
          dispatched: true,
          actionSummary: `click(${action.op === 'click' ? `${action.x},${action.y}` : ''})`,
          afterObservation: after,
          evidenceRefs: [`act:${after.surfaceHash}`],
        }
      },
      readVisibleText: async () => {
        if (scene === 'crossroads') {
          return {
            lines: [
              { text: '开启星河圣殿大门', score: 0.99, box: [0.30, 0.31, 0.68, 0.40] },
              { text: '推开幽暗迷雾暗门', score: 0.99, box: [0.30, 0.44, 0.68, 0.53] },
            ],
            rawText: '开启星河圣殿大门\n推开幽暗迷雾暗门',
          }
        }
        if (scene === 'bad_end') {
          return {
            lines: [
              { text: '坏结局 · 迷雾深渊', score: 0.99, box: [0.06, 0.05, 0.42, 0.11] },
              { text: '你踏入迷雾陷阱，道路坍塌。', score: 0.99, box: [0.06, 0.70, 0.75, 0.78] },
            ],
            rawText: '坏结局 · 迷雾深渊\n你踏入迷雾陷阱，道路坍塌。',
          }
        }
        return {
          lines: [
            { text: '星象银匙唤醒了星河圣殿！真结局达成 TRUE ENDING VICTORY', score: 0.99, box: [0.06, 0.70, 0.84, 0.78] },
          ],
          rawText: '星象银匙唤醒了星河圣殿！真结局达成 TRUE ENDING VICTORY',
        }
      },
      checkpoint: async (label) => {
        const slotId = `cp-1-${label}`
        savedSlots.set(slotId, scene)
        return { slotId }
      },
      restore: async (slotId) => {
        const target = savedSlots.get(slotId)
        if (!target)
          throw new Error(`Unknown slot ${slotId}`)
        scene = target
        return { observation: makeObs() }
      },
    }

    let callIdx = 0
    const scriptedOutputs = [
      JSON.stringify({
        mode: 'tool_call',
        capability: 'session.checkpoint',
        input: { label: 'crossroads' },
        rationale: 'Save branch checkpoint before testing fog door.',
      }),
      JSON.stringify({
        mode: 'act',
        action: { op: 'click', ref: 'e3' },
        goalStatus: 'in_progress',
        rationale: 'Explore fog door choice.',
      }),
      JSON.stringify({
        mode: 'tool_call',
        capability: 'session.restore',
        input: { slotId: 'cp-1-crossroads' },
        rationale: 'Bad end reached; restore crossroads checkpoint.',
      }),
      JSON.stringify({
        mode: 'act',
        action: { op: 'click', ref: 'e2' },
        goalStatus: 'in_progress',
        rationale: 'Now select Star River Sanctuary true ending choice.',
      }),
    ]

    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        const out = scriptedOutputs[Math.min(callIdx++, scriptedOutputs.length - 1)]!
        return {
          requestId: inv.requestId,
          adapterId: 'scripted',
          model: 'scripted',
          output: out,
          latencyMs: 5,
        }
      },
    }

    const result = await runAtomicGameAgentSession({
      profile: canvasVnSuite,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 6,
      tuning: { ...DEFAULT_RUNTIME_TUNING, promptMode: 'v3.0' },
      runPolicy: {
        knowledge: 'none',
        checkpoint: 'exploration',
        crossEpisodeMemory: 'off',
        humanEscalation: 'off',
      },
    })

    expect(result.outcome).toBe('win')
    expect(result.assistedByRestore).toBe(true)
    expect(result.checkpointsSaved).toBe(1)
    expect(result.restoresUsed).toBe(1)
    expect(result.illegalActionLoops).toBe(0)
  })

  it('handles op="type" without ref in createPlaywrightAtomicSurfaceDriver: rejects >=2 ambiguous inputs, fills sole textbox (auto-submitting 0-button terminals), and types via keyboard on Canvas/focused inputs', async () => {
    const mockProfile: GameValidationProfile = {
      profileId: 'pw-type-test',
      gameId: 'pw_type_game',
      displayName: 'Playwright Type Test',
      entryUrl: 'https://mock.local/type',
      goal: 'Test type input handling.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const buildMockPage = (opts: {
      elements: AtomicUiElement[]
      activeIsEditable: boolean
      hasCanvas?: boolean
    }) => {
      const filledBySelector: Array<{ selector: string, value: string }> = []
      const keyboardTyped: string[] = []
      const keyboardPressed: string[] = []
      let domMutationSeq = 0

      const makeLocator = (selector: string): WebLocator => {
        const loc: WebLocator = {
          first: () => loc,
          count: async () => 1,
          isVisible: async () => true,
          isEnabled: async () => true,
          scrollIntoViewIfNeeded: async () => undefined,
          click: async () => undefined,
          dblclick: async () => undefined,
          hover: async () => undefined,
          fill: async (val: string) => {
            filledBySelector.push({ selector, value: val })
            domMutationSeq += 1
          },
          selectOption: async () => [],
          textContent: async () => '',
          getAttribute: async () => null,
          evaluate: async () => undefined as never,
        }
        return loc
      }

      const page: WebPage = {
        addInitScript: async () => undefined,
        goto: async () => undefined,
        waitForTimeout: async () => undefined,
        evaluate: async (fn, arg) => {
          if (Array.isArray(arg)) {
            return {
              url: 'https://mock.local/type',
              title: 'Type Test',
              hasCanvas: Boolean(opts.hasCanvas),
              canvasDigest: opts.hasCanvas ? `deadbeef-${domMutationSeq}` : '',
              hasActiveDialog: false,
              visibleTextBlocks: [{ region: 'main', text: `Room prompt #${domMutationSeq}` }],
              elements: opts.elements,
            } as never
          }
          if (arg && typeof arg === 'object' && '__verifyLiveRef' in (arg as Record<string, unknown>)) {
            const refId = (arg as { refId: string }).refId
            const found = opts.elements.find(e => e.ref === refId)
            if (!found)
              return null as never
            return {
              __liveElementIdentity: true as const,
              explicitRole: null,
              isButtonInput: false,
              role: found.role,
              tag: found.tag,
              name: found.name,
              ariaLabel: '',
              ariaDescription: '',
              textContent: '',
              titleText: '',
              inputValue: '',
              disabled: Boolean(found.disabled),
              inDialog: Boolean(found.inDialog),
              bbox: found.bbox,
            } as never
          }
          return opts.activeIsEditable as never
        },
        locator: (sel: string) => makeLocator(sel),
        keyboard: {
          press: async (k: string) => {
            keyboardPressed.push(k)
            domMutationSeq += 1
          },
          type: async (txt: string) => {
            keyboardTyped.push(txt)
            domMutationSeq += 1
          },
        },
        mouse: {
          move: async () => undefined,
          click: async () => undefined,
          dblclick: async () => undefined,
          down: async () => undefined,
          up: async () => undefined,
          wheel: async () => undefined,
        },
        screenshot: async () => Buffer.alloc(0),
      }

      return { page, filledBySelector, keyboardTyped, keyboardPressed }
    }

    const mkInput = (ref: string, name: string): AtomicUiElement => ({
      ref,
      source: 'dom',
      role: 'textbox',
      tag: 'input',
      name,
      disabled: false,
      bbox: { x: 10, y: 400, width: 500, height: 36 },
    })

    // Case 1: >= 2 enabled textboxes and activeElement is NOT editable -> fails closed with dom:type_ambiguous_missing_ref
    const multiHarness = buildMockPage({
      elements: [mkInput('e1', 'Username'), mkInput('e2', 'Password')],
      activeIsEditable: false,
    })
    const multiDriver = await createPlaywrightAtomicSurfaceDriver({ page: multiHarness.page, profile: mockProfile })
    await multiDriver.observe()
    const ambigRes = await multiDriver.executeAction({ action: { op: 'type', text: 'secret' } })
    expect(ambigRes.dispatched).toBe(false)
    expect(ambigRes.evidenceRefs).toContain('dom:type_ambiguous_missing_ref')
    expect(multiHarness.filledBySelector).toHaveLength(0)
    expect(multiHarness.keyboardTyped).toHaveLength(0)

    // Case 2a: 1 sole textbox with 0 buttons on page (Parser IF / terminal) -> fills sole textbox AND implicitly presses Enter when submit is omitted
    const soleTerminal = buildMockPage({
      elements: [mkInput('e1', 'Command input')],
      activeIsEditable: false,
    })
    const soleTerminalDriver = await createPlaywrightAtomicSurfaceDriver({ page: soleTerminal.page, profile: mockProfile })
    await soleTerminalDriver.observe()
    const termRes = await soleTerminalDriver.executeAction({ action: { op: 'type', text: 'go east' } })
    expect(termRes.dispatched).toBe(true)
    expect(soleTerminal.filledBySelector).toEqual([{ selector: '[data-airi-ref="e1"]', value: 'go east' }])
    expect(soleTerminal.keyboardPressed).toEqual(['Enter'])

    // Case 2b: 1 sole textbox PLUS an action button on page -> fills sole textbox WITHOUT pressing Enter when submit is omitted
    const formWithBtn = buildMockPage({
      elements: [
        mkInput('e1', 'Nickname'),
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Create Table', disabled: false, bbox: { x: 10, y: 460, width: 140, height: 40 } },
      ],
      activeIsEditable: false,
    })
    const formDriver = await createPlaywrightAtomicSurfaceDriver({ page: formWithBtn.page, profile: mockProfile })
    await formDriver.observe()
    const formRes = await formDriver.executeAction({ action: { op: 'type', text: 'AIRI' } })
    expect(formRes.dispatched).toBe(true)
    expect(formWithBtn.filledBySelector).toEqual([{ selector: '[data-airi-ref="e1"]', value: 'AIRI' }])
    expect(formWithBtn.keyboardPressed).toEqual([])

    // Case 3: 0 DOM inputs (Canvas/WebGL surface) -> dispatches page.keyboard.type(text)
    const canvasHarness = buildMockPage({
      elements: [{ ref: 'e1', source: 'dom', role: 'canvas', tag: 'canvas', name: 'game-canvas', disabled: false, bbox: { x: 0, y: 0, width: 800, height: 600 } }],
      activeIsEditable: false,
      hasCanvas: true,
    })
    const canvasDriver = await createPlaywrightAtomicSurfaceDriver({ page: canvasHarness.page, profile: mockProfile })
    await canvasDriver.observe()
    const canvasRes = await canvasDriver.executeAction({ action: { op: 'type', text: '7394', submit: true } })
    expect(canvasRes.dispatched).toBe(true)
    expect(canvasHarness.keyboardTyped).toEqual(['7394'])
    expect(canvasHarness.keyboardPressed).toEqual(['Enter'])
  })
})
