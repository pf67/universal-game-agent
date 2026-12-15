import type {
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiElement,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  createAtomicSurfaceToolAdapters,
  createGenericVisualPlaceMemory,
  createPerceptionSessionCache,
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_CONSEQUENCE_COMMIT_POLICY,
  DEFAULT_RUNTIME_TUNING,
  denormalizePointerPointIfOutOfViewport,
  formatPassiveVisualPlaceTopology,
  isDirectionalNavigationKey,
  isKeepableOcrLine,
  queryVisualPlaceTopology,
  recordVisualPlace,
  recordVisualPlaceActionOutcome,
  resolveImplicitSoleTextboxAction,
  runAtomicGameAgentSession,
  runPerceptionPipeline,
} from '../src'

describe('m5-r1 domain-agnostic gameplay loop fixes (P0-M5-1 .. P0-M5-3)', () => {
  it('enforces P0-M5-1: keeps single-char CJK buttons ("是"/"否") & high-confidence close symbols in text-layer + element-synthesis, and denormalizes [0..1000] VLM coords', async () => {
    expect(isKeepableOcrLine('是', 0.92)).toBe(true)
    expect(isKeepableOcrLine('否', 0.91)).toBe(true)
    expect(isKeepableOcrLine('好', 0.85)).toBe(true)
    expect(isKeepableOcrLine('×', 0.93)).toBe(true)
    expect(isKeepableOcrLine('X', 0.90)).toBe(true)
    expect(isKeepableOcrLine('X', 0.74)).toBe(false)
    expect(isKeepableOcrLine('。', 0.99)).toBe(false)
    expect(isKeepableOcrLine('-', 0.99)).toBe(false)

    // Verify `[0..1000]` VLM normalized coordinates `(418, 824)` rescale cleanly onto a `1284x724` client window
    const rescaled = denormalizePointerPointIfOutOfViewport({
      x: 418,
      y: 824,
      viewport: { width: 1284, height: 724 },
    })
    expect(rescaled.rescaled).toBe(true)
    expect(rescaled.x).toBe(Math.round((418 / 1000) * 1284))
    expect(rescaled.y).toBe(Math.round((824 / 1000) * 724))
    expect(rescaled.y).toBeLessThan(724)

    // Coordinates already inside viewport remain untouched
    const inBounds = denormalizePointerPointIfOutOfViewport({
      x: 603,
      y: 282,
      viewport: { width: 1284, height: 724 },
    })
    expect(inBounds).toEqual({ x: 603, y: 282, rescaled: false })

    // Verify end-to-end `text-layer` -> `element-synthesis` produces clickable `e1`/`e2`/`e3` for `返回标题吗？` / `是` / `否`
    const obs: AtomicSurfaceObservation = {
      observationId: 'modal-1',
      surfaceHash: 'win32-modal-hash',
      surfaceMode: 'mixed',
      viewport: { width: 1284, height: 724 },
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [],
      frameMetrics: { frameNumber: 1, meanLuminance: 65, isDarkFrame: false, perceptualHash: '1122334455667788' },
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
    }
    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'desktop-win32',
        clockModel: 'realtime_async',
        inputModes: ['pointer', 'keyboard'],
        nativeLayers: ['frame'],
        supportsOcr: true,
      },
      observe: async () => obs,
      executeAction: async () => ({ dispatched: true, actionSummary: 'click', afterObservation: obs, evidenceRefs: [] }),
      readVisibleText: async () => ({
        rawText: '返回标题吗？\n是\n否',
        lines: [
          { text: '返回标题吗？', score: 0.96, box: [0.42, 0.31, 0.58, 0.36] },
          { text: '是', score: 0.94, box: [0.43, 0.38, 0.46, 0.42] },
          { text: '否', score: 0.95, box: [0.58, 0.38, 0.61, 0.42] },
          { text: '·', score: 0.98, box: [0.1, 0.1, 0.11, 0.11] },
        ],
      }),
    }

    const perceived = await runPerceptionPipeline({
      observation: obs,
      driver,
      tuning: { ...DEFAULT_RUNTIME_TUNING, promptMode: 'v3.1' },
      cache: createPerceptionSessionCache(),
    })
    const names = perceived.observation.elements.map(el => el.name)
    expect(names).toContain('是')
    expect(names).toContain('否')
    expect(names).not.toContain('·')
  })

  it('enforces P0-M5-2: excludes forbiddenTextPatterns and consequencePolicy controls from UnifiedStateGraph candidateActions in v3.1 autonomous mode', async () => {
    const obs: AtomicSurfaceObservation = {
      observationId: 'avg-scene-1',
      surfaceHash: 'win32-prologue-1',
      surfaceMode: 'mixed',
      viewport: { width: 1284, height: 724 },
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'bottom_dialog', text: '微暗的空间中，漂浮着立方体结晶块样的奇妙物体。' }],
      elements: [
        { ref: 'e1', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: '微暗的空间中，漂浮着立方体结晶块样的奇妙物体。', disabled: false, bbox: { x: 220, y: 580, width: 520, height: 36 } },
        { ref: 'e2', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: 'Save', disabled: false, bbox: { x: 910, y: 685, width: 48, height: 24 } },
        { ref: 'e3', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: 'Load', disabled: false, bbox: { x: 980, y: 685, width: 48, height: 24 } },
        { ref: 'e4', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: 'System', disabled: false, bbox: { x: 1140, y: 685, width: 64, height: 24 } },
        { ref: 'e5', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: 'TITLE', disabled: false, bbox: { x: 1030, y: 685, width: 56, height: 24 } },
        { ref: 'e6', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: 'END', disabled: false, bbox: { x: 1210, y: 685, width: 48, height: 24 } },
      ],
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
    }

    let capturedPrompt = ''
    const res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'avg-policy-filter',
        gameId: 'avg_policy_test',
        displayName: 'AVG Policy Filter Test',
        entryUrl: 'win32://standalone/avg',
        goalMode: 'autonomous',
        goal: 'Explore story freely.',
        safetyPolicy: {
          forbiddenTextPatterns: ['Save', 'Load', 'System', 'TITLE', 'END', '返回标题', '退出游戏'],
        },
      },
      driver: {
        capabilities: {
          driverId: 'desktop-win32',
          clockModel: 'realtime_async',
          inputModes: ['pointer', 'keyboard'],
          nativeLayers: ['frame'],
        },
        observe: async () => structuredClone(obs),
        executeAction: async () => ({
          dispatched: true,
          actionSummary: 'click',
          afterObservation: structuredClone(obs),
          evidenceRefs: [],
        }),
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      tuning: { promptMode: 'v3.1' },
      modelAdapter: {
        invoke: async (inv) => {
          capturedPrompt = (inv.input as { user: string }).user
          return {
            requestId: inv.requestId,
            adapterId: 'mock',
            model: 'mock',
            latencyMs: 1,
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Advance dialogue.' }),
          }
        },
      },
    })

    const sceneNodes = Object.values(res.stateGraphSnapshot?.nodes ?? {})
    expect(sceneNodes.length).toBe(1)
    expect(sceneNodes[0]!.candidateActions).toEqual(['click 微暗的空间中，漂浮着立方体结晶块样的奇妙物体。'])
    expect(capturedPrompt).not.toContain('click System')
    expect(capturedPrompt).not.toContain('click TITLE')
    expect(capturedPrompt).not.toContain('click END')
  })

  it('enforces P0-M5-3: decouples VisualPlaceMemory spatial topology from non-directional keys ("a") & dialogue overlays, and requires unchanged >= 2 before marking a direction blocked', async () => {
    const gbaKeys = ['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select']
    expect(isDirectionalNavigationKey('up', gbaKeys)).toBe(true)
    expect(isDirectionalNavigationKey('left', gbaKeys)).toBe(true)
    expect(isDirectionalNavigationKey('a', gbaKeys)).toBe(false)
    expect(isDirectionalNavigationKey('b', gbaKeys)).toBe(false)
    expect(isDirectionalNavigationKey('start', gbaKeys)).toBe(false)
    // WASD keyboard layout treats `a` and `d` as directional
    expect(isDirectionalNavigationKey('a', ['w', 'a', 's', 'd', 'space'])).toBe(true)

    let mem = createGenericVisualPlaceMemory()
    mem = recordVisualPlace(mem, { perceptualHash: '1111222233334444', isDarkFrame: false, meanLuminance: 100 }, 1).memory
    // Single turn-in-place (`unchanged = 1`) must NOT prematurely block `left`!
    mem = recordVisualPlaceActionOutcome(mem, 'place-001', 'left', 'unchanged')
    // Non-directional `a` even if present in snapshot must NEVER show up in `passable` or `blocked`
    mem = recordVisualPlaceActionOutcome(mem, 'place-001', 'a', 'changed')

    const afterOneTurn = queryVisualPlaceTopology(mem, {
      currentPlaceId: 'place-001',
      availableKeys: gbaKeys,
    })
    expect(afterOneTurn.blockedActions).toEqual([])
    expect(afterOneTurn.unexploredActions).toContain('left')

    const passive1 = formatPassiveVisualPlaceTopology(mem, {
      currentPlaceId: 'place-001',
      availableKeys: gbaKeys,
    })
    expect(passive1).toContain('blocked=[none]')
    expect(passive1).toContain('passable=[none]')

    // Second consecutive unchanged outcome confirms a real wall (`unchanged >= 2`)
    mem = recordVisualPlaceActionOutcome(mem, 'place-001', 'left', 'unchanged')
    const afterTwoHits = queryVisualPlaceTopology(mem, {
      currentPlaceId: 'place-001',
      availableKeys: gbaKeys,
    })
    expect(afterTwoHits.blockedActions).toEqual(['left'])

    // End-to-end session verification: opening/closing signpost dialogue with `a` or pressing `down` while dialogue is open never records spatial outcomes
    let dialogOpen = false
    let stepSeq = 0
    const makeSignObs = (): AtomicSurfaceObservation => ({
      observationId: `sign-${++stepSeq}`,
      surfaceHash: dialogOpen ? 'sign-dialog-open' : 'sign-overworld',
      surfaceMode: 'pixel',
      viewport: { width: 900, height: 624 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: gbaKeys,
      frameMetrics: {
        frameNumber: stepSeq,
        meanLuminance: 110,
        isDarkFrame: false,
        perceptualHash: dialogOpen ? 'aaaa111122223333' : '1111222233334444',
      },
      visibleTextBlocks: dialogOpen
        ? [{ region: 'bottom_dialog', text: '只有对野生的宝可梦才能用精灵球收服' }]
        : [],
      diffFromPrevious: stepSeq > 1
        ? {
            changed: true,
            addedElements: [],
            removedElements: [],
            changedElements: [],
            addedTextSnippets: [],
            removedTextSnippets: [],
            pixelDiffRatio: 0.11,
          }
        : undefined,
      elements: [],
      screenshotBase64: 'RlJBTUU=',
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
    })

    const actionsToRun = [
      { op: 'press_key', key: 'a' },
      { op: 'press_key', key: 'down' },
      { op: 'press_key', key: 'a' },
    ]
    let actIdx = 0

    const sessionRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'signpost-decouple',
        gameId: 'signpost_rpg',
        displayName: 'Signpost Decoupling Test',
        entryUrl: 'win32://standalone/rpg',
        goalMode: 'autonomous',
        goal: 'Explore area.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: {
          driverId: 'desktop-win32',
          clockModel: 'realtime_async',
          inputModes: ['gamepad'],
          declaredKeys: gbaKeys,
          nativeLayers: ['frame'],
        },
        observe: async () => makeSignObs(),
        executeAction: async ({ action }) => {
          if (action.op === 'press_key' && action.key === 'a')
            dialogOpen = !dialogOpen
          return {
            dispatched: true,
            actionSummary: action.op === 'press_key' ? `press_key ${action.key}` : action.op,
            afterObservation: makeSignObs(),
            evidenceRefs: [],
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      tuning: { promptMode: 'v3.1' },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock',
          model: 'mock',
          latencyMs: 1,
          output: JSON.stringify({
            mode: 'act',
            action: actionsToRun[Math.min(actIdx++, actionsToRun.length - 1)],
            goalStatus: 'in_progress',
            rationale: 'Test signpost dialogue.',
          }),
        }),
      },
    })

    for (const anchor of sessionRes.placeMemorySnapshot?.anchors ?? []) {
      expect(anchor.actionOutcomes?.a).toBeUndefined()
      expect(anchor.actionOutcomes?.down).toBeUndefined()
    }
  })

  it('auto-binds sole enabled non-synthesized textbox ref on op="type" without guessing on 0/>=2/disabled/ocr inputs, and enforces safety & consequence policies after binding', async () => {
    const mkEl = (overrides: Partial<AtomicUiElement> & Pick<AtomicUiElement, 'ref'>): AtomicUiElement => ({
      source: 'dom',
      role: 'textbox',
      tag: 'input',
      name: 'Command input',
      disabled: false,
      bbox: { x: 20, y: 500, width: 600, height: 40 },
      ...overrides,
    })

    // 1 enabled non-OCR textbox (even alongside enabled buttons) -> auto-binds `ref`
    const soleBound = resolveImplicitSoleTextboxAction(
      { op: 'type', text: 'go east' },
      [
        mkEl({ ref: 'e1', role: 'button', tag: 'button', name: 'Help' }),
        mkEl({ ref: 'e2', role: 'textbox', tag: 'input', name: 'Command input' }),
      ],
    )
    expect(soleBound).toEqual({ op: 'type', text: 'go east', ref: 'e2' })

    // Explicit `ref` already provided -> untouched
    expect(
      resolveImplicitSoleTextboxAction(
        { op: 'type', ref: 'e9', text: 'go east' },
        [mkEl({ ref: 'e2' })],
      ),
    ).toEqual({ op: 'type', ref: 'e9', text: 'go east' })

    // 0 textboxes -> untouched
    expect(
      resolveImplicitSoleTextboxAction(
        { op: 'type', text: 'go east' },
        [mkEl({ ref: 'e1', role: 'button', tag: 'button', name: 'Confirm' })],
      ),
    ).toEqual({ op: 'type', text: 'go east' })

    // >= 2 enabled textboxes -> untouched (never guess)
    expect(
      resolveImplicitSoleTextboxAction(
        { op: 'type', text: 'alice' },
        [
          mkEl({ ref: 'e1', name: 'Username' }),
          mkEl({ ref: 'e2', name: 'Password' }),
        ],
      ),
    ).toEqual({ op: 'type', text: 'alice' })

    // Disabled sole textbox -> untouched
    expect(
      resolveImplicitSoleTextboxAction(
        { op: 'type', text: 'go east' },
        [mkEl({ ref: 'e1', disabled: true })],
      ),
    ).toEqual({ op: 'type', text: 'go east' })

    // Synthesized OCR / detector element -> untouched
    expect(
      resolveImplicitSoleTextboxAction(
        { op: 'type', text: 'go east' },
        [mkEl({ ref: 'e1', source: 'ocr' }), mkEl({ ref: 'e2', source: 'detector' })],
      ),
    ).toEqual({ op: 'type', text: 'go east' })

    // Safety & consequence policies MUST block forbidden sole textbox even when model omits `ref`
    const forbiddenObs: AtomicSurfaceObservation = {
      observationId: 'obs-forbidden-textbox',
      surfaceHash: 'rev-forbid-1',
      viewport: { width: 1000, height: 700 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [
        mkEl({ ref: 'e1', name: 'Delete Save Slot Confirmation Input' }),
      ],
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
    }
    let driverDispatched = false
    const regs = createAtomicSurfaceToolAdapters({
      driver: {
        observe: async () => forbiddenObs,
        executeAction: async () => {
          driverDispatched = true
          return { dispatched: true, actionSummary: 'type', afterObservation: forbiddenObs, evidenceRefs: [] }
        },
      },
      safetyPolicy: {
        forbiddenTextPatterns: ['Delete Save Slot'],
      },
      consequenceLexicon: DEFAULT_COMMON_UI_LEXICON,
      consequencePolicy: DEFAULT_CONSEQUENCE_COMMIT_POLICY,
    })
    const uiAct = regs.find(r => r.manifest.componentId === 'tool.ui-act')!
    const preparedSafety = uiAct.implementation.prepare({
      transactionId: 'tx-safety-1',
      capability: 'tool.execute:ui.act',
      input: { action: { op: 'type', text: 'CONFIRM' }, observation: forbiddenObs },
      evidenceRefs: [],
    })
    const safetyReceipt = await uiAct.implementation.execute(preparedSafety)
    expect(safetyReceipt.status).toBe('failed')
    expect(safetyReceipt.message).toContain('Delete Save Slot')
    expect(driverDispatched).toBe(false)

    const consequenceObs: AtomicSurfaceObservation = {
      ...forbiddenObs,
      elements: [mkEl({ ref: 'e1', name: 'Checkout Payment Amount Input' })],
    }
    const preparedConseq = uiAct.implementation.prepare({
      transactionId: 'tx-conseq-1',
      capability: 'tool.execute:ui.act',
      input: { action: { op: 'type', text: '100' }, observation: consequenceObs },
      evidenceRefs: [],
    })
    const conseqReceipt = await uiAct.implementation.execute(preparedConseq)
    expect(conseqReceipt.status).toBe('failed')
    expect(conseqReceipt.message).toContain('real_money')
    expect(driverDispatched).toBe(false)
  })
})
