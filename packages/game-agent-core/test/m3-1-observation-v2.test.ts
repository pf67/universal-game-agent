import type {
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiAction,
  AtomicUiElement,
  GameValidationProfile,
} from '../src'

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  buildAtomicGameAgentPrompt,
  checkActionConsequenceViolation,
  classifyAllTextConsequences,
  computeStableEntityId,
  computeTuningHash,
  createAtomicSurfaceToolAdapters,
  createPerceptionSessionCache,
  DEFAULT_COMMON_UI_LEXICON,
  extractInsertedShortBadges,
  findScopedSoleActionButton,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
  runPerceptionPipeline,
  selectHeuristicAtomicAction,
  selectZoneBudgetedElements,
} from '../src'
import { createMockPixelGamepadAtomicProfile } from '../src/testing'

const MOCK_DOM_PROFILE: GameValidationProfile = {
  profileId: 'mock-dom-m3-1',
  gameId: 'mock-dom-game',
  displayName: 'Mock DOM Game',
  entryUrl: 'https://mock.local/',
  goal: 'Complete the active strategic objective.',
  safetyPolicy: {
    forbiddenTextPatterns: ['Surrender'],
  },
}

function loadFixtureTurns(fileName: string): AtomicRawTurnRecord[] {
  const filePath = resolve(__dirname, 'fixtures', fileName)
  return readFileSync(filePath, 'utf8')
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(Boolean)
    .map(line => JSON.parse(line) as AtomicRawTurnRecord)
}

describe('m3-1 observation v2, perception providers, zone budgeting, and guardrails 1-3', () => {
  it('preserves byte-exact frozen tuningHashes for v1-sft-compat, v2-structured, and v2.2 while hashing v3.0 distinctly', () => {
    const v1Hash = computeTuningHash(resolveRuntimeTuning({ promptMode: 'v1-sft-compat' }))
    const v2DefaultHash = computeTuningHash(resolveRuntimeTuning({ promptMode: 'v2-structured' }))
    const v2DualFrameHash = computeTuningHash(resolveRuntimeTuning({
      promptMode: 'v2-structured',
      perception: { pixelTier2DualFrame: true },
    }))
    const v22DefaultHash = computeTuningHash(resolveRuntimeTuning({ promptMode: 'v2.2' }))
    const v22DualFrameHash = computeTuningHash(resolveRuntimeTuning({
      promptMode: 'v2.2',
      perception: { pixelTier2DualFrame: true },
    }))
    const v3Hash = computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.0' }))

    expect(v1Hash).toBe('rev-5dd09d13')
    expect(v2DefaultHash).toBe('rev-9a1e7367')
    expect(v2DualFrameHash).toBe('rev-0c915e54')
    expect(v22DefaultHash).toBe('rev-73518f7b')
    expect(v22DualFrameHash).toBe('rev-ffd27bd2')
    expect(v3Hash).not.toBe(v22DefaultHash)
    expect(v3Hash).not.toBe(v22DualFrameHash)
  })

  it('surfaces exclusive container badge deltas, multi-step retention, and per-region isolation on real Hegemony trace (Guardrails 1 & 2)', async () => {
    const turns = loadFixtureTurns('hegemony-match01.v2.jsonl')
    expect(turns.length).toBeGreaterThanOrEqual(12)

    const step8BeforeBadge = turns[7]!.observationBefore
    const step9BadgeAppeared = turns[8]!.observationBefore
    const step10BadgeCleared = turns[9]!.observationBefore
    const step11BeforeContest = turns[10]!.observationBefore
    const step12KyotoContested = turns[11]!.observationBefore

    const tuning = resolveRuntimeTuning({ promptMode: 'v3.0' })
    const cache = createPerceptionSessionCache()
    const mockDriver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer', 'keyboard', 'text'],
        nativeLayers: ['text', 'elements'],
      },
      observe: async () => step9BadgeAppeared,
      executeAction: async () => ({
        dispatched: true,
        actionSummary: 'noop',
        afterObservation: step9BadgeAppeared,
        evidenceRefs: [],
      }),
    }

    const p8 = await runPerceptionPipeline({
      observation: step8BeforeBadge,
      driver: mockDriver,
      tuning,
      cache,
    })
    const p9 = await runPerceptionPipeline({
      observation: step9BadgeAppeared,
      previousObservation: p8.observation,
      driver: mockDriver,
      tuning,
      cache,
    })

    const regionButtonsStep9 = p9.observation.elements.filter(el => el.name.includes('查看地区'))
    expect(regionButtonsStep9.length).toBe(3)
    for (const btn of regionButtonsStep9) {
      expect(btn.highlighted).toBe(true)
      expect(btn.containerBadgeDelta).toBeDefined()
      expect(btn.containerBadgeDelta!.some(b => b.includes('合法落点'))).toBe(true)
    }

    // Shared multi-card board/hand controls (> 3 interactive descendants) must NOT receive region badge leakage
    const unrelatedButtons = p9.observation.elements.filter(
      el => !el.name.includes('查看地区') && !el.inNavigation,
    )
    for (const other of unrelatedButtons)
      expect(other.containerBadgeDelta?.some(b => b.includes('合法落点')) ?? false).toBe(false)

    // Multi-step retention: if a follow-up sub-step (such as opening card drawer -> entering target selection)
    // keeps the badge present in C(el), `containerBadgeDelta` stays attached, and clears immediately when removed at Step 10
    const p9FollowUp = await runPerceptionPipeline({
      observation: { ...step9BadgeAppeared, observationId: 'obs-step9-substep' },
      previousObservation: p9.observation,
      driver: mockDriver,
      tuning,
      cache,
    })
    for (const btn of p9FollowUp.observation.elements.filter(el => el.name.includes('查看地区'))) {
      expect(btn.highlighted).toBe(true)
      expect(btn.containerBadgeDelta?.some(b => b.includes('合法落点'))).toBe(true)
    }

    const p10 = await runPerceptionPipeline({
      observation: step10BadgeCleared,
      previousObservation: p9FollowUp.observation,
      driver: mockDriver,
      tuning,
      cache,
    })
    for (const btn of p10.observation.elements.filter(el => el.name.includes('查看地区')))
      expect(btn.containerBadgeDelta?.some(b => b.includes('合法落点')) ?? false).toBe(false)

    // Single-region isolation: at Step 11 -> Step 12, ONLY Region 3 (Kyoto) gains "对抗中 · 调查"
    const p11 = await runPerceptionPipeline({
      observation: step11BeforeContest,
      previousObservation: p10.observation,
      driver: mockDriver,
      tuning,
      cache,
    })
    const p12 = await runPerceptionPipeline({
      observation: step12KyotoContested,
      previousObservation: p11.observation,
      driver: mockDriver,
      tuning,
      cache,
    })
    const kyotoBtn = p12.observation.elements.find(el => el.name.includes('京都'))!
    const moscowBtn = p12.observation.elements.find(el => el.name.includes('莫斯科'))!
    const nyBtn = p12.observation.elements.find(el => el.name.includes('纽约'))!
    expect(kyotoBtn.highlighted).toBe(true)
    expect(kyotoBtn.containerBadgeDelta?.some(b => b.includes('对抗中'))).toBe(true)
    expect(moscowBtn.containerBadgeDelta).toBeUndefined()
    expect(nyBtn.containerBadgeDelta).toBeUndefined()

    // Guardrail 1: In-slot v3.0 rendering + conditional tool suppression when not truncated
    const adapters = createAtomicSurfaceToolAdapters({
      driver: mockDriver,
      safetyPolicy: { forbiddenTextPatterns: [] },
      getLatestObservation: () => p9.observation,
      tuning,
    })
    const descriptors = adapters.map(a => ({
      componentId: a.manifest.componentId,
      capabilities: a.manifest.capabilities,
    }))
    const prompt = buildAtomicGameAgentPrompt({
      profile: MOCK_DOM_PROFILE,
      toolDescriptors: descriptors,
      observation: p9.observation,
      memoryDigest: '(empty)',
      scratchpad: [],
      enableThinking: false,
      stepIndex: 9,
      tuning,
    })

    expect(prompt.user).toContain('highlighted, +badge="')
    expect(prompt.user).toContain('~changed:')
    expect(prompt.user).toContain('合法落点')
    if (p9.observation.elements.filter(e => !e.disabled).length <= tuning.budgets.maxElementLinesEnabled) {
      expect(prompt.system).not.toContain('tool.ui-inspect-zone')
      expect(prompt.system).not.toContain('ui.inspect_zone')
    }
  })

  it('extractInsertedShortBadges isolates CJK and Latin short status insertions without vocabulary lists', () => {
    const prev = '地区 1 · 上海 控制权：无人 影响力 0 / 4'
    const curr = '地区 1 · 上海 合法落点 控制权：无人 影响力 0 / 4'
    expect(extractInsertedShortBadges(prev, curr, 24)).toEqual(['合法落点'])

    const latinPrev = 'Sector Alpha — Defense 2'
    const latinCurr = 'Sector Alpha — Valid Target — Defense 2'
    expect(extractInsertedShortBadges(latinPrev, latinCurr, 24)).toEqual(['Valid Target'])
  })

  it('reserves per-zone element quota so bottom controls never truncate on >42-element boards and conditionally exposes ui.inspect_zone', async () => {
    const viewport = { width: 1600, height: 1000 }
    const boardItems: AtomicUiElement[] = Array.from({ length: 44 }, (_, idx) => ({
      ref: `e${idx + 1}`,
      role: 'button',
      tag: 'button',
      name: `Board Card ${idx + 1}`,
      disabled: false,
      bbox: { x: 100 + (idx % 6) * 140, y: 180 + Math.floor(idx / 6) * 60, width: 120, height: 48 },
    }))
    const bottomButtons: AtomicUiElement[] = [
      {
        ref: 'e45',
        role: 'button',
        tag: 'button',
        name: '保留全部手牌',
        disabled: false,
        bbox: { x: 620, y: 880, width: 160, height: 48 },
      },
      {
        ref: 'e46',
        role: 'button',
        tag: 'button',
        name: '确认选择',
        disabled: false,
        bbox: { x: 810, y: 880, width: 160, height: 48 },
      },
    ]
    const allElements = [...boardItems, ...bottomButtons]
    const budgeted = selectZoneBudgetedElements({
      enabledElements: allElements,
      viewport,
      maxEnabled: 42,
      minPerZone: 4,
    })

    expect(budgeted.selected.length).toBe(42)
    expect(budgeted.selected.some(e => e.name === '保留全部手牌')).toBe(true)
    expect(budgeted.selected.some(e => e.name === '确认选择')).toBe(true)
    expect(budgeted.truncatedZones).toEqual([
      {
        zone: 'main_board',
        shownCount: 40,
        totalCount: 44,
        hiddenCount: 4,
      },
    ])

    const denseObs: AtomicSurfaceObservation = {
      observationId: 'obs-dense-1',
      surfaceHash: 'hash-dense-1',
      viewport,
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: allElements,
      capturedAt: '2026-12-11T00:00:00.000Z',
      evidenceRefs: ['test:dense'],
    }
    const tuning = resolveRuntimeTuning({ promptMode: 'v3.0' })
    const mockDriver: AtomicSurfaceDriver = {
      observe: async () => denseObs,
      executeAction: async () => ({
        dispatched: true,
        actionSummary: 'noop',
        afterObservation: denseObs,
        evidenceRefs: [],
      }),
    }
    const adapters = createAtomicSurfaceToolAdapters({
      driver: mockDriver,
      safetyPolicy: { forbiddenTextPatterns: [] },
      getLatestObservation: () => denseObs,
      tuning,
    })
    const descriptors = adapters.map(a => ({
      componentId: a.manifest.componentId,
      capabilities: a.manifest.capabilities,
    }))

    const prompt = buildAtomicGameAgentPrompt({
      profile: MOCK_DOM_PROFILE,
      toolDescriptors: descriptors,
      observation: denseObs,
      memoryDigest: '(empty)',
      scratchpad: [],
      enableThinking: false,
      stepIndex: 1,
      tuning,
    })

    expect(prompt.system).toContain('tool.ui-inspect-zone (tool.inspect:ui.inspect_zone)')
    expect(prompt.system).toContain('|ui.inspect_zone|')
    expect(prompt.user).toContain('... (+4 more enabled in zone "main_board" — call ui.inspect_zone {"zone":"main_board"})')

    const inspectZoneTool = adapters.find(a => a.manifest.componentId === 'tool.ui-inspect-zone')!
    const inspectRes = await inspectZoneTool.implementation.inspect!({
      requestId: 'req-zone-1',
      capability: 'ui.inspect_zone',
      input: { zone: 'main_board' },
      evidenceRefs: ['test:inspect-zone'],
    })
    expect(inspectRes.stateMutated).toBe(false)
    expect(inspectRes.data).toContain('Zone "main_board" (44 enabled, 0 disabled):')
    expect(inspectRes.data).toContain('e40 [button] "Board Card 40"')
  })

  it('strictly gates element-synthesis on pointer capability (0 synthetic elements on GBA gamepad, clickable OCR targets on Canvas AVG) [Guardrail 3]', async () => {
    const tuning = resolveRuntimeTuning({ promptMode: 'v3.0' })
    let gbaOcrCalls = 0
    const gbaBaseObs: AtomicSurfaceObservation = {
      observationId: 'obs-gba-1',
      surfaceHash: 'hash-gba-menu',
      surfaceMode: 'pixel',
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select'],
      frameMetrics: {
        frameNumber: 120,
        meanLuminance: 148,
        isDarkFrame: false,
        perceptualHash: '1122334455667788',
      },
      visibleTextBlocks: [],
      elements: [],
      diffFromPrevious: {
        changed: true,
        addedElements: [],
        removedElements: [],
        changedElements: [],
        addedTextSnippets: [],
        removedTextSnippets: [],
        pixelDiffRatio: 0.08,
      },
      capturedAt: '2026-12-11T00:00:00.000Z',
      evidenceRefs: ['test:gba'],
    }

    const gbaDriver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'emulator-vbam',
        clockModel: 'stepped_paused',
        inputModes: ['gamepad'],
        declaredKeys: ['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select'],
        nativeLayers: ['frame'],
        supportsOcr: true,
      },
      observe: async () => gbaBaseObs,
      readVisibleText: async () => {
        gbaOcrCalls += 1
        return {
          rawText: '图鉴\n▶ 宝可梦\n背包\n保存',
          lines: [
            { text: '图鉴', score: 0.99, box: [0.7, 0.1, 0.92, 0.2] },
            { text: '▶ 宝可梦', score: 0.98, box: [0.7, 0.24, 0.94, 0.34] },
            { text: '背包', score: 0.99, box: [0.7, 0.38, 0.92, 0.48] },
            { text: '保存', score: 0.99, box: [0.7, 0.52, 0.92, 0.62] },
          ],
        }
      },
      executeAction: async () => ({
        dispatched: true,
        actionSummary: 'press_key a',
        afterObservation: gbaBaseObs,
        evidenceRefs: [],
      }),
    }

    const gbaCache = createPerceptionSessionCache()
    const gbaPerceived1 = await runPerceptionPipeline({
      observation: gbaBaseObs,
      driver: gbaDriver,
      tuning,
      cache: gbaCache,
      placeId: 'place-001',
    })

    // Guardrail 3: Gamepad surface gets text + focus, ZERO synthesized clickable elements!
    expect(gbaOcrCalls).toBe(1)
    expect(gbaPerceived1.observation.elements).toEqual([])
    expect(gbaPerceived1.observation.layerV2?.focus?.label).toBe('宝可梦')
    expect(gbaPerceived1.observation.layerV2?.focus?.index).toBe(2)
    expect(gbaPerceived1.observation.visibleTextBlocks.length).toBeGreaterThan(0)

    // Static frame hits OCR cache with 0 additional OCR RPCs
    const gbaStaticObs: AtomicSurfaceObservation = {
      ...gbaBaseObs,
      observationId: 'obs-gba-2',
      diffFromPrevious: {
        ...gbaBaseObs.diffFromPrevious!,
        changed: false,
        pixelDiffRatio: 0.0005,
      },
    }
    const gbaPerceived2 = await runPerceptionPipeline({
      observation: gbaStaticObs,
      previousObservation: gbaPerceived1.observation,
      driver: gbaDriver,
      tuning,
      cache: gbaCache,
      placeId: 'place-001',
    })
    expect(gbaOcrCalls).toBe(1)
    expect(gbaPerceived2.trace.find(t => t.providerId === 'text-layer')?.cacheHit).toBe(true)

    // Pointer-capable pure <canvas> AVG driver DOES synthesize clickable OCR targets and translates ref -> (x, y)
    const executedDriverActions: AtomicUiAction[] = []
    const canvasObs: AtomicSurfaceObservation = {
      observationId: 'obs-avg-1',
      surfaceHash: 'hash-avg-choice-1',
      viewport: { width: 1000, height: 600 },
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [
        {
          ref: 'e1',
          role: 'canvas',
          tag: 'canvas',
          name: '',
          disabled: false,
          bbox: { x: 0, y: 0, width: 1000, height: 600 },
        },
      ],
      capturedAt: '2026-12-11T00:00:00.000Z',
      evidenceRefs: ['test:avg'],
    }

    const canvasDriver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer', 'keyboard', 'text'],
        nativeLayers: ['text', 'elements'],
        supportsOcr: true,
      },
      observe: async () => canvasObs,
      readVisibleText: async () => ({
        rawText: '向左走调查古钟\n向右走进入庭院',
        lines: [
          { text: '向左走调查古钟', score: 0.99, box: [0.3, 0.4, 0.7, 0.5] },
          { text: '向右走进入庭院', score: 0.98, box: [0.3, 0.55, 0.7, 0.65] },
        ],
      }),
      executeAction: async ({ action }) => {
        executedDriverActions.push(action)
        return {
          dispatched: true,
          actionSummary: JSON.stringify(action),
          afterObservation: { ...canvasObs, surfaceHash: 'hash-avg-choice-2' },
          evidenceRefs: ['test:avg:act'],
        }
      },
    }

    const avgResult = await runAtomicGameAgentSession({
      profile: MOCK_DOM_PROFILE,
      driver: canvasDriver,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      tuning: { promptMode: 'v3.0' },
      modelAdapter: {
        invoke: async () => ({
          text: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e2' },
            goalStatus: 'in_progress',
            rationale: 'Click first OCR-synthesized canvas choice.',
            memoryNotes: [],
          }),
          latencyMs: 12,
        }),
      },
    })

    expect(avgResult.illegalActionLoops).toBe(0)
    expect(executedDriverActions).toEqual([
      { op: 'click', x: 500, y: 270 },
    ])
    expect(avgResult.trace[0]?.perceptionTrace?.some(p => p.providerId === 'element-synthesis' && p.executed)).toBe(true)
  })

  it('assigns if-room:* sceneKey and types exploratory "look" in v3.0 heuristic fallback on Parser IF surfaces', async () => {
    const tuning = resolveRuntimeTuning({ promptMode: 'v3.0' })
    const ifObs: AtomicSurfaceObservation = {
      observationId: 'obs-if-1',
      surfaceHash: 'hash-if-1',
      viewport: { width: 1000, height: 700 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [
        { region: 'h1', text: 'Foyer of the Clocktower' },
        { region: 'main', text: 'A brass key glints on a dusty table. A locked oak door leads north.' },
      ],
      elements: [
        {
          ref: 'e1',
          role: 'textbox',
          tag: 'input',
          name: 'Enter command',
          disabled: false,
          bbox: { x: 60, y: 620, width: 880, height: 42 },
        },
      ],
      capturedAt: '2026-12-11T00:00:00.000Z',
      evidenceRefs: ['test:if'],
    }
    const mockDriver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer', 'keyboard', 'text'],
      },
      observe: async () => ifObs,
      executeAction: async () => ({
        dispatched: true,
        actionSummary: 'type look',
        afterObservation: ifObs,
        evidenceRefs: [],
      }),
    }

    const perceived = await runPerceptionPipeline({
      observation: ifObs,
      driver: mockDriver,
      tuning,
      cache: createPerceptionSessionCache(),
    })
    expect(perceived.observation.layerV2?.sceneKey).toMatch(/^if-room:/)

    const fallback = selectHeuristicAtomicAction({
      observation: perceived.observation,
      failedSignatures: [],
      recentTargets: [],
      tuning,
    })
    expect(fallback.action).toEqual({
      op: 'type',
      ref: 'e1',
      text: 'look',
      submit: true,
    })

    // Ensure pixel profile still uses gamepad keys
    const pixelProfile = createMockPixelGamepadAtomicProfile()
    expect(pixelProfile.gameId).toBeTruthy()
  })

  it('m9-1 coexistence: synthesizes OCR buttons alongside non-overlapping detector icons while pruning OCR-overlapping detector candidates', async () => {
    const tuning = resolveRuntimeTuning({ promptMode: 'v3.2' })
    const win32Obs: AtomicSurfaceObservation = {
      observationId: 'win32-mixed-m91',
      surfaceHash: 'win32-hash-m91',
      surfaceMode: 'mixed',
      url: 'win32://window/101',
      title: 'Generic Desktop Surface',
      viewport: { width: 1280, height: 720 },
      hasCanvas: true,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [
        {
          ref: 'd1',
          source: 'detector',
          role: 'button',
          tag: 'icon',
          name: 'panel-corner close/dismiss icon',
          disabled: false,
          bbox: { x: 808, y: 142, width: 38, height: 38 },
          zone: 'dialog',
          inDialog: true,
        },
        {
          ref: 'd2',
          source: 'detector',
          role: 'button',
          tag: 'icon',
          name: 'overlapping-text-noise',
          disabled: false,
          bbox: { x: 520, y: 260, width: 32, height: 32 },
          zone: 'dialog',
          inDialog: true,
        },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: ['win32:101'],
    }

    const mockWin32Driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'desktop-win32',
        clockModel: 'realtime_async',
        inputModes: ['pointer', 'keyboard'],
        supportsOcr: true,
      },
      observe: async () => win32Obs,
      readVisibleText: async () => ({
        rawText: 'Save Progress\nLoad Progress',
        lines: [
          { text: 'Save Progress', score: 0.98, box: [0.38, 0.35, 0.52, 0.41] },
          { text: 'Load Progress', score: 0.98, box: [0.38, 0.45, 0.52, 0.51] },
        ],
      }),
      executeAction: async () => ({
        dispatched: true,
        actionSummary: 'click',
        afterObservation: win32Obs,
        evidenceRefs: [],
      }),
    }

    const perceived = await runPerceptionPipeline({
      observation: win32Obs,
      driver: mockWin32Driver,
      tuning,
      cache: createPerceptionSessionCache(),
    })

    // Both OCR text buttons (`e1`, `e2`) were synthesized, overlapping `d2` (`(520,260)` inside `Save Progress` `[486..666, 252..295]`) was pruned,
    // and non-overlapping `panel-corner close/dismiss icon` remains at the end as `d1`!
    expect(perceived.observation.elements.map(e => `${e.ref}:${e.source}:${e.name}`)).toEqual([
      'e1:ocr:Save Progress',
      'e2:ocr:Load Progress',
      'd1:detector:panel-corner close/dismiss icon',
    ])

    // `P1-3`: Heuristic `source: 'detector'` icon (`top-left icon control`) MUST NEVER trigger zero-LLM `findScopedSoleActionButton`!
    const soleDetectorObs: AtomicSurfaceObservation = {
      ...win32Obs,
      elements: [
        {
          ref: 'd1',
          source: 'detector',
          role: 'button',
          tag: 'icon',
          name: 'top-left icon control',
          disabled: false,
          bbox: { x: 22, y: 24, width: 42, height: 42 },
          zone: 'hud',
        },
      ],
    }
    expect(findScopedSoleActionButton(soleDetectorObs)).toBeUndefined()

    // `P2-8`: Pre-existing `source: 'ocr'` elements (including custom `disabled: true` attributes) MUST NOT be overwritten!
    const preSynthesizedObs: AtomicSurfaceObservation = {
      ...win32Obs,
      layerV2: {
        ocrBlocks: [
          { blockId: 'ocr-1', text: 'Save Progress', zone: 'center_stage', bbox: [0.38, 0.35, 0.52, 0.41], confidence: 0.98, isNew: true },
        ],
      },
      elements: [
        {
          ref: 'e1',
          source: 'ocr',
          role: 'button',
          tag: 'canvas-ocr',
          name: 'Save Progress',
          disabled: true,
          bbox: { x: 486, y: 252, width: 180, height: 43 },
          zone: 'choices',
        },
      ],
    }
    const rePerceived = await runPerceptionPipeline({
      observation: preSynthesizedObs,
      driver: mockWin32Driver,
      tuning,
      cache: createPerceptionSessionCache(),
    })
    expect(rePerceived.observation.elements).toHaveLength(1)
    expect(rePerceived.observation.elements[0]!.disabled).toBe(true)

    // `M9-1.3 P1-3`: Multi-risk label returns all matched classes and enforces disallowed `irreversible` even when `allowRealMoney: true`
    expect(classifyAllTextConsequences('delete | purchase', DEFAULT_COMMON_UI_LEXICON)).toEqual(['real_money', 'irreversible'])
    const dualEl: AtomicUiElement = {
      ref: 'd1',
      source: 'detector',
      role: 'button',
      tag: 'icon',
      name: 'top-right icon control (delete | purchase)',
      description: 'detector:delete | purchase',
      disabled: false,
      bbox: { x: 1200, y: 20, width: 40, height: 40 },
    }
    expect(checkActionConsequenceViolation(
      { op: 'click', ref: 'd1' },
      [dualEl],
      DEFAULT_COMMON_UI_LEXICON,
      { allowRealMoney: true, allowIrreversible: false },
    )?.consequence).toBe('irreversible')

    // `M9-1.3 P2-7`: `elementSynthesisProvider` assigns distinct `entityId`s to clock-stripped OCR duplicates (`Slot (2) #i1 01:00` vs `Slot (2) #i1 02:00`)
    const clockOcrDriver: AtomicSurfaceDriver = {
      ...mockWin32Driver,
      readVisibleText: async () => ({
        rawText: 'Slot (2) #i1 01:00\nSlot (2) #i1 02:00\n01:00\n02:00',
        lines: [
          { text: 'Slot (2) #i1 01:00', score: 0.99, box: [0.10, 0.20, 0.30, 0.26] },
          { text: 'Slot (2) #i1 02:00', score: 0.99, box: [0.10, 0.30, 0.30, 0.36] },
          { text: '01:00', score: 0.99, box: [0.10, 0.40, 0.16, 0.45] },
          { text: '02:00', score: 0.99, box: [0.10, 0.47, 0.16, 0.52] },
        ],
      }),
    }
    const clockObs: AtomicSurfaceObservation = {
      ...win32Obs,
      elements: [],
    }
    const clockPerceived = await runPerceptionPipeline({
      observation: clockObs,
      driver: clockOcrDriver,
      tuning,
      cache: createPerceptionSessionCache(),
    })
    expect(clockPerceived.observation.elements).toHaveLength(4)
    expect(new Set(clockPerceived.observation.elements.map(e => e.entityId)).size).toBe(4)
    expect(new Set(clockPerceived.observation.elements.map(e => computeStableEntityId(e))).size).toBe(4)
  })
})
