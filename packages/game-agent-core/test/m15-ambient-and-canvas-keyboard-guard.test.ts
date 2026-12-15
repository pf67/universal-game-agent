import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiElement,
  GameValidationProfile,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  computeTuningHash,
  createCanonicalProgressState,
  evaluateAndRecordCanonicalProgress,
  formatCanonicalProgressAdvisory,
  getExhaustedActionsForObservation,
  isPureCanvasSurfaceObservation,
  resolveRunPolicy,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
} from '../src'

function makeAnimatedHubObs(params: {
  frame: number
  phash: string
  pixelDiffRatio?: number
  ocrTexts?: readonly string[]
  visibleTexts?: readonly { region: string, text: string }[]
  elements?: AtomicUiElement[]
  hasActiveDialog?: boolean
  surfaceMode?: 'dom' | 'mixed' | 'pixel'
  hasCanvas?: boolean
  evidenceRefs?: string[]
}): AtomicSurfaceObservation {
  const ocrTexts = params.ocrTexts ?? ['开始冒险', '继续', '选项']
  const elements: AtomicUiElement[] = params.elements ?? [
    { ref: 'e1', source: 'dom', role: 'canvas', tag: 'canvas', name: '', disabled: false, bbox: { x: 0, y: 0, width: 1280, height: 720 } },
    { ref: 'e2', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: ocrTexts[0] ?? '开始冒险', disabled: false, bbox: { x: 960, y: 540, width: 124, height: 48 } },
    { ref: 'e3', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: ocrTexts[1] ?? '继续', disabled: false, bbox: { x: 960, y: 600, width: 124, height: 48 } },
  ]
  return {
    observationId: `anim-obs-${params.frame}`,
    surfaceHash: `win32-anim-frame-${params.frame}`,
    surfaceMode: params.surfaceMode ?? 'mixed',
    viewport: { width: 1280, height: 720 },
    hasCanvas: params.hasCanvas ?? true,
    hasActiveDialog: params.hasActiveDialog ?? false,
    frameMetrics: {
      frameNumber: params.frame * 15,
      meanLuminance: 132,
      isDarkFrame: false,
      perceptualHash: params.phash,
    },
    diffFromPrevious: {
      changed: true,
      addedElements: [],
      removedElements: [],
      changedElements: [],
      addedTextSnippets: [],
      removedTextSnippets: [],
      screenshotChanged: true,
      pixelDiffRatio: params.pixelDiffRatio ?? 0.0085,
    },
    visibleTextBlocks: params.visibleTexts
      ? [...params.visibleTexts]
      : [{ region: 'screen', text: ocrTexts.join(' | ') }],
    elements,
    layerV2: {
      textSource: 'ocr',
      ocrBlocks: ocrTexts.map((text, idx) => ({
        blockId: `ocr-${idx + 1}`,
        text,
        zone: 'center_stage',
        bbox: [0.75, 0.75 + idx * 0.08, 0.85, 0.81 + idx * 0.08],
        confidence: 0.96,
        isNew: false,
      })),
    },
    capturedAt: '2026-12-15T00:00:00.000Z',
    evidenceRefs: params.evidenceRefs ?? [`frame:${params.frame}`],
  }
}

describe('m15-1: ambient background animation stagnation guard in canonical-progress', () => {
  it('detects repeated dead clicks on an ambient-animated hub despite changing surfaceHash and drifting pHash, aggregates exhausted counts, and triggers advisories', () => {
    // 64-bit hashes drifting > 3 bits every frame (simulating drifting clouds / spinning windmill / waterfall)
    const driftingPhashes = [
      '0000111122223333',
      '00001111222233ff',
      '000011112222ff00',
      '0000111122ff00ff',
      '00001111ff00ff00',
      '000011ff00ff00ff',
    ]

    let state = createCanonicalProgressState(6)
    const results = []
    for (let step = 1; step <= 5; step++) {
      const before = makeAnimatedHubObs({ frame: step, phash: driftingPhashes[step - 1]! })
      const after = makeAnimatedHubObs({ frame: step + 1, phash: driftingPhashes[step]! })
      // Slight 2-3px jitter around `(1022, 564)` on step 4 to verify proximity bucketing too
      const clickX = step === 4 ? 1025 : 1022
      const clickY = step === 4 ? 562 : 564
      const res = evaluateAndRecordCanonicalProgress(state, {
        observationBefore: before,
        observationAfter: after,
        isPixelObs: false,
        dispatched: true,
        uiChanged: true,
        actionOp: 'click',
        actionSummary: `click xy(${clickX},${clickY})`,
        actionTargetKey: `${clickX},${clickY}`,
        uniqueVisitedPlacesBefore: 1,
        uniqueVisitedPlacesAfter: 1,
        narrativeTextsBefore: step === 1 ? ['开始冒险 | 继续 | 选项'] : undefined,
        narrativeTextsAfter: [],
      })
      state = res.state
      results.push(res)
    }

    // Step 1 gets benefit of the doubt; steps 2..5 are caught as ambient animation stagnation!
    expect(results[0]?.canonicalProgress).toBe(true)
    expect(results[0]?.ambientAnimationStagnation).toBeUndefined()
    for (const r of results.slice(1)) {
      expect(r.canonicalProgress).toBe(false)
      expect(r.classification).toBe('no_surface_change')
      expect(r.ambientAnimationStagnation).toBe(true)
    }
    expect(state.consecutiveNonProgressSteps).toBe(4)

    // Exhausted-action lookup on a fresh animated frame still finds the aggregated dead click!
    const freshFrame = makeAnimatedHubObs({ frame: 99, phash: '0000ffff00ff00ff' })
    const exhausted = getExhaustedActionsForObservation(state, freshFrame, false, 2)
    expect(exhausted.exhaustedSummaries.length).toBeGreaterThanOrEqual(1)
    expect(exhausted.exhaustedSummaries[0]?.summary).toBe('click xy(1022,564)')
    expect(exhausted.exhaustedSummaries[0]?.count).toBe(4)

    const advisory = formatCanonicalProgressAdvisory(state, freshFrame)
    expect(advisory).toContain('[Progress Advisory]:')
    expect(advisory).toContain('click xy(1022,564) (4x)')
  })

  it('catches 2-point dead-click bounce loops on ambient-animated screens while allowing distinct exploration clicks', () => {
    const phashes = [
      '1111000011110000',
      '11110000111100ff',
      '111100001111ff00',
      '1111000011ff0000',
      '11110000ff000000',
    ]

    // 1. Distinct exploration clicks `(200,300) -> (400,300) -> (600,300) -> (800,300)` stay canonical_progress
    let exploreState = createCanonicalProgressState(6)
    const exploreCoords: Array<[number, number]> = [[200, 300], [400, 300], [600, 300], [800, 300]]
    for (let i = 0; i < exploreCoords.length; i++) {
      const [x, y] = exploreCoords[i]!
      const res = evaluateAndRecordCanonicalProgress(exploreState, {
        observationBefore: makeAnimatedHubObs({ frame: i + 1, phash: phashes[i]! }),
        observationAfter: makeAnimatedHubObs({ frame: i + 2, phash: phashes[i + 1]! }),
        isPixelObs: false,
        dispatched: true,
        uiChanged: true,
        actionOp: 'click',
        actionSummary: `click xy(${x},${y})`,
        actionTargetKey: `${x},${y}`,
        uniqueVisitedPlacesBefore: 1,
        uniqueVisitedPlacesAfter: 1,
      })
      exploreState = res.state
      expect(res.canonicalProgress).toBe(true)
    }

    // 2. Bounce `(1022,564) -> (900,564) -> (1022,564) -> (900,564)` catches steps 3 and 4!
    let bounceState = createCanonicalProgressState(6)
    const bounceCoords: Array<[number, number]> = [[1022, 564], [900, 564], [1022, 564], [900, 564]]
    const bounceRes = []
    for (let i = 0; i < bounceCoords.length; i++) {
      const [x, y] = bounceCoords[i]!
      const res = evaluateAndRecordCanonicalProgress(bounceState, {
        observationBefore: makeAnimatedHubObs({ frame: i + 1, phash: phashes[i]! }),
        observationAfter: makeAnimatedHubObs({ frame: i + 2, phash: phashes[i + 1]! }),
        isPixelObs: false,
        dispatched: true,
        uiChanged: true,
        actionOp: 'click',
        actionSummary: `click xy(${x},${y})`,
        actionTargetKey: `${x},${y}`,
        uniqueVisitedPlacesBefore: 1,
        uniqueVisitedPlacesAfter: 1,
      })
      bounceState = res.state
      bounceRes.push(res)
    }
    expect(bounceRes[0]?.canonicalProgress).toBe(true)
    expect(bounceRes[1]?.canonicalProgress).toBe(true)
    expect(bounceRes[2]?.canonicalProgress).toBe(false)
    expect(bounceRes[2]?.ambientAnimationStagnation).toBe(true)
    expect(bounceRes[3]?.canonicalProgress).toBe(false)
    expect(bounceRes[3]?.ambientAnimationStagnation).toBe(true)
  })

  it('preserves canonical_progress for legitimate repeated actions: dialogue page turns, HUD numeric changes, new buttons, score changes, and directional movement', () => {
    // 1. Repeated clicks advancing dialogue text on an animated background
    let vnState = createCanonicalProgressState(6)
    const dialogueLines = ['第一章：清晨的风吹过广场。', '主角：今天要完成巡检任务。', '向导：请先查看北侧公告板。']
    for (let i = 0; i < dialogueLines.length; i++) {
      const before = makeAnimatedHubObs({
        frame: i + 1,
        phash: `aa00bb00cc00dd0${i}`,
        ocrTexts: [i === 0 ? '序幕' : dialogueLines[i - 1]!],
        visibleTexts: [{ region: 'bottom_dialog', text: i === 0 ? '序幕' : dialogueLines[i - 1]! }],
      })
      const after = makeAnimatedHubObs({
        frame: i + 2,
        phash: `aa00bb00cc00dd1${i}`,
        ocrTexts: [dialogueLines[i]!],
        visibleTexts: [{ region: 'bottom_dialog', text: dialogueLines[i]! }],
      })
      const res = evaluateAndRecordCanonicalProgress(vnState, {
        observationBefore: before,
        observationAfter: after,
        isPixelObs: false,
        dispatched: true,
        uiChanged: true,
        actionOp: 'click',
        actionSummary: 'click xy(640,620)',
        actionTargetKey: '640,620',
        uniqueVisitedPlacesBefore: 1,
        uniqueVisitedPlacesAfter: 1,
        narrativeTextsAfter: [dialogueLines[i]!],
      })
      vnState = res.state
      expect(res.canonicalProgress).toBe(true)
      expect(res.ambientAnimationStagnation).toBeUndefined()
    }

    // 2. Repeated clicks causing HUD numeric decrement (`Enemy HP: 100/100 -> 80/100 -> 60/100`)
    let hudState = createCanonicalProgressState(6)
    const hpSequence = ['HP: 100/100 | Gold: 50', 'HP: 80/100 | Gold: 55', 'HP: 60/100 | Gold: 60']
    for (let i = 0; i < 2; i++) {
      const before = makeAnimatedHubObs({
        frame: i + 1,
        phash: `123456780000000${i}`,
        ocrTexts: [hpSequence[i]!, 'Attack'],
        visibleTexts: [{ region: 'hud', text: hpSequence[i]! }],
      })
      const after = makeAnimatedHubObs({
        frame: i + 2,
        phash: `12345678000000f${i}`,
        ocrTexts: [hpSequence[i + 1]!, 'Attack'],
        visibleTexts: [{ region: 'hud', text: hpSequence[i + 1]! }],
      })
      const res = evaluateAndRecordCanonicalProgress(hudState, {
        observationBefore: before,
        observationAfter: after,
        isPixelObs: false,
        dispatched: true,
        uiChanged: true,
        actionOp: 'click',
        actionSummary: 'click Attack',
        actionTargetKey: 'Attack',
        uniqueVisitedPlacesBefore: 1,
        uniqueVisitedPlacesAfter: 1,
      })
      hudState = res.state
      expect(res.canonicalProgress).toBe(true)
    }

    // 3. Repeated directional movement in a pixel/canvas world with constant HUD text and genuine movement diff (`pixelDiffRatio = 0.09`)
    let moveState = createCanonicalProgressState(6)
    const movePhashes = ['1111222233334444', '11112222aaaa5555', '1111ffffbbbb6666', 'eeee0000cccc7777']
    for (let i = 0; i < 3; i++) {
      const before = makeAnimatedHubObs({
        frame: i + 1,
        phash: movePhashes[i]!,
        pixelDiffRatio: 0.09,
        surfaceMode: 'pixel',
        ocrTexts: ['HP: 100/100'],
        visibleTexts: [{ region: 'hud', text: 'HP: 100/100' }],
        elements: [],
      })
      const after = makeAnimatedHubObs({
        frame: i + 2,
        phash: movePhashes[i + 1]!,
        pixelDiffRatio: 0.09,
        surfaceMode: 'pixel',
        ocrTexts: ['HP: 100/100'],
        visibleTexts: [{ region: 'hud', text: 'HP: 100/100' }],
        elements: [],
      })
      const res = evaluateAndRecordCanonicalProgress(moveState, {
        observationBefore: before,
        observationAfter: after,
        isPixelObs: true,
        dispatched: true,
        uiChanged: true,
        actionOp: 'press_key',
        actionSummary: 'press_key right',
        actionTargetKey: 'key:right',
        uniqueVisitedPlacesBefore: 1,
        uniqueVisitedPlacesAfter: 1,
      })
      moveState = res.state
      expect(res.canonicalProgress).toBe(true)
    }

    // 4. Score change (even if text stayed identical) preserves canonical_progress
    let scoreState = createCanonicalProgressState(6)
    for (let i = 0; i < 2; i++) {
      const res = evaluateAndRecordCanonicalProgress(scoreState, {
        observationBefore: makeAnimatedHubObs({ frame: i + 1, phash: `000011112222330${i}` }),
        observationAfter: makeAnimatedHubObs({ frame: i + 2, phash: `00001111222233f${i}` }),
        isPixelObs: false,
        dispatched: true,
        uiChanged: true,
        actionOp: 'click',
        actionSummary: 'click xy(1022,564)',
        actionTargetKey: '1022,564',
        evalBefore: { isTerminal: false, objectiveScore: i },
        evalAfter: { isTerminal: false, objectiveScore: i + 1 },
        uniqueVisitedPlacesBefore: 1,
        uniqueVisitedPlacesAfter: 1,
      })
      scoreState = res.state
      expect(res.canonicalProgress).toBe(true)
    }
  })

  it('unblocks consecutiveNonProgressSteps, [Progress Advisory], and [Epistemic Advisory] in an end-to-end v3.2 session on an ambient-animated hub while keeping v3.1 silent', async () => {
    const driftingPhashes = [
      '0000111122223333',
      '00001111222233ff',
      '000011112222ff00',
      '0000111122ff00ff',
      '00001111ff00ff00',
      '000011ff00ff00ff',
      '0000ff00ff00ff00',
      '00ff00ff00ff00ff',
    ]

    const runAmbientSession = async (promptMode: 'v3.1' | 'v3.2') => {
      let frameSeq = 0
      const capturedPrompts: string[] = []
      const nextFrameObs = () => {
        const idx = frameSeq++
        return makeAnimatedHubObs({
          frame: idx + 1,
          phash: driftingPhashes[idx % driftingPhashes.length]!,
          pixelDiffRatio: 0.008,
        })
      }

      const policy = resolveRunPolicy({
        knowledge: 'none',
        checkpoint: 'recovery',
        crossEpisodeMemory: 'read_write',
        campaign: { enabled: true, maxActions: 50 },
        epistemic: {
          mode: 'on_impasse',
          capabilities: ['epistemic.consult'],
          maxConcurrentRequests: 1,
          maxRequestsPerCampaign: 4,
          escalationCooldownSteps: 6,
          allowVisualEvidence: true,
          persistVerifiedKnowledge: true,
        },
      })

      const stubMentor = {
        componentId: 'm15-ambient-mentor',
        model: 'm15-mentor',
        consult: async () => {
          throw new Error('Passive advisory test should not invoke mentor')
        },
      }

      const res = await runAtomicGameAgentSession({
        profile: {
          profileId: 'm15-ambient-hub-e2e',
          gameId: 'm15_ambient_hub_e2e',
          displayName: 'Ambient Animated Hub',
          entryUrl: 'win32://window/999',
          goal: 'Start the adventure from the hub screen.',
          safetyPolicy: { forbiddenTextPatterns: [] },
        },
        driver: {
          capabilities: {
            driverId: 'desktop-win32',
            clockModel: 'realtime_canvas',
            inputModes: ['pointer'],
            nativeLayers: ['image', 'elements'],
          },
          observe: async () => nextFrameObs(),
          executeAction: async () => ({
            dispatched: true,
            actionSummary: 'click xy(1022,564)',
            afterObservation: nextFrameObs(),
            evidenceRefs: [`ev:anim:${frameSeq}`],
          }),
        },
        modelAdapter: {
          invoke: async (inv) => {
            capturedPrompts.push((inv.input as { user: string }).user)
            return {
              requestId: inv.requestId,
              adapterId: 'mock-ambient-clicker',
              latencyMs: 1,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', x: 1022, y: 564 },
                goalStatus: 'in_progress',
                rationale: 'Click animated hub button.',
              }),
            }
          },
        },
        arm: 'airi-tiered-full',
        maxSteps: 5,
        campaignMode: true,
        runPolicy: policy,
        epistemicMentorAdapter: stubMentor,
        tuning: { promptMode },
      })

      return { res, capturedPrompts }
    }

    const v32 = await runAmbientSession('v3.2')
    // Step 1 gets benefit of doubt (`canonicalProgress: true`), steps 2..5 are caught as non-progress!
    expect(v32.res.trace[0]?.canonicalProgress).toBe(true)
    expect(v32.res.trace.slice(1).every(t => t.canonicalProgress === false)).toBe(true)
    // By step 5 (after 3 consecutive non-progress steps on steps 2, 3, 4), BOTH `[Progress Advisory]` and `[Epistemic Advisory]` are injected!
    expect(v32.capturedPrompts[4]).toContain('[Progress Advisory]:')
    expect(v32.capturedPrompts[4]).toContain('[Epistemic Advisory]')
    expect(v32.capturedPrompts[4]).toContain('epistemic.consult')

    const v31 = await runAmbientSession('v3.1')
    expect(v31.capturedPrompts.some(p => p.includes('[Progress Advisory]') || p.includes('[Epistemic Advisory]'))).toBe(false)
  })
})

describe('m15-3: pure-canvas repeated pointer click keyboard exploration guard & v1..v3.1 freeze', () => {
  it('emits generic keyboard exploration guidance in v3.2 advisory for pure-canvas keyboard-capable surfaces while staying silent on DOM or pointer-only surfaces', () => {
    const pureCanvasOcrObs = makeAnimatedHubObs({
      frame: 1,
      phash: 'aaaa1111bbbb2222',
      ocrTexts: ['确认继续'],
      elements: [
        { ref: 'e1', source: 'dom', role: 'canvas', tag: 'canvas', name: '', disabled: false, bbox: { x: 0, y: 0, width: 1280, height: 720 } },
        { ref: 'e2', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: '确认继续', disabled: false, bbox: { x: 540, y: 420, width: 200, height: 48 } },
      ],
    })
    expect(isPureCanvasSurfaceObservation(pureCanvasOcrObs)).toBe(true)

    const stagnantState = {
      ...createCanonicalProgressState(6),
      consecutiveNonProgressSteps: 3,
      consecutivePointerNoProgressSteps: 3,
    }

    const webKeyboardCaps = {
      driverId: 'web-playwright',
      clockModel: 'turn_based_dom' as const,
      inputModes: ['dom_ref', 'pointer', 'keyboard', 'text'] as ('dom_ref' | 'pointer' | 'keyboard' | 'text')[],
      nativeLayers: ['text', 'elements'] as ('text' | 'elements')[],
    }

    // 1. Pure canvas + keyboard capability + no declaredKeys -> emits cross-modal keyboard hint
    const canvasAdvisory = formatCanonicalProgressAdvisory(stagnantState, pureCanvasOcrObs, {
      capabilities: webKeyboardCaps,
    })
    expect(canvasAdvisory).toContain('[Progress Advisory]:')
    expect(canvasAdvisory).toContain('pure-canvas')
    expect(canvasAdvisory).toContain('press_key')
    expect(canvasAdvisory).toContain('ArrowDown')
    expect(canvasAdvisory).toContain('Enter')
    expect(canvasAdvisory).toContain('Space')

    // 2. Pointer-only driver (no `'keyboard'` capability) -> NO keyboard hint
    const pointerOnlyAdvisory = formatCanonicalProgressAdvisory(stagnantState, pureCanvasOcrObs, {
      capabilities: {
        driverId: 'desktop-win32',
        clockModel: 'realtime_canvas',
        inputModes: ['pointer'],
        nativeLayers: ['image', 'elements'],
      },
    })
    expect(pointerOnlyAdvisory).not.toContain('press_key')

    // 3. Mixed DOM+Canvas page with native DOM button -> NOT pure-canvas -> NO pure-canvas keyboard hint
    const domMixedObs: AtomicSurfaceObservation = {
      ...pureCanvasOcrObs,
      elements: [
        ...pureCanvasOcrObs.elements,
        { ref: 'e3', source: 'dom', role: 'button', tag: 'button', name: 'Native Confirm', disabled: false, bbox: { x: 540, y: 500, width: 140, height: 40 } },
      ],
    }
    expect(isPureCanvasSurfaceObservation(domMixedObs)).toBe(false)
    const domMixedAdvisory = formatCanonicalProgressAdvisory(stagnantState, domMixedObs, {
      capabilities: webKeyboardCaps,
    })
    expect(domMixedAdvisory).not.toContain('pure-canvas')
  })

  it('guides and nudges v3.2 sessions from dead OCR clicks to keyboard probes on pure-canvas popups while keeping v1..v3.1 prompts and tuning hashes byte-frozen', async () => {
    // Verify frozen RuntimeTuning hashes across v1..v3.1
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v1-sft-compat' }))).toBe('rev-5dd09d13')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v2.2', perception: { pixelTier2DualFrame: true } }))).toBe('rev-ffd27bd2')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.0' }))).toBe('rev-d52a4580')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1' }))).toBe('rev-dd563470')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1', perception: { pixelTier2DualFrame: true } }))).toBe('rev-9837959b')

    const runSession = async (promptMode: 'v1-sft-compat' | 'v3.1' | 'v3.2', maxSteps: number) => {
      let dismissedByKeyboard = false
      const capturedUserPrompts: string[] = []
      const executedOps: string[] = []

      const makeObs = (): AtomicSurfaceObservation => ({
        observationId: dismissedByKeyboard ? 'canvas-advanced' : 'canvas-modal-stuck',
        surfaceHash: dismissedByKeyboard ? 'canvas-hash-advanced' : 'canvas-hash-stuck',
        surfaceMode: 'dom',
        viewport: { width: 1280, height: 720 },
        hasCanvas: true,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'screen', text: dismissedByKeyboard ? 'Stage Entered' : 'Modal Prompt: Press Confirm' }],
        elements: dismissedByKeyboard
          ? [
              { ref: 'e1', source: 'dom', role: 'canvas', tag: 'canvas', name: '', disabled: false, bbox: { x: 0, y: 0, width: 1280, height: 720 } },
            ]
          : [
              { ref: 'e1', source: 'dom', role: 'canvas', tag: 'canvas', name: '', disabled: false, bbox: { x: 0, y: 0, width: 1280, height: 720 } },
              { ref: 'e2', source: 'ocr', role: 'button', tag: 'canvas-ocr', name: 'Confirm', disabled: false, bbox: { x: 560, y: 420, width: 160, height: 48 } },
            ],
        capturedAt: '2026-12-15T00:00:00.000Z',
        evidenceRefs: ['dom:canvas-modal'],
      })

      const driver: AtomicSurfaceDriver = {
        capabilities: {
          driverId: 'web-playwright',
          clockModel: 'turn_based_dom',
          inputModes: ['dom_ref', 'pointer', 'keyboard', 'text'],
          nativeLayers: ['text', 'elements'],
        },
        observe: async () => makeObs(),
        executeAction: async ({ action }) => {
          executedOps.push(action.op === 'press_key' ? `press_key:${action.key}` : action.op)
          if (action.op === 'press_key')
            dismissedByKeyboard = true
          return {
            dispatched: true,
            actionSummary: action.op === 'press_key' ? `press_key ${action.key}` : 'click Confirm',
            afterObservation: makeObs(),
            evidenceRefs: [],
          }
        },
      }

      const modelAdapter: AgentModelAdapter = {
        invoke: async (inv) => {
          capturedUserPrompts.push((inv.input as { user: string }).user)
          return {
            requestId: inv.requestId,
            adapterId: 'stubborn-ocr-clicker',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e2' },
              goalStatus: 'in_progress',
              rationale: 'Click OCR Confirm button.',
            }),
          }
        },
      }

      const profile: GameValidationProfile = {
        profileId: 'm15-pure-canvas-kb',
        gameId: 'm15_pure_canvas_kb',
        displayName: 'Pure Canvas Keyboard Modal Test',
        entryUrl: 'http://localhost:5173/canvas',
        goal: 'Dismiss modal and enter stage.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      }

      const result = await runAtomicGameAgentSession({
        profile,
        driver,
        modelAdapter,
        arm: 'airi-tiered-full',
        maxSteps,
        tuning: { promptMode },
      })

      return { result, capturedUserPrompts, executedOps }
    }

    // v3.2: step 4 receives keyboard probe advisory; step 7 state-local nudge breaks out via keyboard `press_key`!
    const v32 = await runSession('v3.2', 7)
    expect(v32.capturedUserPrompts[0]).not.toContain('pure-canvas')
    expect(v32.capturedUserPrompts[3]).toContain('[Progress Advisory]:')
    expect(v32.capturedUserPrompts[3]).toContain('pure-canvas')
    expect(v32.capturedUserPrompts[3]).toContain('ArrowDown')
    expect(v32.capturedUserPrompts[3]).toContain('Enter')
    expect(v32.executedOps.some(op => op.startsWith('press_key:'))).toBe(true)
    expect(v32.result.trace[6]?.canonicalProgress).toBe(true)

    // v3.1 & v1-sft-compat: strictly ZERO `[Progress Advisory]` or pure-canvas keyboard hint injection!
    const v31 = await runSession('v3.1', 4)
    expect(v31.capturedUserPrompts.some(p => p.includes('[Progress Advisory]') || p.includes('pure-canvas'))).toBe(false)

    const v1 = await runSession('v1-sft-compat', 4)
    expect(v1.capturedUserPrompts.some(p => p.includes('[Progress Advisory]') || p.includes('pure-canvas'))).toBe(false)
  })
})
