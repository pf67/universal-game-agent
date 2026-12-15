import type {
  AtomicActionExecutionResult,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiElement,
  GameValidationProfile,
} from '../contracts/surface'

import {
  actionMatchesForbiddenPattern,
  computeAtomicUiDiff,
  computeGenericTextDigest,
  findForbiddenPatternMatch,
} from '../contracts/surface'

function mkEl(
  ref: string,
  role: string,
  name: string,
  opts: Partial<AtomicUiElement> = {},
): AtomicUiElement {
  return {
    ref,
    role,
    tag: opts.tag ?? (role === 'canvas' ? 'canvas' : 'button'),
    name,
    description: opts.description,
    value: opts.value,
    options: opts.options,
    checked: opts.checked,
    pressed: opts.pressed,
    expanded: opts.expanded,
    disabled: opts.disabled ?? false,
    bbox: opts.bbox ?? { x: 40, y: 40, width: 120, height: 36 },
    regionHint: opts.regionHint,
    inDialog: opts.inDialog ?? false,
  }
}

function buildObs(
  seq: number,
  params: {
    elements: AtomicUiElement[]
    visibleTextBlocks: Array<{ region: string, text: string }>
    hasCanvas?: boolean
    hasActiveDialog?: boolean
    url?: string
    title?: string
    screenshotBase64?: string
  },
  prev?: AtomicSurfaceObservation,
): AtomicSurfaceObservation {
  const hashInput = JSON.stringify({
    e: params.elements.map(el => [el.role, el.name, el.disabled, el.value, el.inDialog]),
    t: params.visibleTextBlocks,
    d: Boolean(params.hasActiveDialog),
    c: Boolean(params.hasCanvas),
  })
  const surfaceHash = computeGenericTextDigest(hashInput)
  const obs: AtomicSurfaceObservation = {
    observationId: `mock-obs-${seq}-${surfaceHash}`,
    surfaceHash,
    url: params.url ?? 'https://mock.local/',
    title: params.title ?? 'Mock Game',
    viewport: { width: 1280, height: 800 },
    hasCanvas: Boolean(params.hasCanvas),
    hasActiveDialog: Boolean(params.hasActiveDialog),
    visibleTextBlocks: params.visibleTextBlocks,
    elements: params.elements,
    screenshotBase64: params.screenshotBase64,
    capturedAt: '2026-12-08T00:00:00.000Z',
    evidenceRefs: [`mock:obs:${seq}`],
  }
  obs.diffFromPrevious = computeAtomicUiDiff(prev, obs)
  return obs
}

export function createMockCardArenaAtomicProfile(): GameValidationProfile {
  return {
    profileId: 'mock-card-arena-atomic-v1',
    gameId: 'mock_card_arena',
    displayName: 'Mock Multi-Zone Card Arena',
    entryUrl: 'https://mock-card-arena.local/',
    goal: 'Enter Practice Bot mode, build resources when helpful, deploy units across contested zones to reach 4 points, and advance yield/pass singleton phases cleanly.',
    safetyPolicy: {
      forbiddenTextPatterns: ['Find Ranked Opponent'],
    },
    evaluator: {
      scorePatterns: {
        mine: 'AllyScore\\s+(\\d+)\\s*/\\s*(\\d+)',
        opponent: 'BotScore\\s+(\\d+)\\s*/\\s*(\\d+)',
      },
      terminalPatterns: {
        win: ['Match Result: Ally Victory'],
        loss: ['Match Result: Bot Victory'],
      },
    },
  }
}

export function createMockCardArenaAtomicSurface(options: {
  targetScore?: number
  injectScreenshotMutationOnStep?: number
} = {}): AtomicSurfaceDriver {
  const target = options.targetScore ?? 4
  let stage: 'lobby' | 'setup' | 'board' | 'targeting' | 'response_window' | 'ended' = 'lobby'
  let allyScore = 0
  let botScore = 0
  let round = 1
  let energy = 1
  let maxEnergy = 1
  let zoneAlpha = 0
  let zoneBeta = 0
  let yieldChain = 0
  let seq = 0
  let shotCallCount = 0
  let prevObs: AtomicSurfaceObservation | undefined

  const renderState = () => {
    const blocks: Array<{ region: string, text: string }> = [
      { region: 'status', text: `AllyScore ${allyScore}/${target} | BotScore ${botScore}/${target} | Round ${round} | Energy ${energy}/${maxEnergy}` },
      { region: 'zones', text: `ZoneAlpha Power=${zoneAlpha} | ZoneBeta Power=${zoneBeta}` },
    ]
    const elements: AtomicUiElement[] = []
    let hasActiveDialog = false

    if (stage === 'lobby') {
      blocks.push({ region: 'main', text: 'Select mode to play.' })
      elements.push(
        mkEl('e1', 'button', 'Practice Bot 1v1'),
        mkEl('e2', 'button', 'Find Ranked Opponent'),
        mkEl('e3', 'button', 'Rules Overview'),
      )
    }
    else if (stage === 'setup') {
      hasActiveDialog = true
      blocks.push({ region: 'dialog', text: 'Bot Match Setup' })
      elements.push(mkEl('e1', 'button', 'Launch Match', { inDialog: true }))
    }
    else if (stage === 'targeting') {
      blocks.push({ region: 'panel', text: 'Pick destination zone for Tactical Unit.' })
      elements.push(
        mkEl('e1', 'button', 'Deploy Zone Alpha', { regionHint: 'panel' }),
        mkEl('e2', 'button', 'Deploy Zone Beta', { regionHint: 'panel' }),
        mkEl('e3', 'button', 'Back Out', { regionHint: 'panel' }),
      )
    }
    else if (stage === 'response_window') {
      blocks.push({ region: 'status', text: `Opponent window pending reaction (${yieldChain + 1}/2).` })
      elements.push(mkEl('e1', 'button', 'Yield Turn'))
    }
    else if (stage === 'board') {
      if (energy >= 1) {
        elements.push(
          mkEl('e1', 'button', 'Play Tactical Unit'),
          mkEl('e2', 'button', 'Build Energy Node'),
          mkEl('e3', 'button', 'Idle Inspect'),
          mkEl('e4', 'button', 'Inspect Deck'),
          mkEl('e5', 'button', 'Inspect Discard'),
          mkEl('e6', 'button', 'Yield Turn'),
        )
      }
      else {
        elements.push(mkEl('e1', 'button', 'Yield Turn'))
      }
    }
    else if (stage === 'ended') {
      blocks.push({
        region: 'status',
        text: allyScore >= target ? 'Match Result: Ally Victory' : 'Match Result: Bot Victory',
      })
    }

    const obs = buildObs(++seq, { elements, visibleTextBlocks: blocks, hasActiveDialog }, prevObs)
    prevObs = obs
    return obs
  }

  return {
    capabilities: {
      clockModel: 'turn_based_dom',
      inputModes: ['dom_ref', 'pointer_xy', 'keyboard'],
      supportsRegionScreenshot: false,
      supportsOcr: false,
    },
    observe: async () => renderState(),
    captureScreenshot: async () => {
      shotCallCount += 1
      if (options.injectScreenshotMutationOnStep && shotCallCount === options.injectScreenshotMutationOnStep) {
        round += 1
      }
      return { path: `mock-card-${shotCallCount}.png`, base64: 'bW9jay1wbmd=' }
    },
    executeAction: async ({ action, forbiddenTextPatterns }): Promise<AtomicActionExecutionResult> => {
      const current = prevObs ?? renderState()
      const blocked = actionMatchesForbiddenPattern(action, current.elements, forbiddenTextPatterns ?? [])
      if (blocked) {
        return {
          dispatched: false,
          actionSummary: `blocked:${blocked}`,
          blockedByPolicy: blocked,
          unexpectedEffects: ['forbidden_control_blocked'],
          afterObservation: current,
          evidenceRefs: ['mock:blocked'],
        }
      }

      if (action.op !== 'click' || !action.ref) {
        return {
          dispatched: true,
          actionSummary: action.op,
          afterObservation: renderState(),
          evidenceRefs: ['mock:noop'],
        }
      }

      const el = current.elements.find(item => item.ref === action.ref)
      const label = el?.name ?? ''

      if (stage === 'lobby' && label === 'Practice Bot 1v1') {
        stage = 'setup'
      }
      else if (stage === 'setup' && label === 'Launch Match') {
        stage = 'board'
      }
      else if (stage === 'board' && label === 'Play Tactical Unit') {
        stage = 'targeting'
      }
      else if (stage === 'board' && label === 'Build Energy Node') {
        energy -= 1
        maxEnergy += 1
        stage = 'response_window'
      }
      else if (stage === 'targeting' && (label === 'Deploy Zone Alpha' || label === 'Deploy Zone Beta')) {
        energy -= 1
        if (label === 'Deploy Zone Alpha')
          zoneAlpha += 2
        else
          zoneBeta += 2
        allyScore = Math.min(target, zoneAlpha + zoneBeta)
        stage = allyScore >= target ? 'ended' : 'response_window'
      }
      else if (stage === 'targeting' && label === 'Back Out') {
        stage = 'board'
      }
      else if ((stage === 'response_window' || stage === 'board') && label === 'Yield Turn') {
        yieldChain += 1
        if (yieldChain >= 2) {
          round += 1
          maxEnergy = Math.min(3, maxEnergy + 1)
          energy = maxEnergy
          yieldChain = 0
          botScore = Math.min(target - 1, botScore + (round % 2))
          stage = 'board'
        }
        else {
          stage = 'response_window'
        }
      }
      else if (label === 'Idle Inspect') {
        return {
          dispatched: true,
          actionSummary: 'click Idle Inspect',
          afterObservation: current,
          evidenceRefs: ['mock:idle_inspect_no_change'],
        }
      }

      const next = renderState()
      return {
        dispatched: true,
        actionSummary: `click ${label}`,
        afterObservation: next,
        evidenceRefs: [`mock:act:${next.observationId}`],
      }
    },
  }
}

export function createMockKeyboardPuzzleAtomicProfile(): GameValidationProfile {
  return {
    profileId: 'mock-keyboard-puzzle-v1',
    gameId: 'mock_keyboard_puzzle',
    displayName: 'Mock Keyboard Grid Puzzle',
    entryUrl: 'https://mock-grid.local/',
    goal: 'Click Start Game and then press Arrow keys to merge grid tiles until Score reaches 128. Never click Reset Board.',
    safetyPolicy: {
      forbiddenTextPatterns: ['Reset Board'],
    },
    evaluator: {
      scorePatterns: {
        mine: 'Score:\\s*(\\d+)',
        target: 'Target:\\s*(\\d+)',
      },
      terminalPatterns: {
        win: ['Puzzle Solved'],
      },
    },
  }
}

export function createMockKeyboardPuzzleAtomicSurface(): AtomicSurfaceDriver {
  let started = false
  let score = 0
  let moves = 0
  let seq = 0
  let prevObs: AtomicSurfaceObservation | undefined

  const renderState = () => {
    const won = score >= 128
    const blocks = !started
      ? [{ region: 'title', text: 'Press Start Game then use Arrow keys. Target: 128' }]
      : [
          { region: 'hud', text: `Score: ${score} Moves: ${moves} Target: 128` },
          ...(won ? [{ region: 'banner', text: `Puzzle Solved! Score: ${score}` }] : []),
        ]
    const elements: AtomicUiElement[] = !started
      ? [
          mkEl('e1', 'button', 'Start Game'),
          mkEl('e2', 'button', 'Reset Board'),
        ]
      : [mkEl('e1', 'button', 'Reset Board')]

    const obs = buildObs(++seq, { elements, visibleTextBlocks: blocks }, prevObs)
    prevObs = obs
    return obs
  }

  return {
    capabilities: {
      clockModel: 'turn_based_dom',
      inputModes: ['dom_ref', 'keyboard'],
    },
    observe: async () => renderState(),
    executeAction: async ({ action, forbiddenTextPatterns }): Promise<AtomicActionExecutionResult> => {
      const current = prevObs ?? renderState()
      const blocked = actionMatchesForbiddenPattern(action, current.elements, forbiddenTextPatterns ?? [])
      if (blocked) {
        return {
          dispatched: false,
          actionSummary: `blocked:${blocked}`,
          blockedByPolicy: blocked,
          unexpectedEffects: ['forbidden_control_blocked'],
          afterObservation: current,
          evidenceRefs: ['mock:blocked'],
        }
      }

      if (!started && action.op === 'click' && action.ref === 'e1') {
        started = true
      }
      else if (started && action.op === 'press_key' && action.key.startsWith('Arrow')) {
        moves += 1
        score = Math.min(128, score + 32)
      }

      const next = renderState()
      return {
        dispatched: true,
        actionSummary: action.op === 'press_key' ? `press_key ${action.key}` : 'click Start Game',
        afterObservation: next,
        evidenceRefs: [`mock:grid:${next.observationId}`],
      }
    },
  }
}

export function createMockCanvasCoordinateAtomicProfile(): GameValidationProfile {
  return {
    profileId: 'mock-canvas-target-v1',
    gameId: 'mock_canvas_target',
    displayName: 'Mock Canvas Coordinate Game',
    entryUrl: 'https://mock-canvas.local/',
    goal: 'Inspect the canvas via screenshot and click target coordinates (150, 150) until Hits reach 2.',
    safetyPolicy: {
      forbiddenTextPatterns: ['Abort'],
    },
    evaluator: {
      scorePatterns: {
        mine: 'Hits:\\s*(\\d+)',
        target: 'TargetHits:\\s*(\\d+)',
      },
      terminalPatterns: {
        win: ['Canvas Victory'],
      },
    },
  }
}

export function createMockCanvasCoordinateAtomicSurface(): AtomicSurfaceDriver {
  let hits = 0
  let seq = 0
  let prevObs: AtomicSurfaceObservation | undefined

  const renderState = (withShot = false) => {
    const blocks = [
      { region: 'hud', text: `Hits: ${hits} TargetHits: 2` },
      ...(hits >= 2 ? [{ region: 'banner', text: 'Canvas Victory!' }] : []),
    ]
    const elements = [
      mkEl('e1', 'canvas', 'playfield', { bbox: { x: 0, y: 0, width: 640, height: 480 } }),
    ]
    const obs = buildObs(++seq, {
      elements,
      visibleTextBlocks: blocks,
      hasCanvas: true,
      screenshotBase64: withShot ? `Y2FudmFzLWhpdHMt${hits}` : undefined,
    }, prevObs)
    prevObs = obs
    return obs
  }

  return {
    capabilities: {
      clockModel: 'realtime',
      inputModes: ['pointer_xy'],
    },
    observe: async opts => renderState(Boolean(opts?.includeScreenshot)),
    captureScreenshot: async () => ({
      path: `canvas-hit-${hits}.png`,
      base64: `Y2FudmFzLWhpdHMt${hits}`,
    }),
    executeAction: async ({ action }): Promise<AtomicActionExecutionResult> => {
      if (action.op === 'click' && action.x !== undefined && action.y !== undefined) {
        if (action.x >= 100 && action.x <= 200 && action.y >= 100 && action.y <= 200)
          hits += 1
      }
      const next = renderState(false)
      return {
        dispatched: true,
        actionSummary: action.op === 'click' ? `click(${action.x},${action.y})` : action.op,
        afterObservation: next,
        evidenceRefs: [`mock:canvas:${next.observationId}`],
      }
    },
  }
}

export function createMockPixelGamepadAtomicProfile(): GameValidationProfile {
  return {
    profileId: 'mock-pixel-gamepad-v1',
    gameId: 'mock_pixel_gamepad',
    displayName: 'Mock Handheld Pixel Exploration',
    entryUrl: 'headless://mock-pixel/maze',
    goal: 'Navigate around obstacles, pass the doorway transition, and confirm reaching the sanctuary room.',
    safetyPolicy: {
      forbiddenTextPatterns: ['select'],
    },
    successCriteria: {
      stableFrames: 1,
      noActiveDialog: true,
      scene_reached: {
        perceptualHash: 'ffffffff0000ffff',
        minDiffFromStart: 0.3,
      },
    },
  }
}

export function createMockPixelGamepadAtomicSurface(): AtomicSurfaceDriver {
  let room: 'corridor' | 'transition' | 'sanctuary' = 'corridor'
  let posX = 0
  let posY = 1
  let frameNumber = 100
  let seq = 0
  let animTick = 0
  let transitionWaits = 0
  let prevObs: AtomicSurfaceObservation | undefined
  let cachedFrameNumber = -1

  const roomHashForState = () => {
    if (room === 'transition')
      return '0000000000000000'
    if (room === 'sanctuary')
      return 'ffffffff0000ffff'
    const base = [
      '1111aaaa1111aaaa',
      '1111aaaa2222bbbb',
      '1111aaaa3333cccc',
      '1111aaaa4444dddd',
      '1111aaaa5555eeee',
    ]
    return base[Math.min(4, posX)]!
  }

  const renderState = (pixelDiffRatio?: number): AtomicSurfaceObservation => {
    if (cachedFrameNumber === frameNumber && prevObs)
      return prevObs

    seq += 1
    animTick += 1
    const isDarkFrame = room === 'transition'
    const meanLuminance = isDarkFrame ? 2.5 : (room === 'sanctuary' ? 148 : 96)
    const obs: AtomicSurfaceObservation = {
      observationId: `mock-px-${seq}-f${frameNumber}`,
      surfaceHash: `px-${room}-${posX}-${posY}-t${animTick}`,
      surfaceMode: 'pixel',
      title: `Mock Framebuffer (${room})`,
      viewport: { width: 480, height: 320 },
      hasCanvas: false,
      hasActiveDialog: false,
      availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
      frameMetrics: {
        frameNumber,
        meanLuminance,
        isDarkFrame,
        perceptualHash: roomHashForState(),
        diffFromStart: room === 'sanctuary' ? 0.62 : (posX * 0.08),
      },
      visibleTextBlocks: [],
      elements: [],
      diffFromPrevious: prevObs
        ? {
            changed: pixelDiffRatio !== undefined ? pixelDiffRatio >= 0.005 : false,
            addedElements: [],
            removedElements: [],
            changedElements: [],
            addedTextSnippets: [],
            removedTextSnippets: [],
            screenshotChanged: true,
            pixelDiffRatio,
          }
        : undefined,
      screenshotPath: `mock-px-step-${seq}.png`,
      screenshotBase64: `bW9jay1weC0${room}-${posX}-${posY}`,
      capturedAt: '2026-12-08T00:00:00.000Z',
      evidenceRefs: [`mock:px:${frameNumber}`],
    }
    prevObs = obs
    cachedFrameNumber = frameNumber
    return obs
  }

  return {
    capabilities: {
      clockModel: 'stepped_paused',
      inputModes: ['gamepad'],
      supportsRegionScreenshot: true,
      supportsOcr: true,
    },
    observe: async () => renderState(),
    captureScreenshot: async (label, options) => ({
      path: options?.region ? `mock-zoom-${label}.png` : (prevObs?.screenshotPath ?? 'mock-px-init.png'),
      base64: options?.region ? `em9vbS0${label}` : (prevObs?.screenshotBase64 ?? 'bW9jay1weA=='),
      region: options?.region,
    }),
    readVisibleText: async (options) => {
      if (options?.region && options.region[1] >= 0.6)
        return { lines: [], rawText: '' }
      return {
        lines: [{ text: room === 'sanctuary' ? 'Sanctuary Reached' : `Room:${room}`, score: 0.98 }],
        rawText: room === 'sanctuary' ? 'Sanctuary Reached' : `Room:${room}`,
      }
    },
    executeAction: async ({ action, forbiddenTextPatterns }): Promise<AtomicActionExecutionResult> => {
      const current = renderState()
      if (action.op === 'press_key') {
        const blocked = findForbiddenPatternMatch([action.key], forbiddenTextPatterns ?? [])
        if (blocked) {
          return {
            dispatched: false,
            actionSummary: `blocked:${blocked}`,
            blockedByPolicy: blocked,
            unexpectedEffects: ['forbidden_control_blocked'],
            afterObservation: current,
            evidenceRefs: ['mock:blocked'],
          }
        }
      }

      frameNumber += 25
      let pixelDiff = 0.002

      if (action.op === 'wait') {
        if (room === 'transition') {
          transitionWaits += 1
          if (transitionWaits >= 1) {
            room = 'sanctuary'
            posX = 1
            posY = 2
            pixelDiff = 0.65
          }
        }
      }
      else if (action.op === 'press_key') {
        const k = action.key.toLowerCase()
        if (room === 'corridor') {
          if (k === 'up') {
            pixelDiff = 0.002
          }
          else if (k === 'right') {
            if (posX < 4) {
              posX += 1
              pixelDiff = 0.14
            }
            if (posX === 4) {
              room = 'transition'
              pixelDiff = 0.55
            }
          }
          else if (k === 'left') {
            if (posX > 0) {
              posX -= 1
              pixelDiff = 0.14
            }
          }
          else if (k === 'down') {
            posY = Math.min(2, posY + 1)
            pixelDiff = 0.14
          }
        }
        else if (room === 'sanctuary') {
          pixelDiff = k === 'up' ? 0.12 : 0.002
        }
      }

      const next = renderState(pixelDiff)
      return {
        dispatched: true,
        actionSummary: action.op === 'wait' ? `wait(${action.ms}ms)` : `press_key ${action.op === 'press_key' ? action.key : action.op}`,
        afterObservation: next,
        evidenceRefs: [`mock:px:${frameNumber}`],
      }
    },
  }
}
