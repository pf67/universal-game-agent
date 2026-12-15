import type { AtomicSurfaceObservation, AtomicUiElement } from '../contracts/surface'

export type TacticalTempoMode
  = | 'engage_tactical_pause'
    | 'deliberate_while_paused'
    | 'emergency_fast_reflex'
    | 'resume_clock_execution'
    | 'steady_cadence'

export type TacticalTempoRoutingTier
  = | 'tier1_reflex'
    | 'tier2_fast'
    | 'tier2_deep'

export interface TacticalTempoInput {
  isPaused: boolean
  gameSpeedMultiplier?: number
  hasPauseToggle: boolean
  hasSlowTimeToggle: boolean
  enabledCandidateCount: number
  activeThreatCount: number
  imminentBreachRisk: boolean
  availableResourceUnits?: number
  minDeployableCost?: number
  consecutivePauseToggleSteps?: number
  hasReadyActiveSkill?: boolean
  hasFreeDeployableAction?: boolean
}

export interface TacticalTempoDecision {
  tempoMode: TacticalTempoMode
  recommendedRoutingTier: TacticalTempoRoutingTier
  advisoryDirective?: string
}

function clampNonNegativeInt(value: number | undefined, fallback = 0): number {
  if (typeof value !== 'number' || !Number.isFinite(value))
    return fallback
  return Math.max(0, Math.trunc(value))
}

function normalizePositiveMultiplier(value: number | undefined): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0)
    return 1
  return value
}

/**
 * Domain-agnostic real-time tactical tempo pacing policy (`M11-1` + `M11-1.1`, `I2 = 0`).
 *
 * Governs pause / slow-time engagement, deep deliberation while paused,
 * anti-pause-oscillation & 0-resource/unknown-cost deadlock prevention (`P0-2`),
 * slow-time state awareness (`P1-4`), and low-latency emergency reflex degradation.
 */
export function evaluateTacticalTempoPolicy(input: TacticalTempoInput): TacticalTempoDecision {
  const enabledCandidates = clampNonNegativeInt(input.enabledCandidateCount)
  const activeThreats = clampNonNegativeInt(input.activeThreatCount)
  const consecutiveToggles = clampNonNegativeInt(input.consecutivePauseToggleSteps)
  const speedMultiplier = normalizePositiveMultiplier(input.gameSpeedMultiplier)

  // `P0-2`: Strictly distinguish positive paid deployment budgets, explicit free actions, and ready skills.
  // Unknown (`undefined`), `NaN`, negative, or undeclared `0` costs NEVER falsely count as affordable!
  const hasValidPaidBudget = typeof input.availableResourceUnits === 'number'
    && Number.isFinite(input.availableResourceUnits)
    && typeof input.minDeployableCost === 'number'
    && Number.isFinite(input.minDeployableCost)
    && input.minDeployableCost > 0
    && input.availableResourceUnits >= input.minDeployableCost
  const canAffordDeployment = hasValidPaidBudget || input.hasFreeDeployableAction === true
  const hasReadySkill = input.hasReadyActiveSkill === true
  const hasExecutableTacticalAction = (enabledCandidates > 0 && canAffordDeployment) || hasReadySkill

  // `P1-4`: When already in slow-time (`0 < gameSpeedMultiplier < 1`), do NOT re-trigger `hasSlowTimeToggle`
  // (which would toggle speed back UP to 1x/2x!). Full `hasPauseToggle` remains eligible.
  const isAlreadySlowed = typeof input.gameSpeedMultiplier === 'number'
    && Number.isFinite(input.gameSpeedMultiplier)
    && input.gameSpeedMultiplier > 0
    && input.gameSpeedMultiplier < 1
  const canEngageSlowTime = Boolean(input.hasSlowTimeToggle) && !isAlreadySlowed
  const canEngagePauseOrSlow = Boolean(input.hasPauseToggle) || canEngageSlowTime

  const highPressure = activeThreats >= 2 || input.imminentBreachRisk

  // State A: Simulation clock is currently paused
  if (input.isPaused) {
    // `P1-02`: Never emit `resume_clock_execution` or pause-toggle directives when neither pause nor slow-time control exists!
    if (!input.hasPauseToggle && !input.hasSlowTimeToggle) {
      return {
        tempoMode: 'steady_cadence',
        recommendedRoutingTier: 'tier1_reflex',
      }
    }

    // `P0-2` Anti-deadlock invariant: unconditionally resume clock when neither deployment nor ready skill is executable
    if (!hasExecutableTacticalAction) {
      if (!input.hasPauseToggle) {
        return {
          tempoMode: 'steady_cadence',
          recommendedRoutingTier: 'tier1_reflex',
        }
      }
      return {
        tempoMode: 'resume_clock_execution',
        recommendedRoutingTier: 'tier1_reflex',
        advisoryDirective: 'Clock is paused with no affordable deployment or ready skill; resume simulation clock immediately to regenerate resources.',
      }
    }

    // Anti-pause-oscillation + deep paused deliberation
    return {
      tempoMode: 'deliberate_while_paused',
      recommendedRoutingTier: 'tier2_deep',
      advisoryDirective: consecutiveToggles >= 1
        ? 'Pause just engaged; do not toggle pause again—deliberate and commit unit placement or active skill while paused.'
        : 'Clock is paused with executable tactical options; deliberate deeply and issue placement or skill command before resuming.',
    }
  }

  // State B: Simulation clock is running
  // B1: Proactive tactical pause/slow-time before multi-candidate deliberation under high threat pressure
  if (
    canEngagePauseOrSlow
    && consecutiveToggles < 1
    && highPressure
    && enabledCandidates >= 3
    && (canAffordDeployment || hasReadySkill)
  ) {
    const controlHint = input.hasPauseToggle ? 'pause toggle' : 'slow-time toggle'
    return {
      tempoMode: 'engage_tactical_pause',
      recommendedRoutingTier: 'tier1_reflex',
      advisoryDirective: `High threat pressure (${activeThreats} threats, ${enabledCandidates} candidates); activate ${controlHint} first to deliberate without real-time breach loss.`,
    }
  }

  // B2: Imminent breach when pause/slow-time cannot be engaged (no control, already slowed, or anti-oscillation active)
  if (input.imminentBreachRisk) {
    const noPauseControlAtAll = !input.hasPauseToggle && !input.hasSlowTimeToggle
    const useReflexTier = noPauseControlAtAll && (enabledCandidates <= 2 || speedMultiplier >= 2)
    return {
      tempoMode: 'emergency_fast_reflex',
      recommendedRoutingTier: useReflexTier ? 'tier1_reflex' : 'tier2_fast',
      advisoryDirective: noPauseControlAtAll
        ? 'Imminent breach with no pause/slow-time control; execute lowest-latency defensive reaction immediately.'
        : (isAlreadySlowed && !input.hasPauseToggle
            ? 'Imminent breach while already in slow-time; do not toggle slow-time off—execute fast defensive command directly.'
            : 'Imminent breach while running; execute fast defensive response without oscillating pause state.'),
    }
  }

  // B3: Steady real-time cadence
  if (!hasExecutableTacticalAction) {
    return {
      tempoMode: 'steady_cadence',
      recommendedRoutingTier: 'tier1_reflex',
      advisoryDirective: 'Insufficient resources for deployment; maintain steady clock cadence while resources regenerate.',
    }
  }

  if (highPressure || enabledCandidates >= 3) {
    return {
      tempoMode: 'steady_cadence',
      recommendedRoutingTier: 'tier2_fast',
      advisoryDirective: isAlreadySlowed
        ? `Already in slow-time (${speedMultiplier}x) with ${enabledCandidates} candidates; maintain slow-time and issue fast tactical command.`
        : (speedMultiplier > 1
            ? `Running at ${speedMultiplier}x speed with ${enabledCandidates} candidates; use fast tactical routing.`
            : 'Maintain responsive fast tactical cadence.'),
    }
  }

  return {
    tempoMode: 'steady_cadence',
    recommendedRoutingTier: 'tier1_reflex',
  }
}

export interface ExtractedRealtimeTacticalTempoObservation extends TacticalTempoInput {
  pauseControlRef?: string
  pauseControlName?: string
  slowControlRef?: string
  slowControlName?: string
}

const REALTIME_CLOCK_HUD_RE = /\b(?:clock|sim(?:ulation)?)\s*:\s*(?:running|paused|active)\b|\bclock\b[^\n]{1,36}\bt=\d+(?:\.\d+)?s\b|\b(?:game|sim(?:ulation)?)\s+speed\s*(?::\s*)?\d+(?:\.\d+)?x\b/i
const CLOCK_PAUSED_HUD_RE = /\b(?:clock|sim(?:ulation)?)\s*:\s*paused\b|\bsimulation\s+paused\b|时钟[:：]\s*已暂停/i
const CLOCK_RUNNING_HUD_RE = /\b(?:clock|sim(?:ulation)?)\s*:\s*running\b|时钟[:：]\s*运行/i
const PAUSE_TOGGLE_CONTROL_RE = /^(?:pause|resume|unpause)(?:\s+(?:simulation|clock|time))?(?:\s*\([^()\n]{1,16}\))?$|\btactical\s+pause\b|战术暂停|(?:暂停|恢复)时钟/i
const RESUME_CONTROL_LABEL_RE = /\b(?:resume|unpause)\b|恢复时钟/i
const SLOW_TIME_CONTROL_RE = /^(?:slow[\s-]*time|bullet[\s-]*time|half[\s-]*speed|0\.5x)$|慢放|子弹时间/i
const SPEED_OR_TICK_CONTROL_RE = /^(?:toggle\s+)?speed\s+\d+(?:\.\d+)?x(?:\s+or\s+\d+(?:\.\d+)?x)?$|^step\s+tick\b/i
const SPEED_MULTIPLIER_RE = /\bclock\s*:[^()\n]{0,24}\((\d+(?:\.\d+)?)x\)|\bspeed\s*(?::\s*)?(\d+(?:\.\d+)?)x\b/i
const RESOURCE_HUD_RE = /\b(?:DP|AP|MP|EP|CP|Energy|Mana|Supply|Credits|Resources?)\s*:\s*(\d+(?:\.\d+)?)\b/i
const ELEMENT_COST_RE = /\bCost\s*(?::\s*)?(\d+(?:\.\d+)?)\b/i
const PENDING_PLACEMENT_STEP_RE = /\bdeployable\b|\bdeploy\s+facing\b|^(?:north|south|east|west)$|\bconfirm\s+placement\b/i
const READY_SKILL_CONTROL_RE = /\b(?:trigger|activate|cast|use)\b[^()\n]{1,32}\bskill\b|\bultimate\b/i
const SKILL_NOT_READY_RE = /\b(?:\d|[1-9]\d)%\)/
const BASE_HP_RE = /\b(?:Base\s*HP|Core\s*Integrity)\s*:\s*(\d+)\s*\/\s*\d+/i
const ENEMY_TOKEN_GLOBAL_RE = /\bE\d+\(\d+\)/g
const ALLIED_UNIT_TILE_RE = /\boccupied\s+by\b|\bally\s*:|\bHP\s*:\s*\d+/i
const MID_OR_CORE_LANE_TILE_RE = /\(r\d+\s*,\s*c[2-9]\)|\bTile\s+r\d+\s+c[2-9]\b/i
const RECENT_PAUSE_ACTION_RE = /\b(?:pause|resume|unpause|slow[\s-]*time)\b|战术暂停|(?:暂停|恢复)时钟/i

const NON_HUD_DIALOGUE_REGION_RE = /^(?:dialog|dialogue|narrative|story|subtitle|transcript|chat)$/i

/**
 * Returns `true` when an interactive UI control represents a pause/resume or slow-time toggle
 * across either its `name` or `description` (`P1-03`: catches buttons like `name="Time", description="Pause"`).
 */
export function isTempoToggleControlElement(
  el: Pick<AtomicUiElement, 'name' | 'description'>,
): boolean {
  const name = el.name.trim()
  const desc = (el.description ?? '').trim()
  return (
    PAUSE_TOGGLE_CONTROL_RE.test(name)
    || PAUSE_TOGGLE_CONTROL_RE.test(desc)
    || SLOW_TIME_CONTROL_RE.test(name)
    || SLOW_TIME_CONTROL_RE.test(desc)
  )
}

/**
 * Pure domain-agnostic real-time tactical tempo signal extractor (`M12-2` + `M12-2.1`, `I2 = 0`).
 *
 * Returns `undefined` (`0` tokens, `0` routing override) on all turn-based card/board games,
 * pixel RPGs, visual novels, and main menus lacking an active real-time simulation clock.
 */
export function extractRealtimeTacticalTempoObservation(params: {
  observation: AtomicSurfaceObservation
  recentActionLabels?: readonly string[]
  explicitConsecutivePauseToggleSteps?: number
}): ExtractedRealtimeTacticalTempoObservation | undefined {
  const { observation, recentActionLabels = [] } = params
  const isPixel = observation.surfaceMode
    ? observation.surfaceMode === 'pixel'
    : (observation.elements.length === 0 && Boolean(observation.availableKeys?.length))
  if (isPixel)
    return undefined

  // `P1-02`: Exclude narrative/dialogue text blocks so incidental dialogue prose like `"Clock: PAUSED"`
  // in a turn-based RPG or visual novel never masquerades as a real-time simulation clock HUD!
  const hudText = observation.visibleTextBlocks
    .filter(b => !NON_HUD_DIALOGUE_REGION_RE.test(b.region.trim()))
    .map(b => b.text)
    .join('\n')
  const hudAndBoardControls = observation.elements.filter(
    el => el.tag !== 'canvas' && el.role !== 'link' && el.tag !== 'a',
  )
  const enabledHudAndBoardControls = hudAndBoardControls.filter(el => !el.disabled)
  const nonNavElements = hudAndBoardControls.filter(
    el => !el.inNavigation && el.zone !== 'nav',
  )
  const enabledElements = nonNavElements.filter(el => !el.disabled)

  const pauseControl = enabledHudAndBoardControls.find(el =>
    PAUSE_TOGGLE_CONTROL_RE.test(el.name.trim()) || PAUSE_TOGGLE_CONTROL_RE.test((el.description ?? '').trim()),
  )
  const slowControl = enabledHudAndBoardControls.find(el =>
    SLOW_TIME_CONTROL_RE.test(el.name.trim()) || SLOW_TIME_CONTROL_RE.test((el.description ?? '').trim()),
  )
  const speedOrTickControl = enabledHudAndBoardControls.find(el =>
    SPEED_OR_TICK_CONTROL_RE.test(el.name.trim()) || SPEED_OR_TICK_CONTROL_RE.test((el.description ?? '').trim()),
  )

  const elementSummaryText = nonNavElements
    .map(el => `${el.name} ${el.description ?? ''}`.trim())
    .join('\n')
  const allText = `${hudText}\n${elementSummaryText}`

  const hasRealtimeClockHud = REALTIME_CLOCK_HUD_RE.test(hudText)
  if (!hasRealtimeClockHud && ((!pauseControl && !slowControl) || !speedOrTickControl))
    return undefined

  // `P1-02`: Without any interactive tempo control (`pauseControl`, `slowControl`, or `speedOrTickControl`),
  // require explicit live simulation tick (`t=...s`) AND live board threat tokens before treating text as a real-time HUD!
  const hasExplicitTickCounter = /\bt=\d+(?:\.\d+)?s\b/i.test(hudText)
  if (!pauseControl && !slowControl && !speedOrTickControl && !hasExplicitTickCounter)
    return undefined

  let isPaused = false
  if (CLOCK_PAUSED_HUD_RE.test(hudText)) {
    isPaused = true
  }
  else if (CLOCK_RUNNING_HUD_RE.test(hudText)) {
    isPaused = false
  }
  else if (pauseControl) {
    isPaused = RESUME_CONTROL_LABEL_RE.test(`${pauseControl.name} ${pauseControl.description ?? ''}`)
  }

  // `P1-02`: A paused state with neither pause toggle nor slow-time toggle has zero actionable tempo controls
  if (isPaused && !pauseControl && !slowControl)
    return undefined

  let gameSpeedMultiplier = 1
  const speedMatch = SPEED_MULTIPLIER_RE.exec(allText)
  const rawSpeedStr = speedMatch?.[1] ?? speedMatch?.[2]
  if (rawSpeedStr) {
    const parsedSpeed = Number.parseFloat(rawSpeedStr)
    if (Number.isFinite(parsedSpeed) && parsedSpeed > 0)
      gameSpeedMultiplier = parsedSpeed
  }

  let availableResourceUnits: number | undefined
  const resMatch = RESOURCE_HUD_RE.exec(hudText) ?? RESOURCE_HUD_RE.exec(allText)
  if (resMatch?.[1]) {
    const parsedRes = Number.parseFloat(resMatch[1])
    if (Number.isFinite(parsedRes) && parsedRes >= 0)
      availableResourceUnits = parsedRes
  }

  let minEnabledCost = Number.POSITIVE_INFINITY
  let enabledCostedCount = 0
  for (const el of enabledElements) {
    const label = `${el.name} ${el.description ?? ''}`
    const costMatch = ELEMENT_COST_RE.exec(label)
    if (costMatch?.[1]) {
      const c = Number.parseFloat(costMatch[1])
      if (Number.isFinite(c) && c > 0) {
        enabledCostedCount += 1
        if (c < minEnabledCost)
          minEnabledCost = c
      }
    }
  }
  const minDeployableCost = Number.isFinite(minEnabledCost) ? minEnabledCost : undefined

  const hasFreeDeployableAction = enabledElements.some((el) => {
    const label = `${el.name} ${el.description ?? ''}`.trim()
    return PENDING_PLACEMENT_STEP_RE.test(el.name.trim()) || PENDING_PLACEMENT_STEP_RE.test(label)
  })

  const hasReadyActiveSkill = enabledElements.some((el) => {
    const label = `${el.name} ${el.description ?? ''}`.trim()
    return READY_SKILL_CONTROL_RE.test(label) && !SKILL_NOT_READY_RE.test(label)
  })

  const tacticalDecisionControls = enabledElements.filter((el) => {
    if (el === pauseControl || el === slowControl)
      return false
    const trimmed = el.name.trim()
    if (SPEED_OR_TICK_CONTROL_RE.test(trimmed) || /^cancel\b/i.test(trimmed))
      return false
    return true
  })
  const rawCandidateCount = tacticalDecisionControls.length
  const enabledCandidateCount = (enabledCostedCount > 0 || hasFreeDeployableAction || hasReadyActiveSkill)
    ? Math.max(3, rawCandidateCount)
    : rawCandidateCount

  let activeThreatCount = 0
  let enemyPastMidLane = false
  let alliedDeployedCount = 0
  for (const el of nonNavElements) {
    const label = `${el.name} ${el.description ?? ''} ${el.value ?? ''}`
    const enemyHits = label.match(ENEMY_TOKEN_GLOBAL_RE)
    if (enemyHits && enemyHits.length > 0) {
      activeThreatCount += enemyHits.length
      if (MID_OR_CORE_LANE_TILE_RE.test(label))
        enemyPastMidLane = true
    }
    if (ALLIED_UNIT_TILE_RE.test(label))
      alliedDeployedCount += 1
  }
  if (activeThreatCount === 0) {
    const hudEnemyHits = hudText.match(ENEMY_TOKEN_GLOBAL_RE)
    if (hudEnemyHits)
      activeThreatCount = hudEnemyHits.length
  }

  let lowBaseHp = false
  const hpMatch = BASE_HP_RE.exec(allText)
  if (hpMatch?.[1]) {
    const hp = Number.parseInt(hpMatch[1], 10)
    if (Number.isFinite(hp) && hp <= 1)
      lowBaseHp = true
  }

  const undefendedRealtimeOpening = !isPaused
    && alliedDeployedCount === 0
    && (enabledCostedCount > 0 || hasFreeDeployableAction)
  const imminentBreachRisk = lowBaseHp || enemyPastMidLane || undefendedRealtimeOpening

  let regexConsecutivePauseToggleSteps = 0
  for (let i = recentActionLabels.length - 1; i >= 0; i--) {
    const act = recentActionLabels[i] ?? ''
    if (RECENT_PAUSE_ACTION_RE.test(act))
      regexConsecutivePauseToggleSteps += 1
    else
      break
  }
  const consecutivePauseToggleSteps = Math.max(
    clampNonNegativeInt(params.explicitConsecutivePauseToggleSteps),
    regexConsecutivePauseToggleSteps,
  )

  return {
    isPaused,
    gameSpeedMultiplier,
    hasPauseToggle: Boolean(pauseControl),
    hasSlowTimeToggle: Boolean(slowControl),
    enabledCandidateCount,
    activeThreatCount,
    imminentBreachRisk,
    ...(availableResourceUnits !== undefined ? { availableResourceUnits } : {}),
    ...(minDeployableCost !== undefined ? { minDeployableCost } : {}),
    consecutivePauseToggleSteps,
    hasReadyActiveSkill,
    hasFreeDeployableAction,
    ...(pauseControl ? { pauseControlRef: pauseControl.ref, pauseControlName: pauseControl.name } : {}),
    ...(slowControl ? { slowControlRef: slowControl.ref, slowControlName: slowControl.name } : {}),
  }
}

export function formatTacticalTempoAdvisoryBlock(params: {
  extracted: ExtractedRealtimeTacticalTempoObservation
  decision: TacticalTempoDecision
}): string {
  const { extracted, decision } = params
  const pauseTarget = extracted.pauseControlRef
    ? `${extracted.pauseControlRef} (${extracted.pauseControlName || 'Pause/Resume'})`
    : (extracted.slowControlRef
        ? `${extracted.slowControlRef} (${extracted.slowControlName || 'Slow-Time'})`
        : 'the Pause/Slow-Time control')

  switch (decision.tempoMode) {
    case 'engage_tactical_pause':
      return `[Tactical Tempo Advisory (engage_tactical_pause)]: Real-time simulation clock is RUNNING while tactical deployment or skill actions are ready. Click ${pauseTarget} FIRST on this step to freeze the clock before executing multi-step placement, preventing real-time enemy breach during deliberation.`
    case 'deliberate_while_paused':
      return `[Tactical Tempo Advisory (deliberate_while_paused)]: Simulation clock is PAUSED (0 ticks elapsing). Do NOT click Resume/Unpause yet — complete unit card selection, grid tile placement, facing direction, or ready active skill while paused.`
    case 'resume_clock_execution':
      return `[Tactical Tempo Advisory (resume_clock_execution)]: Simulation clock is PAUSED with no affordable unit deployment or ready skill remaining. Click ${pauseTarget} IMMEDIATELY to resume the simulation clock and regenerate resources.`
    case 'emergency_fast_reflex':
      return `[Tactical Tempo Advisory (emergency_fast_reflex)]: ${decision.advisoryDirective ?? 'Imminent breach risk while clock is running; issue immediate defensive placement or skill command.'}`
    case 'steady_cadence':
      if (!extracted.isPaused && decision.recommendedRoutingTier === 'tier1_reflex' && decision.advisoryDirective) {
        return '[Tactical Tempo Advisory (steady_cadence)]: Simulation clock is running and resources are below minimum deployment cost — do NOT click Pause; advance ticks or wait until a unit card or active skill becomes enabled.'
      }
      return ''
  }
}

export function resolveObservationTacticalTempo(params: {
  observation: AtomicSurfaceObservation
  recentActionLabels?: readonly string[]
  explicitConsecutivePauseToggleSteps?: number
}): {
  extracted: ExtractedRealtimeTacticalTempoObservation
  decision: TacticalTempoDecision
  advisoryBlock: string
} | undefined {
  const extracted = extractRealtimeTacticalTempoObservation(params)
  if (!extracted)
    return undefined
  const decision = evaluateTacticalTempoPolicy(extracted)
  const advisoryBlock = formatTacticalTempoAdvisoryBlock({ extracted, decision })
  return {
    extracted,
    decision,
    advisoryBlock,
  }
}
