import type { AtomicSurfaceObservation, GameValidationProfile } from '@proj-airi/game-agent-core'

import vm from 'node:vm'

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { evaluateOfflineGameState } from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import { evaluateTacticalTempoPolicy } from '../../game-agent-core/src/kernel/tempo-pacing'

interface TacticalWindowState {
  seed?: number
  outcome: 'ongoing' | 'win' | 'loss'
  wave: number
  maxWaves: number
  baseHp: number
  dp: number
  defeatedEnemies: number
  totalEnemies: number
  isPaused: boolean
  illegalActionCount: number
  milestonesReached: string[]
}

interface MiniDomElement {
  tagName: string
  id: string
  type: string
  disabled: boolean
  textContent: string
  innerHTML: string
  className: string
  classList: {
    add: (...names: string[]) => void
    remove: (...names: string[]) => void
    toggle: (name: string, force?: boolean) => boolean
    contains: (name: string) => boolean
  }
  dataset: Record<string, string>
  children: MiniDomElement[]
  attributes: Map<string, string>
  listeners: Map<string, Array<() => void>>
  setAttribute: (name: string, value: string) => void
  getAttribute: (name: string) => string | null
  addEventListener: (event: string, listener: () => void) => void
  appendChild: (child: MiniDomElement) => MiniDomElement
  click: () => void
}

function createMiniElement(
  tagName: string,
  id = '',
  testId = '',
  onAtomicClick?: () => void,
): MiniDomElement {
  const attributes = new Map<string, string>()
  const listeners = new Map<string, Array<() => void>>()
  const classSet = new Set<string>()
  const children: MiniDomElement[] = []

  if (id)
    attributes.set('id', id)
  if (testId)
    attributes.set('data-testid', testId)

  const syncClassSet = (raw: string) => {
    classSet.clear()
    for (const token of raw.split(/\s+/).filter(Boolean))
      classSet.add(token)
  }

  const dataset = new Proxy<Record<string, string>>({}, {
    get(_target, prop) {
      if (typeof prop !== 'string')
        return undefined
      const attrName = `data-${prop.replace(/[A-Z]/g, m => `-${m.toLowerCase()}`)}`
      return attributes.get(attrName)
    },
    set(_target, prop, value) {
      if (typeof prop !== 'string')
        return false
      const attrName = `data-${prop.replace(/[A-Z]/g, m => `-${m.toLowerCase()}`)}`
      attributes.set(attrName, String(value))
      return true
    },
  })

  const el: MiniDomElement = {
    tagName: tagName.toUpperCase(),
    id,
    type: '',
    disabled: false,
    textContent: '',
    innerHTML: '',
    get className() {
      return [...classSet].join(' ')
    },
    set className(val: string) {
      syncClassSet(val)
    },
    classList: {
      add(...names: string[]) {
        for (const n of names) {
          if (n)
            classSet.add(n)
        }
      },
      remove(...names: string[]) {
        for (const n of names)
          classSet.delete(n)
      },
      toggle(name: string, force?: boolean) {
        const shouldHave = force === undefined ? !classSet.has(name) : Boolean(force)
        if (shouldHave)
          classSet.add(name)
        else
          classSet.delete(name)
        return shouldHave
      },
      contains(name: string) {
        return classSet.has(name)
      },
    },
    dataset,
    children,
    attributes,
    listeners,
    setAttribute(name: string, value: string) {
      attributes.set(name, String(value))
      if (name === 'id')
        el.id = String(value)
      if (name === 'class')
        syncClassSet(String(value))
    },
    getAttribute(name: string) {
      return attributes.get(name) ?? null
    },
    addEventListener(event: string, listener: () => void) {
      const list = listeners.get(event) ?? []
      list.push(listener)
      listeners.set(event, list)
    },
    appendChild(child: MiniDomElement) {
      children.push(child)
      return child
    },
    click() {
      if (el.disabled)
        return
      onAtomicClick?.()
      for (const fn of listeners.get('click') ?? [])
        fn()
    },
  }

  return el
}

function mountTacticalArenaInVm(htmlPath: string, queryString = '?seed=1') {
  const html = readFileSync(htmlPath, 'utf8')
  const scriptMatch = /<script>([\s\S]*?)<\/script>/i.exec(html)
  if (!scriptMatch?.[1])
    throw new Error(`Inline <script> not found in ${htmlPath}`)

  let atomicClickCount = 0
  const onAtomicClick = () => {
    atomicClickCount += 1
  }

  const allElements: MiniDomElement[] = []
  const register = (tagName: string, id = '', testId = '') => {
    const el = createMiniElement(tagName, id, testId, onAtomicClick)
    allElements.push(el)
    return el
  }

  // Register static DOM nodes present in tactical-grid-td-arena.html
  register('span', '', 'hud-outcome')
  register('span', '', 'hud-wave')
  register('span', '', 'hud-base-hp')
  register('span', '', 'hud-dp')
  register('span', '', 'hud-defeated')
  register('span', '', 'hud-clock')
  register('span', '', 'hud-skill-charge')
  register('button', 'btn-pause', 'toggle-pause')
  register('button', 'btn-speed', 'toggle-speed')
  register('button', 'btn-step', 'step-tick')
  register('div', 'grid', 'tactical-grid')
  register('div', 'outcome-banner', 'outcome-banner')
  register('button', 'card-defender', 'card-defender')
  register('button', 'card-caster', 'card-caster')
  register('button', 'card-medic', 'card-medic')
  register('button', 'dir-north', 'dir-north')
  register('button', 'dir-south', 'dir-south')
  register('button', 'dir-east', 'dir-east')
  register('button', 'dir-west', 'dir-west')
  register('button', 'btn-cancel-deploy', 'cancel-deploy')
  register('button', 'btn-skill', 'trigger-skill')
  register('div', 'combat-log', 'combat-log')

  const documentObj = {
    getElementById(id: string) {
      return allElements.find(e => e.id === id) ?? null
    },
    querySelector(selector: string) {
      const m = /^\[data-testid="([^"]+)"\]$/.exec(selector.trim())
      if (m)
        return allElements.find(e => e.getAttribute('data-testid') === m[1]) ?? null
      return null
    },
    createElement(tagName: string) {
      return register(tagName)
    },
  }

  // `P2-1`: Real interval registry with working `clearInterval(id)` deregistration
  let nextIntervalId = 1
  const intervalCallbacks = new Map<number, () => void>()
  const windowObj: Record<string, unknown> = {
    location: { search: queryString },
    setInterval(cb: () => void) {
      const id = nextIntervalId++
      intervalCallbacks.set(id, cb)
      return id
    },
    clearInterval(id: number) {
      intervalCallbacks.delete(id)
    },
  }

  const context = vm.createContext({
    window: windowObj,
    document: documentObj,
    URLSearchParams,
    Map,
    Set,
    Math,
    Number,
    String,
    Array,
    Object,
    Boolean,
  })

  vm.runInContext(scriptMatch[1], context, { filename: 'tactical-grid-td-arena.inline.js' })

  const getByTestId = (testId: string): MiniDomElement => {
    const found = documentObj.querySelector(`[data-testid="${testId}"]`)
    if (!found)
      throw new Error(`Missing DOM element [data-testid="${testId}"]`)
    return found
  }

  const getState = (): TacticalWindowState => {
    return windowObj.__AIRI_TACTICAL_STATE__ as TacticalWindowState
  }

  const listGridTiles = (): MiniDomElement[] => {
    return allElements.filter(el => (el.getAttribute('data-testid') ?? '').startsWith('tile-r'))
  }

  return {
    context,
    windowObj,
    documentObj,
    getByTestId,
    getState,
    listGridTiles,
    getAtomicClickCount: () => atomicClickCount,
    getActiveIntervalIds: () => [...intervalCallbacks.keys()],
    advanceRealtimeMs(ms: number) {
      const ticks = Math.max(1, Math.floor(ms / 250))
      for (let i = 0; i < ticks; i++) {
        for (const cb of [...intervalCallbacks.values()])
          cb()
      }
    },
  }
}

describe('m11-2 tactical grid defense arena + tempo-pacing deterministic E2E victory proof', () => {
  it('clears all 3 waves (12 enemies) with 0 illegal actions, <= 60 atomic DOM clicks, and full milestones using evaluateTacticalTempoPolicy', () => {
    const repoRoot = resolve(fileURLToPath(new URL('../../..', import.meta.url)))
    const suitePath = resolve(repoRoot, 'services/game-data-flywheel/config/tactical_grid_td_suite.json')
    const suite = JSON.parse(readFileSync(suitePath, 'utf8')) as GameValidationProfile & {
      defaultRunPolicy: { maxSteps: number }
      validationGates: {
        maxStepsBudget: number
        minMilestonesRequired: number
        maxIllegalActions: number
        stateExtractorExpression: string
        winConditionExpression: string
        lossConditionExpression: string
        milestoneExtractorExpression: string
        milestones: string[]
      }
    }

    const arenaHtmlPath = resolve(repoRoot, suite.entryUrl)
    const arena = mountTacticalArenaInVm(arenaHtmlPath, '?seed=1&manualClock=1')
    expect(arena.getActiveIntervalIds()).toEqual([])

    const deployQueue = [
      { cardTestId: 'card-caster', cost: 12, tileTestId: 'tile-r3-c2', dirTestId: 'dir-north', deployed: false },
      { cardTestId: 'card-defender', cost: 10, tileTestId: 'tile-r1-c3', dirTestId: 'dir-west', deployed: false },
      { cardTestId: 'card-medic', cost: 8, tileTestId: 'tile-r0-c3', dirTestId: 'dir-south', deployed: false },
    ]

    const observedTempoModes = new Set<string>()
    let consecutivePauseToggleSteps = 0

    const countVisibleEnemiesAndBreachRisk = () => {
      let activeThreatCount = 0
      let imminentBreachRisk = false
      for (const tile of arena.listGridTiles()) {
        const enemyMatches = tile.innerHTML.match(/E\d+\(\d+\)/g)
        if (!enemyMatches)
          continue
        activeThreatCount += enemyMatches.length
        const col = Number(tile.getAttribute('data-col') ?? '0')
        if (col >= 2)
          imminentBreachRisk = true
      }
      return { activeThreatCount, imminentBreachRisk }
    }

    const performPlannedDeployment = (): boolean => {
      const state = arena.getState()
      const nextUnit = deployQueue.find(u => !u.deployed && state.dp >= u.cost)
      if (!nextUnit)
        return false
      const cardBtn = arena.getByTestId(nextUnit.cardTestId)
      if (cardBtn.disabled)
        return false
      cardBtn.click()
      const tileBtn = arena.getByTestId(nextUnit.tileTestId)
      expect(tileBtn.disabled).toBe(false)
      tileBtn.click()
      const dirBtn = arena.getByTestId(nextUnit.dirTestId)
      expect(dirBtn.disabled).toBe(false)
      dirBtn.click()
      nextUnit.deployed = true
      return true
    }

    for (let step = 1; step <= suite.validationGates.maxStepsBudget; step++) {
      const state = arena.getState()
      if (state.outcome !== 'ongoing')
        break

      const pauseBtn = arena.getByTestId('toggle-pause')
      const skillBtn = arena.getByTestId('trigger-skill')
      const stepBtn = arena.getByTestId('step-tick')
      const { activeThreatCount, imminentBreachRisk } = countVisibleEnemiesAndBreachRisk()

      const pendingUnits = deployQueue.filter(u => !u.deployed)
      const minDeployableCost = pendingUnits.length > 0
        ? Math.min(...pendingUnits.map(u => u.cost))
        : Number.POSITIVE_INFINITY
      const affordableCardCount = pendingUnits.filter(u => !arena.getByTestId(u.cardTestId).disabled).length
      const hasReadyActiveSkill = !skillBtn.disabled
      const enabledCandidateCount = (affordableCardCount > 0 ? affordableCardCount + 2 : 0) + (hasReadyActiveSkill ? 1 : 0)

      const tempoDecision = evaluateTacticalTempoPolicy({
        isPaused: state.isPaused,
        gameSpeedMultiplier: 1,
        hasPauseToggle: !pauseBtn.disabled,
        hasSlowTimeToggle: false,
        enabledCandidateCount,
        activeThreatCount,
        imminentBreachRisk: imminentBreachRisk || state.baseHp <= 1,
        availableResourceUnits: state.dp,
        minDeployableCost: Number.isFinite(minDeployableCost) ? minDeployableCost : 999,
        consecutivePauseToggleSteps,
        hasReadyActiveSkill,
      })
      observedTempoModes.add(tempoDecision.tempoMode)

      if (tempoDecision.tempoMode === 'engage_tactical_pause') {
        expect(state.isPaused).toBe(false)
        pauseBtn.click()
        consecutivePauseToggleSteps += 1
        continue
      }

      if (tempoDecision.tempoMode === 'deliberate_while_paused') {
        expect(state.isPaused).toBe(true)
        expect(tempoDecision.recommendedRoutingTier).toBe('tier2_deep')
        const deployed = performPlannedDeployment()
        if (!deployed && hasReadyActiveSkill) {
          skillBtn.click()
        }
        consecutivePauseToggleSteps = 0
        continue
      }

      if (tempoDecision.tempoMode === 'resume_clock_execution') {
        expect(state.isPaused).toBe(true)
        pauseBtn.click()
        consecutivePauseToggleSteps = 1
        stepBtn.click()
        continue
      }

      if (tempoDecision.tempoMode === 'emergency_fast_reflex') {
        if (hasReadyActiveSkill && activeThreatCount > 0) {
          skillBtn.click()
        }
        else if (!performPlannedDeployment()) {
          stepBtn.click()
        }
        consecutivePauseToggleSteps = 0
        continue
      }

      if (deployQueue.every(u => !u.deployed) && performPlannedDeployment()) {
        consecutivePauseToggleSteps = 0
      }
      else if (hasReadyActiveSkill && activeThreatCount >= 2) {
        skillBtn.click()
        consecutivePauseToggleSteps = 0
      }
      else {
        stepBtn.click()
        consecutivePauseToggleSteps = 0
      }
    }

    const finalState = arena.getState()
    // `P2-2`: Strict atomic DOM click budget assertion (`<= 60` matching `defaultRunPolicy.maxSteps`)
    expect(arena.getAtomicClickCount()).toBeGreaterThan(0)
    expect(arena.getAtomicClickCount()).toBeLessThanOrEqual(suite.defaultRunPolicy.maxSteps)
    expect(finalState.outcome).toBe('win')
    expect(finalState.wave).toBe(3)
    expect(finalState.maxWaves).toBe(3)
    expect(finalState.defeatedEnemies).toBe(finalState.totalEnemies)
    expect(finalState.totalEnemies).toBe(12)
    expect(finalState.baseHp).toBeGreaterThan(0)
    expect(finalState.illegalActionCount).toBe(0)

    for (const milestone of suite.validationGates.milestones) {
      expect(finalState.milestonesReached).toContain(milestone)
    }

    expect(observedTempoModes.has('engage_tactical_pause')).toBe(true)
    expect(observedTempoModes.has('deliberate_while_paused')).toBe(true)
    expect(observedTempoModes.has('resume_clock_execution')).toBe(true)
    expect(observedTempoModes.has('steady_cadence')).toBe(true)

    const winExprResult = vm.runInContext(suite.validationGates.winConditionExpression, arena.context)
    const lossExprResult = vm.runInContext(suite.validationGates.lossConditionExpression, arena.context)
    const milestonesExprResult = vm.runInContext(suite.validationGates.milestoneExtractorExpression, arena.context) as string[]
    expect(winExprResult).toBe(true)
    expect(lossExprResult).toBe(false)
    expect(milestonesExprResult.length).toBeGreaterThanOrEqual(suite.validationGates.minMilestonesRequired)

    const finalObs: AtomicSurfaceObservation = {
      observationId: 'obs-td-final',
      surfaceHash: 'rev-00000001',
      viewport: suite.viewport ?? { width: 1280, height: 800 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [
        { region: 'hud', text: arena.getByTestId('hud-outcome').textContent },
        { region: 'hud', text: arena.getByTestId('hud-defeated').textContent },
        { region: 'status', text: arena.getByTestId('outcome-banner').textContent },
      ],
      elements: [],
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
    }
    const evaluated = evaluateOfflineGameState(finalObs, suite.evaluator)
    expect(evaluated.isTerminal).toBe(true)
    expect(evaluated.terminalOutcome).toBe('win')
    expect(evaluated.objectiveScore).toBe(12)
    expect(evaluated.targetObjectiveScore).toBe(12)
    expect(suite.entryUrl).not.toContain('?')
    expect(arena.getByTestId('cancel-deploy').disabled).toBe(true)
  })

  it('p0-4, p0-5, p1-5, p2-1: verifies loss-first milestone isolation, terminal lock, distinct seeds (0 vs 1), and virtual clearInterval', () => {
    const repoRoot = resolve(fileURLToPath(new URL('../../..', import.meta.url)))
    const suitePath = resolve(repoRoot, 'services/game-data-flywheel/config/tactical_grid_td_suite.json')
    const suite = JSON.parse(readFileSync(suitePath, 'utf8')) as GameValidationProfile
    expect(suite.entryUrl).toBe('scripts/fixtures/tactical-grid-td-arena.html')

    const arenaHtmlPath = resolve(repoRoot, suite.entryUrl)

    // 1. Undefended breach must trigger loss BEFORE recording `wave_1_clear`, disable `cancel-deploy`, and match `DEFENSE BREACHED`
    const lossArena = mountTacticalArenaInVm(arenaHtmlPath, '?seed=1&manualClock=1')
    lossArena.getByTestId('card-defender').click()
    expect(lossArena.getByTestId('cancel-deploy').disabled).toBe(false)
    for (let t = 0; t < 20; t++) {
      if (lossArena.getState().outcome !== 'ongoing')
        break
      lossArena.getByTestId('step-tick').click()
    }
    const lossState = lossArena.getState()
    expect(lossState.outcome).toBe('loss')
    expect(lossState.baseHp).toBe(0)
    expect(lossState.milestonesReached).not.toContain('wave_1_clear')
    expect(lossArena.getByTestId('cancel-deploy').disabled).toBe(true)

    const lossObs: AtomicSurfaceObservation = {
      observationId: 'obs-td-loss',
      surfaceHash: 'rev-00000002',
      viewport: { width: 1280, height: 800 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [
        { region: 'hud', text: lossArena.getByTestId('hud-defeated').textContent },
        { region: 'status', text: lossArena.getByTestId('outcome-banner').textContent },
      ],
      elements: [],
      capturedAt: new Date().toISOString(),
      evidenceRefs: [],
    }
    const evaluatedLoss = evaluateOfflineGameState(lossObs, suite.evaluator)
    expect(evaluatedLoss.isTerminal).toBe(true)
    expect(evaluatedLoss.terminalOutcome).toBe('loss')
    expect(evaluatedLoss.objectiveScore).toBe(0)
    expect(evaluatedLoss.targetObjectiveScore).toBe(12)

    // 2. `seed=0` vs `seed=1` MUST produce distinct non-empty enemy spawn lane sequences (`P2-1`)
    // Note: Newly spawned enemies step from col 0 -> col 1 on the same tick in `advanceOneTick()`.
    const readSpawnSignature = (query: string) => {
      const a = mountTacticalArenaInVm(arenaHtmlPath, query)
      const sigs: string[] = []
      for (let t = 0; t < 18; t++) {
        if (a.getState().outcome !== 'ongoing')
          break
        a.getByTestId('step-tick').click()
        const enteredLane = a.listGridTiles()
          .filter(tile => tile.getAttribute('data-col') === '1' && /E\d+\(/.test(tile.innerHTML))
          .map(tile => `r${tile.getAttribute('data-row')}:${tile.innerHTML.match(/E\d+/)?.[0]}`)
        if (enteredLane.length > 0)
          sigs.push(`t${t + 1}:${enteredLane.join(',')}`)
      }
      return sigs.join('|')
    }
    const sigSeed0 = readSpawnSignature('?seed=0&manualClock=1')
    const sigSeed1 = readSpawnSignature('?seed=1&manualClock=1')
    const sigDefault = readSpawnSignature('?manualClock=1')
    expect(sigSeed0.length).toBeGreaterThan(0)
    expect(sigSeed1.length).toBeGreaterThan(0)
    expect(sigSeed1).toBe(sigDefault)
    expect(sigSeed0).not.toBe(sigSeed1)

    // 3. `P2-1`: Real-time interval advances ticks while active and stops completely after `clearInterval(id)`
    const rtArena = mountTacticalArenaInVm(arenaHtmlPath, '?seed=1')
    const ids = rtArena.getActiveIntervalIds()
    expect(ids).toHaveLength(1)
    const dpBefore = rtArena.getState().dp
    rtArena.advanceRealtimeMs(1000)
    expect(rtArena.getState().dp).toBe(dpBefore + 2)
    ;(rtArena.windowObj.clearInterval as (id: number) => void)(ids[0]!)
    expect(rtArena.getActiveIntervalIds()).toHaveLength(0)
    const dpAfterClear = rtArena.getState().dp
    rtArena.advanceRealtimeMs(2000)
    expect(rtArena.getState().dp).toBe(dpAfterClear)
  })
})
