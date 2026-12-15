import type { AgentProgressObservation, DomainDiagnosticDetector } from './progress-diagnostics'

import { createAgentDiagnosticTrigger } from './progress-diagnostics'

function resolveSceneBefore(obs: AgentProgressObservation): string {
  return obs.sceneSignatureBefore ?? obs.surfaceSignature ?? ''
}

function resolveSceneAfter(obs: AgentProgressObservation): string {
  return obs.sceneSignatureAfter ?? obs.surfaceSignature ?? ''
}

function objectiveScoreImprovedInWindow(window: readonly AgentProgressObservation[]): boolean {
  const firstScore = window[0]?.objectiveScore
  const lastScore = window.at(-1)?.objectiveScore
  if (firstScore !== undefined && lastScore !== undefined && lastScore > firstScore)
    return true
  return window.some(item => item.objectiveProgress === true)
}

function collectCycleApproachSignatures(observations: readonly AgentProgressObservation[]): string[] {
  const sigs = new Set<string>()
  for (const obs of observations) {
    if (obs.actionSignature)
      sigs.add(obs.actionSignature)
    if (obs.targetKey) {
      sigs.add(`target:${obs.targetKey}`)
      if (obs.actionCategory)
        sigs.add(`${obs.actionCategory}:${obs.targetKey}`)
    }
  }
  return [...sigs]
}

/**
 * Builds a universal state-graph cycle detector over `(sceneSignatureBefore, actionSignature, sceneSignatureAfter)`
 * transitions. Triggers `loop_no_progress` when a closed cycle of period `2..maxCyclePeriod` repeats for at least
 * 2 full periods with zero new nodes, zero new edges in the second period, and zero objective progress.
 */
export function createStateGraphCycleDetector(options: {
  maxCyclePeriod?: number
} = {}): DomainDiagnosticDetector {
  const maxPeriod = Math.max(2, Math.min(16, Math.round(options.maxCyclePeriod ?? 6)))

  return (history) => {
    if (history.length < 4)
      return undefined

    for (let period = 2; period <= maxPeriod; period += 1) {
      if (history.length < 2 * period)
        continue

      const window = history.slice(-2 * period)
      if (window.some(obs => obs.dispatchedActionCount <= 0))
        continue
      if (window.every(obs => obs.isPassOrNoop === true))
        continue
      if (objectiveScoreImprovedInWindow(window))
        continue

      const firstPeriod = window.slice(0, period)
      const secondPeriod = window.slice(period, 2 * period)

      let validAndMatched = true
      for (let i = 0; i < period; i += 1) {
        const a = firstPeriod[i]!
        const b = secondPeriod[i]!
        const sceneA = resolveSceneBefore(a)
        const sceneB = resolveSceneBefore(b)
        const afterA = resolveSceneAfter(a)
        const afterB = resolveSceneAfter(b)
        if (!sceneA || !sceneB || !afterA || !afterB || !a.actionSignature || !b.actionSignature) {
          validAndMatched = false
          break
        }
        if (sceneA !== sceneB || a.actionSignature !== b.actionSignature) {
          validAndMatched = false
          break
        }
      }
      if (!validAndMatched)
        continue

      const cycleEntryScene = resolveSceneBefore(firstPeriod[0]!)
      const secondPeriodExitScene = resolveSceneAfter(secondPeriod[period - 1]!)
      if (secondPeriodExitScene !== cycleEntryScene)
        continue

      const distinctActions = new Set(secondPeriod.map(obs => obs.actionSignature!))
      const distinctScenes = new Set([
        ...window.map(resolveSceneBefore),
        ...window.map(resolveSceneAfter),
      ])
      // Leave single-state identical-action stalls (`A --x--> A --x--> A`) to `repeated_action_no_progress`.
      if (distinctActions.size < 2 && distinctScenes.size < 2)
        continue

      const historyBeforeSecondPeriod = history.slice(0, history.length - period)
      const priorNodes = new Set<string>()
      const priorEdges = new Set<string>()
      const priorRawHashes = new Set<string>()
      for (const obs of historyBeforeSecondPeriod) {
        const sb = resolveSceneBefore(obs)
        const sa = resolveSceneAfter(obs)
        if (sb)
          priorNodes.add(sb)
        if (sa)
          priorNodes.add(sa)
        if (sb && sa && obs.actionSignature)
          priorEdges.add(`${sb}--${obs.actionSignature}-->${sa}`)
        if (obs.rawSurfaceHashBefore)
          priorRawHashes.add(obs.rawSurfaceHashBefore)
        if (obs.rawSurfaceHashAfter)
          priorRawHashes.add(obs.rawSurfaceHashAfter)
      }

      // Within a single coarse scene — or whenever the cycle relies on passive `wait` steps
      // (such as advancing multi-page dialogue or waiting for an AI opponent's turn) — require
      // fine `rawSurfaceHash` to revisit an already-seen state so genuine linear progression
      // is never misclassified as a closed loop.
      const hasPassiveWaitStep = window.some(obs => obs.actionCategory === 'wait' || obs.isPassOrNoop === true)
      if (distinctScenes.size < 2 || hasPassiveWaitStep) {
        const exitRawHash = secondPeriod[period - 1]?.rawSurfaceHashAfter
        if (exitRawHash && priorRawHashes.size > 0 && !priorRawHashes.has(exitRawHash))
          continue
      }

      const introducedNewNodeOrEdge = secondPeriod.some((obs) => {
        const sb = resolveSceneBefore(obs)
        const sa = resolveSceneAfter(obs)
        const edge = `${sb}--${obs.actionSignature}-->${sa}`
        return !priorNodes.has(sa) || !priorEdges.has(edge)
      })
      if (introducedNewNodeOrEdge)
        continue

      const cycleStepsDesc = secondPeriod
        .map(obs => obs.actionSignature)
        .join(' -> ')

      return createAgentDiagnosticTrigger({
        kind: 'loop_no_progress',
        observations: window,
        summary: `Closed period-${period} state-action cycle (${cycleStepsDesc}) repeated 2 full periods across ${distinctScenes.size} state(s) with no new edges or objective progress.`,
        approachSignatures: collectCycleApproachSignatures(secondPeriod),
        includeObservationSignatures: false,
      })
    }

    return undefined
  }
}

export const stateGraphCycleDetector: DomainDiagnosticDetector = createStateGraphCycleDetector({
  maxCyclePeriod: 6,
})

/**
 * Detects A <-> B alternating directional/key oscillation across <= 2 visual
 * places without objective progress (retained as a period-2 specialization).
 */
export const pixelKeyOscillationDetector: DomainDiagnosticDetector = (history) => {
  if (history.length < 4)
    return undefined
  const recent = history.slice(-4)
  const sigs = recent.map(item => item.actionSignature ?? '')
  if (
    sigs.every(sig => sig.startsWith('press_key:'))
    && sigs[0] === sigs[2]
    && sigs[1] === sigs[3]
    && sigs[0] !== sigs[1]
  ) {
    const distinctSurfaces = new Set(recent.map(item => item.surfaceSignature).filter(Boolean))
    const scoreImproved = recent.some(item => item.objectiveProgress === true)
    if (!scoreImproved && distinctSurfaces.size <= 2) {
      return createAgentDiagnosticTrigger({
        kind: 'repeated_action_no_progress',
        observations: recent,
        summary: `Alternating key oscillation (${sigs[0]} <-> ${sigs[1]}) cycled across ${distinctSurfaces.size} visual place(s) without lasting progress.`,
        approachSignatures: [...new Set(sigs)],
        includeObservationSignatures: false,
      })
    }
  }
  return undefined
}

/**
 * Detects A <-> B DOM toggle oscillation or single-button 2-state cycling
 * across <= 2 surface hashes without objective score gain (retained as a period-2 specialization).
 */
export const domToggleOscillationDetector: DomainDiagnosticDetector = (history) => {
  if (history.length < 4)
    return undefined
  const recent = history.slice(-4)
  const sigs = recent.map(item => item.actionSignature ?? '')
  if (!sigs.every(sig => sig.startsWith('click:')))
    return undefined

  const surfaces = recent.map(item => item.surfaceSignature ?? '')
  const distinctSurfaces = new Set(surfaces.filter(Boolean))
  const scoreImproved = recent.some(item => item.objectiveProgress === true)
  if (scoreImproved || distinctSurfaces.size === 0 || distinctSurfaces.size > 2)
    return undefined

  const isAbabToggle = sigs[0] === sigs[2]
    && sigs[1] === sigs[3]
    && sigs[0] !== sigs[1]
    && surfaces[0] === surfaces[2]
    && surfaces[1] === surfaces[3]
  const isSameClickCycling = sigs.every(sig => sig === sigs[0])

  if (!isAbabToggle && !isSameClickCycling)
    return undefined

  return createAgentDiagnosticTrigger({
    kind: 'repeated_action_no_progress',
    observations: recent,
    summary: isAbabToggle
      ? `DOM toggle oscillation (${sigs[0]} <-> ${sigs[1]}) alternated between ${distinctSurfaces.size} identical surface state(s) without objective progress.`
      : `Repeated DOM click (${sigs[0]}) cycled across <=${distinctSurfaces.size} surface state(s) without lasting progress.`,
    approachSignatures: [...new Set(sigs)],
    includeObservationSignatures: false,
  })
}
