import type { AtomicRawTurnRecord, AtomicSurfaceObservation } from '@proj-airi/game-agent-core'

import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  agentModelAdapterRegistration,
  applyBeliefWriteThroughSupervisor,
  arbitrateProposalWithSupervisor,
  consumeReflectionMailboxAtStage2,
  createAgentModelAdapterRegistry,
  createGenericMemoryLedger,
  createReflectionSupervisorState,
  recordStepAndMaybeScheduleReflection,
  resolveRuntimeTuning,
  selectTemporalFilmstripFrames,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

const repoRoot = resolve(fileURLToPath(new URL('../../../..', import.meta.url)))
const lhv1Path = resolve(
  repoRoot,
  'tmp/long-horizon-validation/lhv-1-pokemon-leafgreen-300steps-v43/match-01/sft_raw_turns.jsonl',
)
const lhv2Path = resolve(
  repoRoot,
  'tmp/long-horizon-validation/lhv-2-trials-of-innocence-850steps-full-trial/match-01/sft_raw_turns.jsonl',
)

function loadRawTurnSlice(jsonlPath: string, startIdx: number, count: number): AtomicRawTurnRecord[] {
  const lines = readFileSync(jsonlPath, 'utf8')
    .trim()
    .split(/\r?\n/)
    .slice(startIdx, startIdx + count)
  return lines.map(line => JSON.parse(line) as AtomicRawTurnRecord)
}

function hydrateObservation(raw: AtomicRawTurnRecord['observationBefore']): AtomicSurfaceObservation {
  return {
    ...raw,
    capturedAt: raw.capturedAt ?? new Date().toISOString(),
    evidenceRefs: raw.evidenceRefs ?? [],
  }
}

describe('m8-2 offline dual-trajectory calibration: LHV-1 loop breakout vs LHV-2 courtroom reading non-interference', () => {
  it('detects p=2 loop, belief echo-chamber, causal filmstrip, popup dismissal exemption, and hub cursor redirect on recorded LHV-1 trajectory', async () => {
    if (!existsSync(lhv1Path)) {
      // Headless CI fallback when local `tmp/long-horizon-validation` artifacts are absent
      expect(existsSync(lhv1Path)).toBe(false)
      return
    }

    // Steps 56..95 (40 turns right inside the trainer-battle 2x2 menu <-> rejection message loop)
    const turns = loadRawTurnSlice(lhv1Path, 55, 40)
    expect(turns.length).toBe(40)

    const tuning = resolveRuntimeTuning({ promptMode: 'v3.2' })
    const state = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
    })
    let ledger = createGenericMemoryLedger()

    const triggeredReasons: string[] = []
    const modelReg = createAgentModelAdapterRegistry()
    modelReg.register(agentModelAdapterRegistration({
      componentId: 'calibration-reflector',
      roles: ['reflector'],
      priority: 100,
      implementation: {
        invoke: async (inv) => {
          const firstPositiveKey = Object.keys(ledger.facts).find(k => k.startsWith('strategy'))
          return {
            requestId: inv.requestId,
            adapterId: 'calibration-reflector',
            latencyMs: 5,
            output: JSON.stringify({
              classification: 'belief_trap_loop',
              confidence: 0.97,
              diagnosisSummary: '2-step menu confirm <-> rule rejection popup loop with repeated strategy memory writes.',
              falsifiedBeliefSummary: 'Escape command is rejected in this encounter.',
              retractMemoryKeys: firstPositiveKey ? [firstPositiveKey] : [],
              counterBeliefRule: {
                title: 'Escape Rejected in Current Match',
                summary: 'Do not confirm the escape slot; shift cursor to an active combat or item option.',
              },
              // Also include VLM-spotted `cooledTargetHint` (even when RapidOCR merged `"宝可梦逃跑"` without `►`)!
              cooledTargetHint: {
                focusedTarget: '逃跑',
                actionSignature: 'press_key a',
              },
              selectedPlanId: 'plan-shift-focus-direction',
              recoveryHypothesis: 'Shift menu cursor away from the rejected bottom-right option before confirming.',
              evidenceStepIndices: [turns[0]!.stepIndex, turns[1]!.stepIndex],
            }),
          }
        },
      },
    }))

    let popupDismissExemptions = 0
    let hubRedirects = 0
    let redirectedToKey: string | undefined
    let postShiftConfirmAllowed = false
    let peakFastPressure = 0
    let detectedPeriod2 = false

    for (let i = 0; i < turns.length - 1; i++) {
      const turn = turns[i]!
      const nextTurn = turns[i + 1]!
      const beforeObs = hydrateObservation(turn.observationBefore)
      // In v3.1 recorded traces, `nextTurn.observationBefore` holds the full OCR-perceived post-action state of `turn`!
      const afterObs = turn.observationAfter.layerV2
        ? hydrateObservation(turn.observationAfter)
        : hydrateObservation(nextTurn.observationBefore)

      const stage2 = consumeReflectionMailboxAtStage2({
        state,
        stepIndex: turn.stepIndex,
        observation: beforeObs,
        sceneKey: beforeObs.layerV2?.sceneKey,
        objectiveScore: turn.evalBefore.objectiveScore,
        memoryLedger: ledger,
      })
      ledger = stage2.memoryLedger

      const arb = arbitrateProposalWithSupervisor({
        state,
        proposedPayload: turn.chosenPayload,
        proposedMemoryNotesCount: turn.memoryNotesWritten.length,
        observation: beforeObs,
        stepIndex: turn.stepIndex,
        tuning,
      })

      if (state.currentStepArbitration?.intervention === 'none' && state.coolingRules.length > 0 && state.currentStepSketch?.interactionRole === 'dialogue_advance') {
        popupDismissExemptions += 1
      }
      if (arb.chosenPayload !== turn.chosenPayload) {
        hubRedirects += 1
        if (arb.chosenPayload.kind === 'act' && arb.chosenPayload.action.op === 'press_key')
          redirectedToKey = arb.chosenPayload.action.key
      }
      else if (hubRedirects > 0 && state.currentStepSketch?.interactionRole === 'decision_hub' && turn.chosenPayload.summary === 'press_key a') {
        postShiftConfirmAllowed = true
      }

      if (!arb.discardProposedStrategyNotes) {
        for (const note of turn.memoryNotesWritten) {
          const w = applyBeliefWriteThroughSupervisor({
            state,
            ledger,
            stepIndex: turn.stepIndex,
            factInput: {
              key: note.key,
              scope: note.scope,
              fact: note.fact,
              hidden: note.hidden,
            },
          })
          ledger = w.ledger
        }
      }

      const stage6 = await recordStepAndMaybeScheduleReflection({
        state,
        sessionId: turn.sessionId,
        gameId: turn.gameId,
        goal: turn.effectiveGoal ?? 'Advance adventure.',
        goalMode: turn.goalMode ?? 'directed',
        runPolicy: turn.runPolicy ?? { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
        hasSavedCheckpoints: false,
        stepIndex: turn.stepIndex,
        beforeObservation: beforeObs,
        afterObservation: afterObs,
        beforeSceneKey: beforeObs.layerV2?.sceneKey,
        afterSceneKey: afterObs.layerV2?.sceneKey,
        beforeScore: turn.evalBefore.objectiveScore,
        afterScore: turn.evalAfter.objectiveScore,
        chosenPayload: turn.chosenPayload,
        uiChanged: turn.uiChanged,
        canonicalProgress: Boolean(turn.canonicalProgress),
        memoryLedger: ledger,
        modelRegistry: modelReg,
        awaitInFlightForDeterministicCalibration: true,
      })

      if (stage6.metaReflectionTrace?.triggeredThisStep)
        triggeredReasons.push(stage6.metaReflectionTrace.triggeredThisStep)
      if (state.pressure.fastPressure > peakFastPressure)
        peakFastPressure = state.pressure.fastPressure
      if (state.pressure.dominantPeriod === 2)
        detectedPeriod2 = true
    }

    // 1. Period p=2 loop detected & fast pressure crossed trigger threshold `>= 0.65`!
    expect(detectedPeriod2).toBe(true)
    expect(peakFastPressure).toBeGreaterThanOrEqual(0.65)
    expect(triggeredReasons).toContain('pressure_fast')

    // 2. Dozens of random-key `strategy_*` writes collapsed into <= 2 polarity clusters instead of flooding 12 slots!
    expect(Object.keys(ledger.facts).length).toBeLessThanOrEqual(2)

    // 3. Anti-aliased filmstrip selects >= 3 frames spanning both hub & rejection feedback steps
    const filmstrip = selectTemporalFilmstripFrames({
      ringBuffer: state.ringBuffer,
      frameCache: state.frameCache,
      timelineEpoch: state.timelineEpoch,
      currentStep: state.ringBuffer.at(-1)!.stepIndex,
      pressure: state.pressure,
    })
    expect(filmstrip.length).toBeGreaterThanOrEqual(3)

    // 4. Popup dismissal (`press_key a` on rejection text) was EXEMPTED, hub `press_key a` was REDIRECTED to a directional key, and subsequent post-shift confirm was UNBLOCKED!
    expect(popupDismissExemptions).toBeGreaterThanOrEqual(1)
    expect(hubRedirects).toBeGreaterThanOrEqual(1)
    expect(['up', 'left', 'down', 'right']).toContain(redirectedToKey)
    expect(postShiftConfirmAllowed).toBe(true)
  })

  it('maintains high 2/3-gram text gain, low stagnation pressure, and ZERO forced action overrides across 80 steps of recorded LHV-2 courtroom testimony reading', async () => {
    if (!existsSync(lhv2Path)) {
      expect(existsSync(lhv2Path)).toBe(false)
      return
    }

    // Steps 91..171 (80 consecutive steps of real Win32 courtroom dialogue & testimony reading)
    const turns = loadRawTurnSlice(lhv2Path, 90, 81)
    expect(turns.length).toBe(81)

    const tuning = resolveRuntimeTuning({ promptMode: 'v3.2' })
    const state = createReflectionSupervisorState({
      mode: 'active',
      heartbeatMode: 'certified-progress',
    })
    let ledger = createGenericMemoryLedger()

    const modelReg = createAgentModelAdapterRegistry()
    modelReg.register(agentModelAdapterRegistration({
      componentId: 'calibration-courtroom-reflector',
      roles: ['reflector'],
      priority: 100,
      implementation: {
        // Even if macro-heartbeat fires a periodic background check, continuous novel testimony is `healthy_progress`!
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'calibration-courtroom-reflector',
          latencyMs: 4,
          output: JSON.stringify({
            classification: 'healthy_progress',
            confidence: 0.94,
            diagnosisSummary: 'Executor is advancing continuously through novel courtroom dialogue lines.',
          }),
        }),
      },
    }))

    let forcedActionOverrides = 0
    let pressureTriggers = 0
    let maxTextGainObserved = 0
    let peakFastPressure = 0
    let peakSlowPressure = 0

    for (let i = 0; i < turns.length - 1; i++) {
      const turn = turns[i]!
      const nextTurn = turns[i + 1]!
      const beforeObs = hydrateObservation(turn.observationBefore)
      const afterObs = turn.observationAfter.layerV2
        ? hydrateObservation(turn.observationAfter)
        : hydrateObservation(nextTurn.observationBefore)

      const stage2 = consumeReflectionMailboxAtStage2({
        state,
        stepIndex: turn.stepIndex,
        observation: beforeObs,
        sceneKey: beforeObs.layerV2?.sceneKey,
        objectiveScore: turn.evalBefore.objectiveScore,
        memoryLedger: ledger,
      })
      ledger = stage2.memoryLedger

      const arb = arbitrateProposalWithSupervisor({
        state,
        proposedPayload: turn.chosenPayload,
        proposedMemoryNotesCount: turn.memoryNotesWritten.length,
        observation: beforeObs,
        stepIndex: turn.stepIndex,
        tuning,
      })
      if (arb.chosenPayload !== turn.chosenPayload)
        forcedActionOverrides += 1

      for (const note of turn.memoryNotesWritten) {
        const w = applyBeliefWriteThroughSupervisor({
          state,
          ledger,
          stepIndex: turn.stepIndex,
          factInput: {
            key: note.key,
            scope: note.scope,
            fact: note.fact,
            hidden: note.hidden,
          },
        })
        ledger = w.ledger
      }

      const stage6 = await recordStepAndMaybeScheduleReflection({
        state,
        sessionId: turn.sessionId,
        gameId: turn.gameId,
        goal: turn.effectiveGoal ?? 'Complete trial cross-examination.',
        goalMode: turn.goalMode ?? 'directed',
        runPolicy: turn.runPolicy ?? { knowledge: 'none', checkpoint: 'forbidden', crossEpisodeMemory: 'off' },
        hasSavedCheckpoints: false,
        stepIndex: turn.stepIndex,
        beforeObservation: beforeObs,
        afterObservation: afterObs,
        beforeSceneKey: beforeObs.layerV2?.sceneKey,
        afterSceneKey: afterObs.layerV2?.sceneKey,
        beforeScore: turn.evalBefore.objectiveScore,
        afterScore: turn.evalAfter.objectiveScore,
        chosenPayload: turn.chosenPayload,
        uiChanged: turn.uiChanged,
        canonicalProgress: Boolean(turn.canonicalProgress),
        memoryLedger: ledger,
        modelRegistry: modelReg,
        awaitInFlightForDeterministicCalibration: true,
      })

      const trig = stage6.metaReflectionTrace?.triggeredThisStep
      if (trig === 'pressure_fast' || trig === 'pressure_slow')
        pressureTriggers += 1
      for (const w of state.pressure.windows) {
        if (w.textGain > maxTextGainObserved)
          maxTextGainObserved = w.textGain
      }
      if (state.pressure.fastPressure > peakFastPressure)
        peakFastPressure = state.pressure.fastPressure
      if (state.pressure.slowPressure > peakSlowPressure)
        peakSlowPressure = state.pressure.slowPressure
    }

    expect(maxTextGainObserved).toBeGreaterThanOrEqual(0.55)
    expect(peakFastPressure).toBeLessThan(0.65)
    expect(peakSlowPressure).toBeLessThan(0.50)
    expect(pressureTriggers).toBe(0)
    expect(forcedActionOverrides).toBe(0)
  })
})
