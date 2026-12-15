import type {
  AtomicRawTurnRecord,
  AtomicSurfaceObservation,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  replayRawTurnTrajectory,
  runAtomicGameAgentSession,
} from '../src'
import {
  createMockCardArenaAtomicProfile,
  createMockCardArenaAtomicSurface,
  createMockPixelGamepadAtomicProfile,
  createMockPixelGamepadAtomicSurface,
} from '../src/testing'

describe('r0 deterministic offline replay gate (Web DOM + Pixel trajectories)', () => {
  it('replays a recorded Web DOM trajectory (with short-circuits, Tier 1, Tier 2, and multi-step macros via executeAction) with 100% prompt & step parity', async () => {
    const profile = createMockCardArenaAtomicProfile()
    const recordedTurns: AtomicRawTurnRecord[] = []
    let registeredMacro = false

    const liveResult = await runAtomicGameAgentSession({
      profile,
      driver: createMockCardArenaAtomicSurface({ targetScore: 4 }),
      arm: 'airi-tiered-full',
      maxSteps: 18,
      sessionId: 'r0-web-live',
      dumpTrainingTrace: true,
      onRawTurn: (turn) => {
        recordedTurns.push(turn)
      },
      modelAdapter: {
        invoke: async (invocation) => {
          const meta = (invocation.metadata ?? {}) as {
            stepIndex: number
            observation: AtomicSurfaceObservation
            scratchpad: string[]
          }
          const findBtn = (name: string) => meta.observation.elements.find(e => !e.disabled && e.name === name)

          if (!registeredMacro && meta.stepIndex >= 3 && findBtn('Play Tactical Unit')) {
            registeredMacro = true
            return {
              requestId: invocation.requestId,
              adapterId: 'live-web',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.register_macro',
                input: {
                  macroId: 'alpha_push',
                  name: 'Alpha Push',
                  description: 'Deploy tactical unit to Zone Alpha',
                  steps: [
                    { op: 'click', nameIncludes: 'Play Tactical Unit' },
                    { op: 'click', nameIncludes: 'Deploy Zone Alpha' },
                  ],
                },
                rationale: 'Register deploy macro',
              }),
            }
          }
          if (registeredMacro && findBtn('Play Tactical Unit')) {
            return {
              requestId: invocation.requestId,
              adapterId: 'live-web',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'run_macro',
                macroId: 'alpha_push',
                rationale: 'Run alpha_push macro',
              }),
            }
          }
          const target = findBtn('Practice Bot 1v1')
            ?? findBtn('Launch Match')
            ?? findBtn('Deploy Zone Alpha')
            ?? findBtn('Yield Turn')
            ?? meta.observation.elements.find(e => !e.disabled)!
          return {
            requestId: invocation.requestId,
            adapterId: 'live-web',
            latencyMs: 2,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: target.ref },
              rationale: `Click ${target.name}`,
            }),
          }
        },
      },
    })

    expect(liveResult.outcome).toBe('win')
    expect(liveResult.shortCircuitCount).toBeGreaterThan(0)
    expect(recordedTurns.length).toBe(liveResult.steps)

    const replayReport = await replayRawTurnTrajectory(recordedTurns, {
      profile,
      comparePrompts: true,
      checkTierParity: true,
    })
    expect(replayReport.mismatches).toEqual([])
    expect(replayReport.parityPassed).toBe(true)
    expect(replayReport.replayedSteps).toBe(liveResult.steps)
    expect(replayReport.sessionResult.outcome).toBe('win')
    expect(replayReport.sessionResult.shortCircuitCount).toBe(liveResult.shortCircuitCount)
  })

  it('replays a recorded Pixel trajectory (with zoom tool call, dark transition, and achieved goal) with 100% prompt & step parity', async () => {
    const profile = createMockPixelGamepadAtomicProfile()
    const recordedTurns: AtomicRawTurnRecord[] = []
    let zoomedOnce = false

    const livePixel = await runAtomicGameAgentSession({
      profile,
      driver: createMockPixelGamepadAtomicSurface(),
      arm: 'airi-tiered-full',
      maxSteps: 12,
      sessionId: 'r0-pixel-live',
      enableModelGoalCompletion: true,
      dumpTrainingTrace: true,
      onRawTurn: (turn) => {
        recordedTurns.push(turn)
      },
      modelAdapter: {
        invoke: async (invocation) => {
          const meta = (invocation.metadata ?? {}) as {
            stepIndex: number
            observation: AtomicSurfaceObservation
          }
          if (meta.stepIndex === 1 && !zoomedOnce) {
            zoomedOnce = true
            return {
              requestId: invocation.requestId,
              adapterId: 'live-px',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'ui.screenshot',
                input: { label: 'corridor', region: [0.2, 0.2, 0.8, 0.8] },
                rationale: 'Inspect corridor crop',
              }),
            }
          }
          if (meta.observation.frameMetrics?.isDarkFrame) {
            return {
              requestId: invocation.requestId,
              adapterId: 'live-px',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'wait', ms: 800 },
                goalStatus: 'in_progress',
                rationale: 'Wait through transition',
              }),
            }
          }
          if (meta.observation.frameMetrics?.perceptualHash === 'ffffffff0000ffff') {
            return {
              requestId: invocation.requestId,
              adapterId: 'live-px',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'wait', ms: 500 },
                goalStatus: 'achieved',
                rationale: 'Sanctuary reached',
              }),
            }
          }
          return {
            requestId: invocation.requestId,
            adapterId: 'live-px',
            latencyMs: 2,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'press_key', key: 'right' },
              goalStatus: 'in_progress',
              rationale: 'Advance right',
            }),
          }
        },
      },
    })

    expect(livePixel.outcome).toBe('completed')
    expect(recordedTurns.length).toBe(livePixel.steps)

    const replayReport = await replayRawTurnTrajectory(recordedTurns, {
      comparePrompts: true,
      checkTierParity: true,
    })
    expect(replayReport.mismatches).toEqual([])
    expect(replayReport.parityPassed).toBe(true)
    expect(replayReport.sessionResult.outcome).toBe('completed')
  })
})
