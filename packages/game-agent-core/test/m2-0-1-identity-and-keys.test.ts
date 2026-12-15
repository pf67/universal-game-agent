import type {
  AgentModelIdentity,
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
} from '../src'

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  replayRawTurnTrajectory,
  runAtomicGameAgentSession,
} from '../src'

const PIXEL_PROFILE: GameValidationProfile = {
  profileId: 'test-pixel-m2',
  gameId: 'pixel_m2_test',
  displayName: 'Pixel M2 Test',
  entryUrl: 'headless://vbam/test',
  goal: 'Move right along the forest path using declared gamepad keys.',
  safetyPolicy: { forbiddenTextPatterns: [] },
}

function makePixelObs(seq: number): AtomicSurfaceObservation {
  return {
    observationId: `obs-${seq}`,
    surfaceHash: `px-hash-${seq}`,
    surfaceMode: 'pixel',
    viewport: { width: 480, height: 320 },
    hasCanvas: false,
    hasActiveDialog: false,
    availableKeys: ['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select'],
    frameMetrics: {
      frameNumber: seq * 30,
      meanLuminance: 112,
      isDarkFrame: false,
      perceptualHash: seq === 1 ? '058e0c1802205510' : '81410428554a18a4',
      diffFromStart: seq === 1 ? 0 : 0.08,
    },
    visibleTextBlocks: [],
    elements: [],
    diffFromPrevious: {
      changed: seq > 1,
      addedElements: [],
      removedElements: [],
      changedElements: [],
      addedTextSnippets: [],
      removedTextSnippets: [],
      pixelDiffRatio: seq > 1 ? 0.08 : 0,
    },
    screenshotBase64: `b64-${seq}`,
    capturedAt: '2026-12-10T12:00:00.000Z',
    evidenceRefs: [`ev-${seq}`],
  }
}

describe('m2-0 model identity provenance & m2-1 declaredKeys contract enforcement', () => {
  it('m2-0 & m2-1: records modelIdentity in session/raw turns and retries undeclared press_key in-turn without dispatching', async () => {
    let obsSeq = 0
    const dispatchedKeys: string[] = []
    const driver: AtomicSurfaceDriver = {
      capabilities: {
        clockModel: 'stepped_paused',
        inputModes: ['gamepad'],
        declaredKeys: ['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select'],
      },
      observe: async () => {
        obsSeq += 1
        return makePixelObs(obsSeq)
      },
      executeAction: async ({ action }) => {
        if (action.op === 'press_key')
          dispatchedKeys.push(action.key)
        obsSeq += 1
        const afterObservation = makePixelObs(obsSeq)
        return {
          dispatched: true,
          actionSummary: action.op === 'press_key' ? `press_key ${action.key}` : action.op,
          afterObservation,
          evidenceRefs: afterObservation.evidenceRefs,
        }
      },
    }

    const promptsSeen: string[] = []
    let callCount = 0
    const modelIdentity: AgentModelIdentity = {
      baseUrl: 'http://127.0.0.1:18080/v1',
      modelAlias: 'qwen4-35b-a3b',
      weightsPath: 'G:/AI/airi/tmp/game-data-flywheel/v4_exports/run_g4_real_20261210_091057/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt',
      weightsSha256Prefix: 'fd4fd31436f6d819',
      serverConfigHash: 'cfg-4f8a21c9d103',
      provider: 'basalt',
    }

    const rawTurns: AtomicRawTurnRecord[] = []
    const result = await runAtomicGameAgentSession({
      profile: PIXEL_PROFILE,
      driver,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      modelIdentity,
      dumpTrainingTrace: true,
      onRawTurn: (turn) => {
        rawTurns.push(turn)
      },
      modelAdapter: {
        invoke: async (inv) => {
          callCount += 1
          const input = inv.input as { user: string }
          promptsSeen.push(input.user)
          if (callCount === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'mock',
              latencyMs: 10,
              output: '{"mode":"act","action":{"op":"press_key","key":"d","repeat":4},"goalStatus":"in_progress","rationale":"move right with WASD d","memoryNotes":[]}',
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'mock',
            latencyMs: 10,
            output: '{"mode":"act","action":{"op":"press_key","key":"right","repeat":2},"goalStatus":"in_progress","rationale":"use declared gamepad key right","memoryNotes":[]}',
          }
        },
      },
    })

    expect(callCount).toBe(2)
    expect(dispatchedKeys).toEqual(['right'])
    expect(result.illegalActionLoops).toBe(0)
    expect(result.trace[0]?.dispatched).toBe(true)
    expect(result.trace[0]?.actionSummary).toBe('press_key right x2')
    expect(promptsSeen[1]).toContain('Undeclared press_key "d"')
    expect(promptsSeen[1]).toContain('Allowed keys: [up, down, left, right, a, b, start, select]')

    expect(result.modelIdentity).toEqual(modelIdentity)
    expect(result.promptFormatVersion).toBe('v1-sft-compat')
    expect(rawTurns).toHaveLength(1)
    expect(rawTurns[0]?.modelIdentity).toEqual(modelIdentity)
    expect(rawTurns[0]?.promptFormatVersion).toBe('v1-sft-compat')
  })

  it('m2-1 fixture gate: v42 T4 (v1) steps 1-6 eliminates all 5 dispatched=false undeclared press_key d failures', async () => {
    const filePath = resolve(__dirname, 'fixtures/m2-1-pixel-t4-undeclared-keys.v1.jsonl')
    const rawTurns = readFileSync(filePath, 'utf8')
      .trim()
      .split(/\r?\n/)
      .map(line => JSON.parse(line) as AtomicRawTurnRecord)

    expect(rawTurns).toHaveLength(6)
    const oldFailedDispatches = rawTurns.filter(t => !t.dispatched)
    expect(oldFailedDispatches).toHaveLength(5)

    const report = await replayRawTurnTrajectory(rawTurns, {
      fixtureId: 'm2-1-pixel-t4-undeclared-keys.v1.jsonl',
      tuning: { promptMode: 'v1-sft-compat' },
      comparePrompts: false,
      checkTierParity: false,
    })

    const allowed = new Set(['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select'])
    expect(report.sessionResult.illegalActionLoops).toBe(0)
    expect(report.sessionResult.trace.filter(s => !s.dispatched)).toHaveLength(0)
    for (const step of report.sessionResult.trace) {
      if (step.actionOp === 'press_key') {
        const keyName = step.selectedTargetKey?.replace(/^key:/, '') ?? ''
        expect(allowed.has(keyName)).toBe(true)
      }
    }
  })

  it('m2-1 fixture gate: v42 T5 (v2) steps 1-10 eliminates all 5 dispatched=false undeclared press_key w/d failures', async () => {
    const filePath = resolve(__dirname, 'fixtures/m2-1-pixel-t5-undeclared-keys.v2.jsonl')
    const rawTurns = readFileSync(filePath, 'utf8')
      .trim()
      .split(/\r?\n/)
      .map(line => JSON.parse(line) as AtomicRawTurnRecord)

    expect(rawTurns).toHaveLength(10)
    const oldFailedDispatches = rawTurns.filter(t => !t.dispatched)
    expect(oldFailedDispatches).toHaveLength(5)

    const report = await replayRawTurnTrajectory(rawTurns, {
      fixtureId: 'm2-1-pixel-t5-undeclared-keys.v2.jsonl',
      tuning: {
        promptMode: 'v2-structured',
        perception: { pixelTier2DualFrame: true },
      },
      comparePrompts: false,
      checkTierParity: false,
    })

    const allowed = new Set(['up', 'down', 'left', 'right', 'a', 'b', 'start', 'select'])
    expect(report.sessionResult.illegalActionLoops).toBe(0)
    expect(report.sessionResult.trace.filter(s => !s.dispatched)).toHaveLength(0)
    for (const step of report.sessionResult.trace) {
      if (step.actionOp === 'press_key') {
        const keyName = step.selectedTargetKey?.replace(/^key:/, '') ?? ''
        expect(allowed.has(keyName)).toBe(true)
      }
    }
  })
})
