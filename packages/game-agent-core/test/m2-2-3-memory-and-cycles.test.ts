import type {
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
} from '../src'

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  createGenericMemoryLedger,
  extractPersistentMemoryState,
  replayRawTurnTrajectory,
  runAtomicGameAgentSession,
  sanitizeMemoryNoteForObservation,
  upsertMemoryFact,
} from '../src'

const EPHEMERAL_REF_RE = /\b(?:e\d+|place-\d{3,}|(?:domscope-)?rev-[0-9a-f]{8})\b/i

function loadFixtureTurns(fileName: string): AtomicRawTurnRecord[] {
  const filePath = resolve(__dirname, 'fixtures', fileName)
  return readFileSync(filePath, 'utf8')
    .trim()
    .split(/\r?\n/)
    .map(line => JSON.parse(line) as AtomicRawTurnRecord)
}

describe('m2-2 ephemeral ref sanitization in memory writes & m2-3 state-graph 2..K cycle detection', () => {
  it('m2-2 unit & scratchpad: resolves visible e-refs to readable element names and rejects unmapped refs with scratchpad feedback', async () => {
    const context = {
      elements: [
        { ref: 'e33', name: '跳过无关', description: '' },
        { ref: 'e30', name: '查看墓穴食尸鬼', description: '' },
      ],
      knownPlaces: new Map([['place-001', 'pokecenter_exterior']]),
      currentSurfaceHashes: new Set(['rev-1234abcd']),
      semanticSceneLabel: 'board_turn1',
    }

    const mapped = sanitizeMemoryNoteForObservation(
      { key: 'hint_e33', fact: '放弃让过，改为点击 e33 跳过无关 或 click e30。' },
      context,
    )
    expect(mapped.accepted).toBe(true)
    if (mapped.accepted) {
      expect(mapped.key).toBe('hint_跳过无关')
      expect(mapped.fact).toContain('「跳过无关」')
      expect(mapped.fact).toContain('「查看墓穴食尸鬼」')
      expect(EPHEMERAL_REF_RE.test(`${mapped.key} ${mapped.fact}`)).toBe(false)
    }

    const unmapped = sanitizeMemoryNoteForObservation(
      { key: 'bad_ref', fact: '点击 e99 确认提交' },
      context,
    )
    expect(unmapped.accepted).toBe(false)

    // Verify end-to-end tool + act memoryNotes rejection surfaces in next-turn scratchpad
    let stepSeq = 0
    const makeDomObs = (n: number): AtomicSurfaceObservation => ({
      observationId: `dom-${n}`,
      surfaceHash: `rev-0000000${n}`,
      surfaceMode: 'dom',
      url: 'https://example.test/game',
      viewport: { width: 1280, height: 800 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: '跳过无关', disabled: false, bbox: { x: 100, y: 200, width: 80, height: 32 } },
        { ref: 'e2', role: 'button', tag: 'button', name: '让过', disabled: false, bbox: { x: 200, y: 200, width: 80, height: 32 } },
      ],
      capturedAt: '2026-12-10T12:00:00.000Z',
      evidenceRefs: [`ev-${n}`],
    })

    const driver: AtomicSurfaceDriver = {
      observe: async () => {
        stepSeq += 1
        return makeDomObs(stepSeq)
      },
      executeAction: async () => {
        stepSeq += 1
        const afterObservation = makeDomObs(stepSeq)
        return {
          dispatched: true,
          actionSummary: 'click 跳过无关',
          afterObservation,
          evidenceRefs: afterObservation.evidenceRefs,
        }
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'dom-mem-test',
      gameId: 'dom_mem_test',
      displayName: 'DOM Memory Sanitize Test',
      entryUrl: 'https://example.test/game',
      goal: 'Test memory write sanitization.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    }

    const userPrompts: string[] = []
    let call = 0
    const res = await runAtomicGameAgentSession({
      profile,
      driver,
      arm: 'airi-tiered-full',
      maxSteps: 2,
      modelAdapter: {
        invoke: async (inv) => {
          call += 1
          userPrompts.push((inv.input as { user: string }).user)
          if (call === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'mock',
              latencyMs: 5,
              output: '{"mode":"tool_call","capability":"memory.write","input":{"key":"bad_tool","scope":"strategy","fact":"click e88 missing"},"rationale":"try bad ref"}',
            }
          }
          if (call === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'mock',
              latencyMs: 5,
              output: '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"click valid","memoryNotes":[{"key":"good","scope":"strategy","fact":"click e1"},{"key":"bad_act","scope":"strategy","fact":"click e77"}]}',
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'mock',
            latencyMs: 5,
            output: '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"step 2","memoryNotes":[]}',
          }
        },
      },
    })

    expect(userPrompts[1]).toContain('Ephemeral element ref "e88" does not match any named element')
    expect(userPrompts[2]).toContain('[Memory Write Rejected]')
    expect(userPrompts[2]).toContain('e77')
    expect(res.memoryDigest).toContain('「跳过无关」')
    expect(EPHEMERAL_REF_RE.test(res.memoryDigest)).toBe(false)
  })

  it('m2-2 fixture gate: v42 Hegemony match-02 slice strips all ephemeral e-refs from memoryDigest and sharply cuts illegalActionLoops', async () => {
    const rawTurns = loadFixtureTurns('m2-2-hegemony-ephemeral-refs.v1.jsonl')
    expect(rawTurns).toHaveLength(24)

    const oldIllegalCount = rawTurns.filter(t => !t.dispatched).length
    expect(oldIllegalCount).toBe(10)
    const oldNotesWithEref = rawTurns.flatMap(t => t.memoryNotesWritten).filter(n => /\be\d+\b/i.test(`${n.key} ${n.fact}`))
    expect(oldNotesWithEref.length).toBeGreaterThanOrEqual(4)

    const report = await replayRawTurnTrajectory(rawTurns, {
      fixtureId: 'm2-2-hegemony-ephemeral-refs.v1.jsonl',
      tuning: { promptMode: 'v1-sft-compat' },
      comparePrompts: false,
      checkTierParity: false,
    })

    expect(EPHEMERAL_REF_RE.test(report.sessionResult.memoryDigest)).toBe(false)
    expect(report.sessionResult.memoryDigest).toContain('「秘密派遣 墓穴食尸鬼」')
    expect(report.sessionResult.illegalActionLoops).toBeLessThan(oldIllegalCount)
    expect(report.sessionResult.illegalActionLoops).toBeLessThanOrEqual(3)
  })

  it('m2-3 fixture gate 1 (pixel period-3): m2-v2struct T1 sign loop triggers loop_no_progress by end of 2nd period (<= step 10) and escalates Tier 2', async () => {
    const rawTurns = loadFixtureTurns('m2-3-pixel-t1-sign-cycle.v2.jsonl')
    expect(rawTurns).toHaveLength(15)
    expect(rawTurns.every(t => !t.openDiagnosisAfter)).toBe(true)

    const report = await replayRawTurnTrajectory(rawTurns, {
      fixtureId: 'm2-3-pixel-t1-sign-cycle.v2.jsonl',
      tuning: {
        promptMode: 'v2-structured',
        perception: { pixelTier2DualFrame: true },
      },
      comparePrompts: false,
      checkTierParity: false,
    })

    const loopStep = report.sessionResult.trace.find(s => s.diagnosticTriggerKind === 'loop_no_progress')
    expect(loopStep).toBeDefined()
    // Sign cycle starts at step 5 (`up -> a -> a`), so 2 full periods end at step 10.
    expect(loopStep!.stepIndex).toBeLessThanOrEqual(10)

    const nextStep = report.sessionResult.trace.find(s => s.stepIndex === loopStep!.stepIndex + 1)
    expect(nextStep?.executedTier).toBe('tier2_escalated')
    expect(['press_key up', 'press_key a']).not.toContain(nextStep?.actionSummary)
  })

  it('m2-3 fixture gate 2 (DOM period-3/4): v42 v1 Hegemony dispatch loop triggers loop_no_progress within 2 periods and breaks the cycle', async () => {
    const rawTurns = loadFixtureTurns('m2-3-hegemony-dispatch-cycle.v1.jsonl')
    expect(rawTurns).toHaveLength(17)
    expect(rawTurns.every(t => !t.openDiagnosisAfter)).toBe(true)

    const report = await replayRawTurnTrajectory(rawTurns, {
      fixtureId: 'm2-3-hegemony-dispatch-cycle.v1.jsonl',
      tuning: { promptMode: 'v1-sft-compat' },
      comparePrompts: false,
      checkTierParity: false,
    })

    const loopStep = report.sessionResult.trace.find(s => s.diagnosticTriggerKind === 'loop_no_progress')
    expect(loopStep).toBeDefined()
    expect(loopStep!.stepIndex).toBeLessThanOrEqual(8)

    const nextStep = report.sessionResult.trace.find(s => s.stepIndex === loopStep!.stepIndex + 1)
    expect(nextStep?.executedTier).toBe('tier2_escalated')
    expect([
      'click 秘密派遣 职业杀手',
      'click 前往高亮对象',
      'click 取消选目标',
    ]).not.toContain(nextStep?.actionSummary)
  })

  it('m2-3 fixture gate 3 (pixel period-2 spatial oscillation): v42 endgame T4 tree up x4 <-> down x4 triggers loop_no_progress at end of 2nd period', async () => {
    const rawTurns = loadFixtureTurns('m2-3-pixel-t4-tree-cycle.v1.jsonl')
    expect(rawTurns).toHaveLength(12)

    const report = await replayRawTurnTrajectory(rawTurns, {
      fixtureId: 'm2-3-pixel-t4-tree-cycle.v1.jsonl',
      tuning: { promptMode: 'v1-sft-compat' },
      comparePrompts: false,
      checkTierParity: false,
    })

    const loopStep = report.sessionResult.trace.find(s => s.diagnosticTriggerKind === 'loop_no_progress')
    expect(loopStep).toBeDefined()
    // Slice step 1 moves right x4 to tree front; steps 2..5 execute `up x4 -> down x4 -> up x4 -> down x4` (2 full periods -> step 5).
    expect(loopStep!.stepIndex).toBeLessThanOrEqual(5)

    const nextStep = report.sessionResult.trace.find(s => s.stepIndex === loopStep!.stepIndex + 1)
    expect(nextStep?.executedTier).toBe('tier2_escalated')
    expect(nextStep?.actionSummary).not.toMatch(/^press_key (?:up|down)\b/)
  })

  it('p1-1 place-xxx intra-episode preservation & cross-episode isolation: distinct unlabeled place-001 and place-005 facts never collide in episode Working Memory and never leak into persistent memory', async () => {
    const context = {
      elements: [],
      knownPlaces: new Map([
        ['place-001', ''],
        ['place-005', ''],
        ['place-009', 'mt_moon_exit_hall'],
      ]),
      currentSurfaceHashes: new Set(['rev-abcd1234']),
      semanticSceneLabel: 'pixel_scene',
    }

    const p1 = sanitizeMemoryNoteForObservation(
      { key: 'place-001-layout', fact: 'South exit leads outside from place-001', lifetime: 'episode' },
      context,
    )
    const p5 = sanitizeMemoryNoteForObservation(
      { key: 'place-005-layout', fact: 'Counter is north at place-005', lifetime: 'episode' },
      context,
    )
    expect(p1.accepted).toBe(true)
    expect(p5.accepted).toBe(true)
    if (p1.accepted && p5.accepted) {
      expect(p1.key).toBe('place-001-layout')
      expect(p5.key).toBe('place-005-layout')
      expect(p1.key).not.toBe(p5.key)
      expect(p1.fact).toContain('place-001')
      expect(p5.fact).toContain('place-005')
    }

    // Unknown/hallucinated place ID is still rejected even in episode lifetime
    const unknownPlace = sanitizeMemoryNoteForObservation(
      { key: 'place-999-layout', fact: 'Hallucinated place-999', lifetime: 'episode' },
      context,
    )
    expect(unknownPlace.accepted).toBe(false)

    // Unlabeled place ID cannot be promoted to persistent lifetime, whereas labeled place-009 rewrites cleanly
    const unlabeledPersistent = sanitizeMemoryNoteForObservation(
      { key: 'place-001-rule', fact: 'Persistent note referencing place-001', lifetime: 'persistent' },
      context,
    )
    expect(unlabeledPersistent.accepted).toBe(false)

    const labeledPersistent = sanitizeMemoryNoteForObservation(
      { key: 'place-009-rule', fact: 'Exit ladder located in place-009', lifetime: 'persistent' },
      context,
    )
    expect(labeledPersistent.accepted).toBe(true)
    if (labeledPersistent.accepted) {
      expect(labeledPersistent.key).toBe('mt_moon_exit_hall-rule')
      expect(labeledPersistent.fact).toBe('Exit ladder located in mt_moon_exit_hall')
    }

    // Defense-in-depth check on extractPersistentMemoryState: zero place-xxx leaks across episodes
    let ledger = createGenericMemoryLedger()
    if (p1.accepted && p5.accepted && labeledPersistent.accepted) {
      ledger = upsertMemoryFact(ledger, { key: p1.key, scope: 'map', fact: p1.fact, lifetime: 'episode', stepIndex: 1 })
      ledger = upsertMemoryFact(ledger, { key: p5.key, scope: 'map', fact: p5.fact, lifetime: 'episode', stepIndex: 2 })
      ledger = upsertMemoryFact(ledger, { key: labeledPersistent.key, scope: 'map', fact: labeledPersistent.fact, lifetime: 'persistent', stepIndex: 3 })
      ledger = upsertMemoryFact(ledger, { key: 'forged_place-001', scope: 'map', fact: 'forged persistent place-001', lifetime: 'persistent', stepIndex: 4 })
    }
    expect(Object.keys(ledger.facts)).toContain('place-001-layout')
    expect(Object.keys(ledger.facts)).toContain('place-005-layout')

    const persisted = extractPersistentMemoryState(ledger)
    expect(Object.keys(persisted.facts)).toEqual(['mt_moon_exit_hall-rule'])
    expect(/\bplace-\d{3,}\b/i.test(JSON.stringify(persisted))).toBe(false)

    // End-to-end session test across two distinct unlabeled visual places
    const hashes = ['0000000000000000', 'ffffffffffffffff', 'ffffffffffffffff', 'ffffffffffffffff']
    let obsIdx = 0
    const makePixelObs = (): AtomicSurfaceObservation => {
      const phash = hashes[Math.min(obsIdx, hashes.length - 1)]!
      obsIdx += 1
      return {
        observationId: `px-${obsIdx}`,
        surfaceHash: `hash-${obsIdx}`,
        surfaceMode: 'pixel',
        viewport: { width: 480, height: 320 },
        hasCanvas: false,
        hasActiveDialog: false,
        availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
        frameMetrics: {
          frameNumber: obsIdx * 30,
          meanLuminance: 140,
          isDarkFrame: false,
          perceptualHash: phash,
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
          pixelDiffRatio: 0.42,
        },
        screenshotBase64: 'RlJBTUU=',
        capturedAt: '2026-12-10T12:00:00.000Z',
        evidenceRefs: [`px-${obsIdx}`],
      }
    }

    const userPrompts: string[] = []
    let turnCall = 0
    const sessionRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'px-place-test',
        gameId: 'px_place_test',
        displayName: 'Pixel Place Non-Collision Test',
        entryUrl: 'headless://vbam/test',
        goal: 'Explore two rooms without memory key collision.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      tuning: { promptMode: 'v2.2' },
      driver: {
        observe: async () => makePixelObs(),
        executeAction: async () => {
          const afterObservation = makePixelObs()
          return {
            dispatched: true,
            actionSummary: 'press_key up',
            afterObservation,
            evidenceRefs: afterObservation.evidenceRefs,
          }
        },
      },
      modelAdapter: {
        invoke: async (inv) => {
          turnCall += 1
          userPrompts.push((inv.input as { user: string }).user)
          if (turnCall === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'mock',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'press_key', key: 'up' },
                goalStatus: 'in_progress',
                rationale: 'Record place-001 layout',
                memoryNotes: [{ key: 'place-001-layout', scope: 'map', fact: 'Entrance mat is south at place-001' }],
              }),
            }
          }
          if (turnCall === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'mock',
              latencyMs: 2,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'press_key', key: 'up' },
                goalStatus: 'in_progress',
                rationale: 'Record place-002 layout and attempt invalid persistent place-002 note',
                memoryNotes: [
                  { key: 'place-002-layout', scope: 'map', fact: 'Healing counter is north at place-002' },
                  { key: 'place-002-persist', scope: 'map', fact: 'Illegal persistent place-002', lifetime: 'persistent' },
                ],
              }),
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'mock',
            latencyMs: 2,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'wait', ms: 500 },
              goalStatus: 'in_progress',
              rationale: 'Verify working memory',
              memoryNotes: [],
            }),
          }
        },
      },
    })

    expect(sessionRes.memoryDigest).toContain('place-001-layout: Entrance mat is south at place-001')
    expect(sessionRes.memoryDigest).toContain('place-002-layout: Healing counter is north at place-002')
    expect(sessionRes.memoryDigest).not.toContain('visited_scene')
    expect(userPrompts[2]).toContain('[Memory Write Rejected]')
    expect(userPrompts[2]).toContain('cannot be stored in persistent memory')
  })
})
