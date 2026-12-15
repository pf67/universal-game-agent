import type {
  AtomicExpectedReplayDiff,
  AtomicRawTurnRecord,
} from '../src'

import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import { replayRawTurnTrajectory } from '../src'

const COMMITTED_V1_FIXTURES = [
  'hegemony-teacher-p1.v1.jsonl',
  'pixel-t1-center-entry.v1.jsonl',
  'pixel-t2-indoor-heal.v1.jsonl',
  'pixel-t3-wild-battle.v1.jsonl',
  'pixel-t4-item-forest.v1.jsonl',
  'pixel-t5-mtmoon-recovery.v1.jsonl',
] as const

const COMMITTED_V2_FIXTURES = [
  'hegemony-match01.v2.jsonl',
  'pixel-t4-item-forest.v2.jsonl',
] as const

const COMMITTED_V2_1_GOLDEN_FIXTURES = [
  'm2-5-hegemony.v2_1.jsonl',
  'm2-5-pixel-t4-topology.v2_1.jsonl',
] as const

const COMMITTED_V2_2_GOLDEN_FIXTURES = [
  'm2-5-hegemony.v2_2.jsonl',
  'm2-5-pixel-t1-place-memory.v2_2.jsonl',
  'm2-5-pixel-t4-topology.v2_2.jsonl',
] as const

const ZERO_DIFF_V1_FIXTURES = new Set<string>([
  'pixel-t1-center-entry.v1.jsonl',
  'pixel-t2-indoor-heal.v1.jsonl',
  'pixel-t3-wild-battle.v1.jsonl',
  'pixel-t5-mtmoon-recovery.v1.jsonl',
])

describe('p0-2, p0-3 & m2 v1/v2/v2.1/v2.2 trajectory byte-exact prompt, tier & action parity gate', () => {
  const fixturesDir = resolve(__dirname, 'fixtures')
  const expectedDiffsPath = resolve(fixturesDir, 'expected-diffs.json')
  const expectedDiffs = JSON.parse(
    readFileSync(expectedDiffsPath, 'utf8'),
  ) as AtomicExpectedReplayDiff[]

  it('requires every registered expected-diffs.json entry to carry non-empty fixtureId and reason', () => {
    const allowedFixtures = new Set<string>([
      ...COMMITTED_V1_FIXTURES,
      ...COMMITTED_V2_FIXTURES,
      ...COMMITTED_V2_1_GOLDEN_FIXTURES,
      ...COMMITTED_V2_2_GOLDEN_FIXTURES,
    ])
    for (const entry of expectedDiffs) {
      expect(entry.fixtureId).toBeTruthy()
      expect(allowedFixtures.has(entry.fixtureId!)).toBe(true)
      expect(entry.reason.trim().length).toBeGreaterThan(10)
    }
  })

  for (const fixtureName of COMMITTED_V1_FIXTURES) {
    it(`replays committed v1 trajectory ${fixtureName} with byte-exact v1-sft-compat prompts, tier parity, and zero unapproved diffs`, async () => {
      const filePath = resolve(fixturesDir, fixtureName)
      expect(existsSync(filePath), `Missing committed v1 fixture ${filePath}`).toBe(true)

      const rawTurns = readFileSync(filePath, 'utf8')
        .split(/\r?\n/)
        .map(line => line.trim())
        .filter(Boolean)
        .map(line => JSON.parse(line) as AtomicRawTurnRecord)

      expect(rawTurns.length).toBeGreaterThanOrEqual(6)

      const report = await replayRawTurnTrajectory(rawTurns, {
        fixtureId: fixtureName,
        tuning: { promptMode: 'v1-sft-compat' },
        comparePrompts: true,
        checkTierParity: true,
        expectedDiffs,
      })

      expect(report.mismatches).toEqual([])
      expect(report.unusedExpectedDiffs).toEqual([])
      expect(report.parityPassed).toBe(true)
      if (ZERO_DIFF_V1_FIXTURES.has(fixtureName)) {
        expect(report.approvedDiffStepCount).toBe(0)
        expect(report.postDivergenceStepCount).toBe(0)
        expect(report.postDivergenceDiffStepCount).toBe(0)
      }
      else if (fixtureName === 'pixel-t4-item-forest.v1.jsonl') {
        expect(report.approvedDiffStepCount).toBe(1)
        expect(report.postDivergenceStepCount).toBe(11)
      }
      else if (fixtureName === 'hegemony-teacher-p1.v1.jsonl') {
        expect(report.approvedDiffStepCount).toBe(1)
        expect(report.postDivergenceStepCount).toBe(1)
      }
    })
  }

  for (const fixtureName of COMMITTED_V2_FIXTURES) {
    it(`replays committed v2-structured golden trajectory ${fixtureName} with byte-exact v2 prompts, dual-frame, tier parity, and zero diffs`, async () => {
      const filePath = resolve(fixturesDir, fixtureName)
      expect(existsSync(filePath), `Missing committed v2 golden fixture ${filePath}`).toBe(true)

      const rawTurns = readFileSync(filePath, 'utf8')
        .split(/\r?\n/)
        .map(line => line.trim())
        .filter(Boolean)
        .map(line => JSON.parse(line) as AtomicRawTurnRecord)

      expect(rawTurns.length).toBeGreaterThanOrEqual(16)

      const report = await replayRawTurnTrajectory(rawTurns, {
        fixtureId: fixtureName,
        tuning: {
          promptMode: 'v2-structured',
          perception: { pixelTier2DualFrame: true },
        },
        comparePrompts: true,
        checkTierParity: true,
        expectedDiffs,
      })

      expect(report.mismatches).toEqual([])
      expect(report.unusedExpectedDiffs).toEqual([])
      expect(report.postDivergenceDiffs).toEqual([])
      expect(report.parityPassed).toBe(true)
    })
  }

  for (const fixtureName of COMMITTED_V2_1_GOLDEN_FIXTURES) {
    it(`enforces frozen v2.1 byte-exact prompt contract on golden fixture ${fixtureName} (any byte change requires version bump)`, async () => {
      const filePath = resolve(fixturesDir, fixtureName)
      expect(existsSync(filePath), `Missing committed v2.1 golden fixture ${filePath}`).toBe(true)

      const rawTurns = readFileSync(filePath, 'utf8')
        .split(/\r?\n/)
        .map(line => line.trim())
        .filter(Boolean)
        .map(line => JSON.parse(line) as AtomicRawTurnRecord)

      expect(rawTurns.length).toBeGreaterThanOrEqual(16)
      for (const turn of rawTurns)
        expect(turn.promptFormatVersion).toBe('v2.1')

      const report = await replayRawTurnTrajectory(rawTurns, {
        fixtureId: fixtureName,
        tuning: {
          promptMode: 'v2.1',
          perception: { pixelTier2DualFrame: true },
        },
        comparePrompts: true,
        checkTierParity: true,
      })

      expect(report.mismatches).toEqual([])
      expect(report.unusedExpectedDiffs).toEqual([])
      expect(report.postDivergenceDiffs).toEqual([])
      expect(report.approvedDiffStepCount).toBe(0)
      expect(report.postDivergenceStepCount).toBe(0)
      expect(report.parityPassed).toBe(true)
    })
  }

  for (const fixtureName of COMMITTED_V2_2_GOLDEN_FIXTURES) {
    it(`enforces frozen v2.2 byte-exact prompt contract on golden fixture ${fixtureName} (preserving intra-episode place-xxx & topology)`, async () => {
      const filePath = resolve(fixturesDir, fixtureName)
      expect(existsSync(filePath), `Missing committed v2.2 golden fixture ${filePath}`).toBe(true)

      const rawTurns = readFileSync(filePath, 'utf8')
        .split(/\r?\n/)
        .map(line => line.trim())
        .filter(Boolean)
        .map(line => JSON.parse(line) as AtomicRawTurnRecord)

      expect(rawTurns.length).toBeGreaterThanOrEqual(6)
      for (const turn of rawTurns)
        expect(turn.promptFormatVersion).toBe('v2.2')

      if (fixtureName === 'm2-5-pixel-t1-place-memory.v2_2.jsonl') {
        const lastPrompt = rawTurns.at(-1)!.llmAttempts[0]!.userPrompt
        expect(lastPrompt).toContain('place-001')
        expect(lastPrompt).not.toContain('visited_scene')
      }

      const report = await replayRawTurnTrajectory(rawTurns, {
        fixtureId: fixtureName,
        tuning: {
          promptMode: 'v2.2',
          perception: { pixelTier2DualFrame: true },
        },
        comparePrompts: true,
        checkTierParity: true,
      })

      expect(report.mismatches).toEqual([])
      expect(report.unusedExpectedDiffs).toEqual([])
      expect(report.postDivergenceDiffs).toEqual([])
      expect(report.approvedDiffStepCount).toBe(0)
      expect(report.postDivergenceStepCount).toBe(0)
      expect(report.parityPassed).toBe(true)
    })
  }
})
