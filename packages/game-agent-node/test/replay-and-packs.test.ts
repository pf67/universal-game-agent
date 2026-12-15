import type {
  AtomicExpectedReplayDiff,
  AtomicRawTurnRecord,
} from '@proj-airi/game-agent-core'

import { existsSync, readFileSync } from 'node:fs'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

import {
  classifyTextConsequence,
  DEFAULT_COMMON_UI_LEXICON,
  runAtomicGameAgentSession,
} from '@proj-airi/game-agent-core'
import {
  createMockCardArenaAtomicProfile,
  createMockCardArenaAtomicSurface,
} from '@proj-airi/game-agent-core/testing'
import { describe, expect, it } from 'vitest'

import {
  loadConsequenceLexiconFromFile,
  loadConsequenceLexiconSync,
  loadGameKnowledgePackFromFile,
  loadGameKnowledgePackSync,
  loadRuntimeTuningSync,
  parseRunPolicyCliFlags,
  replayRawTurnsJsonlFile,
} from '../src'

describe('@proj-airi/game-agent-node pack loader, tuning loader, and JSONL trajectory replay', () => {
  it('loads and validates externalized common-ui.json pack and RuntimeTuning overrides', async () => {
    const packPath = resolve(__dirname, '../../../services/game-data-flywheel/config/packs/common-ui.json')
    const syncPack = loadConsequenceLexiconSync(packPath)
    const asyncPack = await loadConsequenceLexiconFromFile(packPath)

    expect(syncPack.packId).toBe('common-ui')
    expect(asyncPack).toEqual(syncPack)
    expect(syncPack.consequences).toEqual(DEFAULT_COMMON_UI_LEXICON.consequences)
    expect(classifyTextConsequence('关闭弹窗', syncPack)).toBe('reversible_nav')
    expect(classifyTextConsequence('离开房间', syncPack)).toBe('irreversible')

    const defaultTuning = loadRuntimeTuningSync()
    expect(defaultTuning.promptMode).toBe('v1-sft-compat')
    const inlineTuning = loadRuntimeTuningSync('{"promptMode":"v2-structured","perception":{"darkFrameLuminance":15}}')
    expect(inlineTuning.promptMode).toBe('v2-structured')
    expect(inlineTuning.perception.darkFrameLuminance).toBe(15)

    const hegemonyPackPath = resolve(__dirname, '../../../services/game-data-flywheel/config/packs/hidden-world-hegemony.json')
    const pokemonPackPath = resolve(__dirname, '../../../services/game-data-flywheel/config/packs/pokemon-firered.json')
    const hegemonyPack = loadGameKnowledgePackSync(hegemonyPackPath)
    const pokemonPack = await loadGameKnowledgePackFromFile(pokemonPackPath)
    expect(hegemonyPack.packId).toBe('hidden-world-hegemony')
    expect(hegemonyPack.rules.length).toBeGreaterThanOrEqual(4)
    expect(pokemonPack.packId).toBe('pokemon-firered')
    expect(pokemonPack.rules.length).toBeGreaterThanOrEqual(3)

    const hegemonySuitePath = resolve(__dirname, '../../../services/game-data-flywheel/config/hegemony_validation_suite.json')
    const hegemonySuite = JSON.parse(readFileSync(hegemonySuitePath, 'utf8')) as { goal: string, intent?: string, knowledgePackPath?: string }
    expect(hegemonySuite.goal.length).toBeLessThanOrEqual(80)
    expect(hegemonySuite.goal).not.toContain('1)')
    expect(hegemonySuite.knowledgePackPath).toBe('services/game-data-flywheel/config/packs/hidden-world-hegemony.json')

    const parsedPolicy = parseRunPolicyCliFlags({ knowledge: 'pack', checkpoint: 'exploration' })
    expect(parsedPolicy).toEqual({
      knowledge: 'pack',
      checkpoint: 'exploration',
      crossEpisodeMemory: 'off',
      humanEscalation: 'off',
    })
  })

  it('writes and replays an sft_raw_turns.jsonl file from disk with 100% prompt, tier, and action parity', async () => {
    const turns: AtomicRawTurnRecord[] = []
    const profile = createMockCardArenaAtomicProfile()

    await runAtomicGameAgentSession({
      profile,
      driver: createMockCardArenaAtomicSurface({ targetScore: 4 }),
      arm: 'airi-tiered-full',
      maxSteps: 14,
      sessionId: 'node-jsonl-replay-test',
      dumpTrainingTrace: true,
      onRawTurn: (turn) => {
        turns.push(turn)
      },
      modelAdapter: {
        invoke: async (invocation) => {
          const meta = (invocation.metadata ?? {}) as {
            observation: { elements: Array<{ ref: string, name: string, disabled: boolean }> }
          }
          const btn = meta.observation.elements.find(e => !e.disabled && e.name === 'Practice Bot 1v1')
            ?? meta.observation.elements.find(e => !e.disabled && e.name === 'Launch Match')
            ?? meta.observation.elements.find(e => !e.disabled && e.name === 'Play Tactical Unit')
            ?? meta.observation.elements.find(e => !e.disabled && e.name === 'Deploy Zone Alpha')
            ?? meta.observation.elements.find(e => !e.disabled && e.name === 'Yield Turn')
            ?? meta.observation.elements.find(e => !e.disabled)!
          return {
            requestId: invocation.requestId,
            adapterId: 'node-test-model',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: btn.ref },
              rationale: `Click ${btn.name}`,
            }),
          }
        },
      },
    })

    const workDir = await mkdtemp(join(tmpdir(), 'airi-r0-replay-'))
    try {
      const jsonlPath = join(workDir, 'sft_raw_turns.jsonl')
      await writeFile(jsonlPath, `${turns.map(t => JSON.stringify(t)).join('\n')}\n`, 'utf8')

      const report = await replayRawTurnsJsonlFile(jsonlPath, {
        comparePrompts: true,
        checkTierParity: true,
      })
      expect(report.parityPassed).toBe(true)
      expect(report.mismatches).toEqual([])
      expect(report.recordedSteps).toBe(turns.length)
    }
    finally {
      await rm(workDir, { recursive: true, force: true })
    }
  })

  it('replays committed pre-refactor v1 Hegemony trajectory fixture through replayRawTurnsJsonlFile with strict prompt & tier parity', async () => {
    const fixtureJsonl = resolve(
      __dirname,
      '../../game-agent-core/test/fixtures/hegemony-teacher-p1.v1.jsonl',
    )
    const expectedDiffsPath = resolve(
      __dirname,
      '../../game-agent-core/test/fixtures/expected-diffs.json',
    )
    expect(existsSync(fixtureJsonl)).toBe(true)
    const expectedDiffs = JSON.parse(
      readFileSync(expectedDiffsPath, 'utf8'),
    ) as AtomicExpectedReplayDiff[]

    const report = await replayRawTurnsJsonlFile(fixtureJsonl, {
      fixtureId: 'hegemony-teacher-p1.v1.jsonl',
      comparePrompts: true,
      checkTierParity: true,
      expectedDiffs,
    })
    expect(report.mismatches).toEqual([])
    expect(report.unusedExpectedDiffs).toEqual([])
    expect(report.parityPassed).toBe(true)
  })
})
