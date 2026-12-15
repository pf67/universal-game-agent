import type {
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameKnowledgePack,
  GameValidationProfile,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  classifyTextConsequence,
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_RUN_POLICY,
  mergeConsequenceLexiconWithPack,
  resolveRunPolicy,
  retrieveRelevantKnowledgeRules,
  runAtomicGameAgentSession,
} from '../src'

describe('m3-2 GameKnowledgePack, RunPolicy cold-start isolation (I5), and audit stamping (I8)', () => {
  const samplePack: GameKnowledgePack = {
    packId: 'test-card-pack',
    gameId: 'test_card_game',
    version: '1.0.0',
    defaultIntent: 'Win the 1v1 match by reaching 8 influence points.',
    consequenceOverrides: {
      online_match: ['排位天梯直连'],
    },
    rules: [
      {
        ruleId: 'rule-dispatch-region',
        keywords: ['秘密派遣', '合法落点'],
        priority: 12,
        summary: 'After clicking dispatch, click a region button marked +badge="合法落点" and confirm.',
      },
      {
        ruleId: 'rule-unrelated-shop',
        keywords: ['军火黑市商店'],
        priority: 8,
        summary: 'Spend gold coins in the black market shop between rounds.',
      },
      {
        ruleId: 'rule-scenario-t4-only',
        keywords: ['道具'],
        scenarioIds: ['T4_only'],
        priority: 10,
        summary: 'Pick up the pokeball item before moving north.',
      },
    ],
  }

  const baseObs: AtomicSurfaceObservation = {
    observationId: 'obs-m3-2-1',
    surfaceHash: 'hash-m3-2-1',
    viewport: { width: 1280, height: 800 },
    hasCanvas: false,
    hasActiveDialog: false,
    visibleTextBlocks: [
      { region: '地区 1', text: '上海 合法落点 道具' },
    ],
    elements: [
      {
        ref: 'e1',
        role: 'button',
        tag: 'button',
        name: '查看地区1 上海',
        disabled: false,
        bbox: { x: 120, y: 240, width: 200, height: 48 },
        containerBadgeDelta: ['合法落点'],
      },
    ],
    capturedAt: '2026-12-11T00:00:00.000Z',
    evidenceRefs: ['test:m3-2'],
  }

  const sampleProfile: GameValidationProfile = {
    profileId: 'test-card-profile',
    gameId: 'test_card_game',
    displayName: 'Test Card Game',
    entryUrl: 'https://mock.local/',
    goal: 'Legacy verbose goal string kept only for v1/v2 replay parity.',
    intent: 'Reach 8 points in a 1v1 bot match.',
    safetyPolicy: {
      forbiddenTextPatterns: [],
    },
  }

  it('enforces cold-start defaults and blocks 100% of knowledge pack rules & consequence overrides when knowledge === "none"', async () => {
    expect(resolveRunPolicy()).toEqual(DEFAULT_RUN_POLICY)
    expect(DEFAULT_RUN_POLICY).toEqual({
      knowledge: 'none',
      checkpoint: 'forbidden',
      crossEpisodeMemory: 'off',
      humanEscalation: 'off',
    })

    const noneRetrieved = retrieveRelevantKnowledgeRules({
      pack: samplePack,
      runPolicy: DEFAULT_RUN_POLICY,
      observation: baseObs,
    })
    expect(noneRetrieved.formattedBlock).toBe('')
    expect(noneRetrieved.usedRuleIds).toEqual([])

    const mergedNone = mergeConsequenceLexiconWithPack(DEFAULT_COMMON_UI_LEXICON, samplePack, DEFAULT_RUN_POLICY)
    expect(classifyTextConsequence('排位天梯直连', mergedNone)).toBe('neutral')

    const mergedPack = mergeConsequenceLexiconWithPack(
      DEFAULT_COMMON_UI_LEXICON,
      samplePack,
      resolveRunPolicy({ knowledge: 'pack' }),
    )
    expect(classifyTextConsequence('排位天梯直连', mergedPack)).toBe('online_match')

    const capturedPrompts: Array<{ system: string, user: string }> = []
    const rawTurns: AtomicRawTurnRecord[] = []
    const driver: AtomicSurfaceDriver = {
      observe: async () => baseObs,
      executeAction: async () => ({
        dispatched: true,
        actionSummary: 'click e1',
        afterObservation: { ...baseObs, surfaceHash: 'hash-m3-2-2' },
        evidenceRefs: [],
      }),
    }

    const coldResult = await runAtomicGameAgentSession({
      profile: sampleProfile,
      driver,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      tuning: { promptMode: 'v3.0' },
      runPolicy: { knowledge: 'none' },
      knowledgePack: samplePack,
      dumpTrainingTrace: true,
      onRawTurn: turn => rawTurns.push(turn),
      modelAdapter: {
        invoke: async (inv) => {
          const inp = inv.input as { system: string, user: string }
          capturedPrompts.push({ system: inp.system, user: inp.user })
          return {
            text: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: 'in_progress',
              rationale: 'Click region 1.',
              memoryNotes: [],
            }),
            latencyMs: 5,
          }
        },
      },
    })

    expect(capturedPrompts[0]!.system).toContain('Goal: Reach 8 points in a 1v1 bot match.')
    expect(capturedPrompts[0]!.system).not.toContain('Legacy verbose goal string')
    expect(capturedPrompts[0]!.user).not.toContain('[Knowledge Pack:')
    expect(capturedPrompts[0]!.user).not.toContain('rule-dispatch-region')
    expect(coldResult.runPolicy?.knowledge).toBe('none')
    expect(coldResult.knowledgePackId).toBeUndefined()
    expect(coldResult.usedKnowledgeRuleIds).toBeUndefined()
    expect(rawTurns[0]?.runPolicy?.knowledge).toBe('none')
    expect(rawTurns[0]?.knowledgePackId).toBeUndefined()
  })

  it('selectively injects keyword- & scenario-matched rules inside Working Memory and stamps rule IDs when knowledge === "pack"', async () => {
    const capturedPrompts: Array<{ system: string, user: string }> = []
    const rawTurns: AtomicRawTurnRecord[] = []
    const driver: AtomicSurfaceDriver = {
      observe: async () => baseObs,
      executeAction: async () => ({
        dispatched: true,
        actionSummary: 'click e1',
        afterObservation: { ...baseObs, surfaceHash: 'hash-m3-2-2' },
        evidenceRefs: [],
      }),
    }

    const packResult = await runAtomicGameAgentSession({
      profile: sampleProfile,
      driver,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      tuning: { promptMode: 'v3.0' },
      runPolicy: { knowledge: 'pack' },
      knowledgePack: samplePack,
      dumpTrainingTrace: true,
      onRawTurn: turn => rawTurns.push(turn),
      modelAdapter: {
        invoke: async (inv) => {
          const inp = inv.input as { system: string, user: string }
          capturedPrompts.push({ system: inp.system, user: inp.user })
          return {
            text: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: 'in_progress',
              rationale: 'Click region 1.',
              memoryNotes: [],
            }),
            latencyMs: 5,
          }
        },
      },
    })

    expect(capturedPrompts[0]!.user).toContain('[Knowledge Pack: test-card-pack]')
    expect(capturedPrompts[0]!.user).toContain('[rule-dispatch-region]')
    // Unmatched keyword rule and mismatched scenarioId rule must stay excluded
    expect(capturedPrompts[0]!.user).not.toContain('rule-unrelated-shop')
    expect(capturedPrompts[0]!.user).not.toContain('rule-scenario-t4-only')

    expect(packResult.runPolicy?.knowledge).toBe('pack')
    expect(packResult.knowledgePackId).toBe('test-card-pack')
    expect(packResult.usedKnowledgeRuleIds).toEqual(['rule-dispatch-region'])
    expect(packResult.trace[0]?.usedKnowledgeRuleIds).toEqual(['rule-dispatch-region'])
    expect(rawTurns[0]?.knowledgePackId).toBe('test-card-pack')
    expect(rawTurns[0]?.usedKnowledgeRuleIds).toEqual(['rule-dispatch-region'])
  })
})
