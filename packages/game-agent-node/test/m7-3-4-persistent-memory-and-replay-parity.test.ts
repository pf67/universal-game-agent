import type {
  AtomicAgentSessionResult,
  AtomicRawTurnRecord,
  AtomicSurfaceObservation,
  RunPolicy,
} from '@proj-airi/game-agent-core'

import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

import {
  createEmptyPersistentGameMemory,
  createGenericMemoryLedger,
  createSkillRegistry,
  hydrateSessionFromPersistentMemory,
  runAtomicGameAgentSession,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

import {
  createPersistentGameMemoryStore,
  PersistentMemoryCorruptionError,
  renderRawTurnTrajectoryPrompts,
  sanitizeGameIdSegment,
} from '../src/index'

const READ_WRITE_POLICY: RunPolicy = {
  knowledge: 'none',
  checkpoint: 'forbidden',
  crossEpisodeMemory: 'read_write',
  humanEscalation: 'off',
}

describe('m7-3 & m7-4 node: collision-free persistent memory isolation, corruption quarantine, concurrent write mutex, and multi-session v3.2 prompt rendering', () => {
  it('enforces r14 (b2-13, b2-14, a25): isolates pure-CJK gameIds without collision, refuses silent overwrite of corrupt files, and serializes concurrent writes', async () => {
    const rootTmp = mkdtempSync(join(tmpdir(), 'airi-m7-3-r14-'))
    try {
      const store = createPersistentGameMemoryStore({ storeDir: rootTmp })

      // 1. Pure CJK `gameId`s produce distinct hashed segments (never colliding on `default-game`)
      const segA = sanitizeGameIdSegment('无罪之庭')
      const segB = sanitizeGameIdSegment('明日方舟')
      expect(segA).not.toBe(segB)
      expect(segA).toMatch(/^game-[0-9a-f]{8}$/)
      expect(segB).toMatch(/^game-[0-9a-f]{8}$/)

      const runSealedFactOrRuleSession = async (params: {
        gameId: string
        rule?: { ruleId: string, summary: string }
        fact?: { key: string, fact: string }
      }): Promise<AtomicAgentSessionResult> => {
        const obs: AtomicSurfaceObservation = {
          observationId: `obs-${params.rule?.ruleId ?? params.fact?.key ?? 'x'}`,
          surfaceHash: `rev-${params.rule?.ruleId ?? params.fact?.key ?? 'x'}`,
          viewport: { width: 800, height: 600 },
          hasCanvas: false,
          hasActiveDialog: false,
          visibleTextBlocks: [{ region: 'main', text: 'Courtroom / Tactical board ready.' }],
          elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Continue', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 32 } }],
          capturedAt: '2026-12-14T00:00:00.000Z',
          evidenceRefs: ['ev-r14-0'],
        }
        let turn = 0
        return await runAtomicGameAgentSession({
          profile: {
            profileId: `p-${params.gameId}`,
            gameId: params.gameId,
            displayName: params.gameId,
            entryUrl: 'https://mock.local/r14',
            goal: 'Record verified local knowledge.',
            safetyPolicy: { forbiddenTextPatterns: [] },
          },
          driver: {
            capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
            observe: async () => obs,
            executeAction: async () => ({ dispatched: true, actionSummary: 'click Continue', afterObservation: obs, evidenceRefs: ['ev-r14-1'] }),
          },
          modelAdapter: {
            invoke: async (inv) => {
              turn += 1
              if (turn === 1 && params.rule) {
                return {
                  requestId: inv.requestId,
                  adapterId: 'r14-m',
                  model: 'mock',
                  output: JSON.stringify({
                    mode: 'tool_call',
                    capability: 'memory.record_rule',
                    input: {
                      ruleId: params.rule.ruleId,
                      title: params.rule.ruleId,
                      summary: params.rule.summary,
                      lifetime: 'persistent',
                    },
                    rationale: 'Record rule.',
                  }),
                  latencyMs: 1,
                }
              }
              return {
                requestId: inv.requestId,
                adapterId: 'r14-m',
                model: 'mock',
                output: JSON.stringify({
                  mode: 'act',
                  action: { op: 'click', ref: 'e1' },
                  goalStatus: 'in_progress',
                  rationale: 'Continue.',
                  ...(params.fact
                    ? { memoryNotes: [{ key: params.fact.key, scope: 'general', fact: params.fact.fact, lifetime: 'persistent' }] }
                    : {}),
                }),
                latencyMs: 1,
              }
            },
          },
          arm: 'airi-tiered-full',
          maxSteps: 1,
          runPolicy: READ_WRITE_POLICY,
          tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 4 } },
        })
      }

      // Direct unattested `store.save()` with caller-fabricated `step:1` MUST be rejected fail-closed (`M13-1-R8 P0-02 ③`)!
      const forgedPayloadA = createEmptyPersistentGameMemory('无罪之庭')
      forgedPayloadA.staticFacts.fact_a = {
        key: 'fact_a',
        scope: 'general',
        fact: 'Court record tab opens with right panel button.',
        verifiedCount: 2,
        updatedAt: '2026-12-12T00:00:00.000Z',
        provenance: {
          origin: 'game_observation',
          derivedFrom: ['step:1'],
          verificationProofIds: [],
        },
      }
      await expect(store.save(forgedPayloadA)).rejects.toThrow(/rejected by fail-closed KnowledgeProvenance gate/)

      const cjkSession = await runSealedFactOrRuleSession({
        gameId: '无罪之庭',
        fact: { key: 'fact_a', fact: 'Court record tab opens with right panel button.' },
      })
      const payloadA = (await store.persistSessionForPolicy({
        gameId: '无罪之庭',
        runPolicy: READ_WRITE_POLICY,
        result: cjkSession,
      }))!

      expect((await store.load('无罪之庭'))?.staticFacts.fact_a?.fact).toContain('Court record')
      expect(await store.load('明日方舟')).toBeUndefined()

      // 2. Core `hydrateSessionFromPersistentMemory` rejects cross-game mismatched payload
      const mismatchedHydrate = hydrateSessionFromPersistentMemory({
        runPolicy: READ_WRITE_POLICY,
        expectedGameId: '明日方舟',
        persistentMemory: payloadA,
        persistentMemoryVerifier: store.verifier,
        memoryLedger: createGenericMemoryLedger(),
        skillRegistry: createSkillRegistry(),
      })
      expect(mismatchedHydrate.hydratedFactsCount).toBe(0)

      // 3. Concurrent `persistSessionForPolicy` calls on the same `gameId` serialize cleanly with zero lost updates
      const [alphaResult, betaResult] = await Promise.all([
        runSealedFactOrRuleSession({
          gameId: 'concurrent_strategy_game',
          rule: { ruleId: 'rule_alpha', summary: 'Deploy vanguard before sniper on high ground.' },
        }),
        runSealedFactOrRuleSession({
          gameId: 'concurrent_strategy_game',
          rule: { ruleId: 'rule_beta', summary: 'Reserve 10 cost for emergency defender block.' },
        }),
      ])

      await Promise.all([
        store.persistSessionForPolicy({
          gameId: 'concurrent_strategy_game',
          runPolicy: READ_WRITE_POLICY,
          result: alphaResult,
        }),
        store.persistSessionForPolicy({
          gameId: 'concurrent_strategy_game',
          runPolicy: READ_WRITE_POLICY,
          result: betaResult,
        }),
      ])

      const mergedConcurrent = await store.load('concurrent_strategy_game')
      expect(mergedConcurrent?.episodeCount).toBe(2)
      expect(mergedConcurrent?.rules.rule_alpha?.summary).toContain('vanguard')
      expect(mergedConcurrent?.rules.rule_beta?.summary).toContain('defender')

      // 4. Corrupt JSON on disk throws `PersistentMemoryCorruptionError`, creates a `.corrupt-*.json` backup,
      // and prevents `persistSessionForPolicy` from silently overwriting damaged user data!
      const corruptGameId = 'corrupt_guard_game'
      const corruptFilePath = store.resolveFilePath(corruptGameId)
      mkdirSync(dirname(corruptFilePath), { recursive: true })
      writeFileSync(corruptFilePath, '{ broken json payload -- do not silently wipe!', 'utf8')

      const gammaResult = await runSealedFactOrRuleSession({
        gameId: corruptGameId,
        rule: { ruleId: 'rule_gamma', summary: 'Should not overwrite corrupt file.' },
      })
      await expect(
        store.persistSessionForPolicy({
          gameId: corruptGameId,
          runPolicy: READ_WRITE_POLICY,
          result: gammaResult,
        }),
      ).rejects.toBeInstanceOf(PersistentMemoryCorruptionError)

      expect(readFileSync(corruptFilePath, 'utf8')).toContain('broken json payload')
      const siblingFiles = readdirSync(dirname(corruptFilePath))
      expect(siblingFiles.some(name => name.includes('.corrupt-'))).toBe(true)
      expect(existsSync(corruptFilePath)).toBe(true)
    }
    finally {
      rmSync(rootTmp, { recursive: true, force: true })
    }
  })

  it('enforces r18-node (b2-09..12): partitions multi-session raw turns, auto-restores v3.2 autonomous mode, flags synthesized turns replayDiverged, and never splices dual-frame across missing shots', async () => {
    const makePixelTurn = (params: {
      sessionId: string
      stepIndex: number
      promptFormatVersion: 'v3.2'
      goalMode?: 'autonomous'
      beforePath?: string
      enableThinking: boolean
      synthesizedEmptyAttempts?: boolean
      hashSuffix: string
    }): AtomicRawTurnRecord => {
      const obs = {
        observationId: `obs-${params.sessionId}-${params.stepIndex}`,
        surfaceHash: `hash-${params.hashSuffix}`,
        surfaceMode: 'pixel' as const,
        viewport: { width: 480, height: 320 },
        hasCanvas: false,
        hasActiveDialog: false,
        availableKeys: ['up', 'down', 'left', 'right', 'a', 'b'],
        frameMetrics: {
          frameNumber: params.stepIndex * 20,
          meanLuminance: 130,
          isDarkFrame: false,
          perceptualHash: params.stepIndex === 1 ? '1111222233334444' : (params.stepIndex === 2 ? '5555666677778888' : '9999aaaabbbbcccc'),
        },
        visibleTextBlocks: [],
        elements: [],
        ...(params.beforePath ? { screenshotPath: params.beforePath } : {}),
        capturedAt: '2026-12-12T00:00:00.000Z',
        evidenceRefs: [],
      }
      const key = params.sessionId === 'sess-a' ? 'up' : 'right'
      const rawOut = JSON.stringify({
        mode: 'act',
        action: { op: 'press_key', key },
        goalStatus: 'in_progress',
        rationale: `Move ${key} in ${params.sessionId}`,
      })
      return {
        schemaVersion: 'atomic_raw_turn.v1',
        promptFormatVersion: params.promptFormatVersion,
        goalMode: params.goalMode,
        effectiveGoal: params.goalMode === 'autonomous' ? 'Explore unknown frontier autonomously.' : 'Reach north shrine.',
        sessionId: params.sessionId,
        gameId: 'multi_sess_pixel_rpg',
        armId: 'airi-tiered-full',
        stepIndex: params.stepIndex,
        executedTier: params.enableThinking ? 'tier2_escalated' : 'tier1_direct',
        enableThinking: params.enableThinking,
        ...(params.beforePath ? { beforeScreenshotPath: params.beforePath } : {}),
        observationBefore: obs,
        observationAfter: { ...obs, surfaceHash: `hash-${params.hashSuffix}-after` },
        workingMemoryDigest: 'empty',
        recentActions: [],
        toolScratchpad: [],
        registeredMacros: [],
        llmAttempts: params.synthesizedEmptyAttempts
          ? []
          : [
              {
                attemptIndex: 1,
                phase: 'accepted_act',
                enableThinking: params.enableThinking,
                systemPrompt: '',
                userPrompt: '',
                rawOutput: rawOut,
                parsedMode: 'act',
              },
            ],
        chosenPayload: {
          kind: 'act',
          action: { op: 'press_key', key },
          targetKey: `key:${key}`,
          summary: `press_key ${key}`,
        },
        chosenRationale: `Move ${key}`,
        chosenThought: '',
        chosenGoalStatus: 'in_progress',
        memoryNotesWritten: [],
        evalBefore: { isTerminal: false },
        evalAfter: { isTerminal: false },
        uiChanged: true,
        dispatched: true,
        receiptClosed: true,
        auditRejectedCount: 0,
        unexpectedEffects: [],
        latencyMs: 5,
      }
    }

    const multiSessionTurns: AtomicRawTurnRecord[] = [
      // Session A: step 1 (synthesized empty llmAttempts -> must flag `replayDiverged: true`)
      makePixelTurn({
        sessionId: 'sess-a',
        stepIndex: 1,
        promptFormatVersion: 'v3.2',
        beforePath: '/shots/a-s1.png',
        enableThinking: false,
        synthesizedEmptyAttempts: true,
        hashSuffix: 'a1',
      }),
      // Session B (autonomous v3.2, non-1 starting slice steps 101..103, with step 102 missing screenshot before step 103 Tier 2!)
      makePixelTurn({
        sessionId: 'sess-b',
        stepIndex: 101,
        promptFormatVersion: 'v3.2',
        goalMode: 'autonomous',
        beforePath: '/shots/b-s101.png',
        enableThinking: false,
        hashSuffix: 'b101',
      }),
      makePixelTurn({
        sessionId: 'sess-b',
        stepIndex: 102,
        promptFormatVersion: 'v3.2',
        goalMode: 'autonomous',
        beforePath: undefined, // missing intermediate screenshot!
        enableThinking: false,
        hashSuffix: 'b102',
      }),
      makePixelTurn({
        sessionId: 'sess-b',
        stepIndex: 103,
        promptFormatVersion: 'v3.2',
        goalMode: 'autonomous',
        beforePath: '/shots/b-s103.png',
        enableThinking: true,
        hashSuffix: 'b103',
      }),
    ]

    // Call without `options.tuning`: renderer MUST auto-restore `v3.2` + `autonomous` without colliding step=1 across sessions!
    const rendered = await renderRawTurnTrajectoryPrompts(multiSessionTurns)
    expect(rendered.promptFormatVersion).toBe('v3.2')
    expect(rendered.renderedPrompts).toHaveLength(4)

    const sessAPrompt = rendered.renderedPrompts.find(p => p.sessionId === 'sess-a' && p.stepIndex === 1)!
    expect(sessAPrompt.replayDiverged).toBe(true)
    expect(sessAPrompt.rawOutput).toContain('"key":"up"')

    const sessB101 = rendered.renderedPrompts.find(p => p.sessionId === 'sess-b' && p.stepIndex === 101)!
    expect(sessB101.replayDiverged).toBeUndefined()
    expect(sessB101.rawOutput).toContain('"key":"right"')
    expect(sessB101.systemPrompt).toContain('Explore unknown frontier autonomously.')

    // Step 103 MUST NOT splice `/shots/b-s101.png` across the missing step-102 screenshot gap (`B2-12`)!
    const sessB103 = rendered.renderedPrompts.find(p => p.sessionId === 'sess-b' && p.stepIndex === 103)!
    expect(sessB103.imagePaths).not.toContain('/shots/b-s101.png')
    expect(sessB103.imagePaths).toEqual(['/shots/b-s103.png'])
  })
})
