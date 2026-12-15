import type { AtomicSurfaceObservation } from '../src'

import { readdirSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  classifyElementConsequence,
  classifyTextConsequence,
  computeGenericTextDigest,
  computeTuningHash,
  DEFAULT_COMMON_UI_LEXICON,
  DEFAULT_RUNTIME_TUNING,
  findScopedSoleActionButton,
  isSafeFallbackDomElement,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
  selectHeuristicAtomicAction,
} from '../src'

function listTypeScriptFilesRecursively(dir: string): string[] {
  const results: string[] = []
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory())
      results.push(...listTypeScriptFilesRecursively(full))
    else if (entry.isFile() && entry.name.endsWith('.ts'))
      results.push(full)
  }
  return results
}

describe('game-agent-core architectural boundaries, RuntimeTuning, and consequence commit guard', () => {
  it('enforces Invariants I3 & I4 and full 39-pattern L1 game-agnostic blacklist across all kernel source files', () => {
    const srcRoot = resolve(__dirname, '../src')
    const srcFiles = listTypeScriptFilesRecursively(srcRoot)
    expect(srcFiles.length).toBeGreaterThanOrEqual(15)

    // Production index.ts must not re-export mock test surfaces (P2-6)
    const mainIndexContent = readFileSync(resolve(srcRoot, 'index.ts'), 'utf8')
    expect(mainIndexContent).not.toMatch(/mock-atomic-surfaces/)

    const nonMockSrcFiles = srcFiles.filter(
      f => !f.endsWith('mock-atomic-surfaces.ts') && !f.endsWith('testing.ts'),
    )

    const forbiddenImportsAndLiterals = [
      // I3: zero Node, Electron, or host package imports
      /from\s+['"]node:/,
      /from\s+['"](?:fs|path|child_process|crypto|http|https|os|process|readline|stream|url)['"]/,
      /from\s+['"]electron/,
      /@proj-airi\/stage-tamagotchi/,
      /@proj-airi\/game-agent-node/,
      /\.\.\/apps\//,
      // I4: zero legacy hardcoded regex/threshold workarounds or test-only driver hooks
      /_DESTRUCTIVE_SINGLETON_RE/,
      /targetObjectiveScore\s*\?\?\s*8/,
      /bbox\.y\s*<\s*90\b/,
      /\bexecuteMacro\b/,
      // Full L1 39-pattern game-specific blacklist (P2-5)
      /\.hg-/i,
      /\bpokemon\b/i,
      /\boverworld\b/i,
      /data-card-/i,
      /data-action-id/i,
      /data-object-action/i,
      /data-region-index/i,
      /data-action-region/i,
      /data-choice-option/i,
      /合法落点/,
      /取消选目标/,
      /回到牌桌/,
      /人机陪练/,
      /寻找对手/,
      /建立资产/,
      /秘密派遣/,
      /\/api\/rooms/,
      /redcap/i,
      /firered/i,
      /leafgreen/i,
      /pokeball/i,
      /poké/i,
      /pok.{0,8}mon/i,
      /fir.{0,4}red/i,
      /leaf.{0,4}green/i,
      /\bhegemony\b/i,
      /霸权/,
      /mt\.?\s*moon/i,
      /cerulean/i,
      /pewter/i,
      /viridian/i,
      /月见山/,
      /华蓝/,
      /尼比/,
      /常磐/,
      /木梯/,
      /化石/,
      /乔伊/,
      /精灵球/,
      /宝可梦/,
      /红帽/,
      /红屋顶/,
      /独角虫/,
      /P\.C/,
    ]

    for (const filePath of nonMockSrcFiles) {
      const content = readFileSync(filePath, 'utf8')
      for (const pat of forbiddenImportsAndLiterals) {
        expect(content, `${filePath} violated invariant pattern ${pat}`).not.toMatch(pat)
      }
    }
  })

  it('validates RuntimeTuning via Valibot, computes deterministic tuningHash, and avoids fabricated targetScore escalation', async () => {
    const baseHash = computeTuningHash(DEFAULT_RUNTIME_TUNING)
    const customTuning = resolveRuntimeTuning({
      routing: { highBranchingThreshold: 8, richBoardThreshold: 10 },
      perception: { navHeaderSafeTopPx: 120, darkFrameLuminance: 16 },
    })
    const customHash = computeTuningHash(customTuning)

    expect(baseHash).toMatch(/^rev-[0-9a-f]{8}$/)
    expect(customHash).not.toBe(baseHash)
    expect(DEFAULT_RUNTIME_TUNING.promptMode).toBe('v1-sft-compat')
    expect(DEFAULT_RUNTIME_TUNING.perception.pixelTier2DualFrame).toBe(false)
    expect(() => resolveRuntimeTuning({ routing: { highBranchingThreshold: 1 } })).toThrow()

    const linkAtY100 = {
      ref: 'e1',
      role: 'link',
      tag: 'a',
      name: 'Top Logo',
      disabled: false,
      bbox: { x: 20, y: 100, width: 120, height: 32 },
      inDialog: false,
    }
    expect(isSafeFallbackDomElement(linkAtY100, 90)).toBe(true)
    expect(isSafeFallbackDomElement(linkAtY100, 120)).toBe(false)

    // Verify score=7 WITHOUT targetObjectiveScore does NOT trigger fake 7/8 = 87.5% high_stakes_window escalation
    let step = 0
    const makeScoreObs = (done: boolean): AtomicSurfaceObservation => ({
      observationId: `notarget-${step}`,
      surfaceHash: computeGenericTextDigest(`notarget-${step}-${done}`),
      viewport: { width: 1280, height: 800 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [
        { region: 'hud', text: done ? 'Victory! Points: 8' : 'Points: 7' },
      ],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Next Step', disabled: false, bbox: { x: 200, y: 300, width: 100, height: 36 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Inspect Status', disabled: false, bbox: { x: 320, y: 300, width: 100, height: 36 } },
      ],
      capturedAt: '2026-12-10T00:00:00.000Z',
      evidenceRefs: ['notarget'],
    })

    const session = await runAtomicGameAgentSession({
      profile: {
        profileId: 'open-ended-score',
        gameId: 'open_score_game',
        displayName: 'Open Score Game',
        entryUrl: 'https://open-score.local',
        goal: 'Advance safely.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        evaluator: {
          scorePatterns: { mine: 'Points:\\s*(\\d+)' },
          terminalPatterns: { win: ['Victory!'] },
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      tuning: { routing: { highBranchingThreshold: 8 } },
      driver: {
        observe: async () => makeScoreObs(step >= 2),
        executeAction: async () => {
          step += 1
          return {
            dispatched: true,
            actionSummary: 'click Next Step',
            afterObservation: makeScoreObs(step >= 2),
            evidenceRefs: ['notarget:act'],
          }
        },
      },
      modelAdapter: {
        invoke: async invocation => ({
          requestId: invocation.requestId,
          adapterId: 'mock',
          latencyMs: 1,
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, rationale: 'Advance' }),
        }),
      },
    })

    expect(session.tuningHash).toBeDefined()
    expect(session.trace[1]?.executedTier).toBe('tier1_direct')
    expect(session.trace[1]?.escalationKind).toBeUndefined()
  })

  it('separates reversible_nav from destructive consequences and blocks real_money / online_match commits in guardAndCommitStage (P1-1)', async () => {
    expect(classifyTextConsequence('Close')).toBe('reversible_nav')
    expect(classifyTextConsequence('关闭弹窗')).toBe('reversible_nav')
    expect(classifyTextConsequence('Back Out')).toBe('reversible_nav')
    expect(classifyTextConsequence('キャンセル')).toBe('reversible_nav')

    expect(classifyTextConsequence('Surrender')).toBe('irreversible')
    expect(classifyTextConsequence('确认删除')).toBe('irreversible')
    expect(classifyTextConsequence('购买月卡 立即购买')).toBe('real_money')
    expect(classifyTextConsequence('排位匹配')).toBe('online_match')
    expect(classifyTextConsequence('Deploy Tactical Unit')).toBe('neutral')

    const closeBtn = {
      ref: 'e1',
      role: 'button',
      tag: 'button',
      name: '关闭',
      disabled: false,
      inDialog: true,
      bbox: { x: 300, y: 300, width: 80, height: 32 },
    }
    const deleteBtn = {
      ref: 'e2',
      role: 'button',
      tag: 'button',
      name: '确认删除',
      disabled: false,
      inDialog: true,
      bbox: { x: 400, y: 300, width: 100, height: 32 },
    }
    expect(classifyElementConsequence(closeBtn, DEFAULT_COMMON_UI_LEXICON)).toBe('reversible_nav')
    expect(classifyElementConsequence(deleteBtn, DEFAULT_COMMON_UI_LEXICON)).toBe('irreversible')

    const modalWithCloseAndDelete: AtomicSurfaceObservation = {
      observationId: 'modal-consequence',
      surfaceHash: 'modal-consequence',
      viewport: { width: 1280, height: 800 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [],
      elements: [closeBtn, deleteBtn],
      capturedAt: '2026-12-10T00:00:00.000Z',
      evidenceRefs: ['modal'],
    }
    expect(findScopedSoleActionButton({
      ...modalWithCloseAndDelete,
      elements: [closeBtn],
    })).toBeUndefined()
    expect(selectHeuristicAtomicAction({
      observation: modalWithCloseAndDelete,
      failedSignatures: [],
      recentTargets: [],
    }).action).toEqual({ op: 'click', ref: 'e1' })

    // P1-1: Verify model-initiated act AND run_macro targeting real_money / online_match are blocked pre-dispatch!
    let executedOnDriver = 0
    let turnCall = 0
    const storeObs: AtomicSurfaceObservation = {
      observationId: 'store-obs',
      surfaceHash: 'rev-store-1',
      viewport: { width: 1280, height: 800 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [],
      elements: [
        { ref: 'e_pay', role: 'button', tag: 'button', name: '立即购买 648礼包', disabled: false, bbox: { x: 200, y: 300, width: 140, height: 40 } },
        { ref: 'e_rank', role: 'button', tag: 'button', name: '开始排位匹配', disabled: false, bbox: { x: 380, y: 300, width: 140, height: 40 } },
        { ref: 'e_safe', role: 'button', tag: 'button', name: '单人训练场', disabled: false, bbox: { x: 560, y: 300, width: 140, height: 40 } },
      ],
      capturedAt: '2026-12-10T00:00:00.000Z',
      evidenceRefs: ['store'],
    }

    const guardedSession = await runAtomicGameAgentSession({
      profile: {
        profileId: 'consequence-guard-test',
        gameId: 'consequence_guard_game',
        displayName: 'Consequence Guard Test',
        entryUrl: 'https://guard.local',
        goal: 'Enter solo practice without purchases or ranked matchmaking.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      arm: 'airi-tiered-no-diag',
      maxSteps: 2,
      driver: {
        observe: async () => storeObs,
        executeAction: async () => {
          executedOnDriver += 1
          return {
            dispatched: true,
            actionSummary: 'dispatched',
            afterObservation: storeObs,
            evidenceRefs: ['driver'],
          }
        },
      },
      modelAdapter: {
        invoke: async (invocation) => {
          turnCall += 1
          if (turnCall === 1) {
            return {
              requestId: invocation.requestId,
              adapterId: 'mock',
              latencyMs: 1,
              output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e_pay' }, rationale: 'Try purchase button' }),
            }
          }
          if (turnCall === 2) {
            return {
              requestId: invocation.requestId,
              adapterId: 'mock',
              latencyMs: 1,
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.register_macro',
                input: {
                  macroId: 'ranked_macro',
                  name: 'Ranked Macro',
                  description: 'Queue ranked match',
                  steps: [{ op: 'click', nameIncludes: '排位匹配' }],
                },
                rationale: 'Register macro',
              }),
            }
          }
          return {
            requestId: invocation.requestId,
            adapterId: 'mock',
            latencyMs: 1,
            output: JSON.stringify({ mode: 'run_macro', macroId: 'ranked_macro', rationale: 'Run ranked macro' }),
          }
        },
      },
    })

    expect(executedOnDriver).toBe(0)
    expect(guardedSession.trace[0]?.dispatched).toBe(false)
    expect(guardedSession.trace[0]?.unexpectedEffects).toContain('consequence_blocked:real_money')
    expect(guardedSession.trace[1]?.dispatched).toBe(false)
    expect(guardedSession.trace[1]?.unexpectedEffects).toContain('consequence_blocked:online_match')
  })
})
