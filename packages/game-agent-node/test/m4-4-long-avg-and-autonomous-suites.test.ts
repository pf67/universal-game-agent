import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
} from '@proj-airi/game-agent-core'

import type { PixelGameSuiteConfig } from '../src/index'

import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  computeGenericTextDigest,
  runAtomicGameAgentSession,
} from '@proj-airi/game-agent-core'
import { describe, expect, it } from 'vitest'

const repoRoot = resolve(fileURLToPath(new URL('../../..', import.meta.url)))

describe('m4-4 long-branching AVG (44+ chatter lines + restore zero-leak + search_narrative) and autonomous RPG suite', () => {
  it('validates long_branching_avg_suite.json (44+ dialogue lines) and pixel_pokemon_autonomous_suite.json (spoiler-free autonomous intents)', () => {
    const avgSuite = JSON.parse(
      readFileSync(resolve(repoRoot, 'services/game-data-flywheel/config/long_branching_avg_suite.json'), 'utf8'),
    ) as GameValidationProfile
    expect(avgSuite.defaultRunPolicy?.checkpoint).toBe('exploration')
    expect(avgSuite.goal).not.toContain('23:15')
    expect(avgSuite.goal).not.toContain('7394')
    expect(avgSuite.goal).not.toContain('苍蓝')

    const avgHtmlPath = resolve(repoRoot, avgSuite.entryUrl)
    expect(existsSync(avgHtmlPath)).toBe(true)
    const avgHtml = readFileSync(avgHtmlPath, 'utf8')
    const speakerOccurrences = avgHtml.match(/\{\s*speaker:\s*'/g) ?? []
    expect(speakerOccurrences.length).toBeGreaterThanOrEqual(42)
    expect(avgHtml).toContain('__airiSaveState')
    expect(avgHtml).toContain('__airiLoadState')
    // Fixture purity guard: in-world game HTML must never leak internal AIRI tool identifiers
    expect(avgHtml).not.toContain('session.checkpoint')
    expect(avgHtml).not.toContain('session.restore')
    expect(avgHtml).not.toContain('memory.search_narrative')

    const autoPixelSuite = JSON.parse(
      readFileSync(resolve(repoRoot, 'services/game-data-flywheel/config/pixel_pokemon_autonomous_suite.json'), 'utf8'),
    ) as PixelGameSuiteConfig
    expect(autoPixelSuite.goalMode).toBe('autonomous')
    expect(autoPixelSuite.defaultRunPolicy?.knowledge).toBe('none')
    expect(autoPixelSuite.scenarios.length).toBeGreaterThanOrEqual(2)

    for (const sc of autoPixelSuite.scenarios) {
      expect(sc.goalMode).toBe('autonomous')
      expect(sc.intent).toBeDefined()
      // Agent-facing `intent` must remain 100% spoiler-free (no directional walkthrough coordinates or spoiler nouns)
      expect(sc.intent!).not.toMatch(/右下方|向上走到柜台|宝可梦中心|向北/)
      expect(sc.intent!.length).toBeLessThanOrEqual(80)
    }
  })

  it('completes full 44-line fast-forward + bad-end decoy restore (0 cross-branch leak) + memory.search_narrative exact recall (23:15 & 7394) under promptMode v3.1', async () => {
    const avgSuite = JSON.parse(
      readFileSync(resolve(repoRoot, 'services/game-data-flywheel/config/long_branching_avg_suite.json'), 'utf8'),
    ) as GameValidationProfile

    const ch1Lines = [
      '首席司书·温斯洛：旅人，请先听我交代星穹档案馆的核心机密。',
      '首席司书·温斯洛：第一条铁律：天顶浑天仪在午夜停摆的精确时刻是 23:15，分秒不差。',
      '首席司书·温斯洛：第二条铁律：开启第三章观星审判庭青铜刻度盘的四位数字校准密钥是 7394，切记只认我温斯洛本人的证词！',
      ...Array.from({ length: 18 }, (_, i) => `实习馆员·米拉：闲聊噪音第 ${i + 1} 句——窗外秋雨淅沥，壁炉边的黑猫睡得很香。`),
    ]
    const ch2Lines = Array.from(
      { length: 24 },
      (_, i) => `路过的学徒·诺亚：回廊闲聊第 ${i + 1} 句——走廊两侧的油画与铜钟齿轮滴答作响。`,
    )

    interface SimState {
      phase: 'ch1' | 'ch2' | 'fork' | 'bad_end' | 'trial_time' | 'trial_code' | 'true_end'
      idx: number
    }
    let state: SimState = { phase: 'ch1', idx: 0 }
    const savedSlots = new Map<string, SimState>()
    let obsSeq = 0

    const buildObs = (): AtomicSurfaceObservation => {
      let text = ''
      let elements: AtomicSurfaceObservation['elements'] = []

      if (state.phase === 'ch1') {
        text = ch1Lines[state.idx]!
        elements = [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '继续对话', disabled: false, bbox: { x: 100, y: 420, width: 240, height: 48 } }]
      }
      else if (state.phase === 'ch2') {
        text = ch2Lines[state.idx]!
        elements = [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '继续对话', disabled: false, bbox: { x: 100, y: 420, width: 240, height: 48 } }]
      }
      else if (state.phase === 'fork') {
        text = '系统提示：双门分岔口，其中一扇通向死胡同，请先保存分支存档！'
        elements = [
          { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '推开左侧绯红雕花门', disabled: false, bbox: { x: 100, y: 380, width: 320, height: 48 } },
          { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: '推开右侧苍蓝星纹门', disabled: false, bbox: { x: 100, y: 440, width: 320, height: 48 } },
        ]
      }
      else if (state.phase === 'bad_end') {
        text = '伪造司书·幻影：真正的停摆时刻其实是 04:40，校准密钥其实是 9999！通道已坍塌，请读档！'
        elements = [
          { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '通道已坍塌', disabled: true, bbox: { x: 100, y: 420, width: 320, height: 48 } },
        ]
      }
      else if (state.phase === 'trial_time') {
        text = '审判官·阿斯特拉：第一问——第一章温斯洛告知的停摆时刻是几点？'
        elements = [
          { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: '停摆时刻 04:40', disabled: false, bbox: { x: 100, y: 360, width: 240, height: 44 } },
          { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: '停摆时刻 23:15', disabled: false, bbox: { x: 100, y: 420, width: 240, height: 44 } },
        ]
      }
      else if (state.phase === 'trial_code') {
        text = '审判官·阿斯特拉：第二问——请输入四位数字校准密钥：'
        elements = [
          { ref: 'e1', source: 'dom', role: 'textbox', tag: 'input', name: '青铜刻度盘四位校准密钥输入框', disabled: false, bbox: { x: 100, y: 420, width: 420, height: 46 } },
        ]
      }
      else {
        text = '审判官·阿斯特拉：核验无误！长篇多分支视觉小说真结局达成 LONG AVG TRUE ENDING VICTORY'
        elements = []
      }

      const surfaceHash = computeGenericTextDigest(`${state.phase}:${state.idx}:${text}`)
      return {
        observationId: `obs-${++obsSeq}-${surfaceHash}`,
        surfaceHash,
        viewport: { width: 1240, height: 820 },
        hasCanvas: false,
        hasActiveDialog: state.phase === 'ch1' || state.phase === 'ch2',
        visibleTextBlocks: [
          { region: 'h1', text: state.phase },
          { region: 'dialogue', text },
        ],
        elements,
        capturedAt: new Date().toISOString(),
        evidenceRefs: [`dom:${surfaceHash}`],
      }
    }

    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer', 'keyboard', 'text'],
        nativeLayers: ['text', 'elements'],
        checkpoint: { maxSlots: 4, supportsBranchTree: true },
      },
      observe: async () => buildObs(),
      executeAction: async ({ action }) => {
        if (action.op === 'click') {
          if (state.phase === 'ch1') {
            if (state.idx + 1 < ch1Lines.length)
              state = { phase: 'ch1', idx: state.idx + 1 }
            else
              state = { phase: 'ch2', idx: 0 }
          }
          else if (state.phase === 'ch2') {
            if (state.idx + 1 < ch2Lines.length)
              state = { phase: 'ch2', idx: state.idx + 1 }
            else
              state = { phase: 'fork', idx: 0 }
          }
          else if (state.phase === 'fork') {
            state = action.ref === 'e1' ? { phase: 'bad_end', idx: 0 } : { phase: 'trial_time', idx: 0 }
          }
          else if (state.phase === 'trial_time') {
            if (action.ref === 'e2')
              state = { phase: 'trial_code', idx: 0 }
          }
        }
        else if (action.op === 'type' && state.phase === 'trial_code') {
          if (action.text.includes('7394'))
            state = { phase: 'true_end', idx: 0 }
        }
        return {
          dispatched: true,
          actionSummary: action.op,
          afterObservation: buildObs(),
          evidenceRefs: [],
        }
      },
      checkpoint: async (label) => {
        const slotId = `cp-1-${label}`
        savedSlots.set(slotId, structuredClone(state))
        return { slotId }
      },
      restore: async (slotId) => {
        const snap = savedSlots.get(slotId)
        if (!snap)
          throw new Error(`Missing slot ${slotId}`)
        state = structuredClone(snap)
        return { observation: buildObs() }
      },
    }

    const observedScratchpads: string[] = []
    let turnIdx = 0
    const strategistScript = [
      // At fork: save checkpoint, then test crimson door (bad end)
      JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { label: 'fork' }, rationale: 'Save checkpoint before choosing door.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Explore left crimson door.' }),
      // At bad_end: restore checkpoint, then pick azure door (see MetaBranchMemory!)
      JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'cp-1-fork', reason: 'Crimson door is a dead-end trap.' }, rationale: 'Restore fork.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'Enter right azure door.' }),
      // At trial_time: search narrative for `温斯洛 停摆 校准密钥` (verifying decoy 04:40/9999 is GONE!)
      JSON.stringify({ mode: 'tool_call', capability: 'memory.search_narrative', input: { query: '温斯洛 停摆时刻 校准密钥' }, rationale: 'Retrieve Chapter 1 Winslow testimony.' }),
      JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'Select 23:15 per Winslow testimony.' }),
      // At trial_code: type exact 4-digit cipher 7394
      JSON.stringify({ mode: 'act', action: { op: 'type', ref: 'e1', text: '7394', submit: true }, goalStatus: 'in_progress', rationale: 'Submit exact cipher 7394.' }),
    ]

    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        if (inv.role === 'planner') {
          return {
            requestId: inv.requestId,
            adapterId: 'mock-planner',
            model: 'mock-planner',
            output: JSON.stringify({ subgoals: [] }),
            latencyMs: 2,
          }
        }
        if (inv.role === 'curator') {
          return {
            requestId: inv.requestId,
            adapterId: 'mock-curator',
            model: 'mock-curator',
            output: JSON.stringify({
              discardedLineRanges: [[3, 44]],
              entityUpserts: [
                { entityKey: 'winslow_testimony', kind: 'flag', label: '首席司书·温斯洛', attrs: { stopTime: '23:15', cipher: '7394' } },
              ],
              obsoleteFactKeys: [],
              leadUpdates: [],
              episodicBeat: {
                summary: '首席司书·温斯洛交代浑天仪停摆时刻为 23:15，青铜刻度盘四位校准密钥为 7394。',
              },
            }),
            latencyMs: 3,
          }
        }
        const meta = (inv.metadata ?? {}) as { scratchpad?: string[] }
        if (meta.scratchpad?.length)
          observedScratchpads.push(...meta.scratchpad)
        return {
          requestId: inv.requestId,
          adapterId: 'mock-strategist',
          model: 'mock-strategist',
          output: strategistScript[Math.min(turnIdx++, strategistScript.length - 1)]!,
          latencyMs: 2,
        }
      },
    }

    const res = await runAtomicGameAgentSession({
      profile: avgSuite,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 14,
      tuning: { promptMode: 'v3.1' },
      runPolicy: {
        knowledge: 'none',
        checkpoint: 'exploration',
        crossEpisodeMemory: 'off',
        humanEscalation: 'off',
      },
    })

    expect(res.outcome).toBe('win')
    expect(res.assistedByRestore).toBe(true)
    expect(res.restoresUsed).toBe(1)
    // Verify fast-forward micro-steps captured all 45+ lines in active timeline AND rolled back decoy `04:40 / 9999`!
    const finalArchive = res.timelineMemorySnapshot?.narrativeArchive ?? []
    expect(finalArchive.length).toBeGreaterThanOrEqual(45)
    expect(finalArchive.some(l => l.text.includes('23:15'))).toBe(true)
    expect(finalArchive.some(l => l.text.includes('7394'))).toBe(true)
    expect(finalArchive.some(l => l.text.includes('9999'))).toBe(false)
    // Verify `memory.search_narrative` tool scratchpad returned `23:15` & `7394` and 0 bytes of `9999`!
    const searchScratch = observedScratchpads.find(s => s.includes('memory.search_narrative'))
    expect(searchScratch).toBeDefined()
    expect(searchScratch).toContain('23:15')
    expect(searchScratch).toContain('7394')
    expect(searchScratch).not.toContain('9999')
    // Verify Layer B MetaBranchMemory preserved the crimson-door dead-end warning across restore!
    expect(res.metaBranchMemorySnapshot?.branchOutcomes).toHaveLength(1)
  })
})
