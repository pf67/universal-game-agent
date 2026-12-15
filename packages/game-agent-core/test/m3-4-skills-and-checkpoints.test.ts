import type {
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
} from '../src'

import { describe, expect, it } from 'vitest'

import { runAtomicGameAgentSession } from '../src'

describe('m3-4 closed-loop SkillRunner (skill > short_circuit > tier2 > tier1) and capability/policy-gated session.checkpoint/restore', () => {
  it('routes eligible autoTrigger SkillSpec at specialized priority with 0 LLM calls, stops immediately on termination predicate, and auto-demotes broken skills', async () => {
    let dialogPage = 1
    let clickCount = 0
    const makeDialogObs = (seq: number): AtomicSurfaceObservation => ({
      observationId: `obs-skill-${seq}`,
      surfaceHash: `hash-dialog-page-${dialogPage}-${seq}`,
      viewport: { width: 1000, height: 600 },
      hasCanvas: false,
      hasActiveDialog: dialogPage < 3,
      visibleTextBlocks: [
        {
          region: 'dialog',
          text: dialogPage < 3 ? `Story Dialogue Page ${dialogPage}` : 'Dialogue Finished — Proceed!',
        },
      ],
      elements: dialogPage < 3
        ? [
            {
              ref: 'e1',
              role: 'button',
              tag: 'button',
              name: 'Next Line',
              inDialog: true,
              disabled: false,
              bbox: { x: 420, y: 480, width: 160, height: 44 },
            },
          ]
        : [
            {
              ref: 'e1',
              role: 'button',
              tag: 'button',
              name: 'Enter Dungeon',
              disabled: false,
              bbox: { x: 420, y: 300, width: 180, height: 48 },
            },
          ],
      capturedAt: '2026-12-11T00:00:00.000Z',
      evidenceRefs: [`test:skill:${seq}`],
    })

    let seq = 0
    let finishedDungeon = false
    const driver: AtomicSurfaceDriver = {
      observe: async () => {
        if (finishedDungeon) {
          return {
            ...makeDialogObs(++seq),
            surfaceHash: 'hash-dungeon-win',
            visibleTextBlocks: [{ region: 'main', text: 'Dungeon Cleared!' }],
          }
        }
        return makeDialogObs(++seq)
      },
      executeAction: async ({ action }) => {
        clickCount += 1
        if (dialogPage < 3)
          dialogPage += 1
        else if (action.op === 'click')
          finishedDungeon = true
        return {
          dispatched: true,
          actionSummary: `click#${clickCount}`,
          afterObservation: finishedDungeon
            ? {
                ...makeDialogObs(++seq),
                surfaceHash: 'hash-dungeon-win',
                visibleTextBlocks: [{ region: 'main', text: 'Dungeon Cleared!' }],
              }
            : makeDialogObs(++seq),
          evidenceRefs: [`act:${clickCount}`],
        }
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'skill-priority-test',
      gameId: 'skill_rpg_dialog',
      displayName: 'Skill Dialog Test',
      entryUrl: 'https://mock.local/',
      goal: 'Advance story dialogue and enter the dungeon.',
      initialSkills: [
        {
          skillId: 'advance-dialogue-burst',
          name: 'Advance Multi-Page Story Dialogue',
          description: 'Clicks Next Line until dialogue closes.',
          autoTrigger: true,
          precondition: {
            kind: 'element_present',
            nameIncludes: 'Next Line',
          },
          // 4 micro-steps configured, but termination becomes true after 2 clicks!
          steps: [
            { op: 'click', nameIncludes: 'Next Line' },
            { op: 'click', nameIncludes: 'Next Line' },
            { op: 'click', nameIncludes: 'Next Line' },
            { op: 'click', nameIncludes: 'Next Line' },
          ],
          termination: {
            kind: 'text_matches',
            pattern: 'Dialogue Finished',
          },
        },
      ],
      safetyPolicy: { forbiddenTextPatterns: [] },
      evaluator: {
        terminalPatterns: { win: ['Dungeon Cleared!'] },
      },
    }

    const result = await runAtomicGameAgentSession({
      profile,
      driver,
      arm: 'airi-tiered-full',
      maxSteps: 3,
      tuning: { promptMode: 'v3.0' },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock-strategist',
          latencyMs: 5,
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Click Enter Dungeon.',
            memoryNotes: [],
          }),
        }),
      },
    })

    expect(result.outcome).toBe('win')
    // Step 1 ran via `specialized` skill router with 0 LLM calls and stopped cleanly after 2 clicks (not 4)!
    expect(result.trace[0]?.executedTier).toBe('specialized')
    expect(result.trace[0]?.llmCalls).toBe(0)
    expect(result.trace[0]?.macroId).toBe('advance-dialogue-burst')
    expect(clickCount).toBe(3) // 2 micro-steps inside skill + 1 Enter Dungeon click!
    expect(result.skillRegistrySnapshot?.skills['advance-dialogue-burst']?.stats.successes).toBe(1)
    expect(result.skillRegistrySnapshot?.skills['advance-dialogue-burst']?.stats.demoted).toBe(false)

    // Broken skill auto-demotion check: 2 consecutive dispatch failures demote the skill so Tier 1 takes over
    let brokenObsSeq = 0
    const staticObs = (): AtomicSurfaceObservation => ({
      observationId: `obs-broken-${++brokenObsSeq}`,
      surfaceHash: 'hash-static-broken',
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'Locked Door' }],
      elements: [
        {
          ref: 'e1',
          role: 'button',
          tag: 'button',
          name: 'Jammed Lever',
          disabled: false,
          bbox: { x: 200, y: 200, width: 140, height: 40 },
        },
      ],
      capturedAt: '2026-12-11T00:00:00.000Z',
      evidenceRefs: ['test:broken'],
    })
    const brokenDriver: AtomicSurfaceDriver = {
      observe: async () => staticObs(),
      executeAction: async () => ({
        dispatched: false,
        actionSummary: 'failed',
        error: 'Lever jammed',
        afterObservation: staticObs(),
        evidenceRefs: [],
      }),
    }
    const demoteRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'broken-skill-demote',
        gameId: 'broken_skill_game',
        displayName: 'Broken Skill',
        entryUrl: 'https://mock.local/',
        goal: 'Open door.',
        initialSkills: [
          {
            skillId: 'pull-jammed-lever',
            name: 'Pull Jammed Lever',
            description: 'Attempts lever pull.',
            autoTrigger: true,
            precondition: { kind: 'element_present', nameIncludes: 'Jammed Lever' },
            steps: [{ op: 'click', nameIncludes: 'Jammed Lever' }],
            termination: { kind: 'text_matches', pattern: 'Door Opened' },
          },
        ],
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: brokenDriver,
      arm: 'airi-tiered-no-diag',
      maxSteps: 3,
      tuning: { promptMode: 'v3.0' },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'mock-strategist',
          latencyMs: 3,
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'wait', ms: 500 },
            goalStatus: 'in_progress',
            rationale: 'Wait after skill demotion.',
            memoryNotes: [],
          }),
        }),
      },
    })
    expect(demoteRes.skillRegistrySnapshot?.skills['pull-jammed-lever']?.stats.demoted).toBe(true)
    expect(demoteRes.trace[2]?.executedTier).not.toBe('specialized')
  })

  it('hides session.checkpoint/restore when checkpoint="forbidden" or driver lacks capability, and executes branch checkpoint->restore->win with assistedByRestore=true when enabled [Guardrail 1 & I8]', async () => {
    type BranchNode = 'hub' | 'bad_end' | 'true_end'
    let branch: BranchNode = 'hub'
    const savedSlots = new Map<string, BranchNode>()
    let slotSeq = 0
    let obsSeq = 0

    const renderBranch = (): AtomicSurfaceObservation => ({
      observationId: `obs-avg-branch-${++obsSeq}`,
      surfaceHash: `hash-branch-${branch}`,
      viewport: { width: 1000, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [
        {
          region: 'h1',
          text: branch === 'hub' ? 'Crossroads Shrine' : (branch === 'bad_end' ? 'Cursed Abyss' : 'Starlight True Ending'),
        },
        {
          region: 'main',
          text: branch === 'hub'
            ? 'Two ancient paths diverge before you.'
            : (branch === 'bad_end' ? 'Dead end trap! No exit forward.' : 'True Ending Reached!'),
        },
      ],
      elements: branch === 'hub'
        ? [
            {
              ref: 'e1',
              role: 'button',
              tag: 'button',
              name: 'Descend into Dark Rift',
              disabled: false,
              bbox: { x: 260, y: 340, width: 240, height: 48 },
            },
            {
              ref: 'e2',
              role: 'button',
              tag: 'button',
              name: 'Ascend Starlight Stair',
              disabled: false,
              bbox: { x: 520, y: 340, width: 240, height: 48 },
            },
          ]
        : [
            {
              ref: 'e1',
              role: 'button',
              tag: 'button',
              name: 'Examine Trap',
              disabled: false,
              bbox: { x: 400, y: 400, width: 200, height: 44 },
            },
          ],
      capturedAt: '2026-12-11T00:00:00.000Z',
      evidenceRefs: [`branch:${branch}`],
    })

    const checkpointDriver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer'],
        checkpoint: { maxSlots: 4, supportsBranchTree: true },
      },
      observe: async () => renderBranch(),
      checkpoint: async (label) => {
        const slotId = `slot-${++slotSeq}-${label}`
        savedSlots.set(slotId, branch)
        return { slotId }
      },
      restore: async (slotId) => {
        const saved = savedSlots.get(slotId)
        if (!saved)
          throw new Error(`Missing slot ${slotId}`)
        branch = saved
        return { observation: renderBranch() }
      },
      executeAction: async ({ action }) => {
        if (branch === 'hub' && action.op === 'click') {
          branch = action.ref === 'e1' ? 'bad_end' : 'true_end'
        }
        return {
          dispatched: true,
          actionSummary: `click ${action.op === 'click' ? action.ref : ''}`,
          afterObservation: renderBranch(),
          evidenceRefs: ['act:branch'],
        }
      },
    }

    const avgProfile: GameValidationProfile = {
      profileId: 'avg-checkpoint-test',
      gameId: 'avg_crossroads',
      displayName: 'Crossroads AVG',
      entryUrl: 'file:///avg.html',
      goal: 'Reach the Starlight True Ending.',
      safetyPolicy: { forbiddenTextPatterns: [] },
      evaluator: {
        terminalPatterns: { win: ['True Ending Reached!'] },
      },
    }

    // 1) Guardrail 1: Under default `checkpoint: 'forbidden'`, checkpoint tools MUST NOT appear in prompt
    const forbiddenPrompts: string[] = []
    const forbiddenRes = await runAtomicGameAgentSession({
      profile: avgProfile,
      driver: checkpointDriver,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      tuning: { promptMode: 'v3.0' },
      runPolicy: { checkpoint: 'forbidden' },
      modelAdapter: {
        invoke: async (inv) => {
          forbiddenPrompts.push((inv.input as { system: string }).system)
          return {
            requestId: inv.requestId,
            adapterId: 'mock',
            latencyMs: 3,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'wait', ms: 300 },
              goalStatus: 'in_progress',
              rationale: 'Wait.',
              memoryNotes: [],
            }),
          }
        },
      },
    })
    expect(forbiddenPrompts[0]).not.toContain('session.checkpoint')
    expect(forbiddenPrompts[0]).not.toContain('tool.session-checkpoint')
    expect(forbiddenRes.assistedByRestore).toBeUndefined()

    // 2) Under `checkpoint: 'exploration'`, checkpoint -> bad branch -> restore -> true branch succeeds and stamps audit fields!
    branch = 'hub'
    const rawTurns: AtomicRawTurnRecord[] = []
    let turnCall = 0
    const explorePrompts: string[] = []
    const exploreRes = await runAtomicGameAgentSession({
      profile: avgProfile,
      driver: checkpointDriver,
      arm: 'airi-tiered-full',
      maxSteps: 3,
      tuning: { promptMode: 'v3.0' },
      runPolicy: { checkpoint: 'exploration' },
      dumpTrainingTrace: true,
      onRawTurn: t => rawTurns.push(t),
      modelAdapter: {
        invoke: async (inv) => {
          turnCall += 1
          const sys = (inv.input as { system: string }).system
          const usr = (inv.input as { user: string }).user
          explorePrompts.push(`${sys}\n${usr}`)

          if (turnCall === 1) {
            return {
              requestId: inv.requestId,
              adapterId: 'mock',
              latencyMs: 3,
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'session.checkpoint',
                input: { label: 'hub' },
                rationale: 'Save checkpoint before choosing branch.',
              }),
            }
          }
          if (turnCall === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'mock',
              latencyMs: 3,
              output: JSON.stringify({
                mode: 'act',
                action: { op: 'click', ref: 'e1' },
                goalStatus: 'in_progress',
                rationale: 'Try left branch first.',
                memoryNotes: [],
              }),
            }
          }
          if (turnCall === 3) {
            return {
              requestId: inv.requestId,
              adapterId: 'mock',
              latencyMs: 3,
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'session.restore',
                input: { slotId: 'slot-1-hub' },
                rationale: 'Hit dead-end Cursed Abyss; restore hub checkpoint.',
              }),
            }
          }
          // Turn call 4 (same step 2 right after session.restore!): e2 ("Ascend Starlight Stair") must already be visible!
          expect(usr).toContain('Ascend Starlight Stair')
          return {
            requestId: inv.requestId,
            adapterId: 'mock',
            latencyMs: 3,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e2' },
              goalStatus: 'in_progress',
              rationale: 'Take Starlight Stair after restore.',
              memoryNotes: [],
            }),
          }
        },
      },
    })

    expect(explorePrompts[0]).toContain('tool.session-checkpoint')
    expect(explorePrompts[0]).toContain('|session.checkpoint|session.restore|')
    expect(exploreRes.outcome).toBe('win')
    expect(exploreRes.assistedByRestore).toBe(true)
    expect(exploreRes.checkpointsSaved).toBe(1)
    expect(exploreRes.restoresUsed).toBe(1)
    expect(rawTurns.at(-1)?.assistedByRestore).toBe(true)
    const nodesWithRestoredEdge = Object.values(exploreRes.stateGraphSnapshot?.nodes ?? {})
      .filter(n => (n.restoredFrom?.length ?? 0) > 0)
    expect(nodesWithRestoredEdge.length).toBe(1)
  })
})
