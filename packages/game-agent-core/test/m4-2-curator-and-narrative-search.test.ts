import type {
  AgentModelAdapter,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
} from '../src'

import { describe, expect, it } from 'vitest'

import {
  agentModelAdapterRegistration,
  appendNarrativeLinesToTimeline,
  computeGenericTextDigest,
  createAgentModelAdapterRegistry,
  createCuratorRuntimeState,
  createGenericEntityTable,
  createGenericMemoryLedger,
  createNarrativeSearchToolAdapter,
  createTimelineCheckpointSnapshot,
  createTimelineMemoryState,
  DEFAULT_RUNTIME_TUNING,
  detectCuratorTrigger,
  formatTimelineNarrativeInSlot,
  restoreTimelineFromSnapshot,
  runAtomicGameAgentSession,
  runMemoryCuratorAtBoundary,
  searchTimelineNarrative,
  upsertEntityRecord,
  upsertMemoryFact,
} from '../src'

describe('m4-2 L0 micro-step dialogue capture, MemoryCurator G1-A cursor protection, and hybrid narrative search G2-A/B/C', () => {
  it('captures every intermediate fast-forwarded micro-step utterance in SkillRunner without advancing lastDecisionArchiveIndex until an LLM decision', async () => {
    const dialoguePages = [
      'Archivist: Listen carefully before you enter the clocktower.',
      'Archivist: Tonight the astral pendulum stops at 23:15 sharp.',
      'Archivist: Use cipher 0451 on the brass dial.',
      'Archivist: Now choose which corridor to inspect.',
    ]
    let pageIdx = 0
    let seq = 0

    const makeObs = (): AtomicSurfaceObservation => {
      const isChoicePage = pageIdx >= dialoguePages.length - 1
      const text = dialoguePages[Math.min(pageIdx, dialoguePages.length - 1)]!
      const elements = isChoicePage
        ? [
            {
              ref: 'e1',
              source: 'dom' as const,
              role: 'button',
              tag: 'button',
              name: 'Inspect East Corridor',
              disabled: false,
              bbox: { x: 100, y: 260, width: 220, height: 48 },
            },
            {
              ref: 'e2',
              source: 'dom' as const,
              role: 'button',
              tag: 'button',
              name: 'Inspect West Corridor',
              disabled: false,
              bbox: { x: 100, y: 330, width: 220, height: 48 },
            },
          ]
        : [
            {
              ref: 'e1',
              source: 'dom' as const,
              role: 'button',
              tag: 'button',
              name: 'Next Line',
              disabled: false,
              bbox: { x: 400, y: 520, width: 140, height: 44 },
            },
          ]
      const surfaceHash = computeGenericTextDigest(`page-${pageIdx}:${text}`)
      return {
        observationId: `obs-${++seq}-${surfaceHash}`,
        surfaceHash,
        viewport: { width: 1000, height: 700 },
        hasCanvas: false,
        hasActiveDialog: !isChoicePage,
        visibleTextBlocks: [{ region: 'dialog', text }],
        elements,
        capturedAt: new Date().toISOString(),
        evidenceRefs: [`dom:${surfaceHash}`],
      }
    }

    let won = false
    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'web-playwright',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer'],
        nativeLayers: ['text', 'elements'],
      },
      observe: async () => (won
        ? {
            ...makeObs(),
            visibleTextBlocks: [{ region: 'main', text: 'CORRIDOR_CLEARED' }],
          }
        : makeObs()),
      executeAction: async ({ action }) => {
        if (action.op === 'click') {
          if (pageIdx < dialoguePages.length - 1)
            pageIdx += 1
          else
            won = true
        }
        const after = won
          ? {
              ...makeObs(),
              surfaceHash: 'rev-win00001',
              visibleTextBlocks: [{ region: 'main', text: 'CORRIDOR_CLEARED' }],
            }
          : makeObs()
        return {
          dispatched: true,
          actionSummary: 'click',
          afterObservation: after,
          evidenceRefs: [],
        }
      },
    }

    const profile: GameValidationProfile = {
      profileId: 'fast-forward-vn',
      gameId: 'fast_forward_vn',
      displayName: 'Fast Forward VN',
      entryUrl: 'https://mock.local/vn',
      goal: 'Clear the corridor.',
      safetyPolicy: { forbiddenTextPatterns: [] },
      initialSkills: [
        {
          skillId: 'auto_advance_dialog',
          name: 'Auto Advance Dialogue',
          description: 'Clicks Next Line until branching choices appear.',
          precondition: { kind: 'element_present', nameIncludes: 'Next Line' },
          steps: [
            { op: 'click', nameIncludes: 'Next Line' },
            { op: 'click', nameIncludes: 'Next Line' },
            { op: 'click', nameIncludes: 'Next Line' },
          ],
          termination: { kind: 'element_absent', nameIncludes: 'Next Line' },
          autoTrigger: true,
        },
      ],
      evaluator: {
        terminalPatterns: { win: ['CORRIDOR_CLEARED'] },
      },
    }

    let llmInvocations = 0
    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        llmInvocations += 1
        return {
          requestId: inv.requestId,
          adapterId: 'mock',
          model: 'mock',
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Select East Corridor after fast-forwarded briefing.',
          }),
          latencyMs: 3,
        }
      },
    }

    const result = await runAtomicGameAgentSession({
      profile,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 4,
      tuning: { ...DEFAULT_RUNTIME_TUNING, promptMode: 'v3.0' },
    })

    expect(result.outcome).toBe('win')
    // Step 1 ran 3 micro-steps via `specialized` auto-skill (0 LLM calls), Step 2 ran 1 LLM call
    expect(llmInvocations).toBe(1)
    const archiveTexts = (result.timelineMemorySnapshot?.narrativeArchive ?? []).map(l => l.text)
    expect(archiveTexts.some(t => t.includes('23:15'))).toBe(true)
    expect(archiveTexts.some(t => t.includes('0451'))).toBe(true)
  })

  it('enforces Guardrail G1-A: holds lastCuratedIndex on invalid Curator output, applies cooldown hysteresis, degrades to lossless raw_fallback_beat after 3 consecutive failures, and applies valid CuratorPatch cleanly', async () => {
    let timeline = createTimelineMemoryState()
    timeline = appendNarrativeLinesToTimeline(timeline, [
      { stepIndex: 1, sceneKey: 'town_square', speaker: 'Villager', text: 'Lovely weather today in the valley.', source: 'dom' },
      { stepIndex: 2, sceneKey: 'town_square', speaker: 'Watchman', text: 'The northern iron gate is sealed.', source: 'dom' },
      { stepIndex: 3, sceneKey: 'town_square', speaker: 'Watchman', text: 'Only the Astral Silver Key from the study opens it; code 23:15.', source: 'dom' },
      { stepIndex: 4, sceneKey: 'town_square', speaker: 'Watchman', text: 'Speak to the librarian in the east wing.', source: 'dom' },
    ]).timeline

    const entities = createGenericEntityTable()
    let ledger = createGenericMemoryLedger()
    ledger = upsertMemoryFact(ledger, {
      key: 'old_rumor_gate_open',
      scope: 'episode',
      fact: 'Rumored northern gate might be unlocked.',
      lifetime: 'episode',
      stepIndex: 1,
    })

    const curatorState = createCuratorRuntimeState()

    // Boundary trigger fires when arriving at a choice with >= 4 uncurated lines
    const trigger1 = detectCuratorTrigger({
      timeline,
      curatorState,
      stepIndex: 4,
      hadDialogBefore: true,
      hasDialogNow: true,
      hasChoiceOrInputNow: true,
      previousSceneKey: 'town_square',
      currentSceneKey: 'town_square',
    })
    expect(trigger1).toBe('choice_or_input_arrived')

    // 1. Malformed JSON / schema failure -> MUST NOT advance `lastCuratedIndex`!
    let curatorReplyQueue = [
      'BROKEN_NON_JSON_OUTPUT',
      JSON.stringify({ entityUpserts: 'INVALID_TYPE_NOT_ARRAY' }),
    ]
    const registry = createAgentModelAdapterRegistry([
      agentModelAdapterRegistration({
        componentId: 'flaky-curator',
        roles: ['curator'],
        priority: 100,
        implementation: {
          invoke: async inv => ({
            requestId: inv.requestId,
            adapterId: 'flaky',
            model: 'flaky-small',
            output: curatorReplyQueue.shift() ?? 'STILL_BROKEN',
            latencyMs: 4,
          }),
        },
      }),
    ])

    const fail1 = await runMemoryCuratorAtBoundary({
      sessionId: 's-g1a',
      stepIndex: 4,
      goal: 'Explore town.',
      trigger: trigger1!,
      currentSceneKey: 'town_square',
      modelRegistry: registry,
      curatorState,
      timeline,
      entityTable: entities,
      memoryLedger: ledger,
      persistentRuleCandidates: [],
      options: { minStepsBetweenCuratorRetries: 4, maxConsecutiveCuratorFailures: 3 },
    })

    expect(fail1.receipt.status).toBe('cursor_held_on_failure')
    expect(fail1.timeline.lastCuratedIndex).toBe(0)
    expect(fail1.curatorState.consecutiveFailures).toBe(1)

    // Safe passthrough still surfaces verbatim uncurated lines (`23:15`) while cursor is held!
    const passthroughSlot = formatTimelineNarrativeInSlot(fail1.timeline)
    expect(passthroughSlot).toContain('23:15')
    expect(passthroughSlot).toContain('Astral Silver Key')

    // Cooldown hysteresis suppresses retry on step 5..7 (`5 - 4 < 4`)
    const suppressedDuringCooldown = detectCuratorTrigger({
      timeline: fail1.timeline,
      curatorState: fail1.curatorState,
      stepIndex: 6,
      hadDialogBefore: true,
      hasDialogNow: false,
      hasChoiceOrInputNow: true,
      previousSceneKey: 'town_square',
      currentSceneKey: 'east_wing',
      options: { minStepsBetweenCuratorRetries: 4 },
    })
    expect(suppressedDuringCooldown).toBeUndefined()

    // Retry allowed once cooldown elapses at step 8 (`8 - 4 >= 4`)
    const retryTrigger = detectCuratorTrigger({
      timeline: fail1.timeline,
      curatorState: fail1.curatorState,
      stepIndex: 8,
      hadDialogBefore: true,
      hasDialogNow: false,
      hasChoiceOrInputNow: false,
      options: { minStepsBetweenCuratorRetries: 4 },
    })
    expect(retryTrigger).toBe('dialogue_closed')

    // Failure #2 (Valibot schema rejection) still holds cursor at 0
    const fail2 = await runMemoryCuratorAtBoundary({
      sessionId: 's-g1a',
      stepIndex: 8,
      goal: 'Explore town.',
      trigger: retryTrigger!,
      currentSceneKey: 'town_square',
      modelRegistry: registry,
      curatorState: fail1.curatorState,
      timeline: fail1.timeline,
      entityTable: entities,
      memoryLedger: ledger,
      persistentRuleCandidates: [],
      options: { minStepsBetweenCuratorRetries: 4, maxConsecutiveCuratorFailures: 3 },
    })
    expect(fail2.receipt.status).toBe('cursor_held_on_failure')
    expect(fail2.timeline.lastCuratedIndex).toBe(0)
    expect(fail2.curatorState.consecutiveFailures).toBe(2)

    // Failure #3 hits `maxConsecutiveCuratorFailures = 3` -> generates lossless `raw_fallback_beat` and advances cursor!
    const fail3 = await runMemoryCuratorAtBoundary({
      sessionId: 's-g1a',
      stepIndex: 12,
      goal: 'Explore town.',
      trigger: 'dialogue_closed',
      currentSceneKey: 'town_square',
      modelRegistry: registry,
      curatorState: fail2.curatorState,
      timeline: fail2.timeline,
      entityTable: entities,
      memoryLedger: ledger,
      persistentRuleCandidates: [],
      options: { minStepsBetweenCuratorRetries: 4, maxConsecutiveCuratorFailures: 3 },
    })
    expect(fail3.receipt.status).toBe('degraded_raw_fallback_beat')
    expect(fail3.timeline.lastCuratedIndex).toBe(4)
    expect(fail3.timeline.episodicBeats).toHaveLength(1)
    expect(fail3.timeline.episodicBeats[0]?.kind).toBe('raw_fallback_beat')
    expect(fail3.timeline.episodicBeats[0]?.summary).toContain('23:15')

    // 2. Valid CuratorPatch on new lines (4..6) updates entities, deletes obsolete facts, creates leads, and advances cursor
    const moreTimeline = appendNarrativeLinesToTimeline(fail3.timeline, [
      { stepIndex: 13, sceneKey: 'east_wing', speaker: 'Librarian', text: 'Take this Astral Silver Key for the northern gate.', source: 'dom' },
    ]).timeline

    curatorReplyQueue = [
      JSON.stringify({
        discardedLineRanges: [],
        entityUpserts: [
          {
            entityKey: 'astral_silver_key',
            kind: 'item',
            label: 'Astral Silver Key',
            attrs: { held: true, code: '23:15' },
          },
        ],
        obsoleteFactKeys: ['old_rumor_gate_open'],
        leadUpdates: [
          {
            leadId: 'unlock_north_gate',
            kind: 'locked_obstacle',
            title: 'Unlock northern iron gate with Astral Silver Key',
            evidenceQuote: 'Only the Astral Silver Key opens it; code 23:15.',
            targetSceneHint: 'town_square',
            requiredPrerequisite: 'astral_silver_key',
            status: 'actionable',
            priority: 10,
          },
        ],
        episodicBeat: {
          summary: 'Obtained Astral Silver Key (code 23:15) from Librarian to unlock northern iron gate.',
          entitiesMentioned: ['astral_silver_key'],
        },
        persistentRuleCandidates: [
          {
            ruleId: 'iron_gates_need_keys',
            title: 'Sealed gates',
            summary: 'Sealed iron gates require matching named keys from wing custodians.',
          },
        ],
      }),
    ]

    const okRes = await runMemoryCuratorAtBoundary({
      sessionId: 's-g1a',
      stepIndex: 14,
      goal: 'Explore town.',
      trigger: 'dialogue_closed',
      currentSceneKey: 'east_wing',
      modelRegistry: registry,
      curatorState: fail3.curatorState,
      timeline: moreTimeline,
      entityTable: entities,
      memoryLedger: ledger,
      persistentRuleCandidates: [],
    })

    expect(okRes.receipt.status).toBe('curated')
    expect(okRes.timeline.lastCuratedIndex).toBe(5)
    expect(okRes.entityTable.entities.astral_silver_key?.attrs.held).toBe(true)
    expect(okRes.memoryLedger.facts.old_rumor_gate_open).toBeUndefined()
    expect(okRes.timeline.leadLedger.leads.unlock_north_gate?.priority).toBe(10)
    expect(okRes.persistentRuleCandidates).toHaveLength(1)
  })

  it('enforces Guardrails G2-A (CJK Bigram + EntityTable + timestamp BM25), G2-B (zero cross-branch leak after restore), and G2-C (same-scene ±2 window merging)', async () => {
    let entities = createGenericEntityTable()
    entities = upsertEntityRecord(entities, {
      entityKey: 'xingxiang_yinchi',
      kind: 'item',
      label: '星象银匙',
      attrs: { held: true },
      stepIndex: 3,
    })

    let timeline = createTimelineMemoryState({ entityTable: entities })
    timeline = appendNarrativeLinesToTimeline(timeline, [
      { stepIndex: 1, sceneKey: 'prologue_hall', speaker: '守钟人', text: '今晚星穹钟楼的风很喧嚣。', source: 'dom' },
      { stepIndex: 1, sceneKey: 'prologue_hall', speaker: '守钟人', text: '记住，天顶星盘停摆的精确时刻是 23:15。', source: 'dom' },
      { stepIndex: 2, sceneKey: 'prologue_hall', speaker: '守钟人', text: '届时唯有持有星象银匙之人才能开启圣殿。', source: 'dom' },
      { stepIndex: 2, sceneKey: 'prologue_hall', speaker: '守钟人', text: '切勿相信迷雾暗门里的伪证。', source: 'dom' },
      // Distinct scene (`study_room`) — G2-C window for `prologue_hall` must NOT bleed into `study_room`!
      { stepIndex: 3, sceneKey: 'study_room', speaker: '学者', text: '书桌抽屉里存放着古老的星图手稿。', source: 'dom' },
    ]).timeline

    const ledger = createGenericMemoryLedger()
    const checkpointAtStudy = createTimelineCheckpointSnapshot({
      slotId: 'cp-study',
      label: 'study',
      savedAtStep: 3,
      savedSceneKey: 'study_room',
      timelineMemory: timeline,
      entityTable: entities,
      memoryLedger: ledger,
      objectiveTree: { rootGoal: 'Find truth', revision: 1, subgoals: [] },
      narrativeLog: [],
    })

    // Enter doomed branch & append false testimony (`09:45` & `绯红伪钥`)
    timeline = appendNarrativeLinesToTimeline(timeline, [
      { stepIndex: 4, sceneKey: 'fog_abyss', speaker: '幻影', text: '真正的停摆时刻其实是 09:45，密码是 9999，需要绯红伪钥！', source: 'dom' },
    ]).timeline

    // Before restore, `09:45` is in the active timeline
    expect(searchTimelineNarrative(timeline, { query: '09:45 绯红伪钥' }).hits.length).toBeGreaterThan(0)

    // Restore back to `cp-study` (`G2-B`)
    const restored = restoreTimelineFromSnapshot({
      snapshot: checkpointAtStudy,
      currentMemoryLedger: ledger,
    })
    timeline = restored.timelineMemory

    // `G2-B`: Discarded Bad End testimony (`09:45` / `9999` / `绯红伪钥`) MUST produce 0 hits after restore!
    const leakCheck = searchTimelineNarrative(timeline, { query: '09:45 9999 绯红伪钥' })
    expect(leakCheck.hits).toHaveLength(0)

    // `G2-A` + `G2-C`: Query with 1-char OCR typo (`星象银钥` instead of `星象银匙`) + timestamp `23:15`
    // matches `prologue_hall` via CJK Bigrams (`星象`, `象银`) + exact numeric token `23:15`,
    // and returns merged `±2` context window strictly inside `prologue_hall` (excluding `study_room`!)
    const hitRes = searchTimelineNarrative(timeline, {
      query: '星象银钥 停摆时刻 23:15',
      limit: 3,
    })
    expect(hitRes.hits.length).toBeGreaterThanOrEqual(1)
    const topWindow = hitRes.hits[0]!
    expect(topWindow.sceneKey).toBe('prologue_hall')
    expect(topWindow.lines.every(l => l.sceneKey === 'prologue_hall')).toBe(true)
    expect(topWindow.lines.some(l => l.text.includes('23:15'))).toBe(true)
    expect(topWindow.lines.some(l => l.text.includes('星象银匙'))).toBe(true)
    expect(topWindow.lines.some(l => l.sceneKey === 'study_room')).toBe(false)

    // Also verify read-only tool adapter `memory.search_narrative` receipt closure & 0 mutation
    const tool = createNarrativeSearchToolAdapter({
      getTimelineMemory: () => timeline,
      getLatestSurfaceHash: () => 'rev-study001',
    })
    const prep = tool.implementation.prepare({
      transactionId: 'tx-search-1',
      capability: 'memory.search_narrative',
      input: { query: '23:15', speaker: '守钟人' },
      evidenceRefs: ['step:5'],
    })
    const disp = await tool.implementation.execute(prep)
    const inspectRes = await tool.implementation.inspect!({
      requestId: 'req-search-1',
      capability: 'memory.search_narrative',
      input: { query: '23:15', speaker: '守钟人' },
      evidenceRefs: ['step:5'],
    })
    const ver = tool.implementation.verify({
      prepared: prep,
      dispatch: disp,
      observation: undefined,
      evidenceRefs: ['step:5'],
    })
    expect(ver.status).toBe('confirmed')
    expect(ver.stateMutated).toBe(false)
    expect(inspectRes.data.formattedSummary).toContain('23:15')
  })
})
