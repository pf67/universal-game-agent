import type {
  AgentModelAdapter,
  AgentToolDescriptor,
  AtomicRawTurnRecord,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  GameValidationProfile,
} from '../src'

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  appendNarrativeLinesToTimeline,
  buildAtomicGameAgentPrompt,
  computeTuningHash,
  createTimelineMemoryState,
  resolveDeliberationMode,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
} from '../src'

const GENERIC_PROFILE: GameValidationProfile = {
  profileId: 'generic-m10-1-suite',
  gameId: 'generic_deliberation_suite',
  displayName: 'Generic Deliberation Suite',
  entryUrl: 'https://generic.local/session',
  goal: 'Verify archived evidence before irreversible choices and optimize multi-candidate tactical turns.',
  viewport: { width: 1280, height: 720 },
  safetyPolicy: {
    forbiddenTextPatterns: ['external account'],
  },
  evaluator: {
    terminalPatterns: {
      win: ['EPISODE_CLEARED'],
    },
  },
}

const TOOL_DESCRIPTORS_WITH_SEARCH: AgentToolDescriptor[] = [
  {
    componentId: 'tool.ui-observe',
    capabilities: ['tool.inspect:ui.observe'],
    sideEffects: [],
    preconditions: [],
  },
  {
    componentId: 'tool.memory-search-narrative',
    capabilities: ['tool.inspect:memory.search_narrative'],
    sideEffects: [],
    preconditions: [],
  },
]

describe('m10-1 v3.2 tier 2-deep tactical deliberation and cross-turn evidence retrieval guardrail', () => {
  it('preserves zero-byte prompt drift and frozen tuning hashes across all legacy prompt modes (v1..v3.1) and zero extra tokens on ordinary v3.2 steps', () => {
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v1-sft-compat' }))).toBe('rev-5dd09d13')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v2.2', perception: { pixelTier2DualFrame: true } }))).toBe('rev-ffd27bd2')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.0' }))).toBe('rev-d52a4580')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1' }))).toBe('rev-dd563470')
    expect(computeTuningHash(resolveRuntimeTuning({ promptMode: 'v3.1', perception: { pixelTier2DualFrame: true } }))).toBe('rev-9837959b')

    const richObs: AtomicSurfaceObservation = {
      observationId: 'obs-legacy-parity',
      surfaceHash: 'hash-legacy-parity',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [{ region: 'dialog', text: 'Which statement contradicts the earlier log? (AP 3/4)' }],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Option A (Cost 2)', disabled: false, inDialog: true, highlighted: true, bbox: { x: 200, y: 300, width: 200, height: 44 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Option B (Cost 1)', disabled: false, inDialog: true, bbox: { x: 200, y: 360, width: 200, height: 44 } },
        { ref: 'e3', role: 'button', tag: 'button', name: 'End Phase', disabled: false, zone: 'action_panel', bbox: { x: 1020, y: 620, width: 160, height: 44 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    const seededTl = appendNarrativeLinesToTimeline(createTimelineMemoryState(), [
      { stepIndex: 1, sceneKey: 'hall-1', speaker: 'Archivist', text: 'Arrival log recorded 21:45 at Gate B.', source: 'dom' },
    ]).timeline

    for (const legacyMode of ['v1-sft-compat', 'v2-structured', 'v2.1', 'v2.2', 'v3.0', 'v3.1'] as const) {
      expect(resolveDeliberationMode({
        promptMode: legacyMode,
        observation: richObs,
        enableThinking: true,
        enableMemory: true,
        stepIndex: 4,
        currentSceneKey: 'hall-2',
        timelineMemory: seededTl,
        toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
      })).toBe('standard')

      const tuning = resolveRuntimeTuning({ promptMode: legacyMode })
      const baselinePrompt = buildAtomicGameAgentPrompt({
        profile: GENERIC_PROFILE,
        toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
        observation: richObs,
        memoryDigest: 'empty',
        scratchpad: [],
        enableThinking: true,
        stepIndex: 4,
        tuning,
      })
      const withExplicitFlagPrompt = buildAtomicGameAgentPrompt({
        profile: GENERIC_PROFILE,
        toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
        observation: richObs,
        memoryDigest: 'empty',
        scratchpad: [],
        enableThinking: true,
        stepIndex: 4,
        deliberationMode: 'tactical_and_evidence',
        tuning,
      })
      expect(withExplicitFlagPrompt.system).toBe(baselinePrompt.system)
      expect(withExplicitFlagPrompt.user).toBe(baselinePrompt.user)
      expect(withExplicitFlagPrompt.user).not.toContain('[Deliberation Guardrail')
    }

    // Ordinary linear advance step in v3.2 MUST inject 0 extra tokens
    const linearObs: AtomicSurfaceObservation = {
      observationId: 'obs-v32-linear',
      surfaceHash: 'hash-v32-linear',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'The corridor continues north.' }],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Continue', disabled: false, bbox: { x: 560, y: 620, width: 160, height: 44 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    const v32Tuning = resolveRuntimeTuning({ promptMode: 'v3.2' })
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: linearObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 3,
      currentSceneKey: 'corridor-2',
      timelineMemory: seededTl,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
    })).toBe('standard')

    const v32Base = buildAtomicGameAgentPrompt({
      profile: GENERIC_PROFILE,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
      observation: linearObs,
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: false,
      stepIndex: 3,
      tuning: v32Tuning,
    })
    const v32Standard = buildAtomicGameAgentPrompt({
      profile: GENERIC_PROFILE,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
      observation: linearObs,
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: false,
      stepIndex: 3,
      deliberationMode: 'standard',
      tuning: v32Tuning,
    })
    expect(v32Standard.system).toBe(v32Base.system)
    expect(v32Standard.user).toBe(v32Base.user)
    expect(v32Standard.user).not.toContain('[Deliberation Guardrail')
  })

  it('triggers tactical_multi_candidate in v3.2 Tier 2 on >=3 enabled multi-resource/heterogeneous candidates while excluding disabled, nav, and destructive controls', () => {
    const mostlyDisabledObs: AtomicSurfaceObservation = {
      observationId: 'obs-disabled-filter',
      surfaceHash: 'hash-disabled-filter',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'hud', text: 'Energy 0/4' }],
      elements: [
        // Only 1 genuinely playable enabled control (`e1`)!
        { ref: 'e1', role: 'button', tag: 'button', name: 'End Turn', disabled: false, zone: 'action_panel', bbox: { x: 1080, y: 620, width: 140, height: 42 } },
        // 4 disabled controls MUST NOT count!
        { ref: 'e2', role: 'button', tag: 'button', name: 'Unit Alpha (Cost 2)', disabled: true, highlighted: true, zone: 'bottom_bar', bbox: { x: 120, y: 620, width: 150, height: 60 } },
        { ref: 'e3', role: 'button', tag: 'button', name: 'Unit Beta (Cost 3)', disabled: true, zone: 'bottom_bar', bbox: { x: 290, y: 620, width: 150, height: 60 } },
        { ref: 'e4', role: 'button', tag: 'button', name: 'Sector North (+2)', disabled: true, zone: 'main_board', bbox: { x: 420, y: 280, width: 180, height: 80 } },
        { ref: 'e5', role: 'button', tag: 'button', name: 'Sector East (+1)', disabled: true, zone: 'main_board', bbox: { x: 640, y: 280, width: 180, height: 80 } },
        // Navigation & destructive controls MUST NOT count either!
        { ref: 'e6', role: 'link', tag: 'a', name: 'Home Lobby', disabled: false, inNavigation: true, bbox: { x: 24, y: 16, width: 100, height: 28 } },
        { ref: 'e7', role: 'button', tag: 'button', name: 'Surrender', disabled: false, zone: 'side_panel', bbox: { x: 1120, y: 60, width: 120, height: 36 } },
        { ref: 'e8', role: 'button', tag: 'button', name: 'Buy Now', disabled: false, zone: 'side_panel', bbox: { x: 1120, y: 110, width: 120, height: 36 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }

    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: mostlyDisabledObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 5,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
    })).toBe('standard')

    const tacticalBoardObs: AtomicSurfaceObservation = {
      ...mostlyDisabledObs,
      observationId: 'obs-tactical-active',
      surfaceHash: 'hash-tactical-active',
      visibleTextBlocks: [{ region: 'hud', text: 'Energy 3/4 | Round 4' }],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Operator Alpha (Cost 2 / ATK 4)', disabled: false, highlighted: true, containerBadgeDelta: ['+2'], zone: 'bottom_bar', bbox: { x: 120, y: 620, width: 160, height: 64 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Tactical Barrier (Cost 1)', disabled: false, zone: 'bottom_bar', bbox: { x: 300, y: 620, width: 160, height: 64 } },
        { ref: 'e3', role: 'button', tag: 'button', name: 'Frontline Tile B2', disabled: false, zone: 'main_board', bbox: { x: 520, y: 310, width: 160, height: 80 } },
        { ref: 'e4', role: 'button', tag: 'button', name: 'End Turn', disabled: false, zone: 'action_panel', bbox: { x: 1080, y: 620, width: 140, height: 42 } },
      ],
    }

    // Tier 1 (`enableThinking: false`) -> `standard` (zero overhead on fast steps)
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: tacticalBoardObs,
      enableThinking: false,
      enableMemory: true,
      stepIndex: 5,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
    })).toBe('standard')

    // Tier 2 (`enableThinking: true`) -> `tactical_multi_candidate`
    // Even if a numeric score-driven board has non-speaker status logs in `timelineMemory`, pure board modals stay tactical!
    const boardLogTl = appendNarrativeLinesToTimeline(createTimelineMemoryState(), [
      { stepIndex: 2, sceneKey: 'board-r2', text: 'Round 2 resolved: Score 3 vs 2.', source: 'dom' },
    ]).timeline
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: { ...tacticalBoardObs, hasActiveDialog: true },
      enableThinking: true,
      enableMemory: true,
      stepIndex: 5,
      timelineMemory: boardLogTl,
      evalState: { isTerminal: false, objectiveScore: 3, targetObjectiveScore: 8 },
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
    })).toBe('tactical_multi_candidate')

    const v32TacticalPrompt = buildAtomicGameAgentPrompt({
      profile: GENERIC_PROFILE,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
      observation: tacticalBoardObs,
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: true,
      stepIndex: 5,
      deliberationMode: 'tactical_multi_candidate',
      tuning: resolveRuntimeTuning({ promptMode: 'v3.2' }),
    })
    expect(v32TacticalPrompt.user).toContain('[Deliberation Guardrail (tactical_multi_candidate)]:')
    expect(v32TacticalPrompt.user).toContain('Tactical Multi-Candidate Check:')
  })

  it('triggers evidence_cross_check in v3.2 before branch/presentation choices, auto-extinguishes immediately after memory.search_narrative (within-turn & across same-scene / 2-step cooldown), and re-arms on later scenes', async () => {
    let phase: 'testimony' | 'interrogation_q1' | 'interrogation_q1_followup' | 'interrogation_q1_flicker' | 'interrogation_q2' | 'cleared' = 'testimony'
    let obsCounter = 0

    const buildPhaseObs = (): AtomicSurfaceObservation => {
      obsCounter += 1
      if (phase === 'testimony') {
        return {
          observationId: `obs-ev-${obsCounter}`,
          surfaceHash: 'hash-testimony-1',
          surfaceMode: 'dom',
          viewport: { width: 1280, height: 720 },
          hasCanvas: false,
          hasActiveDialog: false,
          visibleTextBlocks: [
            { region: 'main', text: 'Inspector: The harbor gate log recorded departure at 23:15 under Vault Code 7419.' },
          ],
          elements: [
            { ref: 'e1', role: 'button', tag: 'button', name: 'Next Statement', disabled: false, bbox: { x: 540, y: 620, width: 180, height: 44 } },
          ],
          capturedAt: '2026-12-13T00:00:00.000Z',
          evidenceRefs: [],
        }
      }
      if (phase === 'interrogation_q1' || phase === 'interrogation_q1_followup') {
        return {
          observationId: `obs-ev-${obsCounter}`,
          surfaceHash: 'hash-interrogation-q1',
          surfaceMode: 'dom',
          viewport: { width: 1280, height: 720 },
          hasCanvas: false,
          hasActiveDialog: true,
          visibleTextBlocks: [
            { region: 'dialog', text: 'Witness claims departure happened at 21:00. Which record disproves this claim?' },
          ],
          elements: [
            { ref: 'e1', role: 'button', tag: 'button', name: 'Present Harbor Gate Log', disabled: false, inDialog: true, bbox: { x: 380, y: 300, width: 320, height: 44 } },
            { ref: 'e2', role: 'button', tag: 'button', name: 'Present Weather Bulletin', disabled: false, inDialog: true, bbox: { x: 380, y: 360, width: 320, height: 44 } },
          ],
          capturedAt: '2026-12-13T00:00:00.000Z',
          evidenceRefs: [],
        }
      }
      if (phase === 'interrogation_q1_flicker') {
        // Simulates slight sceneKey shift within 2-step cooldown (`step 4 <= 2 + 2`) -> MUST still stay extinguished!
        return {
          observationId: `obs-ev-${obsCounter}`,
          surfaceHash: 'hash-interrogation-q1-sub',
          surfaceMode: 'dom',
          viewport: { width: 1280, height: 720 },
          hasCanvas: false,
          hasActiveDialog: true,
          visibleTextBlocks: [
            { region: 'dialog', text: 'Confirm the exact timestamp region on the document?' },
          ],
          elements: [
            { ref: 'e1', role: 'button', tag: 'button', name: 'Highlight Timestamp Line', disabled: false, inDialog: true, bbox: { x: 380, y: 300, width: 320, height: 44 } },
            { ref: 'e2', role: 'button', tag: 'button', name: 'Highlight Header Stamp', disabled: false, inDialog: true, bbox: { x: 380, y: 360, width: 320, height: 44 } },
          ],
          capturedAt: '2026-12-13T00:00:00.000Z',
          evidenceRefs: [],
        }
      }
      if (phase === 'interrogation_q2') {
        // Step 5 (`5 - 2 = 3 > 2` AND distinct new sceneKey) -> MUST re-arm `evidence_cross_check`!
        return {
          observationId: `obs-ev-${obsCounter}`,
          surfaceHash: 'hash-interrogation-q2',
          surfaceMode: 'dom',
          viewport: { width: 1280, height: 720 },
          hasCanvas: false,
          hasActiveDialog: true,
          visibleTextBlocks: [
            { region: 'dialog', text: 'Enter the 4-digit Vault Code mentioned in the earlier inspection report?' },
          ],
          elements: [
            { ref: 'e1', role: 'textbox', tag: 'input', name: 'Vault Code Input', disabled: false, inDialog: true, bbox: { x: 420, y: 320, width: 260, height: 42 } },
          ],
          capturedAt: '2026-12-13T00:00:00.000Z',
          evidenceRefs: [],
        }
      }
      return {
        observationId: `obs-ev-${obsCounter}`,
        surfaceHash: 'hash-cleared',
        surfaceMode: 'dom',
        viewport: { width: 1280, height: 720 },
        hasCanvas: false,
        hasActiveDialog: false,
        visibleTextBlocks: [{ region: 'main', text: 'EPISODE_CLEARED' }],
        elements: [],
        capturedAt: '2026-12-13T00:00:00.000Z',
        evidenceRefs: [],
      }
    }

    const driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'mock-deliberation-dom',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref', 'pointer', 'keyboard'],
        nativeLayers: ['elements', 'text'],
      },
      observe: async () => buildPhaseObs(),
      executeAction: async () => {
        if (phase === 'testimony')
          phase = 'interrogation_q1'
        else if (phase === 'interrogation_q1')
          phase = 'interrogation_q1_followup'
        else if (phase === 'interrogation_q1_followup')
          phase = 'interrogation_q1_flicker'
        else if (phase === 'interrogation_q1_flicker')
          phase = 'interrogation_q2'
        else if (phase === 'interrogation_q2')
          phase = 'cleared'
        return {
          dispatched: true,
          actionSummary: 'dispatched',
          afterObservation: buildPhaseObs(),
          evidenceRefs: [],
        }
      },
    }

    const attemptLogs: Array<{
      stepIndex: number
      systemPrompt: string
      userPrompt: string
      deliberationMode?: string
    }> = []

    const modelAdapter: AgentModelAdapter = {
      invoke: async (inv) => {
        if (inv.role !== 'strategist') {
          return {
            requestId: inv.requestId,
            adapterId: 'mock-aux-role',
            latencyMs: 1,
            output: '{"summary":"Archived testimony beat."}',
          }
        }
        const input = inv.input as { system: string, user: string }
        const meta = (inv.metadata ?? {}) as { stepIndex?: number, deliberationMode?: string, scratchpad?: string[] }
        const stepIdx = Number(meta.stepIndex ?? 1)
        attemptLogs.push({
          stepIndex: stepIdx,
          systemPrompt: input.system,
          userPrompt: input.user,
          deliberationMode: meta.deliberationMode,
        })

        const hasSearchReceipt = (meta.scratchpad ?? []).some(s => s.startsWith('Tool [memory.search_narrative] =>'))
        if (stepIdx === 1) {
          return {
            requestId: inv.requestId,
            adapterId: 'mock-v32-delib',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'act',
              action: { op: 'click', ref: 'e1' },
              goalStatus: 'in_progress',
              rationale: 'Advance testimony.',
              memoryNotes: [],
            }),
          }
        }
        if (stepIdx === 2 && !hasSearchReceipt) {
          return {
            requestId: inv.requestId,
            adapterId: 'mock-v32-delib',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'tool_call',
              capability: 'memory.search_narrative',
              input: { query: '23:15 harbor gate' },
              rationale: 'Cross-check exact archived departure timestamp before presenting evidence.',
            }),
          }
        }
        if (stepIdx === 5 && !hasSearchReceipt) {
          return {
            requestId: inv.requestId,
            adapterId: 'mock-v32-delib',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'tool_call',
              capability: 'memory.search_narrative',
              input: { query: 'Vault Code' },
              rationale: 'Retrieve archived 4-digit Vault Code before submitting textbox answer.',
            }),
          }
        }
        if (stepIdx === 5) {
          return {
            requestId: inv.requestId,
            adapterId: 'mock-v32-delib',
            latencyMs: 1,
            output: `<think>\nVerified Vault Code 7419 from search receipt.\n</think>\n${JSON.stringify({
              mode: 'act',
              action: { op: 'type', ref: 'e1', text: '7419', submit: true },
              goalStatus: 'in_progress',
              rationale: 'Submit verified Vault Code 7419.',
              memoryNotes: [],
            })}`,
          }
        }
        return {
          requestId: inv.requestId,
          adapterId: 'mock-v32-delib',
          latencyMs: 1,
          output: `<think>\nCommit verified evidence selection.\n</think>\n${JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Select verified option e1.',
            memoryNotes: [],
          })}`,
        }
      },
    }

    const rawTurns: AtomicRawTurnRecord[] = []
    const res = await runAtomicGameAgentSession({
      profile: GENERIC_PROFILE,
      driver,
      modelAdapter,
      arm: 'airi-tiered-full',
      maxSteps: 6,
      tuning: { promptMode: 'v3.2' },
      dumpTrainingTrace: true,
      onRawTurn: (turn) => {
        rawTurns.push(turn)
      },
    })

    expect(res.outcome).toBe('win')
    expect(res.steps).toBe(5)

    // Step 1: archive has no prior-step lines (`P2-03`) -> `standard`, AND `systemPrompt` suppresses `FIRST` search imperative!
    expect(res.trace[0]?.deliberationMode).toBe('standard')
    expect(attemptLogs.find(a => a.stepIndex === 1)?.userPrompt).not.toContain('[Deliberation Guardrail')
    expect(attemptLogs.find(a => a.stepIndex === 1)?.systemPrompt).not.toContain('capability="memory.search_narrative" FIRST')

    // Step 2: loop 0 triggers `evidence_cross_check`, loop 1 (after `memory.search_narrative` tool receipt) immediately extinguishes BOTH userPrompt AND systemPrompt (`P1-01`)!
    const step2Attempts = attemptLogs.filter(a => a.stepIndex === 2)
    expect(step2Attempts).toHaveLength(2)
    expect(step2Attempts[0]?.deliberationMode).toBe('evidence_cross_check')
    expect(step2Attempts[0]?.userPrompt).toContain('[Deliberation Guardrail (evidence_cross_check)]:')
    expect(step2Attempts[0]?.systemPrompt).toContain('capability="memory.search_narrative" FIRST')
    expect(step2Attempts[1]?.deliberationMode).toBe('standard')
    expect(step2Attempts[1]?.userPrompt).not.toContain('[Deliberation Guardrail')
    expect(step2Attempts[1]?.systemPrompt).not.toContain('capability="memory.search_narrative" FIRST')
    expect(res.trace[1]?.deliberationMode).toBe('evidence_cross_check')
    expect(rawTurns[1]?.deliberationMode).toBe('evidence_cross_check')

    // Step 3 (same sceneKey) & Step 4 (different sceneKey but within 2-step cooldown `4 - 2 <= 2`) -> BOTH userPrompt AND systemPrompt stay extinguished (`P1-01`)!
    expect(res.trace[2]?.deliberationMode).toBe('standard')
    expect(attemptLogs.find(a => a.stepIndex === 3)?.userPrompt).not.toContain('[Deliberation Guardrail')
    expect(attemptLogs.find(a => a.stepIndex === 3)?.systemPrompt).not.toContain('capability="memory.search_narrative" FIRST')
    expect(res.trace[3]?.deliberationMode).toBe('standard')
    expect(attemptLogs.find(a => a.stepIndex === 4)?.userPrompt).not.toContain('[Deliberation Guardrail')
    expect(attemptLogs.find(a => a.stepIndex === 4)?.systemPrompt).not.toContain('capability="memory.search_narrative" FIRST')

    // Step 5 (`5 - 2 = 3 > 2` AND distinct new sceneKey with modal textbox deduction) -> re-arms `evidence_cross_check`, then extinguishes BOTH on loop 1!
    const step5Attempts = attemptLogs.filter(a => a.stepIndex === 5)
    expect(step5Attempts).toHaveLength(2)
    expect(step5Attempts[0]?.deliberationMode).toBe('evidence_cross_check')
    expect(step5Attempts[0]?.userPrompt).toContain('[Deliberation Guardrail (evidence_cross_check)]:')
    expect(step5Attempts[0]?.systemPrompt).toContain('capability="memory.search_narrative" FIRST')
    expect(step5Attempts[1]?.deliberationMode).toBe('standard')
    expect(step5Attempts[1]?.userPrompt).not.toContain('[Deliberation Guardrail')
    expect(step5Attempts[1]?.systemPrompt).not.toContain('capability="memory.search_narrative" FIRST')
    expect(res.trace[4]?.deliberationMode).toBe('evidence_cross_check')
  })

  it('enforces M10-1.1 P1-01..02 & P2-01..03: independent surfaceHash extinguishment, v3.1 timelineMemorySnapshot zero-byte freeze, reversible_nav & input[type=button] exclusion, and prior-step archive gate', async () => {
    // 1. `P1-01`: `surfaceHash` independently extinguishes even when `currentSceneKey` is non-empty and changed (`scene-b !== scene-a`) after >2 steps!
    const searchedTl = {
      ...appendNarrativeLinesToTimeline(createTimelineMemoryState(), [
        { stepIndex: 1, sceneKey: 'scene-0', speaker: 'Clerk', text: 'Receipt 8821.', source: 'dom' },
      ]).timeline,
      lastNarrativeSearchStep: 2,
      lastNarrativeSearchSceneKey: 'scene-a',
      lastNarrativeSearchSurfaceHash: 'hash-same-surface',
    }
    const choiceObs: AtomicSurfaceObservation = {
      observationId: 'obs-hash-ext',
      surfaceHash: 'hash-same-surface',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [{ region: 'dialog', text: 'Which receipt number was filed?' }],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Option 8821', disabled: false, inDialog: true, bbox: { x: 200, y: 260, width: 200, height: 42 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Option 9910', disabled: false, inDialog: true, bbox: { x: 200, y: 320, width: 200, height: 42 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: choiceObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 8,
      currentSceneKey: 'scene-b',
      timelineMemory: searchedTl,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
    })).toBe('standard')

    // 2. `P2-03`: Step 1 self-archived current observation (`line.stepIndex === 1` at `stepIndex === 1`) MUST NOT trigger `evidence_cross_check`!
    const currentStepOnlyTl = appendNarrativeLinesToTimeline(createTimelineMemoryState(), [
      { stepIndex: 1, sceneKey: 'scene-q1', speaker: 'Prompt', text: 'Which option opens the gate?', source: 'dom' },
    ]).timeline
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: choiceObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 1,
      currentSceneKey: 'scene-q1',
      timelineMemory: currentStepOnlyTl,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
    })).toBe('standard')

    // 3. `P2-01` & `P2-02`: `[Draw, Pass, Back]` excludes `Back` (`reversible_nav`) -> `< 3` tactical candidates -> `standard`;
    //    and `<input type="button" value="Confirm">` (`tag: 'input', role: 'button'`) on a score-driven board modal MUST NOT be misclassified as text entry!
    const drawPassBackObs: AtomicSurfaceObservation = {
      observationId: 'obs-draw-pass-back',
      surfaceHash: 'hash-draw-pass-back',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [{ region: 'main', text: 'Turn Phase?' }],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Draw', disabled: false, inDialog: true, bbox: { x: 200, y: 260, width: 140, height: 42 } },
        { ref: 'e2', role: 'button', tag: 'input', name: 'Pass', value: 'Pass', disabled: false, inDialog: true, bbox: { x: 360, y: 260, width: 140, height: 42 } },
        { ref: 'e3', role: 'button', tag: 'button', name: 'Back', disabled: false, inDialog: true, bbox: { x: 520, y: 260, width: 140, height: 42 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    const boardOnlyTl = appendNarrativeLinesToTimeline(createTimelineMemoryState(), [
      { stepIndex: 1, sceneKey: 'board-1', text: 'Score 1 vs 0', source: 'dom' },
    ]).timeline
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: drawPassBackObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 3,
      currentSceneKey: 'board-2',
      timelineMemory: boardOnlyTl,
      evalState: { isTerminal: false, objectiveScore: 1, targetObjectiveScore: 5 },
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
    })).toBe('standard')

    // 3b. `P2-02` Playwright plain text `<input>` (`tag: 'input', role: 'input'`, `checked: undefined`) inside a dialog/question DOES trigger `evidence_cross_check`!
    const playwrightTextInputObs: AtomicSurfaceObservation = {
      observationId: 'obs-pw-text-input',
      surfaceHash: 'hash-pw-text-input',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [{ region: 'dialog', text: 'Enter the 4-digit receipt code?' }],
      elements: [
        { ref: 'e1', role: 'input', tag: 'input', name: 'Receipt Code', disabled: false, inDialog: true, bbox: { x: 240, y: 280, width: 220, height: 40 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: playwrightTextInputObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 3,
      currentSceneKey: 'board-2',
      timelineMemory: boardOnlyTl,
      evalState: { isTerminal: false, objectiveScore: 1, targetObjectiveScore: 5 },
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
    })).toBe('evidence_cross_check')

    // 4. `P1-02`: Calling `memory.search_narrative` in `promptMode: 'v3.1'` MUST NOT write `lastNarrativeSearch*` onto `timelineMemorySnapshot`!
    let v31Step = 0
    const v31Driver: AtomicSurfaceDriver = {
      capabilities: {
        driverId: 'mock-v31-freeze',
        clockModel: 'turn_based_dom',
        inputModes: ['dom_ref'],
        nativeLayers: ['elements', 'text'],
      },
      observe: async () => ({
        observationId: `v31-${++v31Step}`,
        surfaceHash: v31Step === 1 ? 'v31-h1' : 'v31-win',
        surfaceMode: 'dom',
        viewport: { width: 1280, height: 720 },
        hasCanvas: false,
        hasActiveDialog: true,
        visibleTextBlocks: [{ region: 'main', text: v31Step >= 3 ? 'EPISODE_CLEARED' : 'Archive Clue 5512' }],
        elements: v31Step >= 3
          ? []
          : [{ ref: 'e1', role: 'button', tag: 'button', name: 'Proceed', disabled: false, inDialog: true, bbox: { x: 300, y: 300, width: 160, height: 42 } }],
        capturedAt: '2026-12-13T00:00:00.000Z',
        evidenceRefs: [],
      }),
      executeAction: async () => ({
        dispatched: true,
        actionSummary: 'click e1',
        afterObservation: {
          observationId: 'v31-after',
          surfaceHash: 'v31-win',
          surfaceMode: 'dom',
          viewport: { width: 1280, height: 720 },
          hasCanvas: false,
          hasActiveDialog: false,
          visibleTextBlocks: [{ region: 'main', text: 'EPISODE_CLEARED' }],
          elements: [],
          capturedAt: '2026-12-13T00:00:00.000Z',
          evidenceRefs: [],
        },
        evidenceRefs: [],
      }),
    }
    let v31CalledSearch = false
    const v31Model: AgentModelAdapter = {
      invoke: async (inv) => {
        if (inv.role !== 'strategist')
          return { requestId: inv.requestId, adapterId: 'aux', latencyMs: 1, output: '{}' }
        if (!v31CalledSearch) {
          v31CalledSearch = true
          return {
            requestId: inv.requestId,
            adapterId: 'v31-strategist',
            latencyMs: 1,
            output: JSON.stringify({
              mode: 'tool_call',
              capability: 'memory.search_narrative',
              input: { query: '5512' },
              rationale: 'Search clue in v3.1',
            }),
          }
        }
        return {
          requestId: inv.requestId,
          adapterId: 'v31-strategist',
          latencyMs: 1,
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Click e1',
            memoryNotes: [],
          }),
        }
      },
    }
    const v31Res = await runAtomicGameAgentSession({
      profile: GENERIC_PROFILE,
      driver: v31Driver,
      modelAdapter: v31Model,
      arm: 'airi-tiered-full',
      maxSteps: 2,
      tuning: { promptMode: 'v3.1' },
    })
    expect(v31CalledSearch).toBe(true)
    expect(v31Res.outcome).toBe('win')
    expect(v31Res.trace[0]?.deliberationMode).toBeUndefined()
    expect('lastNarrativeSearchStep' in (v31Res.timelineMemorySnapshot ?? {})).toBe(false)
    expect('lastNarrativeSearchSceneKey' in (v31Res.timelineMemorySnapshot ?? {})).toBe(false)
    expect('lastNarrativeSearchSurfaceHash' in (v31Res.timelineMemorySnapshot ?? {})).toBe(false)
  })

  it('supports combined tactical_and_evidence mode and enforces I2=0 domain purity with zero game-specific literals', () => {
    const hybridObs: AtomicSurfaceObservation = {
      observationId: 'obs-hybrid',
      surfaceHash: 'hash-hybrid',
      surfaceMode: 'dom',
      viewport: { width: 1280, height: 720 },
      hasCanvas: false,
      hasActiveDialog: true,
      visibleTextBlocks: [{ region: 'dialog', text: 'Select which archived testimony artifact to deploy (Resolve 2/3)?' }],
      elements: [
        { ref: 'e1', role: 'button', tag: 'button', name: 'Deploy Artifact A (Cost 2)', disabled: false, inDialog: true, highlighted: true, bbox: { x: 240, y: 280, width: 240, height: 48 } },
        { ref: 'e2', role: 'button', tag: 'button', name: 'Deploy Artifact B (Cost 1)', disabled: false, inDialog: true, bbox: { x: 240, y: 340, width: 240, height: 48 } },
        { ref: 'e3', role: 'button', tag: 'button', name: 'Reserve Turn', disabled: false, zone: 'action_panel', bbox: { x: 1020, y: 620, width: 160, height: 44 } },
      ],
      capturedAt: '2026-12-13T00:00:00.000Z',
      evidenceRefs: [],
    }
    const speakerTl = appendNarrativeLinesToTimeline(createTimelineMemoryState(), [
      { stepIndex: 1, sceneKey: 'ch1-briefing', speaker: ' Envoy ', text: 'Artifact B carries seal 0942.', source: 'dom' },
    ]).timeline

    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: hybridObs,
      enableThinking: true,
      enableMemory: true,
      stepIndex: 4,
      currentSceneKey: 'ch2-confrontation',
      timelineMemory: speakerTl,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
    })).toBe('tactical_and_evidence')

    // When `enableMemory` is false (`bare-think`), `evidence_cross_check` is suppressed cleanly
    expect(resolveDeliberationMode({
      promptMode: 'v3.2',
      observation: hybridObs,
      enableThinking: true,
      enableMemory: false,
      stepIndex: 4,
      currentSceneKey: 'ch2-confrontation',
      timelineMemory: speakerTl,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
    })).toBe('tactical_multi_candidate')

    const combinedPrompt = buildAtomicGameAgentPrompt({
      profile: GENERIC_PROFILE,
      toolDescriptors: TOOL_DESCRIPTORS_WITH_SEARCH,
      observation: hybridObs,
      memoryDigest: 'empty',
      scratchpad: [],
      enableThinking: true,
      stepIndex: 4,
      deliberationMode: 'tactical_and_evidence',
      tuning: resolveRuntimeTuning({ promptMode: 'v3.2' }),
    })
    expect(combinedPrompt.user).toContain('[Deliberation Guardrail (tactical_and_evidence)]:')
    expect(combinedPrompt.user).toContain('Evidence Cross-Check:')
    expect(combinedPrompt.user).toContain('Tactical Multi-Candidate Check:')

    // `I2 = 0` static domain purity check across M10-1 deliberation modules
    const srcFiles = [
      resolve(import.meta.dirname, '../src/deliberation/tactical-deliberation.ts'),
      resolve(import.meta.dirname, '../src/deliberation/prompt-composer.ts'),
    ]
    const bannedGameNames = /Trials of Innocence|无罪之庭|Hegemony|霸权|隐秘世界|Pokemon|宝可梦|Pikachu|Muv-Luv|Clocktower/i
    for (const file of srcFiles) {
      const text = readFileSync(file, 'utf8')
      expect(bannedGameNames.test(text)).toBe(false)
    }
  })
})
