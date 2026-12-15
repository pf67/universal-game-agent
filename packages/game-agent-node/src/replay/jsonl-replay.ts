import type {
  AtomicExpectedReplayDiff,
  AtomicRawTurnRecord,
  AtomicTrajectoryReplayReport,
  ConsequenceLexicon,
  GameValidationProfile,
  PartialRuntimeTuning,
} from '@proj-airi/game-agent-core'

import { readFile } from 'node:fs/promises'

import { replayRawTurnTrajectory } from '@proj-airi/game-agent-core'

/**
 * Partitions an ordered `AtomicRawTurnRecord[]` stream into contiguous per-`sessionId`
 * episodes while validating monotonic `stepIndex` ordering and rejecting duplicate
 * `(sessionId, stepIndex)` records (`B2-10`).
 */
export function partitionRawTurnsBySession(
  turns: readonly AtomicRawTurnRecord[],
  sourceLabel = 'trajectory',
): AtomicRawTurnRecord[][] {
  if (turns.length === 0)
    return []

  const partitions: AtomicRawTurnRecord[][] = []
  const seenSessions = new Set<string>()
  let currentSessionId: string | undefined
  let currentGroup: AtomicRawTurnRecord[] = []
  let prevStepIndex = -1

  for (let i = 0; i < turns.length; i++) {
    const turn = turns[i]!
    if (!turn || typeof turn.sessionId !== 'string' || !turn.sessionId.trim()) {
      throw new Error(`Invalid raw-turn record at ${sourceLabel}#${i + 1}: missing non-empty sessionId.`)
    }
    if (typeof turn.stepIndex !== 'number' || !Number.isInteger(turn.stepIndex) || turn.stepIndex < 1) {
      throw new Error(`Invalid raw-turn record at ${sourceLabel}#${i + 1}: stepIndex must be a positive integer.`)
    }

    if (turn.sessionId !== currentSessionId) {
      if (seenSessions.has(turn.sessionId)) {
        throw new Error(
          `Interleaved non-contiguous sessionId "${turn.sessionId}" at ${sourceLabel}#${i + 1}; group turns per session.`,
        )
      }
      if (currentGroup.length > 0)
        partitions.push(currentGroup)
      seenSessions.add(turn.sessionId)
      currentSessionId = turn.sessionId
      currentGroup = [turn]
      prevStepIndex = turn.stepIndex
    }
    else {
      if (turn.stepIndex <= prevStepIndex) {
        throw new Error(
          `Non-monotonic or duplicate stepIndex ${turn.stepIndex} (after ${prevStepIndex}) in session "${turn.sessionId}" at ${sourceLabel}#${i + 1}.`,
        )
      }
      currentGroup.push(turn)
      prevStepIndex = turn.stepIndex
    }
  }

  if (currentGroup.length > 0)
    partitions.push(currentGroup)

  return partitions
}

/**
 * Reads an `sft_raw_turns.jsonl` file from disk into validated `AtomicRawTurnRecord` entries.
 */
export async function loadRawTurnsFromJsonlFile(jsonlPath: string): Promise<AtomicRawTurnRecord[]> {
  const content = await readFile(jsonlPath, 'utf8')
  const lines = content
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(Boolean)

  const parsed = lines.map((line, index) => {
    const record = JSON.parse(line) as AtomicRawTurnRecord
    if (record.schemaVersion !== 'atomic_raw_turn.v1') {
      throw new Error(
        `Unsupported raw-turn schemaVersion at ${jsonlPath}:${index + 1}: ${String(record.schemaVersion)}`,
      )
    }
    if (!record.observationBefore || !record.observationAfter || !record.chosenPayload) {
      throw new Error(
        `Malformed raw-turn record at ${jsonlPath}:${index + 1}: missing observationBefore, observationAfter, or chosenPayload.`,
      )
    }
    return record
  })

  partitionRawTurnsBySession(parsed, jsonlPath)
  return parsed
}

/**
 * Executes offline deterministic replay against a recorded `sft_raw_turns.jsonl` trajectory.
 * When a file contains multiple concatenated sessions, replays each session independently and
 * aggregates parity results unless `options.sessionId` selects a specific session (`B2-10`).
 */
export async function replayRawTurnsJsonlFile(
  jsonlPath: string,
  options: {
    fixtureId?: string
    sessionId?: string
    profile?: GameValidationProfile
    tuning?: PartialRuntimeTuning
    consequenceLexicon?: ConsequenceLexicon
    enableModelGoalCompletion?: boolean
    checkTierParity?: boolean
    comparePrompts?: boolean
    expectedDiffs?: readonly AtomicExpectedReplayDiff[]
  } = {},
): Promise<AtomicTrajectoryReplayReport> {
  const turns = await loadRawTurnsFromJsonlFile(jsonlPath)
  const partitions = partitionRawTurnsBySession(turns, jsonlPath)
  const selected = options.sessionId
    ? partitions.filter(group => group[0]?.sessionId === options.sessionId)
    : partitions

  if (selected.length === 0) {
    throw new Error(`No raw turns matched sessionId "${options.sessionId ?? '(any)'}" in ${jsonlPath}.`)
  }
  if (selected.length === 1) {
    return replayRawTurnTrajectory(selected[0]!, options)
  }

  const reports: AtomicTrajectoryReplayReport[] = []
  for (const group of selected) {
    reports.push(await replayRawTurnTrajectory(group, options))
  }

  const firstRep = reports[0]!
  return {
    ...firstRep,
    recordedSteps: reports.reduce((acc, r) => acc + r.recordedSteps, 0),
    replayedSteps: reports.reduce((acc, r) => acc + r.replayedSteps, 0),
    parityPassed: reports.every(r => r.parityPassed),
    mismatches: reports.flatMap(r => r.mismatches),
    matchedExpectedDiffs: reports.flatMap(r => r.matchedExpectedDiffs),
    unusedExpectedDiffs: firstRep.unusedExpectedDiffs,
    postDivergenceDiffs: reports.flatMap(r => r.postDivergenceDiffs),
  }
}
