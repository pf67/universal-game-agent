import type {
  AgentModelAdapter,
  AtomicRawLlmAttempt,
  AtomicRawTurnRecord,
  ConsequenceLexicon,
  GameValidationProfile,
  PartialRuntimeTuning,
  PromptRenderMode,
} from '@proj-airi/game-agent-core'

import {
  computeTuningHash,
  createReplaySurfaceDriver,
  inferProfileFromRawTurns,
  resolveRuntimeTuning,
  runAtomicGameAgentSession,
} from '@proj-airi/game-agent-core'

import { loadRawTurnsFromJsonlFile, partitionRawTurnsBySession } from '../replay/jsonl-replay'

export interface RenderedAttemptPromptRecord {
  schemaVersion: 'atomic_rendered_prompt.v1'
  promptFormatVersion: PromptRenderMode
  tuningHash: string
  sessionId: string
  gameId: string
  armId: AtomicRawTurnRecord['armId']
  stepIndex: number
  attemptIndex: number
  phase: AtomicRawLlmAttempt['phase']
  enableThinking: boolean
  dualFrameAttached: boolean
  imagePaths: string[]
  beforeScreenshotPath?: string
  afterScreenshotPath?: string
  systemPrompt: string
  userPrompt: string
  rawOutput: string
  chosenGoalStatus: AtomicRawTurnRecord['chosenGoalStatus']
  replayDiverged?: boolean
  divergenceReason?: string
}

function synthesizeAttemptFromChosenPayload(turn: AtomicRawTurnRecord): AtomicRawLlmAttempt {
  const decisionObj = turn.chosenPayload.kind === 'run_macro'
    ? {
        mode: 'run_macro',
        macroId: turn.chosenPayload.macroId,
        goalStatus: turn.chosenGoalStatus === 'need_long_horizon' ? 'in_progress' : turn.chosenGoalStatus,
        rationale: turn.chosenRationale,
        memoryNotes: turn.memoryNotesWritten ?? [],
      }
    : {
        mode: 'act',
        action: turn.chosenPayload.action,
        goalStatus: turn.chosenGoalStatus === 'need_long_horizon' ? 'in_progress' : turn.chosenGoalStatus,
        rationale: turn.chosenRationale,
        memoryNotes: turn.memoryNotesWritten ?? [],
      }
  const jsonText = JSON.stringify(decisionObj)
  const rawOutput = turn.enableThinking && turn.chosenThought.trim().length > 0
    ? `<think>\n${turn.chosenThought.trim()}\n</think>\n${jsonText}`
    : jsonText

  return {
    attemptIndex: 1,
    phase: turn.chosenPayload.kind === 'run_macro' ? 'accepted_macro' : 'accepted_act',
    enableThinking: turn.enableThinking,
    systemPrompt: '',
    userPrompt: '',
    rawOutput,
    parsedMode: turn.chosenPayload.kind === 'run_macro' ? 'run_macro' : 'act',
    parsedDecision: decisionObj,
  }
}

function normalizeTurnsForReplayRender(rawTurns: readonly AtomicRawTurnRecord[]): {
  turns: AtomicRawTurnRecord[]
  synthesizedStepPositions: Set<number>
} {
  const synthesizedStepPositions = new Set<number>()
  const turns = rawTurns.map((turn, idx) => {
    const clone = structuredClone(turn)
    const nextTurnSameSession = rawTurns[idx + 1]?.sessionId === clone.sessionId
      ? rawTurns[idx + 1]
      : undefined
    const beforePath = clone.beforeScreenshotPath ?? clone.observationBefore.screenshotPath
    const afterPath = clone.afterScreenshotPath
      ?? clone.observationAfter.screenshotPath
      ?? nextTurnSameSession?.beforeScreenshotPath
      ?? nextTurnSameSession?.observationBefore.screenshotPath
      ?? (beforePath ? `${beforePath}.after` : `render-step-${clone.stepIndex}-after.png`)
    clone.beforeScreenshotPath = beforePath
    clone.afterScreenshotPath = afterPath
    if (beforePath && !clone.observationBefore.screenshotPath)
      clone.observationBefore.screenshotPath = beforePath
    if (afterPath && !clone.observationAfter.screenshotPath)
      clone.observationAfter.screenshotPath = afterPath
    if (clone.llmAttempts.length === 0) {
      clone.llmAttempts = [synthesizeAttemptFromChosenPayload(clone)]
      synthesizedStepPositions.add(idx)
    }
    return clone
  })
  return { turns, synthesizedStepPositions }
}

function createRenderReplayModelAdapter(
  sessionTurns: readonly AtomicRawTurnRecord[],
  onFallbackExhausted: (replayStepOneBased: number) => void,
): AgentModelAdapter {
  // Index strictly by 1-based replay position within this single `sessionId` slice (`B2-10`)
  const attemptsByReplayStep = new Map<number, string[]>()
  sessionTurns.forEach((turn, idx) => {
    attemptsByReplayStep.set(
      idx + 1,
      turn.llmAttempts.map(attempt => attempt.rawOutput),
    )
  })
  const cursorByReplayStep = new Map<number, number>()

  return {
    invoke: async (invocation) => {
      const meta = (invocation.metadata ?? {}) as {
        stepIndex?: number
        diagnosis?: {
          diagnosisId: string
          status: string
          hypotheses: Array<{ hypothesisId: string }>
        }
      }
      const stepIndex = Number(meta.stepIndex ?? 1)
      const queue = attemptsByReplayStep.get(stepIndex) ?? []
      const idx = cursorByReplayStep.get(stepIndex) ?? 0
      cursorByReplayStep.set(stepIndex, idx + 1)

      if (idx < queue.length) {
        return {
          requestId: invocation.requestId,
          adapterId: 'render-replay-model',
          latencyMs: 0,
          output: queue[idx]!,
        }
      }

      onFallbackExhausted(stepIndex)
      const diag = meta.diagnosis && (meta.diagnosis.status === 'open' || meta.diagnosis.status === 'checking')
        ? meta.diagnosis
        : undefined
      const fallback = {
        mode: 'act',
        action: { op: 'wait', ms: 800 },
        goalStatus: 'in_progress',
        rationale: 'Render advancement fallback after rejected historical attempt.',
        memoryNotes: [],
        ...(diag
          ? {
              decisionAudit: {
                diagnosisId: diag.diagnosisId,
                acknowledgedHypothesisId: diag.hypotheses[0]?.hypothesisId ?? 'hyp-1',
                changedApproach: true,
                correctionSummary: 'Advance render cursor cleanly past historical rejected attempt.',
                verificationPlan: ['Observe next recorded frame'],
              },
            }
          : {}),
      }
      return {
        requestId: invocation.requestId,
        adapterId: 'render-replay-model',
        latencyMs: 0,
        output: JSON.stringify(fallback),
      }
    },
  }
}

function isConfirmedRestoreToolAttempt(attempt: AtomicRawLlmAttempt): boolean {
  return attempt.phase === 'tool_call'
    && attempt.toolCapability === 'session.restore'
    && Boolean(attempt.toolOutputSummary?.startsWith('confirmed:'))
}

function extractZoomPathsBeforeAttempt(
  attempts: readonly AtomicRawLlmAttempt[],
  attemptArrayIndex: number,
): string[] {
  const zoomPaths: string[] = []
  for (let i = 0; i < attemptArrayIndex; i++) {
    const prev = attempts[i]!
    // `R2-22`: A confirmed `session.restore` clears `turnZoomImages` in the real runtime (`stages.ts`)
    // so post-restore prompts never attach zoom crops from the abandoned worldline!
    if (isConfirmedRestoreToolAttempt(prev)) {
      zoomPaths.length = 0
      continue
    }
    if (prev.phase !== 'tool_call' || prev.toolCapability !== 'ui.screenshot' || !prev.toolOutputSummary)
      continue
    const jsonIdx = prev.toolOutputSummary.indexOf('{')
    if (jsonIdx < 0)
      continue
    try {
      const parsed = JSON.parse(prev.toolOutputSummary.slice(jsonIdx)) as {
        path?: string
        region?: unknown
      }
      if (Array.isArray(parsed.region) && parsed.region.length === 4 && typeof parsed.path === 'string' && parsed.path)
        zoomPaths.push(parsed.path)
    }
    catch {
      // Ignore malformed historical tool output summaries.
    }
  }
  return zoomPaths
}

function extractToolStatusSignature(attempts: readonly AtomicRawLlmAttempt[]): string {
  return attempts
    .filter(a => a.phase === 'tool_call' || a.phase === 'tool_blocked')
    .map((a) => {
      let statusPrefix = 'ok'
      if (a.phase === 'tool_blocked') {
        statusPrefix = 'blocked'
      }
      else if (a.toolOutputSummary) {
        const trimmed = a.toolOutputSummary.trim()
        if (trimmed.startsWith('{')) {
          try {
            const parsed = JSON.parse(trimmed) as { status?: string }
            if (typeof parsed.status === 'string' && parsed.status.trim())
              statusPrefix = parsed.status.trim()
          }
          catch {
            statusPrefix = 'json'
          }
        }
        else {
          statusPrefix = trimmed.split(':')[0]?.trim() || 'ok'
        }
      }
      return `${a.toolCapability ?? 'unknown'}:${statusPrefix}`
    })
    .join('|')
}

function sameRecordedToolOutcomes(
  origTurn: AtomicRawTurnRecord | undefined,
  renderedTurn: AtomicRawTurnRecord,
): boolean {
  if (!origTurn)
    return true
  return extractToolStatusSignature(origTurn.llmAttempts) === extractToolStatusSignature(renderedTurn.llmAttempts)
}

function sameExecutedPayload(
  origTurn: AtomicRawTurnRecord | undefined,
  renderedTurn: AtomicRawTurnRecord,
): boolean {
  if (!origTurn)
    return true
  if (origTurn.chosenPayload.kind !== renderedTurn.chosenPayload.kind)
    return false
  if (origTurn.chosenPayload.kind === 'run_macro' && renderedTurn.chosenPayload.kind === 'run_macro')
    return origTurn.chosenPayload.macroId === renderedTurn.chosenPayload.macroId
  if (origTurn.chosenPayload.kind === 'act' && renderedTurn.chosenPayload.kind === 'act')
    return JSON.stringify(origTurn.chosenPayload.action) === JSON.stringify(renderedTurn.chosenPayload.action)
  return false
}

function sameWorldline(
  origTurn: AtomicRawTurnRecord | undefined,
  renderedTurn: AtomicRawTurnRecord,
): boolean {
  if (!origTurn)
    return true
  if (Boolean(origTurn.assistedByRestore) !== Boolean(renderedTurn.assistedByRestore))
    return false
  if (
    origTurn.metaReflection?.timelineEpoch !== undefined
    && renderedTurn.metaReflection?.timelineEpoch !== undefined
    && origTurn.metaReflection.timelineEpoch !== renderedTurn.metaReflection.timelineEpoch
  ) {
    return false
  }
  return true
}

function resolveEffectiveRendererTuning(
  firstTurn: AtomicRawTurnRecord | undefined,
  explicitTuning?: PartialRuntimeTuning,
): PartialRuntimeTuning {
  const inferredMode: PromptRenderMode = explicitTuning?.promptMode
    ?? (firstTurn?.goalMode === 'autonomous'
      ? (firstTurn.promptFormatVersion && (firstTurn.promptFormatVersion === 'v3.1' || firstTurn.promptFormatVersion === 'v3.2')
          ? firstTurn.promptFormatVersion
          : 'v3.2')
      : (firstTurn?.promptFormatVersion && firstTurn.promptFormatVersion !== 'v1-sft-compat'
          ? firstTurn.promptFormatVersion
          : 'v2.2'))

  return {
    ...explicitTuning,
    promptMode: inferredMode,
    perception: {
      pixelTier2DualFrame: true,
      ...explicitTuning?.perception,
    },
  }
}

/**
 * Re-renders a recorded `AtomicRawTurnRecord[]` trajectory through `@proj-airi/game-agent-core`'s
 * production 6-stage kernel (`buildAtomicGameAgentPrompt` inside `decideStage`), partitioning
 * multi-session JSONL trajectories by `sessionId`, restoring recorded `promptFormatVersion` /
 * `goalMode` / `runPolicy` when not explicitly overridden, and flagging synthetic/diverged turns
 * with `replayDiverged: true` (`B2-09..12`).
 */
export async function renderRawTurnTrajectoryPrompts(
  rawTurns: readonly AtomicRawTurnRecord[],
  options: {
    profile?: GameValidationProfile
    tuning?: PartialRuntimeTuning
    consequenceLexicon?: ConsequenceLexicon
  } = {},
): Promise<{
  promptFormatVersion: PromptRenderMode
  tuningHash: string
  renderedRawTurns: AtomicRawTurnRecord[]
  renderedPrompts: RenderedAttemptPromptRecord[]
}> {
  const effectiveDefaultTuning = resolveEffectiveRendererTuning(rawTurns[0], options.tuning)
  const defaultResolved = resolveRuntimeTuning(effectiveDefaultTuning)
  const defaultTuningHash = computeTuningHash(defaultResolved)

  if (rawTurns.length === 0) {
    return {
      promptFormatVersion: defaultResolved.promptMode,
      tuningHash: defaultTuningHash,
      renderedRawTurns: [],
      renderedPrompts: [],
    }
  }

  const sessionPartitions = partitionRawTurnsBySession(rawTurns)
  const allRenderedRawTurns: AtomicRawTurnRecord[] = []
  const allRenderedPrompts: RenderedAttemptPromptRecord[] = []

  for (const partition of sessionPartitions) {
    const { turns: normalizedTurns, synthesizedStepPositions } = normalizeTurnsForReplayRender(partition)
    const first = normalizedTurns[0]!
    const sessionTuningInput = resolveEffectiveRendererTuning(first, options.tuning)
    const resolvedSessionTuning = resolveRuntimeTuning(sessionTuningInput)
    const sessionTuningHash = computeTuningHash(resolvedSessionTuning)
    const profile = options.profile ?? inferProfileFromRawTurns(normalizedTurns)
    const { driver, recordedEvaluator } = createReplaySurfaceDriver(normalizedTurns)
    const fallbackExhaustedPositions = new Set<number>()
    const modelAdapter = createRenderReplayModelAdapter(normalizedTurns, (posOneBased) => {
      fallbackExhaustedPositions.add(posOneBased - 1)
    })

    const sessionRenderedTurns: AtomicRawTurnRecord[] = []
    await runAtomicGameAgentSession({
      profile,
      driver,
      modelAdapter,
      modelIdentity: first.modelIdentity,
      arm: first.armId,
      maxSteps: normalizedTurns.length,
      sessionId: first.sessionId,
      tuning: sessionTuningInput,
      ...(first.goalMode ? { goalMode: first.goalMode } : {}),
      ...(first.runPolicy ? { runPolicy: first.runPolicy } : {}),
      consequenceLexicon: options.consequenceLexicon,
      enableModelGoalCompletion: false,
      customEvaluator: (obs) => {
        const ev = recordedEvaluator(obs)
        return {
          ...ev,
          isTerminal: false,
          terminalOutcome: undefined,
        }
      },
      dumpTrainingTrace: true,
      onRawTurn: (turn) => {
        const posIdx = turn.stepIndex - 1
        const orig = partition[posIdx]
        sessionRenderedTurns.push({
          ...turn,
          stepIndex: orig?.stepIndex ?? turn.stepIndex,
          beforeScreenshotPath: orig?.beforeScreenshotPath ?? orig?.observationBefore.screenshotPath ?? turn.beforeScreenshotPath,
          preRestoreBeforeScreenshotPath: orig?.preRestoreBeforeScreenshotPath,
          afterScreenshotPath: orig?.afterScreenshotPath ?? orig?.observationAfter.screenshotPath ?? turn.afterScreenshotPath,
        })
      },
    })

    allRenderedRawTurns.push(...sessionRenderedTurns)

    let previousStepBeforePath: string | undefined
    for (let i = 0; i < sessionRenderedTurns.length; i++) {
      const renderedTurn = sessionRenderedTurns[i]!
      const origTurn = partition[i]
      const origHadBeforeShot = Boolean(origTurn?.beforeScreenshotPath ?? origTurn?.observationBefore.screenshotPath)
      const currBeforePath = origHadBeforeShot
        ? (renderedTurn.beforeScreenshotPath ?? renderedTurn.observationBefore.screenshotPath)
        : undefined
      const currAfterPath = renderedTurn.afterScreenshotPath ?? renderedTurn.observationAfter.screenshotPath

      const wasSynthesized = synthesizedStepPositions.has(i)
      const wasQueueExhausted = fallbackExhaustedPositions.has(i)
      const toolOutcomesMatch = sameRecordedToolOutcomes(origTurn, renderedTurn)
      const executedPayloadMatch = sameExecutedPayload(origTurn, renderedTurn)
      const worldlineMatch = sameWorldline(origTurn, renderedTurn)
      const recordedAttemptCount = origTurn ? Math.max(1, origTurn.llmAttempts.length) : renderedTurn.llmAttempts.length
      const candidateAttempts = (
        wasSynthesized
        || wasQueueExhausted
        || !toolOutcomesMatch
        || !executedPayloadMatch
        || !worldlineMatch
      )
        ? renderedTurn.llmAttempts
        : renderedTurn.llmAttempts.slice(0, recordedAttemptCount)

      // `V2-08`: Track mid-step `session.restore` boundaries so attempts BEFORE andINCLUDING the restore call
      // attach the pre-restore screenshot (`prev.afterScreenshotPath`), while attempts AFTER restore attach
      // `currBeforePath` (the restored worldline). Flag multi-restore turns or unrecoverable pre-restore shots!
      const restoreAttemptIndices: number[] = []
      for (let idx = 0; idx < candidateAttempts.length; idx++) {
        if (isConfirmedRestoreToolAttempt(candidateAttempts[idx]!))
          restoreAttemptIndices.push(idx)
      }
      const hasMultipleRestoresInTurn = restoreAttemptIndices.length > 1
      const restoreAt = restoreAttemptIndices.length === 1 ? restoreAttemptIndices[0]! : -1
      const prevPartitionTurn = i > 0 ? partition[i - 1] : undefined
      const explicitPreRestorePath = origTurn?.preRestoreBeforeScreenshotPath
      const fallbackPrevAfterPath = prevPartitionTurn?.afterScreenshotPath ?? prevPartitionTurn?.observationAfter.screenshotPath
      const preRestorePath = explicitPreRestorePath ?? (origHadBeforeShot ? fallbackPrevAfterPath : undefined)
      const missingPreRestoreBeforeShot = restoreAt >= 0 && !explicitPreRestorePath && !fallbackPrevAfterPath
      const unverifiedPreRestoreBeforeShot = restoreAt >= 0 && !explicitPreRestorePath && Boolean(fallbackPrevAfterPath)

      const replayDiverged = wasSynthesized
        || wasQueueExhausted
        || !toolOutcomesMatch
        || !executedPayloadMatch
        || !worldlineMatch
        || hasMultipleRestoresInTurn
        || missingPreRestoreBeforeShot
        || unverifiedPreRestoreBeforeShot
      const divergenceReason = wasSynthesized
        ? 'synthesized_from_empty_llm_attempts'
        : (wasQueueExhausted
            ? 'replay_attempt_queue_exhausted_fallback'
            : (!toolOutcomesMatch
                ? 'tool_outcome_mismatch'
                : (!executedPayloadMatch
                    ? 'executed_payload_mismatch'
                    : (!worldlineMatch
                        ? 'worldline_mismatch'
                        : (hasMultipleRestoresInTurn
                            ? 'multiple_restores_in_single_turn'
                            : (missingPreRestoreBeforeShot
                                ? 'missing_pre_restore_before_screenshot'
                                : (unverifiedPreRestoreBeforeShot ? 'unverified_pre_restore_before_screenshot' : undefined)))))))

      const attemptsToExport = replayDiverged
        ? renderedTurn.llmAttempts
        : candidateAttempts

      let restoredBeforeAttemptInTurn = false
      for (let k = 0; k < attemptsToExport.length; k++) {
        const attempt = attemptsToExport[k]!
        if (k > 0 && isConfirmedRestoreToolAttempt(attemptsToExport[k - 1]!)) {
          restoredBeforeAttemptInTurn = true
          previousStepBeforePath = undefined
        }
        const attemptBeforePath = (restoreAt >= 0 && k <= restoreAt)
          ? preRestorePath
          : currBeforePath
        const dualFrameAttached = !restoredBeforeAttemptInTurn && attempt.userPrompt.includes('dualFrame=prev_then_curr')
        const zoomPaths = extractZoomPathsBeforeAttempt(renderedTurn.llmAttempts, k)
        const imagePaths: string[] = []
        if (dualFrameAttached && previousStepBeforePath)
          imagePaths.push(previousStepBeforePath)
        if (attemptBeforePath)
          imagePaths.push(attemptBeforePath)
        imagePaths.push(...zoomPaths)

        allRenderedPrompts.push({
          schemaVersion: 'atomic_rendered_prompt.v1',
          promptFormatVersion: resolvedSessionTuning.promptMode,
          tuningHash: sessionTuningHash,
          sessionId: renderedTurn.sessionId,
          gameId: renderedTurn.gameId,
          armId: renderedTurn.armId,
          stepIndex: origTurn?.stepIndex ?? renderedTurn.stepIndex,
          attemptIndex: attempt.attemptIndex,
          phase: attempt.phase,
          enableThinking: attempt.enableThinking,
          dualFrameAttached,
          imagePaths,
          beforeScreenshotPath: attemptBeforePath,
          afterScreenshotPath: currAfterPath,
          systemPrompt: attempt.systemPrompt,
          userPrompt: attempt.userPrompt,
          rawOutput: attempt.rawOutput,
          chosenGoalStatus: origTurn?.chosenGoalStatus ?? renderedTurn.chosenGoalStatus,
          ...(replayDiverged ? { replayDiverged: true, divergenceReason } : {}),
        })
      }

      // `B2-12`: Clear `previousStepBeforePath` whenever a step lacks a genuine before-frame screenshot
      // so non-adjacent steps (`t-2` and `t`) are never spliced together as a dual-frame pair!
      previousStepBeforePath = currBeforePath
    }
  }

  return {
    promptFormatVersion: defaultResolved.promptMode,
    tuningHash: defaultTuningHash,
    renderedRawTurns: allRenderedRawTurns,
    renderedPrompts: allRenderedPrompts,
  }
}

export async function renderRawTurnsJsonlFilePrompts(
  jsonlPath: string,
  options: {
    profile?: GameValidationProfile
    tuning?: PartialRuntimeTuning
    consequenceLexicon?: ConsequenceLexicon
  } = {},
) {
  const turns = await loadRawTurnsFromJsonlFile(jsonlPath)
  return renderRawTurnTrajectoryPrompts(turns, options)
}
