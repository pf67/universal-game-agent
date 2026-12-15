import type { ConsequenceLexicon } from '../contracts/consequence-policy'
import type {
  AtomicActionExecutionResult,
  AtomicMacroStep,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiElement,
  AtomicVisibleTextLine,
  GameValidationProfile,
  OfflineEvaluatedState,
} from '../contracts/surface'
import type {
  AtomicAgentSessionResult,
  AtomicDecisionPayload,
  AtomicRawObservationSnapshot,
  AtomicRawTurnRecord,
  CompletionCriticAdapter,
  CompletionVerificationRecord,
} from '../contracts/trace'
import type { PartialRuntimeTuning } from '../contracts/tuning'
import type { AgentModelAdapter } from '../registry/model-registry'

import { resolveRuntimeTuning } from '../contracts/tuning'
import { runAtomicGameAgentSession } from './session'

export type AtomicReplayMismatchField
  = | 'executedTier'
    | 'actionOp'
    | 'actionSummary'
    | 'dispatched'
    | 'chosenPayload'
    | 'systemPrompt'
    | 'userPrompt'
    | 'llmAttemptCount'

export interface AtomicReplayStepMismatch {
  stepIndex: number
  field: AtomicReplayMismatchField
  attemptIndex?: number
  expected: unknown
  actual: unknown
  firstDiffLine?: string
}

export interface AtomicExpectedReplayDiff {
  fixtureId?: string
  stepIndex: number
  endStepIndex?: number
  field: AtomicReplayMismatchField
  expected?: unknown
  actual?: unknown
  reason: string
  /**
   * When `true`, this intentional action/tier/diagnosis change alters downstream
   * trajectory history, so any differences on `step > stepIndex` are classified
   * into `postDivergenceDiffs` rather than pre-divergence parity failures.
   */
  causesDivergence?: boolean
}

export interface AtomicTrajectoryReplayReport {
  fixtureId?: string
  sessionId: string
  gameId: string
  recordedSteps: number
  replayedSteps: number
  parityPassed: boolean
  divergedAtStep?: number
  mismatches: AtomicReplayStepMismatch[]
  matchedExpectedDiffs: AtomicReplayStepMismatch[]
  approvedDiffStepCount: number
  unusedExpectedDiffs: AtomicExpectedReplayDiff[]
  postDivergenceDiffs: AtomicReplayStepMismatch[]
  postDivergenceStepCount: number
  postDivergenceDiffStepCount: number
  sessionResult: AtomicAgentSessionResult
}

function hydrateSnapshotForReplay(
  snapshot: AtomicRawObservationSnapshot,
): AtomicSurfaceObservation {
  const { elementsNormalizedCenters: _centers, ...rest } = snapshot
  const needsEmbeddedFrame = rest.surfaceMode === 'pixel'
    || Boolean(rest.screenshotPath && rest.hasCanvas)
  return {
    ...structuredClone(rest),
    ...(needsEmbeddedFrame ? { screenshotBase64: `replay-b64-${rest.surfaceHash}` } : {}),
  }
}

function extractFirstLineText(text: string, prefix: string): string | undefined {
  for (const rawLine of text.split(/\r?\n/)) {
    if (rawLine.startsWith(prefix)) {
      const rest = rawLine.slice(prefix.length).trim()
      if (rest)
        return rest
    }
  }
  return undefined
}

function extractBracketListAfterPrefix(text: string, prefix: string): string[] | undefined {
  for (const rawLine of text.split(/\r?\n/)) {
    if (!rawLine.startsWith(prefix))
      continue
    const openIdx = rawLine.indexOf('[')
    const closeIdx = rawLine.lastIndexOf(']')
    if (openIdx >= 0 && closeIdx > openIdx) {
      const rawList = rawLine.slice(openIdx + 1, closeIdx).trim()
      if (!rawList || rawList === 'none')
        return []
      return rawList.split(',').map(item => item.trim()).filter(Boolean)
    }
  }
  return undefined
}

/**
 * Reconstructs a `GameValidationProfile` from recorded raw-turn records when
 * an explicit suite profile is not supplied.
 */
export function inferProfileFromRawTurns(rawTurns: readonly AtomicRawTurnRecord[]): GameValidationProfile {
  const first = rawTurns[0]
  if (!first) {
    throw new Error('Cannot infer GameValidationProfile from empty rawTurns trajectory.')
  }

  let goal = first.effectiveGoal?.trim() || `Complete ${first.gameId} trajectory.`
  let forbiddenTextPatterns: string[] = []

  for (const turn of rawTurns) {
    if (turn.effectiveGoal?.trim())
      goal = turn.effectiveGoal.trim()
    const sys = turn.llmAttempts[0]?.systemPrompt
    if (!sys)
      continue
    const extractedGoal = extractFirstLineText(sys, 'Goal:')
    if (extractedGoal)
      goal = extractedGoal
    const extractedForbidden = extractBracketListAfterPrefix(sys, 'Strict Safety Forbidden Patterns')
    if (extractedForbidden !== undefined)
      forbiddenTextPatterns = extractedForbidden
    break
  }

  return {
    profileId: `replay-${first.gameId}`,
    gameId: first.gameId,
    displayName: `Offline Replay (${first.gameId})`,
    entryUrl: first.observationBefore.url ?? `replay://${first.gameId}`,
    goal,
    ...(first.goalMode === 'autonomous' ? { goalMode: 'autonomous', intent: goal } : {}),
    viewport: first.observationBefore.viewport,
    safetyPolicy: {
      forbiddenTextPatterns,
    },
    ...(first.successCriteria ? { successCriteria: structuredClone(first.successCriteria) } : {}),
  }
}

function extractRegisteredMacrosFromRawTurns(
  rawTurns: readonly AtomicRawTurnRecord[],
): Map<string, readonly AtomicMacroStep[]> {
  const macroStepsById = new Map<string, readonly AtomicMacroStep[]>()
  let autoMacroCounter = 0

  for (const turn of rawTurns) {
    for (const attempt of turn.llmAttempts) {
      if (attempt.toolCapability !== 'memory.register_macro')
        continue
      const input = (attempt.toolInput && typeof attempt.toolInput === 'object' ? attempt.toolInput : {}) as {
        macroId?: string
        name?: string
        steps?: readonly AtomicMacroStep[]
      }
      if (!Array.isArray(input.steps) || input.steps.length === 0)
        continue
      autoMacroCounter += 1
      let resolvedMacroId = typeof input.macroId === 'string' && input.macroId.trim()
        ? input.macroId.trim()
        : undefined
      if (!resolvedMacroId && attempt.toolOutputSummary) {
        const jsonIdx = attempt.toolOutputSummary.indexOf('{')
        if (jsonIdx >= 0) {
          try {
            const parsed = JSON.parse(attempt.toolOutputSummary.slice(jsonIdx)) as { macroId?: string }
            if (typeof parsed.macroId === 'string' && parsed.macroId.trim())
              resolvedMacroId = parsed.macroId.trim()
          }
          catch {
            // Fall back to deterministic counter id when summary was truncated.
          }
        }
      }
      const key = resolvedMacroId ?? `macro-${autoMacroCounter}`
      macroStepsById.set(key, input.steps)
      if (typeof input.name === 'string' && input.name.trim())
        macroStepsById.set(input.name.trim(), input.steps)
    }
  }

  return macroStepsById
}

function ensureElementForMacroStep(
  elements: AtomicUiElement[],
  step: AtomicMacroStep,
  subIndex: number,
) {
  if (step.op === 'press_key' || step.op === 'wait')
    return
  if (step.op === 'click' && step.x !== undefined && step.y !== undefined && !step.nameIncludes)
    return

  const needle = step.nameIncludes?.trim().toLowerCase()
  const alreadyPresent = elements.some((el) => {
    if (el.disabled)
      return false
    if (step.role && el.role.toLowerCase() !== step.role.toLowerCase())
      return false
    if (!needle)
      return true
    const hay = `${el.name} ${el.description ?? ''}`.toLowerCase()
    return hay.includes(needle)
  })
  if (alreadyPresent)
    return

  elements.push({
    ref: `e_replay_macro_${subIndex}`,
    role: step.role ?? 'button',
    tag: 'button',
    name: step.nameIncludes ?? `macro-target-${subIndex}`,
    disabled: false,
    bbox: { x: 100, y: 200, width: 100, height: 32 },
  })
}

/**
 * Builds an offline `AtomicSurfaceDriver` that deterministically serves recorded
 * `observationBefore` and `observationAfter` snapshots without browser/emulator I/O.
 * Multi-step macros execute through standard `executeAction` step-by-step so all
 * macro safety, consequence, and stop conditions run on the real production path.
 */
export function createReplaySurfaceDriver(rawTurns: readonly AtomicRawTurnRecord[]): {
  driver: AtomicSurfaceDriver
  getCursor: () => number
  recordedEvaluator: (obs: AtomicSurfaceObservation) => OfflineEvaluatedState
} {
  let stepCursor = 0
  let phase: 'before' | 'after' = 'before'
  let macroSubStepCursor = 0
  let beforeReadsOnStep = 0
  let pendingReadOnlyMutatedHash: string | undefined
  let restoredOnCurrentStep = false
  let activeRestoredObservation: AtomicSurfaceObservation | undefined
  let replayCheckpointSeq = 0

  const shotCursorByStep = new Map<number, number>()
  const ocrCursorByStep = new Map<number, number>()
  const checkpointCursorByStep = new Map<number, number>()
  const restoreCursorByStep = new Map<number, number>()
  const replayCheckpointObsBySlot = new Map<string, AtomicSurfaceObservation>()
  const macroStepsById = extractRegisteredMacrosFromRawTurns(rawTurns)

  const evalByObsId = new Map<string, OfflineEvaluatedState>()
  let hasAvailableOcr = false
  let hasCheckpointCapability = false
  for (const turn of rawTurns) {
    evalByObsId.set(turn.observationBefore.observationId, turn.evalBefore)
    evalByObsId.set(turn.observationAfter.observationId, turn.evalAfter)
    if (turn.runPolicy && turn.runPolicy.checkpoint !== 'forbidden')
      hasCheckpointCapability = true
    for (const attempt of turn.llmAttempts) {
      if (
        attempt.toolCapability === 'ui.ocr'
        && attempt.toolOutputSummary
        && !attempt.toolOutputSummary.includes('"available":false')
      ) {
        hasAvailableOcr = true
      }
      if (attempt.toolCapability === 'session.checkpoint' || attempt.toolCapability === 'session.restore')
        hasCheckpointCapability = true
    }
  }

  const readVisibleTextImpl: AtomicSurfaceDriver['readVisibleText'] = async () => {
    const clampedIdx = Math.min(stepCursor, rawTurns.length - 1)
    const turn = rawTurns[clampedIdx]
    const ocrAttempts = turn?.llmAttempts.filter(a => a.toolCapability === 'ui.ocr' && a.toolOutputSummary) ?? []
    const ocrIdx = ocrCursorByStep.get(clampedIdx) ?? 0
    ocrCursorByStep.set(clampedIdx, ocrIdx + 1)
    const summary = ocrAttempts[ocrIdx]?.toolOutputSummary ?? ''
    const jsonIdx = summary.indexOf('{')
    if (jsonIdx >= 0) {
      try {
        const parsed = JSON.parse(summary.slice(jsonIdx)) as {
          lines?: AtomicVisibleTextLine[]
          rawText?: string
        }
        const rawText = typeof parsed.rawText === 'string' ? parsed.rawText : ''
        const lines = Array.isArray(parsed.lines)
          ? parsed.lines
          : (rawText ? [{ text: rawText, score: 1 }] : [])
        return { lines, rawText }
      }
      catch {
        // Fall back to raw summary text below.
      }
    }
    return {
      lines: summary ? [{ text: summary, score: 1 }] : [],
      rawText: summary,
    }
  }

  const firstSurfaceMode = rawTurns[0]?.observationBefore.surfaceMode
  const declaredKeys = rawTurns[0]?.observationBefore.availableKeys

  const driver: AtomicSurfaceDriver = {
    ...(hasCheckpointCapability
      ? {
          capabilities: {
            driverId: 'replay-surface',
            clockModel: firstSurfaceMode === 'pixel' ? 'stepped_paused' : 'turn_based_dom',
            inputModes: firstSurfaceMode === 'pixel' ? ['keyboard'] : ['dom_ref', 'pointer', 'keyboard', 'text'],
            nativeLayers: firstSurfaceMode === 'pixel' ? ['frame'] : ['text', 'elements'],
            ...(declaredKeys && declaredKeys.length > 0 ? { declaredKeys: [...declaredKeys] } : {}),
            checkpoint: {
              maxSlots: 16,
              supportsBranchTree: true,
            },
            supportsRegionScreenshot: true,
          },
          checkpoint: async (label: string) => {
            const clampedIdx = Math.min(stepCursor, rawTurns.length - 1)
            const turn = rawTurns[clampedIdx]
            const cpAttempts = turn?.llmAttempts.filter(a => a.toolCapability === 'session.checkpoint') ?? []
            const cpIdx = checkpointCursorByStep.get(clampedIdx) ?? 0
            checkpointCursorByStep.set(clampedIdx, cpIdx + 1)
            const summary = cpAttempts[cpIdx]?.toolOutputSummary ?? ''
            if (summary.startsWith('contradicted:') || summary.startsWith('failed:'))
              throw new Error(summary)
            const slotMatch = /session\.checkpoint:([^\s,()}\]"']+)/.exec(summary)
            const clean = label.replace(/[^\w-]+/g, '-').replace(/^-|-$/g, '').slice(0, 24) || 'slot'
            const slotId = slotMatch?.[1] ?? `cp-${++replayCheckpointSeq}-${clean}`
            if (turn) {
              const baseSnap = activeRestoredObservation
                ? structuredClone(activeRestoredObservation)
                : hydrateSnapshotForReplay(phase === 'after' ? turn.observationAfter : turn.observationBefore)
              replayCheckpointObsBySlot.set(slotId, baseSnap)
            }
            return { slotId }
          },
          restore: async (slotId: string) => {
            const clampedIdx = Math.min(stepCursor, rawTurns.length - 1)
            const turn = rawTurns[clampedIdx]
            const rstAttempts = turn?.llmAttempts.filter(a => a.toolCapability === 'session.restore') ?? []
            const rstIdx = restoreCursorByStep.get(clampedIdx) ?? 0
            restoreCursorByStep.set(clampedIdx, rstIdx + 1)
            const summary = rstAttempts[rstIdx]?.toolOutputSummary ?? ''
            if (summary.startsWith('contradicted:') || summary.startsWith('failed:'))
              throw new Error(summary)
            restoredOnCurrentStep = true
            phase = 'before'
            // When `turn` recorded a confirmed `session.restore` AND `turn.observationBefore` was refreshed
            // onto the post-restore worldline (`R2-12`), use `turn.observationBefore`; otherwise restore the saved slot snapshot.
            const prevTurnAfterHash = clampedIdx > 0 ? rawTurns[clampedIdx - 1]!.observationAfter.surfaceHash : undefined
            const turnObsIsPostRestore = Boolean(
              turn
              && rstAttempts.length > 0
              && prevTurnAfterHash
              && turn.observationBefore.surfaceHash !== prevTurnAfterHash,
            )
            const restoredObs = turnObsIsPostRestore
              ? hydrateSnapshotForReplay(turn!.observationBefore)
              : (replayCheckpointObsBySlot.get(slotId)
                  ? structuredClone(replayCheckpointObsBySlot.get(slotId)!)
                  : (turn ? hydrateSnapshotForReplay(turn.observationBefore) : undefined))
            if (!restoredObs)
              throw new Error(`Replay checkpoint "${slotId}" observation unavailable`)
            activeRestoredObservation = structuredClone(restoredObs)
            return { observation: restoredObs }
          },
        }
      : {}),
    observe: async () => {
      const clampedIdx = Math.min(stepCursor, rawTurns.length - 1)
      const turn = rawTurns[clampedIdx]!
      if (phase === 'before') {
        if (pendingReadOnlyMutatedHash) {
          const mutatedHash = pendingReadOnlyMutatedHash
          pendingReadOnlyMutatedHash = undefined
          return {
            ...hydrateSnapshotForReplay(turn.observationBefore),
            surfaceHash: mutatedHash,
          }
        }
        beforeReadsOnStep += 1
        const dynamicObserveCount = turn.llmAttempts.filter(
          a => a.phase === 'tool_call' && (a.toolCapability === 'ui.observe' || a.toolCapability === 'ui.screenshot'),
        ).length
        const blockedBeforeDriver = !turn.dispatched && (
          turn.unexpectedEffects.includes('forbidden_control_blocked')
          || turn.unexpectedEffects.some(eff => eff.startsWith('consequence_blocked:'))
        )
        if (blockedBeforeDriver && beforeReadsOnStep > 1 + dynamicObserveCount) {
          beforeReadsOnStep = 0
          macroSubStepCursor = 0
          pendingReadOnlyMutatedHash = undefined
          restoredOnCurrentStep = false
          activeRestoredObservation = undefined
          stepCursor += 1
          return hydrateSnapshotForReplay(turn.observationAfter)
        }
        if (restoredOnCurrentStep && activeRestoredObservation)
          return structuredClone(activeRestoredObservation)
        // `R2-22`: When `turn` executed a confirmed `session.restore` AND `turn.observationBefore`
        // stores the post-restore worldline (`R2-12`), serve the prior turn's `observationAfter`
        // for the pre-restore `perceiveStage` read so pre-restore attempts see the true pre-restore branch!
        const turnHasConfirmedRestore = turn.llmAttempts.some(
          a => a.phase === 'tool_call' && a.toolCapability === 'session.restore' && Boolean(a.toolOutputSummary?.startsWith('confirmed:')),
        )
        if (
          turnHasConfirmedRestore
          && !restoredOnCurrentStep
          && clampedIdx > 0
          && rawTurns[clampedIdx - 1]!.observationAfter.surfaceHash !== turn.observationBefore.surfaceHash
        ) {
          return hydrateSnapshotForReplay(rawTurns[clampedIdx - 1]!.observationAfter)
        }
        return hydrateSnapshotForReplay(turn.observationBefore)
      }
      phase = 'before'
      beforeReadsOnStep = 0
      macroSubStepCursor = 0
      pendingReadOnlyMutatedHash = undefined
      restoredOnCurrentStep = false
      activeRestoredObservation = undefined
      stepCursor += 1
      return hydrateSnapshotForReplay(turn.observationAfter)
    },
    captureScreenshot: async (label, options) => {
      const clampedIdx = Math.min(stepCursor, rawTurns.length - 1)
      const turn = rawTurns[clampedIdx]
      const shotAttempts = turn?.llmAttempts.filter(
        a => a.toolCapability === 'ui.screenshot' && a.toolOutputSummary,
      ) ?? []
      const shotIdx = shotCursorByStep.get(clampedIdx) ?? 0
      shotCursorByStep.set(clampedIdx, shotIdx + 1)
      const summary = shotAttempts[shotIdx]?.toolOutputSummary
      if (summary) {
        const jsonIdx = summary.indexOf('{')
        if (jsonIdx >= 0) {
          try {
            const parsed = JSON.parse(summary.slice(jsonIdx)) as {
              status?: string
              path?: string
              region?: [number, number, number, number]
            }
            if (parsed.status === 'unexpected_effect' && turn) {
              pendingReadOnlyMutatedHash = `${turn.observationBefore.surfaceHash}-async`
            }
            if (typeof parsed.path === 'string' && parsed.path.length > 0) {
              return {
                path: parsed.path,
                base64: `replay-shot-${label}`,
                region: (Array.isArray(parsed.region) && parsed.region.length === 4)
                  ? parsed.region
                  : options?.region,
              }
            }
          }
          catch {
            // Fall through to synthetic path when recorded summary is non-JSON.
          }
        }
      }
      const shotPath = options?.region
        ? `replay-zoom-${label}.png`
        : (turn?.beforeScreenshotPath ?? `replay-${label}.png`)
      return {
        path: shotPath,
        base64: `replay-shot-${label}`,
        region: options?.region,
      }
    },
    ...(hasAvailableOcr ? { readVisibleText: readVisibleTextImpl } : {}),
    executeAction: async ({ action }): Promise<AtomicActionExecutionResult> => {
      const clampedIdx = Math.min(stepCursor, rawTurns.length - 1)
      const turn = rawTurns[clampedIdx]!

      if (turn.chosenPayload.kind === 'run_macro' && turn.dispatched) {
        const macroSteps = macroStepsById.get(turn.chosenPayload.macroId) ?? []
        const earlyStopped = turn.unexpectedEffects.includes('macro_stopped_no_visual_change')
          || turn.unexpectedEffects.includes('macro_stopped_scene_jump')
        if (!earlyStopped && macroSteps.length > 1 && macroSubStepCursor < macroSteps.length - 1) {
          const nextStep = macroSteps[macroSubStepCursor + 1]!
          macroSubStepCursor += 1
          const intermediateObs = hydrateSnapshotForReplay(turn.observationBefore)
          intermediateObs.diffFromPrevious = {
            changed: true,
            addedElements: [],
            removedElements: [],
            changedElements: [],
            addedTextSnippets: [],
            removedTextSnippets: [],
            screenshotChanged: true,
            ...(turn.observationBefore.surfaceMode === 'pixel' ? { pixelDiffRatio: 0.05 } : {}),
          }
          ensureElementForMacroStep(intermediateObs.elements, nextStep, macroSubStepCursor)
          return {
            dispatched: true,
            actionSummary: action.op,
            unexpectedEffects: [],
            afterObservation: intermediateObs,
            evidenceRefs: intermediateObs.evidenceRefs,
          }
        }
      }

      const afterObservation = hydrateSnapshotForReplay(turn.observationAfter)
      phase = 'after'
      macroSubStepCursor = 0
      activeRestoredObservation = undefined

      const matchesRecordedPayload = turn.chosenPayload.kind === 'run_macro'
        ? turn.dispatched
        : JSON.stringify(turn.chosenPayload.action) === JSON.stringify(action)
      if (!matchesRecordedPayload) {
        const declaredKeys = turn.observationBefore.availableKeys
        const keyValid = action.op !== 'press_key'
          || !declaredKeys
          || declaredKeys.length === 0
          || declaredKeys.some(k => k.trim().toLowerCase() === action.key.trim().toLowerCase())
        const refValid = !('ref' in action) || !action.ref
          || turn.observationBefore.elements.some(el => el.ref === action.ref && !el.disabled)
        return {
          dispatched: keyValid && refValid,
          actionSummary: action.op,
          unexpectedEffects: [],
          afterObservation,
          evidenceRefs: afterObservation.evidenceRefs,
        }
      }

      const internalUnexpected = turn.unexpectedEffects.filter(
        eff => eff !== 'async_ui_advanced_before_action' && eff !== 'read_only_inspect_mutated_state',
      )

      return {
        dispatched: turn.dispatched,
        actionSummary: turn.chosenPayload.kind === 'act' ? turn.chosenPayload.summary : action.op,
        unexpectedEffects: internalUnexpected,
        afterObservation,
        evidenceRefs: afterObservation.evidenceRefs,
      }
    },
  }

  return {
    driver,
    getCursor: () => stepCursor,
    recordedEvaluator: (obs: AtomicSurfaceObservation): OfflineEvaluatedState => {
      return evalByObsId.get(obs.observationId) ?? { isTerminal: false }
    },
  }
}

/**
 * Builds an offline `AgentModelAdapter` that replays recorded `llmAttempts[].rawOutput`
 * for each `(stepIndex, attemptIndex)` in deterministic order.
 * If post-divergence audit/tool retries request more attempts than were recorded on a
 * step, returns an empty output (triggering deterministic fallback) instead of crashing.
 */
export function createReplayModelAdapter(
  rawTurns: readonly AtomicRawTurnRecord[],
  options: {
    onExhaustedStep?: (stepIndex: number, requestedAttempt: number, recordedCount: number) => void
  } = {},
): AgentModelAdapter {
  const attemptsByStep = new Map<number, string[]>()
  rawTurns.forEach((turn, idx) => {
    const outputs = turn.llmAttempts.map(attempt => attempt.rawOutput)
    attemptsByStep.set(idx + 1, outputs)
  })
  const cursorByStep = new Map<number, number>()

  return {
    invoke: async (invocation) => {
      const meta = (invocation.metadata ?? {}) as { stepIndex?: number }
      const stepIndex = Number(meta.stepIndex ?? 1)
      const queue = attemptsByStep.get(stepIndex) ?? []
      const idx = cursorByStep.get(stepIndex) ?? 0
      cursorByStep.set(stepIndex, idx + 1)
      if (idx >= queue.length) {
        options.onExhaustedStep?.(stepIndex, idx + 1, queue.length)
        return {
          requestId: invocation.requestId,
          adapterId: 'offline-replay-model',
          latencyMs: 0,
          output: '',
        }
      }
      return {
        requestId: invocation.requestId,
        adapterId: 'offline-replay-model',
        latencyMs: 0,
        output: queue[idx]!,
      }
    },
  }
}

/**
 * Builds an offline `CompletionCriticAdapter` from recorded `turn.completionVerification`
 * receipts (plus optional per-step overrides) so deterministic replay tests verify `M2-4`
 * runtime completion behavior with zero external API calls.
 */
export function createReplayCriticAdapter(
  rawTurns: readonly AtomicRawTurnRecord[],
  overrides?: ReadonlyMap<number, CompletionVerificationRecord>,
): CompletionCriticAdapter {
  const byStep = new Map<number, CompletionVerificationRecord>()
  rawTurns.forEach((turn, idx) => {
    if (turn.completionVerification) {
      byStep.set(idx + 1, turn.completionVerification)
      byStep.set(turn.stepIndex, turn.completionVerification)
    }
  })
  if (overrides) {
    for (const [stepIdx, rec] of overrides.entries())
      byStep.set(stepIdx, rec)
  }

  return {
    verifyCompletion: async (request) => {
      const rec = byStep.get(request.stepIndex)
      if (rec) {
        return {
          verdict: rec.verdict,
          evidence: rec.evidence,
          model: rec.verifier.model ?? 'recorded-replay-critic',
          promptTemplateVersion: rec.verifier.promptTemplateVersion,
          calibrationRunId: rec.verifier.calibrationRunId,
          provisionalCalibration: rec.verifier.provisionalCalibration,
          fallbackFromModel: rec.verifier.fallbackFromModel,
          fallbackReason: rec.verifier.fallbackReason,
          latencyMs: 0,
          estimatedCostUsd: rec.verifier.estimatedCostUsd,
          inputTokens: rec.verifier.inputTokens,
          outputTokens: rec.verifier.outputTokens,
        }
      }
      return {
        verdict: 'unverified',
        evidence: 'No recorded completion verification verdict on this step during offline replay.',
        model: 'offline-replay-critic',
        latencyMs: 0,
      }
    },
  }
}

function payloadsMatch(expected: AtomicDecisionPayload, actual: AtomicDecisionPayload): boolean {
  if (expected.kind !== actual.kind)
    return false
  if (expected.kind === 'run_macro' && actual.kind === 'run_macro')
    return expected.macroId === actual.macroId
  if (expected.kind === 'act' && actual.kind === 'act')
    return JSON.stringify(expected.action) === JSON.stringify(actual.action)
  return false
}

function findFirstPromptDiffLine(expected: string, actual: string): string | undefined {
  if (expected === actual)
    return undefined
  const expLines = expected.split('\n')
  const actLines = actual.split('\n')
  const maxLen = Math.max(expLines.length, actLines.length)
  for (let i = 0; i < maxLen; i += 1) {
    if (expLines[i] !== actLines[i]) {
      return `L${i + 1} expected="${(expLines[i] ?? '<EOF>').slice(0, 140)}" actual="${(actLines[i] ?? '<EOF>').slice(0, 140)}"`
    }
  }
  return 'length_mismatch'
}

function matchesExpectedDiffEntry(
  entry: AtomicExpectedReplayDiff,
  mismatch: AtomicReplayStepMismatch,
  fixtureId?: string,
): boolean {
  if (entry.fixtureId && fixtureId && entry.fixtureId !== fixtureId)
    return false
  if (entry.endStepIndex !== undefined) {
    if (mismatch.stepIndex < entry.stepIndex || mismatch.stepIndex > entry.endStepIndex)
      return false
  }
  else if (entry.stepIndex !== mismatch.stepIndex) {
    return false
  }
  if (entry.field !== mismatch.field)
    return false
  if (entry.expected !== undefined && JSON.stringify(entry.expected) !== JSON.stringify(mismatch.expected))
    return false
  if (entry.actual !== undefined && JSON.stringify(entry.actual) !== JSON.stringify(mismatch.actual))
    return false
  return true
}

/**
 * Replays a recorded `AtomicRawTurnRecord[]` trajectory through `runAtomicGameAgentSession`
 * completely offline and verifies step-by-step prompt, tier, action, and dispatch parity.
 *
 * - In `v1-sft-compat` mode, `comparePrompts` defaults to `true` (byte-exact system/user check).
 * - `checkTierParity` defaults to `true`.
 * - Intentional behavioral upgrades must be declared in `expectedDiffs`; once a step diverges,
 *   all subsequent steps (`step > divergedAtStep`) are reported in `postDivergenceDiffs`.
 */
export async function replayRawTurnTrajectory(
  rawTurns: readonly AtomicRawTurnRecord[],
  options: {
    fixtureId?: string
    profile?: GameValidationProfile
    tuning?: PartialRuntimeTuning
    consequenceLexicon?: ConsequenceLexicon
    criticAdapter?: CompletionCriticAdapter
    enableModelGoalCompletion?: boolean
    checkTierParity?: boolean
    comparePrompts?: boolean
    expectedDiffs?: readonly AtomicExpectedReplayDiff[]
  } = {},
): Promise<AtomicTrajectoryReplayReport> {
  if (rawTurns.length === 0) {
    throw new Error('replayRawTurnTrajectory requires at least 1 recorded raw turn.')
  }

  const first = rawTurns[0]!
  const inferredPromptMode = options.tuning?.promptMode
    ?? first.promptFormatVersion
    ?? (first.goalMode === 'autonomous' ? 'v3.2' : undefined)
  const effectiveReplayTuning: PartialRuntimeTuning | undefined = inferredPromptMode
    ? { ...options.tuning, promptMode: inferredPromptMode }
    : options.tuning
  resolveRuntimeTuning(effectiveReplayTuning)
  const comparePrompts = options.comparePrompts ?? true
  const checkTierParity = options.checkTierParity ?? true
  const profile = options.profile ?? inferProfileFromRawTurns(rawTurns)
  const { driver, recordedEvaluator } = createReplaySurfaceDriver(rawTurns)
  const exhaustedSteps = new Set<number>()
  const modelAdapter = createReplayModelAdapter(rawTurns, {
    onExhaustedStep: stepIdx => exhaustedSteps.add(stepIdx),
  })
  const hasRecordedCriticVerdicts = rawTurns.some(t => t.completionVerification !== undefined)
  const criticAdapter = options.criticAdapter
    ?? (hasRecordedCriticVerdicts ? createReplayCriticAdapter(rawTurns) : undefined)
  const replayedRawTurns: AtomicRawTurnRecord[] = []

  const lastRecorded = rawTurns.at(-1)!
  const inferredModelGoalCompletion = options.enableModelGoalCompletion
    ?? (!lastRecorded.evalAfter.isTerminal && rawTurns.some(
      t => t.chosenGoalStatus === 'achieved' || t.completionVerification !== undefined,
    ))

  const sessionResult = await runAtomicGameAgentSession({
    profile,
    driver,
    modelAdapter,
    criticAdapter,
    arm: first.armId,
    maxSteps: rawTurns.length,
    sessionId: first.sessionId,
    tuning: effectiveReplayTuning,
    ...(first.goalMode ? { goalMode: first.goalMode } : {}),
    ...(first.runPolicy ? { runPolicy: first.runPolicy } : {}),
    consequenceLexicon: options.consequenceLexicon,
    enableModelGoalCompletion: inferredModelGoalCompletion,
    customEvaluator: profile.evaluator ? undefined : recordedEvaluator,
    dumpTrainingTrace: true,
    onRawTurn: (turn) => {
      replayedRawTurns.push(turn)
    },
  })

  const scopedExpected = (options.expectedDiffs ?? []).filter(
    entry => !entry.fixtureId || !options.fixtureId || entry.fixtureId === options.fixtureId,
  )
  const consumedExpectedIndices = new Set<number>()

  const mismatches: AtomicReplayStepMismatch[] = []
  const matchedExpectedDiffs: AtomicReplayStepMismatch[] = []
  const postDivergenceDiffs: AtomicReplayStepMismatch[] = []
  let divergedAtStep: number | undefined

  const compareLen = Math.min(rawTurns.length, sessionResult.trace.length)

  for (let i = 0; i < compareLen; i += 1) {
    const expectedTurn = rawTurns[i]!
    const actualTrace = sessionResult.trace[i]!
    const actualRaw = replayedRawTurns[i]
    const stepIndex = expectedTurn.stepIndex
    const isPostDivergence = divergedAtStep !== undefined && stepIndex > divergedAtStep

    const stepDiffs: AtomicReplayStepMismatch[] = []

    if (comparePrompts && actualRaw) {
      if (expectedTurn.llmAttempts.length !== actualRaw.llmAttempts.length) {
        stepDiffs.push({
          stepIndex,
          field: 'llmAttemptCount',
          expected: expectedTurn.llmAttempts.length,
          actual: actualRaw.llmAttempts.length,
        })
      }
      const attemptCompareLen = Math.min(expectedTurn.llmAttempts.length, actualRaw.llmAttempts.length)
      for (let k = 0; k < attemptCompareLen; k += 1) {
        const expAttempt = expectedTurn.llmAttempts[k]!
        const actAttempt = actualRaw.llmAttempts[k]!
        const sysDiff = findFirstPromptDiffLine(expAttempt.systemPrompt, actAttempt.systemPrompt)
        if (sysDiff) {
          stepDiffs.push({
            stepIndex,
            field: 'systemPrompt',
            attemptIndex: expAttempt.attemptIndex,
            expected: expAttempt.systemPrompt.slice(0, 240),
            actual: actAttempt.systemPrompt.slice(0, 240),
            firstDiffLine: sysDiff,
          })
        }
        const userDiff = findFirstPromptDiffLine(expAttempt.userPrompt, actAttempt.userPrompt)
        if (userDiff) {
          stepDiffs.push({
            stepIndex,
            field: 'userPrompt',
            attemptIndex: expAttempt.attemptIndex,
            expected: expAttempt.userPrompt.slice(0, 240),
            actual: actAttempt.userPrompt.slice(0, 240),
            firstDiffLine: userDiff,
          })
        }
      }
    }

    const expectedActionOp = expectedTurn.chosenPayload.kind === 'run_macro'
      ? 'run_macro'
      : expectedTurn.chosenPayload.action.op

    if (checkTierParity && expectedTurn.executedTier !== actualTrace.executedTier) {
      stepDiffs.push({
        stepIndex,
        field: 'executedTier',
        expected: expectedTurn.executedTier,
        actual: actualTrace.executedTier,
      })
    }
    if (expectedActionOp !== actualTrace.actionOp) {
      stepDiffs.push({
        stepIndex,
        field: 'actionOp',
        expected: expectedActionOp,
        actual: actualTrace.actionOp,
      })
    }
    if (expectedTurn.chosenPayload.summary !== actualTrace.actionSummary) {
      stepDiffs.push({
        stepIndex,
        field: 'actionSummary',
        expected: expectedTurn.chosenPayload.summary,
        actual: actualTrace.actionSummary,
      })
    }
    if (expectedTurn.dispatched !== actualTrace.dispatched) {
      stepDiffs.push({
        stepIndex,
        field: 'dispatched',
        expected: expectedTurn.dispatched,
        actual: actualTrace.dispatched,
      })
    }
    if (actualRaw && !payloadsMatch(expectedTurn.chosenPayload, actualRaw.chosenPayload)) {
      stepDiffs.push({
        stepIndex,
        field: 'chosenPayload',
        expected: expectedTurn.chosenPayload,
        actual: actualRaw.chosenPayload,
      })
    }

    if (isPostDivergence) {
      postDivergenceDiffs.push(...stepDiffs)
      continue
    }

    let stepTriggeredDivergence = exhaustedSteps.has(stepIndex)
    for (const diff of stepDiffs) {
      const matchedIdx = scopedExpected.findIndex(
        (entry, idx) =>
          (entry.endStepIndex !== undefined || !consumedExpectedIndices.has(idx))
          && matchesExpectedDiffEntry(entry, diff, options.fixtureId),
      )
      if (matchedIdx >= 0) {
        consumedExpectedIndices.add(matchedIdx)
        matchedExpectedDiffs.push(diff)
        if (scopedExpected[matchedIdx]?.causesDivergence)
          stepTriggeredDivergence = true
      }
      else {
        mismatches.push(diff)
        if (
          diff.field === 'actionOp'
          || diff.field === 'actionSummary'
          || diff.field === 'chosenPayload'
          || diff.field === 'dispatched'
          || diff.field === 'llmAttemptCount'
        ) {
          stepTriggeredDivergence = true
        }
      }
    }

    if (stepTriggeredDivergence && divergedAtStep === undefined)
      divergedAtStep = stepIndex
  }

  const unusedExpectedDiffs = scopedExpected.filter(
    (entry, idx) => !consumedExpectedIndices.has(idx) && (divergedAtStep === undefined || entry.stepIndex <= divergedAtStep),
  )
  const approvedDiffStepCount = new Set(matchedExpectedDiffs.map(diff => diff.stepIndex)).size
  const postDivergenceStepCount = divergedAtStep !== undefined
    ? rawTurns.filter(turn => turn.stepIndex > divergedAtStep!).length
    : 0
  const postDivergenceDiffStepCount = new Set(postDivergenceDiffs.map(diff => diff.stepIndex)).size

  return {
    fixtureId: options.fixtureId,
    sessionId: first.sessionId,
    gameId: first.gameId,
    recordedSteps: rawTurns.length,
    replayedSteps: sessionResult.trace.length,
    parityPassed: mismatches.length === 0
      && unusedExpectedDiffs.length === 0
      && (
        divergedAtStep !== undefined
        || sessionResult.trace.length === rawTurns.length
        || sessionResult.completionSource === 'verifier_detected'
      ),
    divergedAtStep,
    mismatches,
    matchedExpectedDiffs,
    approvedDiffStepCount,
    unusedExpectedDiffs,
    postDivergenceDiffs,
    postDivergenceStepCount,
    postDivergenceDiffStepCount,
    sessionResult,
  }
}
