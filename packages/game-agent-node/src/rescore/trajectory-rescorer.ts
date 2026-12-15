import type {
  AtomicRawObservationSnapshot,
  AtomicRawTurnRecord,
  AtomicSurfaceObservation,
  CompletionCriticAdapter,
  CompletionCriticConfigSummary,
  CompletionSource,
  CompletionVerdictStatus,
  GameValidationProfile,
  NarrativeEvidenceEntry,
  PartialRuntimeTuning,
} from '@proj-airi/game-agent-core'

import process from 'node:process'

import { existsSync } from 'node:fs'
import { readdir, readFile } from 'node:fs/promises'
import { basename, dirname, isAbsolute, resolve } from 'node:path'

import {
  appendNarrativeEvidence,
  computeDomSceneScopeKey,
  createGenericVisualPlaceMemory,
  inferProfileFromRawTurns,
  isObservationFrameStable,
  recordVisualPlace,
  resolveRuntimeTuning,
  selectBudgetedNarrativeEvidence,
  verifyStepCompletion,
} from '@proj-airi/game-agent-core'

import { loadRawTurnsFromJsonlFile } from '../replay/jsonl-replay'

export interface RescoredTurnVerdictRecord {
  sessionId: string
  gameId: string
  scenarioId?: string
  stepIndex: number
  modelClaimedGoalStatus: 'in_progress' | 'achieved' | 'need_long_horizon'
  verdict: CompletionVerdictStatus
  correctedGoalStatus: 'in_progress' | 'achieved' | 'need_long_horizon'
  falsePositiveRejected: boolean
  verifierDetected: boolean
  completionSource?: CompletionSource
  evidence: string
  verifier: {
    kind: 'evaluator' | 'success_criteria' | 'pixel_precondition' | 'critic' | 'fallback_unverified' | 'skipped_non_candidate'
    model?: string
    promptTemplateVersion?: string
    calibrationRunId?: string
    provisionalCalibration?: boolean
    fallbackFromModel?: string
    fallbackReason?: string
    latencyMs?: number
    estimatedCostUsd?: number
    inputTokens?: number
    outputTokens?: number
  }
}

export function validateVerdictVersionCompatibility(
  verdicts: readonly RescoredTurnVerdictRecord[],
  expected: {
    allowedModels: readonly string[]
    promptTemplateVersion: string
    calibrationRunId?: string
  },
): { compatible: boolean, violations: string[] } {
  const allowedSet = new Set(expected.allowedModels.map(m => m.trim()))
  const violations: string[] = []

  for (const item of verdicts) {
    if (item.verifier.kind !== 'critic')
      continue
    if (!item.verifier.model || !allowedSet.has(item.verifier.model)) {
      violations.push(
        `${item.sessionId}#s${item.stepIndex}: critic model "${item.verifier.model ?? 'missing'}" not in calibrated allowlist [${[...allowedSet].join(', ')}]`,
      )
    }
    if (item.verifier.promptTemplateVersion !== expected.promptTemplateVersion) {
      violations.push(
        `${item.sessionId}#s${item.stepIndex}: promptTemplateVersion "${item.verifier.promptTemplateVersion ?? 'missing'}" !== "${expected.promptTemplateVersion}"`,
      )
    }
    if (expected.calibrationRunId && item.verifier.calibrationRunId !== expected.calibrationRunId) {
      violations.push(
        `${item.sessionId}#s${item.stepIndex}: calibrationRunId "${item.verifier.calibrationRunId ?? 'missing'}" !== "${expected.calibrationRunId}"`,
      )
    }
  }

  return {
    compatible: violations.length === 0,
    violations,
  }
}

export interface RescoredEpisodeSummary {
  sessionId: string
  gameId: string
  scenarioId?: string
  recordedSteps: number
  originalOutcome: string
  rescoredOutcome: 'win' | 'loss' | 'draw' | 'completed' | 'completed_provisional' | 'max_steps'
  rescoredCompletionStep?: number
  completionSource?: CompletionSource
  falsePositiveEpisodeOverturned: boolean
  verifierDetectedEpisodeRecovered: boolean
  falsePositiveStepClaimsRejected: number
  verifierDetectedStepCount: number
  criticCalls: number
  criticTotalLatencyMs: number
  criticEstimatedCostUsd: number
}

export interface RescoredRunDirectoryReport {
  runDir: string
  runId: string
  suiteId?: string
  armId?: string
  promptFormatVersion?: string
  tuningHash?: string
  kernelCommit?: string
  modelIdentity?: Record<string, unknown>
  criticConfig?: CompletionCriticConfigSummary
  episodeCount: number
  originalCompletedCount: number
  originalCompletionRate: number
  rescoredCompletedCount: number
  rescoredCompletedProvisionalCount: number
  rescoredCompletionRate: number
  falsePositiveEpisodesOverturned: number
  verifierDetectedEpisodesRecovered: number
  falsePositiveStepClaimsRejected: number
  criticCalls: number
  criticTotalLatencyMs: number
  criticEstimatedCostUsd: number
  episodes: RescoredEpisodeSummary[]
  verdicts: RescoredTurnVerdictRecord[]
}

function hydrateSnapshot(snapshot: AtomicRawObservationSnapshot): AtomicSurfaceObservation {
  const { elementsNormalizedCenters: _centers, ...rest } = snapshot
  return structuredClone(rest)
}

function resolveTraceScreenshotPath(
  recordedPath: string | undefined,
  jsonlDir: string,
  fallbackFileNames: readonly string[],
): string | undefined {
  if (recordedPath) {
    if (existsSync(recordedPath))
      return recordedPath
    if (!isAbsolute(recordedPath)) {
      const relToCwd = resolve(process.cwd(), recordedPath)
      if (existsSync(relToCwd))
        return relToCwd
      const relToJsonl = resolve(jsonlDir, recordedPath)
      if (existsSync(relToJsonl))
        return relToJsonl
    }
    const base = basename(recordedPath)
    const inScreens = resolve(jsonlDir, 'screens', base)
    if (existsSync(inScreens))
      return inScreens
  }

  for (const name of fallbackFileNames) {
    const candidate = resolve(jsonlDir, 'screens', name)
    if (existsSync(candidate))
      return candidate
  }
  return recordedPath
}

function hasDeclarativeEvaluatorSignals(
  turns: readonly AtomicRawTurnRecord[],
  profile: GameValidationProfile,
): boolean {
  if (profile.evaluator?.terminalPatterns)
    return true
  return turns.some(
    t =>
      t.evalAfter.isTerminal
      || t.evalAfter.targetObjectiveScore !== undefined
      || t.evalAfter.opponentObjectiveScore !== undefined,
  )
}

/**
 * Re-evaluates every turn in an `AtomicRawTurnRecord[]` trajectory using the `M2-4`
 * `verifyStepCompletion` contract and emits per-step verdict labels for data cleaning
 * (`M2-6`) as well as corrected episode completion metrics.
 */
export async function rescoreRawTurnTrajectory(
  rawTurns: readonly AtomicRawTurnRecord[],
  options: {
    scenarioId?: string
    originalOutcome?: string
    jsonlDir?: string
    profile?: GameValidationProfile
    tuning?: PartialRuntimeTuning
    criticAdapter?: CompletionCriticAdapter
    readBottomOcrForImage?: (imagePath: string) => Promise<string | undefined>
  } = {},
): Promise<{
  summary: RescoredEpisodeSummary
  verdicts: RescoredTurnVerdictRecord[]
}> {
  if (rawTurns.length === 0) {
    throw new Error('Cannot rescore an empty rawTurns trajectory.')
  }

  const tuning = resolveRuntimeTuning(options.tuning)
  const first = rawTurns[0]!
  const inferred = options.profile ?? inferProfileFromRawTurns(rawTurns)
  const usesDeclarativeEvaluator = hasDeclarativeEvaluatorSignals(rawTurns, inferred)
  const effectiveProfile: GameValidationProfile = usesDeclarativeEvaluator && !inferred.evaluator?.terminalPatterns
    ? {
        ...inferred,
        evaluator: {
          ...inferred.evaluator,
          terminalPatterns: { win: ['__recorded_eval__'] },
        },
      }
    : inferred

  const jsonlDir = options.jsonlDir ?? process.cwd()
  const startShotPath = resolveTraceScreenshotPath(
    first.beforeScreenshotPath ?? first.observationBefore.screenshotPath,
    jsonlDir,
    ['initial.png', 'frame-0001.png', '001-step-001-before.png'],
  )

  let placeMemory = createGenericVisualPlaceMemory()
  let initialSceneKey: string | undefined
  let consecutiveStableFrames = 0
  let pendingPostTransitionCheck = false
  const proactiveCheckedScenes = new Set<string>()
  let proactiveCriticCalls = 0
  let prevStepHadBottomDialogText = false
  let lastDialogCloseCheckedNarrativeLen = 0
  let narrativeLog: NarrativeEvidenceEntry[] = []

  const verdicts: RescoredTurnVerdictRecord[] = []
  let firstAchievedStep: {
    stepIndex: number
    outcome: 'win' | 'loss' | 'draw' | 'completed' | 'completed_provisional'
    source: CompletionSource
  } | undefined
  let falsePositiveStepClaimsRejected = 0
  let verifierDetectedStepCount = 0
  let criticCalls = 0
  let criticTotalLatencyMs = 0
  let criticEstimatedCostUsd = 0

  for (let i = 0; i < rawTurns.length; i++) {
    const turn = rawTurns[i]!
    const obsBefore = hydrateSnapshot(turn.observationBefore)
    const obsAfter = hydrateSnapshot(turn.observationAfter)
    const isPixelObs = obsAfter.surfaceMode === 'pixel'
      || (obsAfter.elements.length === 0 && Boolean(obsAfter.availableKeys?.length))

    if (obsBefore.frameMetrics) {
      const recBefore = recordVisualPlace(placeMemory, obsBefore.frameMetrics, turn.stepIndex, undefined, {
        matchThreshold: tuning.perception.placeMatchThreshold,
        ambiguityMargin: tuning.perception.placeAmbiguityMargin,
        darkFrameLuminance: tuning.perception.darkFrameLuminance,
        maxAnchors: tuning.perception.maxVisualPlaceAnchors,
        maxLandmarks: tuning.perception.maxVisualPlaceLandmarks,
      })
      placeMemory = recBefore.memory
      const beforeDark = Boolean(obsBefore.frameMetrics.isDarkFrame)
        || (obsBefore.frameMetrics.meanLuminance !== undefined && obsBefore.frameMetrics.meanLuminance < tuning.perception.darkFrameLuminance)
      if (!initialSceneKey && !beforeDark && recBefore.result.status !== 'ambiguous' && recBefore.result.placeId)
        initialSceneKey = recBefore.result.placeId
    }
    else if (!initialSceneKey && !isPixelObs) {
      initialSceneKey = computeDomSceneScopeKey(obsBefore)
    }

    let afterPlaceId: string | undefined
    let afterPlaceStatus: string | undefined
    if (obsAfter.frameMetrics) {
      const recAfter = recordVisualPlace(placeMemory, obsAfter.frameMetrics, turn.stepIndex, undefined, {
        matchThreshold: tuning.perception.placeMatchThreshold,
        ambiguityMargin: tuning.perception.placeAmbiguityMargin,
        darkFrameLuminance: tuning.perception.darkFrameLuminance,
        maxAnchors: tuning.perception.maxVisualPlaceAnchors,
        maxLandmarks: tuning.perception.maxVisualPlaceLandmarks,
      })
      placeMemory = recAfter.memory
      afterPlaceId = recAfter.result.placeId
      afterPlaceStatus = recAfter.result.status
    }

    const afterStable = isObservationFrameStable(obsAfter, tuning).stable
    consecutiveStableFrames = afterStable ? consecutiveStableFrames + 1 : 0

    const isMajorSceneTransition = isPixelObs
      ? (Boolean(obsBefore.frameMetrics?.isDarkFrame)
        || ((obsAfter.diffFromPrevious?.pixelDiffRatio ?? 0) > tuning.perception.pixelSceneCutDiff))
      : Boolean(obsAfter.url && obsBefore.url && obsAfter.url !== obsBefore.url)
    if (isMajorSceneTransition)
      pendingPostTransitionCheck = true

    const afterSceneKey = isPixelObs
      ? (!obsAfter.frameMetrics?.isDarkFrame && afterPlaceStatus !== 'ambiguous' ? afterPlaceId : undefined)
      : computeDomSceneScopeKey(obsAfter)

    const isDistinctSettledScene = Boolean(
      afterSceneKey
      && initialSceneKey
      && afterSceneKey !== initialSceneKey
      && !proactiveCheckedScenes.has(afterSceneKey),
    )

    const prevShotPath = resolveTraceScreenshotPath(
      turn.beforeScreenshotPath ?? turn.observationBefore.screenshotPath,
      jsonlDir,
      [`frame-${String(turn.stepIndex).padStart(4, '0')}.png`],
    )
    const currShotPath = resolveTraceScreenshotPath(
      turn.afterScreenshotPath ?? turn.observationAfter.screenshotPath,
      jsonlDir,
      [`frame-${String(turn.stepIndex + 1).padStart(4, '0')}.png`, `frame-${String(turn.stepIndex).padStart(4, '0')}.png`],
    )

    // Accumulate read-only episode narrative evidence across turns (recorded OCR, DOM text diffs, or optional image OCR)
    let recordedBottomOcrOnThisStep = false
    if (turn.narrativeEvidence && turn.narrativeEvidence.length > 0) {
      for (const entry of turn.narrativeEvidence) {
        narrativeLog = appendNarrativeEvidence(narrativeLog, entry)
        if (entry.source === 'ocr_bottom' && entry.stepIndex === turn.stepIndex)
          recordedBottomOcrOnThisStep = true
      }
    }
    else {
      for (const attempt of turn.llmAttempts) {
        if (attempt.toolCapability === 'ui.ocr' && attempt.toolOutputSummary) {
          const jsonIdx = attempt.toolOutputSummary.indexOf('{')
          if (jsonIdx >= 0) {
            try {
              const parsed = JSON.parse(attempt.toolOutputSummary.slice(jsonIdx)) as { rawText?: string }
              if (typeof parsed.rawText === 'string' && parsed.rawText.trim().length >= 2) {
                narrativeLog = appendNarrativeEvidence(narrativeLog, {
                  stepIndex: turn.stepIndex,
                  source: 'ocr_tool',
                  text: parsed.rawText,
                })
              }
            }
            catch {
              // Ignore non-JSON historical OCR summary
            }
          }
        }
      }
      if (!isPixelObs) {
        const snippets = i === 0
          ? [
              ...obsBefore.visibleTextBlocks.slice(0, 4).map(b => b.text),
              ...(obsAfter.diffFromPrevious?.addedTextSnippets ?? []),
            ]
          : (obsAfter.diffFromPrevious?.addedTextSnippets ?? [])
        for (const snippet of snippets.slice(0, 4)) {
          narrativeLog = appendNarrativeEvidence(narrativeLog, {
            stepIndex: turn.stepIndex,
            source: 'visible_text',
            text: snippet,
          })
        }
      }
    }

    let cachedStepBottomOcr: string | undefined
    let didReadStepBottomOcr = false
    const queryStepBottomOcr = (currShotPath && options.readBottomOcrForImage)
      ? async () => {
        if (didReadStepBottomOcr)
          return cachedStepBottomOcr
        didReadStepBottomOcr = true
        cachedStepBottomOcr = await options.readBottomOcrForImage!(currShotPath)
        if (cachedStepBottomOcr) {
          narrativeLog = appendNarrativeEvidence(narrativeLog, {
            stepIndex: turn.stepIndex,
            source: 'ocr_bottom',
            text: cachedStepBottomOcr,
          })
        }
        return cachedStepBottomOcr
      }
      : undefined

    let currStepHasBottomDialogText = false
    if (isPixelObs) {
      if (queryStepBottomOcr) {
        if (i === 0 || turn.uiChanged || turn.chosenGoalStatus === 'achieved') {
          const bottomTxt = await queryStepBottomOcr().catch(() => undefined)
          currStepHasBottomDialogText = Boolean(bottomTxt)
        }
        else {
          currStepHasBottomDialogText = prevStepHadBottomDialogText
        }
      }
      else if (turn.narrativeEvidence && turn.narrativeEvidence.length > 0) {
        currStepHasBottomDialogText = recordedBottomOcrOnThisStep
          || (!turn.uiChanged && prevStepHadBottomDialogText)
      }
    }

    const withinProactiveBudget = proactiveCriticCalls < tuning.budgets.maxProactiveCriticCallsPerSession
    const sceneTransitionCandidate = consecutiveStableFrames >= 1
      && isDistinctSettledScene
      && (pendingPostTransitionCheck || i === rawTurns.length - 1)
    const dialogClosedCandidate = isPixelObs
      && prevStepHadBottomDialogText
      && !currStepHasBottomDialogText
      && consecutiveStableFrames >= 1
      && narrativeLog.length > lastDialogCloseCheckedNarrativeLen
    prevStepHadBottomDialogText = currStepHasBottomDialogText

    const isProactiveCandidate = !usesDeclarativeEvaluator
      && !firstAchievedStep
      && withinProactiveBudget
      && (sceneTransitionCandidate || dialogClosedCandidate)
    if (isProactiveCandidate) {
      if (sceneTransitionCandidate && afterSceneKey) {
        pendingPostTransitionCheck = false
        proactiveCheckedScenes.add(afterSceneKey)
      }
      if (dialogClosedCandidate)
        lastDialogCloseCheckedNarrativeLen = narrativeLog.length
    }

    const budgetedNarrative = selectBudgetedNarrativeEvidence(narrativeLog, {
      maxItems: tuning.budgets.maxNarrativeEvidenceItems,
      maxChars: tuning.budgets.maxNarrativeEvidenceChars,
    })
    const narrativeCollectionEnabled = !isPixelObs
      || Boolean(options.readBottomOcrForImage)
      || Boolean(turn.narrativeEvidence?.length)

    const modelClaimed = turn.chosenGoalStatus === 'achieved'
    const shouldVerify = usesDeclarativeEvaluator
      || modelClaimed
      || isProactiveCandidate
      || Boolean(effectiveProfile.successCriteria)

    if (!shouldVerify) {
      verdicts.push({
        sessionId: turn.sessionId,
        gameId: turn.gameId,
        ...(options.scenarioId ? { scenarioId: options.scenarioId } : {}),
        stepIndex: turn.stepIndex,
        modelClaimedGoalStatus: turn.chosenGoalStatus,
        verdict: 'unverified',
        correctedGoalStatus: turn.chosenGoalStatus,
        falsePositiveRejected: false,
        verifierDetected: false,
        evidence: 'Non-candidate step (model did not claim achieved and no new post-transition settled scene).',
        verifier: { kind: 'skipped_non_candidate' },
      })
      continue
    }

    const verification = await verifyStepCompletion({
      sessionId: turn.sessionId,
      stepIndex: turn.stepIndex,
      profile: effectiveProfile,
      afterEval: turn.evalAfter,
      afterObs: obsAfter,
      isPixelObs,
      chosenGoalStatus: turn.chosenGoalStatus,
      actionDispatchedCleanly: turn.dispatched && turn.unexpectedEffects.length === 0,
      enableModelGoalCompletion: true,
      isProactiveCandidate,
      triggerMode: modelClaimed ? 'model_claim' : (isProactiveCandidate ? 'proactive_candidate' : 'rescore'),
      consecutiveStableFrames,
      tuning,
      narrativeEvidence: budgetedNarrative,
      narrativeCollectionEnabled,
      readBottomOcrText: queryStepBottomOcr,
      criticAdapter: options.criticAdapter,
      startFrame: startShotPath ? { path: startShotPath } : undefined,
      previousFrame: prevShotPath ? { path: prevShotPath } : undefined,
      currentFrame: currShotPath ? { path: currShotPath } : {},
    })

    const rec = verification.record
    if (rec?.verifier.kind === 'critic') {
      criticCalls += 1
      if (rec.trigger === 'proactive_candidate')
        proactiveCriticCalls += 1
      criticTotalLatencyMs += rec.verifier.latencyMs ?? 0
      criticEstimatedCostUsd += rec.verifier.estimatedCostUsd ?? 0
    }

    const verdict: CompletionVerdictStatus = rec?.verdict ?? 'unverified'
    const falsePositiveRejected = modelClaimed && verdict !== 'achieved'
    const verifierDetected = !modelClaimed && verdict === 'achieved'
    if (falsePositiveRejected && verdict === 'not_achieved')
      falsePositiveStepClaimsRejected += 1
    if (verifierDetected)
      verifierDetectedStepCount += 1

    const correctedGoalStatus: RescoredTurnVerdictRecord['correctedGoalStatus']
      = verdict === 'achieved'
        ? 'achieved'
        : (modelClaimed ? 'in_progress' : turn.chosenGoalStatus)

    if (verification.completed && !firstAchievedStep) {
      firstAchievedStep = {
        stepIndex: turn.stepIndex,
        outcome: verification.terminalOutcome ?? 'completed',
        source: verification.completionSource ?? 'critic',
      }
    }

    verdicts.push({
      sessionId: turn.sessionId,
      gameId: turn.gameId,
      ...(options.scenarioId ? { scenarioId: options.scenarioId } : {}),
      stepIndex: turn.stepIndex,
      modelClaimedGoalStatus: turn.chosenGoalStatus,
      verdict,
      correctedGoalStatus,
      falsePositiveRejected: modelClaimed && verdict === 'not_achieved',
      verifierDetected,
      ...(verification.completionSource ? { completionSource: verification.completionSource } : {}),
      evidence: rec?.evidence ?? 'No verification record produced.',
      verifier: rec?.verifier ?? { kind: 'skipped_non_candidate' },
    })
  }

  const lastTurn = rawTurns.at(-1)!
  const inferredOriginalOutcome = options.originalOutcome
    ?? (lastTurn.evalAfter.isTerminal
      ? (lastTurn.evalAfter.terminalOutcome ?? 'completed')
      : (lastTurn.chosenGoalStatus === 'achieved' ? 'completed' : 'max_steps'))

  const rescoredOutcome: RescoredEpisodeSummary['rescoredOutcome']
    = firstAchievedStep?.outcome ?? 'max_steps'

  const origWasCompleted = inferredOriginalOutcome === 'completed' || inferredOriginalOutcome === 'win'
  const rescoredIsCompleted = rescoredOutcome === 'completed' || rescoredOutcome === 'win'

  return {
    summary: {
      sessionId: first.sessionId,
      gameId: first.gameId,
      ...(options.scenarioId ? { scenarioId: options.scenarioId } : {}),
      recordedSteps: rawTurns.length,
      originalOutcome: inferredOriginalOutcome,
      rescoredOutcome,
      ...(firstAchievedStep ? { rescoredCompletionStep: firstAchievedStep.stepIndex } : {}),
      ...(firstAchievedStep ? { completionSource: firstAchievedStep.source } : {}),
      falsePositiveEpisodeOverturned: origWasCompleted && !rescoredIsCompleted,
      verifierDetectedEpisodeRecovered: !origWasCompleted && rescoredIsCompleted,
      falsePositiveStepClaimsRejected,
      verifierDetectedStepCount,
      criticCalls,
      criticTotalLatencyMs,
      criticEstimatedCostUsd: Number(criticEstimatedCostUsd.toFixed(6)),
    },
    verdicts,
  }
}

export async function rescoreRawTurnsJsonlFile(
  jsonlPath: string,
  options: {
    scenarioId?: string
    originalOutcome?: string
    profile?: GameValidationProfile
    tuning?: PartialRuntimeTuning
    criticAdapter?: CompletionCriticAdapter
    readBottomOcrForImage?: (imagePath: string) => Promise<string | undefined>
  } = {},
) {
  const absPath = resolve(jsonlPath)
  const turns = await loadRawTurnsFromJsonlFile(absPath)
  return rescoreRawTurnTrajectory(turns, {
    ...options,
    jsonlDir: dirname(absPath),
  })
}

/**
 * Rescores an entire validation run directory (containing `summary.json` and per-scenario /
 * per-match subdirectories with `sft_raw_turns.jsonl` and `match-summary.json`).
 */
export async function rescoreRunDirectory(
  runDir: string,
  options: {
    profile?: GameValidationProfile
    tuning?: PartialRuntimeTuning
    criticAdapter?: CompletionCriticAdapter
    readBottomOcrForImage?: (imagePath: string) => Promise<string | undefined>
  } = {},
): Promise<RescoredRunDirectoryReport> {
  const absRunDir = resolve(runDir)
  const summaryPath = resolve(absRunDir, 'summary.json')
  const rawSummary = existsSync(summaryPath)
    ? JSON.parse(await readFile(summaryPath, 'utf8')) as Record<string, unknown>
    : {}

  const entries = await readdir(absRunDir, { withFileTypes: true })
  const subDirs = entries
    .filter(e => e.isDirectory())
    .map(e => resolve(absRunDir, e.name))
    .filter(d => existsSync(resolve(d, 'sft_raw_turns.jsonl')))
    .sort((a, b) => basename(a).localeCompare(basename(b)))

  const episodes: RescoredEpisodeSummary[] = []
  const allVerdicts: RescoredTurnVerdictRecord[] = []

  for (const subDir of subDirs) {
    const scenarioId = basename(subDir)
    const matchSummaryPath = resolve(subDir, 'match-summary.json')
    const matchSummary = existsSync(matchSummaryPath)
      ? JSON.parse(await readFile(matchSummaryPath, 'utf8')) as { outcome?: string }
      : undefined
    const res = await rescoreRawTurnsJsonlFile(resolve(subDir, 'sft_raw_turns.jsonl'), {
      scenarioId,
      originalOutcome: matchSummary?.outcome,
      profile: options.profile,
      tuning: options.tuning,
      criticAdapter: options.criticAdapter,
      readBottomOcrForImage: options.readBottomOcrForImage,
    })
    episodes.push(res.summary)
    allVerdicts.push(...res.verdicts)
  }

  const isCompletedOutcome = (outcome: string) => outcome === 'completed' || outcome === 'win'
  const originalCompletedCount = episodes.filter(e => isCompletedOutcome(e.originalOutcome)).length
  const rescoredCompletedCount = episodes.filter(e => isCompletedOutcome(e.rescoredOutcome)).length
  const rescoredCompletedProvisionalCount = episodes.filter(e => e.rescoredOutcome === 'completed_provisional').length
  const episodeCount = episodes.length

  return {
    runDir: absRunDir,
    runId: typeof rawSummary.runId === 'string' ? rawSummary.runId : basename(absRunDir),
    suiteId: typeof rawSummary.suiteId === 'string'
      ? rawSummary.suiteId
      : (typeof rawSummary.gameId === 'string' ? rawSummary.gameId : undefined),
    armId: typeof rawSummary.armId === 'string' ? rawSummary.armId : undefined,
    promptFormatVersion: typeof rawSummary.promptFormatVersion === 'string'
      ? rawSummary.promptFormatVersion
      : (typeof rawSummary.promptMode === 'string' ? rawSummary.promptMode : undefined),
    tuningHash: typeof rawSummary.tuningHash === 'string' ? rawSummary.tuningHash : undefined,
    ...(typeof rawSummary.kernelCommit === 'string' ? { kernelCommit: rawSummary.kernelCommit } : {}),
    ...(rawSummary.modelIdentity && typeof rawSummary.modelIdentity === 'object'
      ? { modelIdentity: rawSummary.modelIdentity as Record<string, unknown> }
      : {}),
    ...(options.criticAdapter?.metadata ? { criticConfig: structuredClone(options.criticAdapter.metadata) } : {}),
    episodeCount,
    originalCompletedCount,
    originalCompletionRate: episodeCount > 0 ? Number((originalCompletedCount / episodeCount).toFixed(4)) : 0,
    rescoredCompletedCount,
    rescoredCompletedProvisionalCount,
    rescoredCompletionRate: episodeCount > 0 ? Number((rescoredCompletedCount / episodeCount).toFixed(4)) : 0,
    falsePositiveEpisodesOverturned: episodes.filter(e => e.falsePositiveEpisodeOverturned).length,
    verifierDetectedEpisodesRecovered: episodes.filter(e => e.verifierDetectedEpisodeRecovered).length,
    falsePositiveStepClaimsRejected: episodes.reduce((s, e) => s + e.falsePositiveStepClaimsRejected, 0),
    criticCalls: episodes.reduce((s, e) => s + e.criticCalls, 0),
    criticTotalLatencyMs: episodes.reduce((s, e) => s + e.criticTotalLatencyMs, 0),
    criticEstimatedCostUsd: Number(episodes.reduce((s, e) => s + e.criticEstimatedCostUsd, 0).toFixed(6)),
    episodes,
    verdicts: allVerdicts,
  }
}
