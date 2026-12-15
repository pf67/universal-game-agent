import * as v from 'valibot'

import { computeGenericTextDigest } from './surface'

export type PromptRenderMode = 'v1-sft-compat' | 'v2-structured' | 'v2.1' | 'v2.2' | 'v3.0' | 'v3.1' | 'v3.2'

export function isPromptModeV3OrNewer(mode: PromptRenderMode): boolean {
  return mode === 'v3.0' || mode === 'v3.1' || mode === 'v3.2'
}

export function isPromptModeV31OrNewer(mode: PromptRenderMode): boolean {
  return mode === 'v3.1' || mode === 'v3.2'
}

export function isPromptModeV32OrNewer(mode: PromptRenderMode): boolean {
  return mode === 'v3.2'
}

export interface RuntimeRoutingTuning {
  highBranchingThreshold: number
  richBoardThreshold: number
  highStakesRatio: number
  maxReactiveTier2: number
  focusedSubmenuMaxAdded: number
  richBoardSteadyMaxAdded: number
  richBoardSteadyCandidateCap: number
  richBoardSteadyMaxDiff: number
  maxCyclePeriod: number
}

export interface RuntimePerceptionTuning {
  pixelStaticDiff: number
  pixelSettleStaticDiff: number
  pixelSceneCutDiff: number
  darkFrameLuminance: number
  placeMatchThreshold: number
  placeAmbiguityMargin: number
  maxVisualPlaceAnchors: number
  maxVisualPlaceLandmarks: number
  navHeaderSafeTopPx: number
  pixelTier2DualFrame: boolean
  maxContainerInteractiveDescendants: number
  maxBadgeTokenChars: number
}

export interface RuntimeBudgetsTuning {
  maxMemoryDigestChars: number
  maxRecentActions: number
  maxToolCallsPerTurn: number
  maxElementLinesEnabled: number
  maxElementLinesDisabled: number
  minElementsPerZone: number
  maxNarrativeEvidenceItems: number
  maxNarrativeEvidenceChars: number
  maxProactiveCriticCallsPerSession: number
  maxPlannerCallsPerSession: number
  minStepsBetweenReplans: number
  curatorChoiceMinLines: number
  curatorBufferWatermarkLines: number
  minStepsBetweenCuratorRetries: number
  maxConsecutiveCuratorFailures: number
  maxCuratorCallsPerSession: number
}

export interface RuntimeTuning {
  routing: RuntimeRoutingTuning
  perception: RuntimePerceptionTuning
  budgets: RuntimeBudgetsTuning
  promptMode: PromptRenderMode
}

export interface PartialRuntimeTuning {
  routing?: Partial<RuntimeRoutingTuning>
  perception?: Partial<RuntimePerceptionTuning>
  budgets?: Partial<RuntimeBudgetsTuning>
  promptMode?: PromptRenderMode
}

export const RuntimeTuningSchema = v.object({
  routing: v.object({
    highBranchingThreshold: v.pipe(v.number(), v.integer(), v.minValue(2), v.maxValue(64)),
    richBoardThreshold: v.pipe(v.number(), v.integer(), v.minValue(2), v.maxValue(64)),
    highStakesRatio: v.pipe(v.number(), v.minValue(0), v.maxValue(1)),
    maxReactiveTier2: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(20)),
    focusedSubmenuMaxAdded: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(24)),
    richBoardSteadyMaxAdded: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(24)),
    richBoardSteadyCandidateCap: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(24)),
    richBoardSteadyMaxDiff: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(64)),
    maxCyclePeriod: v.pipe(v.number(), v.integer(), v.minValue(2), v.maxValue(16)),
  }),
  perception: v.object({
    pixelStaticDiff: v.pipe(v.number(), v.minValue(0), v.maxValue(0.5)),
    pixelSettleStaticDiff: v.pipe(v.number(), v.minValue(0), v.maxValue(0.5)),
    pixelSceneCutDiff: v.pipe(v.number(), v.minValue(0.05), v.maxValue(1)),
    darkFrameLuminance: v.pipe(v.number(), v.minValue(0), v.maxValue(255)),
    placeMatchThreshold: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(64)),
    placeAmbiguityMargin: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(32)),
    maxVisualPlaceAnchors: v.pipe(v.number(), v.integer(), v.minValue(8), v.maxValue(2000)),
    maxVisualPlaceLandmarks: v.pipe(v.number(), v.integer(), v.minValue(2), v.maxValue(1000)),
    navHeaderSafeTopPx: v.pipe(v.number(), v.minValue(0), v.maxValue(400)),
    pixelTier2DualFrame: v.boolean(),
    maxContainerInteractiveDescendants: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(8)),
    maxBadgeTokenChars: v.pipe(v.number(), v.integer(), v.minValue(4), v.maxValue(64)),
  }),
  budgets: v.object({
    maxMemoryDigestChars: v.pipe(v.number(), v.integer(), v.minValue(200), v.maxValue(32000)),
    maxRecentActions: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100)),
    maxToolCallsPerTurn: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(12)),
    maxElementLinesEnabled: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(200)),
    maxElementLinesDisabled: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(100)),
    minElementsPerZone: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(24)),
    maxNarrativeEvidenceItems: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100)),
    maxNarrativeEvidenceChars: v.pipe(v.number(), v.integer(), v.minValue(100), v.maxValue(8000)),
    maxProactiveCriticCallsPerSession: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(30)),
    maxPlannerCallsPerSession: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(20)),
    minStepsBetweenReplans: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(50)),
    curatorChoiceMinLines: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(64)),
    curatorBufferWatermarkLines: v.pipe(v.number(), v.integer(), v.minValue(4), v.maxValue(128)),
    minStepsBetweenCuratorRetries: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(32)),
    maxConsecutiveCuratorFailures: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(12)),
    maxCuratorCallsPerSession: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(100)),
  }),
  promptMode: v.picklist(['v1-sft-compat', 'v2-structured', 'v2.1', 'v2.2', 'v3.0', 'v3.1', 'v3.2']),
})

export const DEFAULT_RUNTIME_TUNING: RuntimeTuning = {
  routing: {
    highBranchingThreshold: 6,
    richBoardThreshold: 6,
    highStakesRatio: 0.75,
    maxReactiveTier2: 3,
    focusedSubmenuMaxAdded: 6,
    richBoardSteadyMaxAdded: 4,
    richBoardSteadyCandidateCap: 4,
    richBoardSteadyMaxDiff: 10,
    maxCyclePeriod: 6,
  },
  perception: {
    pixelStaticDiff: 0.005,
    pixelSettleStaticDiff: 0.004,
    pixelSceneCutDiff: 0.35,
    darkFrameLuminance: 12,
    placeMatchThreshold: 10,
    placeAmbiguityMargin: 3,
    maxVisualPlaceAnchors: 200,
    maxVisualPlaceLandmarks: 80,
    navHeaderSafeTopPx: 90,
    pixelTier2DualFrame: false,
    maxContainerInteractiveDescendants: 3,
    maxBadgeTokenChars: 24,
  },
  budgets: {
    maxMemoryDigestChars: 2600,
    maxRecentActions: 12,
    maxToolCallsPerTurn: 3,
    maxElementLinesEnabled: 42,
    maxElementLinesDisabled: 10,
    minElementsPerZone: 4,
    maxNarrativeEvidenceItems: 16,
    maxNarrativeEvidenceChars: 1200,
    maxProactiveCriticCallsPerSession: 5,
    maxPlannerCallsPerSession: 4,
    minStepsBetweenReplans: 5,
    curatorChoiceMinLines: 4,
    curatorBufferWatermarkLines: 16,
    minStepsBetweenCuratorRetries: 4,
    maxConsecutiveCuratorFailures: 3,
    maxCuratorCallsPerSession: 24,
  },
  promptMode: 'v1-sft-compat',
}

/**
 * Merges optional tuning overrides onto `DEFAULT_RUNTIME_TUNING` and validates
 * all numeric/mode bounds via Valibot.
 */
export function resolveRuntimeTuning(overrides?: PartialRuntimeTuning): RuntimeTuning {
  if (!overrides)
    return structuredClone(DEFAULT_RUNTIME_TUNING)

  const merged: RuntimeTuning = {
    routing: {
      ...DEFAULT_RUNTIME_TUNING.routing,
      ...overrides.routing,
    },
    perception: {
      ...DEFAULT_RUNTIME_TUNING.perception,
      ...overrides.perception,
    },
    budgets: {
      ...DEFAULT_RUNTIME_TUNING.budgets,
      ...overrides.budgets,
    },
    promptMode: overrides.promptMode ?? DEFAULT_RUNTIME_TUNING.promptMode,
  }

  return v.parse(RuntimeTuningSchema, merged)
}

/**
 * Computes a stable hash of active `RuntimeTuning` parameters so every session
 * summary and raw-turn record can audit exact threshold parity.
 */
export function computeTuningHash(tuning: RuntimeTuning): string {
  const isV3OrNewer = isPromptModeV3OrNewer(tuning.promptMode)
  const isV31OrNewer = isPromptModeV31OrNewer(tuning.promptMode)
  const canonical = JSON.stringify({
    routing: {
      highBranchingThreshold: tuning.routing.highBranchingThreshold,
      richBoardThreshold: tuning.routing.richBoardThreshold,
      highStakesRatio: tuning.routing.highStakesRatio,
      maxReactiveTier2: tuning.routing.maxReactiveTier2,
      focusedSubmenuMaxAdded: tuning.routing.focusedSubmenuMaxAdded,
      richBoardSteadyMaxAdded: tuning.routing.richBoardSteadyMaxAdded,
      richBoardSteadyCandidateCap: tuning.routing.richBoardSteadyCandidateCap,
      richBoardSteadyMaxDiff: tuning.routing.richBoardSteadyMaxDiff,
    },
    perception: {
      pixelStaticDiff: tuning.perception.pixelStaticDiff,
      pixelSettleStaticDiff: tuning.perception.pixelSettleStaticDiff,
      pixelSceneCutDiff: tuning.perception.pixelSceneCutDiff,
      darkFrameLuminance: tuning.perception.darkFrameLuminance,
      placeMatchThreshold: tuning.perception.placeMatchThreshold,
      placeAmbiguityMargin: tuning.perception.placeAmbiguityMargin,
      maxVisualPlaceAnchors: tuning.perception.maxVisualPlaceAnchors,
      maxVisualPlaceLandmarks: tuning.perception.maxVisualPlaceLandmarks,
      navHeaderSafeTopPx: tuning.perception.navHeaderSafeTopPx,
      pixelTier2DualFrame: tuning.perception.pixelTier2DualFrame,
      ...(isV3OrNewer
        ? {
            maxContainerInteractiveDescendants: tuning.perception.maxContainerInteractiveDescendants,
            maxBadgeTokenChars: tuning.perception.maxBadgeTokenChars,
          }
        : {}),
    },
    budgets: {
      maxMemoryDigestChars: tuning.budgets.maxMemoryDigestChars,
      maxRecentActions: tuning.budgets.maxRecentActions,
      maxToolCallsPerTurn: tuning.budgets.maxToolCallsPerTurn,
      maxElementLinesEnabled: tuning.budgets.maxElementLinesEnabled,
      maxElementLinesDisabled: tuning.budgets.maxElementLinesDisabled,
      ...(isV3OrNewer
        ? {
            minElementsPerZone: tuning.budgets.minElementsPerZone,
            maxPlannerCallsPerSession: tuning.budgets.maxPlannerCallsPerSession,
            minStepsBetweenReplans: tuning.budgets.minStepsBetweenReplans,
          }
        : {}),
      ...(isV31OrNewer
        ? {
            curatorChoiceMinLines: tuning.budgets.curatorChoiceMinLines,
            curatorBufferWatermarkLines: tuning.budgets.curatorBufferWatermarkLines,
            minStepsBetweenCuratorRetries: tuning.budgets.minStepsBetweenCuratorRetries,
            maxConsecutiveCuratorFailures: tuning.budgets.maxConsecutiveCuratorFailures,
            maxCuratorCallsPerSession: tuning.budgets.maxCuratorCallsPerSession,
          }
        : {}),
    },
    promptMode: tuning.promptMode,
  })
  return computeGenericTextDigest(canonical)
}
