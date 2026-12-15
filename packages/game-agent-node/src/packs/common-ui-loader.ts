import type {
  ConsequenceLexicon,
  GoalMode,
  PartialRuntimeTuning,
  RuntimeTuning,
} from '@proj-airi/game-agent-core'

import { existsSync, readFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'

import {
  assertValidGoalModeAndPromptMode,
  ConsequenceLexiconSchema,
  resolveRuntimeTuning,
} from '@proj-airi/game-agent-core'
import { parse } from 'valibot'

/**
 * Synchronously reads and validates an externalized UI consequence lexicon JSON
 * pack (such as `services/game-data-flywheel/config/packs/common-ui.json`).
 */
export function loadConsequenceLexiconSync(filePath: string): ConsequenceLexicon {
  const raw = readFileSync(filePath, 'utf8')
  const parsed: unknown = JSON.parse(raw)
  return parse(ConsequenceLexiconSchema, parsed)
}

/**
 * Asynchronously reads and validates an externalized UI consequence lexicon JSON pack.
 */
export async function loadConsequenceLexiconFromFile(filePath: string): Promise<ConsequenceLexicon> {
  const raw = await readFile(filePath, 'utf8')
  const parsed: unknown = JSON.parse(raw)
  return parse(ConsequenceLexiconSchema, parsed)
}

/**
 * Resolves `RuntimeTuning` from an optional JSON file path or inline JSON string,
 * validating every numeric/mode knob against `RuntimeTuningSchema`.
 */
export function loadRuntimeTuningOverridesSync(pathOrInlineJson?: string): PartialRuntimeTuning | undefined {
  if (!pathOrInlineJson || !pathOrInlineJson.trim())
    return undefined
  const trimmed = pathOrInlineJson.trim()
  const rawJson = trimmed.startsWith('{') || !existsSync(trimmed)
    ? trimmed
    : readFileSync(trimmed, 'utf8')
  return JSON.parse(rawJson) as PartialRuntimeTuning
}

export function loadRuntimeTuningSync(pathOrInlineJson?: string): RuntimeTuning {
  const overrides = loadRuntimeTuningOverridesSync(pathOrInlineJson)
  return resolveRuntimeTuning(overrides)
}

/**
 * Guardrail `G3-B` + `M13-Int-FINAL P1-09` CLI resolver:
 * - Validates `--goal-mode` (`directed | autonomous`);
 * - When `effectiveGoalMode === 'autonomous'` OR `campaignEnabled === true` and `--tuning` did NOT
 *   explicitly lock an older `promptMode`, defaults `promptMode` to `'v3.2'` (keeping explicit
 *   `v1..v3.1` tuning pins byte-frozen);
 * - When `effectiveGoalMode === 'autonomous'` AND the caller explicitly passed a legacy `promptMode`
 *   (`v1-sft-compat | v2-structured | v2.1 | v2.2 | v3.0`), throws Fail-Fast immediately.
 */
export function resolveEffectiveCliTuningAndGoalMode(params: {
  tuningArg?: string
  cliGoalMode?: string
  profileGoalMode?: GoalMode
  campaignEnabled?: boolean
}): {
  runtimeTuning: RuntimeTuning
  goalMode: GoalMode
} {
  let cliGoalMode: GoalMode | undefined
  if (params.cliGoalMode !== undefined) {
    const clean = params.cliGoalMode.trim().toLowerCase()
    if (clean !== 'directed' && clean !== 'autonomous')
      throw new Error(`Unsupported --goal-mode: "${params.cliGoalMode}". Expected "directed" or "autonomous".`)
    cliGoalMode = clean
  }
  const goalMode: GoalMode = cliGoalMode ?? params.profileGoalMode ?? 'directed'
  const rawOverrides = loadRuntimeTuningOverridesSync(params.tuningArg)
  const effectiveOverrides: PartialRuntimeTuning | undefined
    = ((goalMode === 'autonomous' || params.campaignEnabled === true) && rawOverrides?.promptMode === undefined)
      ? {
          ...rawOverrides,
          promptMode: 'v3.2',
        }
      : rawOverrides
  const runtimeTuning = resolveRuntimeTuning(effectiveOverrides)
  assertValidGoalModeAndPromptMode(goalMode, runtimeTuning.promptMode)
  return {
    runtimeTuning,
    goalMode,
  }
}
