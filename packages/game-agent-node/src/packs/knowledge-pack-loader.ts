import type {
  EpistemicCapability,
  EpistemicMode,
  GameKnowledgePack,
  RunCheckpointMode,
  RunPolicy,
} from '@proj-airi/game-agent-core'

import process from 'node:process'

import { readFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'

import {
  GameKnowledgePackSchema,
  resolveRunPolicy,
} from '@proj-airi/game-agent-core'
import { parse } from 'valibot'

/**
 * Synchronously loads and validates a declarative `GameKnowledgePack` JSON file
 * against `GameKnowledgePackSchema`.
 */
export function loadGameKnowledgePackSync(filePath: string): GameKnowledgePack {
  const raw = readFileSync(filePath, 'utf8')
  const parsed: unknown = JSON.parse(raw)
  return parse(GameKnowledgePackSchema, parsed)
}

/**
 * Asynchronously loads and validates a declarative `GameKnowledgePack` JSON file.
 */
export async function loadGameKnowledgePackFromFile(filePath: string): Promise<GameKnowledgePack> {
  const raw = await readFile(filePath, 'utf8')
  const parsed: unknown = JSON.parse(raw)
  return parse(GameKnowledgePackSchema, parsed)
}

export interface StrictValidationCliArgSpec {
  readonly valueFlags: ReadonlySet<string>
  readonly booleanFlags: ReadonlySet<string>
}

export const EPISTEMIC_ALLOW_TUN_FAKE_IP_FLAG = '--epistemic-allow-tun-fake-ip'

export interface ParsedStrictValidationCliArgs {
  readonly values: Map<string, string>
  readonly flags: Set<string>
  readonly booleanValues: Map<string, boolean>
}

/**
 * Resolves the effective `allowTunFakeIp` option for `createCampaignEpistemicSessionWiring`:
 * explicit CLI `--epistemic-allow-tun-fake-ip` takes precedence (including `=false`/`=0`),
 * otherwise falls back to `env.AIRI_EPISTEMIC_ALLOW_TUN_FAKE_IP === '1'` (default `false`).
 */
export function resolveEpistemicAllowTunFakeIpOption(
  cliFlag?: boolean,
  env: Readonly<Record<string, string | undefined>> = process.env,
): boolean {
  if (cliFlag !== undefined)
    return cliFlag
  return env.AIRI_EPISTEMIC_ALLOW_TUN_FAKE_IP === '1'
}

/**
 * Shared strict CLI argument parser (`M13-Int-FINAL P1-08`):
 * - Supports BOTH `--flag=value` and `--flag value`;
 * - Rejects unknown `--*` flags, missing/empty values for value flags, duplicate flags,
 *   unexpected positional arguments, and invalid `=value` syntax on boolean flags.
 */
export function parseStrictValidationCliArgs(
  argv: readonly string[],
  spec: StrictValidationCliArgSpec,
): ParsedStrictValidationCliArgs {
  const values = new Map<string, string>()
  const flags = new Set<string>()
  const booleanValues = new Map<string, boolean>()
  for (let i = 0; i < argv.length; i += 1) {
    const rawToken = argv[i]
    if (rawToken === undefined || rawToken === '--')
      continue
    if (!rawToken.startsWith('--')) {
      throw new Error(`Unexpected positional CLI argument: "${rawToken}". All options must use --flag syntax.`)
    }
    const eqIdx = rawToken.indexOf('=')
    const flagName = eqIdx >= 0 ? rawToken.slice(0, eqIdx) : rawToken
    const inlineValue = eqIdx >= 0 ? rawToken.slice(eqIdx + 1) : undefined

    if (spec.valueFlags.has(flagName)) {
      if (values.has(flagName))
        throw new Error(`Duplicate CLI option: "${flagName}".`)
      let resolvedValue: string | undefined
      if (inlineValue !== undefined) {
        resolvedValue = inlineValue
      }
      else {
        const next = argv[i + 1]
        if (next === undefined || next.startsWith('--'))
          throw new Error(`Missing required value for CLI option "${flagName}".`)
        resolvedValue = next
        i += 1
      }
      if (resolvedValue.trim().length === 0)
        throw new Error(`Empty value is not allowed for CLI option "${flagName}".`)
      values.set(flagName, resolvedValue)
      continue
    }

    if (spec.booleanFlags.has(flagName)) {
      if (booleanValues.has(flagName))
        throw new Error(`Duplicate boolean CLI flag: "${flagName}".`)
      if (inlineValue !== undefined) {
        const norm = inlineValue.trim().toLowerCase()
        if (norm === 'true' || norm === '1') {
          flags.add(flagName)
          booleanValues.set(flagName, true)
          continue
        }
        if (norm === 'false' || norm === '0') {
          booleanValues.set(flagName, false)
          continue
        }
        throw new Error(`Invalid boolean value "${inlineValue}" for CLI flag "${flagName}". Expected true or false.`)
      }
      flags.add(flagName)
      booleanValues.set(flagName, true)
      continue
    }

    throw new Error(`Unknown CLI option: "${flagName}".`)
  }
  return { values, flags, booleanValues }
}

/**
 * Strictly parses a positive safe integer CLI option (`>= 1`, rejects `NaN`, floats, <= 0, or non-digits).
 */
export function parsePositiveIntegerCliOption(flagName: string, raw?: string): number | undefined {
  if (raw === undefined)
    return undefined
  const trimmed = raw.trim()
  if (!/^\d+$/.test(trimmed))
    throw new Error(`Invalid integer value "${raw}" for ${flagName}. Expected a positive integer >= 1.`)
  const parsed = Number(trimmed)
  if (!Number.isSafeInteger(parsed) || parsed < 1)
    throw new Error(`Invalid integer value "${raw}" for ${flagName}. Expected a positive integer >= 1.`)
  return parsed
}

/**
 * Strictly parses a non-negative safe integer CLI option (`>= 0`, rejects `NaN`, floats, < 0, or non-digits).
 */
export function parseNonNegativeIntegerCliOption(flagName: string, raw?: string): number | undefined {
  if (raw === undefined)
    return undefined
  const trimmed = raw.trim()
  if (!/^\d+$/.test(trimmed))
    throw new Error(`Invalid integer value "${raw}" for ${flagName}. Expected a non-negative integer >= 0.`)
  const parsed = Number(trimmed)
  if (!Number.isSafeInteger(parsed) || parsed < 0)
    throw new Error(`Invalid integer value "${raw}" for ${flagName}. Expected a non-negative integer >= 0.`)
  return parsed
}

function normalizeCliCheckpointFlag(raw?: string): RunCheckpointMode | undefined {
  if (raw === undefined)
    return undefined
  const clean = raw.trim().toLowerCase()
  if (clean === 'none')
    return 'forbidden'
  if (clean === 'forbidden' || clean === 'recovery' || clean === 'exploration')
    return clean
  throw new Error(`Unsupported --checkpoint mode: "${raw}". Expected one of: none, forbidden, recovery, exploration.`)
}

function normalizeCliEpistemicModeFlag(raw?: string): EpistemicMode | undefined {
  if (raw === undefined)
    return undefined
  const clean = raw.trim().toLowerCase()
  if (clean === 'off' || clean === 'on_impasse' || clean === 'proactive')
    return clean
  throw new Error(`Unsupported --epistemic-mode: "${raw}". Expected one of: off, on_impasse.`)
}

/**
 * Parses CLI `--knowledge`, `--checkpoint`, `--cross-episode-memory`, `--human-escalation`,
 * `--campaign`, `--campaign-budget`, and `--epistemic-mode` flags into a strictly validated `RunPolicy`.
 * When `--campaign` is enabled, defaults `--checkpoint` to `'recovery'` (isolated virtual checkpoint slots),
 * `--cross-episode-memory` to `'read_write'`, and `--epistemic-mode` to `'on_impasse'`.
 */
export function parseRunPolicyCliFlags(flags: {
  knowledge?: string
  checkpoint?: string
  crossEpisodeMemory?: string
  humanEscalation?: string
  campaign?: boolean
  campaignBudget?: number
  epistemicMode?: string
  mentorEnabled?: boolean
  defaults?: Partial<RunPolicy>
}): RunPolicy {
  const campaignEnabled = flags.campaign === true || Boolean(flags.defaults?.campaign?.enabled)
  const resolvedCampaignBudget = flags.campaignBudget !== undefined
    ? (() => {
        if (!Number.isSafeInteger(flags.campaignBudget) || flags.campaignBudget < 1)
          throw new Error(`Invalid campaignBudget: ${flags.campaignBudget}. Expected a positive integer >= 1.`)
        return flags.campaignBudget
      })()
    : (flags.defaults?.campaign?.maxActions ?? (campaignEnabled ? 10_000 : undefined))
  const normalizedCheckpoint = normalizeCliCheckpointFlag(flags.checkpoint)
    ?? flags.defaults?.checkpoint
    ?? (campaignEnabled ? 'recovery' : undefined)
  const normalizedCrossEp = flags.crossEpisodeMemory !== undefined
    ? (flags.crossEpisodeMemory as RunPolicy['crossEpisodeMemory'])
    : (flags.defaults?.crossEpisodeMemory ?? (campaignEnabled ? 'read_write' : undefined))
  const normalizedEpistemicMode = normalizeCliEpistemicModeFlag(flags.epistemicMode)
    ?? flags.defaults?.epistemic?.mode
    ?? (campaignEnabled ? 'on_impasse' : undefined)

  let epistemicOverride: RunPolicy['epistemic']
  if (normalizedEpistemicMode !== undefined) {
    const requestedCaps: EpistemicCapability[] = normalizedEpistemicMode === 'off'
      ? []
      : [
          'epistemic.search',
          ...(flags.mentorEnabled ? (['epistemic.consult'] as const) : []),
        ]
    // `M13-Int-FINAL P1-08`: Respect explicit Profile capability ceilings — if `defaults.epistemic.capabilities`
    // was explicitly declared (e.g. `[]` or `['epistemic.search']`), intersect with it rather than widening!
    const profileCapCeiling = flags.defaults?.epistemic?.capabilities
    const effectiveCaps: EpistemicCapability[] = normalizedEpistemicMode === 'off'
      ? []
      : (profileCapCeiling !== undefined
          ? requestedCaps.filter(c => profileCapCeiling.includes(c))
          : requestedCaps)
    epistemicOverride = {
      ...flags.defaults?.epistemic,
      mode: normalizedEpistemicMode,
      capabilities: effectiveCaps,
      maxConcurrentRequests: flags.defaults?.epistemic?.maxConcurrentRequests ?? 1,
      allowVisualEvidence: flags.defaults?.epistemic?.allowVisualEvidence ?? true,
      persistVerifiedKnowledge: flags.defaults?.epistemic?.persistVerifiedKnowledge ?? true,
    }
  }

  return resolveRunPolicy({
    ...flags.defaults,
    ...(flags.knowledge !== undefined ? { knowledge: flags.knowledge as RunPolicy['knowledge'] } : {}),
    ...(normalizedCheckpoint !== undefined ? { checkpoint: normalizedCheckpoint } : {}),
    ...(normalizedCrossEp !== undefined ? { crossEpisodeMemory: normalizedCrossEp } : {}),
    ...(flags.humanEscalation !== undefined ? { humanEscalation: flags.humanEscalation as RunPolicy['humanEscalation'] } : {}),
    ...(campaignEnabled
      ? {
          campaign: {
            enabled: true,
            ...(resolvedCampaignBudget !== undefined ? { maxActions: resolvedCampaignBudget } : {}),
          },
        }
      : {}),
    ...(epistemicOverride !== undefined ? { epistemic: epistemicOverride } : {}),
  })
}
