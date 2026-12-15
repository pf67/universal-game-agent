import type { ConsequenceLexicon } from './consequence-policy'
import type { AtomicSurfaceObservation, GameValidationProfile } from './surface'
import type { PromptRenderMode } from './tuning'

import * as v from 'valibot'

import { isPromptModeV3OrNewer } from './tuning'

export type RunKnowledgeMode = 'none' | 'pack'
export type RunCheckpointMode = 'forbidden' | 'recovery' | 'exploration'
export type RunCrossEpisodeMemoryMode = 'off' | 'read' | 'read_write'
export type RunHumanEscalationMode = 'off' | 'on_deadlock'
export type EpistemicMode = 'off' | 'on_impasse' | 'proactive'
export type EpistemicCapability = 'epistemic.search' | 'epistemic.consult'

export interface EpistemicPolicy {
  mode: EpistemicMode
  capabilities: EpistemicCapability[]
  maxConcurrentRequests: number
  maxRequestsPerCampaign?: number
  maxCampaignCost?: number
  escalationCooldownSteps?: number
  permitTtlSteps?: number
  blankCaptureCircuitThreshold?: number
  allowVisualEvidence: boolean
  persistVerifiedKnowledge: boolean
}

export const EpistemicPolicySchema = v.object({
  mode: v.picklist(['off', 'on_impasse', 'proactive']),
  capabilities: v.pipe(
    v.array(v.picklist(['epistemic.search', 'epistemic.consult'])),
    v.maxLength(8),
  ),
  maxConcurrentRequests: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(8)),
  maxRequestsPerCampaign: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(512))),
  maxCampaignCost: v.optional(v.pipe(v.number(), v.minValue(0))),
  escalationCooldownSteps: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(256))),
  permitTtlSteps: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(64))),
  blankCaptureCircuitThreshold: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(64))),
  allowVisualEvidence: v.boolean(),
  persistVerifiedKnowledge: v.boolean(),
})

export const DEFAULT_EPISTEMIC_POLICY: EpistemicPolicy = {
  mode: 'off',
  capabilities: [],
  maxConcurrentRequests: 1,
  allowVisualEvidence: true,
  persistVerifiedKnowledge: true,
}

export interface CampaignPolicy {
  enabled: boolean
  maxActions?: number
}

export const CampaignPolicySchema = v.object({
  enabled: v.boolean(),
  maxActions: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(1_000_000))),
})

export interface RunPolicy {
  knowledge: RunKnowledgeMode
  checkpoint: RunCheckpointMode
  crossEpisodeMemory: RunCrossEpisodeMemoryMode
  humanEscalation: RunHumanEscalationMode
  epistemic?: EpistemicPolicy
  campaign?: CampaignPolicy
}

export const RunPolicySchema = v.object({
  knowledge: v.picklist(['none', 'pack']),
  checkpoint: v.picklist(['forbidden', 'recovery', 'exploration']),
  crossEpisodeMemory: v.picklist(['off', 'read', 'read_write']),
  humanEscalation: v.picklist(['off', 'on_deadlock']),
  epistemic: v.optional(EpistemicPolicySchema),
  campaign: v.optional(CampaignPolicySchema),
})

export const DEFAULT_RUN_POLICY: RunPolicy = {
  knowledge: 'none',
  checkpoint: 'forbidden',
  crossEpisodeMemory: 'off',
  humanEscalation: 'off',
}

export function resolveEpistemicPolicy(
  policyOrOverrides?: RunPolicy | Partial<EpistemicPolicy>,
): EpistemicPolicy {
  if (!policyOrOverrides)
    return structuredClone(DEFAULT_EPISTEMIC_POLICY)
  if ('knowledge' in policyOrOverrides || 'checkpoint' in policyOrOverrides) {
    const ep = (policyOrOverrides as RunPolicy).epistemic
    return ep ? v.parse(EpistemicPolicySchema, ep) : structuredClone(DEFAULT_EPISTEMIC_POLICY)
  }
  return v.parse(EpistemicPolicySchema, {
    ...DEFAULT_EPISTEMIC_POLICY,
    ...(policyOrOverrides as Partial<EpistemicPolicy>),
  })
}

export function resolveRunPolicy(
  overrides?: Omit<Partial<RunPolicy>, 'epistemic'> & { epistemic?: Partial<EpistemicPolicy> },
): RunPolicy {
  if (!overrides)
    return { ...DEFAULT_RUN_POLICY }
  const { epistemic, ...rest } = overrides
  return v.parse(RunPolicySchema, {
    ...DEFAULT_RUN_POLICY,
    ...rest,
    ...(epistemic !== undefined ? { epistemic: resolveEpistemicPolicy(epistemic) } : {}),
  })
}

/**
 * Default autonomous long-horizon campaign `RunPolicy` (`M13-1` §6.1):
 * - `knowledge: 'none'` (strictly blocks offline `GameKnowledgePack` leaks)
 * - `checkpoint: 'recovery'` (enables recovery checkpointing on bad-ends without free exploration save-scumming)
 * - `crossEpisodeMemory: 'read_write'` (persists verified local & proof-backed learnings)
 * - `epistemic.mode: 'on_impasse'` (permits autonomous web walkthrough search & online multimodal mentor on verified impasse)
 */
export function createAutonomousCampaignRunPolicy(
  overrides?: Omit<Partial<RunPolicy>, 'epistemic'> & { epistemic?: Partial<EpistemicPolicy> },
): RunPolicy {
  const defaultCampaignEpistemic: EpistemicPolicy = {
    mode: 'on_impasse',
    capabilities: ['epistemic.search', 'epistemic.consult'],
    maxConcurrentRequests: 1,
    allowVisualEvidence: true,
    persistVerifiedKnowledge: true,
  }
  return resolveRunPolicy({
    knowledge: 'none',
    checkpoint: 'recovery',
    crossEpisodeMemory: 'read_write',
    humanEscalation: 'off',
    campaign: {
      enabled: true,
      maxActions: 10_000,
    },
    ...overrides,
    epistemic: {
      ...defaultCampaignEpistemic,
      ...overrides?.epistemic,
    },
  })
}

export interface KnowledgeRuleEntry {
  ruleId: string
  keywords: string[]
  summary: string
  priority?: number
  scenarioIds?: string[]
}

export interface GameKnowledgePack {
  packId: string
  gameId: string
  version: string
  description?: string
  defaultIntent?: string
  consequenceOverrides?: Partial<ConsequenceLexicon['consequences']>
  rules: KnowledgeRuleEntry[]
}

export const KnowledgeRuleEntrySchema = v.object({
  ruleId: v.pipe(v.string(), v.minLength(1)),
  keywords: v.array(v.string()),
  summary: v.pipe(v.string(), v.minLength(1)),
  priority: v.optional(v.number()),
  scenarioIds: v.optional(v.array(v.string())),
})

export const GameKnowledgePackSchema = v.object({
  packId: v.pipe(v.string(), v.minLength(1)),
  gameId: v.pipe(v.string(), v.minLength(1)),
  version: v.pipe(v.string(), v.minLength(1)),
  description: v.optional(v.string()),
  defaultIntent: v.optional(v.string()),
  consequenceOverrides: v.optional(v.object({
    real_money: v.optional(v.array(v.string())),
    online_match: v.optional(v.array(v.string())),
    irreversible: v.optional(v.array(v.string())),
    reversible_nav: v.optional(v.array(v.string())),
  })),
  rules: v.array(KnowledgeRuleEntrySchema),
})

/**
 * Resolves the effective single-sentence objective intent without leaking walkthrough
 * knowledge when `runPolicy.knowledge === 'none'`. Preserves `profile.goal` untouched
 * for frozen historical `v1 / v2 / v2.1 / v2.2` replay compatibility.
 */
export function resolveEffectiveSessionGoal(params: {
  profile: GameValidationProfile
  knowledgePack?: GameKnowledgePack
  runPolicy: RunPolicy
  promptMode: PromptRenderMode
}): string {
  const { profile, knowledgePack, runPolicy, promptMode } = params
  if (isPromptModeV3OrNewer(promptMode)) {
    if (profile.intent && profile.intent.trim().length > 0)
      return profile.intent.trim()
    // `M13-1 F6`: Strictly require `runPolicy.knowledge === 'pack'` before reading `knowledgePack.defaultIntent`
    // so passing a `knowledgePack` object during a `knowledge: 'none'` benchmark leaks zero intent strings!
    if (
      runPolicy.knowledge === 'pack'
      && knowledgePack?.defaultIntent
      && knowledgePack.defaultIntent.trim().length > 0
    ) {
      return knowledgePack.defaultIntent.trim()
    }
  }
  return profile.goal
}

/**
 * Merges optional game-specific UI consequence overrides from a `GameKnowledgePack`
 * ONLY when `runPolicy.knowledge === 'pack'`.
 */
export function mergeConsequenceLexiconWithPack(
  base: ConsequenceLexicon,
  pack: GameKnowledgePack | undefined,
  runPolicy: RunPolicy,
): ConsequenceLexicon {
  if (runPolicy.knowledge !== 'pack' || !pack?.consequenceOverrides)
    return base
  const ov = pack.consequenceOverrides
  return {
    ...base,
    consequences: {
      real_money: [...new Set([...base.consequences.real_money, ...(ov.real_money ?? [])])],
      online_match: [...new Set([...base.consequences.online_match, ...(ov.online_match ?? [])])],
      irreversible: [...new Set([...base.consequences.irreversible, ...(ov.irreversible ?? [])])],
      reversible_nav: [...new Set([...base.consequences.reversible_nav, ...(ov.reversible_nav ?? [])])],
    },
  }
}

/**
 * Invariant `I5`: Retrieves top-K surface-relevant declarative rules from an external
 * `GameKnowledgePack` ONLY when `runPolicy.knowledge === 'pack'`. When `knowledge === 'none'`,
 * returns zero rules and an empty string so cold-start benchmarks stay 100% walkthrough-free.
 */
export function retrieveRelevantKnowledgeRules(params: {
  pack?: GameKnowledgePack
  runPolicy: RunPolicy
  observation: AtomicSurfaceObservation
  scenarioId?: string
  activeGoal?: string
  maxRules?: number
  maxChars?: number
}): {
  formattedBlock: string
  usedRuleIds: string[]
} {
  const { pack, runPolicy, observation, scenarioId, activeGoal } = params
  if (runPolicy.knowledge !== 'pack' || !pack || pack.rules.length === 0) {
    return {
      formattedBlock: '',
      usedRuleIds: [],
    }
  }

  const maxRules = params.maxRules ?? 4
  const maxChars = params.maxChars ?? 560
  const haystack = [
    observation.title ?? '',
    activeGoal ?? '',
    ...observation.elements.slice(0, 48).map(
      el => `${el.name} ${el.regionHint ?? ''} ${(el.containerBadgeDelta ?? []).join(' ')}`,
    ),
    ...observation.visibleTextBlocks.slice(0, 16).map(b => `${b.region} ${b.text}`),
  ]
    .join(' \n ')
    .toLowerCase()

  const scored: Array<{ rule: KnowledgeRuleEntry, score: number, idx: number }> = []
  for (let idx = 0; idx < pack.rules.length; idx++) {
    const rule = pack.rules[idx]!
    if (rule.scenarioIds && rule.scenarioIds.length > 0) {
      if (!scenarioId || !rule.scenarioIds.includes(scenarioId))
        continue
    }

    const cleanKeywords = rule.keywords.map(k => k.trim().toLowerCase()).filter(Boolean)
    let matchedCount = 0
    for (const kw of cleanKeywords) {
      if (haystack.includes(kw))
        matchedCount += 1
    }
    if (cleanKeywords.length > 0 && matchedCount === 0)
      continue

    const priorityScore = (rule.priority ?? 0) * 10
    const keywordScore = cleanKeywords.length === 0 ? 5 : matchedCount * 25
    const scenarioBonus = (rule.scenarioIds && scenarioId && rule.scenarioIds.includes(scenarioId)) ? 40 : 0
    scored.push({
      rule,
      score: priorityScore + keywordScore + scenarioBonus,
      idx,
    })
  }

  if (scored.length === 0) {
    return {
      formattedBlock: '',
      usedRuleIds: [],
    }
  }

  scored.sort((a, b) => (b.score - a.score) || (a.idx - b.idx))

  const lines: string[] = []
  const usedRuleIds: string[] = []
  let charUsed = 0
  for (const item of scored) {
    if (usedRuleIds.length >= maxRules)
      break
    const line = `  - [${item.rule.ruleId}] ${item.rule.summary.replace(/\s+/g, ' ').trim()}`
    if (lines.length > 0 && charUsed + line.length > maxChars)
      break
    lines.push(line)
    usedRuleIds.push(item.rule.ruleId)
    charUsed += line.length + 1
  }

  if (lines.length === 0) {
    return {
      formattedBlock: '',
      usedRuleIds: [],
    }
  }

  return {
    formattedBlock: `[Knowledge Pack: ${pack.packId}]\n${lines.join('\n')}`,
    usedRuleIds,
  }
}
