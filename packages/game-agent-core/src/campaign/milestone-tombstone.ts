import type { GenericEntityTableState } from '../memory/entity-table'
import type { SemanticPredicate, SemanticPredicateContext } from '../objectives/predicates'
import type { MilestoneTombstone, ObservableSignal } from './campaign-contracts'

import { computeGenericTextDigest } from '../contracts/surface'
import { normalizeCanonicalUnicodeEntitySlug } from '../memory/entity-table'
import { evaluateSemanticPredicate } from '../objectives/predicates'

export { normalizeCanonicalUnicodeEntitySlug }

const STEP_BOUND_OBJECTIVE_ID_RE = /\bauto-p[012]-[\w-]*-s\d+\b/gi

export const DEFAULT_PREREQ_STATE_VERSION = 'prereq-v0'

function normalizeFingerprintToken(raw: string): string {
  return raw
    .normalize('NFC')
    .replace(STEP_BOUND_OBJECTIVE_ID_RE, '')
    .trim()
    .toLowerCase()
    .replace(/\s+/g, ' ')
}

function canonicalizeEntityIdentitySlug(raw: string): string {
  return normalizeCanonicalUnicodeEntitySlug(normalizeFingerprintToken(raw))
}

export function normalizeSemanticSubjectSlug(raw: string): string {
  return canonicalizeEntityIdentitySlug(raw)
}

function looksLikeStructuredEntityIdentifier(raw: string): boolean {
  const trimmed = raw.trim()
  if (!trimmed || /\s/.test(trimmed))
    return false
  return /[_:/@#-]/.test(trimmed) || /\d/.test(trimmed)
}

function extractOrderedEntityIdentityTokens(
  raw: string,
  options?: { stripRequirementWrapper?: boolean },
): string[] {
  let cleaned = normalizeFingerprintToken(raw)
  if (!cleaned)
    return []
  if (options?.stripRequirementWrapper && !looksLikeStructuredEntityIdentifier(raw)) {
    let prev = ''
    while (cleaned !== prev) {
      prev = cleaned
      cleaned = cleaned
        .replace(/^(?:requires?|needs?|must(?:\s+have)?|have|hold|holding|has|obtain|acquire|collect|find|use|using|with)(?:\s+(?:the|a|an))?[\s:：]+/iu, '')
        .replace(/^(?:of|to|for|in|at|on|by|from)(?:\s+(?:the|a|an))?[\s:：]+/iu, '')
        .replace(/^(?:the|an)\s+/iu, '')
        .replace(/^(?:需要|必须|获取|持有|找到|拥有|使用|收集|出示|交付|携带)[\s:：]*/u, '')
        .replace(/[\s:：]*(?:才能开启|才能进入|方可进入|方可开启|才可开启|才可进入)+$/u, '')
        .trim()
    }
  }
  return cleaned.match(/[\p{L}\p{M}\p{N}]+/gu) ?? []
}

/**
 * Order-preserving, full Unicode token-sequence canonical entity-identity matcher (`M13-1-R5/R6 P1-07`):
 * - Preserves ALL Unicode scripts (`\p{L}\p{N}`: Latin, CJK, Kana, Hangul, Cyrillic, digits), so
 *   `'red_key_カナ'` !== `'red_key'`, `'red_key_碎片'` !== `'red_key'`, `'red_key_1'` !== `'red_key_2'`;
 * - Preserves leading `'a'` in structured IDs (`'a_key'` -> `['a', 'key']` !== `'key'`);
 * - Never falls back to `entityLabel` when `prerequisiteRaw` is a structured identifier (`_`, `-`, `:`, or digits)
 *   whose tokens disagree with `entityKey` (blocking cross-entity display-label collisions!);
 * - Strips natural-language requirement wrappers (`'Requires the Astral Key'` -> `'astral_key'`,
 *   `'需要星界钥匙才能开启'` -> `'星界钥匙'`) ONLY on unstructured natural-language `prerequisiteRaw`.
 */
export function canonicalEntityMatchesPrerequisite(
  prerequisiteRaw: string,
  entityKey: string,
  entityLabel?: string,
): boolean {
  const isStructuredReq = looksLikeStructuredEntityIdentifier(prerequisiteRaw)
  const reqExactTokens = extractOrderedEntityIdentityTokens(prerequisiteRaw, { stripRequirementWrapper: false })
  const reqStrippedTokens = isStructuredReq
    ? reqExactTokens
    : extractOrderedEntityIdentityTokens(prerequisiteRaw, { stripRequirementWrapper: true })
  const reqExactJoined = reqExactTokens.join('_')
  const reqStrippedJoined = reqStrippedTokens.join('_')
  if (reqExactJoined.length < 1 && reqStrippedJoined.length < 1)
    return false

  const entKeyTokens = extractOrderedEntityIdentityTokens(entityKey, { stripRequirementWrapper: false })
  const entKeyJoined = entKeyTokens.join('_')
  if (entKeyJoined.length >= 1) {
    if (reqExactJoined.length >= 1 && reqExactJoined === entKeyJoined)
      return true
    if (!isStructuredReq && reqStrippedJoined.length >= 1 && reqStrippedJoined === entKeyJoined)
      return true
  }

  if (!isStructuredReq && entityLabel && entityLabel.trim().length > 0) {
    const entLabelTokens = extractOrderedEntityIdentityTokens(entityLabel, { stripRequirementWrapper: false })
    const entLabelJoined = entLabelTokens.join('_')
    if (entLabelJoined.length >= 1) {
      if (reqExactJoined.length >= 1 && reqExactJoined === entLabelJoined)
        return true
      if (reqStrippedJoined.length >= 1 && reqStrippedJoined === entLabelJoined)
        return true
    }
  }
  return false
}

export function computeCanonicalPredicateEffectId(predicate: SemanticPredicate): string {
  return `eff:${computeGenericTextDigest(JSON.stringify(predicate)).replace(/^rev-/, '')}`
}

export function computeCanonicalLeadTombstoneIdentity(lead: {
  kind: string
  title: string
  subjectId?: string
  targetSceneHint?: string
}): {
  subjectFingerprint: string
  subjectEntityId: string
} {
  const baseSubject = canonicalizeEntityIdentitySlug(
    lead.subjectId?.trim() || lead.targetSceneHint?.trim() || lead.title,
  ) || 'lead_subject'
  return {
    subjectFingerprint: `lead_subj:${lead.kind.trim().toLowerCase()}:${baseSubject}`,
    subjectEntityId: baseSubject,
  }
}

function extractEntityIdFromActionSignature(actionSignature: string): string {
  const cleaned = normalizeFingerprintToken(actionSignature)
    .replace(/^(?:click|dblclick|hover|focus|type|select|press_key|interact|talk|speak|use|open|inspect|examine)[\s:_-]+/iu, '')
    .trim()
  return canonicalizeEntityIdentitySlug(cleaned) || canonicalizeEntityIdentitySlug(actionSignature) || 'act_target'
}

export function computeCanonicalEntityEffectTombstoneIdentity(params: {
  subjectEntityId: string
  effectId: string
}): {
  subjectFingerprint: string
  effectFingerprint: string
  subjectEntityId: string
} {
  const entitySlug = canonicalizeEntityIdentitySlug(params.subjectEntityId) || 'entity'
  const normEffect = normalizeFingerprintToken(params.effectId) || `effect:${entitySlug}`
  return {
    subjectFingerprint: `entity_subj:${entitySlug}`,
    effectFingerprint: normEffect,
    subjectEntityId: entitySlug,
  }
}

export function computeCanonicalInteractionTombstoneIdentity(
  sceneKey: string,
  actionSignature: string,
  options?: {
    subjectEntityId?: string
    effectId?: string
  },
): {
  subjectFingerprint: string
  effectFingerprint: string
  subjectEntityId: string
  normalizedActionSignature: string
} {
  const normScene = normalizeFingerprintToken(sceneKey) || 'scene'
  const normAct = normalizeFingerprintToken(actionSignature) || 'act'
  const resolvedEntityId = options?.subjectEntityId?.trim()
    ? canonicalizeEntityIdentitySlug(options.subjectEntityId)
    : extractEntityIdFromActionSignature(actionSignature)
  const resolvedEffectId = options?.effectId?.trim()
    ? normalizeFingerprintToken(options.effectId)
    : `interact_effect:${normScene}::${resolvedEntityId}`
  return {
    subjectFingerprint: `entity_subj:${resolvedEntityId}`,
    effectFingerprint: resolvedEffectId,
    subjectEntityId: resolvedEntityId,
    normalizedActionSignature: normAct,
  }
}

function normalizeOptionSignature(raw: string): string {
  return raw
    .normalize('NFC')
    .trim()
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .slice(0, 120)
}

/**
 * Computes a deterministic, step-number-free semantic tombstone key from
 * `subjectFingerprint + effectFingerprint + prereqStateVersion` (`M13-1` §4.4).
 * Strips any step-bound `auto-p*-s<step>` objective IDs so revisiting the same
 * room/NPC on step 200 matches a tombstone recorded on step 25.
 */
export function computeMilestoneTombstoneKey(params: {
  subjectFingerprint: string
  effectFingerprint: string
  prereqStateVersion?: string
}): string {
  const subj = normalizeFingerprintToken(params.subjectFingerprint)
  const eff = normalizeFingerprintToken(params.effectFingerprint)
  const ver = normalizeFingerprintToken(params.prereqStateVersion ?? DEFAULT_PREREQ_STATE_VERSION) || DEFAULT_PREREQ_STATE_VERSION
  if (!subj || !eff)
    throw new Error('MilestoneTombstone requires non-empty subjectFingerprint and effectFingerprint.')
  const digest = computeGenericTextDigest(`${subj}|${eff}|${ver}`).replace(/^rev-/, '')
  const prefix = subj.replace(/[^\p{L}\p{N}-]+/gu, '-').replace(/^-+|-+$/g, '').slice(0, 32) || 'subject'
  return `tomb:${prefix}:${ver.slice(0, 24)}:${digest}`
}

/**
 * Derives a compact deterministic prerequisite-state version digest ONLY from entities
 * causally referenced in `relevantKeys` (`M13-1-R2 P1-07` & `P2-01`).
 *
 * Invariant: Unrelated inventory changes during healing/resupply (e.g. acquiring potions or coins)
 * NEVER change `prereqStateVersion` and can NEVER lift an active `MilestoneTombstone`!
 */
export function computePrerequisiteStateVersion(
  entityTable?: GenericEntityTableState,
  relevantKeys?: readonly string[],
): string {
  if (!entityTable || !relevantKeys || relevantKeys.length === 0)
    return DEFAULT_PREREQ_STATE_VERSION

  const cleanRelevant = relevantKeys
    .map(k => k.trim())
    .filter(k => k.length >= 1)
  if (cleanRelevant.length === 0)
    return DEFAULT_PREREQ_STATE_VERSION

  const activePairs: string[] = []
  for (const rec of Object.values(entityTable.entities)) {
    if (rec.attrs.held === false || rec.attrs.unlocked === false || rec.attrs.active === false)
      continue
    if (!cleanRelevant.some(req => canonicalEntityMatchesPrerequisite(req, rec.entityKey, rec.label)))
      continue
    const normKey = normalizeFingerprintToken(rec.entityKey)
    activePairs.push(`${normKey}:${String(rec.attrs.held ?? rec.attrs.unlocked ?? rec.attrs.stage ?? true)}`)
  }
  if (activePairs.length === 0)
    return DEFAULT_PREREQ_STATE_VERSION
  activePairs.sort()
  return `prereq-${computeGenericTextDigest(activePairs.join('|')).replace(/^rev-/, '')}`
}

export function createMilestoneTombstone(params: {
  milestoneId: string
  scope?: 'timeline' | 'campaign'
  timelineEpoch: number
  subjectFingerprint: string
  effectFingerprint: string
  subjectSceneKey?: string
  subjectEntityId?: string
  prereqStateVersion?: string
  baselineOptionSignatures?: readonly string[]
  baselineOptionsKnown?: boolean
  associatedActionSignatures?: readonly string[]
  verifiedAtStep: number
  evidenceRefs?: readonly string[]
  reactivationConditions?: readonly ObservableSignal[]
}): MilestoneTombstone {
  const prereqStateVersion = normalizeFingerprintToken(params.prereqStateVersion ?? DEFAULT_PREREQ_STATE_VERSION) || DEFAULT_PREREQ_STATE_VERSION
  const subjectFingerprint = normalizeFingerprintToken(params.subjectFingerprint)
  const effectFingerprint = normalizeFingerprintToken(params.effectFingerprint)
  const subjectSceneKey = params.subjectSceneKey ? normalizeFingerprintToken(params.subjectSceneKey) : undefined
  const subjectEntityId = params.subjectEntityId ? canonicalizeEntityIdentitySlug(params.subjectEntityId) : undefined
  const semanticKey = computeMilestoneTombstoneKey({
    subjectFingerprint,
    effectFingerprint,
    prereqStateVersion,
  })
  const baselineOptionsKnown = params.baselineOptionsKnown ?? (params.baselineOptionSignatures !== undefined)
  const baselineOptionSignatures = [...new Set(
    (params.baselineOptionSignatures ?? [])
      .map(normalizeOptionSignature)
      .filter(Boolean),
  )].slice(0, 48)
  const associatedActionSignatures = [...new Set(
    (params.associatedActionSignatures ?? [])
      .map(normalizeFingerprintToken)
      .filter(Boolean),
  )].slice(0, 32)

  return {
    semanticKey,
    milestoneId: params.milestoneId.trim(),
    scope: params.scope ?? 'timeline',
    timelineEpoch: params.timelineEpoch,
    subjectFingerprint,
    effectFingerprint,
    ...(subjectSceneKey ? { subjectSceneKey } : {}),
    ...(subjectEntityId ? { subjectEntityId } : {}),
    prereqStateVersion,
    baselineOptionSignatures,
    baselineOptionsKnown,
    ...(associatedActionSignatures.length > 0 ? { associatedActionSignatures } : {}),
    verifiedAtStep: params.verifiedAtStep,
    evidenceRefs: [...(params.evidenceRefs ?? [])].slice(0, 64),
    reactivationConditions: structuredClone([...(params.reactivationConditions ?? [])]).slice(0, 16),
  }
}

export function upsertMilestoneTombstone(
  ledger: readonly MilestoneTombstone[],
  tombstone: MilestoneTombstone,
): MilestoneTombstone[] {
  const filtered = ledger.filter(item => item.semanticKey !== tombstone.semanticKey)
  return [...filtered, structuredClone(tombstone)]
}

function isObservableSignalSatisfiedForReactivation(
  signal: ObservableSignal,
  ctx?: {
    predicateContext?: SemanticPredicateContext
    unlockedCapabilities?: ReadonlySet<string>
    resourceDeltas?: Readonly<Record<string, number>>
    verifiedTransitionFingerprints?: ReadonlySet<string>
  },
): boolean {
  if (!ctx)
    return false
  switch (signal.kind) {
    case 'predicate_became_true':
      return ctx.predicateContext
        ? evaluateSemanticPredicate(signal.predicate, ctx.predicateContext).satisfied
        : false
    case 'capability_unlocked':
      return Boolean(ctx.unlockedCapabilities?.has(normalizeFingerprintToken(signal.capabilityKey)))
    case 'resource_delta': {
      const delta = ctx.resourceDeltas?.[signal.channelId]
      return typeof delta === 'number' && delta >= signal.minimumDelta
    }
    case 'verified_transition':
      return Boolean(ctx.verifiedTransitionFingerprints?.has(normalizeFingerprintToken(signal.targetFingerprint)))
  }
}

export interface TombstoneSuppressionEvaluation {
  suppressed: boolean
  matchedSemanticKey?: string
  reactivatedReason?:
    | 'effect_missing_after_rollback'
    | 'novel_dialogue_option'
    | 'reactivation_signal_satisfied'
}

/**
 * Evaluates whether a candidate lead / NPC / room interaction is suppressed by an active
 * `MilestoneTombstone` (`M13-1` §4.4):
 * - Simply returning to the same room/map after healing/resupply or seeing the same dialogue
 *   remains **suppressed (`suppressed: true`)**.
 * - Reactivates (`suppressed: false`) ONLY when:
 *   1. Completed effect disappeared (e.g. after save rollback: `effectStillPresent === false`);
 *   2. A genuinely new actionable dialogue/choice option appeared compared to `baselineOptionSignatures`;
 *   3. An explicit `reactivationConditions` signal (e.g. new downstream deliverable / chapter state) is satisfied.
 */
export function evaluateMilestoneTombstoneSuppression(params: {
  tombstones: readonly MilestoneTombstone[]
  subjectFingerprint: string
  effectFingerprint?: string
  currentSceneKey?: string
  currentSubjectEntityId?: string
  prereqStateVersion?: string
  currentOptionSignatures?: readonly string[]
  currentOptionsBySubjectEntityId?: Readonly<Record<string, readonly string[]>>
  effectStillPresent?: boolean
  signalContext?: {
    predicateContext?: SemanticPredicateContext
    unlockedCapabilities?: ReadonlySet<string>
    resourceDeltas?: Readonly<Record<string, number>>
    verifiedTransitionFingerprints?: ReadonlySet<string>
  }
}): TombstoneSuppressionEvaluation {
  const normSubj = normalizeFingerprintToken(params.subjectFingerprint)
  const normCurrentEntity = params.currentSubjectEntityId ? canonicalizeEntityIdentitySlug(params.currentSubjectEntityId) : undefined
  if (!normSubj && !normCurrentEntity)
    return { suppressed: false }
  const normEff = params.effectFingerprint ? normalizeFingerprintToken(params.effectFingerprint) : undefined
  const normPrereq = params.prereqStateVersion ? normalizeFingerprintToken(params.prereqStateVersion) : undefined

  // `M13-1-R5/R6 P1-06`: Unify tombstone lookup around `(subjectEntityId / subjectFingerprint, effectFingerprint)`.
  // When `effectFingerprint` is omitted, ONLY match whole-scene exhaustion tombstones (`scene_exhausted*`),
  // NEVER widening to an arbitrary effect on that subject!
  const candidates = params.tombstones.filter((t) => {
    if (normPrereq && t.prereqStateVersion && t.prereqStateVersion !== normPrereq)
      return false
    const subjectMatches = (normSubj.length > 0 && t.subjectFingerprint === normSubj)
      || Boolean(
        normCurrentEntity
        && t.subjectEntityId
        && canonicalizeEntityIdentitySlug(t.subjectEntityId) === normCurrentEntity,
      )
    if (!subjectMatches)
      return false
    if (normEff !== undefined)
      return t.effectFingerprint === normEff
    return t.effectFingerprint.startsWith('scene_exhausted')
  })

  if (candidates.length === 0)
    return { suppressed: false }

  const matched = candidates[candidates.length - 1]!

  if (params.effectStillPresent === false) {
    return {
      suppressed: false,
      matchedSemanticKey: matched.semanticKey,
      reactivatedReason: 'effect_missing_after_rollback',
    }
  }

  const normCurrentScene = params.currentSceneKey ? normalizeFingerprintToken(params.currentSceneKey) : undefined
  const sameSubjectScene = !matched.subjectSceneKey
    || (normCurrentScene !== undefined && normCurrentScene === matched.subjectSceneKey)
  // `M13-1-R5/R6 P1-07`: Resolve dialogue options strictly attributed to `matched.subjectEntityId`!
  let subjectBoundOptions: readonly string[] | undefined
  const matchedEntitySlug = matched.subjectEntityId ? canonicalizeEntityIdentitySlug(matched.subjectEntityId) : undefined
  if (matchedEntitySlug) {
    if (params.currentOptionsBySubjectEntityId) {
      subjectBoundOptions = params.currentOptionsBySubjectEntityId[matchedEntitySlug]
        ?? params.currentOptionsBySubjectEntityId[matched.subjectEntityId!]
    }
    else if (normCurrentEntity !== undefined && normCurrentEntity === matchedEntitySlug) {
      subjectBoundOptions = params.currentOptionSignatures
    }
  }
  else {
    subjectBoundOptions = params.currentOptionSignatures
  }

  // `M13-1-R7 P1-07`: Never treat `baselineOptionsKnown: false` + `[]` as a known empty baseline!
  const hasKnownBaseline = matched.baselineOptionsKnown === true
    || (matched.baselineOptionsKnown === undefined && matched.baselineOptionSignatures.length > 0)
  if (
    sameSubjectScene
    && hasKnownBaseline
    && subjectBoundOptions
    && subjectBoundOptions.length > 0
  ) {
    const baseSet = new Set(matched.baselineOptionSignatures)
    const hasNovelOption = subjectBoundOptions
      .map(normalizeOptionSignature)
      .some(opt => opt.length > 0 && !baseSet.has(opt))
    if (hasNovelOption) {
      return {
        suppressed: false,
        matchedSemanticKey: matched.semanticKey,
        reactivatedReason: 'novel_dialogue_option',
      }
    }
  }

  if (
    matched.reactivationConditions.length > 0
    && matched.reactivationConditions.some(sig => isObservableSignalSatisfiedForReactivation(sig, params.signalContext))
  ) {
    return {
      suppressed: false,
      matchedSemanticKey: matched.semanticKey,
      reactivatedReason: 'reactivation_signal_satisfied',
    }
  }

  return {
    suppressed: true,
    matchedSemanticKey: matched.semanticKey,
  }
}

/**
 * Restores worldline tombstones on checkpoint rollback:
 * - `'timeline'`-scoped tombstones roll back strictly to the checkpoint's snapshot;
 * - `'campaign'`-scoped tombstones persist across rollbacks ONLY if explicitly scoped as campaign invariants.
 */
export function rollbackTombstonesToCheckpoint(params: {
  currentTombstones: readonly MilestoneTombstone[]
  checkpointTombstones: readonly MilestoneTombstone[]
}): MilestoneTombstone[] {
  const restored = params.checkpointTombstones.map(t => structuredClone(t))
  const seenKeys = new Set(restored.map(t => t.semanticKey))
  for (const item of params.currentTombstones) {
    if (item.scope === 'campaign' && !seenKeys.has(item.semanticKey)) {
      seenKeys.add(item.semanticKey)
      restored.push(structuredClone(item))
    }
  }
  return restored
}
