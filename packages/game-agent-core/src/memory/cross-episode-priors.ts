import type {
  AtomicSurfaceObservation,
  AtomicUiAction,
} from '../contracts/surface'

import * as v from 'valibot'

import { computeGenericTextDigest } from '../contracts/surface'
import { containsEphemeralSessionToken } from './memory-scopes'

export const ALLOWED_PRIOR_KINDS = [
  'dead_end_choice_trap',
  'verified_ui_affordance',
  'tempo_or_resource_rule',
] as const

export type CrossEpisodePriorKind = (typeof ALLOWED_PRIOR_KINDS)[number]

export const ALLOWED_PRIOR_POLARITIES = ['avoid', 'prefer'] as const

export type CrossEpisodePriorPolarity = (typeof ALLOWED_PRIOR_POLARITIES)[number]

export type CrossEpisodeMemoryMode = 'off' | 'read-only' | 'read-write'

export const ALLOWED_CONTROL_ROLES = [
  'button',
  'option',
  'tab',
  'icon',
  'dialog',
  'input',
  'grid_cell',
  'card',
  'menu',
  'toggle',
  'unknown',
] as const

export type CrossEpisodeControlRole = (typeof ALLOWED_CONTROL_ROLES)[number]

export const ALLOWED_RISK_TAGS = [
  'dead_end',
  'bad_end',
  'modal_trap',
  'zero_resource_stall',
  'early_turn_end',
  'breach_leak',
  'irreversible',
  'navigation_escape',
  'verified_dismiss',
  'none',
] as const

export type CrossEpisodeRiskTag = (typeof ALLOWED_RISK_TAGS)[number]

export const ALLOWED_CONSEQUENCES = [
  'bad_end',
  'softlock',
  'deadlock',
  'breach_loss',
  'resource_stall',
  'turn_wasted',
  'modal_dismissed',
  'state_advanced',
  'tempo_stabilized',
  'none',
] as const

export type CrossEpisodeConsequence = (typeof ALLOWED_CONSEQUENCES)[number]

export interface CrossEpisodePriorEntry {
  priorId: string
  kind: CrossEpisodePriorKind
  polarity: CrossEpisodePriorPolarity
  sceneSignature: string
  actionKey: string
  summary: string
  controlRole: CrossEpisodeControlRole
  riskTag: CrossEpisodeRiskTag
  consequence: CrossEpisodeConsequence
  confidence: number
  avoidanceWeight?: number
  cooldownEpisodes?: number
  confirmations: number
  contradictions: number
  lastVerifiedEpisode: number
  lastVerifiedStep: number
  updatedAt: string
}

export interface CrossEpisodePriorLedger {
  schemaVersion: 'cross-episode-priors.v1'
  domainScopeId: string
  episodeCount: number
  maxPriors: number
  updatedAt: string
  priors: CrossEpisodePriorEntry[]
}

export interface PriorSummarySanitizationResult {
  accepted: boolean
  sanitized: string
  rejectedReason?: string
}

export interface CrossEpisodePriorCandidate {
  kind: CrossEpisodePriorKind
  polarity?: CrossEpisodePriorPolarity
  sceneSignature: string
  actionKey: string
  summary?: string
  controlRole?: string
  riskTag?: string
  consequence?: string
  confidence?: number
  avoidanceWeight?: number
  cooldownEpisodes?: number
  uiChangedCount?: number
  stepIndex?: number
}

export interface CrossEpisodePositiveTransition {
  sceneSignature: string
  actionKey: string
  stepIndex?: number
  advancedProgress?: boolean
}

export interface CrossEpisodeDistillationInput {
  episodeIndex?: number
  outcome: 'win' | 'loss' | 'bad_end' | 'deadlock' | 'restored_branch' | 'ongoing'
  candidates?: readonly CrossEpisodePriorCandidate[]
  positiveTransitions?: readonly CrossEpisodePositiveTransition[]
  nowIso?: string
}

export interface CrossEpisodePriorWriteResult {
  ledger: CrossEpisodePriorLedger
  accepted: boolean
  status:
    | 'inserted'
    | 'merged'
    | 'rejected_narrative_quarantine'
    | 'rejected_ephemeral_token'
    | 'rejected_untrusted_field'
    | 'rejected_invalid_input'
    | 'skipped_mode_gate'
  priorId?: string
  rejectedReason?: string
}

export interface CrossEpisodePriorPromptResult {
  promptBlock: string
  selectedPriors: CrossEpisodePriorEntry[]
  charCount: number
}

export interface CrossEpisodeContradictionResult {
  ledger: CrossEpisodePriorLedger
  decayedPriorIds: string[]
  evictedPriorIds: string[]
}

export interface CrossEpisodeDeserializeResult {
  ok: boolean
  ledger: CrossEpisodePriorLedger
  droppedEntriesCount: number
  error?: string
}

export const HARD_MAX_ADVISORY_CHARS = 480
export const HARD_MAX_DESERIALIZED_PRIORS = 256
export const MAX_SCENE_SIGNATURE_LEN = 96
export const MAX_ACTION_KEY_LEN = 40

const DEFAULT_MAX_PRIORS = 32
const DEFAULT_MIN_CONFIDENCE = 0.35
const DEFAULT_EVICTION_THRESHOLD = 0.25
const MAX_SUMMARY_CHARS = 140
const MAX_RAW_JSON_BYTES = 256 * 1024

const PRIOR_KIND_SET = new Set<string>(ALLOWED_PRIOR_KINDS)
const PRIOR_POLARITY_SET = new Set<string>(ALLOWED_PRIOR_POLARITIES)
const CONTROL_ROLE_SET = new Set<string>(ALLOWED_CONTROL_ROLES)
const RISK_TAG_SET = new Set<string>(ALLOWED_RISK_TAGS)
const CONSEQUENCE_SET = new Set<string>(ALLOWED_CONSEQUENCES)

function isAllowedPriorKind(raw: unknown): raw is CrossEpisodePriorKind {
  return typeof raw === 'string' && PRIOR_KIND_SET.has(raw)
}

function validateExplicitPolarity(
  raw: unknown,
): { ok: true, value: CrossEpisodePriorPolarity | undefined } | { ok: false, reason: string } {
  if (raw === undefined)
    return { ok: true, value: undefined }
  if (typeof raw !== 'string' || !PRIOR_POLARITY_SET.has(raw))
    return { ok: false, reason: 'untrusted_polarity' }
  return { ok: true, value: raw as CrossEpisodePriorPolarity }
}

// Strict ephemeral UI element / session ID patterns (`P0-1`)
const EPHEMERAL_ELEMENT_ID_RE = /(?:^|[^a-z0-9])(?:[de]\d+|ov\d+|elem[-_]?\d+|place-\d{3,}|(?:domscope-)?rev-[0-9a-f]{8})(?=$|[^a-z0-9])/i

// Strict structured key patterns (`P0-1`, `P0-2`, `M12-2.1 P1-05`):
// Closed structural verb + slot grammar — completely blocks smuggling narrative tokens inside underscores,
// while explicitly permitting deterministic structural scene hash signatures (`domscope-rev-<hex8>`, `scene-rev-<hex8>`, `<mode>:<dlg>:n<k>:sig-<hex8>`).
const VALID_SCENE_SIGNATURE_RE = /^(?:\*|[a-z0-9][a-z0-9_.:/-]{0,95})$/
// `M12-2.2 P1-N01` + `M12-2.3 P1-N04`: Strictly enumerate legal deterministic scope prefixes (`domscope-rev-*`, `scene-rev-*`,
// and `(dom|mixed|pixel):(dlg|stage):n<count>:sig-<hex8>`) so ephemeral or arbitrary prefixes like `e42:dlg:n2:sig-deadbeef`
// and `foo:dlg:n2:sig-deadbeef` are 100% rejected while preserving `'stage'` historical prior compatibility.
const DETERMINISTIC_SCENE_SCOPE_RE = /^(?:domscope|scene)-rev-[0-9a-f]{8}$|^(?:dom|mixed|pixel):(?:dlg|stage):n\d{1,2}:sig-[0-9a-f]{8}$/
const STRUCTURAL_SCOPE_GRAMMAR_LIKE_RE = /(?:^|[:/-])sig-[0-9a-f]{4,}\b|:(?:dlg|nodlg|stage):n\d+\b|-rev-[0-9a-f]{6,}\b/
const VALID_ACTION_KEY_RE = /^(?:click|select|press|deploy|toggle|scroll|dismiss|wait|confirm|cancel):(?:option#\d{1,3}|choice#\d{1,3}|tab#\d{1,3}|card#\d{1,3}|slot#\d{1,3}|item#\d{1,3}|button#\d{1,3}|grid-r\d{1,2}c\d{1,2}|xy-\d{1,4}-\d{1,4}|top-left-icon|top-right-close|top-right-icon|bottom-left-icon|bottom-right-icon|panel-close|modal-close|dialog-advance|escape|enter|space|tab|up|down|left|right|key-[a-z0-9]|pause-toggle|speed-toggle|skill-trigger|end-turn|primary-confirm|secondary-cancel)$/
const SAFE_ASCII_PROCEDURAL_SUMMARY_RE = /^[\w\s.,/:#()=+-]{1,140}$/

const CONTROL_CHAR_RE = /[\u0000-\u001F\u007F]/g
const QUOTE_OR_DIALOGUE_PUNCT_RE = /["'“”‘’「」『』【】：]|:\s/
const NON_ASCII_RE = /[^\u0020-\u007E]/
const MULTI_LINE_RE = /[\r\n]/
const SENTENCE_TERMINATOR_RE = /[.!?]+/g
const NARRATIVE_PLOT_WORD_RE = /\b(?:says|said|told|whispers|whispered|killer|culprit|murderer|betrayed|mastermind|secret|dialogue|spoiler)\b/i
// `P1-02`: Strict ISO-8601 timestamp grammar preventing narrative smuggling via timestamp fields
const ISO_8601_TIMESTAMP_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/

function isValidIsoTimestamp(raw: unknown): raw is string {
  return typeof raw === 'string' && ISO_8601_TIMESTAMP_RE.test(raw) && Number.isFinite(Date.parse(raw))
}

function normalizeIsoTimestamp(raw: unknown): string {
  if (typeof raw === 'string') {
    const trimmed = raw.trim()
    if (isValidIsoTimestamp(trimmed))
      return trimmed
  }
  return new Date().toISOString()
}

const IsoTimestampSchema = v.pipe(
  v.string(),
  v.regex(ISO_8601_TIMESTAMP_RE),
  v.check(val => Number.isFinite(Date.parse(val)), 'Timestamp must be a valid ISO-8601 date.'),
)

export const CrossEpisodePriorEntrySchema = v.object({
  priorId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  kind: v.picklist(['dead_end_choice_trap', 'verified_ui_affordance', 'tempo_or_resource_rule']),
  polarity: v.optional(v.picklist(['avoid', 'prefer'])),
  sceneSignature: v.pipe(v.string(), v.minLength(1), v.maxLength(MAX_SCENE_SIGNATURE_LEN)),
  actionKey: v.pipe(v.string(), v.minLength(1), v.maxLength(MAX_ACTION_KEY_LEN)),
  summary: v.pipe(v.string(), v.minLength(1), v.maxLength(MAX_SUMMARY_CHARS)),
  controlRole: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(40))),
  riskTag: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(40))),
  consequence: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(40))),
  confidence: v.pipe(v.number(), v.minValue(0), v.maxValue(1)),
  avoidanceWeight: v.optional(v.pipe(v.number(), v.minValue(0), v.maxValue(1))),
  cooldownEpisodes: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(64))),
  confirmations: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100_000)),
  contradictions: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(100_000)),
  lastVerifiedEpisode: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(1_000_000)),
  lastVerifiedStep: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(10_000_000)),
  updatedAt: IsoTimestampSchema,
})

export const CrossEpisodePriorLedgerSchema = v.object({
  schemaVersion: v.literal('cross-episode-priors.v1'),
  domainScopeId: v.pipe(v.string(), v.minLength(1), v.maxLength(120)),
  episodeCount: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(1_000_000)),
  maxPriors: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(HARD_MAX_DESERIALIZED_PRIORS)),
  updatedAt: IsoTimestampSchema,
  priors: v.pipe(v.array(CrossEpisodePriorEntrySchema), v.maxLength(HARD_MAX_DESERIALIZED_PRIORS)),
})

function hasEphemeralIdentifier(text: string): boolean {
  return containsEphemeralSessionToken(text) || EPHEMERAL_ELEMENT_ID_RE.test(text)
}

function clamp01(value: number, fallback = 0): number {
  if (typeof value !== 'number' || !Number.isFinite(value))
    return fallback
  return Math.max(0, Math.min(1, Number(value.toFixed(4))))
}

function clampNonNegativeInt(value: number | undefined, fallback: number, maxVal = 1_000_000): number {
  if (typeof value !== 'number' || !Number.isFinite(value))
    return fallback
  return Math.max(0, Math.min(maxVal, Math.trunc(value)))
}

/**
 * Canonicalizes `domainScopeId` (`P1-B`): when > 120 chars, appends a deterministic
 * 64-bit hex digest of the FULL unclipped string (`prefix(103) + '#' + hex(16) === 120`)
 * so scopes differing after char 120 NEVER collide on `expectedDomainScopeId`.
 */
function normalizeDomainScopeId(raw: string): string {
  const cleaned = raw
    .replace(CONTROL_CHAR_RE, ' ')
    .replace(/\s+/g, '-')
    .trim()
    .toLowerCase()
  if (!cleaned)
    return 'generic-scope'
  if (cleaned.length <= 120)
    return cleaned
  const h1 = computeGenericTextDigest(`a|${cleaned}`).slice(4)
  const h2 = computeGenericTextDigest(`b|${cleaned}`).slice(4)
  return `${cleaned.slice(0, 103)}#${h1}${h2}`
}

/**
 * Shared wildcard scene-matching predicate (`P1-C`) used identically by both
 * counter-evidence decay and same-episode positive/win trap suppression.
 */
function doesPriorSceneMatchTarget(priorSceneSignature: string, targetSceneSignature: string): boolean {
  return priorSceneSignature === targetSceneSignature || priorSceneSignature === '*'
}

/**
 * Single canonical normalizer for `sceneSignature` used identically across write,
 * `priorId` hashing, deserialization, and positive counter-evidence lookup (`P0-2`).
 */
export function normalizeSceneSignature(raw: unknown): string | undefined {
  if (typeof raw !== 'string')
    return undefined
  const trimmed = raw.trim().toLowerCase()
  if (!trimmed || trimmed.length > MAX_SCENE_SIGNATURE_LEN)
    return undefined
  if (!VALID_SCENE_SIGNATURE_RE.test(trimmed))
    return undefined
  if (DETERMINISTIC_SCENE_SCOPE_RE.test(trimmed))
    return trimmed
  if (STRUCTURAL_SCOPE_GRAMMAR_LIKE_RE.test(trimmed))
    return undefined
  if (hasEphemeralIdentifier(trimmed))
    return undefined
  return trimmed
}

/**
 * Single canonical normalizer for `actionKey` (`P0-1`, `P0-2`):
 * strictly enforces structured `verb:slot` ASCII format (`<= 40` chars), rejecting
 * quotes, prose, CJK dialogue, whitespace, and ephemeral element IDs.
 */
export function normalizeActionKey(raw: unknown): string | undefined {
  if (typeof raw !== 'string')
    return undefined
  const trimmed = raw.trim().toLowerCase()
  if (!trimmed || trimmed.length > MAX_ACTION_KEY_LEN)
    return undefined
  if (!VALID_ACTION_KEY_RE.test(trimmed))
    return undefined
  if (hasEphemeralIdentifier(trimmed))
    return undefined
  return trimmed
}

function validateControlRole(raw: unknown): { ok: true, value: CrossEpisodeControlRole } | { ok: false, reason: string } {
  if (raw === undefined || raw === null || raw === '')
    return { ok: true, value: 'unknown' }
  if (typeof raw !== 'string')
    return { ok: false, reason: 'invalid_control_role_type' }
  const normalized = raw.trim().toLowerCase()
  if (hasEphemeralIdentifier(normalized) || !CONTROL_ROLE_SET.has(normalized))
    return { ok: false, reason: 'untrusted_control_role' }
  return { ok: true, value: normalized as CrossEpisodeControlRole }
}

function validateRiskTag(raw: unknown): { ok: true, value: CrossEpisodeRiskTag } | { ok: false, reason: string } {
  if (raw === undefined || raw === null || raw === '')
    return { ok: true, value: 'none' }
  if (typeof raw !== 'string')
    return { ok: false, reason: 'invalid_risk_tag_type' }
  const normalized = raw.trim().toLowerCase()
  if (hasEphemeralIdentifier(normalized) || !RISK_TAG_SET.has(normalized))
    return { ok: false, reason: 'untrusted_risk_tag' }
  return { ok: true, value: normalized as CrossEpisodeRiskTag }
}

function validateConsequence(raw: unknown): { ok: true, value: CrossEpisodeConsequence } | { ok: false, reason: string } {
  if (raw === undefined || raw === null || raw === '')
    return { ok: true, value: 'none' }
  if (typeof raw !== 'string')
    return { ok: false, reason: 'invalid_consequence_type' }
  const normalized = raw.trim().toLowerCase()
  if (hasEphemeralIdentifier(normalized) || !CONSEQUENCE_SET.has(normalized))
    return { ok: false, reason: 'untrusted_consequence' }
  return { ok: true, value: normalized as CrossEpisodeConsequence }
}

function resolvePriorPolarity(
  kind: CrossEpisodePriorKind,
  explicitPolarity: CrossEpisodePriorPolarity | undefined,
  riskTag: CrossEpisodeRiskTag,
): CrossEpisodePriorPolarity {
  if (kind === 'dead_end_choice_trap')
    return 'avoid'
  if (kind === 'verified_ui_affordance')
    return 'prefer'
  if (explicitPolarity === 'avoid' || explicitPolarity === 'prefer')
    return explicitPolarity
  return riskTag !== 'none' ? 'avoid' : 'prefer'
}

/**
 * Normalizes `RunPolicy.crossEpisodeMemory` (`'off' | 'read' | 'read_write'`) or
 * explicit `CrossEpisodeMemoryMode` (`'off' | 'read-only' | 'read-write'`) into canonical mode.
 */
export function normalizeCrossEpisodeMemoryMode(
  raw: CrossEpisodeMemoryMode | 'read' | 'read_write' | undefined,
): CrossEpisodeMemoryMode {
  if (raw === 'read-write' || raw === 'read_write')
    return 'read-write'
  if (raw === 'read-only' || raw === 'read')
    return 'read-only'
  return 'off'
}

/**
 * Strict procedural summary sanitizer (`P0-1`):
 * Rejects any non-ASCII narrative prose, quotes, speaker colons, multi-line transcripts,
 * plot/dialogue verbs, overly long prose, or ephemeral session/element tokens.
 */
export function sanitizePriorSummary(raw: string): PriorSummarySanitizationResult {
  if (typeof raw !== 'string') {
    return {
      accepted: false,
      sanitized: '',
      rejectedReason: 'non_string_summary',
    }
  }

  const trimmedRaw = raw.trim()
  if (!trimmedRaw) {
    return {
      accepted: false,
      sanitized: '',
      rejectedReason: 'empty_summary',
    }
  }

  if (MULTI_LINE_RE.test(trimmedRaw)) {
    return {
      accepted: false,
      sanitized: '',
      rejectedReason: 'multiline_narrative_rejected',
    }
  }

  const collapsed = trimmedRaw
    .replace(CONTROL_CHAR_RE, ' ')
    .replace(/\s+/g, ' ')
    .trim()

  if (hasEphemeralIdentifier(collapsed)) {
    return {
      accepted: false,
      sanitized: '',
      rejectedReason: 'ephemeral_session_token_rejected',
    }
  }

  if (QUOTE_OR_DIALOGUE_PUNCT_RE.test(collapsed)) {
    return {
      accepted: false,
      sanitized: '',
      rejectedReason: 'dialogue_or_quote_quarantined',
    }
  }

  if (NON_ASCII_RE.test(collapsed)) {
    return {
      accepted: false,
      sanitized: '',
      rejectedReason: 'non_ascii_narrative_quarantined',
    }
  }

  if (NARRATIVE_PLOT_WORD_RE.test(collapsed)) {
    return {
      accepted: false,
      sanitized: '',
      rejectedReason: 'narrative_plot_terms_quarantined',
    }
  }

  if (collapsed.length > MAX_SUMMARY_CHARS) {
    return {
      accepted: false,
      sanitized: '',
      rejectedReason: 'raw_narrative_prose_too_long',
    }
  }

  const sentenceCount = (collapsed.match(SENTENCE_TERMINATOR_RE) ?? []).length
  if (sentenceCount >= 3 && collapsed.length > 90) {
    return {
      accepted: false,
      sanitized: '',
      rejectedReason: 'multi_sentence_narrative_quarantined',
    }
  }

  if (!SAFE_ASCII_PROCEDURAL_SUMMARY_RE.test(collapsed)) {
    return {
      accepted: false,
      sanitized: '',
      rejectedReason: 'disallowed_summary_characters',
    }
  }

  return {
    accepted: true,
    sanitized: collapsed,
  }
}

export function isSafeProceduralPriorSummary(raw: string): boolean {
  return sanitizePriorSummary(raw).accepted
}

/**
 * Pure closed-vocabulary template synthesizer (`P0-1`):
 * Generates canonical procedural summary solely from validated enum fields + structured `actionKey`,
 * guaranteeing zero ungrounded free-text story bleed across worldlines.
 */
export function synthesizeStructuredPriorSummary(params: {
  kind: CrossEpisodePriorKind
  polarity: CrossEpisodePriorPolarity
  controlRole: CrossEpisodeControlRole
  actionKey: string
  riskTag: CrossEpisodeRiskTag
  consequence: CrossEpisodeConsequence
}): string {
  const { kind, polarity, controlRole, actionKey, riskTag, consequence } = params
  if (kind === 'dead_end_choice_trap') {
    return `Avoid ${controlRole} ${actionKey} (risk=${riskTag}, effect=${consequence})`
  }
  if (kind === 'verified_ui_affordance') {
    return `Verified ${controlRole} affordance ${actionKey} (effect=${consequence})`
  }
  if (polarity === 'avoid') {
    return `Avoid tempo/resource trap ${actionKey} (risk=${riskTag}, effect=${consequence})`
  }
  return `Prefer tempo/resource rule ${actionKey} (effect=${consequence})`
}

/**
 * Single isomorphic identity builder (`P0-2`) using identical field normalization lengths
 * and `JSON.stringify` tuple hashing (eliminating `|` delimiter and 80-vs-96 prefix collisions).
 */
export function buildCanonicalPriorIdentity(
  kind: CrossEpisodePriorKind,
  rawSceneSignature: string,
  rawActionKey: string,
): { priorId: string, sceneSignature: string, actionKey: string } | undefined {
  if (!isAllowedPriorKind(kind))
    return undefined
  const sceneSignature = normalizeSceneSignature(rawSceneSignature)
  const actionKey = normalizeActionKey(rawActionKey)
  if (!sceneSignature || !actionKey)
    return undefined
  const tupleJson = JSON.stringify([kind, sceneSignature, actionKey])
  const digest = computeGenericTextDigest(tupleJson).slice(4)
  return {
    priorId: `cep-${digest}`,
    sceneSignature,
    actionKey,
  }
}

export function computeCrossEpisodePriorId(
  kind: CrossEpisodePriorKind,
  sceneSignature: string,
  actionKey: string,
): string {
  const built = buildCanonicalPriorIdentity(kind, sceneSignature, actionKey)
  if (built)
    return built.priorId
  const fallback = JSON.stringify([kind, sceneSignature.trim().toLowerCase(), actionKey.trim().toLowerCase()])
  return `cep-${computeGenericTextDigest(fallback).slice(4)}`
}

/**
 * Creates an empty, immutable `CrossEpisodePriorLedger` scoped to a generic `domainScopeId`.
 */
export function createCrossEpisodePriorLedger(
  domainScopeId: string,
  options: {
    maxPriors?: number
    nowIso?: string
  } = {},
): CrossEpisodePriorLedger {
  const cleanScope = normalizeDomainScopeId(domainScopeId)
  const maxPriors = Math.max(1, Math.min(HARD_MAX_DESERIALIZED_PRIORS, clampNonNegativeInt(options.maxPriors, DEFAULT_MAX_PRIORS, HARD_MAX_DESERIALIZED_PRIORS)))
  return {
    schemaVersion: 'cross-episode-priors.v1',
    domainScopeId: cleanScope,
    episodeCount: 0,
    maxPriors,
    updatedAt: normalizeIsoTimestamp(options.nowIso),
    priors: [],
  }
}

export function computePriorRetentionScore(entry: CrossEpisodePriorEntry): number {
  const recencyWeight = 1 + Math.log1p(Math.max(0, entry.lastVerifiedEpisode)) * 0.25
    + Math.log1p(Math.max(0, entry.lastVerifiedStep)) * 0.03
  return Number((entry.confidence * recencyWeight).toFixed(6))
}

export function compareCrossEpisodePriorsDeterministic(
  a: CrossEpisodePriorEntry,
  b: CrossEpisodePriorEntry,
): number {
  const scoreDiff = computePriorRetentionScore(b) - computePriorRetentionScore(a)
  if (scoreDiff !== 0)
    return scoreDiff
  if (b.confidence !== a.confidence)
    return b.confidence - a.confidence
  if (b.lastVerifiedEpisode !== a.lastVerifiedEpisode)
    return b.lastVerifiedEpisode - a.lastVerifiedEpisode
  if (b.lastVerifiedStep !== a.lastVerifiedStep)
    return b.lastVerifiedStep - a.lastVerifiedStep
  if (b.confirmations !== a.confirmations)
    return b.confirmations - a.confirmations
  return a.priorId < b.priorId ? -1 : (a.priorId > b.priorId ? 1 : 0)
}

function enforcePriorCapacity(
  priors: readonly CrossEpisodePriorEntry[],
  maxPriors: number,
): CrossEpisodePriorEntry[] {
  const sorted = [...priors].sort(compareCrossEpisodePriorsDeterministic)
  return sorted.slice(0, Math.max(1, maxPriors))
}

/**
 * Enforces `HARD_MAX_ADVISORY_CHARS` (`480`) as an unbypassable ceiling (`P1-3`).
 */
export function resolveBoundedAdvisoryChars(requested?: number): number {
  if (typeof requested !== 'number' || !Number.isFinite(requested) || requested <= 0)
    return HARD_MAX_ADVISORY_CHARS
  return Math.min(HARD_MAX_ADVISORY_CHARS, Math.max(64, Math.trunc(requested)))
}

/**
 * Records or merges a single procedural prior candidate into `CrossEpisodePriorLedger`.
 * Strictly gated on `mode === 'read-write'`, closed-enum whitelists, structured actionKey,
 * narrative quarantine, and isomorphic identity matching (`P0-1`, `P0-2`, `P1-4`).
 */
export function recordEpisodePriorCandidate(
  ledger: CrossEpisodePriorLedger,
  candidate: CrossEpisodePriorCandidate,
  options: {
    mode: CrossEpisodeMemoryMode
    episodeIndex?: number
    stepIndex?: number
    nowIso?: string
  },
): CrossEpisodePriorWriteResult {
  if (options.mode !== 'read-write') {
    return {
      ledger,
      accepted: false,
      status: 'skipped_mode_gate',
      rejectedReason: `mode_${options.mode}_forbids_writes`,
    }
  }

  // `P1`: Strict runtime enum guard on `kind` & `polarity` at direct write boundary
  if (!isAllowedPriorKind(candidate.kind)) {
    return {
      ledger,
      accepted: false,
      status: 'rejected_untrusted_field',
      rejectedReason: 'untrusted_prior_kind',
    }
  }
  const polarityCheck = validateExplicitPolarity(candidate.polarity)
  if (!polarityCheck.ok) {
    return {
      ledger,
      accepted: false,
      status: 'rejected_untrusted_field',
      rejectedReason: polarityCheck.reason,
    }
  }

  if (
    typeof candidate.sceneSignature === 'string'
    && !DETERMINISTIC_SCENE_SCOPE_RE.test(candidate.sceneSignature.trim().toLowerCase())
    && hasEphemeralIdentifier(candidate.sceneSignature)
  ) {
    return {
      ledger,
      accepted: false,
      status: 'rejected_ephemeral_token',
      rejectedReason: 'ephemeral_token_in_scene_signature',
    }
  }
  if (typeof candidate.actionKey === 'string' && hasEphemeralIdentifier(candidate.actionKey)) {
    return {
      ledger,
      accepted: false,
      status: 'rejected_ephemeral_token',
      rejectedReason: 'ephemeral_token_in_action_key',
    }
  }

  const identity = buildCanonicalPriorIdentity(candidate.kind, candidate.sceneSignature, candidate.actionKey)
  if (!identity) {
    return {
      ledger,
      accepted: false,
      status: 'rejected_untrusted_field',
      rejectedReason: 'invalid_structured_scene_or_action_key',
    }
  }

  const roleCheck = validateControlRole(candidate.controlRole)
  if (!roleCheck.ok) {
    return {
      ledger,
      accepted: false,
      status: 'rejected_untrusted_field',
      rejectedReason: roleCheck.reason,
    }
  }

  const riskCheck = validateRiskTag(candidate.riskTag)
  if (!riskCheck.ok) {
    return {
      ledger,
      accepted: false,
      status: 'rejected_untrusted_field',
      rejectedReason: riskCheck.reason,
    }
  }

  const consCheck = validateConsequence(candidate.consequence)
  if (!consCheck.ok) {
    return {
      ledger,
      accepted: false,
      status: 'rejected_untrusted_field',
      rejectedReason: consCheck.reason,
    }
  }

  // If caller provided a `summary`, strictly quarantine any dialogue/prose/ephemeral token first
  if (candidate.summary !== undefined) {
    const summaryCheck = sanitizePriorSummary(candidate.summary)
    if (!summaryCheck.accepted) {
      return {
        ledger,
        accepted: false,
        status: summaryCheck.rejectedReason === 'ephemeral_session_token_rejected'
          ? 'rejected_ephemeral_token'
          : 'rejected_narrative_quarantine',
        rejectedReason: summaryCheck.rejectedReason,
      }
    }
  }

  // `verified_ui_affordance` requires empirical proof of repeated UI state changes if count is supplied
  if (candidate.kind === 'verified_ui_affordance' && candidate.uiChangedCount !== undefined) {
    if (!Number.isFinite(candidate.uiChangedCount) || candidate.uiChangedCount < 2) {
      return {
        ledger,
        accepted: false,
        status: 'rejected_invalid_input',
        rejectedReason: 'insufficient_ui_change_confirmations',
      }
    }
  }

  // `P1-4`: Strict finite numeric guards
  if (candidate.confidence !== undefined && !Number.isFinite(candidate.confidence)) {
    return {
      ledger,
      accepted: false,
      status: 'rejected_invalid_input',
      rejectedReason: 'non_finite_confidence',
    }
  }

  const nowIso = normalizeIsoTimestamp(options.nowIso)
  const episodeIndex = clampNonNegativeInt(options.episodeIndex, ledger.episodeCount + 1)
  const stepIndex = clampNonNegativeInt(options.stepIndex ?? candidate.stepIndex, 0, 10_000_000)
  const polarity = resolvePriorPolarity(candidate.kind, candidate.polarity, riskCheck.value)
  const defaultConfidence = candidate.kind === 'dead_end_choice_trap' ? 0.72 : 0.65
  const incomingConfidence = clamp01(candidate.confidence ?? defaultConfidence, defaultConfidence)

  // Always synthesize canonical closed-vocabulary template summary (`P0-1`)
  const templateSummary = synthesizeStructuredPriorSummary({
    kind: candidate.kind,
    polarity,
    controlRole: roleCheck.value,
    actionKey: identity.actionKey,
    riskTag: riskCheck.value,
    consequence: consCheck.value,
  })

  // `P0-2`: Match strictly by full canonical tuple `(kind, sceneSignature, actionKey)` — never hash alone!
  const existingIdx = ledger.priors.findIndex(
    p => p.kind === candidate.kind
      && p.sceneSignature === identity.sceneSignature
      && p.actionKey === identity.actionKey,
  )
  const nextPriors = ledger.priors.map(p => ({ ...p }))
  let status: 'inserted' | 'merged' = 'inserted'

  if (existingIdx >= 0) {
    status = 'merged'
    const prev = nextPriors[existingIdx]!

    // `P1-2`: Opposite polarity MUST hedge existing confidence instead of boosting & hijacking polarity!
    if (prev.polarity !== polarity) {
      const hedgedConfidence = clamp01(prev.confidence - incomingConfidence * 0.5)
      if (hedgedConfidence >= DEFAULT_MIN_CONFIDENCE) {
        nextPriors[existingIdx] = {
          ...prev,
          confidence: hedgedConfidence,
          contradictions: Math.min(100_000, prev.contradictions + 1),
          lastVerifiedEpisode: Math.max(prev.lastVerifiedEpisode, episodeIndex),
          lastVerifiedStep: episodeIndex >= prev.lastVerifiedEpisode ? stepIndex : prev.lastVerifiedStep,
          updatedAt: nowIso,
        }
      }
      else if (incomingConfidence >= DEFAULT_MIN_CONFIDENCE) {
        nextPriors[existingIdx] = {
          priorId: identity.priorId,
          kind: candidate.kind,
          polarity,
          sceneSignature: identity.sceneSignature,
          actionKey: identity.actionKey,
          summary: templateSummary,
          controlRole: roleCheck.value,
          riskTag: riskCheck.value,
          consequence: consCheck.value,
          confidence: incomingConfidence,
          ...(candidate.avoidanceWeight !== undefined ? { avoidanceWeight: clamp01(candidate.avoidanceWeight, 0) } : {}),
          ...(candidate.cooldownEpisodes !== undefined
            ? { cooldownEpisodes: clampNonNegativeInt(candidate.cooldownEpisodes, 0, 64) }
            : {}),
          confirmations: 1,
          contradictions: 0,
          lastVerifiedEpisode: Math.max(prev.lastVerifiedEpisode, episodeIndex),
          lastVerifiedStep: stepIndex,
          updatedAt: nowIso,
        }
      }
      else {
        nextPriors.splice(existingIdx, 1)
      }
    }
    else {
      const boostedConfidence = clamp01(Math.max(prev.confidence, incomingConfidence) + 0.12 * (1 - prev.confidence), prev.confidence)
      const mergedAvoidance = candidate.kind === 'dead_end_choice_trap'
        ? clamp01(Math.max(prev.avoidanceWeight ?? 0.6, clamp01(candidate.avoidanceWeight ?? 0.75, 0.75)) + 0.1 * (1 - (prev.avoidanceWeight ?? 0.6)), 0.75)
        : (candidate.avoidanceWeight !== undefined ? clamp01(candidate.avoidanceWeight, prev.avoidanceWeight ?? 0) : prev.avoidanceWeight)

      nextPriors[existingIdx] = {
        ...prev,
        priorId: identity.priorId,
        polarity,
        summary: templateSummary,
        controlRole: roleCheck.value !== 'unknown' ? roleCheck.value : prev.controlRole,
        riskTag: riskCheck.value !== 'none' ? riskCheck.value : prev.riskTag,
        consequence: consCheck.value !== 'none' ? consCheck.value : prev.consequence,
        confidence: boostedConfidence,
        ...(mergedAvoidance !== undefined ? { avoidanceWeight: mergedAvoidance } : {}),
        ...(candidate.cooldownEpisodes !== undefined
          ? { cooldownEpisodes: clampNonNegativeInt(candidate.cooldownEpisodes, prev.cooldownEpisodes ?? 2, 64) }
          : {}),
        confirmations: Math.min(100_000, prev.confirmations + 1),
        lastVerifiedEpisode: Math.max(prev.lastVerifiedEpisode, episodeIndex),
        lastVerifiedStep: episodeIndex >= prev.lastVerifiedEpisode ? stepIndex : prev.lastVerifiedStep,
        updatedAt: nowIso,
      }
    }
  }
  else {
    const avoidanceWeight = candidate.kind === 'dead_end_choice_trap'
      ? clamp01(candidate.avoidanceWeight ?? 0.75, 0.75)
      : (candidate.avoidanceWeight !== undefined ? clamp01(candidate.avoidanceWeight, 0) : undefined)
    const cooldownEpisodes = candidate.kind === 'dead_end_choice_trap'
      ? clampNonNegativeInt(candidate.cooldownEpisodes, 2, 64)
      : (candidate.cooldownEpisodes !== undefined
          ? clampNonNegativeInt(candidate.cooldownEpisodes, 0, 64)
          : undefined)

    nextPriors.push({
      priorId: identity.priorId,
      kind: candidate.kind,
      polarity,
      sceneSignature: identity.sceneSignature,
      actionKey: identity.actionKey,
      summary: templateSummary,
      controlRole: roleCheck.value,
      riskTag: riskCheck.value,
      consequence: consCheck.value,
      confidence: incomingConfidence,
      ...(avoidanceWeight !== undefined ? { avoidanceWeight } : {}),
      ...(cooldownEpisodes !== undefined ? { cooldownEpisodes } : {}),
      confirmations: 1,
      contradictions: 0,
      lastVerifiedEpisode: episodeIndex,
      lastVerifiedStep: stepIndex,
      updatedAt: nowIso,
    })
  }

  const capped = enforcePriorCapacity(nextPriors, ledger.maxPriors)
  return {
    ledger: {
      ...ledger,
      updatedAt: nowIso,
      priors: capped,
    },
    accepted: true,
    status,
    priorId: identity.priorId,
  }
}

/**
 * Contradiction Decay & Eviction (`P0-2`, `P1-2`):
 * - Uses the exact same canonical normalizers as writes (`normalizeSceneSignature` + `normalizeActionKey`);
 * - Only penalizes negative (`polarity === 'avoid'`) priors, never decaying positive affordances/rules;
 * - Requires monotonic episode order (`episodeIndex >= entry.lastVerifiedEpisode`) and positive progress.
 */
export function applyPositiveOutcomeCounterEvidence(
  ledger: CrossEpisodePriorLedger,
  params: {
    mode: CrossEpisodeMemoryMode
    sceneSignature: string
    actionKey: string
    advancedProgress?: boolean
    episodeIndex?: number
    stepIndex?: number
    decayFactor?: number
    decayFlatPenalty?: number
    evictionThreshold?: number
    nowIso?: string
  },
): CrossEpisodeContradictionResult {
  if (params.mode !== 'read-write' || params.advancedProgress === false) {
    return {
      ledger,
      decayedPriorIds: [],
      evictedPriorIds: [],
    }
  }

  const targetScene = normalizeSceneSignature(params.sceneSignature)
  const targetAction = normalizeActionKey(params.actionKey)
  if (!targetScene || !targetAction) {
    return {
      ledger,
      decayedPriorIds: [],
      evictedPriorIds: [],
    }
  }

  const decayFactor = typeof params.decayFactor === 'number' && Number.isFinite(params.decayFactor)
    ? Math.max(0.05, Math.min(0.95, params.decayFactor))
    : 0.5
  const decayFlatPenalty = typeof params.decayFlatPenalty === 'number' && Number.isFinite(params.decayFlatPenalty)
    ? Math.max(0, Math.min(0.5, params.decayFlatPenalty))
    : 0.15
  const evictionThreshold = typeof params.evictionThreshold === 'number' && Number.isFinite(params.evictionThreshold)
    ? Math.max(0.05, Math.min(0.9, params.evictionThreshold))
    : DEFAULT_EVICTION_THRESHOLD
  const nowIso = normalizeIsoTimestamp(params.nowIso)
  const episodeIndex = clampNonNegativeInt(params.episodeIndex, ledger.episodeCount + 1)
  const stepIndex = clampNonNegativeInt(params.stepIndex, 0, 10_000_000)

  const decayedPriorIds: string[] = []
  const evictedPriorIds: string[] = []
  const retained: CrossEpisodePriorEntry[] = []

  for (const entry of ledger.priors) {
    const matchesTarget = doesPriorSceneMatchTarget(entry.sceneSignature, targetScene)
      && entry.actionKey === targetAction
    const isNegativeAvoidPrior = entry.polarity === 'avoid'
    const monotonicEpisode = episodeIndex >= entry.lastVerifiedEpisode

    if (!matchesTarget || !isNegativeAvoidPrior || !monotonicEpisode) {
      retained.push(entry)
      continue
    }

    const nextContradictions = Math.min(100_000, entry.contradictions + 1)
    const nextConfidence = clamp01(entry.confidence * decayFactor - decayFlatPenalty)
    const nextAvoidance = entry.avoidanceWeight !== undefined
      ? clamp01(entry.avoidanceWeight * decayFactor - decayFlatPenalty)
      : undefined

    const shouldEvict = nextConfidence < evictionThreshold
      || (nextContradictions >= 2 && nextContradictions >= entry.confirmations)

    if (shouldEvict) {
      evictedPriorIds.push(entry.priorId)
      continue
    }

    decayedPriorIds.push(entry.priorId)
    retained.push({
      ...entry,
      confidence: nextConfidence,
      ...(nextAvoidance !== undefined ? { avoidanceWeight: nextAvoidance } : {}),
      contradictions: nextContradictions,
      lastVerifiedEpisode: Math.max(entry.lastVerifiedEpisode, episodeIndex),
      lastVerifiedStep: stepIndex,
      updatedAt: nowIso,
    })
  }

  if (decayedPriorIds.length === 0 && evictedPriorIds.length === 0) {
    return {
      ledger,
      decayedPriorIds,
      evictedPriorIds,
    }
  }

  return {
    ledger: {
      ...ledger,
      updatedAt: nowIso,
      priors: enforcePriorCapacity(retained, ledger.maxPriors),
    },
    decayedPriorIds,
    evictedPriorIds,
  }
}

/**
 * Distills an episode's verified procedural candidates and positive counter-evidence
 * transitions into `CrossEpisodePriorLedger` when `mode === 'read-write'` (`P1-2`):
 * - Positive/winning transitions supersede same-episode negative trap candidates so a
 *   winning episode can NEVER re-insert a falsified action back as a trap.
 */
export function distillEpisodeOutcomeToPriors(
  ledger: CrossEpisodePriorLedger,
  input: CrossEpisodeDistillationInput,
  options: {
    mode: CrossEpisodeMemoryMode
  },
): {
  ledger: CrossEpisodePriorLedger
  acceptedCount: number
  rejectedCount: number
  decayedPriorIds: string[]
  evictedPriorIds: string[]
} {
  if (options.mode !== 'read-write') {
    return {
      ledger,
      acceptedCount: 0,
      rejectedCount: input.candidates?.length ?? 0,
      decayedPriorIds: [],
      evictedPriorIds: [],
    }
  }

  const nowIso = normalizeIsoTimestamp(input.nowIso)
  const episodeIndex = Math.max(1, clampNonNegativeInt(input.episodeIndex, ledger.episodeCount + 1))
  let current: CrossEpisodePriorLedger = {
    ...ledger,
    episodeCount: Math.max(ledger.episodeCount + 1, episodeIndex),
    updatedAt: nowIso,
  }

  // Collect verified positive transitions from this episode (requiring explicit `advancedProgress === true` or `outcome === 'win'`)
  const verifiedPositives: Array<{ sceneSignature: string, actionKey: string, stepIndex: number }> = []
  for (const pos of input.positiveTransitions ?? []) {
    const isVerifiedPositive = pos.advancedProgress === true || (input.outcome === 'win' && pos.advancedProgress !== false)
    if (!isVerifiedPositive)
      continue
    const sceneSig = normalizeSceneSignature(pos.sceneSignature)
    const actKey = normalizeActionKey(pos.actionKey)
    if (!sceneSig || !actKey)
      continue
    verifiedPositives.push({
      sceneSignature: sceneSig,
      actionKey: actKey,
      stepIndex: clampNonNegativeInt(pos.stepIndex, 0, 10_000_000),
    })
  }

  let acceptedCount = 0
  let rejectedCount = 0
  const decayedPriorIds: string[] = []
  const evictedPriorIds: string[] = []

  // 1. Ingest candidates FIRST, blocking any negative/avoid candidate (including wildcard `*` rules, `P1-C`)
  // superseded by same-episode positive/win evidence using the exact same scene-matching rule as counter-evidence decay.
  for (const cand of input.candidates ?? []) {
    if (!isAllowedPriorKind(cand.kind)) {
      rejectedCount += 1
      continue
    }
    const polarityCheck = validateExplicitPolarity(cand.polarity)
    const roleCheck = validateControlRole(cand.controlRole)
    const riskCheck = validateRiskTag(cand.riskTag)
    if (!polarityCheck.ok || !roleCheck.ok || !riskCheck.ok) {
      rejectedCount += 1
      continue
    }
    const polarity = resolvePriorPolarity(cand.kind, polarityCheck.value, riskCheck.value)
    const normScene = normalizeSceneSignature(cand.sceneSignature)
    const normAction = normalizeActionKey(cand.actionKey)
    const contradictedByEpisodePositive = Boolean(
      normScene
      && normAction
      && verifiedPositives.some(
        pos => pos.actionKey === normAction && doesPriorSceneMatchTarget(normScene, pos.sceneSignature),
      ),
    )
    if (
      polarity === 'avoid'
      && normScene
      && normAction
      && (
        contradictedByEpisodePositive
        || (input.outcome === 'win' && cand.kind === 'dead_end_choice_trap')
      )
    ) {
      rejectedCount += 1
      continue
    }

    const res = recordEpisodePriorCandidate(current, cand, {
      mode: options.mode,
      episodeIndex,
      stepIndex: cand.stepIndex ?? 0,
      nowIso,
    })
    current = res.ledger
    if (res.accepted)
      acceptedCount += 1
    else
      rejectedCount += 1
  }

  // 2. Apply verified positive counter-evidence decay/eviction across persisted & newly recorded negative priors
  for (const pos of verifiedPositives) {
    const res = applyPositiveOutcomeCounterEvidence(current, {
      mode: options.mode,
      sceneSignature: pos.sceneSignature,
      actionKey: pos.actionKey,
      advancedProgress: true,
      episodeIndex,
      stepIndex: pos.stepIndex,
      nowIso,
    })
    current = res.ledger
    decayedPriorIds.push(...res.decayedPriorIds)
    evictedPriorIds.push(...res.evictedPriorIds)
  }

  return {
    ledger: current,
    acceptedCount,
    rejectedCount,
    decayedPriorIds,
    evictedPriorIds,
  }
}

function sanitizeAndFormatPriorForRead(
  entry: CrossEpisodePriorEntry,
): { bullet: string, sanitizedEntry: CrossEpisodePriorEntry } | undefined {
  // Re-verify runtime `kind`, `polarity`, `identity`, and closed enums right at read/prompt boundary (`P0-1`, `P1-01`, `P1`)
  if (!isAllowedPriorKind(entry.kind))
    return undefined
  const polarityCheck = validateExplicitPolarity(entry.polarity)
  if (!polarityCheck.ok)
    return undefined
  const identity = buildCanonicalPriorIdentity(entry.kind, entry.sceneSignature, entry.actionKey)
  const roleCheck = validateControlRole(entry.controlRole)
  const riskCheck = validateRiskTag(entry.riskTag)
  const consCheck = validateConsequence(entry.consequence)
  if (!identity || !roleCheck.ok || !riskCheck.ok || !consCheck.ok)
    return undefined

  const polarity = resolvePriorPolarity(entry.kind, polarityCheck.value, riskCheck.value)
  const safeSummary = synthesizeStructuredPriorSummary({
    kind: entry.kind,
    polarity,
    controlRole: roleCheck.value,
    actionKey: identity.actionKey,
    riskTag: riskCheck.value,
    consequence: consCheck.value,
  })
  const safeConfidence = clamp01(entry.confidence)
  const kindTag = entry.kind === 'dead_end_choice_trap'
    ? 'AVOID_TRAP'
    : (entry.kind === 'verified_ui_affordance' ? 'UI_AFFORDANCE' : (polarity === 'avoid' ? 'TEMPO_AVOID' : 'TEMPO_PREFER'))

  const sanitizedEntry: CrossEpisodePriorEntry = {
    priorId: identity.priorId,
    kind: entry.kind,
    polarity,
    sceneSignature: identity.sceneSignature,
    actionKey: identity.actionKey,
    summary: safeSummary,
    controlRole: roleCheck.value,
    riskTag: riskCheck.value,
    consequence: consCheck.value,
    confidence: safeConfidence,
    ...(entry.avoidanceWeight !== undefined ? { avoidanceWeight: clamp01(entry.avoidanceWeight) } : {}),
    ...(entry.cooldownEpisodes !== undefined ? { cooldownEpisodes: clampNonNegativeInt(entry.cooldownEpisodes, 0, 64) } : {}),
    confirmations: Math.max(1, clampNonNegativeInt(entry.confirmations, 1, 100_000)),
    contradictions: clampNonNegativeInt(entry.contradictions, 0, 100_000),
    lastVerifiedEpisode: clampNonNegativeInt(entry.lastVerifiedEpisode, 0),
    lastVerifiedStep: clampNonNegativeInt(entry.lastVerifiedStep, 0, 10_000_000),
    updatedAt: normalizeIsoTimestamp(entry.updatedAt),
  }

  return {
    bullet: `- [${kindTag}] (conf=${safeConfidence.toFixed(2)}) ${safeSummary}`,
    sanitizedEntry,
  }
}

/**
 * Retrieves scene-matched high-confidence priors and formats a strictly bounded
 * `[Cross-Episode Procedural Priors]` prompt block (`<= 480` chars hard cap, `P1-3`)
 * without mid-line truncation, returning defensive copies of `selectedPriors`.
 */
export function queryCrossEpisodePriorsForPrompt(
  ledger: CrossEpisodePriorLedger,
  params: {
    mode: CrossEpisodeMemoryMode
    sceneSignature: string
    maxChars?: number
    maxItems?: number
    minConfidence?: number
  },
): CrossEpisodePriorPromptResult {
  if (params.mode === 'off') {
    return {
      promptBlock: '',
      selectedPriors: [],
      charCount: 0,
    }
  }

  const targetScene = normalizeSceneSignature(params.sceneSignature)
  if (!targetScene) {
    return {
      promptBlock: '',
      selectedPriors: [],
      charCount: 0,
    }
  }

  const maxChars = resolveBoundedAdvisoryChars(params.maxChars)
  const maxItems = Math.max(1, clampNonNegativeInt(params.maxItems, 6, 32))
  const minConfidence = clamp01(params.minConfidence ?? DEFAULT_MIN_CONFIDENCE, DEFAULT_MIN_CONFIDENCE)

  const matching = ledger.priors
    .filter(p => p.confidence >= minConfidence && (p.sceneSignature === targetScene || p.sceneSignature === '*'))
    .sort((a, b) => {
      const exactA = a.sceneSignature === targetScene ? 1 : 0
      const exactB = b.sceneSignature === targetScene ? 1 : 0
      if (exactB !== exactA)
        return exactB - exactA
      return compareCrossEpisodePriorsDeterministic(a, b)
    })

  if (matching.length === 0) {
    return {
      promptBlock: '',
      selectedPriors: [],
      charCount: 0,
    }
  }

  const header = '[Cross-Episode Procedural Priors]'
  const lines: string[] = [header]
  const selectedPriors: CrossEpisodePriorEntry[] = []
  let totalLen = header.length

  for (const entry of matching) {
    if (selectedPriors.length >= maxItems)
      break
    const formatted = sanitizeAndFormatPriorForRead(entry)
    if (!formatted)
      continue
    const nextLen = totalLen + 1 + formatted.bullet.length
    if (nextLen > maxChars)
      continue
    lines.push(formatted.bullet)
    // `P1-3` & `P1-01`: Return freshly synthesized, whitelist-purified defensive copies
    selectedPriors.push(formatted.sanitizedEntry)
    totalLen = nextLen
  }

  if (selectedPriors.length === 0) {
    return {
      promptBlock: '',
      selectedPriors: [],
      charCount: 0,
    }
  }

  const promptBlock = lines.join('\n')
  return {
    promptBlock,
    selectedPriors,
    charCount: promptBlock.length,
  }
}

/**
 * Serializes `CrossEpisodePriorLedger` deterministically to JSON.
 */
export function serializeCrossEpisodePriorLedger(ledger: CrossEpisodePriorLedger): string {
  const canonical: CrossEpisodePriorLedger = {
    ...ledger,
    priors: enforcePriorCapacity(ledger.priors, ledger.maxPriors),
  }
  return JSON.stringify(canonical, null, 2)
}

/**
 * Parses and strictly validates a serialized `CrossEpisodePriorLedger` JSON string
 * (`P0-1`, `P0-2`, `P1-1`, `P1-4`):
 * - Rejects oversized JSON payloads and `> 256` entry arrays;
 * - Rejects cross-domain scope mismatch when `expectedDomainScopeId` is provided;
 * - Re-normalizes all keys (`Click:Exit -> click:exit`), re-validates all closed enums & summaries,
 *   re-synthesizes template summaries, recomputes `priorId`, and deduplicates deterministically.
 */
export function deserializeCrossEpisodePriorLedger(
  rawJson: string,
  expectedDomainScopeId?: string,
): CrossEpisodeDeserializeResult {
  const fallbackScope = expectedDomainScopeId ? normalizeDomainScopeId(expectedDomainScopeId) : 'generic-scope'
  if (typeof rawJson !== 'string' || !rawJson.trim()) {
    return {
      ok: false,
      ledger: createCrossEpisodePriorLedger(fallbackScope),
      droppedEntriesCount: 0,
      error: 'empty_json_input',
    }
  }

  if (rawJson.length > MAX_RAW_JSON_BYTES) {
    return {
      ok: false,
      ledger: createCrossEpisodePriorLedger(fallbackScope),
      droppedEntriesCount: 0,
      error: 'payload_too_large',
    }
  }

  let parsedRaw: unknown
  try {
    parsedRaw = JSON.parse(rawJson) as unknown
  }
  catch {
    return {
      ok: false,
      ledger: createCrossEpisodePriorLedger(fallbackScope),
      droppedEntriesCount: 0,
      error: 'malformed_json',
    }
  }

  const validated = v.safeParse(CrossEpisodePriorLedgerSchema, parsedRaw)
  if (!validated.success) {
    return {
      ok: false,
      ledger: createCrossEpisodePriorLedger(fallbackScope),
      droppedEntriesCount: 0,
      error: 'schema_validation_failed',
    }
  }

  const data = validated.output
  const normalizedPayloadScope = normalizeDomainScopeId(data.domainScopeId)
  if (expectedDomainScopeId !== undefined && normalizedPayloadScope !== fallbackScope) {
    return {
      ok: false,
      ledger: createCrossEpisodePriorLedger(fallbackScope),
      droppedEntriesCount: data.priors.length,
      error: 'domain_scope_mismatch',
    }
  }

  const dedupedByTuple = new Map<string, CrossEpisodePriorEntry>()
  let droppedEntriesCount = 0

  for (const entry of data.priors) {
    const identity = buildCanonicalPriorIdentity(entry.kind, entry.sceneSignature, entry.actionKey)
    const roleCheck = validateControlRole(entry.controlRole)
    const riskCheck = validateRiskTag(entry.riskTag)
    const consCheck = validateConsequence(entry.consequence)
    const summaryCheck = sanitizePriorSummary(entry.summary)

    if (!identity || !roleCheck.ok || !riskCheck.ok || !consCheck.ok || !summaryCheck.accepted || !isValidIsoTimestamp(entry.updatedAt)) {
      droppedEntriesCount += 1
      continue
    }

    const polarity = resolvePriorPolarity(entry.kind, entry.polarity, riskCheck.value)
    const synthesizedSummary = synthesizeStructuredPriorSummary({
      kind: entry.kind,
      polarity,
      controlRole: roleCheck.value,
      actionKey: identity.actionKey,
      riskTag: riskCheck.value,
      consequence: consCheck.value,
    })

    const normalizedEntry: CrossEpisodePriorEntry = {
      priorId: identity.priorId,
      kind: entry.kind,
      polarity,
      sceneSignature: identity.sceneSignature,
      actionKey: identity.actionKey,
      summary: synthesizedSummary,
      controlRole: roleCheck.value,
      riskTag: riskCheck.value,
      consequence: consCheck.value,
      confidence: clamp01(entry.confidence),
      ...(entry.avoidanceWeight !== undefined ? { avoidanceWeight: clamp01(entry.avoidanceWeight) } : {}),
      ...(entry.cooldownEpisodes !== undefined ? { cooldownEpisodes: clampNonNegativeInt(entry.cooldownEpisodes, 0, 64) } : {}),
      confirmations: Math.max(1, clampNonNegativeInt(entry.confirmations, 1, 100_000)),
      contradictions: clampNonNegativeInt(entry.contradictions, 0, 100_000),
      lastVerifiedEpisode: clampNonNegativeInt(entry.lastVerifiedEpisode, 0),
      lastVerifiedStep: clampNonNegativeInt(entry.lastVerifiedStep, 0, 10_000_000),
      updatedAt: entry.updatedAt,
    }

    const tupleKey = JSON.stringify([normalizedEntry.kind, normalizedEntry.sceneSignature, normalizedEntry.actionKey])
    const existing = dedupedByTuple.get(tupleKey)
    if (!existing) {
      dedupedByTuple.set(tupleKey, normalizedEntry)
    }
    else {
      droppedEntriesCount += 1
      if (compareCrossEpisodePriorsDeterministic(normalizedEntry, existing) < 0)
        dedupedByTuple.set(tupleKey, normalizedEntry)
    }
  }

  const dedupedList = [...dedupedByTuple.values()]
  const capped = enforcePriorCapacity(dedupedList, data.maxPriors)
  if (capped.length < dedupedList.length)
    droppedEntriesCount += dedupedList.length - capped.length

  return {
    ok: true,
    ledger: {
      ...data,
      domainScopeId: normalizedPayloadScope,
      priors: capped,
    },
    droppedEntriesCount,
  }
}

/**
 * Resolves a stable, non-ephemeral structural `sceneSignature` for runtime `v3.2`
 * lookup and distillation (`M12-2`, `I2 = 0`).
 *
 * Uses `rawSceneKey` directly when it passes `normalizeSceneSignature` (non-ephemeral),
 * and otherwise synthesizes a deterministic layout signature (`<mode>:<dlg>:n<count>:txt-<hex8>`)
 * from structural element roles/zones with zero raw narrative text or ephemeral element refs.
 */
export function resolveRuntimePriorSceneSignature(
  observation: AtomicSurfaceObservation,
  rawSceneKey?: string,
): string {
  const direct = normalizeSceneSignature(rawSceneKey)
  if (direct && direct !== '*')
    return direct

  const rawMode = (observation.surfaceMode ?? 'dom').trim().toLowerCase()
  const mode = (rawMode === 'mixed' || rawMode === 'pixel') ? rawMode : 'dom'
  const dlg = observation.hasActiveDialog ? 'dlg' : 'stage'
  const enabledNonNav = observation.elements.filter(el => !el.disabled && !el.inNavigation && el.tag !== 'canvas')
  const countBucket = Math.min(24, enabledNonNav.length)
  const roleZoneFingerprint = enabledNonNav
    .map(el => `${el.source ?? 'dom'}:${el.role.toLowerCase()}:${(el.zone ?? 'main').toLowerCase()}`)
    .sort()
    .join('|')
  const digestHex = computeGenericTextDigest(roleZoneFingerprint || `${mode}:${dlg}`).replace(/^rev-/, '')
  return normalizeSceneSignature(`${mode}:${dlg}:n${countBucket}:sig-${digestHex}`) ?? '*'
}

/**
 * Maps a runtime `AtomicUiAction` + target observation into a strictly closed-grammar
 * structural `actionKey` (`VALID_ACTION_KEY_RE`) and `CrossEpisodeControlRole` (`M12-2`, `I2 = 0`),
 * returning `undefined` whenever an action does not cleanly map to a spoiler-free structural slot.
 */
export function deriveStructuralPriorActionFromStep(params: {
  action: AtomicUiAction
  observation: AtomicSurfaceObservation
}): {
  actionKey: string
  controlRole: CrossEpisodeControlRole
  isDismissIcon: boolean
  isPauseToggle: boolean
  isChoiceSlot: boolean
} | undefined {
  const { action, observation } = params
  if (action.op === 'press_key') {
    const k = action.key.trim().toLowerCase()
    const mapped = k === 'escape' || k === 'esc'
      ? 'press:escape'
      : (k === 'enter'
          ? 'press:enter'
          : (k === 'space' || k === ' '
              ? 'press:space'
              : (k === 'tab'
                  ? 'press:tab'
                  : (k === 'arrowup' || k === 'up'
                      ? 'press:up'
                      : (k === 'arrowdown' || k === 'down'
                          ? 'press:down'
                          : (k === 'arrowleft' || k === 'left'
                              ? 'press:left'
                              : (k === 'arrowright' || k === 'right'
                                  ? 'press:right'
                                  : (/^[a-z0-9]$/.test(k) ? `press:key-${k}` : undefined))))))))
    const clean = normalizeActionKey(mapped)
    // `M12-2.2 P1-06`: Never mark keyboard `Escape` as `isDismissIcon` without a concrete pointer dismiss target;
    // prevents pressing Escape on a non-modal screen from vacuously satisfying dismiss verification.
    return clean
      ? { actionKey: clean, controlRole: 'unknown', isDismissIcon: false, isPauseToggle: false, isChoiceSlot: false }
      : undefined
  }

  if (action.op !== 'click')
    return undefined

  const enabled = observation.elements.filter(el => !el.disabled && el.tag !== 'canvas' && el.role !== 'link' && el.tag !== 'a')
  const target = action.ref
    ? observation.elements.find(el => el.ref === action.ref)
    : (action.x !== undefined && action.y !== undefined
        ? enabled.find(el =>
            action.x! >= el.bbox.x
            && action.x! <= el.bbox.x + el.bbox.width
            && action.y! >= el.bbox.y
            && action.y! <= el.bbox.y + el.bbox.height,
          )
        : undefined)

  if (!target)
    return undefined

  const label = `${target.name} ${target.description ?? ''}`.trim().toLowerCase()
  if (/top-right\s+close\/dismiss\s+icon/.test(label)) {
    return { actionKey: 'click:top-right-close', controlRole: 'icon', isDismissIcon: true, isPauseToggle: false, isChoiceSlot: false }
  }
  if (/panel-corner\s+close\/dismiss\s+icon/.test(label)) {
    return { actionKey: 'click:panel-close', controlRole: 'icon', isDismissIcon: true, isPauseToggle: false, isChoiceSlot: false }
  }
  if (/top-left\s+(?:icon|close)/.test(label)) {
    return { actionKey: 'click:top-left-icon', controlRole: 'icon', isDismissIcon: false, isPauseToggle: false, isChoiceSlot: false }
  }
  if (/^(?:pause|resume|unpause)(?:\s+(?:simulation|clock|time))?(?:\s*\([^()\n]{1,16}\))?$|\btactical\s+pause\b|战术暂停/.test(target.name.trim().toLowerCase())) {
    return { actionKey: 'click:pause-toggle', controlRole: 'toggle', isDismissIcon: false, isPauseToggle: true, isChoiceSlot: false }
  }
  if (/^(?:toggle\s+)?speed\s+\d+(?:\.\d+)?x(?:\s+or\s+\d+(?:\.\d+)?x)?$|\bslow[\s-]*time\b/.test(target.name.trim().toLowerCase())) {
    return { actionKey: 'click:speed-toggle', controlRole: 'toggle', isDismissIcon: false, isPauseToggle: false, isChoiceSlot: false }
  }
  if (/\b(?:trigger|activate|cast|use)\b[^()\n]{1,32}\bskill\b/.test(label)) {
    return { actionKey: 'click:skill-trigger', controlRole: 'button', isDismissIcon: false, isPauseToggle: false, isChoiceSlot: false }
  }
  const slotMatch = /grid\s+item\s+slot\s+#(\d{1,3})/i.exec(target.name)
  if (slotMatch?.[1]) {
    const clean = normalizeActionKey(`click:slot#${slotMatch[1]}`)
    if (clean)
      return { actionKey: clean, controlRole: 'grid_cell', isDismissIcon: false, isPauseToggle: false, isChoiceSlot: false }
  }

  // Ordinal choice/option slot inside active dialog or choice group (1-based index among enabled peers)
  const choicePeers = enabled.filter(el => el.inDialog || el.zone === 'choices' || el.role === 'option')
  const choiceIdx = choicePeers.indexOf(target)
  if (choiceIdx >= 0 && choicePeers.length >= 2 && choiceIdx < 99) {
    const clean = normalizeActionKey(`click:choice#${choiceIdx + 1}`)
    if (clean)
      return { actionKey: clean, controlRole: 'option', isDismissIcon: false, isPauseToggle: false, isChoiceSlot: true }
  }

  return undefined
}
