import type { SemanticPredicate } from '../objectives/predicates'

import * as v from 'valibot'

export const MAX_EPISTEMIC_HYPOTHESES = 3
export const COST_MICROS_PER_UNIT = 1_000_000
export const MAX_SAFE_PREDICATE_PATTERN_CHARS = 120
export const MAX_SAFE_REGEX_BODY_CHARS = 80
export const MAX_SAFE_PREDICATE_DEPTH = 3
export const MAX_SAFE_PREDICATE_NODES = 12
export const MAX_SKIPPED_REASON_CHARS = 64

/**
 * Converts a non-negative floating-point cost estimate into exact integer micro-units
 * (`1_000_000 = 1.0`). Any strictly positive input (`> 0`) converts to at least `1`
 * micro-unit so repeated small charges can never round down to zero (`P0-01` #5).
 */
export function toExactCostMicros(costUnits: number): number {
  if (!Number.isFinite(costUnits) || costUnits <= 0)
    return 0

  const rounded = Math.round(costUnits * COST_MICROS_PER_UNIT)
  return Math.max(1, Math.min(Number.MAX_SAFE_INTEGER, rounded))
}

export function fromCostMicrosToUnits(costMicros: number): number {
  if (!Number.isFinite(costMicros) || costMicros <= 0)
    return 0

  return costMicros / COST_MICROS_PER_UNIT
}

export type EscalationLevel
  = | 'E0_local_micro'
    | 'E1_local_mrs'
    | 'E2_epistemic_search'
    | 'E3_epistemic_consult'

export const EscalationLevelSchema = v.picklist([
  'E0_local_micro',
  'E1_local_mrs',
  'E2_epistemic_search',
  'E3_epistemic_consult',
])

export type EpistemicMode = 'off' | 'on_impasse'

export const EpistemicModeSchema = v.picklist(['off', 'on_impasse'])

export type EpistemicCapability = 'epistemic.search' | 'epistemic.consult'

export const EpistemicCapabilitySchema = v.picklist([
  'epistemic.search',
  'epistemic.consult',
])

export interface EpistemicPolicy {
  mode: EpistemicMode
  capabilities: EpistemicCapability[]
  maxConcurrentRequests: number
  maxRequestsPerCampaign: number
  maxCampaignCost?: number
  minDistinctLocalProbes?: number
  escalationCooldownSteps: number
  permitTtlSteps: number
  inFlightWatchdogSteps?: number
  inFlightWatchdogMs?: number
  blankCaptureCircuitThreshold?: number
  allowVisualEvidence: boolean
  persistVerifiedKnowledge: boolean
}

function createSafeBoundedIntegerSchema(min: number, max: number) {
  return v.pipe(
    v.number(),
    v.integer(),
    v.check((n: number) => Number.isSafeInteger(n), 'Must be a finite safe integer.'),
    v.minValue(min),
    v.maxValue(max),
  )
}

export const EpistemicPolicySchema = v.object({
  mode: EpistemicModeSchema,
  capabilities: v.pipe(v.array(EpistemicCapabilitySchema), v.maxLength(8)),
  maxConcurrentRequests: createSafeBoundedIntegerSchema(1, 8),
  maxRequestsPerCampaign: createSafeBoundedIntegerSchema(0, 512),
  maxCampaignCost: v.optional(v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1_000_000))),
  minDistinctLocalProbes: v.optional(createSafeBoundedIntegerSchema(1, 64)),
  escalationCooldownSteps: createSafeBoundedIntegerSchema(1, 256),
  permitTtlSteps: createSafeBoundedIntegerSchema(1, 64),
  inFlightWatchdogSteps: v.optional(createSafeBoundedIntegerSchema(1, 512)),
  inFlightWatchdogMs: v.optional(createSafeBoundedIntegerSchema(100, 600_000)),
  blankCaptureCircuitThreshold: v.optional(createSafeBoundedIntegerSchema(0, 64)),
  allowVisualEvidence: v.boolean(),
  persistVerifiedKnowledge: v.boolean(),
})

export const DEFAULT_EPISTEMIC_POLICY: EpistemicPolicy = {
  mode: 'off',
  capabilities: [],
  maxConcurrentRequests: 1,
  maxRequestsPerCampaign: 16,
  escalationCooldownSteps: 8,
  permitTtlSteps: 4,
  allowVisualEvidence: false,
  persistVerifiedKnowledge: true,
}

const FROZEN_VALIDATED_POLICIES = new WeakSet<object>()

function deepFreezePolicy(policy: EpistemicPolicy): EpistemicPolicy {
  Object.freeze(policy.capabilities)
  Object.freeze(policy)
  FROZEN_VALIDATED_POLICIES.add(policy)
  return policy
}

/**
 * Single-read authoritative `EpistemicPolicy` snapshotter & validator (`P0-01-B` R12 `C108-123, S890-1270, S4814-5010`):
 * - Reads every `EpistemicPolicy` property and `capabilities` element AT MOST ONCE (even if non-enumerable or backed by stateful getters).
 * - Validates against `EpistemicPolicySchema` ONCE and deep-freezes the resulting plain object + `capabilities` array.
 * - Re-passing an already-frozen policy from `FROZEN_VALIDATED_POLICIES` returns it immediately with zero re-reads.
 */
export function snapshotAndValidateEpistemicPolicy(
  rawPolicy: unknown,
): { readonly ok: true, readonly policy: EpistemicPolicy } | { readonly ok: false, readonly reason: string } {
  if (!rawPolicy || typeof rawPolicy !== 'object' || Array.isArray(rawPolicy))
    return { ok: false, reason: 'policy_not_object' }

  if (FROZEN_VALIDATED_POLICIES.has(rawPolicy))
    return { ok: true, policy: rawPolicy as EpistemicPolicy }

  try {
    const rec = rawPolicy as Record<string, unknown>
    const rawMode = rec.mode
    const rawCaps = rec.capabilities
    let copiedCaps: unknown = rawCaps
    if (Array.isArray(rawCaps)) {
      const capLen = rawCaps.length
      if (capLen > 8)
        return { ok: false, reason: 'capabilities_exceed_max_length' }
      const snapCaps: unknown[] = []
      for (let i = 0; i < capLen; i++)
        snapCaps.push(rawCaps[i])
      copiedCaps = [...new Set(snapCaps)]
    }

    const rawMaxConcurrent = rec.maxConcurrentRequests
    const rawMaxRequests = rec.maxRequestsPerCampaign
    const rawMaxCost = rec.maxCampaignCost
    const rawMinProbes = rec.minDistinctLocalProbes
    const rawCooldown = rec.escalationCooldownSteps
    const rawPermitTtl = rec.permitTtlSteps
    const rawWatchdogSteps = rec.inFlightWatchdogSteps
    const rawWatchdogMs = rec.inFlightWatchdogMs
    const rawBlankThreshold = rec.blankCaptureCircuitThreshold
    const rawAllowVisual = rec.allowVisualEvidence
    const rawPersistVerified = rec.persistVerifiedKnowledge

    const plainCandidate: Record<string, unknown> = {
      mode: rawMode,
      capabilities: copiedCaps,
      maxConcurrentRequests: rawMaxConcurrent,
      maxRequestsPerCampaign: rawMaxRequests,
      ...(rawMaxCost !== undefined ? { maxCampaignCost: rawMaxCost } : {}),
      ...(rawMinProbes !== undefined ? { minDistinctLocalProbes: rawMinProbes } : {}),
      escalationCooldownSteps: rawCooldown,
      permitTtlSteps: rawPermitTtl,
      ...(rawWatchdogSteps !== undefined ? { inFlightWatchdogSteps: rawWatchdogSteps } : {}),
      ...(rawWatchdogMs !== undefined ? { inFlightWatchdogMs: rawWatchdogMs } : {}),
      ...(rawBlankThreshold !== undefined ? { blankCaptureCircuitThreshold: rawBlankThreshold } : {}),
      allowVisualEvidence: rawAllowVisual,
      persistVerifiedKnowledge: rawPersistVerified,
    }

    const parsed = v.safeParse(EpistemicPolicySchema, plainCandidate)
    if (!parsed.success)
      return { ok: false, reason: 'policy_schema_invalid' }

    return { ok: true, policy: deepFreezePolicy(parsed.output) }
  }
  catch {
    return { ok: false, reason: 'policy_accessor_threw' }
  }
}

export function resolveEpistemicPolicy(overrides?: Partial<EpistemicPolicy>): EpistemicPolicy {
  if (!overrides) {
    return deepFreezePolicy(v.parse(EpistemicPolicySchema, {
      ...DEFAULT_EPISTEMIC_POLICY,
      capabilities: [...DEFAULT_EPISTEMIC_POLICY.capabilities],
    }))
  }

  // `P0-01-B` R12 (`C116-121`): Read every override property (including `overrides.capabilities`) AT MOST ONCE!
  const rec = overrides as Record<string, unknown>
  const hasKey = (k: string) => k in overrides
  const rawMode = hasKey('mode') ? rec.mode : undefined
  const rawCaps = hasKey('capabilities') ? rec.capabilities : undefined
  let resolvedCaps: unknown
  if (Array.isArray(rawCaps)) {
    const capLen = rawCaps.length
    const snapCaps: unknown[] = []
    for (let i = 0; i < Math.min(capLen, 16); i++)
      snapCaps.push(rawCaps[i])
    resolvedCaps = capLen > 8 ? snapCaps : [...new Set(snapCaps)]
  }
  else {
    resolvedCaps = rawCaps !== undefined ? rawCaps : [...DEFAULT_EPISTEMIC_POLICY.capabilities]
  }

  const rawMaxConcurrent = hasKey('maxConcurrentRequests') ? rec.maxConcurrentRequests : undefined
  const rawMaxRequests = hasKey('maxRequestsPerCampaign') ? rec.maxRequestsPerCampaign : undefined
  const rawMaxCost = hasKey('maxCampaignCost') ? rec.maxCampaignCost : undefined
  const rawMinProbes = hasKey('minDistinctLocalProbes') ? rec.minDistinctLocalProbes : undefined
  const rawCooldown = hasKey('escalationCooldownSteps') ? rec.escalationCooldownSteps : undefined
  const rawPermitTtl = hasKey('permitTtlSteps') ? rec.permitTtlSteps : undefined
  const rawWatchdogSteps = hasKey('inFlightWatchdogSteps') ? rec.inFlightWatchdogSteps : undefined
  const rawWatchdogMs = hasKey('inFlightWatchdogMs') ? rec.inFlightWatchdogMs : undefined
  const rawBlankThreshold = hasKey('blankCaptureCircuitThreshold') ? rec.blankCaptureCircuitThreshold : undefined
  const rawAllowVisual = hasKey('allowVisualEvidence') ? rec.allowVisualEvidence : undefined
  const rawPersistVerified = hasKey('persistVerifiedKnowledge') ? rec.persistVerifiedKnowledge : undefined

  const candidate: Record<string, unknown> = {
    mode: rawMode !== undefined ? rawMode : DEFAULT_EPISTEMIC_POLICY.mode,
    capabilities: resolvedCaps,
    maxConcurrentRequests: rawMaxConcurrent !== undefined ? rawMaxConcurrent : DEFAULT_EPISTEMIC_POLICY.maxConcurrentRequests,
    maxRequestsPerCampaign: rawMaxRequests !== undefined ? rawMaxRequests : DEFAULT_EPISTEMIC_POLICY.maxRequestsPerCampaign,
    ...(rawMaxCost !== undefined ? { maxCampaignCost: rawMaxCost } : {}),
    ...(rawMinProbes !== undefined ? { minDistinctLocalProbes: rawMinProbes } : {}),
    escalationCooldownSteps: rawCooldown !== undefined ? rawCooldown : DEFAULT_EPISTEMIC_POLICY.escalationCooldownSteps,
    permitTtlSteps: rawPermitTtl !== undefined ? rawPermitTtl : DEFAULT_EPISTEMIC_POLICY.permitTtlSteps,
    ...(rawWatchdogSteps !== undefined ? { inFlightWatchdogSteps: rawWatchdogSteps } : {}),
    ...(rawWatchdogMs !== undefined ? { inFlightWatchdogMs: rawWatchdogMs } : {}),
    ...(rawBlankThreshold !== undefined ? { blankCaptureCircuitThreshold: rawBlankThreshold } : {}),
    allowVisualEvidence: rawAllowVisual !== undefined ? rawAllowVisual : DEFAULT_EPISTEMIC_POLICY.allowVisualEvidence,
    persistVerifiedKnowledge: rawPersistVerified !== undefined ? rawPersistVerified : DEFAULT_EPISTEMIC_POLICY.persistVerifiedKnowledge,
  }

  return deepFreezePolicy(v.parse(EpistemicPolicySchema, candidate))
}

export type EpistemicImpasseCategory
  = | 'unknown_mechanic'
    | 'missing_prerequisite'
    | 'navigation_ambiguity'
    | 'perception_failure'
    | 'strategic_deadlock'
    | 'high_risk_unknown'

export const EpistemicImpasseCategorySchema = v.picklist([
  'unknown_mechanic',
  'missing_prerequisite',
  'navigation_ambiguity',
  'perception_failure',
  'strategic_deadlock',
  'high_risk_unknown',
])

const NonEmptyBoundedIdSchema = v.pipe(
  v.string(),
  v.trim(),
  v.minLength(1),
  v.maxLength(160),
)

const ExactUntrimmedBoundedIdSchema = v.pipe(
  v.string(),
  v.minLength(1),
  v.maxLength(160),
  v.check(
    (s: string) => s === s.trim() && s.length > 0,
    'Permit identifier/digest fields must not contain leading or trailing whitespace.',
  ),
)

const NonEmptyEvidenceRefsSchema = v.pipe(
  v.array(NonEmptyBoundedIdSchema),
  v.minLength(1),
  v.maxLength(64),
)

export interface EpistemicImpasse {
  readonly incidentId: string
  readonly semanticFingerprint: string
  readonly category: EpistemicImpasseCategory
  readonly blockedGoalId: string
  readonly blockedFrontierFingerprint?: string
  readonly decisionHubId?: string
  readonly distinctLocalProbes: number
  readonly contradictedPredictions: number
  readonly recoveryEventIds: readonly string[]
  readonly evidenceRefs: readonly string[]
  readonly unresolvedQuestion: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly detectedAtStep: number
}

export const EpistemicImpasseSchema = v.object({
  incidentId: NonEmptyBoundedIdSchema,
  semanticFingerprint: NonEmptyBoundedIdSchema,
  category: EpistemicImpasseCategorySchema,
  blockedGoalId: NonEmptyBoundedIdSchema,
  blockedFrontierFingerprint: v.optional(NonEmptyBoundedIdSchema),
  decisionHubId: v.optional(NonEmptyBoundedIdSchema),
  distinctLocalProbes: v.pipe(v.number(), v.integer(), v.minValue(0)),
  contradictedPredictions: v.pipe(v.number(), v.integer(), v.minValue(0)),
  recoveryEventIds: v.pipe(v.array(NonEmptyBoundedIdSchema), v.maxLength(64)),
  evidenceRefs: NonEmptyEvidenceRefsSchema,
  unresolvedQuestion: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(400)),
  timelineId: NonEmptyBoundedIdSchema,
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  detectedAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
})

export type GroundedQueryTermOrigin
  = | 'observed_title'
    | 'observed_dialogue'
    | 'observed_ui'
    | 'observed_visual'
    | 'generic_question'

export const SearchableGroundedQueryTermOriginSchema = v.picklist([
  'observed_title',
  'observed_dialogue',
  'observed_ui',
  'observed_visual',
])

export type SearchableGroundedQueryTermOrigin = v.InferOutput<typeof SearchableGroundedQueryTermOriginSchema>

export interface GroundedQueryTerm {
  readonly text: string
  readonly origin: SearchableGroundedQueryTermOrigin
  readonly evidenceRefs: readonly string[]
  readonly confidence: number
}

export const GroundedQueryTermSchema = v.object({
  text: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(160)),
  origin: SearchableGroundedQueryTermOriginSchema,
  evidenceRefs: NonEmptyEvidenceRefsSchema,
  confidence: v.pipe(v.number(), v.minValue(0), v.maxValue(1)),
})

export interface EpistemicFailedProbeSummary {
  readonly actionSummary: string
  readonly expectedEffect: string
  readonly observedEffect: string
  readonly evidenceRefs: readonly string[]
}

export const EpistemicFailedProbeSummarySchema = v.object({
  actionSummary: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(240)),
  expectedEffect: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(240)),
  observedEffect: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(240)),
  evidenceRefs: NonEmptyEvidenceRefsSchema,
})

export interface EpistemicEscalationPermit {
  readonly permitId: string
  readonly requestId: string
  readonly incidentId: string
  readonly impasseFingerprint: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly capability: EpistemicCapability
  readonly queryDigest: string
  readonly issuedAtStep: number
  readonly expiresAtStep: number
  readonly issuedAtCampaignStep: number
  readonly expiresAtCampaignStep: number
  readonly reservedCostMicros: number
  readonly allowVisualEvidence: boolean
}

export const EpistemicEscalationPermitSchema = v.pipe(
  v.object({
    permitId: ExactUntrimmedBoundedIdSchema,
    requestId: ExactUntrimmedBoundedIdSchema,
    incidentId: ExactUntrimmedBoundedIdSchema,
    impasseFingerprint: ExactUntrimmedBoundedIdSchema,
    timelineId: ExactUntrimmedBoundedIdSchema,
    timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
    capability: EpistemicCapabilitySchema,
    queryDigest: ExactUntrimmedBoundedIdSchema,
    issuedAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
    expiresAtStep: v.pipe(v.number(), v.integer(), v.minValue(1)),
    issuedAtCampaignStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
    expiresAtCampaignStep: v.pipe(v.number(), v.integer(), v.minValue(1)),
    reservedCostMicros: v.pipe(v.number(), v.integer(), v.minValue(0)),
    allowVisualEvidence: v.boolean(),
  }),
  v.check(
    permit => permit.expiresAtStep >= permit.issuedAtStep
      && permit.expiresAtCampaignStep >= permit.issuedAtCampaignStep,
    'EpistemicEscalationPermit expiry steps must be >= issued steps.',
  ),
)

/**
 * Validates that a `text_matches` pattern compiled from untrusted external web/mentor
 * text is strictly bounded and free of catastrophic regex backtracking (ReDoS),
 * lookaround assertions, backreferences, control characters, or invalid syntax.
 */
export function isSafeBoundedPredicatePattern(rawPattern: string): boolean {
  const trimmed = rawPattern.trim()
  if (trimmed.length === 0 || trimmed.length > MAX_SAFE_PREDICATE_PATTERN_CHARS)
    return false

  for (let i = 0; i < trimmed.length; i++) {
    const code = trimmed.charCodeAt(i)
    if (code < 0x20 || code === 0x7F)
      return false
  }

  const regexLiteralMatch = /^\/(.+)\/([gimsuy]*)$/.exec(trimmed)
  if (!regexLiteralMatch)
    return true

  const body = regexLiteralMatch[1]!
  const flags = regexLiteralMatch[2] ?? ''
  if (body.length === 0 || body.length > MAX_SAFE_REGEX_BODY_CHARS)
    return false

  if (!/^[imsu]*$/.test(flags) || new Set(flags).size !== flags.length)
    return false

  if (/\\[1-9]|\\k<|\(\?(?:=|<[=!]|!)/.test(body))
    return false

  let inCharClass = false
  for (let i = 0; i < body.length; i++) {
    const ch = body[i]!
    if (ch === '\\') {
      i += 1
      continue
    }
    if (ch === '[') {
      inCharClass = true
      continue
    }
    if (ch === ']' && inCharClass) {
      inCharClass = false
      continue
    }
    if (!inCharClass && ch === ')') {
      let nextIdx = i + 1
      while (nextIdx < body.length && body[nextIdx] === ' ')
        nextIdx += 1
      const nextCh = body[nextIdx]
      if (nextCh === '+' || nextCh === '*' || nextCh === '?' || nextCh === '{')
        return false
    }
  }

  if (/(?:[+*]|\{\d+(?:,\d*)?\})\s*[+*?{]/.test(body))
    return false

  const braceMatches = body.matchAll(/\{(\d+)(?:,(\d*))?\}/g)
  for (const m of braceMatches) {
    const lower = Number(m[1])
    const upperRaw = m[2]
    if (upperRaw === '')
      return false
    const upper = upperRaw !== undefined ? Number(upperRaw) : lower
    if (!Number.isFinite(lower) || !Number.isFinite(upper) || lower > 16 || upper > 16 || upper < lower)
      return false
  }

  const wildcardMatches = body.match(/\.[+*]/g)
  if (wildcardMatches && wildcardMatches.length > 1)
    return false

  try {
    const compiled = new RegExp(body, flags)
    return Boolean(compiled)
  }
  catch {
    return false
  }
}

export type MaterializeBoundedPlainDataResult<T = unknown>
  = | { readonly ok: true, readonly value: T }
    | { readonly ok: false, readonly reason: string, readonly thrownValue?: unknown, readonly didThrow?: boolean }

export type MaterializationMemoEntry
  = | { readonly kind: 'visiting' }
    | {
      readonly kind: 'materialized'
      readonly value: unknown
      readonly subtreeNodeCount: number
      readonly subtreeHeight: number
    }

export interface MaterializationMemoContext {
  readonly stateBySource: WeakMap<object, MaterializationMemoEntry>
  totalNodes: number
}

export function createMaterializationMemoContext(): MaterializationMemoContext {
  return {
    stateBySource: new WeakMap<object, MaterializationMemoEntry>(),
    totalNodes: 0,
  }
}

export interface MaterializeBoundedPlainDataOptions {
  readonly maxDepth?: number
  readonly maxArrayLength?: number
  readonly maxObjectKeys?: number
  readonly maxTotalNodes?: number
  readonly useNullPrototypeObjects?: boolean
  readonly memoContext?: MaterializationMemoContext
}

function definePlainEnumerableProperty(target: Record<string, unknown>, key: string, value: unknown): void {
  Object.defineProperty(target, key, {
    value,
    writable: true,
    enumerable: true,
    configurable: true,
  })
}

/**
 * Iterative (explicit-stack, zero JS call-stack recursion) single-read plain-data materializer
 * (`P2-04`, `P0-02-A`, `P1-06-A` R12/R13):
 * - Reads every own property (`Object.getOwnPropertyNames`, including non-enumerable own keys and `'__proto__'`)
 *   and every array slot AT MOST ONCE — including when the same source object/array is referenced multiple
 *   times inside one tree or across sibling fields sharing `memoContext` (`P0-02-A` R13).
 * - Rejects cycles, excessive depth/width/expanded-node counts (preventing DAG serialization bombs),
 *   functions/symbols/exotic host instances, and throwing getters.
 * - Produces a 100% detached plain data tree containing ZERO getter/setter accessors.
 */
export function materializeBoundedPlainData<T = unknown>(
  raw: unknown,
  options: MaterializeBoundedPlainDataOptions = {},
): MaterializeBoundedPlainDataResult<T> {
  const maxDepth = options.maxDepth ?? 12
  const maxArrayLength = options.maxArrayLength ?? 256
  const maxObjectKeys = options.maxObjectKeys ?? 128
  const maxTotalNodes = options.maxTotalNodes ?? 4_096
  const useNullProto = options.useNullPrototypeObjects === true
  const memoCtx = options.memoContext ?? createMaterializationMemoContext()

  if (raw === null || raw === undefined || typeof raw === 'boolean' || typeof raw === 'number' || typeof raw === 'string')
    return { ok: true, value: raw as T }

  if (typeof raw !== 'object')
    return { ok: false, reason: 'unsupported_primitive_or_function' }

  interface RootHolder {
    root?: unknown
  }
  const holder: RootHolder = {}

  interface ExitStackFrame {
    readonly kind: 'exit'
    readonly sourceObj: object
    readonly materializedObj: unknown
    readonly nodesAtEntry: number
    readonly parentExitFrame?: ExitStackFrame
    childMaxHeight: number
  }

  type StackFrame
    = | {
      readonly kind: 'enter'
      readonly source: unknown
      readonly depth: number
      readonly assign: (val: unknown) => void
      readonly parentExitFrame?: ExitStackFrame
    }
    | ExitStackFrame

  const stack: StackFrame[] = [
    {
      kind: 'enter',
      source: raw,
      depth: 0,
      assign: (v) => { holder.root = v },
    },
  ]

  try {
    while (stack.length > 0) {
      const frame = stack.pop()!
      if (frame.kind === 'exit') {
        const subtreeNodeCount = 1 + Math.max(0, memoCtx.totalNodes - frame.nodesAtEntry)
        const subtreeHeight = frame.childMaxHeight
        if (frame.parentExitFrame)
          frame.parentExitFrame.childMaxHeight = Math.max(frame.parentExitFrame.childMaxHeight, subtreeHeight + 1)
        memoCtx.stateBySource.set(frame.sourceObj, {
          kind: 'materialized',
          value: frame.materializedObj,
          subtreeNodeCount,
          subtreeHeight,
        })
        continue
      }

      const val = frame.source
      if (val === null || val === undefined || typeof val === 'boolean' || typeof val === 'number' || typeof val === 'string') {
        frame.assign(val)
        continue
      }

      if (typeof val !== 'object')
        return { ok: false, reason: 'unsupported_primitive_or_function' }

      if (frame.depth > maxDepth)
        return { ok: false, reason: 'max_depth_exceeded' }

      const memoState = memoCtx.stateBySource.get(val)
      if (memoState) {
        if (memoState.kind === 'visiting')
          return { ok: false, reason: 'cyclic_structure' }
        if (frame.depth + memoState.subtreeHeight > maxDepth)
          return { ok: false, reason: 'max_depth_exceeded' }
        memoCtx.totalNodes += memoState.subtreeNodeCount
        if (memoCtx.totalNodes > maxTotalNodes)
          return { ok: false, reason: 'max_nodes_exceeded' }
        if (frame.parentExitFrame)
          frame.parentExitFrame.childMaxHeight = Math.max(frame.parentExitFrame.childMaxHeight, memoState.subtreeHeight + 1)
        frame.assign(memoState.value)
        continue
      }

      memoCtx.totalNodes += 1
      if (memoCtx.totalNodes > maxTotalNodes)
        return { ok: false, reason: 'max_nodes_exceeded' }
      const nodesAtEntry = memoCtx.totalNodes

      if (Array.isArray(val)) {
        const len = val.length
        if (!Number.isInteger(len) || len < 0 || len > maxArrayLength)
          return { ok: false, reason: 'max_array_length_exceeded' }

        const outArr = Array.from({ length: len })
        frame.assign(outArr)
        memoCtx.stateBySource.set(val, { kind: 'visiting' })
        const exitFrame: ExitStackFrame = {
          kind: 'exit',
          sourceObj: val,
          materializedObj: outArr,
          nodesAtEntry,
          parentExitFrame: frame.parentExitFrame,
          childMaxHeight: 0,
        }
        stack.push(exitFrame)

        // Read elements left-to-right ONCE before pushing child frames onto LIFO stack!
        const singleReadItems: unknown[] = Array.from({ length: len })
        for (let i = 0; i < len; i++)
          singleReadItems[i] = val[i]

        for (let i = len - 1; i >= 0; i--) {
          const idx = i
          stack.push({
            kind: 'enter',
            source: singleReadItems[idx],
            depth: frame.depth + 1,
            parentExitFrame: exitFrame,
            assign: (childVal) => { outArr[idx] = childVal },
          })
        }
        continue
      }

      const proto = Object.getPrototypeOf(val)
      if (proto !== Object.prototype && proto !== null)
        return { ok: false, reason: 'unsupported_exotic_object' }

      const ownKeys = Object.getOwnPropertyNames(val)
      if (ownKeys.length > maxObjectKeys)
        return { ok: false, reason: 'max_object_keys_exceeded' }

      const outObj: Record<string, unknown> = useNullProto ? Object.create(null) : {}
      frame.assign(outObj)
      memoCtx.stateBySource.set(val, { kind: 'visiting' })
      const exitFrame: ExitStackFrame = {
        kind: 'exit',
        sourceObj: val,
        materializedObj: outObj,
        nodesAtEntry,
        parentExitFrame: frame.parentExitFrame,
        childMaxHeight: 0,
      }
      stack.push(exitFrame)

      const rec = val as Record<string, unknown>
      const singleReadEntries: Array<{ readonly key: string, readonly value: unknown }> = []
      for (const k of ownKeys) {
        if (!Object.hasOwn(rec, k))
          continue
        singleReadEntries.push({ key: k, value: rec[k] })
      }

      for (let i = singleReadEntries.length - 1; i >= 0; i--) {
        const entry = singleReadEntries[i]!
        stack.push({
          kind: 'enter',
          source: entry.value,
          depth: frame.depth + 1,
          parentExitFrame: exitFrame,
          assign: (childVal) => {
            definePlainEnumerableProperty(outObj, entry.key, childVal)
          },
        })
      }
    }

    return { ok: true, value: holder.root as T }
  }
  catch (err) {
    return { ok: false, reason: 'accessor_threw', thrownValue: err, didThrow: true }
  }
}

/**
 * Single-pass iterative bounded AST validator AND plain-data materializer for `SemanticPredicate` (`P2-04` R12 `C401-484, C656-667`).
 * Reads `kind`, `predicates`, and leaf fields AT MOST ONCE into a getter-free plain object tree so
 * Valibot parsing operates strictly on the verified snapshot rather than re-reading live caller getters.
 */
export function materializeBoundedRawPredicateAst(raw: unknown): MaterializeBoundedPlainDataResult<Record<string, unknown>> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw))
    return { ok: false, reason: 'predicate_not_object' }

  // Each compound `all`/`any` predicate level adds 2 JS container hops (object -> `predicates` array -> child object).
  const mat = materializeBoundedPlainData<Record<string, unknown>>(raw, {
    maxDepth: MAX_SAFE_PREDICATE_DEPTH * 2 + 2,
    maxArrayLength: 6,
    maxObjectKeys: 12,
    maxTotalNodes: MAX_SAFE_PREDICATE_NODES * 4,
  })
  if (!mat.ok)
    return mat

  // Validate exact predicate AST depth (`<= MAX_SAFE_PREDICATE_DEPTH`), branching (`1..6`), and predicate-node count (`<= MAX_SAFE_PREDICATE_NODES`) on the plain snapshot!
  const stack: Array<{ readonly node: unknown, readonly depth: number }> = [{ node: mat.value, depth: 0 }]
  let totalPredicateNodes = 0

  while (stack.length > 0) {
    const current = stack.pop()!
    if (!current.node || typeof current.node !== 'object' || Array.isArray(current.node))
      return { ok: false, reason: 'invalid_predicate_node' }

    if (current.depth > MAX_SAFE_PREDICATE_DEPTH)
      return { ok: false, reason: 'predicate_depth_exceeded' }

    totalPredicateNodes += 1
    if (totalPredicateNodes > MAX_SAFE_PREDICATE_NODES)
      return { ok: false, reason: 'predicate_nodes_exceeded' }

    const record = current.node as { kind?: unknown, predicates?: unknown }
    if (typeof record.kind !== 'string')
      return { ok: false, reason: 'missing_predicate_kind' }

    if (record.kind === 'all' || record.kind === 'any') {
      if (!Array.isArray(record.predicates) || record.predicates.length === 0 || record.predicates.length > 6)
        return { ok: false, reason: 'invalid_compound_predicates_width' }

      for (let i = record.predicates.length - 1; i >= 0; i--) {
        stack.push({
          node: record.predicates[i],
          depth: current.depth + 1,
        })
      }
    }
  }

  if (totalPredicateNodes < 1 || totalPredicateNodes > MAX_SAFE_PREDICATE_NODES)
    return { ok: false, reason: 'predicate_nodes_out_of_bounds' }

  return mat
}

/**
 * Non-recursive (explicit stack) raw AST depth, branching-width, and node-count pre-check (`P2-04`).
 */
export function hasBoundedRawPredicateAst(raw: unknown): boolean {
  return materializeBoundedRawPredicateAst(raw).ok
}

export function materializeBoundedRawObservableSignalAst(rawSig: unknown): MaterializeBoundedPlainDataResult<Record<string, unknown>> {
  if (!rawSig || typeof rawSig !== 'object' || Array.isArray(rawSig))
    return { ok: false, reason: 'signal_not_object' }

  try {
    const proto = Object.getPrototypeOf(rawSig)
    if (proto !== Object.prototype && proto !== null)
      return { ok: false, reason: 'signal_exotic_object' }

    const rec = rawSig as Record<string, unknown>
    const rawKind = rec.kind
    if (typeof rawKind !== 'string')
      return { ok: false, reason: 'signal_missing_kind' }

    if (rawKind === 'predicate_became_true') {
      const rawPred = rec.predicate
      const predMat = materializeBoundedRawPredicateAst(rawPred)
      if (!predMat.ok)
        return predMat
      return {
        ok: true,
        value: {
          kind: 'predicate_became_true',
          predicate: predMat.value,
        },
      }
    }

    if (rawKind === 'resource_delta') {
      const channelId = rec.channelId
      const minimumDelta = rec.minimumDelta
      return {
        ok: true,
        value: {
          kind: 'resource_delta',
          channelId,
          minimumDelta,
        },
      }
    }

    if (rawKind === 'capability_unlocked') {
      const capabilityKey = rec.capabilityKey
      return {
        ok: true,
        value: {
          kind: 'capability_unlocked',
          capabilityKey,
        },
      }
    }

    if (rawKind === 'verified_transition') {
      const targetFingerprint = rec.targetFingerprint
      return {
        ok: true,
        value: {
          kind: 'verified_transition',
          targetFingerprint,
        },
      }
    }

    return { ok: false, reason: 'signal_unknown_kind' }
  }
  catch (err) {
    return { ok: false, reason: 'signal_accessor_threw', thrownValue: err, didThrow: true }
  }
}

/**
 * Non-recursive raw AST pre-check for `ObservableSignal` (`P2-04`).
 */
export function hasBoundedRawObservableSignalAst(rawSig: unknown): boolean {
  return materializeBoundedRawObservableSignalAst(rawSig).ok
}

/**
 * Single-read explicit field constructor for `EpistemicProbeContract` (`P1-04` R12 `S3577-3582, S8165-8175`):
 * - Explicitly captures `actionOp`, `targetNameIncludes`, `targetRef`, `key`, and `normalizedArgs` ONCE
 *   (capturing non-enumerable own `targetRef` / `normalizedArgs` keys too, NEVER using `...rawContract`!).
 */
export function snapshotSingleReadProbeContract(rawContract: unknown): MaterializeBoundedPlainDataResult<Record<string, unknown>> {
  if (!rawContract || typeof rawContract !== 'object' || Array.isArray(rawContract))
    return { ok: false, reason: 'probe_contract_not_object' }

  try {
    const proto = Object.getPrototypeOf(rawContract)
    if (proto !== Object.prototype && proto !== null)
      return { ok: false, reason: 'probe_contract_exotic_object' }

    const rec = rawContract as Record<string, unknown>
    const hasOwn = (k: string) => Object.hasOwn(rec, k)
    const rawActionOp = hasOwn('actionOp') ? rec.actionOp : undefined
    const rawTargetNameIncludes = hasOwn('targetNameIncludes') ? rec.targetNameIncludes : undefined
    const rawTargetRef = hasOwn('targetRef') ? rec.targetRef : undefined
    const rawKey = hasOwn('key') ? rec.key : undefined
    const rawNormalizedArgs = hasOwn('normalizedArgs') ? rec.normalizedArgs : undefined

    let plainNormalizedArgs: unknown = rawNormalizedArgs
    if (rawNormalizedArgs !== undefined) {
      if (!rawNormalizedArgs || typeof rawNormalizedArgs !== 'object' || Array.isArray(rawNormalizedArgs))
        return { ok: false, reason: 'normalized_args_not_object' }
      const argsProto = Object.getPrototypeOf(rawNormalizedArgs)
      if (argsProto !== Object.prototype && argsProto !== null)
        return { ok: false, reason: 'normalized_args_exotic_object' }

      const argKeys = Object.getOwnPropertyNames(rawNormalizedArgs)
      if (argKeys.length > 8)
        return { ok: false, reason: 'normalized_args_exceed_max_keys' }

      const argsCopy: Record<string, unknown> = {}
      const argsRec = rawNormalizedArgs as Record<string, unknown>
      for (const k of argKeys) {
        if (!Object.hasOwn(argsRec, k))
          continue
        definePlainEnumerableProperty(argsCopy, k, argsRec[k])
      }
      plainNormalizedArgs = argsCopy
    }

    const out: Record<string, unknown> = {
      actionOp: rawActionOp,
      ...(rawTargetNameIncludes !== undefined ? { targetNameIncludes: rawTargetNameIncludes } : {}),
      ...(rawTargetRef !== undefined ? { targetRef: rawTargetRef } : {}),
      ...(rawKey !== undefined ? { key: rawKey } : {}),
      ...(plainNormalizedArgs !== undefined ? { normalizedArgs: plainNormalizedArgs } : {}),
    }
    return { ok: true, value: out }
  }
  catch (err) {
    return { ok: false, reason: 'probe_contract_accessor_threw', thrownValue: err, didThrow: true }
  }
}

export interface MaterializedPlainCandidateDraftShape {
  readonly affordanceId?: unknown
  readonly blockedGoalId?: unknown
  readonly claim?: unknown
  readonly proposedProbe?: unknown
  readonly probeContract: Record<string, unknown>
  readonly preconditions: readonly Record<string, unknown>[]
  readonly expectedObservableSignal: readonly Record<string, unknown>[]
  readonly falsificationSignals: readonly Record<string, unknown>[]
  readonly estimatedStepsToVerificationPoint?: unknown
  readonly maximumProbes?: unknown
  readonly sourceEvidenceRefs?: readonly unknown[]
  readonly hasInvalidSourceEvidenceRefs?: boolean
}

export interface MaterializeCandidateDraftAstOptions {
  readonly requireOwnPreconditions?: boolean
}

/**
 * Single-pass non-recursive materializer for a candidate draft or registered affordance (`P2-04`, `P1-04`, `P2-A-1` R12/R13).
 * - Reads every field (`probeContract`, `preconditions`, `expectedObservableSignal`, `falsificationSignals`,
 *   `sourceEvidenceRefs`) AT MOST ONCE into plain data, caching each array `.length` once before bounds check.
 * - When `requireOwnPreconditions: true` (registered obstacle affordances, `P1-04` R13), strictly requires an
 *   explicit own `preconditions` array (`[]` allowed; missing, `undefined`, prototype-inherited, or non-array rejected!).
 */
export function materializeBoundedRawCandidateDraftAst(
  rawDraft: unknown,
  options: MaterializeCandidateDraftAstOptions = {},
): MaterializeBoundedPlainDataResult<MaterializedPlainCandidateDraftShape> {
  if (!rawDraft || typeof rawDraft !== 'object' || Array.isArray(rawDraft))
    return { ok: false, reason: 'draft_not_object' }

  try {
    const rec = rawDraft as Record<string, unknown>
    const hasOwn = (k: string) => Object.hasOwn(rec, k)
    // Materialize and bound-check AST fields (`probeContract`, `preconditions`, `expectedObservableSignal`,
    // `falsificationSignals`) FIRST so oversized/malformed ASTs short-circuit immediately before reading scalar/ref fields!
    const rawProbeContract = hasOwn('probeContract') ? rec.probeContract : undefined
    const contractMat = snapshotSingleReadProbeContract(rawProbeContract)
    if (!contractMat.ok)
      return contractMat

    const hasOwnPreconditions = hasOwn('preconditions')
    if (options.requireOwnPreconditions === true && !hasOwnPreconditions)
      return { ok: false, reason: 'missing_required_own_preconditions' }

    const rawPreconditions = hasOwnPreconditions ? rec.preconditions : undefined
    if (options.requireOwnPreconditions === true && rawPreconditions === undefined)
      return { ok: false, reason: 'missing_required_own_preconditions' }

    const preconditions: Record<string, unknown>[] = []
    if (rawPreconditions !== undefined) {
      if (!Array.isArray(rawPreconditions))
        return { ok: false, reason: 'preconditions_invalid_or_too_many' }
      const preLen = rawPreconditions.length
      if (!Number.isInteger(preLen) || preLen < 0 || preLen > 8)
        return { ok: false, reason: 'preconditions_invalid_or_too_many' }
      for (let i = 0; i < preLen; i++) {
        const pMat = materializeBoundedRawPredicateAst(rawPreconditions[i])
        if (!pMat.ok)
          return pMat
        preconditions.push(pMat.value)
      }
    }

    const rawExpected = hasOwn('expectedObservableSignal') ? rec.expectedObservableSignal : undefined
    if (!Array.isArray(rawExpected))
      return { ok: false, reason: 'expected_signals_invalid_or_out_of_bounds' }
    const expectedLen = rawExpected.length
    if (!Number.isInteger(expectedLen) || expectedLen === 0 || expectedLen > 6)
      return { ok: false, reason: 'expected_signals_invalid_or_out_of_bounds' }
    const expectedObservableSignal: Record<string, unknown>[] = []
    for (let i = 0; i < expectedLen; i++) {
      const sMat = materializeBoundedRawObservableSignalAst(rawExpected[i])
      if (!sMat.ok)
        return sMat
      expectedObservableSignal.push(sMat.value)
    }

    const rawFalsify = hasOwn('falsificationSignals') ? rec.falsificationSignals : undefined
    if (!Array.isArray(rawFalsify))
      return { ok: false, reason: 'falsification_signals_invalid_or_out_of_bounds' }
    const falsifyLen = rawFalsify.length
    if (!Number.isInteger(falsifyLen) || falsifyLen === 0 || falsifyLen > 6)
      return { ok: false, reason: 'falsification_signals_invalid_or_out_of_bounds' }
    const falsificationSignals: Record<string, unknown>[] = []
    for (let i = 0; i < falsifyLen; i++) {
      const sMat = materializeBoundedRawObservableSignalAst(rawFalsify[i])
      if (!sMat.ok)
        return sMat
      falsificationSignals.push(sMat.value)
    }

    const rawAffordanceId = hasOwn('affordanceId') ? rec.affordanceId : undefined
    const rawBlockedGoalId = hasOwn('blockedGoalId') ? rec.blockedGoalId : undefined
    const rawClaim = hasOwn('claim') ? rec.claim : undefined
    const rawProposedProbe = hasOwn('proposedProbe') ? rec.proposedProbe : undefined
    const rawEstSteps = hasOwn('estimatedStepsToVerificationPoint') ? rec.estimatedStepsToVerificationPoint : undefined
    const rawMaxProbes = hasOwn('maximumProbes') ? rec.maximumProbes : undefined
    const rawSourceRefs = hasOwn('sourceEvidenceRefs') ? rec.sourceEvidenceRefs : undefined

    let copiedSourceRefs: unknown[] | undefined
    let hasInvalidSourceRefs = false
    if (rawSourceRefs !== undefined) {
      if (!Array.isArray(rawSourceRefs)) {
        hasInvalidSourceRefs = true
      }
      else {
        const refLen = rawSourceRefs.length
        if (!Number.isInteger(refLen) || refLen < 0 || refLen > 16) {
          hasInvalidSourceRefs = true
        }
        else {
          copiedSourceRefs = []
          for (let i = 0; i < refLen; i++)
            copiedSourceRefs.push(rawSourceRefs[i])
        }
      }
    }

    return {
      ok: true,
      value: {
        ...(rawAffordanceId !== undefined ? { affordanceId: rawAffordanceId } : {}),
        ...(rawBlockedGoalId !== undefined ? { blockedGoalId: rawBlockedGoalId } : {}),
        ...(rawClaim !== undefined ? { claim: rawClaim } : {}),
        ...(rawProposedProbe !== undefined ? { proposedProbe: rawProposedProbe } : {}),
        probeContract: contractMat.value,
        preconditions,
        expectedObservableSignal,
        falsificationSignals,
        ...(rawEstSteps !== undefined ? { estimatedStepsToVerificationPoint: rawEstSteps } : {}),
        ...(rawMaxProbes !== undefined ? { maximumProbes: rawMaxProbes } : {}),
        ...(copiedSourceRefs !== undefined ? { sourceEvidenceRefs: copiedSourceRefs } : {}),
        ...(hasInvalidSourceRefs ? { hasInvalidSourceEvidenceRefs: true } : {}),
      },
    }
  }
  catch (err) {
    return { ok: false, reason: 'draft_accessor_threw', thrownValue: err, didThrow: true }
  }
}

export function materializeBoundedRegisteredAffordanceAst(
  rawAffordance: unknown,
): MaterializeBoundedPlainDataResult<MaterializedPlainCandidateDraftShape> {
  return materializeBoundedRawCandidateDraftAst(rawAffordance, { requireOwnPreconditions: true })
}

/**
 * Non-recursive raw AST pre-check for an entire candidate draft (`P2-04`).
 */
export function hasBoundedRawCandidateDraftAst(rawDraft: unknown): boolean {
  return materializeBoundedRawCandidateDraftAst(rawDraft).ok
}

const BoundedPredicateTextSchema = v.pipe(
  v.string(),
  v.trim(),
  v.minLength(1),
  v.maxLength(MAX_SAFE_PREDICATE_PATTERN_CHARS),
)

const RawSafeSemanticPredicateNodeSchema: v.GenericSchema<SemanticPredicate> = v.lazy(() =>
  v.variant('kind', [
    v.object({
      kind: v.literal('text_matches'),
      pattern: v.pipe(
        BoundedPredicateTextSchema,
        v.check(isSafeBoundedPredicatePattern, 'Unsafe or oversized text_matches pattern rejected.'),
      ),
    }),
    v.object({
      kind: v.literal('element_present'),
      nameIncludes: BoundedPredicateTextSchema,
      role: v.optional(BoundedPredicateTextSchema),
      enabledOnly: v.optional(v.boolean()),
      highlightedOnly: v.optional(v.boolean()),
    }),
    v.object({
      kind: v.literal('element_absent'),
      nameIncludes: BoundedPredicateTextSchema,
    }),
    v.object({
      kind: v.literal('scene_changed_from'),
      sceneKey: BoundedPredicateTextSchema,
    }),
    v.object({
      kind: v.literal('scene_matches'),
      prefixOrExact: BoundedPredicateTextSchema,
    }),
    v.object({
      kind: v.literal('no_active_dialog'),
      minStableFrames: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(10))),
    }),
    v.object({
      kind: v.literal('score_at_least'),
      minScore: v.pipe(v.number(), v.check((n: number) => Number.isFinite(n), 'minScore must be finite.')),
    }),
    v.object({
      kind: v.literal('score_increased'),
      baselineScore: v.optional(v.pipe(v.number(), v.check((n: number) => Number.isFinite(n), 'baselineScore must be finite.'))),
    }),
    v.object({
      kind: v.literal('surface_changed'),
      baselineHash: v.optional(BoundedPredicateTextSchema),
    }),
    v.object({
      kind: v.literal('canonical_progress'),
    }),
    v.object({
      kind: v.literal('entity_attr_equals'),
      entityKey: BoundedPredicateTextSchema,
      attr: BoundedPredicateTextSchema,
      expected: v.union([
        BoundedPredicateTextSchema,
        v.pipe(v.number(), v.check((n: number) => Number.isFinite(n), 'expected number must be finite.')),
        v.boolean(),
      ]),
    }),
    v.object({
      kind: v.literal('entity_attr_increased'),
      entityKey: BoundedPredicateTextSchema,
      attr: BoundedPredicateTextSchema,
      baselineValue: v.pipe(v.number(), v.check((n: number) => Number.isFinite(n), 'baselineValue must be finite.')),
      minDelta: v.optional(v.pipe(v.number(), v.check((n: number) => Number.isFinite(n) && n >= 0, 'minDelta must be finite and >= 0.'))),
    }),
    v.object({
      kind: v.literal('all'),
      predicates: v.pipe(v.array(RawSafeSemanticPredicateNodeSchema), v.minLength(1), v.maxLength(6)),
    }),
    v.object({
      kind: v.literal('any'),
      predicates: v.pipe(v.array(RawSafeSemanticPredicateNodeSchema), v.minLength(1), v.maxLength(6)),
    }),
  ]),
)

function measurePlainPredicateComplexity(
  plainPredicate: SemanticPredicate,
  depth = 0,
): { valid: boolean, nodes: number } {
  if (depth > MAX_SAFE_PREDICATE_DEPTH)
    return { valid: false, nodes: MAX_SAFE_PREDICATE_NODES + 1 }

  if (plainPredicate.kind === 'all' || plainPredicate.kind === 'any') {
    const len = plainPredicate.predicates.length
    if (len === 0 || len > 6)
      return { valid: false, nodes: MAX_SAFE_PREDICATE_NODES + 1 }

    let totalNodes = 1
    for (let i = 0; i < len; i++) {
      const childRes = measurePlainPredicateComplexity(plainPredicate.predicates[i]!, depth + 1)
      if (!childRes.valid)
        return childRes
      totalNodes += childRes.nodes
      if (totalNodes > MAX_SAFE_PREDICATE_NODES)
        return { valid: false, nodes: totalNodes }
    }
    return { valid: true, nodes: totalNodes }
  }

  if (plainPredicate.kind === 'text_matches' && !isSafeBoundedPredicatePattern(plainPredicate.pattern))
    return { valid: false, nodes: 1 }

  return { valid: true, nodes: 1 }
}

/**
 * Single-read bounded safety validator (`P2-04` R13 `C1003-1005`):
 * Materializes `predicate` ONCE into a plain getter-free AST snapshot and runs all complexity/pattern
 * checks strictly on that plain snapshot (zero re-read of caller properties!).
 */
export function isSafeBoundedSemanticPredicate(predicate: SemanticPredicate): boolean {
  const mat = materializeBoundedRawPredicateAst(predicate)
  if (!mat.ok)
    return false
  const parsed = v.safeParse(RawSafeSemanticPredicateNodeSchema, mat.value)
  if (!parsed.success)
    return false
  return measurePlainPredicateComplexity(parsed.output, 0).valid
}

function evaluatePlainStrongVerificationPredicate(plainPredicate: SemanticPredicate): boolean {
  switch (plainPredicate.kind) {
    case 'scene_changed_from':
    case 'no_active_dialog':
    case 'surface_changed':
    case 'canonical_progress':
      return false

    case 'text_matches': {
      const trimmed = plainPredicate.pattern.trim()
      if (!isSafeBoundedPredicatePattern(trimmed))
        return false
      const regexLiteral = /^\/(.+)\/[gimsuy]*$/.exec(trimmed)
      const core = (regexLiteral ? regexLiteral[1]! : trimmed).replace(/[.*+?^$()[\]{}|\\/\s]+/g, '')
      return core.length >= 3
    }

    case 'element_present':
    case 'element_absent':
      return plainPredicate.nameIncludes.trim().length >= 2

    case 'scene_matches':
      return plainPredicate.prefixOrExact.trim().length >= 2

    case 'score_at_least':
    case 'score_increased':
      return true

    case 'entity_attr_equals':
    case 'entity_attr_increased':
      return plainPredicate.entityKey.trim().length >= 1 && plainPredicate.attr.trim().length >= 1

    case 'all':
      return plainPredicate.predicates.length > 0
        && plainPredicate.predicates.some(child => evaluatePlainStrongVerificationPredicate(child))

    case 'any':
      return plainPredicate.predicates.length > 0
        && plainPredicate.predicates.every(child => evaluatePlainStrongVerificationPredicate(child))

    default:
      return false
  }
}

/**
 * Single-read recursive predicate strength analyzer (`P0-02` #7, `F1`, `P2-04` R13 `C1013-1057`):
 * Materializes `predicate` ONCE into a plain getter-free AST snapshot and analyzes strength strictly
 * on that plain snapshot (never re-reading the caller's live object!).
 */
export function isStrongVerificationPredicate(predicate: SemanticPredicate): boolean {
  const mat = materializeBoundedRawPredicateAst(predicate)
  if (!mat.ok)
    return false
  const parsed = v.safeParse(RawSafeSemanticPredicateNodeSchema, mat.value)
  if (!parsed.success || !measurePlainPredicateComplexity(parsed.output, 0).valid)
    return false
  return evaluatePlainStrongVerificationPredicate(parsed.output)
}

const INVALID_AST_SNAPSHOT_SENTINEL: unique symbol = Symbol('INVALID_AST_SNAPSHOT_SENTINEL')

export const SafeSemanticPredicateSchema: v.GenericSchema<SemanticPredicate> = v.pipe(
  v.custom<SemanticPredicate>(() => true),
  v.transform((input) => {
    const mat = materializeBoundedRawPredicateAst(input)
    return mat.ok ? mat.value : INVALID_AST_SNAPSHOT_SENTINEL
  }),
  v.check(
    (snap): snap is Record<string, unknown> => snap !== INVALID_AST_SNAPSHOT_SENTINEL,
    'SemanticPredicate failed bounded AST pre-check.',
  ),
  RawSafeSemanticPredicateNodeSchema,
  v.check(plain => measurePlainPredicateComplexity(plain, 0).valid, 'SemanticPredicate failed safe complexity validation.'),
)

export type ObservableSignal
  = | {
    kind: 'predicate_became_true'
    predicate: SemanticPredicate
  }
  | {
    kind: 'resource_delta'
    channelId: string
    minimumDelta: number
  }
  | {
    kind: 'capability_unlocked'
    capabilityKey: string
  }
  | {
    kind: 'verified_transition'
    targetFingerprint: string
  }

const RawObservableSignalVariantSchema: v.GenericSchema<ObservableSignal> = v.variant('kind', [
  v.object({
    kind: v.literal('predicate_became_true'),
    predicate: SafeSemanticPredicateSchema,
  }),
  v.object({
    kind: v.literal('resource_delta'),
    channelId: NonEmptyBoundedIdSchema,
    minimumDelta: v.pipe(
      v.number(),
      v.check((n: number) => Number.isFinite(n) && n !== 0, 'minimumDelta must be a non-zero finite number.'),
    ),
  }),
  v.object({
    kind: v.literal('capability_unlocked'),
    capabilityKey: NonEmptyBoundedIdSchema,
  }),
  v.object({
    kind: v.literal('verified_transition'),
    targetFingerprint: NonEmptyBoundedIdSchema,
  }),
])

export const ObservableSignalSchema: v.GenericSchema<ObservableSignal> = v.pipe(
  v.custom<ObservableSignal>(() => true),
  v.transform((input) => {
    const mat = materializeBoundedRawObservableSignalAst(input)
    return mat.ok ? mat.value : INVALID_AST_SNAPSHOT_SENTINEL
  }),
  v.check(
    (snap): snap is Record<string, unknown> => snap !== INVALID_AST_SNAPSHOT_SENTINEL,
    'ObservableSignal failed bounded AST pre-check.',
  ),
  RawObservableSignalVariantSchema,
)

function evaluatePlainStrongObservableSignal(plainSignal: ObservableSignal): boolean {
  switch (plainSignal.kind) {
    case 'predicate_became_true':
      return evaluatePlainStrongVerificationPredicate(plainSignal.predicate)
    case 'resource_delta':
      return plainSignal.channelId.trim().length > 0 && Number.isFinite(plainSignal.minimumDelta) && plainSignal.minimumDelta !== 0
    case 'capability_unlocked':
      return plainSignal.capabilityKey.trim().length >= 2
    case 'verified_transition':
      return plainSignal.targetFingerprint.trim().length >= 2
  }
}

export function isStrongObservableSignal(signal: ObservableSignal): boolean {
  const mat = materializeBoundedRawObservableSignalAst(signal)
  if (!mat.ok)
    return false
  const parsed = v.safeParse(RawObservableSignalVariantSchema, mat.value)
  if (!parsed.success)
    return false
  return evaluatePlainStrongObservableSignal(parsed.output)
}

export type EpistemicProbeActionOp
  = | 'click'
    | 'press_key'
    | 'select'
    | 'type'
    | 'drag'
    | 'scroll'
    | 'hover'
    | 'interact_target'

export const EpistemicProbeActionOpSchema = v.picklist([
  'click',
  'press_key',
  'select',
  'type',
  'drag',
  'scroll',
  'hover',
  'interact_target',
])

export interface EpistemicProbeContract {
  readonly actionOp: EpistemicProbeActionOp
  readonly targetNameIncludes?: string
  readonly targetRef?: string
  readonly key?: string
  readonly normalizedArgs?: Readonly<Record<string, string | number | boolean>>
}

const NormalizedArgValueSchema = v.union([
  v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120)),
  v.pipe(v.number(), v.check((n: number) => Number.isFinite(n), 'arg number must be finite.')),
  v.boolean(),
])

const RawEpistemicProbeContractObjectSchema = v.object({
  actionOp: EpistemicProbeActionOpSchema,
  targetNameIncludes: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(120))),
  targetRef: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(64))),
  key: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(40))),
  normalizedArgs: v.optional(
    v.pipe(
      v.record(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(48)), NormalizedArgValueSchema),
      v.check(rec => Object.keys(rec).length <= 8, 'normalizedArgs exceeds 8 keys.'),
    ),
  ),
})

export const EpistemicProbeContractSchema: v.GenericSchema<EpistemicProbeContract> = v.pipe(
  v.custom<EpistemicProbeContract>(() => true),
  v.transform((input) => {
    const mat = snapshotSingleReadProbeContract(input)
    return mat.ok ? mat.value : INVALID_AST_SNAPSHOT_SENTINEL
  }),
  v.check(
    (snap): snap is Record<string, unknown> => snap !== INVALID_AST_SNAPSHOT_SENTINEL,
    'EpistemicProbeContract failed single-read snapshot pre-check.',
  ),
  RawEpistemicProbeContractObjectSchema,
  v.check(
    (contract) => {
      if (contract.actionOp === 'press_key')
        return Boolean(contract.key)
      // All element/target actionOps require a concrete `targetNameIncludes` or `targetRef` (`P1-04`)!
      return Boolean(contract.targetNameIncludes || contract.targetRef)
    },
    'EpistemicProbeContract must bind a concrete target element (`targetNameIncludes` or `targetRef`), or `key` for `press_key`.',
  ),
)

export interface RegisteredObstacleAffordance {
  readonly affordanceId: string
  readonly blockedGoalId: string
  readonly probeContract: EpistemicProbeContract
  readonly preconditions: readonly SemanticPredicate[]
  readonly expectedObservableSignal: readonly ObservableSignal[]
  readonly falsificationSignals: readonly ObservableSignal[]
  readonly estimatedStepsToVerificationPoint?: number
  readonly maximumProbes?: number
}

const RawRegisteredObstacleAffordanceObjectSchema = v.object({
  affordanceId: NonEmptyBoundedIdSchema,
  blockedGoalId: NonEmptyBoundedIdSchema,
  probeContract: EpistemicProbeContractSchema,
  preconditions: v.pipe(v.array(SafeSemanticPredicateSchema), v.maxLength(8)),
  expectedObservableSignal: v.pipe(
    v.array(ObservableSignalSchema),
    v.minLength(1),
    v.maxLength(6),
    v.check(sigs => sigs.every(evaluatePlainStrongObservableSignal), 'Affordance expected signals must be strong.'),
  ),
  falsificationSignals: v.pipe(
    v.array(ObservableSignalSchema),
    v.minLength(1),
    v.maxLength(6),
    v.check(sigs => sigs.every(evaluatePlainStrongObservableSignal), 'Affordance falsification signals must be concrete.'),
  ),
  estimatedStepsToVerificationPoint: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(200))),
  maximumProbes: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(16))),
})

export const RegisteredObstacleAffordanceSchema: v.GenericSchema<RegisteredObstacleAffordance> = v.pipe(
  v.custom<RegisteredObstacleAffordance>(() => true),
  v.rawTransform<RegisteredObstacleAffordance, RegisteredObstacleAffordance>(({ dataset, addIssue, NEVER }) => {
    const mat = materializeBoundedRegisteredAffordanceAst(dataset.value)
    if (!mat.ok) {
      addIssue({
        message: 'RegisteredObstacleAffordance requires an explicit own `preconditions` array and valid bounded AST.',
      })
      return NEVER
    }
    const plainSnapshot: Record<string, unknown> = {
      affordanceId: mat.value.affordanceId,
      blockedGoalId: mat.value.blockedGoalId,
      probeContract: mat.value.probeContract,
      preconditions: mat.value.preconditions,
      expectedObservableSignal: mat.value.expectedObservableSignal,
      falsificationSignals: mat.value.falsificationSignals,
      ...(mat.value.estimatedStepsToVerificationPoint !== undefined
        ? { estimatedStepsToVerificationPoint: mat.value.estimatedStepsToVerificationPoint }
        : {}),
      ...(mat.value.maximumProbes !== undefined ? { maximumProbes: mat.value.maximumProbes } : {}),
    }
    const parsed = v.safeParse(RawRegisteredObstacleAffordanceObjectSchema, plainSnapshot)
    if (!parsed.success) {
      for (const issue of parsed.issues)
        addIssue({ message: issue.message })
      return NEVER
    }
    return parsed.output
  }),
)

export interface EpistemicRequest {
  readonly requestId: string
  readonly permitId: string
  readonly incidentId: string
  readonly impasseFingerprint: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly capability: EpistemicCapability
  readonly question: string
  readonly canonicalSearchQuery: string
  readonly queryDigest: string
  readonly groundedTerms: readonly GroundedQueryTerm[]
  readonly currentObservationRefs: readonly string[]
  readonly filmstripRefs: readonly string[]
  readonly failedProbes: readonly EpistemicFailedProbeSummary[]
  readonly knownConstraints: readonly string[]
  readonly registeredAffordances: readonly RegisteredObstacleAffordance[]
  readonly visualCropDigest?: string
  readonly requestedAnswerScope: 'current_obstacle'
}

export const EpistemicRequestSchema = v.object({
  requestId: ExactUntrimmedBoundedIdSchema,
  permitId: ExactUntrimmedBoundedIdSchema,
  incidentId: NonEmptyBoundedIdSchema,
  impasseFingerprint: NonEmptyBoundedIdSchema,
  timelineId: NonEmptyBoundedIdSchema,
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  capability: EpistemicCapabilitySchema,
  question: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(400)),
  canonicalSearchQuery: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(320)),
  queryDigest: NonEmptyBoundedIdSchema,
  groundedTerms: v.pipe(v.array(GroundedQueryTermSchema), v.minLength(1), v.maxLength(16)),
  currentObservationRefs: v.pipe(v.array(NonEmptyBoundedIdSchema), v.minLength(1), v.maxLength(32)),
  filmstripRefs: v.pipe(v.array(NonEmptyBoundedIdSchema), v.maxLength(16)),
  failedProbes: v.pipe(v.array(EpistemicFailedProbeSummarySchema), v.maxLength(16)),
  knownConstraints: v.pipe(v.array(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(240))), v.maxLength(24)),
  registeredAffordances: v.optional(v.pipe(v.array(RegisteredObstacleAffordanceSchema), v.maxLength(8)), []),
  visualCropDigest: v.optional(NonEmptyBoundedIdSchema),
  requestedAnswerScope: v.literal('current_obstacle'),
})

export type EpistemicHypothesisStatus
  = | 'quarantined'
    | 'testing'
    | 'supported'
    | 'falsified'
    | 'expired'
    | 'verified'

export const EpistemicHypothesisStatusSchema = v.picklist([
  'quarantined',
  'testing',
  'supported',
  'falsified',
  'expired',
  'verified',
])

export type EpistemicFalsificationReason
  = | 'observed_falsification_signal'
    | 'ttl_exhausted'
    | 'probe_budget_exhausted'

export const EpistemicFalsificationReasonSchema = v.picklist([
  'observed_falsification_signal',
  'ttl_exhausted',
  'probe_budget_exhausted',
])

export interface EpistemicHypothesis {
  readonly hypothesisId: string
  readonly requestId: string
  readonly incidentId: string
  readonly impasseFingerprint: string
  readonly blockedGoalId: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly claim: string
  readonly sourceEvidenceRefs: readonly string[]
  readonly preconditions: readonly SemanticPredicate[]
  readonly proposedProbe: string
  readonly probeContract: EpistemicProbeContract
  readonly expectedObservableSignal: readonly ObservableSignal[]
  readonly falsificationSignals: readonly ObservableSignal[]
  readonly createdAtStep: number
  readonly expiresAtStep: number
  readonly maximumProbes: number
  readonly status: EpistemicHypothesisStatus
  readonly falsificationReason?: EpistemicFalsificationReason
}

export const EpistemicHypothesisSchema = v.pipe(
  v.object({
    hypothesisId: NonEmptyBoundedIdSchema,
    requestId: NonEmptyBoundedIdSchema,
    incidentId: NonEmptyBoundedIdSchema,
    impasseFingerprint: NonEmptyBoundedIdSchema,
    blockedGoalId: NonEmptyBoundedIdSchema,
    timelineId: NonEmptyBoundedIdSchema,
    timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
    claim: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(320)),
    sourceEvidenceRefs: NonEmptyEvidenceRefsSchema,
    preconditions: v.pipe(v.array(SafeSemanticPredicateSchema), v.maxLength(8)),
    proposedProbe: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(240)),
    probeContract: EpistemicProbeContractSchema,
    expectedObservableSignal: v.pipe(
      v.array(ObservableSignalSchema),
      v.minLength(1),
      v.maxLength(6),
      v.check(
        signals => signals.every(isStrongObservableSignal),
        'Every expectedObservableSignal on an EpistemicHypothesis must be a strong non-trivial signal.',
      ),
    ),
    falsificationSignals: v.pipe(
      v.array(ObservableSignalSchema),
      v.minLength(1),
      v.maxLength(6),
      v.check(
        signals => signals.every(isStrongObservableSignal),
        'Every falsificationSignal on an EpistemicHypothesis must be a concrete non-weak signal.',
      ),
    ),
    createdAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
    expiresAtStep: v.pipe(v.number(), v.integer(), v.minValue(1)),
    maximumProbes: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(16)),
    status: EpistemicHypothesisStatusSchema,
    falsificationReason: v.optional(EpistemicFalsificationReasonSchema),
  }),
  v.check(
    hyp => hyp.expiresAtStep > hyp.createdAtStep,
    'EpistemicHypothesis expiresAtStep must be strictly greater than createdAtStep.',
  ),
)

export interface KnowledgeVerificationProof {
  readonly proofId: string
  readonly hypothesisId: string
  readonly requestId: string
  readonly incidentId: string
  readonly impasseFingerprint: string
  readonly blockedGoalId: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly verifiedAtStep: number
  readonly dispatchReceiptRefs: readonly string[]
  readonly beforeEvidenceRefs: readonly string[]
  readonly afterEvidenceRefs: readonly string[]
  readonly matchedSignals: readonly ObservableSignal[]
  readonly blockedObstacleResolved: boolean
  readonly attributionAccepted: boolean
  readonly canonicalProgressRef?: string
  readonly recoveryEventId?: string
  readonly verifiedMilestoneId?: string
  readonly rejectionReason?: string
}

export const KnowledgeVerificationProofSchema = v.pipe(
  v.object({
    proofId: NonEmptyBoundedIdSchema,
    hypothesisId: NonEmptyBoundedIdSchema,
    requestId: NonEmptyBoundedIdSchema,
    incidentId: NonEmptyBoundedIdSchema,
    impasseFingerprint: NonEmptyBoundedIdSchema,
    blockedGoalId: NonEmptyBoundedIdSchema,
    timelineId: NonEmptyBoundedIdSchema,
    timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
    verifiedAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
    dispatchReceiptRefs: v.pipe(v.array(NonEmptyBoundedIdSchema), v.minLength(1), v.maxLength(32)),
    beforeEvidenceRefs: v.pipe(v.array(NonEmptyBoundedIdSchema), v.minLength(1), v.maxLength(32)),
    afterEvidenceRefs: v.pipe(v.array(NonEmptyBoundedIdSchema), v.minLength(1), v.maxLength(32)),
    matchedSignals: v.pipe(
      v.array(ObservableSignalSchema),
      v.minLength(1),
      v.maxLength(12),
      v.check(
        signals => signals.every(isStrongObservableSignal),
        'KnowledgeVerificationProof matchedSignals must all be strong verification signals.',
      ),
    ),
    blockedObstacleResolved: v.literal(true),
    attributionAccepted: v.literal(true),
    canonicalProgressRef: v.optional(NonEmptyBoundedIdSchema),
    recoveryEventId: v.optional(NonEmptyBoundedIdSchema),
    verifiedMilestoneId: v.optional(NonEmptyBoundedIdSchema),
    rejectionReason: v.optional(NonEmptyBoundedIdSchema),
  }),
  v.check(
    proof => Boolean(proof.recoveryEventId || proof.verifiedMilestoneId),
    'KnowledgeVerificationProof requires an incident-bound R3+ recoveryEventId or verifiedMilestoneId.',
  ),
)

export type OpaqueEpistemicReceiptStatus
  = | 'hypothesis_available'
    | 'no_actionable_hypothesis'
    | 'skipped'

export const OpaqueEpistemicReceiptStatusSchema = v.picklist([
  'hypothesis_available',
  'no_actionable_hypothesis',
  'skipped',
])

export interface OpaqueEpistemicToolReceipt {
  readonly requestId: string
  readonly incidentId: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly status: OpaqueEpistemicReceiptStatus
  readonly hypothesisIds: readonly string[]
  readonly quarantinedExternalPayload: true
  readonly skippedReason?: string
}

export const OpaqueEpistemicToolReceiptSchema = v.strictObject({
  requestId: NonEmptyBoundedIdSchema,
  incidentId: NonEmptyBoundedIdSchema,
  timelineId: NonEmptyBoundedIdSchema,
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  status: OpaqueEpistemicReceiptStatusSchema,
  hypothesisIds: v.pipe(v.array(NonEmptyBoundedIdSchema), v.maxLength(MAX_EPISTEMIC_HYPOTHESES)),
  quarantinedExternalPayload: v.literal(true),
  skippedReason: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(MAX_SKIPPED_REASON_CHARS))),
})

/**
 * Shared schema-validated constructor for `OpaqueEpistemicToolReceipt` (`P2-05`).
 * Guarantees every receipt across Core and Node satisfies `OpaqueEpistemicToolReceiptSchema`
 * (including `<= 64`-char `skippedReason` and `<= 3` `hypothesisIds`) and is deeply frozen.
 */
export function createValidatedOpaqueEpistemicReceipt(params: {
  requestId: string
  incidentId: string
  timelineId: string
  timelineEpoch: number
  status: OpaqueEpistemicReceiptStatus
  hypothesisIds?: readonly string[]
  skippedReason?: string
}): OpaqueEpistemicToolReceipt {
  const normalizedReason = params.skippedReason
    ? params.skippedReason.trim().replace(/\s+/g, '_').slice(0, MAX_SKIPPED_REASON_CHARS)
    : undefined

  const parsed = v.parse(OpaqueEpistemicToolReceiptSchema, {
    requestId: params.requestId,
    incidentId: params.incidentId,
    timelineId: params.timelineId,
    timelineEpoch: params.timelineEpoch,
    status: params.status,
    hypothesisIds: [...(params.hypothesisIds ?? [])].slice(0, MAX_EPISTEMIC_HYPOTHESES),
    quarantinedExternalPayload: true,
    ...(normalizedReason ? { skippedReason: normalizedReason } : {}),
  })

  Object.freeze(parsed.hypothesisIds)
  return Object.freeze(parsed)
}

export type KnowledgeProvenanceOrigin
  = | 'game_observation'
    | 'local_inference'
    | 'external_hypothesis'
    | 'verified_external_learning'

export const KnowledgeProvenanceOriginSchema = v.picklist([
  'game_observation',
  'local_inference',
  'external_hypothesis',
  'verified_external_learning',
])

export type KnowledgeAncestorSourceKind
  = | 'native_observation'
    | 'local_verified_rule'
    | 'verified_rule'
    | 'external_hypothesis'

export const KnowledgeAncestorSourceKindSchema = v.picklist([
  'native_observation',
  'local_verified_rule',
  'verified_rule',
  'external_hypothesis',
])

export interface KnowledgeProvenanceAncestor {
  readonly id: string
  readonly kind: KnowledgeAncestorSourceKind
}

export const KnowledgeProvenanceAncestorSchema = v.object({
  id: NonEmptyBoundedIdSchema,
  kind: KnowledgeAncestorSourceKindSchema,
})

export interface KnowledgeProvenance {
  readonly origin: KnowledgeProvenanceOrigin
  readonly derivedFrom: readonly string[]
  readonly ancestors?: readonly KnowledgeProvenanceAncestor[]
  readonly hasConflictingAncestors?: boolean
  readonly verificationProofIds: readonly string[]
}

export const KnowledgeProvenanceSchema = v.object({
  origin: KnowledgeProvenanceOriginSchema,
  derivedFrom: v.pipe(v.array(NonEmptyBoundedIdSchema), v.maxLength(32)),
  ancestors: v.optional(v.pipe(v.array(KnowledgeProvenanceAncestorSchema), v.maxLength(32))),
  hasConflictingAncestors: v.optional(v.boolean()),
  verificationProofIds: v.pipe(v.array(NonEmptyBoundedIdSchema), v.maxLength(32)),
})
