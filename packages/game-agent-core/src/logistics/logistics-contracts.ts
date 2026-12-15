import type { SemanticPredicate } from '../objectives/predicates'

import * as v from 'valibot'

import { SemanticPredicateSchema } from '../objectives/predicates'

export const MAX_ROUTE_EDGE_SAMPLES = 32
export const MAX_VALID_REGISTRATION_ORDER = Number.MAX_SAFE_INTEGER - 1_048_576

export function isValidRegistrationOrder(ord: unknown): ord is number {
  return typeof ord === 'number'
    && Number.isSafeInteger(ord)
    && ord >= 0
    && ord <= MAX_VALID_REGISTRATION_ORDER
}

export function createNullProtoRecord<T>(): Record<string, T> {
  return Object.create(null) as Record<string, T>
}

export function hasOwnRecordKey<T>(
  record: Record<string, T> | undefined | null,
  key: string,
): boolean {
  return record !== undefined && record !== null && Object.prototype.hasOwnProperty.call(record, key)
}

export function getOwnRecordValue<T>(
  record: Record<string, T> | undefined | null,
  key: string,
): T | undefined {
  return hasOwnRecordKey(record, key) ? record![key] : undefined
}

export function setOwnRecordValue<T>(
  record: Record<string, T>,
  key: string,
  value: T,
): void {
  Object.defineProperty(record, key, {
    value,
    writable: true,
    enumerable: true,
    configurable: true,
  })
}

export function keysOwnRecord<T>(record: Record<string, T> | undefined | null): string[] {
  if (!record)
    return []
  return Object.keys(record).filter(k => Object.prototype.hasOwnProperty.call(record, k))
}

export function entriesOwnRecord<T>(record: Record<string, T> | undefined | null): Array<[string, T]> {
  if (!record)
    return []
  const result: Array<[string, T]> = []
  for (const k of Object.keys(record)) {
    if (Object.prototype.hasOwnProperty.call(record, k))
      result.push([k, record[k]!])
  }
  return result
}

export function valuesOwnRecord<T>(record: Record<string, T> | undefined | null): T[] {
  return entriesOwnRecord(record).map(([, vItem]) => vItem)
}

export function cloneToNullProtoRecord<T>(
  record: Record<string, T> | undefined | null,
  mapValue?: (val: T, key: string) => T,
): Record<string, T> {
  const out = createNullProtoRecord<T>()
  if (!record)
    return out
  for (const [key, raw] of entriesOwnRecord(record))
    setOwnRecordValue(out, key, mapValue ? mapValue(raw, key) : structuredClone(raw))
  return out
}

export function hasUnambiguousRecordRegistrationOrder<T extends { registrationOrder?: number }>(
  record: Record<string, T>,
): boolean {
  const entries = entriesOwnRecord(record)
  if (entries.length === 0)
    return true
  if (entries.length === 1) {
    const singleOrd = entries[0]![1].registrationOrder
    return singleOrd === undefined || isValidRegistrationOrder(singleOrd)
  }
  const seenOrders = new Set<number>()
  for (const [, item] of entries) {
    const ord = item.registrationOrder
    if (!isValidRegistrationOrder(ord))
      return false
    if (seenOrders.has(ord))
      return false
    seenOrders.add(ord)
  }
  return true
}

export function assertUnambiguousRecordRegistrationOrder<T extends { registrationOrder?: number }>(
  record: Record<string, T>,
  label: string,
): void {
  if (!hasUnambiguousRecordRegistrationOrder(record)) {
    throw new Error(
      `Record "${label}" requires explicit unique safe non-negative integer registrationOrder (<= ${MAX_VALID_REGISTRATION_ORDER}) on multi-entry records and valid safe registrationOrder when specified (or pass an ordered Array / Map).`,
    )
  }
}

function safeIdentifierRecordSchema<
  TSchema extends v.BaseSchema<unknown, unknown, v.BaseIssue<unknown>>,
>(
  valueSchema: TSchema,
): v.BaseSchema<Record<string, v.InferInput<TSchema>>, Record<string, v.InferOutput<TSchema>>, v.BaseIssue<unknown>> {
  return v.pipe(
    v.custom<Record<string, v.InferInput<TSchema>>>(
      (input) => {
        if (typeof input !== 'object' || input === null || Array.isArray(input) || input instanceof Map)
          return false
        const obj = input as Record<string, unknown>
        for (const key of Object.keys(obj)) {
          if (key.length === 0)
            return false
          if (Object.prototype.hasOwnProperty.call(obj, key)) {
            if (!v.safeParse(valueSchema, obj[key]).success)
              return false
          }
        }
        return true
      },
      'Expected an own-property dictionary record with valid entries.',
    ),
    v.transform((input) => {
      const out = createNullProtoRecord<v.InferOutput<TSchema>>()
      for (const [key, rawVal] of entriesOwnRecord(input))
        setOwnRecordValue(out, key, v.parse(valueSchema, rawVal))
      return out
    }),
  )
}

function orderedEntityRecordSchema<
  TSchema extends v.BaseSchema<unknown, { registrationOrder?: number }, v.BaseIssue<unknown>>,
>(
  valueSchema: TSchema,
  label: string,
): v.BaseSchema<Record<string, v.InferInput<TSchema>>, Record<string, v.InferOutput<TSchema>>, v.BaseIssue<unknown>> {
  return v.pipe(
    safeIdentifierRecordSchema(valueSchema),
    v.check(
      rec => hasUnambiguousRecordRegistrationOrder(rec),
      `Multi-entry Record "${label}" must carry unique non-negative integer registrationOrder per entry.`,
    ),
  )
}

export type ResourceRole = 'survival' | 'action' | 'stock'

export const ResourceRoleSchema = v.picklist(['survival', 'action', 'stock'])

export type ResourceRefreshScope
  = | 'turn'
    | 'encounter'
    | 'service'
    | 'manual'
    | 'persistent'

export type LegacyResourceRefreshScope
  = | ResourceRefreshScope
    | 'location'
    | 'campaign'
    | 'unknown'

export const ResourceRefreshScopeSchema = v.picklist([
  'turn',
  'encounter',
  'service',
  'manual',
  'persistent',
])

/**
 * Explicit boundary migration helper mapping legacy refresh scope tokens onto
 * the canonical M13-2 `ResourceRefreshScope` contract without conflating
 * service recovery, manual conversion, and persistent cross-encounter channels.
 */
export function normalizeLegacyRefreshScope(
  scope: LegacyResourceRefreshScope,
): ResourceRefreshScope {
  switch (scope) {
    case 'turn':
    case 'encounter':
    case 'service':
    case 'manual':
    case 'persistent':
      return scope
    case 'location':
      return 'service'
    case 'campaign':
    case 'unknown':
      return 'persistent'
  }
}

export type ResourceDepletionEffect
  = | 'terminal_risk'
    | 'action_disabled'
    | 'reduced_options'
    | 'unknown'

export const ResourceDepletionEffectSchema = v.picklist([
  'terminal_risk',
  'action_disabled',
  'reduced_options',
  'unknown',
])

export interface ResourceChannelEstimate {
  lower: number
  upper: number
  capacity?: number
  confidence: number
}

export const ResourceChannelEstimateSchema = v.pipe(
  v.object({
    lower: v.pipe(v.number(), v.finite()),
    upper: v.pipe(v.number(), v.finite()),
    capacity: v.optional(v.pipe(v.number(), v.finite(), v.minValue(0))),
    confidence: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
  }),
  v.check(
    est => est.lower <= est.upper,
    'ResourceChannelEstimate lower bound must not exceed upper bound.',
  ),
)

export interface ResourceChannel {
  channelId: string
  ownerKey: string
  role: ResourceRole
  unitKey: string
  estimate?: ResourceChannelEstimate
  refreshScope: ResourceRefreshScope
  depletionEffect: ResourceDepletionEffect
  safetyReserve?: number
  scale?: number
  evidenceRefs: string[]
  lastObservedAt: number
  lastMutatedAtStep?: number
  registrationOrder?: number
}

const RegistrationOrderSchema = v.pipe(
  v.number(),
  v.safeInteger(),
  v.minValue(0),
  v.maxValue(MAX_VALID_REGISTRATION_ORDER),
)

export const ResourceChannelSchema = v.object({
  channelId: v.pipe(v.string(), v.minLength(1)),
  ownerKey: v.pipe(v.string(), v.minLength(1)),
  role: ResourceRoleSchema,
  unitKey: v.pipe(v.string(), v.minLength(1)),
  estimate: v.optional(ResourceChannelEstimateSchema),
  refreshScope: ResourceRefreshScopeSchema,
  depletionEffect: ResourceDepletionEffectSchema,
  safetyReserve: v.optional(v.pipe(v.number(), v.finite(), v.minValue(0))),
  scale: v.optional(v.pipe(v.number(), v.finite(), v.gtValue(0))),
  evidenceRefs: v.array(v.pipe(v.string(), v.minLength(1))),
  lastObservedAt: v.pipe(v.number(), v.integer(), v.minValue(0)),
  lastMutatedAtStep: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  registrationOrder: v.optional(RegistrationOrderSchema),
})

export interface ResourceAmount {
  channelId: string
  amount: number
}

export const ResourceAmountSchema = v.object({
  channelId: v.pipe(v.string(), v.minLength(1)),
  amount: v.pipe(v.number(), v.finite(), v.minValue(0)),
})

export type ResourceConversionRepeatability = 'repeatable' | 'limited' | 'unknown'

export const ResourceConversionRepeatabilitySchema = v.picklist([
  'repeatable',
  'limited',
  'unknown',
])

export interface ConversionUsageEvent {
  timelineEpoch: number
  stepIndex: number
  receiptId?: string
}

export const ConversionUsageEventSchema = v.object({
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  stepIndex: v.pipe(v.number(), v.integer(), v.minValue(0)),
  receiptId: v.optional(v.pipe(v.string(), v.minLength(1))),
})

export interface ResourceConversion {
  conversionId: string
  consumes: ResourceAmount[]
  produces: ResourceAmount[]
  requires: SemanticPredicate[]
  durationCost: number
  repeatability: ResourceConversionRepeatability
  maxUses?: number
  usedCount?: number
  baselineUsedCount?: number
  baselineExplicit?: boolean
  usageEvents?: ConversionUsageEvent[]
  evidenceRefs?: string[]
  registrationOrder?: number
}

export const ResourceConversionSchema = v.object({
  conversionId: v.pipe(v.string(), v.minLength(1)),
  consumes: v.array(ResourceAmountSchema),
  produces: v.pipe(v.array(ResourceAmountSchema), v.minLength(1)),
  requires: v.array(SemanticPredicateSchema),
  durationCost: v.pipe(v.number(), v.finite(), v.minValue(0)),
  repeatability: ResourceConversionRepeatabilitySchema,
  maxUses: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
  usedCount: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  baselineUsedCount: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  baselineExplicit: v.optional(v.boolean()),
  usageEvents: v.optional(v.array(ConversionUsageEventSchema)),
  evidenceRefs: v.optional(v.array(v.pipe(v.string(), v.minLength(1)))),
  registrationOrder: v.optional(RegistrationOrderSchema),
})

export type ServiceAnchorVerificationTier
  = | 'candidate'
    | 'interface_verified'
    | 'effect_verified'
    | 'stale'
    | 'exhausted'

export const ServiceAnchorVerificationTierSchema = v.picklist([
  'candidate',
  'interface_verified',
  'effect_verified',
  'stale',
  'exhausted',
])

export type ServiceAnchorAvailability
  = | 'repeatable'
    | 'single_use'
    | 'conditional'
    | 'unknown'

export const ServiceAnchorAvailabilitySchema = v.picklist([
  'repeatable',
  'single_use',
  'conditional',
  'unknown',
])

export interface ServiceAnchorScope {
  sceneKey?: string
  placeFingerprint?: string
  phaseKey?: string
}

export const ServiceAnchorScopeSchema = v.object({
  sceneKey: v.optional(v.pipe(v.string(), v.minLength(1))),
  placeFingerprint: v.optional(v.pipe(v.string(), v.minLength(1))),
  phaseKey: v.optional(v.pipe(v.string(), v.minLength(1))),
})

export interface ProcessedServiceReceiptEvent {
  receiptId: string
  timelineEpoch: number
  stepIndex: number
  outcome?: 'succeeded' | 'failed'
  attributedConversionId?: string
}

export const ProcessedServiceReceiptEventSchema = v.object({
  receiptId: v.pipe(v.string(), v.minLength(1)),
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  stepIndex: v.pipe(v.number(), v.integer(), v.minValue(0)),
  outcome: v.optional(v.picklist(['succeeded', 'failed'])),
  attributedConversionId: v.optional(v.pipe(v.string(), v.minLength(1))),
})

export interface AnchorUseAttributionEvent {
  timelineEpoch: number
  stepIndex: number
  receiptId?: string
  conversionId?: string
}

export const AnchorUseAttributionEventSchema = v.object({
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  stepIndex: v.pipe(v.number(), v.integer(), v.minValue(0)),
  receiptId: v.optional(v.pipe(v.string(), v.minLength(1))),
  conversionId: v.optional(v.pipe(v.string(), v.minLength(1))),
})

export interface AnchorTransactionEvidence {
  timelineEpoch: number
  stepIndex: number
  receiptId?: string
  conversionId?: string
  transitionFingerprint: string
}

export const AnchorTransactionEvidenceSchema = v.object({
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  stepIndex: v.pipe(v.number(), v.integer(), v.minValue(0)),
  receiptId: v.optional(v.pipe(v.string(), v.minLength(1))),
  conversionId: v.optional(v.pipe(v.string(), v.minLength(1))),
  transitionFingerprint: v.pipe(v.string(), v.minLength(1)),
})

export interface VerifiedServiceAnchor {
  anchorId: string
  verification: ServiceAnchorVerificationTier
  availability: ServiceAnchorAvailability
  scope: ServiceAnchorScope
  interactionKey: string
  preconditions: SemanticPredicate[]
  conversions: ResourceConversion[]
  verifiedCoveredChannelIds?: string[]
  verifiedCatalogCoveredChannelIds?: string[]
  consumedInTimelineEpoch?: number
  consumedAtStep?: number
  lastSuccessfulUseEpoch?: number
  lastSuccessfulUseStep?: number
  lastDispatchedReceiptId?: string
  processedReceiptEvents?: ProcessedServiceReceiptEvent[]
  successfulUseEvents?: AnchorUseAttributionEvent[]
  failedUseEvents?: AnchorUseAttributionEvent[]
  transactionEvidences?: AnchorTransactionEvidence[]
  baselineSuccessfulUses?: number
  baselineSuccessfulUsesExplicit?: boolean
  baselineFailedUses?: number
  baselineFailedUsesExplicit?: boolean
  successfulUses: number
  failedUses: number
  lastVerifiedAt: number
  evidenceRefs: string[]
  registrationOrder?: number
}

export const VerifiedServiceAnchorSchema = v.object({
  anchorId: v.pipe(v.string(), v.minLength(1)),
  verification: ServiceAnchorVerificationTierSchema,
  availability: ServiceAnchorAvailabilitySchema,
  scope: ServiceAnchorScopeSchema,
  interactionKey: v.pipe(v.string(), v.minLength(1)),
  preconditions: v.array(SemanticPredicateSchema),
  conversions: v.array(ResourceConversionSchema),
  verifiedCoveredChannelIds: v.optional(v.array(v.pipe(v.string(), v.minLength(1)))),
  verifiedCatalogCoveredChannelIds: v.optional(v.array(v.pipe(v.string(), v.minLength(1)))),
  consumedInTimelineEpoch: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  consumedAtStep: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  lastSuccessfulUseEpoch: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  lastSuccessfulUseStep: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  lastDispatchedReceiptId: v.optional(v.pipe(v.string(), v.minLength(1))),
  processedReceiptEvents: v.optional(v.array(ProcessedServiceReceiptEventSchema)),
  successfulUseEvents: v.optional(v.array(AnchorUseAttributionEventSchema)),
  failedUseEvents: v.optional(v.array(AnchorUseAttributionEventSchema)),
  transactionEvidences: v.optional(v.array(AnchorTransactionEvidenceSchema)),
  baselineSuccessfulUses: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  baselineSuccessfulUsesExplicit: v.optional(v.boolean()),
  baselineFailedUses: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  baselineFailedUsesExplicit: v.optional(v.boolean()),
  successfulUses: v.pipe(v.number(), v.integer(), v.minValue(0)),
  failedUses: v.pipe(v.number(), v.integer(), v.minValue(0)),
  lastVerifiedAt: v.pipe(v.number(), v.integer(), v.minValue(0)),
  evidenceRefs: v.array(v.pipe(v.string(), v.minLength(1))),
  registrationOrder: v.optional(RegistrationOrderSchema),
})

export type ReverseReachabilityStatus = 'verified' | 'unknown' | 'blocked'

export const ReverseReachabilityStatusSchema = v.picklist([
  'verified',
  'unknown',
  'blocked',
])

export type RouteTraversalOutcome = 'clean' | 'encounter' | 'defeat' | 'unknown'

export const RouteTraversalOutcomeSchema = v.picklist([
  'clean',
  'encounter',
  'defeat',
  'unknown',
])

export interface RouteEdgeEvidence {
  fromNode: string
  toNode: string
  actionSignature: string
  contextKey: string
  implicitContextKey?: boolean
  traversalCount: number
  successfulArrivalCount: number
  durationSamples: number[]
  resourceLossSamples: ResourceAmount[][]
  lossMeasuredFlags?: boolean[]
  outcomeSamples: RouteTraversalOutcome[]
  reverseReachability: ReverseReachabilityStatus
  prerequisites: SemanticPredicate[]
  evidenceRefs: string[]
  registrationOrder?: number
}

export interface RouteEdgeEvidenceInput {
  fromNode: string
  toNode: string
  actionSignature: string
  contextKey?: string
  implicitContextKey?: boolean
  traversalCount: number
  successfulArrivalCount?: number
  durationSamples: number[]
  resourceLossSamples: ResourceAmount[][]
  lossMeasuredFlags?: boolean[]
  outcomeSamples?: RouteTraversalOutcome[]
  reverseReachability: ReverseReachabilityStatus
  prerequisites: SemanticPredicate[]
  evidenceRefs: string[]
  registrationOrder?: number
}

export const RouteEdgeEvidenceSchema = v.pipe(
  v.object({
    fromNode: v.pipe(v.string(), v.minLength(1)),
    toNode: v.pipe(v.string(), v.minLength(1)),
    actionSignature: v.pipe(v.string(), v.minLength(1)),
    contextKey: v.pipe(v.string(), v.minLength(1)),
    implicitContextKey: v.optional(v.boolean()),
    traversalCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
    successfulArrivalCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
    durationSamples: v.pipe(
      v.array(v.pipe(v.number(), v.finite(), v.minValue(0))),
      v.maxLength(MAX_ROUTE_EDGE_SAMPLES),
    ),
    resourceLossSamples: v.pipe(
      v.array(v.array(ResourceAmountSchema)),
      v.maxLength(MAX_ROUTE_EDGE_SAMPLES),
    ),
    lossMeasuredFlags: v.optional(
      v.pipe(v.array(v.boolean()), v.maxLength(MAX_ROUTE_EDGE_SAMPLES)),
    ),
    outcomeSamples: v.pipe(
      v.array(RouteTraversalOutcomeSchema),
      v.maxLength(MAX_ROUTE_EDGE_SAMPLES),
    ),
    reverseReachability: ReverseReachabilityStatusSchema,
    prerequisites: v.array(SemanticPredicateSchema),
    evidenceRefs: v.array(v.pipe(v.string(), v.minLength(1))),
    registrationOrder: v.optional(RegistrationOrderSchema),
  }),
  v.check(
    edge => edge.successfulArrivalCount <= edge.traversalCount,
    'RouteEdgeEvidence successfulArrivalCount cannot exceed traversalCount.',
  ),
  v.check(
    edge =>
      edge.durationSamples.length === edge.resourceLossSamples.length
      && edge.durationSamples.length === edge.outcomeSamples.length
      && (edge.lossMeasuredFlags === undefined || edge.lossMeasuredFlags.length === edge.resourceLossSamples.length),
    'RouteEdgeEvidence durationSamples, resourceLossSamples, outcomeSamples, and lossMeasuredFlags must remain aligned.',
  ),
)

export interface SuspendedFrontierBookmark {
  bookmarkId: string
  campaignId: string
  timelineEpoch: number
  parentGoalId: string
  suspendedObjectiveId: string
  linkedLeadIds: string[]
  frontierNodeId: string
  frontierFingerprint: string
  triggerDeficitChannelIds?: string[]
  activeCycleSignature?: string
  corridorNodeIds?: string[]
  originAnchorIds?: string[]
  originAnchorNodeIds?: string[]
  resumePredicates: SemanticPredicate[]
  remainingActiveBudget: number
  progressEvidenceRefs: string[]
  suspendedAtStep: number
  reason: string
}

export const SuspendedFrontierBookmarkSchema = v.object({
  bookmarkId: v.pipe(v.string(), v.minLength(1)),
  campaignId: v.pipe(v.string(), v.minLength(1)),
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  parentGoalId: v.pipe(v.string(), v.minLength(1)),
  suspendedObjectiveId: v.pipe(v.string(), v.minLength(1)),
  linkedLeadIds: v.array(v.pipe(v.string(), v.minLength(1))),
  frontierNodeId: v.pipe(v.string(), v.minLength(1)),
  frontierFingerprint: v.pipe(v.string(), v.minLength(1)),
  triggerDeficitChannelIds: v.optional(v.array(v.pipe(v.string(), v.minLength(1)))),
  activeCycleSignature: v.optional(v.pipe(v.string(), v.minLength(1))),
  corridorNodeIds: v.optional(v.array(v.pipe(v.string(), v.minLength(1)))),
  originAnchorIds: v.optional(v.array(v.pipe(v.string(), v.minLength(1)))),
  originAnchorNodeIds: v.optional(v.array(v.pipe(v.string(), v.minLength(1)))),
  resumePredicates: v.array(SemanticPredicateSchema),
  remainingActiveBudget: v.pipe(v.number(), v.integer(), v.minValue(0)),
  progressEvidenceRefs: v.array(v.pipe(v.string(), v.minLength(1))),
  suspendedAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
  reason: v.pipe(v.string(), v.minLength(1)),
})

export type LogisticsMode
  = | 'normal'
    | 'conserve_and_seek_anchor'
    | 'return_to_service'
    | 'service_interaction'
    | 'resume_frontier'
    | 'emergency_survival'

export const LogisticsModeSchema = v.picklist([
  'normal',
  'conserve_and_seek_anchor',
  'return_to_service',
  'service_interaction',
  'resume_frontier',
  'emergency_survival',
])

export interface CapabilityGroupRequirement {
  groupId: string
  channelIds: string[]
  minSatisfiedCount: number
}

export const CapabilityGroupRequirementSchema = v.pipe(
  v.object({
    groupId: v.pipe(v.string(), v.minLength(1)),
    channelIds: v.pipe(v.array(v.pipe(v.string(), v.minLength(1))), v.minLength(1)),
    minSatisfiedCount: v.pipe(v.number(), v.integer(), v.minValue(1)),
  }),
  v.check(
    req => new Set(req.channelIds).size === req.channelIds.length,
    'CapabilityGroupRequirement channelIds must not contain duplicates.',
  ),
  v.check(
    req => req.minSatisfiedCount <= req.channelIds.length,
    'CapabilityGroupRequirement minSatisfiedCount cannot exceed channelIds length.',
  ),
)

export interface RiskQuantileAlphaRational {
  numerator: number
  denominator: number
}

export const RiskQuantileAlphaRationalSchema = v.pipe(
  v.object({
    numerator: v.pipe(v.number(), v.safeInteger(), v.minValue(1)),
    denominator: v.pipe(v.number(), v.safeInteger(), v.minValue(2)),
  }),
  v.check(
    r => r.numerator * 2 <= r.denominator,
    'RiskQuantileAlphaRational must satisfy 0 < numerator / denominator <= 0.5.',
  ),
)

export interface HomeostaticLogisticsThresholds {
  enterThresholdL: number
  exitThresholdH: number
  oneWayEntryThreshold: number
  emergencyThreshold: number
  riskQuantileAlpha: number
  riskQuantileAlphaRational?: RiskQuantileAlphaRational
  defaultSurvivalReserveRatio: number
  confidenceDecayPerStep: number
  intervalWideningPerStep: number
  minConfidenceFloor: number
  causalVerificationEpsilon: number
  maxCycleRepeatsBeforeInfeasible: number
}

export const HomeostaticLogisticsThresholdsSchema = v.pipe(
  v.object({
    enterThresholdL: v.pipe(v.number(), v.finite()),
    exitThresholdH: v.pipe(v.number(), v.finite()),
    oneWayEntryThreshold: v.pipe(v.number(), v.finite()),
    emergencyThreshold: v.pipe(v.number(), v.finite()),
    riskQuantileAlpha: v.pipe(v.number(), v.finite(), v.gtValue(0), v.maxValue(0.5)),
    riskQuantileAlphaRational: v.optional(RiskQuantileAlphaRationalSchema),
    defaultSurvivalReserveRatio: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(0.9)),
    confidenceDecayPerStep: v.pipe(v.number(), v.finite(), v.gtValue(0), v.ltValue(1)),
    intervalWideningPerStep: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
    minConfidenceFloor: v.pipe(v.number(), v.finite(), v.gtValue(0), v.maxValue(1)),
    causalVerificationEpsilon: v.pipe(v.number(), v.finite(), v.gtValue(0)),
    maxCycleRepeatsBeforeInfeasible: v.pipe(v.number(), v.integer(), v.minValue(2)),
  }),
  v.check(
    t => t.exitThresholdH > t.enterThresholdL,
    'Dual-threshold hysteresis requires exitThresholdH > enterThresholdL.',
  ),
  v.check(
    t => t.oneWayEntryThreshold >= t.exitThresholdH,
    'Irreversible boundary crossing requires oneWayEntryThreshold >= exitThresholdH.',
  ),
)

export interface LogisticsCycleRecord {
  signature: string
  count: number
  lastStep: number
  bestFrontierProgressVersion: number
  markedInfeasible?: boolean
  excludedStepKeys?: string[]
}

export const LogisticsCycleRecordSchema = v.object({
  signature: v.pipe(v.string(), v.minLength(1)),
  count: v.pipe(v.number(), v.integer(), v.minValue(1)),
  lastStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
  bestFrontierProgressVersion: v.pipe(v.number(), v.integer(), v.minValue(0)),
  markedInfeasible: v.optional(v.boolean()),
  excludedStepKeys: v.optional(v.array(v.pipe(v.string(), v.minLength(1)))),
})

export interface AnchorWorldlineUsageSnapshot {
  verification: ServiceAnchorVerificationTier
  successfulUses: number
  failedUses: number
  consumedInTimelineEpoch?: number
  consumedAtStep?: number
  lastSuccessfulUseEpoch?: number
  lastSuccessfulUseStep?: number
  lastDispatchedReceiptId?: string
  processedReceiptEvents?: ProcessedServiceReceiptEvent[]
  successfulUseEvents?: AnchorUseAttributionEvent[]
  failedUseEvents?: AnchorUseAttributionEvent[]
  transactionEvidences?: AnchorTransactionEvidence[]
  baselineSuccessfulUses?: number
  baselineSuccessfulUsesExplicit?: boolean
  baselineFailedUses?: number
  baselineFailedUsesExplicit?: boolean
  conversionUsedCounts: Record<string, number>
  conversionBaselineUsedCounts?: Record<string, number>
  conversionBaselineExplicit?: Record<string, boolean>
  conversionUsageEvents?: Record<string, ConversionUsageEvent[]>
}

export const AnchorWorldlineUsageSnapshotSchema = v.object({
  verification: ServiceAnchorVerificationTierSchema,
  successfulUses: v.pipe(v.number(), v.integer(), v.minValue(0)),
  failedUses: v.pipe(v.number(), v.integer(), v.minValue(0)),
  consumedInTimelineEpoch: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  consumedAtStep: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  lastSuccessfulUseEpoch: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  lastSuccessfulUseStep: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  lastDispatchedReceiptId: v.optional(v.pipe(v.string(), v.minLength(1))),
  processedReceiptEvents: v.optional(v.array(ProcessedServiceReceiptEventSchema)),
  successfulUseEvents: v.optional(v.array(AnchorUseAttributionEventSchema)),
  failedUseEvents: v.optional(v.array(AnchorUseAttributionEventSchema)),
  transactionEvidences: v.optional(v.array(AnchorTransactionEvidenceSchema)),
  baselineSuccessfulUses: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  baselineSuccessfulUsesExplicit: v.optional(v.boolean()),
  baselineFailedUses: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  baselineFailedUsesExplicit: v.optional(v.boolean()),
  conversionUsedCounts: safeIdentifierRecordSchema(v.pipe(v.number(), v.integer(), v.minValue(0))),
  conversionBaselineUsedCounts: v.optional(safeIdentifierRecordSchema(v.pipe(v.number(), v.integer(), v.minValue(0)))),
  conversionBaselineExplicit: v.optional(safeIdentifierRecordSchema(v.boolean())),
  conversionUsageEvents: v.optional(safeIdentifierRecordSchema(v.array(ConversionUsageEventSchema))),
})

export interface LogisticsWorldlineSnapshot {
  checkpointId: string
  timelineEpoch: number
  savedAtStep: number
  mode: LogisticsMode
  channels: Record<string, ResourceChannel>
  fieldConversions: Record<string, ResourceConversion>
  anchorUsage: Record<string, AnchorWorldlineUsageSnapshot>
  activeBookmark?: SuspendedFrontierBookmark
  targetAnchorId?: string
  capabilityVersion: string
  routeConditionVersion: string
  frontierProgressVersion: number
  cycleHistory: Record<string, LogisticsCycleRecord>
}

export const LogisticsWorldlineSnapshotSchema = v.object({
  checkpointId: v.pipe(v.string(), v.minLength(1)),
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  savedAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
  mode: LogisticsModeSchema,
  channels: orderedEntityRecordSchema(ResourceChannelSchema, 'snapshot.channels'),
  fieldConversions: orderedEntityRecordSchema(ResourceConversionSchema, 'snapshot.fieldConversions'),
  anchorUsage: safeIdentifierRecordSchema(AnchorWorldlineUsageSnapshotSchema),
  activeBookmark: v.optional(SuspendedFrontierBookmarkSchema),
  targetAnchorId: v.optional(v.pipe(v.string(), v.minLength(1))),
  capabilityVersion: v.pipe(v.string(), v.minLength(1)),
  routeConditionVersion: v.pipe(v.string(), v.minLength(1)),
  frontierProgressVersion: v.pipe(v.number(), v.integer(), v.minValue(0)),
  cycleHistory: safeIdentifierRecordSchema(LogisticsCycleRecordSchema),
})

export interface HomeostaticLogisticsState {
  timelineEpoch: number
  mode: LogisticsMode
  channels: Record<string, ResourceChannel>
  fieldConversions: Record<string, ResourceConversion>
  anchors: Record<string, VerifiedServiceAnchor>
  routeEdges: Record<string, RouteEdgeEvidence>
  capabilityRequirements: CapabilityGroupRequirement[]
  activeBookmark?: SuspendedFrontierBookmark
  targetAnchorId?: string
  capabilityVersion: string
  routeConditionVersion: string
  frontierProgressVersion: number
  cycleHistory: Record<string, LogisticsCycleRecord>
  checkpoints: Record<string, LogisticsWorldlineSnapshot>
  thresholds: HomeostaticLogisticsThresholds
  shadowMode: boolean
  lastUpdatedAtStep: number
}

export const HomeostaticLogisticsStateSchema = v.object({
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  mode: LogisticsModeSchema,
  channels: orderedEntityRecordSchema(ResourceChannelSchema, 'channels'),
  fieldConversions: orderedEntityRecordSchema(ResourceConversionSchema, 'fieldConversions'),
  anchors: orderedEntityRecordSchema(VerifiedServiceAnchorSchema, 'anchors'),
  routeEdges: orderedEntityRecordSchema(RouteEdgeEvidenceSchema, 'routeEdges'),
  capabilityRequirements: v.array(CapabilityGroupRequirementSchema),
  activeBookmark: v.optional(SuspendedFrontierBookmarkSchema),
  targetAnchorId: v.optional(v.pipe(v.string(), v.minLength(1))),
  capabilityVersion: v.pipe(v.string(), v.minLength(1)),
  routeConditionVersion: v.pipe(v.string(), v.minLength(1)),
  frontierProgressVersion: v.pipe(v.number(), v.integer(), v.minValue(0)),
  cycleHistory: safeIdentifierRecordSchema(LogisticsCycleRecordSchema),
  checkpoints: safeIdentifierRecordSchema(LogisticsWorldlineSnapshotSchema),
  thresholds: HomeostaticLogisticsThresholdsSchema,
  shadowMode: v.boolean(),
  lastUpdatedAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
})

export type StepResourceEventKind = 'known_loss' | 'known_gain' | 'encounter' | 'defeat'

export interface StepResourceEventInput {
  kind: StepResourceEventKind
  channelId?: string
  amount?: number
  minAmount?: number
  maxAmount?: number
  confidencePenalty?: number
  evidenceRef?: string
}

export interface ServiceDispatchReceipt {
  dispatchedActionKey: string
  receiptId: string
  conversionId?: string
}

export type ConservationDirective
  = | 'use_field_stock_conversion'
    | 'explore_low_loss_high_info_exit'
    | 'avoid_high_loss_optional_edges'
    | 'interact_candidate_anchor'
    | 'hold_survival_reserve'

export const ConservationDirectiveSchema = v.picklist([
  'use_field_stock_conversion',
  'explore_low_loss_high_info_exit',
  'avoid_high_loss_optional_edges',
  'interact_candidate_anchor',
  'hold_survival_reserve',
])

export interface LogisticsRouteStep {
  fromNode: string
  toNode: string
  actionSignature: string
  contextKey: string
  unexploredDestination?: boolean
  implicitContextKey?: boolean
}

export const LogisticsRouteStepSchema = v.object({
  fromNode: v.pipe(v.string(), v.minLength(1)),
  toNode: v.pipe(v.string(), v.minLength(1)),
  actionSignature: v.pipe(v.string(), v.minLength(1)),
  contextKey: v.pipe(v.string(), v.minLength(1)),
  unexploredDestination: v.optional(v.boolean()),
  implicitContextKey: v.optional(v.boolean()),
})

export interface ProposedAdvanceOption {
  optionId: string
  fromNode: string
  toNode: string
  actionSignature: string
  contextKey?: string
  implicitContextKey?: boolean
  unexploredDestination?: boolean
  riskSourceId?: string
  estimatedLossSamples?: ResourceAmount[][]
}

export interface CandidateUnexploredExitInput {
  fromNode?: string
  actionSignature: string
  toNode?: string
  contextKey?: string
  unexploredDestination?: boolean
  implicitContextKey?: boolean
  estimatedLossSamples?: ResourceAmount[][]
}

export interface DirectedSccEdgeDiagnostic {
  edgeKey: string
  fromNode: string
  toNode: string
  actionSignature: string
  fromComponent: number
  toComponent: number
  reverseReachability: ReverseReachabilityStatus
  losesReachableServiceAnchor: boolean
}

export interface DirectedGraphSccSummary {
  componentByNode: Record<string, number>
  components: string[][]
  crossComponentEdges: DirectedSccEdgeDiagnostic[]
}

export type ServiceAdjudicationConfoundingEvent
  = | 'battle_end_regen'
    | 'turn_end_regen'
    | 'level_up'
    | 'respawn_after_defeat'
    | 'save_restore'
    | 'timeline_rollback'

export type ServiceAdjudicationOutcome
  = | 'effect_verified'
    | 'effect_verified_and_exhausted'
    | 'interface_verified'
    | 'inconclusive_at_full_capacity'
    | 'rejected_no_dispatch'
    | 'rejected_confounded'
    | 'failed_no_recovery'

export interface LogisticsDecision {
  mode: LogisticsMode
  previousMode: LogisticsMode
  preemptActiveObjective: boolean
  shadowOnly: boolean
  safetyMargin: number | 'unknown'
  roundTripMargin?: number | 'unknown'
  bottleneckChannelId?: string
  selectedAnchorId?: string
  plannedRoute?: LogisticsRouteStep[]
  recommendedFieldConversionId?: string
  recommendedExplorationEdge?: LogisticsRouteStep
  conservationDirectives: ConservationDirective[]
  bookmark?: SuspendedFrontierBookmark
  resumedBookmark?: SuspendedFrontierBookmark
  crossedIrreversibleBoundary: boolean
  logisticsCycleInfeasible?: boolean
  cycleSignature?: string
  reason: string
}
