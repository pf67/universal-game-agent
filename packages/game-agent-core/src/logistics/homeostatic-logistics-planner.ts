import type { UnifiedStateGraph } from '../memory/state-graph'
import type { GenericVisualPlaceMemory } from '../memory/visual-place-memory'
import type { SemanticPredicate, SemanticPredicateContext } from '../objectives/predicates'
import type {
  AnchorTransactionEvidence,
  AnchorUseAttributionEvent,
  AnchorWorldlineUsageSnapshot,
  CandidateUnexploredExitInput,
  CapabilityGroupRequirement,
  ConservationDirective,
  ConversionUsageEvent,
  DirectedGraphSccSummary,
  DirectedSccEdgeDiagnostic,
  HomeostaticLogisticsState,
  HomeostaticLogisticsThresholds,
  LegacyResourceRefreshScope,
  LogisticsCycleRecord,
  LogisticsDecision,
  LogisticsMode,
  LogisticsRouteStep,
  LogisticsWorldlineSnapshot,
  ProcessedServiceReceiptEvent,
  ProposedAdvanceOption,
  ResourceAmount,
  ResourceChannel,
  ResourceConversion,
  ResourceDepletionEffect,
  ResourceRole,
  ReverseReachabilityStatus,
  RiskQuantileAlphaRational,
  RouteEdgeEvidence,
  RouteEdgeEvidenceInput,
  RouteTraversalOutcome,
  ServiceAdjudicationConfoundingEvent,
  ServiceAdjudicationOutcome,
  ServiceDispatchReceipt,
  StepResourceEventInput,
  SuspendedFrontierBookmark,
  VerifiedServiceAnchor,
} from './logistics-contracts'

import * as v from 'valibot'

import { evaluateSemanticPredicate } from '../objectives/predicates'
import {
  assertUnambiguousRecordRegistrationOrder,
  CapabilityGroupRequirementSchema,
  cloneToNullProtoRecord,
  createNullProtoRecord,
  entriesOwnRecord,
  getOwnRecordValue,
  hasOwnRecordKey,
  HomeostaticLogisticsThresholdsSchema,
  isValidRegistrationOrder,
  keysOwnRecord,
  MAX_ROUTE_EDGE_SAMPLES,
  MAX_VALID_REGISTRATION_ORDER,
  normalizeLegacyRefreshScope,
  setOwnRecordValue,
  valuesOwnRecord,
} from './logistics-contracts'

export const DEFAULT_HOMEOSTATIC_LOGISTICS_THRESHOLDS: HomeostaticLogisticsThresholds = {
  enterThresholdL: 0,
  exitThresholdH: 0.15,
  oneWayEntryThreshold: 0.2,
  emergencyThreshold: -0.2,
  riskQuantileAlpha: 0.2,
  defaultSurvivalReserveRatio: 0.1,
  confidenceDecayPerStep: 0.05,
  intervalWideningPerStep: 0.01,
  minConfidenceFloor: 0.1,
  causalVerificationEpsilon: 0.5,
  maxCycleRepeatsBeforeInfeasible: 2,
}

const MAX_EXACT_SCENARIO_PRODUCT = 4096
const MAX_CONVOLUTION_PMF_BINS = 256
const MAX_CANDIDATE_RETURN_PATHS = 8
const MAX_EVIDENCE_REFS = 16
const UNANCHORED_LOCAL_HORIZON_STEPS = 1

export interface CreateHomeostaticLogisticsStateParams {
  timelineEpoch?: number
  mode?: LogisticsMode
  channels?: ReadonlyArray<ResourceChannel> | ReadonlyMap<string, ResourceChannel> | Record<string, ResourceChannel>
  fieldConversions?: ReadonlyArray<ResourceConversion> | ReadonlyMap<string, ResourceConversion> | Record<string, ResourceConversion>
  anchors?: ReadonlyArray<VerifiedServiceAnchor> | ReadonlyMap<string, VerifiedServiceAnchor> | Record<string, VerifiedServiceAnchor>
  routeEdges?: ReadonlyArray<RouteEdgeEvidenceInput> | ReadonlyMap<string, RouteEdgeEvidenceInput> | Record<string, RouteEdgeEvidenceInput>
  capabilityRequirements?: ReadonlyArray<CapabilityGroupRequirement>
  activeBookmark?: SuspendedFrontierBookmark
  targetAnchorId?: string
  capabilityVersion?: string
  routeConditionVersion?: string
  frontierProgressVersion?: number
  thresholds?: Partial<HomeostaticLogisticsThresholds>
  shadowMode?: boolean
  initialStep?: number
}

export function getExplicitContextKey(item: {
  contextKey?: string
  implicitContextKey?: boolean
}): string | undefined {
  return item.implicitContextKey ? undefined : item.contextKey
}

export function makeRouteEdgeKey(
  fromNode: string,
  actionSignature: string,
  toNode: string,
  contextKey?: string,
  implicitContextKey?: boolean,
): string {
  const isImplicit = implicitContextKey === true || contextKey === undefined
  return JSON.stringify([fromNode, actionSignature, toNode, isImplicit ? null : contextKey])
}

export function makeStepTripletKey(fromNode: string, actionSignature: string, toNode: string): string {
  return JSON.stringify([fromNode, actionSignature, toNode])
}

type StepDestination
  = | { readonly known: true, readonly nodeId: string }
    | { readonly known: false }

function classifyStepDestination(step: {
  toNode: string
  unexploredDestination?: boolean
}): StepDestination {
  if (step.unexploredDestination)
    return { known: false }
  return { known: true, nodeId: step.toNode }
}

function makeUnexploredStepExclusionKey(fromNode: string, actionSignature: string): string {
  return JSON.stringify([1, fromNode, actionSignature])
}

function makeStepExclusionKey(step: {
  fromNode: string
  actionSignature: string
  toNode: string
  unexploredDestination?: boolean
}): string {
  const dest = classifyStepDestination(step)
  return dest.known
    ? makeStepTripletKey(step.fromNode, step.actionSignature, dest.nodeId)
    : makeUnexploredStepExclusionKey(step.fromNode, step.actionSignature)
}

function migrateLegacyExcludedStepKey(rawKey: string): string | undefined {
  if (rawKey.startsWith('[')) {
    try {
      const parsed: unknown = JSON.parse(rawKey)
      if (Array.isArray(parsed)) {
        if (
          parsed.length === 3
          && parsed.every(item => typeof item === 'string' && item.length > 0)
        ) {
          return rawKey
        }
        if (
          parsed.length === 4
          && parsed.slice(0, 3).every(item => typeof item === 'string' && item.length > 0)
          && (parsed[3] === null || (typeof parsed[3] === 'string' && parsed[3].length > 0))
        ) {
          return rawKey
        }
        if (
          parsed.length === 3
          && parsed[0] === 1
          && typeof parsed[1] === 'string'
          && parsed[1].length > 0
          && typeof parsed[2] === 'string'
          && parsed[2].length > 0
        ) {
          return rawKey
        }
      }
    }
    catch {
      return undefined
    }
    return undefined
  }
  const parts = rawKey.split('\u003A\u003A')
  if (parts.length === 3 && parts.every(p => p.length > 0))
    return makeStepTripletKey(parts[0]!, parts[1]!, parts[2]!)
  return undefined
}

function isStepInExcludedSet(
  excludedStepKeys: ReadonlySet<string>,
  fromNode: string,
  actionSignature: string,
  toNode: string,
  explicitContextKey?: string,
  checkImplicitFourTuple = false,
): boolean {
  if (excludedStepKeys.has(makeStepTripletKey(fromNode, actionSignature, toNode)))
    return true
  if (explicitContextKey !== undefined) {
    if (excludedStepKeys.has(makeRouteEdgeKey(fromNode, actionSignature, toNode, explicitContextKey, false)))
      return true
  }
  else if (checkImplicitFourTuple) {
    if (excludedStepKeys.has(makeRouteEdgeKey(fromNode, actionSignature, toNode, undefined, true)))
      return true
  }
  return false
}

function sanitizeDecisionMargin(val: number | 'unknown'): number | 'unknown' {
  return typeof val === 'number' && Number.isFinite(val) ? val : 'unknown'
}

function normalizeSingleUnorderedRecordEntry<T extends { registrationOrder?: number }>(
  record: Record<string, T>,
  label: string,
): Record<string, T> {
  assertUnambiguousRecordRegistrationOrder(record, label)
  const entries = entriesOwnRecord(record)
  if (entries.length === 1 && entries[0]![1].registrationOrder === undefined) {
    const [onlyKey, onlyVal] = entries[0]!
    const out = cloneToNullProtoRecord(record)
    setOwnRecordValue(out, onlyKey, {
      ...structuredClone(onlyVal),
      registrationOrder: 0,
    })
    return out
  }
  return record
}

function computeRegistrationOrderCursor<T extends { registrationOrder?: number }>(
  items: Iterable<T>,
): { cursor: number, reserved: Set<number> } {
  const reserved = new Set<number>()
  let maxOrder = -1
  let count = 0
  for (const item of items) {
    count += 1
    if (item.registrationOrder !== undefined) {
      if (!isValidRegistrationOrder(item.registrationOrder)) {
        throw new Error(
          `Entity carries unsafe registrationOrder (${String(item.registrationOrder)}); must be a safe non-negative integer <= ${MAX_VALID_REGISTRATION_ORDER}.`,
        )
      }
      reserved.add(item.registrationOrder)
      if (item.registrationOrder > maxOrder)
        maxOrder = item.registrationOrder
    }
  }
  return {
    cursor: Math.max(maxOrder + 1, count),
    reserved,
  }
}

function getNextRegistrationOrder<T extends { registrationOrder?: number }>(
  items: Iterable<T>,
): number {
  const { cursor, reserved } = computeRegistrationOrderCursor(items)
  return allocateNextFreeOrder(cursor, reserved)
}

function sortRegisteredEntities<T extends { registrationOrder?: number }>(
  record: Record<string, T>,
): T[] {
  return valuesOwnRecord(record)
    .map((item, fallbackIdx) => ({
      item,
      order: item.registrationOrder ?? (Number.MAX_SAFE_INTEGER - 1_000_000 + fallbackIdx),
      fallbackIdx,
    }))
    .sort((a, b) => a.order - b.order || a.fallbackIdx - b.fallbackIdx)
    .map(entry => entry.item)
}

function getOrderedChannels(channels: Record<string, ResourceChannel>): ResourceChannel[] {
  return sortRegisteredEntities(channels)
}

function getOrderedConversions(conversions: Record<string, ResourceConversion>): ResourceConversion[] {
  return sortRegisteredEntities(conversions)
}

function getOrderedAnchors(anchors: Record<string, VerifiedServiceAnchor>): VerifiedServiceAnchor[] {
  return sortRegisteredEntities(anchors)
}

function getOrderedRouteEdges(routeEdges: Record<string, RouteEdgeEvidence>): RouteEdgeEvidence[] {
  return sortRegisteredEntities(routeEdges)
}

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val))
}

function mergeEvidenceRefs(existing: readonly string[], added?: string): string[] {
  if (!added)
    return [...existing].slice(-MAX_EVIDENCE_REFS)
  const deduped = existing.includes(added) ? [...existing] : [...existing, added]
  return deduped.slice(-MAX_EVIDENCE_REFS)
}

function canonicalizeLossSample(vec: readonly ResourceAmount[]): ResourceAmount[] {
  const sumByCh = new Map<string, number>()
  for (const item of vec) {
    if (item.amount > 0)
      sumByCh.set(item.channelId, (sumByCh.get(item.channelId) ?? 0) + item.amount)
  }
  return [...sumByCh.entries()].map(([channelId, amount]) => ({ channelId, amount }))
}

function isTerminalSurvivalChannel(ch: ResourceChannel): boolean {
  if (ch.refreshScope === 'turn' || ch.refreshScope === 'encounter')
    return false
  return ch.role === 'survival' || ch.depletionEffect === 'terminal_risk'
}

function isRegisteredCrossMapCriticalChannel(
  ch: ResourceChannel | undefined,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
): boolean {
  if (!ch)
    return false
  if (ch.refreshScope === 'turn' || ch.refreshScope === 'encounter')
    return false
  const isTerminalSurv = isTerminalSurvivalChannel(ch)
  if (!isTerminalSurv && ch.role !== 'survival' && ch.role !== 'action')
    return false
  if (
    !isTerminalSurv
    && ch.role === 'action'
    && ch.depletionEffect === 'reduced_options'
    && !capabilityRequirements.some(req => req.channelIds.includes(ch.channelId))
  ) {
    return false
  }
  return true
}

function mergeConversionEventLogs(
  prevEvents?: readonly ConversionUsageEvent[],
  obsEvents?: readonly ConversionUsageEvent[],
): ConversionUsageEvent[] | undefined {
  interface StepEventGroup {
    timelineEpoch: number
    stepIndex: number
    prevReceiptedById: Map<string, ConversionUsageEvent>
    obsReceiptedById: Map<string, ConversionUsageEvent>
    prevHasUnreceipted: boolean
    obsHasUnreceipted: boolean
  }

  const hasObsInput = obsEvents !== undefined && obsEvents.length > 0
  const groupsByStepKey = new Map<string, StepEventGroup>()
  const ensureGroup = (ev: ConversionUsageEvent): StepEventGroup => {
    const stepKey = JSON.stringify([ev.timelineEpoch, ev.stepIndex])
    let grp = groupsByStepKey.get(stepKey)
    if (!grp) {
      grp = {
        timelineEpoch: ev.timelineEpoch,
        stepIndex: ev.stepIndex,
        prevReceiptedById: new Map<string, ConversionUsageEvent>(),
        obsReceiptedById: new Map<string, ConversionUsageEvent>(),
        prevHasUnreceipted: false,
        obsHasUnreceipted: false,
      }
      groupsByStepKey.set(stepKey, grp)
    }
    return grp
  }

  for (const ev of prevEvents ?? []) {
    const grp = ensureGroup(ev)
    if (ev.receiptId !== undefined) {
      if (!grp.prevReceiptedById.has(ev.receiptId))
        grp.prevReceiptedById.set(ev.receiptId, structuredClone(ev))
    }
    else {
      grp.prevHasUnreceipted = true
    }
  }

  for (const ev of obsEvents ?? []) {
    const grp = ensureGroup(ev)
    if (ev.receiptId !== undefined) {
      if (!grp.obsReceiptedById.has(ev.receiptId))
        grp.obsReceiptedById.set(ev.receiptId, structuredClone(ev))
    }
    else {
      grp.obsHasUnreceipted = true
    }
  }

  const merged: ConversionUsageEvent[] = []
  for (const grp of groupsByStepKey.values()) {
    const combinedReceipted = new Map<string, ConversionUsageEvent>()
    for (const [rId, ev] of grp.prevReceiptedById.entries())
      combinedReceipted.set(rId, ev)
    for (const [rId, ev] of grp.obsReceiptedById.entries()) {
      if (!combinedReceipted.has(rId))
        combinedReceipted.set(rId, ev)
    }

    // `P1-02`: Single-array normalization (`!hasObsInput`) MUST keep BOTH an existing unreceipted
    // transaction and distinct receipted transactions on the same `(epoch, step)` (while still
    // deduplicating duplicate unreceipted entries). Cross-array merging (`prev + obs`) preserves
    // an already-paired `(unreceipted + receipted)` log on either side, while still allowing an
    // unreceipted catalog report (`obs`) to reconcile into an existing receipted entry (`prev`).
    const keepUnreceipted = !hasObsInput
      ? grp.prevHasUnreceipted
      : (
          (grp.prevHasUnreceipted && grp.prevReceiptedById.size > 0)
          || (grp.obsHasUnreceipted && grp.obsReceiptedById.size > 0)
          || ((grp.prevHasUnreceipted || grp.obsHasUnreceipted) && combinedReceipted.size === 0)
        )

    if (keepUnreceipted) {
      merged.push({
        timelineEpoch: grp.timelineEpoch,
        stepIndex: grp.stepIndex,
      })
    }
    for (const receiptedEv of combinedReceipted.values())
      merged.push(receiptedEv)
  }
  return merged.length > 0 ? merged : undefined
}

function hasExplicitConversionBaseline(conv: {
  baselineUsedCount?: number
  baselineExplicit?: boolean
}): boolean {
  return conv.baselineExplicit === true
    || (conv.baselineExplicit === undefined && conv.baselineUsedCount !== undefined)
}

function normalizeResourceConversionBaseline(conv: ResourceConversion): ResourceConversion {
  const cloned = structuredClone(conv)
  if (cloned.repeatability !== 'limited') {
    delete cloned.baselineExplicit
    return cloned
  }
  const dedupedEvents = mergeConversionEventLogs(cloned.usageEvents)
  if (dedupedEvents)
    cloned.usageEvents = dedupedEvents
  else
    delete cloned.usageEvents

  const rawHadExplicitBaseline = hasExplicitConversionBaseline(conv)
  const loggedLen = cloned.usageEvents?.length ?? 0
  const effectiveUsed = cloned.usedCount ?? loggedLen
  const derivedBase = rawHadExplicitBaseline
    ? Math.max(0, cloned.baselineUsedCount ?? 0)
    : Math.max(
        Math.max(0, cloned.baselineUsedCount ?? 0),
        Math.max(0, effectiveUsed - loggedLen),
      )
  if (rawHadExplicitBaseline) {
    cloned.baselineUsedCount = derivedBase
    cloned.baselineExplicit = true
  }
  else if (derivedBase > 0) {
    cloned.baselineUsedCount = derivedBase
    cloned.baselineExplicit = false
  }
  else {
    delete cloned.baselineUsedCount
    delete cloned.baselineExplicit
  }
  if (cloned.usedCount !== undefined || loggedLen > 0 || derivedBase > 0 || rawHadExplicitBaseline) {
    cloned.usedCount = Math.max(effectiveUsed, derivedBase + loggedLen)
  }
  return cloned
}

function ensureDefeatSampleHasSurvivalPenalty(
  losses: readonly ResourceAmount[],
  channels?: Record<string, ResourceChannel>,
): ResourceAmount[] {
  const sanitized = canonicalizeLossSample(losses)

  if (!channels)
    return sanitized

  const terminalChannels = getOrderedChannels(channels).filter(ch => isTerminalSurvivalChannel(ch))
  if (terminalChannels.length === 0)
    return sanitized

  const hasRegisteredPositiveTerminalLoss = sanitized.some((item) => {
    const ch = getOwnRecordValue(channels, item.channelId)
    return Boolean(ch && isTerminalSurvivalChannel(ch)) && item.amount > 0
  })

  if (hasRegisteredPositiveTerminalLoss)
    return sanitized

  return [
    ...sanitized.filter((item) => {
      const ch = getOwnRecordValue(channels, item.channelId)
      return !ch || !isTerminalSurvivalChannel(ch)
    }),
    ...terminalChannels.map(ch => ({
      channelId: ch.channelId,
      amount: Math.max(1, ch.estimate?.capacity ?? ch.estimate?.upper ?? ch.scale ?? 100),
    })),
  ]
}

/**
 * Normalizes a `RouteEdgeEvidenceInput` so `durationSamples`, `resourceLossSamples`,
 * `outcomeSamples`, and `lossMeasuredFlags` are strictly length-aligned (`<= 32`),
 * preserving defeat outcomes even when historical `resourceLossSamples` was omitted/empty,
 * keeping unmeasured non-defeat loss slots marked `lossMeasuredFlags[idx] = false`
 * (never fabricating measured zero-loss from duration-only traversals), and never
 * extrapolating `successfulArrivalCount` from out-of-window defeats.
 */
export function normalizeRouteEdgeEvidence(
  input: RouteEdgeEvidenceInput,
  channels?: Record<string, ResourceChannel>,
): RouteEdgeEvidence {
  const rawDurations = input.durationSamples
  const rawLosses = input.resourceLossSamples
  const rawOutcomes = input.outcomeSamples ?? []
  const rawMeasuredFlags = input.lossMeasuredFlags
  const maxSampleLen = Math.max(rawDurations.length, rawLosses.length, rawOutcomes.length)
  const missingLossPrefixCount = Math.max(0, maxSampleLen - rawLosses.length)

  const paddedDurations = rawDurations.length >= maxSampleLen
    ? [...rawDurations]
    : [
        ...Array.from({ length: maxSampleLen - rawDurations.length }, () => 1),
        ...rawDurations,
      ]

  const paddedLosses = rawLosses.length >= maxSampleLen
    ? [...rawLosses]
    : [
        ...Array.from({ length: missingLossPrefixCount }, (): ResourceAmount[] => []),
        ...rawLosses,
      ]

  const paddedLossMeasured: boolean[] = Array.from({ length: maxSampleLen }, (_, fullIdx) => {
    if (fullIdx < missingLossPrefixCount)
      return false
    const rawIdx = fullIdx - missingLossPrefixCount
    return rawMeasuredFlags && rawIdx < rawMeasuredFlags.length
      ? rawMeasuredFlags[rawIdx]!
      : true
  })

  const paddedOutcomes = rawOutcomes.length >= maxSampleLen
    ? [...rawOutcomes]
    : [
        ...Array.from(
          { length: maxSampleLen - rawOutcomes.length },
          (): RouteTraversalOutcome => 'unknown',
        ),
        ...rawOutcomes,
      ]

  const durations = paddedDurations
    .slice(-MAX_ROUTE_EDGE_SAMPLES)
    .map(d => Math.max(0, d))
  const alignedOutcomes = paddedOutcomes.slice(-MAX_ROUTE_EDGE_SAMPLES)
  const slicedLosses = paddedLosses.slice(-MAX_ROUTE_EDGE_SAMPLES)
  const slicedMeasured = paddedLossMeasured.slice(-MAX_ROUTE_EDGE_SAMPLES)

  const lossMeasuredFlags = slicedMeasured.map(
    (flag, idx) => alignedOutcomes[idx] === 'defeat' ? true : flag,
  )

  const losses = slicedLosses.map((vec, idx) =>
    alignedOutcomes[idx] === 'defeat'
      ? ensureDefeatSampleHasSurvivalPenalty(vec, channels)
      : canonicalizeLossSample(vec),
  )

  const traversalCount = Math.max(0, Math.trunc(input.traversalCount))
  let successfulArrivalCount: number
  if (input.successfulArrivalCount !== undefined) {
    successfulArrivalCount = clamp(Math.trunc(input.successfulArrivalCount), 0, traversalCount)
  }
  else if (traversalCount === 0) {
    successfulArrivalCount = 0
  }
  else {
    const explicitSuccessSamples = alignedOutcomes.filter(
      o => o === 'clean' || o === 'encounter',
    ).length
    successfulArrivalCount = clamp(explicitSuccessSamples, 0, traversalCount)
  }

  const isImplicitContext = input.implicitContextKey === true || input.contextKey === undefined
  const wireContextKey = input.contextKey ?? 'default'

  return {
    fromNode: input.fromNode,
    toNode: input.toNode,
    actionSignature: input.actionSignature,
    contextKey: wireContextKey,
    ...(isImplicitContext ? { implicitContextKey: true } : {}),
    traversalCount,
    successfulArrivalCount,
    durationSamples: durations,
    resourceLossSamples: losses,
    ...(lossMeasuredFlags.some(flag => !flag) ? { lossMeasuredFlags } : {}),
    outcomeSamples: alignedOutcomes,
    reverseReachability: input.reverseReachability,
    prerequisites: input.prerequisites.map(p => structuredClone(p)),
    evidenceRefs: [...input.evidenceRefs].slice(-MAX_EVIDENCE_REFS),
    ...(input.registrationOrder !== undefined ? { registrationOrder: input.registrationOrder } : {}),
  }
}

function synthesizeMissingAnchorAttributionFromReceipts(params: {
  successfulUseEvents?: readonly AnchorUseAttributionEvent[]
  failedUseEvents?: readonly AnchorUseAttributionEvent[]
  processedReceiptEvents?: readonly ProcessedServiceReceiptEvent[]
  successfulUses: number
  failedUses: number
}): {
  successEvents: AnchorUseAttributionEvent[] | undefined
  failEvents: AnchorUseAttributionEvent[] | undefined
  synthesizedSuccessFromReceipts: boolean
  synthesizedFailFromReceipts: boolean
} {
  const hasSuccessLog = Boolean(params.successfulUseEvents && params.successfulUseEvents.length > 0)
  const hasFailLog = Boolean(params.failedUseEvents && params.failedUseEvents.length > 0)
  const receipts = params.processedReceiptEvents ?? []

  let successEvents = hasSuccessLog
    ? params.successfulUseEvents!.map(ev => structuredClone(ev))
    : undefined
  let synthesizedSuccessFromReceipts = false
  if (!hasSuccessLog && receipts.length > 0 && params.successfulUses > 0) {
    // `P1-10-C`: Only migrate receipts strictly confirmed with `outcome === 'succeeded'` (NEVER `!== 'failed'`)!
    const succeededReceipts = receipts.filter(ev => ev.outcome === 'succeeded')
    if (succeededReceipts.length > 0) {
      successEvents = succeededReceipts.map(ev => ({
        timelineEpoch: ev.timelineEpoch,
        stepIndex: ev.stepIndex,
        receiptId: ev.receiptId,
        ...(ev.attributedConversionId !== undefined ? { conversionId: ev.attributedConversionId } : {}),
      }))
      synthesizedSuccessFromReceipts = true
    }
  }

  let failEvents = hasFailLog
    ? params.failedUseEvents!.map(ev => structuredClone(ev))
    : undefined
  let synthesizedFailFromReceipts = false
  if (!hasFailLog && receipts.length > 0 && params.failedUses > 0) {
    const failedReceipts = receipts.filter(ev => ev.outcome === 'failed')
    if (failedReceipts.length > 0) {
      failEvents = failedReceipts.map(ev => ({
        timelineEpoch: ev.timelineEpoch,
        stepIndex: ev.stepIndex,
        receiptId: ev.receiptId,
      }))
      synthesizedFailFromReceipts = true
    }
  }

  return {
    successEvents,
    failEvents,
    synthesizedSuccessFromReceipts,
    synthesizedFailFromReceipts,
  }
}

function normalizeAnchorUseBaselines(anchor: VerifiedServiceAnchor): VerifiedServiceAnchor {
  const cloned = structuredClone(anchor)
  // `P1-10-C`: Migrate legacy `processedReceiptEvents` (`outcome === 'succeeded'` / `'failed'`) into
  // `successfulUseEvents` / `failedUseEvents` BEFORE deriving initial baselines so factory init
  // (`createHomeostaticLogisticsState`) never freezes step-16 receipt counts into a phantom baseline!
  const migrated = synthesizeMissingAnchorAttributionFromReceipts({
    successfulUseEvents: cloned.successfulUseEvents,
    failedUseEvents: cloned.failedUseEvents,
    processedReceiptEvents: cloned.processedReceiptEvents,
    successfulUses: cloned.successfulUses,
    failedUses: cloned.failedUses,
  })
  if (migrated.successEvents && migrated.successEvents.length > 0)
    cloned.successfulUseEvents = migrated.successEvents
  if (migrated.failEvents && migrated.failEvents.length > 0)
    cloned.failedUseEvents = migrated.failEvents

  const successEventCount = cloned.successfulUseEvents?.length ?? 0
  const rawSuccessExplicit = anchor.baselineSuccessfulUsesExplicit === true
    || (
      anchor.baselineSuccessfulUsesExplicit === undefined
      && anchor.baselineSuccessfulUses !== undefined
      && !migrated.synthesizedSuccessFromReceipts
    )
  const derivedSuccessBase = rawSuccessExplicit
    ? Math.max(0, cloned.baselineSuccessfulUses ?? 0)
    : (cloned.baselineSuccessfulUses !== undefined
        ? Math.min(
            Math.max(0, cloned.baselineSuccessfulUses),
            Math.max(0, cloned.successfulUses - successEventCount),
          )
        : Math.max(0, cloned.successfulUses - successEventCount))
  if (rawSuccessExplicit) {
    cloned.baselineSuccessfulUses = derivedSuccessBase
    cloned.baselineSuccessfulUsesExplicit = true
  }
  else if (derivedSuccessBase > 0) {
    cloned.baselineSuccessfulUses = derivedSuccessBase
    cloned.baselineSuccessfulUsesExplicit = false
  }
  else {
    delete cloned.baselineSuccessfulUses
    delete cloned.baselineSuccessfulUsesExplicit
  }
  cloned.successfulUses = Math.max(cloned.successfulUses, derivedSuccessBase + successEventCount)

  const failEventCount = cloned.failedUseEvents?.length ?? 0
  const rawFailExplicit = anchor.baselineFailedUsesExplicit === true
    || (
      anchor.baselineFailedUsesExplicit === undefined
      && anchor.baselineFailedUses !== undefined
      && !migrated.synthesizedFailFromReceipts
    )
  const derivedFailBase = rawFailExplicit
    ? Math.max(0, cloned.baselineFailedUses ?? 0)
    : (cloned.baselineFailedUses !== undefined
        ? Math.min(
            Math.max(0, cloned.baselineFailedUses),
            Math.max(0, cloned.failedUses - failEventCount),
          )
        : Math.max(0, cloned.failedUses - failEventCount))
  if (rawFailExplicit) {
    cloned.baselineFailedUses = derivedFailBase
    cloned.baselineFailedUsesExplicit = true
  }
  else if (derivedFailBase > 0) {
    cloned.baselineFailedUses = derivedFailBase
    cloned.baselineFailedUsesExplicit = false
  }
  else {
    delete cloned.baselineFailedUses
    delete cloned.baselineFailedUsesExplicit
  }
  cloned.failedUses = Math.max(cloned.failedUses, derivedFailBase + failEventCount)
  return cloned
}

function assertValidExplicitOrders<T extends { registrationOrder?: number }>(
  items: Iterable<T>,
  label: string,
): void {
  const seen = new Set<number>()
  for (const item of items) {
    if (item.registrationOrder === undefined)
      continue
    if (!isValidRegistrationOrder(item.registrationOrder) || seen.has(item.registrationOrder)) {
      throw new Error(
        `Collection "${label}" contains invalid, unsafe, or duplicate explicit registrationOrder (${String(item.registrationOrder)}).`,
      )
    }
    seen.add(item.registrationOrder)
  }
}

function allocateNextFreeOrder(startOrder: number, reservedOrders: ReadonlySet<number>): number {
  let candidate = Math.max(0, startOrder)
  if (!isValidRegistrationOrder(candidate)) {
    throw new Error(
      `Registration order start (${String(startOrder)}) exceeded MAX_VALID_REGISTRATION_ORDER (${MAX_VALID_REGISTRATION_ORDER}).`,
    )
  }
  while (reservedOrders.has(candidate)) {
    if (candidate >= MAX_VALID_REGISTRATION_ORDER) {
      throw new Error(
        `Registration order allocation exceeded MAX_VALID_REGISTRATION_ORDER (${MAX_VALID_REGISTRATION_ORDER}).`,
      )
    }
    candidate += 1
  }
  return candidate
}

export function createHomeostaticLogisticsState(
  params: CreateHomeostaticLogisticsStateParams = {},
): HomeostaticLogisticsState {
  const rawExitH = params.thresholds?.exitThresholdH ?? DEFAULT_HOMEOSTATIC_LOGISTICS_THRESHOLDS.exitThresholdH
  const rawOneWay = params.thresholds?.oneWayEntryThreshold
    ?? Math.max(DEFAULT_HOMEOSTATIC_LOGISTICS_THRESHOLDS.oneWayEntryThreshold, rawExitH)

  const mergedThresholds: HomeostaticLogisticsThresholds = v.parse(
    HomeostaticLogisticsThresholdsSchema,
    {
      ...DEFAULT_HOMEOSTATIC_LOGISTICS_THRESHOLDS,
      ...params.thresholds,
      oneWayEntryThreshold: rawOneWay,
    },
  )

  const validatedCapabilityRequirements: CapabilityGroupRequirement[] = params.capabilityRequirements
    ? params.capabilityRequirements.map(req =>
        structuredClone(v.parse(CapabilityGroupRequirementSchema, req)),
      )
    : []

  const initialStep = params.initialStep ?? 0
  const channels = createNullProtoRecord<ResourceChannel>()
  if (params.channels) {
    const channelEntries: Array<[string, ResourceChannel]> = []
    if (Array.isArray(params.channels)) {
      const arr = params.channels as ReadonlyArray<ResourceChannel>
      assertValidExplicitOrders(arr, 'channels')
      for (const ch of arr)
        channelEntries.push([ch.channelId, ch])
    }
    else if (params.channels instanceof Map) {
      const map = params.channels as ReadonlyMap<string, ResourceChannel>
      assertValidExplicitOrders(map.values(), 'channels')
      for (const [id, ch] of map.entries())
        channelEntries.push([id, ch])
    }
    else {
      const rec = params.channels as Record<string, ResourceChannel>
      assertUnambiguousRecordRegistrationOrder(rec, 'channels')
      const sorted = entriesOwnRecord(rec).sort(
        (a, b) => (a[1].registrationOrder ?? 0) - (b[1].registrationOrder ?? 0),
      )
      for (const pair of sorted)
        channelEntries.push(pair)
    }
    const reserved = new Set<number>(
      channelEntries
        .map(([, c]) => c.registrationOrder)
        .filter((o): o is number => o !== undefined),
    )
    let nextChannelOrder = 0
    for (const [id, ch] of channelEntries) {
      const cloned = structuredClone(ch)
      if (cloned.estimate && cloned.lastMutatedAtStep === undefined)
        cloned.lastMutatedAtStep = Math.max(cloned.lastObservedAt, initialStep)
      if (cloned.registrationOrder === undefined) {
        const allocated = allocateNextFreeOrder(nextChannelOrder, reserved)
        cloned.registrationOrder = allocated
        reserved.add(allocated)
        nextChannelOrder = allocated + 1
      }
      else {
        nextChannelOrder = Math.max(nextChannelOrder, cloned.registrationOrder + 1)
      }
      setOwnRecordValue(channels, id, cloned)
    }
  }

  const fieldConversions = createNullProtoRecord<ResourceConversion>()
  if (params.fieldConversions) {
    const convEntries: Array<[string, ResourceConversion]> = []
    if (Array.isArray(params.fieldConversions)) {
      const arr = params.fieldConversions as ReadonlyArray<ResourceConversion>
      assertValidExplicitOrders(arr, 'fieldConversions')
      for (const conv of arr)
        convEntries.push([conv.conversionId, conv])
    }
    else if (params.fieldConversions instanceof Map) {
      const map = params.fieldConversions as ReadonlyMap<string, ResourceConversion>
      assertValidExplicitOrders(map.values(), 'fieldConversions')
      for (const [id, conv] of map.entries())
        convEntries.push([id, conv])
    }
    else {
      const rec = params.fieldConversions as Record<string, ResourceConversion>
      assertUnambiguousRecordRegistrationOrder(rec, 'fieldConversions')
      const sorted = entriesOwnRecord(rec).sort(
        (a, b) => (a[1].registrationOrder ?? 0) - (b[1].registrationOrder ?? 0),
      )
      for (const pair of sorted)
        convEntries.push(pair)
    }
    const reserved = new Set<number>(
      convEntries
        .map(([, c]) => c.registrationOrder)
        .filter((o): o is number => o !== undefined),
    )
    let nextFieldConvOrder = 0
    for (const [id, conv] of convEntries) {
      const normalized = normalizeResourceConversionBaseline(conv)
      if (normalized.registrationOrder === undefined) {
        const allocated = allocateNextFreeOrder(nextFieldConvOrder, reserved)
        normalized.registrationOrder = allocated
        reserved.add(allocated)
        nextFieldConvOrder = allocated + 1
      }
      else {
        nextFieldConvOrder = Math.max(nextFieldConvOrder, normalized.registrationOrder + 1)
      }
      setOwnRecordValue(fieldConversions, id, normalized)
    }
  }

  const anchors = createNullProtoRecord<VerifiedServiceAnchor>()
  if (params.anchors) {
    const anchorEntries: Array<[string, VerifiedServiceAnchor]> = []
    if (Array.isArray(params.anchors)) {
      const arr = params.anchors as ReadonlyArray<VerifiedServiceAnchor>
      assertValidExplicitOrders(arr, 'anchors')
      for (const anchor of arr)
        anchorEntries.push([anchor.anchorId, anchor])
    }
    else if (params.anchors instanceof Map) {
      const map = params.anchors as ReadonlyMap<string, VerifiedServiceAnchor>
      assertValidExplicitOrders(map.values(), 'anchors')
      for (const [id, anchor] of map.entries())
        anchorEntries.push([id, anchor])
    }
    else {
      const rec = params.anchors as Record<string, VerifiedServiceAnchor>
      assertUnambiguousRecordRegistrationOrder(rec, 'anchors')
      const sorted = entriesOwnRecord(rec).sort(
        (a, b) => (a[1].registrationOrder ?? 0) - (b[1].registrationOrder ?? 0),
      )
      for (const pair of sorted)
        anchorEntries.push(pair)
    }
    const reserved = new Set<number>(
      anchorEntries
        .map(([, a]) => a.registrationOrder)
        .filter((o): o is number => o !== undefined),
    )
    let nextAnchorOrder = 0
    for (const [id, anchor] of anchorEntries) {
      const order = anchor.registrationOrder !== undefined
        ? anchor.registrationOrder
        : allocateNextFreeOrder(nextAnchorOrder, reserved)
      reserved.add(order)
      nextAnchorOrder = Math.max(nextAnchorOrder, order + 1)
      assertValidExplicitOrders(anchor.conversions, `anchors[${id}].conversions`)
      const convReserved = new Set<number>(
        anchor.conversions
          .map(c => c.registrationOrder)
          .filter((o): o is number => o !== undefined),
      )
      let nextCatalogConvOrder = 0
      setOwnRecordValue(anchors, id, normalizeAnchorUseBaselines({
        ...structuredClone(anchor),
        registrationOrder: order,
        conversions: anchor.conversions.map((c) => {
          const normC = normalizeResourceConversionBaseline(c)
          if (normC.registrationOrder === undefined) {
            const allocated = allocateNextFreeOrder(nextCatalogConvOrder, convReserved)
            normC.registrationOrder = allocated
            convReserved.add(allocated)
            nextCatalogConvOrder = allocated + 1
          }
          else {
            nextCatalogConvOrder = Math.max(nextCatalogConvOrder, normC.registrationOrder + 1)
          }
          return normC
        }),
      }))
    }
  }

  const routeEdges = createNullProtoRecord<RouteEdgeEvidence>()
  if (params.routeEdges) {
    const edgeInputs: RouteEdgeEvidenceInput[] = []
    if (Array.isArray(params.routeEdges)) {
      const arr = params.routeEdges as ReadonlyArray<RouteEdgeEvidenceInput>
      assertValidExplicitOrders(arr, 'routeEdges')
      for (const edge of arr)
        edgeInputs.push(edge)
    }
    else if (params.routeEdges instanceof Map) {
      const map = params.routeEdges as ReadonlyMap<string, RouteEdgeEvidenceInput>
      assertValidExplicitOrders(map.values(), 'routeEdges')
      for (const edge of map.values())
        edgeInputs.push(edge)
    }
    else {
      const rec = params.routeEdges as Record<string, RouteEdgeEvidenceInput>
      assertUnambiguousRecordRegistrationOrder(rec, 'routeEdges')
      const sorted = entriesOwnRecord(rec).sort(
        (a, b) => (a[1].registrationOrder ?? 0) - (b[1].registrationOrder ?? 0),
      )
      for (const [, edge] of sorted)
        edgeInputs.push(edge)
    }
    const reserved = new Set<number>(
      edgeInputs
        .map(e => e.registrationOrder)
        .filter((o): o is number => o !== undefined),
    )
    let nextEdgeOrder = 0
    for (const edge of edgeInputs) {
      const normalized = normalizeRouteEdgeEvidence(edge, channels)
      const key = makeRouteEdgeKey(
        normalized.fromNode,
        normalized.actionSignature,
        normalized.toNode,
        normalized.contextKey,
        normalized.implicitContextKey,
      )
      const existingOrder = getOwnRecordValue(routeEdges, key)?.registrationOrder
      if (normalized.registrationOrder === undefined) {
        if (existingOrder !== undefined) {
          normalized.registrationOrder = existingOrder
        }
        else {
          const allocated = allocateNextFreeOrder(nextEdgeOrder, reserved)
          normalized.registrationOrder = allocated
          reserved.add(allocated)
          nextEdgeOrder = allocated + 1
        }
      }
      else {
        nextEdgeOrder = Math.max(nextEdgeOrder, normalized.registrationOrder + 1)
      }
      setOwnRecordValue(routeEdges, key, normalized)
    }
  }

  return {
    timelineEpoch: params.timelineEpoch ?? 0,
    mode: params.mode ?? 'normal',
    channels,
    fieldConversions,
    anchors,
    routeEdges,
    capabilityRequirements: validatedCapabilityRequirements,
    ...(params.activeBookmark ? { activeBookmark: structuredClone(params.activeBookmark) } : {}),
    ...(params.targetAnchorId ? { targetAnchorId: params.targetAnchorId } : {}),
    capabilityVersion: params.capabilityVersion ?? 'cap-v1',
    routeConditionVersion: params.routeConditionVersion ?? 'route-v1',
    frontierProgressVersion: params.frontierProgressVersion ?? 0,
    cycleHistory: createNullProtoRecord<LogisticsCycleRecord>(),
    checkpoints: createNullProtoRecord<LogisticsWorldlineSnapshot>(),
    thresholds: mergedThresholds,
    shadowMode: params.shadowMode ?? false,
    lastUpdatedAtStep: initialStep,
  }
}

export interface ResourceChannelObservationInput {
  channelId: string
  ownerKey?: string
  role?: ResourceRole
  unitKey?: string
  value?: number
  lower?: number
  upper?: number
  capacity?: number
  confidence?: number
  refreshScope?: LegacyResourceRefreshScope
  depletionEffect?: ResourceDepletionEffect
  safetyReserve?: number
  scale?: number
  evidenceRef?: string
}

/**
 * Updates numerically observed resource channels, applies per-channel time-consistent
 * confidence decay plus interval widening to hidden channels (isolated from global
 * `state.lastUpdatedAtStep` so unrelated anchor adjudications never skip decay),
 * and deducts live worldline loss/encounter/defeat events from hidden channel bounds.
 */
export function observeAndDecayResourceChannels(
  state: HomeostaticLogisticsState,
  params: {
    stepIndex: number
    observations: readonly ResourceChannelObservationInput[]
    events?: readonly StepResourceEventInput[]
  },
): HomeostaticLogisticsState {
  const { stepIndex, observations, events } = params
  const workingChannels = normalizeSingleUnorderedRecordEntry(
    cloneToNullProtoRecord(state.channels),
    'state.channels',
  )
  const orderState = computeRegistrationOrderCursor(valuesOwnRecord(workingChannels))

  const numericallyObservedIds = new Set<string>()

  for (const obs of observations) {
    const prev = getOwnRecordValue(workingChannels, obs.channelId)
    let assignedOrder: number
    if (prev?.registrationOrder !== undefined) {
      assignedOrder = prev.registrationOrder
    }
    else {
      assignedOrder = allocateNextFreeOrder(orderState.cursor, orderState.reserved)
      orderState.reserved.add(assignedOrder)
      orderState.cursor = assignedOrder + 1
    }
    const hasValidValue = obs.value !== undefined && Number.isFinite(obs.value)
    const hasValidBounds = obs.lower !== undefined
      && obs.upper !== undefined
      && Number.isFinite(obs.lower)
      && Number.isFinite(obs.upper)
    const hasNumericObservation = hasValidValue || hasValidBounds

    const nextCapacity = obs.capacity ?? prev?.estimate?.capacity
    const normalizedScope = obs.refreshScope !== undefined
      ? normalizeLegacyRefreshScope(obs.refreshScope)
      : (prev?.refreshScope ?? 'persistent')

    if (hasNumericObservation) {
      numericallyObservedIds.add(obs.channelId)
      const rawLower = hasValidValue ? obs.value! : obs.lower!
      const rawUpper = hasValidValue ? obs.value! : obs.upper!
      const low = Math.min(rawLower, rawUpper)
      const high = Math.max(rawLower, rawUpper)
      const clampedHigh = nextCapacity !== undefined ? Math.max(low, Math.min(high, nextCapacity)) : high

      setOwnRecordValue(workingChannels, obs.channelId, {
        channelId: obs.channelId,
        ownerKey: obs.ownerKey ?? prev?.ownerKey ?? 'default_owner',
        role: obs.role ?? prev?.role ?? 'survival',
        unitKey: obs.unitKey ?? prev?.unitKey ?? 'unit',
        estimate: {
          lower: low,
          upper: clampedHigh,
          ...(nextCapacity !== undefined ? { capacity: nextCapacity } : {}),
          confidence: clamp(obs.confidence ?? 1, state.thresholds.minConfidenceFloor, 1),
        },
        refreshScope: normalizedScope,
        depletionEffect: obs.depletionEffect ?? prev?.depletionEffect ?? 'unknown',
        ...((obs.safetyReserve ?? prev?.safetyReserve) !== undefined
          ? { safetyReserve: obs.safetyReserve ?? prev?.safetyReserve }
          : {}),
        ...((obs.scale ?? prev?.scale) !== undefined
          ? { scale: obs.scale ?? prev?.scale }
          : {}),
        evidenceRefs: mergeEvidenceRefs(prev?.evidenceRefs ?? [], obs.evidenceRef),
        lastObservedAt: stepIndex,
        lastMutatedAtStep: stepIndex,
        registrationOrder: assignedOrder,
      })
    }
    else {
      const preservedEstimate = prev?.estimate
        ? {
            ...prev.estimate,
            ...(nextCapacity !== undefined ? { capacity: nextCapacity } : {}),
          }
        : undefined
      const prevObsStep = prev?.lastObservedAt ?? 0
      const prevMutStep = prev?.lastMutatedAtStep ?? prevObsStep

      setOwnRecordValue(workingChannels, obs.channelId, {
        channelId: obs.channelId,
        ownerKey: obs.ownerKey ?? prev?.ownerKey ?? 'default_owner',
        role: obs.role ?? prev?.role ?? 'survival',
        unitKey: obs.unitKey ?? prev?.unitKey ?? 'unit',
        ...(preservedEstimate ? { estimate: preservedEstimate } : {}),
        refreshScope: normalizedScope,
        depletionEffect: obs.depletionEffect ?? prev?.depletionEffect ?? 'unknown',
        ...((obs.safetyReserve ?? prev?.safetyReserve) !== undefined
          ? { safetyReserve: obs.safetyReserve ?? prev?.safetyReserve }
          : {}),
        ...((obs.scale ?? prev?.scale) !== undefined
          ? { scale: obs.scale ?? prev?.scale }
          : {}),
        evidenceRefs: mergeEvidenceRefs(prev?.evidenceRefs ?? [], obs.evidenceRef),
        lastObservedAt: prevObsStep,
        ...(preservedEstimate ? { lastMutatedAtStep: prevMutStep } : {}),
        registrationOrder: assignedOrder,
      })
    }
  }

  const floor = state.thresholds.minConfidenceFloor
  const decayBase = 1 - state.thresholds.confidenceDecayPerStep

  for (const [channelId, ch] of entriesOwnRecord(workingChannels)) {
    if (numericallyObservedIds.has(channelId) || !ch.estimate)
      continue

    const referenceStep = Math.max(ch.lastObservedAt, ch.lastMutatedAtStep ?? ch.lastObservedAt)
    const elapsedSteps = Math.max(0, stepIndex - referenceStep)
    if (elapsedSteps <= 0)
      continue

    const est = ch.estimate
    const rawConfidence = floor + Math.max(0, est.confidence - floor) * (decayBase ** elapsedSteps)
    const decayedConfidence = Math.min(0.999999, clamp(rawConfidence, floor, 1))

    const referenceSpan = est.capacity ?? Math.max(1, est.upper)
    const widenDelta = state.thresholds.intervalWideningPerStep * referenceSpan * elapsedSteps
    const widenedLower = Math.max(0, est.lower - widenDelta)
    const widenedUpper = est.capacity !== undefined
      ? Math.min(est.capacity, est.upper + widenDelta)
      : est.upper + widenDelta

    setOwnRecordValue(workingChannels, channelId, {
      ...ch,
      lastMutatedAtStep: stepIndex,
      estimate: {
        ...(est.capacity !== undefined ? { capacity: est.capacity } : {}),
        lower: Math.min(widenedLower, widenedUpper),
        upper: Math.max(widenedLower, widenedUpper),
        confidence: decayedConfidence,
      },
    })
  }

  if (events && events.length > 0) {
    for (const ev of events) {
      const targetIds = ev.channelId
        ? [ev.channelId]
        : getOrderedChannels(workingChannels)
            .filter(c => isTerminalSurvivalChannel(c))
            .map(c => c.channelId)

      for (const targetId of targetIds) {
        if (numericallyObservedIds.has(targetId))
          continue
        const ch = getOwnRecordValue(workingChannels, targetId)
        if (!ch?.estimate)
          continue

        const est = ch.estimate
        const span = est.capacity ?? Math.max(1, est.upper)
        let nextLower = est.lower
        let nextUpper = est.upper
        let penalty = 0.1

        if (ev.kind === 'known_loss') {
          const maxLoss = Math.max(0, ev.maxAmount ?? ev.amount ?? ev.minAmount ?? 0)
          const minLoss = Math.max(0, Math.min(maxLoss, ev.minAmount ?? ev.amount ?? maxLoss))
          nextLower = Math.max(0, est.lower - maxLoss)
          nextUpper = Math.max(nextLower, est.upper - minLoss)
          penalty = clamp(ev.confidencePenalty ?? 0.1, 0, 0.95)
        }
        else if (ev.kind === 'known_gain') {
          const minGain = Math.max(0, ev.minAmount ?? ev.amount ?? 0)
          const maxGain = Math.max(minGain, ev.maxAmount ?? ev.amount ?? minGain)
          nextLower = est.capacity !== undefined
            ? Math.min(est.capacity, est.lower + minGain)
            : est.lower + minGain
          nextUpper = est.capacity !== undefined
            ? Math.min(est.capacity, est.upper + maxGain)
            : est.upper + maxGain
          penalty = clamp(ev.confidencePenalty ?? 0.05, 0, 0.95)
        }
        else if (ev.kind === 'encounter') {
          const maxLoss = Math.max(0, ev.maxAmount ?? ev.amount ?? 0.25 * span)
          const minLoss = Math.max(0, Math.min(maxLoss, ev.minAmount ?? ev.amount ?? 0))
          nextLower = Math.max(0, est.lower - maxLoss)
          nextUpper = Math.max(nextLower, est.upper - minLoss)
          penalty = clamp(ev.confidencePenalty ?? 0.2, 0, 0.95)
        }
        else if (ev.kind === 'defeat') {
          nextLower = 0
          nextUpper = ev.maxAmount !== undefined
            ? Math.max(0, est.upper - ev.maxAmount)
            : est.upper
          penalty = clamp(ev.confidencePenalty ?? 0.5, 0, 0.95)
        }

        const penalizedConfidence = Math.min(
          0.999999,
          clamp(floor + Math.max(0, est.confidence - floor) * (1 - penalty), floor, 1),
        )

        setOwnRecordValue(workingChannels, targetId, {
          ...ch,
          lastMutatedAtStep: stepIndex,
          evidenceRefs: mergeEvidenceRefs(ch.evidenceRefs, ev.evidenceRef),
          estimate: {
            ...(est.capacity !== undefined ? { capacity: est.capacity } : {}),
            lower: Math.min(nextLower, nextUpper),
            upper: Math.max(nextLower, nextUpper),
            confidence: penalizedConfidence,
          },
        })
      }
    }
  }

  return {
    ...state,
    channels: workingChannels,
    lastUpdatedAtStep: Math.max(state.lastUpdatedAtStep, stepIndex),
  }
}

export interface RecordRouteEdgeTraversalParams {
  fromNode: string
  toNode: string
  actionSignature: string
  contextKey?: string
  implicitContextKey?: boolean
  unexploredDestination?: boolean
  durationCost: number
  resourceLosses: readonly ResourceAmount[]
  outcome?: RouteTraversalOutcome
  reverseReachability?: ReverseReachabilityStatus
  prerequisites?: readonly SemanticPredicate[]
  evidenceRef?: string
}

function serializePredicatesKey(preds: readonly SemanticPredicate[]): string {
  return preds.length === 0 ? '' : JSON.stringify(preds)
}

function canonicalizeRouteEdgesRecord(
  sourceRoutes: Record<string, RouteEdgeEvidence>,
  channels: Record<string, ResourceChannel>,
): Record<string, RouteEdgeEvidence> {
  const rawNextRoutes = createNullProtoRecord<RouteEdgeEvidence>()
  for (const [, e] of entriesOwnRecord(sourceRoutes)) {
    const norm = normalizeRouteEdgeEvidence(e, channels)
    const canonicalKey = makeRouteEdgeKey(
      norm.fromNode,
      norm.actionSignature,
      norm.toNode,
      norm.contextKey,
      norm.implicitContextKey,
    )
    setOwnRecordValue(rawNextRoutes, canonicalKey, norm)
  }
  return normalizeSingleUnorderedRecordEntry(rawNextRoutes, 'state.routeEdges')
}

export function recordRouteEdgeTraversal(
  state: HomeostaticLogisticsState,
  params: RecordRouteEdgeTraversalParams,
): HomeostaticLogisticsState {
  // `I2-NEW-01`: Refuse to register an unresolved synthetic `unexploredDestination: true`
  // placeholder (`toNode = JSON.stringify([fromNode, actionSignature])`) into `state.routeEdges`
  // as a verified arrived topology edge; callers must resolve the actual destination node
  // (`unexploredDestination !== true`) before recording real topology transitions.
  if (params.unexploredDestination === true) {
    return {
      ...state,
      routeEdges: canonicalizeRouteEdgesRecord(state.routeEdges, state.channels),
    }
  }
  const explicitContextKey = getExplicitContextKey(params)
  const isImplicitContext = explicitContextKey === undefined
  const wireContextKey = explicitContextKey ?? 'default'
  const edgeKey = makeRouteEdgeKey(
    params.fromNode,
    params.actionSignature,
    params.toNode,
    explicitContextKey,
    isImplicitContext,
  )
  const nextRoutes = canonicalizeRouteEdgesRecord(state.routeEdges, state.channels)
  const prev = getOwnRecordValue(nextRoutes, edgeKey)
  let assignedEdgeOrder: number
  if (prev?.registrationOrder !== undefined) {
    if (!isValidRegistrationOrder(prev.registrationOrder)) {
      throw new Error(
        `Existing routeEdge carries unsafe registrationOrder (${String(prev.registrationOrder)}); must be <= ${MAX_VALID_REGISTRATION_ORDER}.`,
      )
    }
    assignedEdgeOrder = prev.registrationOrder
  }
  else {
    assignedEdgeOrder = getNextRegistrationOrder(valuesOwnRecord(nextRoutes))
  }

  const sanitizedInputLosses: ResourceAmount[] = params.resourceLosses
    .filter(item => item.amount >= 0)
    .map(item => ({ channelId: item.channelId, amount: item.amount }))

  const inferredOutcome: RouteTraversalOutcome = params.outcome
    ?? (sanitizedInputLosses.some(item => item.amount > 0) ? 'encounter' : 'clean')

  const isSuccessfulArrival = inferredOutcome !== 'defeat'
  const recordedLosses = inferredOutcome === 'defeat'
    ? ensureDefeatSampleHasSurvivalPenalty(sanitizedInputLosses, state.channels)
    : sanitizedInputLosses

  const nextPrereqs = params.prerequisites
    ? params.prerequisites.map(p => structuredClone(p))
    : (prev?.prerequisites ? structuredClone(prev.prerequisites) : [])
  const thisPrereqKey = serializePredicatesKey(nextPrereqs)

  let verifiedReverseExists = false
  for (const [otherKey, otherEdge] of entriesOwnRecord(nextRoutes)) {
    const sameConditionContext = getExplicitContextKey(otherEdge) === explicitContextKey
      && serializePredicatesKey(otherEdge.prerequisites) === thisPrereqKey
    if (
      otherEdge.fromNode === params.toNode
      && otherEdge.toNode === params.fromNode
      && sameConditionContext
      && otherEdge.successfulArrivalCount >= 1
    ) {
      verifiedReverseExists = true
      if (isSuccessfulArrival && otherEdge.reverseReachability === 'unknown') {
        setOwnRecordValue(nextRoutes, otherKey, {
          ...otherEdge,
          reverseReachability: 'verified',
        })
      }
    }
  }

  const inferredReverse: ReverseReachabilityStatus = params.reverseReachability
    ?? (prev?.reverseReachability === 'blocked'
      ? 'blocked'
      : ((isSuccessfulArrival && verifiedReverseExists) || prev?.reverseReachability === 'verified'
          ? 'verified'
          : 'unknown'))

  const prevMeasuredFlags = prev
    ? (prev.lossMeasuredFlags ?? Array.from({ length: prev.resourceLossSamples.length }, () => true))
    : []

  const durationSamples = [
    ...(prev?.durationSamples ?? []),
    Math.max(0, params.durationCost),
  ].slice(-MAX_ROUTE_EDGE_SAMPLES)

  const resourceLossSamples = [
    ...(prev?.resourceLossSamples.map(s => canonicalizeLossSample(s)) ?? []),
    canonicalizeLossSample(recordedLosses),
  ].slice(-MAX_ROUTE_EDGE_SAMPLES)

  const lossMeasuredFlags = [
    ...prevMeasuredFlags,
    true,
  ].slice(-MAX_ROUTE_EDGE_SAMPLES)

  const outcomeSamples = [
    ...(prev?.outcomeSamples ?? []),
    inferredOutcome,
  ].slice(-MAX_ROUTE_EDGE_SAMPLES)

  setOwnRecordValue(nextRoutes, edgeKey, {
    fromNode: params.fromNode,
    toNode: params.toNode,
    actionSignature: params.actionSignature,
    contextKey: wireContextKey,
    ...(isImplicitContext ? { implicitContextKey: true } : {}),
    traversalCount: (prev?.traversalCount ?? 0) + 1,
    successfulArrivalCount: (prev?.successfulArrivalCount ?? 0) + (isSuccessfulArrival ? 1 : 0),
    durationSamples,
    resourceLossSamples,
    ...(lossMeasuredFlags.some(flag => !flag) ? { lossMeasuredFlags } : {}),
    outcomeSamples,
    reverseReachability: inferredReverse,
    prerequisites: nextPrereqs,
    evidenceRefs: mergeEvidenceRefs(prev?.evidenceRefs ?? [], params.evidenceRef),
    registrationOrder: assignedEdgeOrder,
  })

  return {
    ...state,
    routeEdges: nextRoutes,
  }
}

export function markReverseReachabilityBlocked(
  state: HomeostaticLogisticsState,
  params: {
    fromNode: string
    toNode: string
    contextKey?: string
    implicitContextKey?: boolean
    unexploredDestination?: boolean
  },
): HomeostaticLogisticsState {
  if (params.unexploredDestination === true) {
    return {
      ...state,
      routeEdges: canonicalizeRouteEdgesRecord(state.routeEdges, state.channels),
    }
  }
  const canonicalRoutes = canonicalizeRouteEdgesRecord(state.routeEdges, state.channels)
  const nextRoutes = createNullProtoRecord<RouteEdgeEvidence>()
  const hasScopedContextFilter = params.contextKey !== undefined || params.implicitContextKey === true
  const targetExplicitCtx = getExplicitContextKey(params)
  for (const [key, edge] of entriesOwnRecord(canonicalRoutes)) {
    if (
      edge.fromNode === params.fromNode
      && edge.toNode === params.toNode
      && (!hasScopedContextFilter || getExplicitContextKey(edge) === targetExplicitCtx)
    ) {
      setOwnRecordValue(nextRoutes, key, {
        ...edge,
        reverseReachability: 'blocked',
      })
    }
    else {
      setOwnRecordValue(nextRoutes, key, edge)
    }
  }
  return {
    ...state,
    routeEdges: nextRoutes,
  }
}

export interface StateGraphOrderedTransitionInput {
  fromSceneKey: string
  actionSignature: string
  toSceneKey: string
  count: number
  lastStep: number
  registrationOrder?: number
}

export interface StateGraphTopologySyncOptions {
  orderedNodeKeys?: readonly string[]
  orderedTransitions?: ReadonlyArray<StateGraphOrderedTransitionInput>
  transitionOrderMap?: ReadonlyMap<string, number>
}

export function syncDirectedTopologyFromStateGraph(
  state: HomeostaticLogisticsState,
  graph: UnifiedStateGraph,
  contextKey?: string,
  options?: StateGraphTopologySyncOptions,
): HomeostaticLogisticsState {
  const isImplicitContext = contextKey === undefined
  const wireContextKey = contextKey ?? 'default'
  const nextRoutes = canonicalizeRouteEdgesRecord(state.routeEdges, state.channels)
  const orderState = computeRegistrationOrderCursor(valuesOwnRecord(nextRoutes))

  const nodeRankMap = new Map<string, number>()
  if (options?.orderedNodeKeys) {
    options.orderedNodeKeys.forEach((nKey, idx) => {
      if (!nodeRankMap.has(nKey))
        nodeRankMap.set(nKey, idx)
    })
  }

  interface CandidateGraphSyncTransition {
    fromSceneKey: string
    actionSig: string
    toSceneKey: string
    count: number
    lastStep: number
    firstSeenStep: number
    nodeRank?: number
    explicitOrder?: number
  }

  const collected: CandidateGraphSyncTransition[] = []
  if (options?.orderedTransitions) {
    assertValidExplicitOrders(options.orderedTransitions, 'syncDirectedTopologyFromStateGraph.orderedTransitions')
    options.orderedTransitions.forEach((tr, seqIdx) => {
      if (tr.count <= 0 || tr.toSceneKey === tr.fromSceneKey)
        return
      const node = getOwnRecordValue(graph.nodes, tr.fromSceneKey)
      collected.push({
        fromSceneKey: tr.fromSceneKey,
        actionSig: tr.actionSignature,
        toSceneKey: tr.toSceneKey,
        count: tr.count,
        lastStep: tr.lastStep,
        firstSeenStep: node?.firstSeenStep ?? 0,
        nodeRank: seqIdx,
        explicitOrder: tr.registrationOrder,
      })
    })
  }
  else {
    const seenExplicitOrders = new Set<number>()
    for (const node of valuesOwnRecord(graph.nodes)) {
      const nodeRank = options?.orderedNodeKeys ? nodeRankMap.get(node.sceneKey) : undefined
      if (options?.orderedNodeKeys && nodeRank === undefined) {
        throw new Error(
          `syncDirectedTopologyFromStateGraph: node ${JSON.stringify(node.sceneKey)} is missing from options.orderedNodeKeys.`,
        )
      }
      for (const [actionSig, destMap] of entriesOwnRecord(node.transitions)) {
        for (const edge of valuesOwnRecord(destMap)) {
          if (edge.count <= 0 || edge.toSceneKey === node.sceneKey)
            continue
          const tripletKey = makeStepTripletKey(node.sceneKey, actionSig, edge.toSceneKey)
          const rawExplicit = options?.transitionOrderMap?.get(tripletKey)
            ?? (edge as { registrationOrder?: number }).registrationOrder
          if (rawExplicit !== undefined) {
            if (!isValidRegistrationOrder(rawExplicit) || seenExplicitOrders.has(rawExplicit)) {
              throw new Error(
                `syncDirectedTopologyFromStateGraph: invalid or duplicate explicit transition order (${String(rawExplicit)}) on ${tripletKey}.`,
              )
            }
            seenExplicitOrders.add(rawExplicit)
          }
          collected.push({
            fromSceneKey: node.sceneKey,
            actionSig,
            toSceneKey: edge.toSceneKey,
            count: edge.count,
            lastStep: edge.lastStep,
            firstSeenStep: node.firstSeenStep,
            nodeRank,
            explicitOrder: rawExplicit,
          })
        }
      }
    }
  }

  const directedPairs = new Set<string>()
  for (const tr of collected)
    directedPairs.add(JSON.stringify([tr.fromSceneKey, tr.toSceneKey]))

  const findMatchingExistingRouteKeysForSync = (
    routes: Record<string, RouteEdgeEvidence>,
    fromNode: string,
    actionSig: string,
    toNode: string,
  ): string[] => {
    const exactKey = makeRouteEdgeKey(fromNode, actionSig, toNode, contextKey, isImplicitContext)
    return hasOwnRecordKey(routes, exactKey) ? [exactKey] : []
  }

  const existingTransitions: Array<{ tr: CandidateGraphSyncTransition, keys: string[] }> = []
  const newTransitions: CandidateGraphSyncTransition[] = []
  for (const tr of collected) {
    const matchedKeys = findMatchingExistingRouteKeysForSync(
      nextRoutes,
      tr.fromSceneKey,
      tr.actionSig,
      tr.toSceneKey,
    )
    if (matchedKeys.length > 0)
      existingTransitions.push({ tr, keys: matchedKeys })
    else
      newTransitions.push(tr)
  }

  for (const tr of newTransitions) {
    if (tr.explicitOrder !== undefined && orderState.reserved.has(tr.explicitOrder)) {
      throw new Error(
        `syncDirectedTopologyFromStateGraph: explicit registrationOrder (${String(tr.explicitOrder)}) collides with an already-registered routeEdge order.`,
      )
    }
  }

  if (!options?.orderedTransitions) {
    const explicitNewCount = newTransitions.filter(t => t.explicitOrder !== undefined).length
    if (explicitNewCount > 0 && explicitNewCount < newTransitions.length) {
      throw new Error(
        'Ambiguous mixed explicit and implicit registrationOrder in plain-Record syncDirectedTopologyFromStateGraph: provide explicit registrationOrder for all new transitions or use orderedTransitions.',
      )
    }

    if (newTransitions.length >= 2) {
      if (explicitNewCount === newTransitions.length) {
        newTransitions.sort((a, b) => a.explicitOrder! - b.explicitOrder!)
      }
      else {
        const allHaveNodeRank = newTransitions.every(t => t.nodeRank !== undefined)
        newTransitions.sort((a, b) => {
          if (a.lastStep !== b.lastStep)
            return a.lastStep - b.lastStep
          if (a.firstSeenStep !== b.firstSeenStep)
            return a.firstSeenStep - b.firstSeenStep
          if (allHaveNodeRank && a.nodeRank! !== b.nodeRank!)
            return a.nodeRank! - b.nodeRank!
          return 0
        })

        for (let i = 1; i < newTransitions.length; i += 1) {
          const prevTr = newTransitions[i - 1]!
          const currTr = newTransitions[i]!
          const sameNodeRank = !allHaveNodeRank || prevTr.nodeRank === currTr.nodeRank
          if (
            prevTr.lastStep === currTr.lastStep
            && prevTr.firstSeenStep === currTr.firstSeenStep
            && sameNodeRank
          ) {
            throw new Error(
              `Ambiguous plain-Record transition tie in syncDirectedTopologyFromStateGraph at lastStep=${String(currTr.lastStep)}: provide distinct lastStep, orderedTransitions, transitionOrderMap, or explicit registrationOrder to prevent integer-key enumeration reordering.`,
            )
          }
        }
      }
    }
  }

  for (const tr of newTransitions) {
    if (tr.explicitOrder !== undefined)
      orderState.reserved.add(tr.explicitOrder)
  }

  for (const { tr, keys } of existingTransitions) {
    const hasReverse = directedPairs.has(JSON.stringify([tr.toSceneKey, tr.fromSceneKey]))
    for (const key of keys) {
      const prev = getOwnRecordValue(nextRoutes, key)
      if (!prev)
        continue
      setOwnRecordValue(nextRoutes, key, {
        ...prev,
        traversalCount: Math.max(prev.traversalCount, tr.count),
        successfulArrivalCount: Math.max(prev.successfulArrivalCount, tr.count),
        reverseReachability: prev.reverseReachability === 'blocked'
          ? 'blocked'
          : (hasReverse && prev.prerequisites.length === 0 ? 'verified' : prev.reverseReachability),
      })
    }
  }

  for (const tr of newTransitions) {
    const key = makeRouteEdgeKey(tr.fromSceneKey, tr.actionSig, tr.toSceneKey, contextKey, isImplicitContext)
    const hasReverse = directedPairs.has(JSON.stringify([tr.toSceneKey, tr.fromSceneKey]))
    let assignedOrder: number
    if (tr.explicitOrder !== undefined) {
      assignedOrder = tr.explicitOrder
    }
    else {
      assignedOrder = allocateNextFreeOrder(orderState.cursor, orderState.reserved)
      orderState.reserved.add(assignedOrder)
    }
    orderState.cursor = Math.max(orderState.cursor, assignedOrder + 1)
    setOwnRecordValue(nextRoutes, key, {
      fromNode: tr.fromSceneKey,
      toNode: tr.toSceneKey,
      actionSignature: tr.actionSig,
      contextKey: wireContextKey,
      ...(isImplicitContext ? { implicitContextKey: true } : {}),
      traversalCount: tr.count,
      successfulArrivalCount: tr.count,
      durationSamples: [],
      resourceLossSamples: [],
      outcomeSamples: [],
      reverseReachability: hasReverse ? 'verified' : 'unknown',
      prerequisites: [],
      evidenceRefs: [],
      registrationOrder: assignedOrder,
    })
  }

  return {
    ...state,
    routeEdges: nextRoutes,
  }
}

export interface VisualPlaceOrderedTransitionInput {
  fromPlaceId: string
  actionKey: string
  toPlaceId: string
  count: number
  lastStep: number
  registrationOrder?: number
}

export interface VisualPlaceTopologySyncOptions {
  orderedTransitions?: ReadonlyArray<VisualPlaceOrderedTransitionInput>
  transitionOrderMap?: ReadonlyMap<string, number>
}

export function syncDirectedTopologyFromVisualPlaceMemory(
  state: HomeostaticLogisticsState,
  memory: GenericVisualPlaceMemory,
  contextKey?: string,
  options?: VisualPlaceTopologySyncOptions,
): HomeostaticLogisticsState {
  const isImplicitContext = contextKey === undefined
  const wireContextKey = contextKey ?? 'default'
  const nextRoutes = canonicalizeRouteEdgesRecord(state.routeEdges, state.channels)
  const orderState = computeRegistrationOrderCursor(valuesOwnRecord(nextRoutes))

  interface CandidateVisualSyncTransition {
    fromPlaceId: string
    actionKey: string
    toPlaceId: string
    count: number
    lastStep: number
    anchorIdx: number
    explicitOrder?: number
  }

  const collected: CandidateVisualSyncTransition[] = []
  if (options?.orderedTransitions) {
    assertValidExplicitOrders(options.orderedTransitions, 'syncDirectedTopologyFromVisualPlaceMemory.orderedTransitions')
    options.orderedTransitions.forEach((tr, seqIdx) => {
      if (tr.count <= 0 || tr.toPlaceId === tr.fromPlaceId)
        return
      collected.push({
        fromPlaceId: tr.fromPlaceId,
        actionKey: tr.actionKey,
        toPlaceId: tr.toPlaceId,
        count: tr.count,
        lastStep: tr.lastStep,
        anchorIdx: seqIdx,
        explicitOrder: tr.registrationOrder,
      })
    })
  }
  else {
    const seenExplicitOrders = new Set<number>()
    memory.anchors.forEach((anchor, anchorIdx) => {
      for (const [actionKey, destMap] of entriesOwnRecord(anchor.transitions)) {
        for (const edge of valuesOwnRecord(destMap)) {
          if (edge.count <= 0 || edge.toPlaceId === anchor.placeId)
            continue
          const tripletKey = makeStepTripletKey(anchor.placeId, actionKey, edge.toPlaceId)
          const rawExplicit = options?.transitionOrderMap?.get(tripletKey)
            ?? (edge as { registrationOrder?: number }).registrationOrder
          if (rawExplicit !== undefined) {
            if (!isValidRegistrationOrder(rawExplicit) || seenExplicitOrders.has(rawExplicit)) {
              throw new Error(
                `syncDirectedTopologyFromVisualPlaceMemory: invalid or duplicate explicit transition order (${String(rawExplicit)}) on ${tripletKey}.`,
              )
            }
            seenExplicitOrders.add(rawExplicit)
          }
          collected.push({
            fromPlaceId: anchor.placeId,
            actionKey,
            toPlaceId: edge.toPlaceId,
            count: edge.count,
            lastStep: edge.lastStep,
            anchorIdx,
            explicitOrder: rawExplicit,
          })
        }
      }
    })
  }

  const directedPairs = new Set<string>()
  for (const tr of collected)
    directedPairs.add(JSON.stringify([tr.fromPlaceId, tr.toPlaceId]))

  const findMatchingExistingVisualKeysForSync = (
    routes: Record<string, RouteEdgeEvidence>,
    fromNode: string,
    actionSig: string,
    toNode: string,
  ): string[] => {
    const exactKey = makeRouteEdgeKey(fromNode, actionSig, toNode, contextKey, isImplicitContext)
    return hasOwnRecordKey(routes, exactKey) ? [exactKey] : []
  }

  const existingTransitions: Array<{ tr: CandidateVisualSyncTransition, keys: string[] }> = []
  const newTransitions: CandidateVisualSyncTransition[] = []
  for (const tr of collected) {
    const matchedKeys = findMatchingExistingVisualKeysForSync(
      nextRoutes,
      tr.fromPlaceId,
      tr.actionKey,
      tr.toPlaceId,
    )
    if (matchedKeys.length > 0)
      existingTransitions.push({ tr, keys: matchedKeys })
    else
      newTransitions.push(tr)
  }

  for (const tr of newTransitions) {
    if (tr.explicitOrder !== undefined && orderState.reserved.has(tr.explicitOrder)) {
      throw new Error(
        `syncDirectedTopologyFromVisualPlaceMemory: explicit registrationOrder (${String(tr.explicitOrder)}) collides with an already-registered routeEdge order.`,
      )
    }
  }

  if (!options?.orderedTransitions) {
    const explicitNewCount = newTransitions.filter(t => t.explicitOrder !== undefined).length
    if (explicitNewCount > 0 && explicitNewCount < newTransitions.length) {
      throw new Error(
        'Ambiguous mixed explicit and implicit registrationOrder in plain-Record syncDirectedTopologyFromVisualPlaceMemory: provide explicit registrationOrder for all new transitions or use orderedTransitions.',
      )
    }

    if (newTransitions.length >= 2) {
      if (explicitNewCount === newTransitions.length) {
        newTransitions.sort((a, b) => a.explicitOrder! - b.explicitOrder!)
      }
      else {
        newTransitions.sort((a, b) => {
          if (a.lastStep !== b.lastStep)
            return a.lastStep - b.lastStep
          if (a.anchorIdx !== b.anchorIdx)
            return a.anchorIdx - b.anchorIdx
          return 0
        })

        for (let i = 1; i < newTransitions.length; i += 1) {
          const prevTr = newTransitions[i - 1]!
          const currTr = newTransitions[i]!
          if (
            prevTr.lastStep === currTr.lastStep
            && prevTr.anchorIdx === currTr.anchorIdx
          ) {
            throw new Error(
              `Ambiguous plain-Record transition tie in syncDirectedTopologyFromVisualPlaceMemory on anchor index ${String(currTr.anchorIdx)} at lastStep=${String(currTr.lastStep)}: provide distinct lastStep, orderedTransitions, transitionOrderMap, or explicit registrationOrder to prevent integer-key enumeration reordering.`,
            )
          }
        }
      }
    }
  }

  for (const tr of newTransitions) {
    if (tr.explicitOrder !== undefined)
      orderState.reserved.add(tr.explicitOrder)
  }

  for (const { tr, keys } of existingTransitions) {
    const hasReverse = directedPairs.has(JSON.stringify([tr.toPlaceId, tr.fromPlaceId]))
    for (const key of keys) {
      const prev = getOwnRecordValue(nextRoutes, key)
      if (!prev)
        continue
      setOwnRecordValue(nextRoutes, key, {
        ...prev,
        traversalCount: Math.max(prev.traversalCount, tr.count),
        successfulArrivalCount: Math.max(prev.successfulArrivalCount, tr.count),
        reverseReachability: prev.reverseReachability === 'blocked'
          ? 'blocked'
          : (hasReverse && prev.prerequisites.length === 0 ? 'verified' : prev.reverseReachability),
      })
    }
  }

  for (const tr of newTransitions) {
    const key = makeRouteEdgeKey(tr.fromPlaceId, tr.actionKey, tr.toPlaceId, contextKey, isImplicitContext)
    const hasReverse = directedPairs.has(JSON.stringify([tr.toPlaceId, tr.fromPlaceId]))
    let assignedOrder: number
    if (tr.explicitOrder !== undefined) {
      assignedOrder = tr.explicitOrder
    }
    else {
      assignedOrder = allocateNextFreeOrder(orderState.cursor, orderState.reserved)
      orderState.reserved.add(assignedOrder)
    }
    orderState.cursor = Math.max(orderState.cursor, assignedOrder + 1)
    setOwnRecordValue(nextRoutes, key, {
      fromNode: tr.fromPlaceId,
      toNode: tr.toPlaceId,
      actionSignature: tr.actionKey,
      contextKey: wireContextKey,
      ...(isImplicitContext ? { implicitContextKey: true } : {}),
      traversalCount: tr.count,
      successfulArrivalCount: tr.count,
      durationSamples: [],
      resourceLossSamples: [],
      outcomeSamples: [],
      reverseReachability: hasReverse ? 'verified' : 'unknown',
      prerequisites: [],
      evidenceRefs: [],
      registrationOrder: assignedOrder,
    })
  }

  return {
    ...state,
    routeEdges: nextRoutes,
  }
}

export function getAnchorNodeId(anchor: VerifiedServiceAnchor): string | undefined {
  return anchor.scope.sceneKey ?? anchor.scope.placeFingerprint ?? anchor.scope.phaseKey
}

function aggregateResourceAmounts(items: readonly ResourceAmount[]): Map<string, number> {
  const totals = new Map<string, number>()
  for (const item of items) {
    if (item.amount <= 0)
      continue
    totals.set(item.channelId, (totals.get(item.channelId) ?? 0) + item.amount)
  }
  return totals
}

function arePredicatesVerified(
  predicates: readonly SemanticPredicate[],
  predicateCtx?: SemanticPredicateContext,
): boolean {
  if (predicates.length === 0)
    return true
  if (!predicateCtx)
    return false
  return predicates.every(pred => evaluateSemanticPredicate(pred, predicateCtx).satisfied)
}

function hasRemainingConversionUses(conversion: ResourceConversion): boolean {
  if (conversion.repeatability === 'repeatable')
    return true
  if (conversion.repeatability === 'unknown')
    return false
  if (conversion.maxUses === undefined)
    return false
  return (conversion.usedCount ?? 0) < conversion.maxUses
}

export function isConversionAffordable(
  conversion: ResourceConversion,
  channels: Record<string, ResourceChannel>,
  predicateCtx?: SemanticPredicateContext,
): boolean {
  if (!hasRemainingConversionUses(conversion))
    return false
  if (!arePredicatesVerified(conversion.requires, predicateCtx))
    return false

  const aggregatedCosts = aggregateResourceAmounts(conversion.consumes)
  for (const [channelId, requiredAmount] of aggregatedCosts.entries()) {
    const lower = getOwnRecordValue(channels, channelId)?.estimate?.lower ?? 0
    if (lower < requiredAmount)
      return false
  }

  return true
}

function getChannelSafetyReserve(
  channel: ResourceChannel,
  thresholds: HomeostaticLogisticsThresholds,
): number {
  if (channel.safetyReserve !== undefined)
    return channel.safetyReserve
  if (isTerminalSurvivalChannel(channel) && channel.estimate?.capacity !== undefined)
    return thresholds.defaultSurvivalReserveRatio * channel.estimate.capacity
  return 0
}

function getChannelScale(channel: ResourceChannel): number {
  if (channel.scale !== undefined && channel.scale > 0)
    return channel.scale
  if (channel.estimate?.capacity !== undefined && channel.estimate.capacity > 0)
    return channel.estimate.capacity
  return Math.max(1, channel.estimate?.upper ?? 1)
}

function simulateConversionBalancesSafely(
  conversion: ResourceConversion,
  initialBalances: ReadonlyMap<string, number>,
  channels: Record<string, ResourceChannel>,
  thresholds: HomeostaticLogisticsThresholds,
): Map<string, number> | undefined {
  const postBalances = new Map(initialBalances)
  const costs = aggregateResourceAmounts(conversion.consumes)
  for (const [chId, cost] of costs.entries()) {
    const preBal = postBalances.get(chId) ?? 0
    const ch = getOwnRecordValue(channels, chId)
    if (ch && (ch.role === 'survival' || ch.depletionEffect === 'terminal_risk') && preBal - cost <= 0)
      return undefined
    const nextBal = preBal - cost
    if (nextBal < 0)
      return undefined
    postBalances.set(chId, nextBal)
  }

  const gains = aggregateResourceAmounts(conversion.produces)
  for (const [chId, gain] of gains.entries()) {
    const curr = postBalances.get(chId) ?? 0
    const cap = getOwnRecordValue(channels, chId)?.estimate?.capacity
    const after = cap !== undefined ? Math.min(cap, curr + gain) : curr + gain
    postBalances.set(chId, after)
  }

  for (const ch of getOrderedChannels(channels)) {
    if (!ch.estimate)
      continue
    if (ch.role === 'survival' || ch.depletionEffect === 'terminal_risk') {
      const preBal = initialBalances.get(ch.channelId) ?? 0
      const postBal = postBalances.get(ch.channelId) ?? 0
      if (postBal < preBal) {
        const reserve = getChannelSafetyReserve(ch, thresholds)
        if (postBal <= 0 || postBal <= reserve)
          return undefined
      }
    }
  }

  return postBalances
}

function collectIndividuallyProtectedSurvivalIds(
  referenceBalances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
): {
  unconfirmedGroupSurvivalMemberIds: Set<string>
  mandatoryOrUnconfirmedGroupSurvivalMemberIds: Set<string>
  exemptedSubstitutableSurvivalIds: Set<string>
  individuallyProtectedSurvivalIds: Set<string>
} {
  const unconfirmedGroupSurvivalMemberIds = new Set<string>()
  const mandatoryOrUnconfirmedGroupSurvivalMemberIds = new Set<string>()
  const candidateSubstitutableIds = new Set<string>()

  for (const req of capabilityRequirements) {
    let observedCount = 0
    let aliveObservedCount = 0
    for (const chId of req.channelIds) {
      const ch = getOwnRecordValue(allChannels, chId)
      if (ch?.estimate && referenceBalances.has(chId)) {
        observedCount += 1
        if ((referenceBalances.get(chId) ?? 0) > 0)
          aliveObservedCount += 1
      }
    }

    const allMembersSurvival = req.channelIds.length > 0 && req.channelIds.every((chId) => {
      const ch = getOwnRecordValue(allChannels, chId)
      return Boolean(ch && isTerminalSurvivalChannel(ch))
    })

    if (observedCount < req.minSatisfiedCount) {
      for (const chId of req.channelIds) {
        const ch = getOwnRecordValue(allChannels, chId)
        if (ch?.estimate && referenceBalances.has(chId) && isTerminalSurvivalChannel(ch)) {
          unconfirmedGroupSurvivalMemberIds.add(chId)
          mandatoryOrUnconfirmedGroupSurvivalMemberIds.add(chId)
        }
      }
      continue
    }

    // Confirmed mandatory group (`observedCount <= minSatisfiedCount`, e.g. `2-of-2 [A, D]`),
    // zero-slack living group (`aliveObservedCount <= minSatisfiedCount`, e.g. `2-of-3` with 1 downed),
    // or mixed non-pure-survival group: EVERY observed survival member in `req` carries a mandatory
    // non-substitutable survival obligation and CANNOT be exempted by any overlapping `1-of-2` group!
    if (
      !allMembersSurvival
      || observedCount <= req.minSatisfiedCount
      || aliveObservedCount <= req.minSatisfiedCount
    ) {
      for (const chId of req.channelIds) {
        const ch = getOwnRecordValue(allChannels, chId)
        if (ch?.estimate && referenceBalances.has(chId) && isTerminalSurvivalChannel(ch))
          mandatoryOrUnconfirmedGroupSurvivalMemberIds.add(chId)
      }
      continue
    }

    for (const chId of req.channelIds)
      candidateSubstitutableIds.add(chId)
  }

  // Mandatory or unconfirmed capability group membership takes strict precedence over any substitutable group exemption!
  const exemptedSubstitutableSurvivalIds = new Set<string>()
  for (const chId of candidateSubstitutableIds) {
    if (!mandatoryOrUnconfirmedGroupSurvivalMemberIds.has(chId))
      exemptedSubstitutableSurvivalIds.add(chId)
  }

  const individuallyProtectedSurvivalIds = new Set<string>()
  for (const ch of getOrderedChannels(allChannels)) {
    if (!isTerminalSurvivalChannel(ch) || !ch.estimate || !referenceBalances.has(ch.channelId))
      continue
    if (!exemptedSubstitutableSurvivalIds.has(ch.channelId))
      individuallyProtectedSurvivalIds.add(ch.channelId)
  }

  return {
    unconfirmedGroupSurvivalMemberIds,
    mandatoryOrUnconfirmedGroupSurvivalMemberIds,
    exemptedSubstitutableSurvivalIds,
    individuallyProtectedSurvivalIds,
  }
}

function evaluateSurvivalOnlyCapabilities(
  balances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
  thresholds: HomeostaticLogisticsThresholds,
  skipZeroChannelIds?: ReadonlySet<string>,
): { hasSurvivalChannels: boolean, margin: number } {
  const { unconfirmedGroupSurvivalMemberIds } = collectIndividuallyProtectedSurvivalIds(
    balances,
    allChannels,
    capabilityRequirements,
  )
  const evaluatedPureSurvivalGroupIds = new Set<string>()
  let worstMargin = Number.POSITIVE_INFINITY
  let hasSurvival = false

  for (const req of capabilityRequirements) {
    const allMembersSurvival = req.channelIds.length > 0 && req.channelIds.every((chId) => {
      const ch = getOwnRecordValue(allChannels, chId)
      return Boolean(ch && isTerminalSurvivalChannel(ch))
    })
    if (!allMembersSurvival)
      continue

    const entries: number[] = []
    for (const chId of req.channelIds) {
      const ch = getOwnRecordValue(allChannels, chId)
      if (!ch?.estimate || !balances.has(chId))
        continue
      const bal = balances.get(chId)!
      const reserve = getChannelSafetyReserve(ch, thresholds)
      const scale = getChannelScale(ch)
      entries.push((bal - reserve) / scale)
    }

    if (entries.length >= req.minSatisfiedCount) {
      for (const chId of req.channelIds) {
        if (!unconfirmedGroupSurvivalMemberIds.has(chId))
          evaluatedPureSurvivalGroupIds.add(chId)
      }
      entries.sort((a, b) => b - a)
      hasSurvival = true
      worstMargin = Math.min(worstMargin, entries[req.minSatisfiedCount - 1]!)
    }
  }

  for (const ch of getOrderedChannels(allChannels)) {
    if (!isTerminalSurvivalChannel(ch))
      continue
    if (evaluatedPureSurvivalGroupIds.has(ch.channelId))
      continue
    if (skipZeroChannelIds?.has(ch.channelId))
      continue
    if (!ch.estimate || !balances.has(ch.channelId))
      continue
    const bal = balances.get(ch.channelId)!
    const reserve = getChannelSafetyReserve(ch, thresholds)
    const scale = getChannelScale(ch)
    hasSurvival = true
    worstMargin = Math.min(worstMargin, (bal - reserve) / scale)
  }

  return {
    hasSurvivalChannels: hasSurvival,
    margin: hasSurvival ? worstMargin : 1,
  }
}

function doesConversionDegradeSurvivalMargin(
  conversion: ResourceConversion,
  preBalances: ReadonlyMap<string, number>,
  postBalances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
  thresholds: HomeostaticLogisticsThresholds,
): boolean {
  const untouchedAlreadyZeroIds = new Set<string>()
  for (const ch of getOrderedChannels(allChannels)) {
    if (!isTerminalSurvivalChannel(ch))
      continue
    const preVal = preBalances.get(ch.channelId) ?? 0
    const postVal = postBalances.get(ch.channelId) ?? 0
    if (preVal <= 0 && postVal <= 0)
      untouchedAlreadyZeroIds.add(ch.channelId)
  }

  const { individuallyProtectedSurvivalIds } = collectIndividuallyProtectedSurvivalIds(
    preBalances,
    allChannels,
    capabilityRequirements,
  )

  const aggCosts = aggregateResourceAmounts(conversion.consumes)
  const aggProduces = aggregateResourceAmounts(conversion.produces)

  for (const chId of individuallyProtectedSurvivalIds) {
    if (untouchedAlreadyZeroIds.has(chId))
      continue
    const ch = getOwnRecordValue(allChannels, chId)
    if (!ch?.estimate)
      continue
    const preVal = preBalances.get(chId) ?? 0
    const postVal = postBalances.get(chId) ?? 0
    // Scale-invariant raw balance comparison: `reserve` and `scale` are constants for `chId` across a conversion,
    // so ANY strictly negative net balance change (`postVal < preVal`) degrades survival even at `scale = 10^14`!
    if (postVal < preVal || (aggCosts.get(chId) ?? 0) > (aggProduces.get(chId) ?? 0))
      return true
  }

  const preSurv = evaluateSurvivalOnlyCapabilities(
    preBalances,
    allChannels,
    capabilityRequirements,
    thresholds,
    untouchedAlreadyZeroIds,
  )
  const postSurv = evaluateSurvivalOnlyCapabilities(
    postBalances,
    allChannels,
    capabilityRequirements,
    thresholds,
    untouchedAlreadyZeroIds,
  )
  if (!preSurv.hasSurvivalChannels || !postSurv.hasSurvivalChannels)
    return false
  if (postSurv.margin < preSurv.margin)
    return true

  const consumesSurvival = [...aggCosts.entries()].some(([channelId, amount]) => {
    if (amount <= 0)
      return false
    const ch = getOwnRecordValue(allChannels, channelId)
    return Boolean(ch && isTerminalSurvivalChannel(ch))
  })
  if (consumesSurvival && !(postSurv.margin > preSurv.margin))
    return true

  return false
}
function doesConversionChainCoverTargets(
  conversion: ResourceConversion,
  targetChannelIds: ReadonlySet<string>,
  state: HomeostaticLogisticsState,
  predicateCtx?: SemanticPredicateContext,
): boolean {
  if (!isConversionAffordable(conversion, state.channels, predicateCtx))
    return false

  const preTxBalances = new Map<string, number>()
  for (const [chId, ch] of entriesOwnRecord(state.channels))
    preTxBalances.set(chId, ch.estimate?.lower ?? 0)

  const postPurchaseBalances = simulateConversionBalancesSafely(
    conversion,
    preTxBalances,
    state.channels,
    state.thresholds,
  )
  if (!postPurchaseBalances)
    return false
  if (
    doesConversionDegradeSurvivalMargin(
      conversion,
      preTxBalances,
      postPurchaseBalances,
      state.channels,
      state.capabilityRequirements,
      state.thresholds,
    )
  ) {
    return false
  }

  const netIncreasedChannelIds = new Set<string>()
  for (const [chId, postVal] of postPurchaseBalances.entries()) {
    const preVal = preTxBalances.get(chId) ?? 0
    if (postVal > preVal)
      netIncreasedChannelIds.add(chId)
  }

  const epsilon = state.thresholds.causalVerificationEpsilon
  for (const chId of netIncreasedChannelIds) {
    const netGain = (postPurchaseBalances.get(chId) ?? 0) - (preTxBalances.get(chId) ?? 0)
    if (targetChannelIds.size === 0) {
      const ch = getOwnRecordValue(state.channels, chId)
      if (isRegisteredCrossMapCriticalChannel(ch, state.capabilityRequirements) && netGain > epsilon)
        return true
    }
    else if (targetChannelIds.has(chId) && netGain > epsilon) {
      return true
    }
  }

  for (const fieldConv of getOrderedConversions(state.fieldConversions)) {
    if (!hasRemainingConversionUses(fieldConv))
      continue
    if (!arePredicatesVerified(fieldConv.requires, predicateCtx))
      continue

    const fieldCosts = aggregateResourceAmounts(fieldConv.consumes)
    const usesNetPurchasedStock = [...fieldCosts.keys()].some(id => netIncreasedChannelIds.has(id))
    if (!usesNetPurchasedStock)
      continue

    const postFieldBalances = simulateConversionBalancesSafely(
      fieldConv,
      postPurchaseBalances,
      state.channels,
      state.thresholds,
    )
    if (!postFieldBalances)
      continue
    if (
      doesConversionDegradeSurvivalMargin(
        fieldConv,
        postPurchaseBalances,
        postFieldBalances,
        state.channels,
        state.capabilityRequirements,
        state.thresholds,
      )
      || doesConversionDegradeSurvivalMargin(
        fieldConv,
        preTxBalances,
        postFieldBalances,
        state.channels,
        state.capabilityRequirements,
        state.thresholds,
      )
    ) {
      continue
    }

    for (const [outId, postFieldVal] of postFieldBalances.entries()) {
      const preTxVal = preTxBalances.get(outId) ?? 0
      const totalNetGain = postFieldVal - preTxVal
      if (totalNetGain <= epsilon)
        continue
      if (targetChannelIds.size === 0) {
        const outCh = getOwnRecordValue(state.channels, outId)
        if (isRegisteredCrossMapCriticalChannel(outCh, state.capabilityRequirements))
          return true
      }
      else if (targetChannelIds.has(outId)) {
        return true
      }
    }
  }

  return false
}

/**
 * Determines whether a `VerifiedServiceAnchor` can reliably service the specified deficit channels.
 * Evaluates the union of direct non-catalog `verifiedCoveredChannelIds` and affordable,
 * precondition-verified catalog `conversions` (never allowing an unaffordable shop item to mask
 * a verified direct healing service, and never wildcarding `conversions: []`).
 */
export function isAnchorServiceableForDeficit(
  anchor: VerifiedServiceAnchor,
  state: HomeostaticLogisticsState,
  deficitChannelIds: readonly string[] = [],
  predicateCtx?: SemanticPredicateContext,
): boolean {
  if (
    anchor.verification === 'candidate'
    || anchor.verification === 'stale'
    || anchor.verification === 'exhausted'
  ) {
    return false
  }

  if (!arePredicatesVerified(anchor.preconditions, predicateCtx))
    return false

  const targetSet = new Set(deficitChannelIds)

  const catalogCovers = anchor.conversions.length > 0
    && anchor.conversions.some(conv =>
      doesConversionChainCoverTargets(conv, targetSet, state, predicateCtx),
    )

  if (anchor.verification === 'interface_verified')
    return catalogCovers

  const directCoveredSet = new Set(anchor.verifiedCoveredChannelIds ?? [])
  let directCovers = false
  if (directCoveredSet.size > 0) {
    if (targetSet.size === 0) {
      directCovers = [...directCoveredSet].some((id) => {
        const ch = getOwnRecordValue(state.channels, id)
        return isRegisteredCrossMapCriticalChannel(ch, state.capabilityRequirements)
      })
    }
    else {
      directCovers = [...targetSet].some(id => directCoveredSet.has(id))
    }
  }

  return directCovers || catalogCovers
}

export interface AdjudicateServiceInteractionParams {
  anchorId: string
  interactionDispatched: boolean
  dispatchReceipt?: ServiceDispatchReceipt
  executedConversionId?: string
  interfaceOpened?: boolean
  observedConversions?: readonly ResourceConversion[]
  beforeChannels: Record<string, ResourceChannel>
  afterChannels: Record<string, ResourceChannel>
  passiveDeltaByChannel?: Record<string, number>
  confoundingEvents?: readonly ServiceAdjudicationConfoundingEvent[]
  predicateCtx?: SemanticPredicateContext
  stepIndex: number
  evidenceRef?: string
}

export interface AdjudicateServiceInteractionResult {
  state: HomeostaticLogisticsState
  anchor: VerifiedServiceAnchor
  outcome: ServiceAdjudicationOutcome
  netServiceDeltas: Record<string, number>
}

interface MergedConversionMetaEntry {
  merged: ResourceConversion
  rawUncappedUsedCount: number
  exceededMaxUses: boolean
}

function sanitizeSingleConversionLedgerAgainstMaxUses(
  conv: ResourceConversion,
  fallbackConsistent?: ResourceConversion,
): ResourceConversion {
  const norm = normalizeResourceConversionBaseline(conv)
  if (norm.repeatability !== 'limited' || norm.maxUses === undefined)
    return norm

  const maxUses = Math.max(0, Math.trunc(norm.maxUses))
  const eventsLen = norm.usageEvents?.length ?? 0
  const baseVal = norm.baselineUsedCount ?? 0
  const effectiveUsed = Math.max(norm.usedCount ?? 0, baseVal + eventsLen)

  if (effectiveUsed <= maxUses) {
    const hasTracking = norm.usedCount !== undefined
      || eventsLen > 0
      || baseVal > 0
      || hasExplicitConversionBaseline(norm)
    if (!hasTracking)
      return norm
    return {
      ...norm,
      usedCount: effectiveUsed,
    }
  }

  if (fallbackConsistent && fallbackConsistent.repeatability === 'limited') {
    const fbNorm = normalizeResourceConversionBaseline(fallbackConsistent)
    const fbEventsLen = fbNorm.usageEvents?.length ?? 0
    const fbBase = fbNorm.baselineUsedCount ?? 0
    const fbEffective = Math.max(fbNorm.usedCount ?? 0, fbBase + fbEventsLen)
    if (fbEffective <= maxUses) {
      const preserved = structuredClone(norm)
      delete preserved.usageEvents
      delete preserved.baselineUsedCount
      delete preserved.baselineExplicit
      delete preserved.usedCount
      return normalizeResourceConversionBaseline({
        ...preserved,
        maxUses,
        ...(fbNorm.usedCount !== undefined || fbEventsLen > 0 || fbBase > 0 || hasExplicitConversionBaseline(fbNorm)
          ? { usedCount: fbEffective }
          : {}),
        ...(fbNorm.baselineUsedCount !== undefined ? { baselineUsedCount: fbNorm.baselineUsedCount } : {}),
        ...(fbNorm.baselineExplicit !== undefined ? { baselineExplicit: fbNorm.baselineExplicit } : {}),
        ...(fbNorm.usageEvents ? { usageEvents: structuredClone(fbNorm.usageEvents) } : {}),
      })
    }
  }

  const trimmedEvents = norm.usageEvents ? norm.usageEvents.slice(0, maxUses) : undefined
  const trimmedLen = trimmedEvents?.length ?? 0
  const clampedBase = Math.min(baseVal, Math.max(0, maxUses - trimmedLen))
  const hadExplicit = hasExplicitConversionBaseline(norm)
  const sanitized = structuredClone(norm)
  delete sanitized.usageEvents
  delete sanitized.baselineUsedCount
  delete sanitized.baselineExplicit
  return normalizeResourceConversionBaseline({
    ...sanitized,
    maxUses,
    usedCount: clampedBase + trimmedLen,
    ...((hadExplicit || clampedBase > 0) ? { baselineUsedCount: clampedBase, baselineExplicit: hadExplicit } : {}),
    ...(trimmedEvents && trimmedEvents.length > 0 ? { usageEvents: trimmedEvents } : {}),
  })
}

function enforceConversionLedgerInvariants(
  conversions: readonly ResourceConversion[],
  fallbackConversions?: readonly ResourceConversion[],
): ResourceConversion[] {
  const fbById = new Map((fallbackConversions ?? []).map(c => [c.conversionId, c]))
  return conversions.map(c =>
    sanitizeSingleConversionLedgerAgainstMaxUses(c, fbById.get(c.conversionId)),
  )
}

function mergeConversionsWithConflictMeta(
  existing: readonly ResourceConversion[],
  observed?: readonly ResourceConversion[],
): MergedConversionMetaEntry[] {
  assertValidExplicitOrders(existing, 'existingConversions')
  const reservedOrders = new Set<number>(
    existing
      .map(c => c.registrationOrder)
      .filter((o): o is number => o !== undefined),
  )
  let nextOrder = 0
  const byId = new Map<string, MergedConversionMetaEntry>()
  for (const c of existing) {
    const norm = sanitizeSingleConversionLedgerAgainstMaxUses(c)
    if (norm.registrationOrder === undefined) {
      const allocated = allocateNextFreeOrder(nextOrder, reservedOrders)
      norm.registrationOrder = allocated
      reservedOrders.add(allocated)
      nextOrder = allocated + 1
    }
    else {
      nextOrder = Math.max(nextOrder, norm.registrationOrder + 1)
    }
    const rawUsed = Math.max(
      c.usedCount ?? 0,
      (c.baselineUsedCount ?? 0) + (c.usageEvents?.length ?? 0),
    )
    byId.set(c.conversionId, {
      merged: norm,
      rawUncappedUsedCount: rawUsed,
      exceededMaxUses: Boolean(norm.repeatability === 'limited' && norm.maxUses !== undefined && rawUsed > norm.maxUses),
    })
  }
  if (!observed || observed.length === 0)
    return [...byId.values()]

  for (const obs of observed) {
    if (obs.registrationOrder !== undefined && !isValidRegistrationOrder(obs.registrationOrder)) {
      throw new Error(
        `Observed conversion ${JSON.stringify(obs.conversionId)} carries unsafe registrationOrder (${String(obs.registrationOrder)}).`,
      )
    }
    const prevEntry = byId.get(obs.conversionId)
    if (!prevEntry) {
      const rawFresh = normalizeResourceConversionBaseline(obs)
      const rawFreshUsed = Math.max(
        rawFresh.usedCount ?? 0,
        (rawFresh.baselineUsedCount ?? 0) + (rawFresh.usageEvents?.length ?? 0),
      )
      const fresh = sanitizeSingleConversionLedgerAgainstMaxUses(rawFresh)
      if (fresh.registrationOrder === undefined || reservedOrders.has(fresh.registrationOrder)) {
        const allocated = allocateNextFreeOrder(nextOrder, reservedOrders)
        fresh.registrationOrder = allocated
      }
      reservedOrders.add(fresh.registrationOrder)
      nextOrder = Math.max(nextOrder, fresh.registrationOrder + 1)
      byId.set(obs.conversionId, {
        merged: fresh,
        rawUncappedUsedCount: rawFreshUsed,
        exceededMaxUses: Boolean(fresh.repeatability === 'limited' && fresh.maxUses !== undefined && rawFreshUsed > fresh.maxUses),
      })
      continue
    }

    const prev = prevEntry.merged
    const rawObsClone = structuredClone(obs)
    const obsHasExplicitBase = hasExplicitConversionBaseline(obs)
    const prevHasExplicitBase = hasExplicitConversionBaseline(prev)

    const mergedEvents = mergeConversionEventLogs(prev.usageEvents, rawObsClone.usageEvents)
    const mergedEventCount = mergedEvents?.length ?? 0
    const prevEventCount = prev.usageEvents?.length ?? 0
    const prevUsed = prev.usedCount ?? prevEventCount
    const prevBase = prevHasExplicitBase
      ? Math.max(0, prev.baselineUsedCount ?? 0)
      : (prev.baselineUsedCount !== undefined
          ? prev.baselineUsedCount
          : Math.max(0, prevUsed - prevEventCount))

    const preservedMaxUses = prev.maxUses !== undefined && rawObsClone.maxUses !== undefined
      ? Math.min(prev.maxUses, rawObsClone.maxUses)
      : (rawObsClone.maxUses ?? prev.maxUses)

    const hasUsedTracking = prev.usedCount !== undefined
      || rawObsClone.usedCount !== undefined
      || mergedEventCount > 0
      || prevBase > 0
      || prevHasExplicitBase
      || obsHasExplicitBase
      || rawObsClone.baselineUsedCount !== undefined

    let reconciledBase: number
    let reconciledExplicit: boolean
    if (obsHasExplicitBase && prevHasExplicitBase) {
      reconciledBase = Math.max(prevBase, rawObsClone.baselineUsedCount ?? 0)
      reconciledExplicit = true
    }
    else if (obsHasExplicitBase) {
      reconciledBase = Math.max(0, rawObsClone.baselineUsedCount ?? 0)
      reconciledExplicit = true
    }
    else if (prevHasExplicitBase) {
      reconciledBase = prevBase
      reconciledExplicit = true
    }
    else {
      const maxReportedUsed = Math.max(prevUsed, rawObsClone.usedCount ?? 0, mergedEventCount)
      reconciledBase = Math.max(0, maxReportedUsed - mergedEventCount)
      reconciledExplicit = false
    }

    const mergedUsedCount = Math.max(
      prevUsed,
      rawObsClone.usedCount ?? 0,
      reconciledBase + mergedEventCount,
    )
    if (!reconciledExplicit)
      reconciledBase = Math.max(0, mergedUsedCount - mergedEventCount)

    const rawUncappedUsedCount = mergedUsedCount
    const exceededMaxUses = Boolean(
      (rawObsClone.repeatability === 'limited' || prev.repeatability === 'limited')
      && preservedMaxUses !== undefined
      && rawUncappedUsedCount > preservedMaxUses,
    )

    delete rawObsClone.usageEvents
    delete rawObsClone.baselineUsedCount
    delete rawObsClone.baselineExplicit
    delete rawObsClone.usedCount

    const rawCandidate = normalizeResourceConversionBaseline({
      ...rawObsClone,
      registrationOrder: prev.registrationOrder,
      ...(preservedMaxUses !== undefined ? { maxUses: preservedMaxUses } : {}),
      ...(hasUsedTracking ? { usedCount: rawUncappedUsedCount } : {}),
      ...((reconciledExplicit || reconciledBase > 0)
        ? { baselineUsedCount: reconciledBase, baselineExplicit: reconciledExplicit }
        : {}),
      ...(mergedEvents ? { usageEvents: mergedEvents } : {}),
    })

    const safeMerged = sanitizeSingleConversionLedgerAgainstMaxUses(rawCandidate, prev)
    byId.set(obs.conversionId, {
      merged: safeMerged,
      rawUncappedUsedCount,
      exceededMaxUses,
    })
  }

  return [...byId.values()]
}

interface SameStepAnchorTxMatch {
  matchedIndex: number
  ambiguous: boolean
  inheritedReceiptId: string | undefined
  matchedUnreceipted: boolean
  hasSameStepEvent: boolean
  rejectedByFingerprint: boolean
}

function computeAnchorTransactionFingerprint(
  orderedBeforeEntries: ReadonlyArray<{ channelId: string, beforeCh: ResourceChannel }>,
  afterChannels: Record<string, ResourceChannel>,
  passiveDeltaByChannel: Record<string, number> | undefined,
  registeredChannels: Record<string, ResourceChannel>,
): string | undefined {
  const parts: Array<[string, number, number, number, number, number]> = []
  for (const { channelId, beforeCh } of orderedBeforeEntries) {
    if (!hasOwnRecordKey(afterChannels, channelId))
      continue
    const afterCh = getOwnRecordValue(afterChannels, channelId)
    if (!hasValidConsistentChannelIdentity(channelId, beforeCh, afterCh, registeredChannels))
      continue
    if (!beforeCh.estimate || !afterCh!.estimate)
      continue
    const passiveDelta = getOwnRecordValue(passiveDeltaByChannel, channelId) ?? 0
    parts.push([
      channelId,
      beforeCh.estimate.lower,
      beforeCh.estimate.upper,
      afterCh!.estimate.lower,
      afterCh!.estimate.upper,
      passiveDelta,
    ])
  }
  return parts.length > 0 ? JSON.stringify(parts) : undefined
}

function buildSuccessEventFingerprintLookup(
  prevSuccessEvents: readonly AnchorUseAttributionEvent[],
  prevTransactionEvidences: readonly AnchorTransactionEvidence[] | undefined,
): Map<number, { evidenceIndex: number, fingerprint: string }> {
  const result = new Map<number, { evidenceIndex: number, fingerprint: string }>()
  if (!prevTransactionEvidences || prevTransactionEvidences.length === 0)
    return result

  const usedEvidenceIndices = new Set<number>()
  for (let idx = 0; idx < prevSuccessEvents.length; idx++) {
    const ev = prevSuccessEvents[idx]!
    if (ev.receiptId === undefined)
      continue
    const matchEvIdx = prevTransactionEvidences.findIndex(
      (te, teIdx) =>
        !usedEvidenceIndices.has(teIdx)
        && te.timelineEpoch === ev.timelineEpoch
        && te.stepIndex === ev.stepIndex
        && te.receiptId === ev.receiptId,
    )
    if (matchEvIdx >= 0) {
      usedEvidenceIndices.add(matchEvIdx)
      result.set(idx, {
        evidenceIndex: matchEvIdx,
        fingerprint: prevTransactionEvidences[matchEvIdx]!.transitionFingerprint,
      })
    }
  }
  for (let idx = 0; idx < prevSuccessEvents.length; idx++) {
    if (result.has(idx))
      continue
    const ev = prevSuccessEvents[idx]!
    if (ev.receiptId !== undefined)
      continue
    const matchEvIdx = prevTransactionEvidences.findIndex(
      (te, teIdx) =>
        !usedEvidenceIndices.has(teIdx)
        && te.timelineEpoch === ev.timelineEpoch
        && te.stepIndex === ev.stepIndex
        && te.receiptId === undefined
        && te.conversionId === ev.conversionId,
    )
    if (matchEvIdx >= 0) {
      usedEvidenceIndices.add(matchEvIdx)
      result.set(idx, {
        evidenceIndex: matchEvIdx,
        fingerprint: prevTransactionEvidences[matchEvIdx]!.transitionFingerprint,
      })
    }
  }
  return result
}

function matchSameStepAnchorTransaction(params: {
  prevSuccessEvents: readonly AnchorUseAttributionEvent[]
  prevTransactionEvidences?: readonly AnchorTransactionEvidence[]
  processedReceiptEvents?: readonly ProcessedServiceReceiptEvent[]
  timelineEpoch: number
  stepIndex: number
  incomingReceiptId: string | undefined
  targetConversionId: string | undefined
  incomingTxFingerprint: string | undefined
}): SameStepAnchorTxMatch {
  const {
    prevSuccessEvents,
    prevTransactionEvidences,
    processedReceiptEvents,
    timelineEpoch,
    stepIndex,
    incomingReceiptId,
    targetConversionId,
    incomingTxFingerprint,
  } = params
  const receiptAttributedById = new Map<string, string>()
  for (const rEv of processedReceiptEvents ?? []) {
    if (rEv.attributedConversionId !== undefined)
      receiptAttributedById.set(rEv.receiptId, rEv.attributedConversionId)
  }
  const fpLookup = buildSuccessEventFingerprintLookup(prevSuccessEvents, prevTransactionEvidences)

  let hasSameStepEvent = false
  let rejectedByFingerprint = false
  const candidateIndices: number[] = []
  for (let idx = 0; idx < prevSuccessEvents.length; idx++) {
    const ev = prevSuccessEvents[idx]!
    if (ev.timelineEpoch !== timelineEpoch || ev.stepIndex !== stepIndex)
      continue
    hasSameStepEvent = true
    if (incomingReceiptId !== undefined && ev.receiptId !== undefined)
      continue
    const boundConvId = ev.conversionId
      ?? (ev.receiptId !== undefined ? receiptAttributedById.get(ev.receiptId) : undefined)
    if (
      boundConvId !== undefined
      && targetConversionId !== undefined
      && boundConvId !== targetConversionId
    ) {
      continue
    }
    if (
      incomingReceiptId !== undefined
      && targetConversionId === undefined
      && boundConvId !== undefined
    ) {
      continue
    }
    // `P1-02`: Require consistent resource-transition evidence before merging a late receipt or
    // consecutive purchase into an existing unreceipted (or already-attributed) event on the same
    // `(timelineEpoch, stepIndex)`. Two consecutive purchases (`10->8, 20->50` vs `8->6, 50->80`)
    // carry distinct fingerprints and MUST remain independent transactions!
    const evFp = fpLookup.get(idx)?.fingerprint
    if (
      (ev.receiptId === undefined || boundConvId !== undefined)
      && evFp !== undefined
      && incomingTxFingerprint !== undefined
      && evFp !== incomingTxFingerprint
    ) {
      rejectedByFingerprint = true
      continue
    }
    candidateIndices.push(idx)
  }

  if (candidateIndices.length === 0) {
    return {
      matchedIndex: -1,
      ambiguous: false,
      inheritedReceiptId: undefined,
      matchedUnreceipted: false,
      hasSameStepEvent,
      rejectedByFingerprint,
    }
  }

  const exactConvIndices = targetConversionId !== undefined
    ? candidateIndices.filter((idx) => {
        const ev = prevSuccessEvents[idx]!
        const boundConvId = ev.conversionId
          ?? (ev.receiptId !== undefined ? receiptAttributedById.get(ev.receiptId) : undefined)
        return boundConvId === targetConversionId
      })
    : []

  if (exactConvIndices.length === 1) {
    const matchedIndex = exactConvIndices[0]!
    return {
      matchedIndex,
      ambiguous: false,
      inheritedReceiptId: incomingReceiptId === undefined
        ? prevSuccessEvents[matchedIndex]!.receiptId
        : undefined,
      matchedUnreceipted: prevSuccessEvents[matchedIndex]!.receiptId === undefined,
      hasSameStepEvent,
      rejectedByFingerprint,
    }
  }
  if (exactConvIndices.length > 1) {
    return {
      matchedIndex: -1,
      ambiguous: true,
      inheritedReceiptId: undefined,
      matchedUnreceipted: false,
      hasSameStepEvent,
      rejectedByFingerprint,
    }
  }

  if (candidateIndices.length === 1) {
    const matchedIndex = candidateIndices[0]!
    return {
      matchedIndex,
      ambiguous: false,
      inheritedReceiptId: incomingReceiptId === undefined
        ? prevSuccessEvents[matchedIndex]!.receiptId
        : undefined,
      matchedUnreceipted: prevSuccessEvents[matchedIndex]!.receiptId === undefined,
      hasSameStepEvent,
      rejectedByFingerprint,
    }
  }

  return {
    matchedIndex: -1,
    ambiguous: true,
    inheritedReceiptId: undefined,
    matchedUnreceipted: false,
    hasSameStepEvent,
    rejectedByFingerprint,
  }
}

interface ComputeLimitedConversionTxResult {
  candidateConv: ResourceConversion
  rawUncappedPostUsed: number
  exceededMaxUses: boolean
  noChange: boolean
}

function computeLimitedConversionAfterTx(params: {
  baseSeedConv: ResourceConversion
  mergedConv: ResourceConversion
  obsConv: ResourceConversion | undefined
  timelineEpoch: number
  stepIndex: number
  effectiveReceiptId: string | undefined
  canUpgradeUnreceiptedSlot: boolean
  mode: 'attribute_or_upgrade' | 'upgrade_only'
}): ComputeLimitedConversionTxResult {
  const {
    baseSeedConv,
    mergedConv,
    obsConv,
    timelineEpoch,
    stepIndex,
    effectiveReceiptId,
    canUpgradeUnreceiptedSlot,
    mode,
  } = params

  const prevEvents = baseSeedConv.usageEvents ?? []
  const anyPrevEventOnStep = prevEvents.some(
    ev => ev.timelineEpoch === timelineEpoch && ev.stepIndex === stepIndex,
  )
  const unreceiptedPrevIdxOnStep = prevEvents.findIndex(
    ev =>
      ev.timelineEpoch === timelineEpoch
      && ev.stepIndex === stepIndex
      && ev.receiptId === undefined,
  )
  const alreadyHasExactReceipt = effectiveReceiptId !== undefined
    && prevEvents.some(
      ev =>
        ev.timelineEpoch === timelineEpoch
        && ev.stepIndex === stepIndex
        && ev.receiptId === effectiveReceiptId,
    )
  const candidateUsageEvent: ConversionUsageEvent = {
    timelineEpoch,
    stepIndex,
    ...(effectiveReceiptId !== undefined ? { receiptId: effectiveReceiptId } : {}),
  }
  const hadExplicitBase = hasExplicitConversionBaseline(baseSeedConv)
  const derivedBaseline = hadExplicitBase
    ? Math.max(0, baseSeedConv.baselineUsedCount ?? 0)
    : (baseSeedConv.baselineUsedCount !== undefined
        ? Math.max(0, baseSeedConv.baselineUsedCount)
        : Math.max(0, (baseSeedConv.usedCount ?? 0) - prevEvents.length))

  let updatedFromPrev: ResourceConversion
  let noChange = false
  if (
    alreadyHasExactReceipt
    || (effectiveReceiptId === undefined && anyPrevEventOnStep && canUpgradeUnreceiptedSlot)
  ) {
    updatedFromPrev = normalizeResourceConversionBaseline(baseSeedConv)
    noChange = true
  }
  else if (
    effectiveReceiptId !== undefined
    && canUpgradeUnreceiptedSlot
    && unreceiptedPrevIdxOnStep >= 0
  ) {
    const nextEvents = prevEvents.map((ev, idx) => (idx === unreceiptedPrevIdxOnStep ? candidateUsageEvent : ev))
    const nextUsedVal = Math.max(baseSeedConv.usedCount ?? 0, derivedBaseline + nextEvents.length)
    updatedFromPrev = normalizeResourceConversionBaseline({
      ...baseSeedConv,
      ...(mergedConv.maxUses !== undefined ? { maxUses: mergedConv.maxUses } : {}),
      ...((hadExplicitBase || derivedBaseline > 0) ? { baselineUsedCount: derivedBaseline } : {}),
      ...(hadExplicitBase ? { baselineExplicit: true } : {}),
      usedCount: nextUsedVal,
      usageEvents: nextEvents,
    })
  }
  else if (mode === 'upgrade_only') {
    updatedFromPrev = normalizeResourceConversionBaseline(baseSeedConv)
    noChange = true
  }
  else {
    // `P1-03`: Shared monotone conversion ledger rule used by BOTH eligibility simulation and commit!
    // Without explicit same-step catalog reconciliation evidence explaining an existing unlogged
    // `usedCount` gap, a newly succeeded transaction monotonically preserves `prevUsed + 1`
    // (never regressing e.g. `2 -> 1` when `baselineUsedCount === 0` is explicit!).
    const nextEvents = [...prevEvents, candidateUsageEvent]
    const obsHasMatchingStepEvent = Boolean(
      obsConv?.usageEvents?.some(
        ev =>
          ev.timelineEpoch === timelineEpoch
          && ev.stepIndex === stepIndex
          && (ev.receiptId === undefined || ev.receiptId === effectiveReceiptId),
      ),
    )
    const obsMergedEvents = obsConv ? mergeConversionEventLogs(nextEvents, obsConv.usageEvents) : undefined
    const obsEffectiveBase = obsConv && hasExplicitConversionBaseline(obsConv)
      ? Math.max(0, obsConv.baselineUsedCount ?? 0)
      : derivedBaseline
    const obsExplicitlyReconcilesCurrentStep = Boolean(
      obsConv
      && obsHasMatchingStepEvent
      && obsConv.usedCount !== undefined
      && obsConv.usedCount >= (baseSeedConv.usedCount ?? 0)
      && obsEffectiveBase + (obsMergedEvents?.length ?? 0) === obsConv.usedCount,
    )
    const nextUsedVal = obsExplicitlyReconcilesCurrentStep
      ? Math.max(baseSeedConv.usedCount ?? 0, obsConv!.usedCount!, derivedBaseline + nextEvents.length)
      : Math.max((baseSeedConv.usedCount ?? 0) + 1, derivedBaseline + nextEvents.length)

    updatedFromPrev = normalizeResourceConversionBaseline({
      ...baseSeedConv,
      ...(mergedConv.maxUses !== undefined ? { maxUses: mergedConv.maxUses } : {}),
      ...((hadExplicitBase || derivedBaseline > 0) ? { baselineUsedCount: derivedBaseline } : {}),
      ...(hadExplicitBase ? { baselineExplicit: true } : {}),
      usedCount: nextUsedVal,
      usageEvents: nextEvents,
    })
  }

  if (obsConv) {
    const reconciledMeta = mergeConversionsWithConflictMeta([updatedFromPrev], [obsConv])[0]
    if (reconciledMeta) {
      return {
        candidateConv: reconciledMeta.merged,
        rawUncappedPostUsed: reconciledMeta.rawUncappedUsedCount,
        exceededMaxUses: reconciledMeta.exceededMaxUses,
        noChange,
      }
    }
  }

  const rawPostUsed = Math.max(
    updatedFromPrev.usedCount ?? 0,
    (updatedFromPrev.baselineUsedCount ?? 0) + (updatedFromPrev.usageEvents?.length ?? 0),
  )
  const exceededMaxUses = Boolean(
    updatedFromPrev.maxUses !== undefined && rawPostUsed > updatedFromPrev.maxUses,
  )
  return {
    candidateConv: sanitizeSingleConversionLedgerAgainstMaxUses(updatedFromPrev, baseSeedConv),
    rawUncappedPostUsed: rawPostUsed,
    exceededMaxUses,
    noChange,
  }
}

function collectExecutableAnchorCoverageIds(
  anchor: VerifiedServiceAnchor,
  conversions: readonly ResourceConversion[],
  beforeChannels: Record<string, ResourceChannel>,
  fieldConversions: Record<string, ResourceConversion>,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
  thresholds: HomeostaticLogisticsThresholds,
  predicateCtx?: SemanticPredicateContext,
): {
  verifiedDirectScope: Set<string>
  executableCatalogOutputs: Set<string>
} {
  const verifiedDirectScope = new Set<string>(anchor.verifiedCoveredChannelIds ?? [])
  const executableCatalogOutputs = new Set<string>()
  const preBalances = new Map<string, number>()
  for (const [id, ch] of entriesOwnRecord(beforeChannels))
    preBalances.set(id, ch.estimate?.lower ?? 0)

  for (const conv of conversions) {
    if (!isConversionAffordable(conv, beforeChannels, predicateCtx))
      continue
    const postPurchase = simulateConversionBalancesSafely(conv, preBalances, beforeChannels, thresholds)
    if (!postPurchase)
      continue
    if (
      doesConversionDegradeSurvivalMargin(
        conv,
        preBalances,
        postPurchase,
        beforeChannels,
        capabilityRequirements,
        thresholds,
      )
    ) {
      continue
    }

    const netIncreased = new Set<string>()
    for (const [chId, postVal] of postPurchase.entries()) {
      if (postVal > (preBalances.get(chId) ?? 0)) {
        netIncreased.add(chId)
        executableCatalogOutputs.add(chId)
      }
    }

    for (const fc of getOrderedConversions(fieldConversions)) {
      if (!hasRemainingConversionUses(fc))
        continue
      if (!arePredicatesVerified(fc.requires, predicateCtx))
        continue
      const fcCosts = aggregateResourceAmounts(fc.consumes)
      if (![...fcCosts.keys()].some(id => netIncreased.has(id)))
        continue
      const postField = simulateConversionBalancesSafely(fc, postPurchase, beforeChannels, thresholds)
      if (!postField)
        continue
      if (
        doesConversionDegradeSurvivalMargin(
          fc,
          postPurchase,
          postField,
          beforeChannels,
          capabilityRequirements,
          thresholds,
        )
        || doesConversionDegradeSurvivalMargin(
          fc,
          preBalances,
          postField,
          beforeChannels,
          capabilityRequirements,
          thresholds,
        )
      ) {
        continue
      }
      for (const [outId, postFieldVal] of postField.entries()) {
        if (postFieldVal > (preBalances.get(outId) ?? 0) + thresholds.causalVerificationEpsilon)
          executableCatalogOutputs.add(outId)
      }
    }
  }

  return {
    verifiedDirectScope,
    executableCatalogOutputs,
  }
}

function hasValidConsistentChannelIdentity(
  dictKey: string,
  beforeCh: ResourceChannel | undefined,
  afterCh: ResourceChannel | undefined,
  registeredChannels: Record<string, ResourceChannel>,
): beforeCh is ResourceChannel {
  if (!beforeCh || !afterCh)
    return false
  if (dictKey.trim().length === 0)
    return false
  if (beforeCh.channelId !== dictKey || afterCh.channelId !== dictKey)
    return false
  if (beforeCh.ownerKey.trim().length === 0 || beforeCh.ownerKey !== afterCh.ownerKey)
    return false
  const registered = getOwnRecordValue(registeredChannels, dictKey)
  if (
    registered
    && (registered.channelId !== dictKey || registered.ownerKey !== beforeCh.ownerKey)
  ) {
    return false
  }
  return true
}

export function adjudicateServiceAnchorInteraction(
  state: HomeostaticLogisticsState,
  params: AdjudicateServiceInteractionParams,
): AdjudicateServiceInteractionResult {
  const normalizedBaseAnchors = normalizeSingleUnorderedRecordEntry(
    cloneToNullProtoRecord(state.anchors),
    'state.anchors',
  )
  const rawPrevAnchor = getOwnRecordValue(normalizedBaseAnchors, params.anchorId)
  if (!rawPrevAnchor)
    throw new Error(`Unknown VerifiedServiceAnchor ${JSON.stringify(params.anchorId)}.`)
  const prevAnchor = normalizeAnchorUseBaselines(rawPrevAnchor)

  if (!params.interactionDispatched) {
    return {
      state,
      anchor: prevAnchor,
      outcome: 'rejected_no_dispatch',
      netServiceDeltas: createNullProtoRecord<number>(),
    }
  }

  if (
    params.dispatchReceipt
    && (
      params.dispatchReceipt.receiptId.trim().length === 0
      || params.dispatchReceipt.dispatchedActionKey !== prevAnchor.interactionKey
    )
  ) {
    return {
      state,
      anchor: prevAnchor,
      outcome: 'rejected_no_dispatch',
      netServiceDeltas: createNullProtoRecord<number>(),
    }
  }

  if (params.confoundingEvents && params.confoundingEvents.length > 0) {
    return {
      state,
      anchor: prevAnchor,
      outcome: 'rejected_confounded',
      netServiceDeltas: createNullProtoRecord<number>(),
    }
  }

  const epsilon = state.thresholds.causalVerificationEpsilon
  const incomingReceiptIdForEligibility = params.dispatchReceipt?.receiptId
  const priorReceiptEventForEligibility = incomingReceiptIdForEligibility !== undefined
    ? (prevAnchor.processedReceiptEvents ?? []).find(ev => ev.receiptId === incomingReceiptIdForEligibility)
    : undefined
  const isDuplicateReceiptForEligibility = Boolean(
    incomingReceiptIdForEligibility !== undefined
    && (
      prevAnchor.lastDispatchedReceiptId === incomingReceiptIdForEligibility
      || priorReceiptEventForEligibility !== undefined
    ),
  )

  const mergedConversionMeta = mergeConversionsWithConflictMeta(prevAnchor.conversions, params.observedConversions)
  const mergedConversions = mergedConversionMeta.map(entry => entry.merged)
  const mergeConflictByConvId = new Map(mergedConversionMeta.map(entry => [entry.merged.conversionId, entry]))
  const prevByConvId = new Map(prevAnchor.conversions.map(c => [c.conversionId, c]))
  const obsEligibilityByConvId = new Map((params.observedConversions ?? []).map(c => [c.conversionId, c]))
  const explicitConversionIdForEligibility = params.executedConversionId ?? params.dispatchReceipt?.conversionId
  const canCompleteSameStepUnattributedReceipt = Boolean(
    isDuplicateReceiptForEligibility
    && incomingReceiptIdForEligibility !== undefined
    && priorReceiptEventForEligibility !== undefined
    && priorReceiptEventForEligibility.outcome === 'succeeded'
    && priorReceiptEventForEligibility.timelineEpoch === state.timelineEpoch
    && priorReceiptEventForEligibility.stepIndex === params.stepIndex
    && priorReceiptEventForEligibility.attributedConversionId === undefined,
  )

  const orderedBeforeEntries = entriesOwnRecord(params.beforeChannels)
    .map(([channelId, beforeCh], fallbackIdx) => ({
      channelId,
      beforeCh,
      order: beforeCh.registrationOrder
        ?? getOwnRecordValue(state.channels, channelId)?.registrationOrder
        ?? (Number.MAX_SAFE_INTEGER - 1_000_000 + fallbackIdx),
      fallbackIdx,
    }))
    .sort((a, b) => a.order - b.order || a.fallbackIdx - b.fallbackIdx)
  const incomingTxFingerprint = computeAnchorTransactionFingerprint(
    orderedBeforeEntries,
    params.afterChannels,
    params.passiveDeltaByChannel,
    state.channels,
  )

  const preStepConversions: ResourceConversion[] = mergedConversions.map((mergedConv) => {
    if (mergedConv.repeatability !== 'limited')
      return mergedConv

    const mergeMeta = mergeConflictByConvId.get(mergedConv.conversionId)
    if (mergeMeta?.exceededMaxUses && mergedConv.maxUses !== undefined) {
      return {
        ...mergedConv,
        usedCount: mergedConv.maxUses,
      }
    }

    const txMatchForConv = matchSameStepAnchorTransaction({
      prevSuccessEvents: prevAnchor.successfulUseEvents ?? [],
      prevTransactionEvidences: prevAnchor.transactionEvidences,
      processedReceiptEvents: prevAnchor.processedReceiptEvents,
      timelineEpoch: state.timelineEpoch,
      stepIndex: params.stepIndex,
      incomingReceiptId: incomingReceiptIdForEligibility,
      targetConversionId: explicitConversionIdForEligibility ?? mergedConv.conversionId,
      incomingTxFingerprint,
    })
    const candidateEffectiveReceiptId = incomingReceiptIdForEligibility ?? txMatchForConv.inheritedReceiptId
    const canUpgradeSlotForConv = (!isDuplicateReceiptForEligibility || canCompleteSameStepUnattributedReceipt)
      && (
        txMatchForConv.matchedUnreceipted
        || (!txMatchForConv.hasSameStepEvent && !txMatchForConv.rejectedByFingerprint)
        || (canCompleteSameStepUnattributedReceipt && !txMatchForConv.rejectedByFingerprint)
      )

    const prevConv = prevByConvId.get(mergedConv.conversionId)
    const obsConv = obsEligibilityByConvId.get(mergedConv.conversionId)
    if (prevConv) {
      const simTx = computeLimitedConversionAfterTx({
        baseSeedConv: prevConv,
        mergedConv,
        obsConv,
        timelineEpoch: state.timelineEpoch,
        stepIndex: params.stepIndex,
        effectiveReceiptId: candidateEffectiveReceiptId,
        canUpgradeUnreceiptedSlot: canUpgradeSlotForConv,
        mode: 'attribute_or_upgrade',
      })
      return {
        ...mergedConv,
        usedCount: Math.max(0, simTx.rawUncappedPostUsed - 1),
      }
    }

    const mergedStepEvents = (mergedConv.usageEvents ?? []).filter(
      ev => ev.timelineEpoch === state.timelineEpoch && ev.stepIndex === params.stepIndex,
    )
    const hasUnreceiptedMergedStepEvent = mergedStepEvents.some(ev => ev.receiptId === undefined)
    const hasSameReceiptMergedStepEvent = candidateEffectiveReceiptId !== undefined
      && mergedStepEvents.some(ev => ev.receiptId === candidateEffectiveReceiptId)
    const canCreditSameTxPreStepSlot = candidateEffectiveReceiptId !== undefined
      ? (
          hasSameReceiptMergedStepEvent
          || (canUpgradeSlotForConv && hasUnreceiptedMergedStepEvent)
        )
      : (canUpgradeSlotForConv && hasUnreceiptedMergedStepEvent)

    const mergedEffectiveUsed = mergeMeta
      ? mergeMeta.rawUncappedUsedCount
      : Math.max(
          mergedConv.usedCount ?? 0,
          (mergedConv.baselineUsedCount ?? 0) + (mergedConv.usageEvents?.length ?? 0),
        )
    const preStepUsed = canCreditSameTxPreStepSlot
      ? Math.max(0, mergedEffectiveUsed - 1)
      : mergedEffectiveUsed
    return {
      ...mergedConv,
      usedCount: preStepUsed,
    }
  })

  const { verifiedDirectScope, executableCatalogOutputs } = collectExecutableAnchorCoverageIds(
    prevAnchor,
    preStepConversions,
    params.beforeChannels,
    state.fieldConversions,
    state.capabilityRequirements,
    state.thresholds,
    params.predicateCtx,
  )

  const hasExplicitAnchorScope = verifiedDirectScope.size > 0 || mergedConversions.length > 0
  const effectiveTestableScope = new Set<string>([
    ...verifiedDirectScope,
    ...executableCatalogOutputs,
  ])

  const netServiceDeltas = createNullProtoRecord<number>()
  const consumedDeltas = createNullProtoRecord<number>()
  const recoveredDirectChannelIds: string[] = []
  let hadTestableDeficit = false

  for (const { channelId, beforeCh } of orderedBeforeEntries) {
    if (!hasOwnRecordKey(params.afterChannels, channelId))
      continue
    const afterCh = getOwnRecordValue(params.afterChannels, channelId)
    if (!hasValidConsistentChannelIdentity(channelId, beforeCh, afterCh, state.channels))
      continue
    if (!beforeCh.estimate || !afterCh!.estimate)
      continue

    const passiveDelta = getOwnRecordValue(params.passiveDeltaByChannel, channelId) ?? 0
    const netDelta = afterCh!.estimate.lower - beforeCh.estimate.upper - passiveDelta
    setOwnRecordValue(netServiceDeltas, channelId, netDelta)

    const spent = (beforeCh.estimate.lower + passiveDelta) - afterCh!.estimate.upper
    if (spent > 0)
      setOwnRecordValue(consumedDeltas, channelId, spent)

    if (beforeCh.role === 'survival' || beforeCh.role === 'action' || isTerminalSurvivalChannel(beforeCh)) {
      const isNonAutoRefresh = beforeCh.refreshScope !== 'turn' && beforeCh.refreshScope !== 'encounter'
      const inTestableScope = hasExplicitAnchorScope
        ? effectiveTestableScope.has(channelId)
        : isNonAutoRefresh

      if (
        inTestableScope
        && (
          beforeCh.estimate.capacity === undefined
          || beforeCh.estimate.upper < beforeCh.estimate.capacity - epsilon
        )
      ) {
        hadTestableDeficit = true
      }

      const eligibleDirectFree = mergedConversions.length === 0
        ? (verifiedDirectScope.size > 0 ? verifiedDirectScope.has(channelId) : isNonAutoRefresh)
        : verifiedDirectScope.has(channelId)

      if (netDelta > epsilon && eligibleDirectFree && (isNonAutoRefresh || verifiedDirectScope.has(channelId)))
        recoveredDirectChannelIds.push(channelId)
    }
  }

  const anchorPreconditionsOk = arePredicatesVerified(prevAnchor.preconditions, params.predicateCtx)
  const explicitConversionId = params.executedConversionId ?? params.dispatchReceipt?.conversionId
  const allCatalogConsumedIds = new Set<string>()
  const minCatalogCostByChannel = new Map<string, number>()
  for (const c of mergedConversions) {
    const cCosts = aggregateResourceAmounts(c.consumes)
    const cProduces = aggregateResourceAmounts(c.produces)
    for (const [cId, grossAmt] of cCosts.entries()) {
      const netSpend = grossAmt - (cProduces.get(cId) ?? 0)
      if (netSpend > 0) {
        allCatalogConsumedIds.add(cId)
        const prevMin = minCatalogCostByChannel.get(cId)
        minCatalogCostByChannel.set(cId, prevMin === undefined ? netSpend : Math.min(prevMin, netSpend))
      }
    }
  }
  const getCatalogSpendDetectTol = (cId: string): number => {
    const minNetCost = minCatalogCostByChannel.get(cId)
    return minNetCost !== undefined && minNetCost > 0
      ? Math.min(epsilon, 0.25 * minNetCost)
      : epsilon
  }
  const anyCatalogCurrencySpent = [...allCatalogConsumedIds].some(
    cId => (getOwnRecordValue(consumedDeltas, cId) ?? 0) > getCatalogSpendDetectTol(cId),
  )

  const exactMatchingConversions = !anchorPreconditionsOk
    ? []
    : preStepConversions.filter((conv) => {
        if (!isConversionAffordable(conv, params.beforeChannels, params.predicateCtx))
          return false
        if (explicitConversionId && conv.conversionId !== explicitConversionId)
          return false
        if (conv.produces.length === 0)
          return false

        const aggCosts = aggregateResourceAmounts(conv.consumes)
        const aggProduces = aggregateResourceAmounts(conv.produces)
        let hasPositiveNetCost = false
        for (const [cId, grossAmt] of aggCosts.entries()) {
          if (grossAmt - (aggProduces.get(cId) ?? 0) > 0) {
            hasPositiveNetCost = true
            break
          }
        }
        if (!hasPositiveNetCost && anyCatalogCurrencySpent && !explicitConversionId)
          return false

        const checkedChannelIds = new Set<string>([
          ...aggCosts.keys(),
          ...aggProduces.keys(),
        ])

        for (const chId of checkedChannelIds) {
          if (
            !hasOwnRecordKey(params.beforeChannels, chId)
            || !hasOwnRecordKey(params.afterChannels, chId)
          ) {
            return false
          }
          const beforeCh = getOwnRecordValue(params.beforeChannels, chId)
          const afterCh = getOwnRecordValue(params.afterChannels, chId)
          if (!hasValidConsistentChannelIdentity(chId, beforeCh, afterCh, state.channels))
            return false
          const beforeEst = beforeCh.estimate
          const afterEst = afterCh!.estimate
          if (!beforeEst || !afterEst)
            return false

          const cost = aggCosts.get(chId) ?? 0
          const gain = aggProduces.get(chId) ?? 0
          const passive = getOwnRecordValue(params.passiveDeltaByChannel, chId) ?? 0
          const cap = beforeEst.capacity ?? afterEst.capacity

          const computeExpectedPost = (preVal: number): number => {
            const afterSpend = preVal - cost
            const afterGain = gain > 0 && cap !== undefined
              ? Math.min(cap, afterSpend + gain)
              : (afterSpend + gain)
            return afterGain + passive
          }

          const expectedMin = computeExpectedPost(beforeEst.lower)
          const expectedMax = computeExpectedPost(beforeEst.upper)

          const positiveMagnitudes = [
            cost,
            gain,
            Math.abs(cost - gain),
          ].filter(mag => mag > 0)
          const channelTol = positiveMagnitudes.length > 0
            ? Math.min(epsilon, 0.25 * Math.min(...positiveMagnitudes))
            : epsilon

          // Every realization `(x_before, x_after) in [b_L, b_U] x [a_L, a_U]` must satisfy
          // `|x_after - expectedPost(x_before)| <= channelTol` with `channelTol <= 0.25 * netCost`,
          // ruling out both wide intervals `[2, 10] -> [2, 8]` and fractional zero-spend `[2, 3] -> [2, 2]` on cost `0.5`!
          const strictlyDeterminesTransaction = afterEst.lower >= expectedMax - channelTol
            && afterEst.upper <= expectedMin + channelTol
          if (!strictlyDeterminesTransaction)
            return false

          if (cost > gain) {
            const netRequiredSpend = cost - gain
            const spendTol = Math.min(epsilon, 0.25 * netRequiredSpend)
            const guaranteedMinSpend = (beforeEst.lower + passive) - afterEst.upper
            if (guaranteedMinSpend <= 0 || guaranteedMinSpend < netRequiredSpend - spendTol)
              return false
          }
        }

        for (const [spentId, spentAmt] of entriesOwnRecord(consumedDeltas)) {
          const convNetSpendOnChannel = (aggCosts.get(spentId) ?? 0) - (aggProduces.get(spentId) ?? 0)
          if (
            allCatalogConsumedIds.has(spentId)
            && spentAmt > getCatalogSpendDetectTol(spentId)
            && convNetSpendOnChannel <= 0
            && !explicitConversionId
          ) {
            return false
          }
        }

        let hasPositiveVerifiedOutput = false
        for (const [prodId, prodAmt] of aggProduces.entries()) {
          if (prodAmt <= 0)
            continue
          const beforeEst = getOwnRecordValue(params.beforeChannels, prodId)!.estimate!
          const afterEst = getOwnRecordValue(params.afterChannels, prodId)!.estimate!
          const cost = aggCosts.get(prodId) ?? 0
          const cap = beforeEst.capacity ?? afterEst.capacity
          const txMaxNoPassive = cap !== undefined
            ? Math.min(cap, beforeEst.upper - cost + prodAmt)
            : (beforeEst.upper - cost + prodAmt)
          const netPositiveGainReq = Math.max(0, prodAmt - cost)
          const outTol = netPositiveGainReq > 0
            ? Math.min(epsilon, 0.25 * netPositiveGainReq)
            : epsilon
          const passive = getOwnRecordValue(params.passiveDeltaByChannel, prodId) ?? 0
          const netObservedGain = afterEst.lower - beforeEst.upper - passive
          if (netObservedGain > outTol && txMaxNoPassive > beforeEst.upper + outTol)
            hasPositiveVerifiedOutput = true
        }

        return hasPositiveVerifiedOutput
      })

  const unambiguousAttributedConversion = exactMatchingConversions.length === 1
    ? exactMatchingConversions[0]
    : undefined

  const hadVerifiedTradeConversion = exactMatchingConversions.length > 0
  const hadDirectFreeRecovery = anchorPreconditionsOk
    && !anyCatalogCurrencySpent
    && recoveredDirectChannelIds.length > 0
  const nextRefs = mergeEvidenceRefs(prevAnchor.evidenceRefs, params.evidenceRef)
  const incomingReceiptId = params.dispatchReceipt?.receiptId
  const priorMatchingReceiptEvent = incomingReceiptId !== undefined
    ? (prevAnchor.processedReceiptEvents ?? []).find(ev => ev.receiptId === incomingReceiptId)
    : undefined
  const isDuplicateReceipt = Boolean(
    incomingReceiptId !== undefined
    && (
      prevAnchor.lastDispatchedReceiptId === incomingReceiptId
      || priorMatchingReceiptEvent !== undefined
    ),
  )

  // `P1-10-A` & `P1-10-B`: Handle duplicate/already-consumed receipts BEFORE any verification tier
  // migration so replaying an old successful receipt NEVER resurrects a `stale` anchor or increments
  // `anchor.successfulUses`. Allow same-`(timelineEpoch, stepIndex, receiptId)` conversion-attribution
  // completion ONLY when the initial receipt entry had `attributedConversionId === undefined` and this
  // call supplies an unambiguous verified conversion attribution, updating ONLY item usage without
  // mutating `verification` or `successfulUses`.
  if (isDuplicateReceipt) {
    const canCompleteSameStepReceiptAttribution = Boolean(
      incomingReceiptId !== undefined
      && priorMatchingReceiptEvent !== undefined
      && priorMatchingReceiptEvent.outcome === 'succeeded'
      && priorMatchingReceiptEvent.timelineEpoch === state.timelineEpoch
      && priorMatchingReceiptEvent.stepIndex === params.stepIndex
      && priorMatchingReceiptEvent.attributedConversionId === undefined
      && unambiguousAttributedConversion !== undefined
      && hadVerifiedTradeConversion,
    )

    if (canCompleteSameStepReceiptAttribution && unambiguousAttributedConversion && incomingReceiptId !== undefined) {
      const prevAttributedConv = prevByConvId.get(unambiguousAttributedConversion.conversionId)
      const obsByConvId = new Map((params.observedConversions ?? []).map(c => [c.conversionId, c]))
      const completionTxMatch = matchSameStepAnchorTransaction({
        prevSuccessEvents: prevAnchor.successfulUseEvents ?? [],
        prevTransactionEvidences: prevAnchor.transactionEvidences,
        processedReceiptEvents: prevAnchor.processedReceiptEvents,
        timelineEpoch: state.timelineEpoch,
        stepIndex: params.stepIndex,
        incomingReceiptId,
        targetConversionId: unambiguousAttributedConversion.conversionId,
        incomingTxFingerprint,
      })
      const completedConversions = mergedConversions.map((conv) => {
        if (
          conv.conversionId === unambiguousAttributedConversion.conversionId
          && conv.repeatability === 'limited'
        ) {
          const baseSeedConv = prevAttributedConv ?? conv
          const res = computeLimitedConversionAfterTx({
            baseSeedConv,
            mergedConv: conv,
            obsConv: obsByConvId.get(conv.conversionId),
            timelineEpoch: state.timelineEpoch,
            stepIndex: params.stepIndex,
            effectiveReceiptId: incomingReceiptId,
            canUpgradeUnreceiptedSlot: !completionTxMatch.rejectedByFingerprint,
            mode: 'attribute_or_upgrade',
          })
          if (res.noChange || res.exceededMaxUses)
            return sanitizeSingleConversionLedgerAgainstMaxUses(conv, baseSeedConv)
          return res.candidateConv
        }
        return sanitizeSingleConversionLedgerAgainstMaxUses(conv, prevByConvId.get(conv.conversionId))
      })

      const nextCatalogCoveredSet = new Set<string>(prevAnchor.verifiedCatalogCoveredChannelIds ?? [])
      for (const prod of unambiguousAttributedConversion.produces) {
        if (prod.amount <= 0)
          continue
        const prodCh = getOwnRecordValue(params.afterChannels, prod.channelId)
          ?? getOwnRecordValue(state.channels, prod.channelId)
        if (prodCh && (prodCh.role === 'survival' || prodCh.role === 'action' || isTerminalSurvivalChannel(prodCh)))
          nextCatalogCoveredSet.add(prod.channelId)
      }

      const updatedReceiptEvents = (prevAnchor.processedReceiptEvents ?? []).map(ev =>
        ev.receiptId === incomingReceiptId
          ? { ...structuredClone(ev), attributedConversionId: unambiguousAttributedConversion.conversionId }
          : structuredClone(ev),
      )
      const updatedSuccessEvents = prevAnchor.successfulUseEvents
        ? prevAnchor.successfulUseEvents.map(ev =>
            ev.receiptId === incomingReceiptId && ev.conversionId === undefined
              ? { ...structuredClone(ev), conversionId: unambiguousAttributedConversion.conversionId }
              : structuredClone(ev),
          )
        : undefined
      const updatedTransactionEvidences = prevAnchor.transactionEvidences
        ? prevAnchor.transactionEvidences.map(te =>
            te.receiptId === incomingReceiptId && te.conversionId === undefined
              ? { ...structuredClone(te), conversionId: unambiguousAttributedConversion.conversionId }
              : structuredClone(te),
          )
        : undefined

      const completedOnSameStep: VerifiedServiceAnchor = {
        ...structuredClone(prevAnchor),
        conversions: enforceConversionLedgerInvariants(completedConversions, prevAnchor.conversions),
        ...(nextCatalogCoveredSet.size > 0
          ? { verifiedCatalogCoveredChannelIds: [...nextCatalogCoveredSet] }
          : {}),
        processedReceiptEvents: updatedReceiptEvents,
        ...(updatedSuccessEvents ? { successfulUseEvents: updatedSuccessEvents } : {}),
        ...(updatedTransactionEvidences ? { transactionEvidences: updatedTransactionEvidences } : {}),
        evidenceRefs: nextRefs,
      }
      const nextAnchors = cloneToNullProtoRecord(normalizedBaseAnchors)
      setOwnRecordValue(nextAnchors, completedOnSameStep.anchorId, completedOnSameStep)
      const completionOutcome: ServiceAdjudicationOutcome = prevAnchor.verification === 'exhausted'
        ? 'effect_verified_and_exhausted'
        : 'effect_verified'
      return {
        state: {
          ...state,
          anchors: nextAnchors,
        },
        anchor: completedOnSameStep,
        outcome: completionOutcome,
        netServiceDeltas,
      }
    }

    const preservedOnReplay: VerifiedServiceAnchor = {
      ...structuredClone(prevAnchor),
      conversions: enforceConversionLedgerInvariants(mergedConversions, prevAnchor.conversions),
      evidenceRefs: nextRefs,
    }
    const nextAnchors = cloneToNullProtoRecord(normalizedBaseAnchors)
    setOwnRecordValue(nextAnchors, preservedOnReplay.anchorId, preservedOnReplay)
    const replayOutcome: ServiceAdjudicationOutcome = priorMatchingReceiptEvent?.outcome === 'failed'
      ? 'failed_no_recovery'
      : (prevAnchor.verification === 'exhausted' ? 'effect_verified_and_exhausted' : 'effect_verified')
    return {
      state: {
        ...state,
        anchors: nextAnchors,
      },
      anchor: preservedOnReplay,
      outcome: replayOutcome,
      netServiceDeltas,
    }
  }

  if (hadDirectFreeRecovery || hadVerifiedTradeConversion) {
    const prevAttributedConv = unambiguousAttributedConversion
      ? prevByConvId.get(unambiguousAttributedConversion.conversionId)
      : undefined
    const prevSuccessEvents = prevAnchor.successfulUseEvents
      ? structuredClone(prevAnchor.successfulUseEvents)
      : []
    const prevSuccessBase = prevAnchor.baselineSuccessfulUses
      ?? Math.max(0, prevAnchor.successfulUses - prevSuccessEvents.length)

    const prevTransactionEvidences = prevAnchor.transactionEvidences
      ? structuredClone(prevAnchor.transactionEvidences)
      : []

    // `P1-10-A` & `P1-02`: Use the exact same conversion- and fingerprint-compatible
    // `matchSameStepAnchorTransaction` matcher as pre-step eligibility! Existing step events bound to
    // a different `conversionId` (`twin_1 !== twin_2`) OR a distinct consecutive transition fingerprint
    // (`10->8, 20->50` vs `8->6, 50->80`) are strictly excluded so consecutive same-step purchases
    // record independent transactions (`successfulUses = 2, usedCount = 2`), while identical-transition
    // late receipt completions still upgrade in-place!
    const commitTxMatch = matchSameStepAnchorTransaction({
      prevSuccessEvents,
      prevTransactionEvidences,
      processedReceiptEvents: prevAnchor.processedReceiptEvents,
      timelineEpoch: state.timelineEpoch,
      stepIndex: params.stepIndex,
      incomingReceiptId,
      targetConversionId: unambiguousAttributedConversion?.conversionId ?? explicitConversionId,
      incomingTxFingerprint,
    })
    const matchingExistingStepEventIdx = commitTxMatch.matchedIndex
    const inheritedStepReceiptId = commitTxMatch.inheritedReceiptId
    const effectiveTxReceiptId = incomingReceiptId ?? inheritedStepReceiptId

    const legacyUnloggedSameStepDuplicate = prevSuccessEvents.length === 0
      && prevAnchor.successfulUses > 0
      && prevAnchor.lastSuccessfulUseEpoch === state.timelineEpoch
      && prevAnchor.lastSuccessfulUseStep === params.stepIndex
      && (incomingReceiptId === undefined || prevAnchor.lastDispatchedReceiptId === undefined)

    const unreceiptedAmbiguousSameStepSlot = incomingReceiptId === undefined
      && commitTxMatch.ambiguous

    const anchorAlreadyAttributedSuccess = matchingExistingStepEventIdx >= 0
      || unreceiptedAmbiguousSameStepSlot
      || legacyUnloggedSameStepDuplicate

    const existingStepAttributedConvId = matchingExistingStepEventIdx >= 0
      ? prevSuccessEvents[matchingExistingStepEventIdx]!.conversionId
      : undefined

    const commitFpLookup = buildSuccessEventFingerprintLookup(prevSuccessEvents, prevTransactionEvidences)
    const nextSuccessEvents: AnchorUseAttributionEvent[] = [...prevSuccessEvents]
    const nextTransactionEvidences: AnchorTransactionEvidence[] = [...prevTransactionEvidences]
    if (matchingExistingStepEventIdx >= 0) {
      const targetEv = nextSuccessEvents[matchingExistingStepEventIdx]!
      nextSuccessEvents[matchingExistingStepEventIdx] = {
        ...targetEv,
        ...(targetEv.receiptId === undefined && effectiveTxReceiptId !== undefined
          ? { receiptId: effectiveTxReceiptId }
          : {}),
        ...(targetEv.conversionId === undefined && unambiguousAttributedConversion
          ? { conversionId: unambiguousAttributedConversion.conversionId }
          : {}),
      }
      const matchedFpEntry = commitFpLookup.get(matchingExistingStepEventIdx)
      if (matchedFpEntry !== undefined) {
        const targetTe = nextTransactionEvidences[matchedFpEntry.evidenceIndex]!
        nextTransactionEvidences[matchedFpEntry.evidenceIndex] = {
          ...targetTe,
          ...(targetTe.receiptId === undefined && effectiveTxReceiptId !== undefined
            ? { receiptId: effectiveTxReceiptId }
            : {}),
          ...(targetTe.conversionId === undefined && unambiguousAttributedConversion
            ? { conversionId: unambiguousAttributedConversion.conversionId }
            : {}),
        }
      }
    }
    else if (!anchorAlreadyAttributedSuccess) {
      nextSuccessEvents.push({
        timelineEpoch: state.timelineEpoch,
        stepIndex: params.stepIndex,
        ...(effectiveTxReceiptId !== undefined ? { receiptId: effectiveTxReceiptId } : {}),
        ...(unambiguousAttributedConversion
          ? { conversionId: unambiguousAttributedConversion.conversionId }
          : {}),
      })
      if (incomingTxFingerprint !== undefined) {
        nextTransactionEvidences.push({
          timelineEpoch: state.timelineEpoch,
          stepIndex: params.stepIndex,
          ...(effectiveTxReceiptId !== undefined ? { receiptId: effectiveTxReceiptId } : {}),
          ...(unambiguousAttributedConversion
            ? { conversionId: unambiguousAttributedConversion.conversionId }
            : {}),
          transitionFingerprint: incomingTxFingerprint,
        })
      }
    }

    const nextSuccessfulUses = anchorAlreadyAttributedSuccess
      ? prevAnchor.successfulUses
      : Math.max(prevAnchor.successfulUses + 1, prevSuccessBase + nextSuccessEvents.length)

    const canAttributeConversionNow = !unreceiptedAmbiguousSameStepSlot
      && (!anchorAlreadyAttributedSuccess || existingStepAttributedConvId === undefined)

    // `P1-10-A` & `P1-02`: Even when `existingStepAttributedConvId` was already set by an earlier
    // unreceipted call on `(epoch, step)` (`Call 1: no receipt, twin_1 -> usedCount = 1`), if `Call 2`
    // supplies the late receipt `R1` for that SAME transaction (`matchingExistingStepEventIdx >= 0`),
    // bind `receiptId: R1` onto `twin_1`'s unreceipted `ConversionUsageEvent` in-place (`usedCount = 1`).
    const receiptUpgradeTargetConvId = anchorAlreadyAttributedSuccess
      && effectiveTxReceiptId !== undefined
      && existingStepAttributedConvId !== undefined
      && (
        !unambiguousAttributedConversion
        || unambiguousAttributedConversion.conversionId === existingStepAttributedConvId
      )
      ? existingStepAttributedConvId
      : undefined

    const canUpgradeUnreceiptedSlotInCommit = commitTxMatch.matchedUnreceipted
      || (!commitTxMatch.hasSameStepEvent && !commitTxMatch.rejectedByFingerprint)

    const obsByConvId = new Map((params.observedConversions ?? []).map(c => [c.conversionId, c]))
    const updatedConversions = mergedConversions.map((conv) => {
      if (
        receiptUpgradeTargetConvId !== undefined
        && effectiveTxReceiptId !== undefined
        && conv.conversionId === receiptUpgradeTargetConvId
        && conv.repeatability === 'limited'
      ) {
        const baseSeedConv = prevByConvId.get(conv.conversionId) ?? conv
        const res = computeLimitedConversionAfterTx({
          baseSeedConv,
          mergedConv: conv,
          obsConv: obsByConvId.get(conv.conversionId),
          timelineEpoch: state.timelineEpoch,
          stepIndex: params.stepIndex,
          effectiveReceiptId: effectiveTxReceiptId,
          canUpgradeUnreceiptedSlot: true,
          mode: 'upgrade_only',
        })
        if (res.noChange || res.exceededMaxUses)
          return sanitizeSingleConversionLedgerAgainstMaxUses(conv, baseSeedConv)
        return res.candidateConv
      }

      if (
        canAttributeConversionNow
        && unambiguousAttributedConversion
        && conv.conversionId === unambiguousAttributedConversion.conversionId
        && conv.repeatability === 'limited'
      ) {
        const mergeMeta = mergeConflictByConvId.get(conv.conversionId)
        if (mergeMeta?.exceededMaxUses)
          return sanitizeSingleConversionLedgerAgainstMaxUses(conv, prevByConvId.get(conv.conversionId))

        const baseSeedConv = prevAttributedConv ?? conv
        const res = computeLimitedConversionAfterTx({
          baseSeedConv,
          mergedConv: conv,
          obsConv: obsByConvId.get(conv.conversionId),
          timelineEpoch: state.timelineEpoch,
          stepIndex: params.stepIndex,
          effectiveReceiptId: effectiveTxReceiptId,
          canUpgradeUnreceiptedSlot: canUpgradeUnreceiptedSlotInCommit,
          mode: 'attribute_or_upgrade',
        })
        if (res.noChange || res.exceededMaxUses)
          return sanitizeSingleConversionLedgerAgainstMaxUses(conv, baseSeedConv)
        return res.candidateConv
      }
      return sanitizeSingleConversionLedgerAgainstMaxUses(conv, prevByConvId.get(conv.conversionId))
    })

    const nextDirectCoveredSet = new Set<string>(prevAnchor.verifiedCoveredChannelIds ?? [])
    if (hadDirectFreeRecovery) {
      for (const chId of recoveredDirectChannelIds)
        nextDirectCoveredSet.add(chId)
    }

    const nextCatalogCoveredSet = new Set<string>(prevAnchor.verifiedCatalogCoveredChannelIds ?? [])
    if (unambiguousAttributedConversion) {
      for (const prod of unambiguousAttributedConversion.produces) {
        if (prod.amount <= 0)
          continue
        const prodCh = getOwnRecordValue(params.afterChannels, prod.channelId)
          ?? getOwnRecordValue(state.channels, prod.channelId)
        if (prodCh && (prodCh.role === 'survival' || prodCh.role === 'action' || isTerminalSurvivalChannel(prodCh)))
          nextCatalogCoveredSet.add(prod.channelId)
      }
    }

    const committedConversions = enforceConversionLedgerInvariants(updatedConversions, prevAnchor.conversions)
    const allCatalogConversionsSpent = committedConversions.length > 0
      && nextDirectCoveredSet.size === 0
      && committedConversions.every(c => !hasRemainingConversionUses(c))

    const isExhausted = prevAnchor.availability === 'single_use' || allCatalogConversionsSpent
    const effectiveReceiptAttributedConvId = unambiguousAttributedConversion?.conversionId
      ?? receiptUpgradeTargetConvId
    const baseReceiptEvents: ProcessedServiceReceiptEvent[] = prevAnchor.processedReceiptEvents
      ? prevAnchor.processedReceiptEvents.map((ev) => {
          if (
            incomingReceiptId === undefined
            && inheritedStepReceiptId !== undefined
            && effectiveReceiptAttributedConvId !== undefined
            && ev.receiptId === inheritedStepReceiptId
            && ev.timelineEpoch === state.timelineEpoch
            && ev.stepIndex === params.stepIndex
            && ev.attributedConversionId === undefined
          ) {
            return {
              ...structuredClone(ev),
              attributedConversionId: effectiveReceiptAttributedConvId,
            }
          }
          return structuredClone(ev)
        })
      : []
    const nextReceiptEvents: ProcessedServiceReceiptEvent[] = [
      ...baseReceiptEvents,
      ...(incomingReceiptId !== undefined
        ? [{
            receiptId: incomingReceiptId,
            timelineEpoch: state.timelineEpoch,
            stepIndex: params.stepIndex,
            outcome: 'succeeded' as const,
            ...(effectiveReceiptAttributedConvId !== undefined
              ? { attributedConversionId: effectiveReceiptAttributedConvId }
              : {}),
          }]
        : []),
    ]
    const nextAnchor: VerifiedServiceAnchor = {
      ...structuredClone(prevAnchor),
      verification: isExhausted ? 'exhausted' : 'effect_verified',
      conversions: committedConversions,
      ...(nextDirectCoveredSet.size > 0
        ? { verifiedCoveredChannelIds: [...nextDirectCoveredSet] }
        : {}),
      ...(nextCatalogCoveredSet.size > 0
        ? { verifiedCatalogCoveredChannelIds: [...nextCatalogCoveredSet] }
        : {}),
      ...(isExhausted
        ? {
            consumedInTimelineEpoch: prevAnchor.consumedInTimelineEpoch ?? state.timelineEpoch,
            consumedAtStep: prevAnchor.consumedAtStep ?? params.stepIndex,
          }
        : {}),
      lastSuccessfulUseEpoch: anchorAlreadyAttributedSuccess
        ? (prevAnchor.lastSuccessfulUseEpoch ?? state.timelineEpoch)
        : state.timelineEpoch,
      lastSuccessfulUseStep: anchorAlreadyAttributedSuccess
        ? (prevAnchor.lastSuccessfulUseStep ?? params.stepIndex)
        : params.stepIndex,
      ...(incomingReceiptId !== undefined
        ? { lastDispatchedReceiptId: incomingReceiptId }
        : (prevAnchor.lastDispatchedReceiptId !== undefined
            ? { lastDispatchedReceiptId: prevAnchor.lastDispatchedReceiptId }
            : {})),
      ...(nextReceiptEvents.length > 0 ? { processedReceiptEvents: nextReceiptEvents } : {}),
      ...(nextSuccessEvents.length > 0 ? { successfulUseEvents: nextSuccessEvents } : {}),
      ...(nextTransactionEvidences.length > 0 ? { transactionEvidences: nextTransactionEvidences } : {}),
      baselineSuccessfulUses: prevSuccessBase,
      successfulUses: nextSuccessfulUses,
      lastVerifiedAt: anchorAlreadyAttributedSuccess ? prevAnchor.lastVerifiedAt : params.stepIndex,
      evidenceRefs: nextRefs,
    }

    const nextAnchors = cloneToNullProtoRecord(normalizedBaseAnchors)
    setOwnRecordValue(nextAnchors, nextAnchor.anchorId, nextAnchor)

    return {
      state: {
        ...state,
        lastUpdatedAtStep: Math.max(state.lastUpdatedAtStep, params.stepIndex),
        anchors: nextAnchors,
      },
      anchor: nextAnchor,
      outcome: isExhausted ? 'effect_verified_and_exhausted' : 'effect_verified',
      netServiceDeltas,
    }
  }

  const safeMergedConversions = enforceConversionLedgerInvariants(mergedConversions, prevAnchor.conversions)

  if (!hadTestableDeficit && !params.interfaceOpened) {
    const preservedAnchor: VerifiedServiceAnchor = {
      ...structuredClone(prevAnchor),
      conversions: safeMergedConversions,
      evidenceRefs: nextRefs,
    }
    const nextAnchors = cloneToNullProtoRecord(normalizedBaseAnchors)
    setOwnRecordValue(nextAnchors, preservedAnchor.anchorId, preservedAnchor)
    return {
      state: {
        ...state,
        anchors: nextAnchors,
      },
      anchor: preservedAnchor,
      outcome: 'inconclusive_at_full_capacity',
      netServiceDeltas,
    }
  }

  if (params.interfaceOpened) {
    const nextVerification = prevAnchor.verification === 'candidate'
      ? 'interface_verified'
      : prevAnchor.verification
    const interfaceAnchor: VerifiedServiceAnchor = {
      ...structuredClone(prevAnchor),
      verification: nextVerification,
      conversions: safeMergedConversions,
      lastVerifiedAt: params.stepIndex,
      evidenceRefs: nextRefs,
    }
    const nextAnchors = cloneToNullProtoRecord(normalizedBaseAnchors)
    setOwnRecordValue(nextAnchors, interfaceAnchor.anchorId, interfaceAnchor)
    return {
      state: {
        ...state,
        anchors: nextAnchors,
      },
      anchor: interfaceAnchor,
      outcome: !hadTestableDeficit ? 'inconclusive_at_full_capacity' : 'interface_verified',
      netServiceDeltas,
    }
  }

  const prevFailEvents = prevAnchor.failedUseEvents
    ? structuredClone(prevAnchor.failedUseEvents)
    : []
  const prevFailBase = prevAnchor.baselineFailedUses
    ?? Math.max(0, prevAnchor.failedUses - prevFailEvents.length)
  const nextFailEvents: AnchorUseAttributionEvent[] = [
    ...prevFailEvents,
    {
      timelineEpoch: state.timelineEpoch,
      stepIndex: params.stepIndex,
      ...(incomingReceiptId !== undefined ? { receiptId: incomingReceiptId } : {}),
    },
  ]
  const nextFailedUses = Math.max(prevAnchor.failedUses + 1, prevFailBase + nextFailEvents.length)
  const becameExhausted = prevAnchor.availability === 'single_use' && prevAnchor.successfulUses > 0
  const nextVerification = becameExhausted
    ? 'exhausted'
    : (nextFailedUses >= 2 || prevAnchor.availability === 'conditional'
        ? 'stale'
        : prevAnchor.verification)
  const nextFailedReceiptEvents: ProcessedServiceReceiptEvent[] = [
    ...(prevAnchor.processedReceiptEvents ? structuredClone(prevAnchor.processedReceiptEvents) : []),
    ...(incomingReceiptId !== undefined
      ? [{
          receiptId: incomingReceiptId,
          timelineEpoch: state.timelineEpoch,
          stepIndex: params.stepIndex,
          outcome: 'failed' as const,
        }]
      : []),
  ]

  const failedAnchor: VerifiedServiceAnchor = {
    ...structuredClone(prevAnchor),
    verification: nextVerification,
    conversions: safeMergedConversions,
    ...(becameExhausted
      ? {
          consumedInTimelineEpoch: prevAnchor.consumedInTimelineEpoch ?? state.timelineEpoch,
          consumedAtStep: prevAnchor.consumedAtStep ?? params.stepIndex,
        }
      : {}),
    ...(incomingReceiptId !== undefined
      ? { lastDispatchedReceiptId: incomingReceiptId }
      : (prevAnchor.lastDispatchedReceiptId !== undefined
          ? { lastDispatchedReceiptId: prevAnchor.lastDispatchedReceiptId }
          : {})),
    ...(nextFailedReceiptEvents.length > 0 ? { processedReceiptEvents: nextFailedReceiptEvents } : {}),
    ...(nextFailEvents.length > 0 ? { failedUseEvents: nextFailEvents } : {}),
    baselineFailedUses: prevFailBase,
    failedUses: nextFailedUses,
    evidenceRefs: nextRefs,
  }

  const nextAnchors = cloneToNullProtoRecord(normalizedBaseAnchors)
  setOwnRecordValue(nextAnchors, failedAnchor.anchorId, failedAnchor)

  return {
    state: {
      ...state,
      anchors: nextAnchors,
    },
    anchor: failedAnchor,
    outcome: 'failed_no_recovery',
    netServiceDeltas,
  }
}

type EdgeVerificationStatus
  = | 'verified_traversable'
    | 'unverified_arrival'
    | 'pending_preconditions'
    | 'blocked_preconditions'

function classifyEdgeVerification(
  edge: RouteEdgeEvidence,
  predicateCtx?: SemanticPredicateContext,
): EdgeVerificationStatus {
  if (edge.successfulArrivalCount < 1)
    return 'unverified_arrival'
  if (edge.prerequisites.length === 0)
    return 'verified_traversable'
  if (!predicateCtx)
    return 'pending_preconditions'
  const allOk = edge.prerequisites.every(pred => evaluateSemanticPredicate(pred, predicateCtx).satisfied)
  return allOk ? 'verified_traversable' : 'blocked_preconditions'
}

interface CriticalChannelCatalog {
  registeredCriticalChannels: ResourceChannel[]
  estimatedCriticalChannels: ResourceChannel[]
  missingEstimateChannelIds: string[]
}

function inspectCriticalChannels(
  state: HomeostaticLogisticsState,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
): CriticalChannelCatalog {
  const requiredInGroups = new Set<string>()
  for (const req of capabilityRequirements) {
    for (const chId of req.channelIds)
      requiredInGroups.add(chId)
  }

  const registered: ResourceChannel[] = []
  const estimated: ResourceChannel[] = []
  const missingIds = new Set<string>()

  for (const ch of getOrderedChannels(state.channels)) {
    if (!isRegisteredCrossMapCriticalChannel(ch, capabilityRequirements))
      continue
    registered.push(ch)
    if (ch.estimate) {
      estimated.push(ch)
    }
    else if (!requiredInGroups.has(ch.channelId)) {
      missingIds.add(ch.channelId)
    }
  }

  for (const req of capabilityRequirements) {
    let availableEstimatedCount = 0
    const missingInGroup: string[] = []
    for (const chId of req.channelIds) {
      const ch = getOwnRecordValue(state.channels, chId)
      if (ch?.estimate)
        availableEstimatedCount += 1
      else
        missingInGroup.push(chId)
    }
    if (availableEstimatedCount < req.minSatisfiedCount) {
      for (const mId of missingInGroup)
        missingIds.add(mId)
    }
  }

  return {
    registeredCriticalChannels: registered,
    estimatedCriticalChannels: estimated,
    missingEstimateChannelIds: [...missingIds],
  }
}

function identifyDeficitChannelIds(
  state: HomeostaticLogisticsState,
  criticalChannels: readonly ResourceChannel[],
  capabilityRequirements: readonly CapabilityGroupRequirement[],
): {
  urgentDeficitIds: string[]
  subCapacityDeficitIds: string[]
} {
  const requiredInGroups = new Set<string>()
  for (const req of capabilityRequirements) {
    for (const chId of req.channelIds)
      requiredInGroups.add(chId)
  }

  const satisfiedGroups = new Set<string>()
  for (const req of capabilityRequirements) {
    let healthyCount = 0
    for (const chId of req.channelIds) {
      const ch = getOwnRecordValue(state.channels, chId)
      if (!ch?.estimate)
        continue
      const reserve = getChannelSafetyReserve(ch, state.thresholds)
      const scale = getChannelScale(ch)
      if ((ch.estimate.lower - reserve) / scale > state.thresholds.exitThresholdH)
        healthyCount += 1
    }
    if (healthyCount >= req.minSatisfiedCount)
      satisfiedGroups.add(req.groupId)
  }

  const belongsToUnsatisfiedGroup = (channelId: string): boolean => {
    for (const req of capabilityRequirements) {
      if (req.channelIds.includes(channelId) && !satisfiedGroups.has(req.groupId))
        return true
    }
    return false
  }

  const urgent: string[] = []
  const subCap: string[] = []
  for (const ch of criticalChannels) {
    if (!ch.estimate) {
      if (!requiredInGroups.has(ch.channelId) || belongsToUnsatisfiedGroup(ch.channelId)) {
        urgent.push(ch.channelId)
        subCap.push(ch.channelId)
      }
      continue
    }
    const reserve = getChannelSafetyReserve(ch, state.thresholds)
    const scale = getChannelScale(ch)
    const cap = ch.estimate.capacity
    const normMargin = (ch.estimate.lower - reserve) / scale
    if (
      normMargin <= state.thresholds.exitThresholdH
      && (!requiredInGroups.has(ch.channelId) || belongsToUnsatisfiedGroup(ch.channelId))
    ) {
      urgent.push(ch.channelId)
    }
    if (
      normMargin <= state.thresholds.exitThresholdH
      || (cap !== undefined && ch.estimate.lower < cap - state.thresholds.causalVerificationEpsilon)
    ) {
      subCap.push(ch.channelId)
    }
  }
  return {
    urgentDeficitIds: urgent,
    subCapacityDeficitIds: subCap,
  }
}

export function analyzeDirectedSccTopology(
  state: HomeostaticLogisticsState,
  options: {
    deficitChannelIds?: readonly string[]
    predicateCtx?: SemanticPredicateContext
  } = {},
): DirectedGraphSccSummary {
  const verifiedEdges: Array<[string, RouteEdgeEvidence]> = []
  const nodeSet = new Set<string>()

  for (const rawEdge of getOrderedRouteEdges(state.routeEdges)) {
    const edge = normalizeRouteEdgeEvidence(rawEdge, state.channels)
    if (classifyEdgeVerification(edge, options.predicateCtx) !== 'verified_traversable')
      continue
    const key = makeRouteEdgeKey(
      edge.fromNode,
      edge.actionSignature,
      edge.toNode,
      edge.contextKey,
      edge.implicitContextKey,
    )
    verifiedEdges.push([key, edge])
    nodeSet.add(edge.fromNode)
    nodeSet.add(edge.toNode)
  }

  const serviceableAnchorNodes = new Set<string>()
  for (const anchor of getOrderedAnchors(state.anchors)) {
    const nodeId = getAnchorNodeId(anchor)
    if (!nodeId)
      continue
    nodeSet.add(nodeId)
    if (isAnchorServiceableForDeficit(anchor, state, options.deficitChannelIds, options.predicateCtx))
      serviceableAnchorNodes.add(nodeId)
  }

  const orderedNodes = [...nodeSet]
  const adjacency = new Map<string, string[]>()
  const reverseAdjacency = new Map<string, string[]>()
  for (const node of orderedNodes) {
    adjacency.set(node, [])
    reverseAdjacency.set(node, [])
  }
  for (const [, edge] of verifiedEdges) {
    adjacency.get(edge.fromNode)!.push(edge.toNode)
    reverseAdjacency.get(edge.toNode)!.push(edge.fromNode)
  }

  let currentIndex = 0
  const indexByNode = new Map<string, number>()
  const lowlinkByNode = new Map<string, number>()
  const onStack = new Set<string>()
  const stack: string[] = []
  const components: string[][] = []
  const componentByNode = createNullProtoRecord<number>()

  const strongConnect = (vNode: string): void => {
    indexByNode.set(vNode, currentIndex)
    lowlinkByNode.set(vNode, currentIndex)
    currentIndex += 1
    stack.push(vNode)
    onStack.add(vNode)

    for (const wNode of adjacency.get(vNode) ?? []) {
      if (!indexByNode.has(wNode)) {
        strongConnect(wNode)
        lowlinkByNode.set(vNode, Math.min(lowlinkByNode.get(vNode)!, lowlinkByNode.get(wNode)!))
      }
      else if (onStack.has(wNode)) {
        lowlinkByNode.set(vNode, Math.min(lowlinkByNode.get(vNode)!, indexByNode.get(wNode)!))
      }
    }

    if (lowlinkByNode.get(vNode) === indexByNode.get(vNode)) {
      const compIndex = components.length
      const memberNodes: string[] = []
      while (stack.length > 0) {
        const popped = stack.pop()!
        onStack.delete(popped)
        memberNodes.push(popped)
        setOwnRecordValue(componentByNode, popped, compIndex)
        if (popped === vNode)
          break
      }
      memberNodes.reverse()
      components.push(memberNodes)
    }
  }

  for (const node of orderedNodes) {
    if (!indexByNode.has(node))
      strongConnect(node)
  }

  const canReachServiceAnchor = new Set<string>(serviceableAnchorNodes)
  const bfsQueue = [...serviceableAnchorNodes]
  while (bfsQueue.length > 0) {
    const curr = bfsQueue.shift()!
    for (const pred of reverseAdjacency.get(curr) ?? []) {
      if (!canReachServiceAnchor.has(pred)) {
        canReachServiceAnchor.add(pred)
        bfsQueue.push(pred)
      }
    }
  }

  const crossComponentEdges: DirectedSccEdgeDiagnostic[] = []
  for (const [edgeKey, edge] of verifiedEdges) {
    const fromComp = getOwnRecordValue(componentByNode, edge.fromNode)!
    const toComp = getOwnRecordValue(componentByNode, edge.toNode)!
    if (fromComp !== toComp) {
      crossComponentEdges.push({
        edgeKey,
        fromNode: edge.fromNode,
        toNode: edge.toNode,
        actionSignature: edge.actionSignature,
        fromComponent: fromComp,
        toComponent: toComp,
        reverseReachability: edge.reverseReachability,
        losesReachableServiceAnchor:
          canReachServiceAnchor.has(edge.fromNode) && !canReachServiceAnchor.has(edge.toNode),
      })
    }
  }

  return {
    componentByNode,
    components,
    crossComponentEdges,
  }
}

/**
 * Converts `alpha` into an exact `BigInt` rational `(num, den)`:
 * - When `rationalOverride` (`{ numerator, denominator }`) is explicitly configured, uses that exact rational directly.
 * - Otherwise extracts the exact IEEE-754 binary64 half-ULP lower rounding boundary
 *   `f_low(f) = f - 0.5 * ulp^-(f)` directly from the raw 64-bit float bits (`Float64Array` -> `BigUint64Array`).
 *   By IEEE-754 round-to-nearest-even, EVERY real rational `p / q in (0, 1)` rounded to binary64 `f = fl(p / q)`
 *   satisfies `p / q >= f_low(fl(p / q))` (proven for `0.2`, `5 / 12`, `5 / 13`, and all `p / q`), while adjacent
 *   strictly larger floats (`0.2000000000000001`) satisfy `f_low > 0.2` without false-positive inflation!
 */
function parseAlphaToExactRational(
  alpha: number,
  rationalOverride?: RiskQuantileAlphaRational,
): { num: bigint, den: bigint } {
  if (
    rationalOverride
    && Number.isSafeInteger(rationalOverride.numerator)
    && Number.isSafeInteger(rationalOverride.denominator)
    && rationalOverride.numerator > 0
    && rationalOverride.denominator > 0
  ) {
    if (rationalOverride.numerator >= rationalOverride.denominator)
      return { num: 1n, den: 1n }
    return {
      num: BigInt(rationalOverride.numerator),
      den: BigInt(rationalOverride.denominator),
    }
  }

  const clamped = clamp(alpha, 0, 1)
  if (clamped <= 0)
    return { num: 0n, den: 1n }
  if (clamped >= 1)
    return { num: 1n, den: 1n }

  const buf = new ArrayBuffer(8)
  new Float64Array(buf)[0] = clamped
  const bits = new BigUint64Array(buf)[0]!
  const rawExp = Number((bits >> 52n) & 0x7FFn)
  const frac = bits & 0xFFFFFFFFFFFFFn

  if (rawExp === 0) {
    if (frac === 0n)
      return { num: 0n, den: 1n }
    return {
      num: (2n * frac) - 1n,
      den: 1n << 1075n,
    }
  }

  if (frac === 0n && rawExp > 1) {
    return {
      num: (1n << 54n) - 1n,
      den: 1n << BigInt(1077 - rawExp),
    }
  }

  return {
    num: (2n * ((1n << 52n) + frac)) - 1n,
    den: 1n << BigInt(1076 - rawExp),
  }
}

function gcdBigInt(a: bigint, b: bigint): bigint {
  let x = a < 0n ? -a : a
  let y = b < 0n ? -b : b
  while (y !== 0n) {
    const r = x % y
    x = y
    y = r
  }
  return x
}

function addExactRationalsUncapped(
  numA: bigint,
  denA: bigint,
  numB: bigint,
  denB: bigint,
): { num: bigint, den: bigint } {
  if (numA <= 0n)
    return { num: numB, den: denB }
  if (numB <= 0n)
    return { num: numA, den: denA }
  const gDen = gcdBigInt(denA, denB)
  const scaledDenA = denA / gDen
  const lcmDen = scaledDenA * denB
  const sumNum = numA * (denB / gDen) + numB * scaledDenA
  const gFinal = gcdBigInt(sumNum, lcmDen)
  return {
    num: sumNum / gFinal,
    den: lcmDen / gFinal,
  }
}

function capExactRationalAtOne(
  num: bigint,
  den: bigint,
): { num: bigint, den: bigint } {
  if (den <= 0n || num <= 0n)
    return { num: 0n, den: 1n }
  if (num >= den)
    return { num: 1n, den: 1n }
  const g = gcdBigInt(num, den)
  return {
    num: num / g,
    den: den / g,
  }
}

function addExactRationals(
  numA: bigint,
  denA: bigint,
  numB: bigint,
  denB: bigint,
): { num: bigint, den: bigint } {
  const uncapped = addExactRationalsUncapped(numA, denA, numB, denB)
  return capExactRationalAtOne(uncapped.num, uncapped.den)
}

function computeTightGroupFailureUpperBoundExact(
  memberProbs: ReadonlyArray<{ num: bigint, den: bigint }>,
  failuresNeeded: number,
): { num: bigint, den: bigint } {
  const r = Math.max(1, failuresNeeded)
  if (memberProbs.length < r)
    return { num: 0n, den: 1n }
  const sortedDesc = [...memberProbs].sort((a, b) => {
    const lhs = a.num * b.den
    const rhs = b.num * a.den
    return lhs > rhs ? -1 : (lhs < rhs ? 1 : 0)
  })
  let best: { num: bigint, den: bigint } = { num: 1n, den: 1n }
  for (let j = 0; j < r; j += 1) {
    let tailNum = 0n
    let tailDen = 1n
    for (let idx = j; idx < sortedDesc.length; idx += 1) {
      const p = sortedDesc[idx]!
      const nextSum = addExactRationalsUncapped(tailNum, tailDen, p.num, p.den)
      tailNum = nextSum.num
      tailDen = nextSum.den
    }
    const candidate = capExactRationalAtOne(tailNum, tailDen * BigInt(r - j))
    if (candidate.num * best.den < best.num * candidate.den)
      best = candidate
    if (best.num === 0n)
      break
  }
  return best
}

function bigFractionToNumber(num: bigint, den: bigint): number {
  if (den <= 0n || num <= 0n)
    return 0
  if (num >= den)
    return 1
  const maxSafeBig = 9007199254740991n
  if (den <= maxSafeBig)
    return Number(num) / Number(den)
  const bitLen = den.toString(2).length
  const shift = BigInt(Math.max(0, bitLen - 53))
  const scaledNum = num >> shift
  const scaledDen = den >> shift
  return scaledDen > 0n ? Number(scaledNum) / Number(scaledDen) : 0
}

function computeExactRationalLowerQuantile(
  items: ReadonlyArray<{ value: number, count: bigint }>,
  totalCount: bigint,
  alpha: number,
  rationalOverride?: RiskQuantileAlphaRational,
): number {
  const valid = items.filter(it => it.count > 0n)
  if (valid.length === 0)
    return Number.NEGATIVE_INFINITY
  const sorted = [...valid].sort((a, b) => a.value - b.value)
  const { num: alphaNum, den: alphaDen } = parseAlphaToExactRational(alpha, rationalOverride)
  if (alphaNum <= 0n || totalCount <= 0n)
    return sorted[0]!.value
  const thresholdRhs = alphaNum * totalCount
  let cumCount = 0n
  for (let idx = 0; idx < sorted.length; idx += 1) {
    cumCount += sorted[idx]!.count
    if (cumCount * alphaDen >= thresholdRhs)
      return sorted[idx]!.value
  }
  return sorted[sorted.length - 1]!.value
}

export function computeEmpiricalLowerQuantile(
  values: readonly number[],
  alpha: number,
  rationalOverride?: RiskQuantileAlphaRational,
): number {
  if (values.length === 0)
    return Number.NEGATIVE_INFINITY
  return computeExactRationalLowerQuantile(
    values.map(value => ({ value, count: 1n })),
    BigInt(values.length),
    alpha,
    rationalOverride,
  )
}

function getMeasuredEdgeLossSamples(edge: RouteEdgeEvidence): ResourceAmount[][] {
  const measured: ResourceAmount[][] = []
  for (let i = 0; i < edge.resourceLossSamples.length; i += 1) {
    if (edge.lossMeasuredFlags && edge.lossMeasuredFlags[i] === false)
      continue
    measured.push(canonicalizeLossSample(edge.resourceLossSamples[i]!))
  }
  return measured
}

function areLossVectorsEquivalent(
  vecA: readonly ResourceAmount[],
  vecB: readonly ResourceAmount[],
): boolean {
  const mapA = aggregateResourceAmounts(vecA)
  const mapB = aggregateResourceAmounts(vecB)
  if (mapA.size !== mapB.size)
    return false
  for (const [chId, amtA] of mapA.entries()) {
    if (!mapB.has(chId))
      return false
    if (!Object.is(amtA, mapB.get(chId)))
      return false
  }
  return true
}

function areLossSampleMultisetsEquivalent(
  samplesA: ReadonlyArray<readonly ResourceAmount[]>,
  samplesB: ReadonlyArray<readonly ResourceAmount[]>,
): boolean {
  if (samplesA.length !== samplesB.length)
    return false
  const matchedB = Array.from({ length: samplesB.length }, () => false)
  for (let i = 0; i < samplesA.length; i += 1) {
    let found = false
    for (let j = 0; j < samplesB.length; j += 1) {
      if (!matchedB[j] && areLossVectorsEquivalent(samplesA[i]!, samplesB[j]!)) {
        matchedB[j] = true
        found = true
        break
      }
    }
    if (!found)
      return false
  }
  return true
}

function combineLossVectorsChannelwiseMax(
  vecA: readonly ResourceAmount[],
  vecB: readonly ResourceAmount[],
): ResourceAmount[] {
  const aggA = aggregateResourceAmounts(vecA)
  const aggB = aggregateResourceAmounts(vecB)
  const allChannels = new Set<string>([...aggA.keys(), ...aggB.keys()])
  const merged: ResourceAmount[] = []
  for (const channelId of allChannels) {
    const amount = Math.max(aggA.get(channelId) ?? 0, aggB.get(channelId) ?? 0)
    if (amount > 0)
      merged.push({ channelId, amount })
  }
  return merged
}

interface WeightedLossOutcome {
  losses: ResourceAmount[]
  count: bigint
  weight: number
}

interface WeightedSourcePmf {
  outcomes: WeightedLossOutcome[]
  denominator: bigint
}

interface ResolvedStepRisk {
  outcomes: WeightedLossOutcome[]
  denominator: bigint
  rawSources: WeightedSourcePmf[]
  exactJointOverflow: boolean
}

function findMatchingOutcomeBucket(
  buckets: WeightedLossOutcome[],
  candidateVec: readonly ResourceAmount[],
): WeightedLossOutcome | undefined {
  for (const bucket of buckets) {
    if (areLossVectorsEquivalent(bucket.losses, candidateVec))
      return bucket
  }
  return undefined
}

function samplesToWeightedSourcePmf(samples: ReadonlyArray<ResourceAmount[]>): WeightedSourcePmf {
  if (samples.length === 0)
    return { outcomes: [], denominator: 0n }
  const denominator = BigInt(samples.length)
  const unitWeight = 1 / samples.length
  const buckets: WeightedLossOutcome[] = []
  for (const rawVec of samples) {
    const canonical = canonicalizeLossSample(rawVec)
    const prev = findMatchingOutcomeBucket(buckets, canonical)
    if (prev) {
      prev.count += 1n
      prev.weight = Number(prev.count) * unitWeight
    }
    else {
      buckets.push({ losses: canonical, count: 1n, weight: unitWeight })
    }
  }
  return { outcomes: buckets, denominator }
}

function projectLossVectorToChannels(
  vec: readonly ResourceAmount[],
  relevantChannelIds?: ReadonlySet<string>,
): ResourceAmount[] {
  const canonical = canonicalizeLossSample(vec)
  if (!relevantChannelIds)
    return canonical
  return canonical.filter(item => relevantChannelIds.has(item.channelId))
}

function projectSourcePmfToChannels(
  src: WeightedSourcePmf,
  relevantChannelIds?: ReadonlySet<string>,
): WeightedSourcePmf {
  if (!relevantChannelIds || src.outcomes.length === 0)
    return src
  const buckets: WeightedLossOutcome[] = []
  for (const out of src.outcomes) {
    const projected = projectLossVectorToChannels(out.losses, relevantChannelIds)
    const prev = findMatchingOutcomeBucket(buckets, projected)
    if (prev) {
      prev.count += out.count
      prev.weight = bigFractionToNumber(prev.count, src.denominator)
    }
    else {
      buckets.push({
        losses: projected,
        count: out.count,
        weight: bigFractionToNumber(out.count, src.denominator),
      })
    }
  }
  return {
    outcomes: buckets,
    denominator: src.denominator,
  }
}

function mergeWeightedStepSources(
  sets: ReadonlyArray<ResourceAmount[][]>,
  relevantChannelIds?: ReadonlySet<string>,
): ResolvedStepRisk {
  const rawSources = sets
    .map(set => samplesToWeightedSourcePmf(set))
    .filter(src => src.outcomes.length > 0 && src.denominator > 0n)
  if (rawSources.length === 0) {
    return {
      outcomes: [],
      denominator: 1n,
      rawSources: [],
      exactJointOverflow: false,
    }
  }

  const projectedSources = rawSources.map(src => projectSourcePmfToChannels(src, relevantChannelIds))
  let accOutcomes = projectedSources[0]!.outcomes.map(o => ({
    losses: o.losses,
    count: o.count,
    weight: o.weight,
  }))
  let accDen = projectedSources[0]!.denominator
  let exactJointOverflow = false

  for (let sIdx = 1; sIdx < projectedSources.length; sIdx += 1) {
    const next = projectedSources[sIdx]!
    const nextDen = accDen * next.denominator
    if (!exactJointOverflow && accOutcomes.length * next.outcomes.length <= MAX_EXACT_SCENARIO_PRODUCT) {
      const groupedMap = new Map<string, WeightedLossOutcome>()
      for (const aOut of accOutcomes) {
        for (const bOut of next.outcomes) {
          const combinedVec = combineLossVectorsChannelwiseMax(aOut.losses, bOut.losses)
          const prodCount = aOut.count * bOut.count
          const agg = aggregateResourceAmounts(combinedVec)
          const key = JSON.stringify([...agg.entries()].sort((x, y) => (x[0] < y[0] ? -1 : (x[0] > y[0] ? 1 : 0))))
          const prev = groupedMap.get(key)
          if (prev) {
            prev.count += prodCount
            prev.weight = bigFractionToNumber(prev.count, nextDen)
          }
          else {
            groupedMap.set(key, {
              losses: combinedVec,
              count: prodCount,
              weight: bigFractionToNumber(prodCount, nextDen),
            })
          }
        }
      }
      accOutcomes = [...groupedMap.values()]
      accDen = nextDen
    }
    else {
      exactJointOverflow = true
      accDen = nextDen
    }
  }

  return {
    outcomes: accOutcomes,
    denominator: accDen,
    rawSources,
    exactJointOverflow,
  }
}

interface ExactStep1DPmfResult {
  points: Array<{ loss: number, prob: number, count: bigint }>
  denominator: bigint
}

interface ExactConvolved1DPmf {
  points: Array<{ loss: number, count: bigint }>
  denominator: bigint
}

function compressExactLossMapBinned(
  lossCounts: ReadonlyMap<number, bigint>,
  maxBins: number,
  direction: 'upward' | 'downward',
): Array<{ loss: number, count: bigint }> {
  const entries = [...lossCounts.entries()]
    .filter(([, cnt]) => cnt > 0n)
    .sort((a, b) => a[0] - b[0])
  if (entries.length <= maxBins)
    return entries.map(([loss, count]) => ({ loss, count }))

  const minL = entries[0]![0]
  const maxL = entries[entries.length - 1]![0]
  if (maxL <= minL) {
    let totalCount = 0n
    for (const [, cnt] of entries)
      totalCount += cnt
    return [{ loss: direction === 'upward' ? maxL : minL, count: totalCount }]
  }

  const span = maxL - minL
  const bins = new Map<number, { minLoss: number, maxLoss: number, count: bigint }>()
  for (const [loss, cnt] of entries) {
    const ratio = (loss - minL) / span
    const binIdx = Math.min(maxBins - 1, Math.max(0, Math.floor(ratio * maxBins)))
    const prev = bins.get(binIdx)
    if (prev) {
      prev.minLoss = Math.min(prev.minLoss, loss)
      prev.maxLoss = Math.max(prev.maxLoss, loss)
      prev.count += cnt
    }
    else {
      bins.set(binIdx, { minLoss: loss, maxLoss: loss, count: cnt })
    }
  }

  const byRepLoss = new Map<number, bigint>()
  for (const [, bucket] of [...bins.entries()].sort((a, b) => a[0] - b[0])) {
    const repLoss = direction === 'upward' ? bucket.maxLoss : bucket.minLoss
    byRepLoss.set(repLoss, (byRepLoss.get(repLoss) ?? 0n) + bucket.count)
  }

  return [...byRepLoss.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([loss, count]) => ({ loss, count }))
}

/**
 * Computes the exact 1D probability mass function of `L_{step, c} = max_{j=1..m} S_{j, c}`
 * directly from the uncompressed per-source `BigInt` multiplicities `step.rawSources` via
 * `Count(max_j S_{j,c} <= x) = prod_j Count(S_{j,c} <= x)` (strict `pt.loss <= x`, ZERO `+ 1e-12` shift!).
 */
function computeExactStep1DChannelMaxPmf(
  step: ResolvedStepRisk,
  channelId: string,
): ExactStep1DPmfResult {
  if (step.rawSources.length === 0) {
    return {
      points: [{ loss: 0, prob: 1, count: 1n }],
      denominator: 1n,
    }
  }

  const distinctLosses = new Set<number>([0])
  const sourceProjected: Array<Array<{ loss: number, count: bigint }>> = []
  let totalDen = 1n

  for (const src of step.rawSources) {
    totalDen *= src.denominator
    const byLoss = new Map<number, bigint>()
    for (const out of src.outcomes) {
      let amt = 0
      for (const item of out.losses) {
        if (item.channelId === channelId && item.amount > 0)
          amt += item.amount
      }
      distinctLosses.add(amt)
      byLoss.set(amt, (byLoss.get(amt) ?? 0n) + out.count)
    }
    const sortedSrc = [...byLoss.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([loss, count]) => ({ loss, count }))
    sourceProjected.push(sortedSrc)
  }

  const sortedVals = [...distinctLosses].sort((a, b) => a - b)
  const points: Array<{ loss: number, prob: number, count: bigint }> = []
  let prevProdCount = 0n

  for (const x of sortedVals) {
    let prodCount = 1n
    for (const srcPts of sourceProjected) {
      let srcCumCount = 0n
      for (const pt of srcPts) {
        if (pt.loss <= x)
          srcCumCount += pt.count
        else
          break
      }
      prodCount *= srcCumCount
    }
    if (prodCount > prevProdCount) {
      const massCount = prodCount - prevProdCount
      points.push({
        loss: x,
        count: massCount,
        prob: bigFractionToNumber(massCount, totalDen),
      })
      prevProdCount = prodCount
    }
  }

  return points.length > 0
    ? { points, denominator: totalDen }
    : { points: [{ loss: 0, prob: 1, count: 1n }], denominator: 1n }
}

function convolve1DChannelLossExactBinned(
  steps: ReadonlyArray<ResolvedStepRisk>,
  channelId: string,
  direction: 'upward' | 'downward',
): ExactConvolved1DPmf {
  let accPoints: Array<{ loss: number, count: bigint }> = [{ loss: 0, count: 1n }]
  let accDen = 1n

  for (const step of steps) {
    if (step.rawSources.length === 0)
      continue
    const stepExact = computeExactStep1DChannelMaxPmf(step, channelId)
    if (stepExact.points.length === 0 || stepExact.denominator <= 0n)
      continue

    const stepPts = stepExact.points.length > MAX_CONVOLUTION_PMF_BINS
      ? compressExactLossMapBinned(
          new Map(stepExact.points.map(pt => [pt.loss, pt.count])),
          MAX_CONVOLUTION_PMF_BINS,
          direction,
        )
      : stepExact.points.map(pt => ({ loss: pt.loss, count: pt.count }))

    const nextByLoss = new Map<number, bigint>()
    for (const a of accPoints) {
      for (const b of stepPts) {
        const sumLoss = a.loss + b.loss
        nextByLoss.set(sumLoss, (nextByLoss.get(sumLoss) ?? 0n) + a.count * b.count)
      }
    }

    accPoints = compressExactLossMapBinned(nextByLoss, MAX_CONVOLUTION_PMF_BINS, direction)
    accDen *= stepExact.denominator
  }

  return {
    points: accPoints,
    denominator: accDen,
  }
}

function isProven1DSurvivalFatal(
  steps: ReadonlyArray<ResolvedStepRisk>,
  balances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
  alpha: number,
  rationalOverride?: RiskQuantileAlphaRational,
): boolean {
  const initialSurvCheck = computeEffectiveSurvivalBalance(
    balances,
    balances,
    allChannels,
    capabilityRequirements,
  )
  if (!initialSurvCheck.hasSurvivalConstraint)
    return false
  if (initialSurvCheck.minSurvival <= 0)
    return true

  const { num: alphaNum, den: alphaDen } = parseAlphaToExactRational(alpha, rationalOverride)

  // Unified with `<= 4096` `computeEffectiveSurvivalBalance`: when `initialSurvCheck.minSurvival > 0`,
  // ANY initially-positive (`initBal > 0`) observed `isTerminalSurvivalChannel` reaching `<= 0`
  // with exact lower-bound (`'downward'` binned) probability `>= alpha` is a proven fatality event.
  for (const ch of getOrderedChannels(allChannels)) {
    if (!isTerminalSurvivalChannel(ch) || !ch.estimate || !balances.has(ch.channelId))
      continue
    const initBal = balances.get(ch.channelId)!
    if (initBal <= 0)
      continue

    const lowerPmf = convolve1DChannelLossExactBinned(steps, ch.channelId, 'downward')
    let fatalCount = 0n
    for (const pt of lowerPmf.points) {
      if (initBal - pt.loss <= 0)
        fatalCount += pt.count
    }
    if (fatalCount * alphaDen >= alphaNum * lowerPmf.denominator)
      return true
  }

  return false
}

function isConvolvedSurvivalUnionFatal(
  steps: ReadonlyArray<ResolvedStepRisk>,
  balances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
  alpha: number,
  rationalOverride?: RiskQuantileAlphaRational,
): boolean {
  const initialSurvCheck = computeEffectiveSurvivalBalance(
    balances,
    balances,
    allChannels,
    capabilityRequirements,
  )
  if (!initialSurvCheck.hasSurvivalConstraint)
    return false
  if (initialSurvCheck.minSurvival <= 0)
    return true

  const { num: alphaNum, den: alphaDen } = parseAlphaToExactRational(alpha, rationalOverride)

  let exactUnionNum = 0n
  let exactUnionDen = 1n

  for (const ch of getOrderedChannels(allChannels)) {
    if (!isTerminalSurvivalChannel(ch) || !ch.estimate || !balances.has(ch.channelId))
      continue
    const initBal = balances.get(ch.channelId)!
    if (initBal <= 0)
      continue

    const upperPmf = convolve1DChannelLossExactBinned(steps, ch.channelId, 'upward')
    let fatalCount = 0n
    for (const pt of upperPmf.points) {
      if (initBal - pt.loss <= 0)
        fatalCount += pt.count
    }
    if (fatalCount * alphaDen >= alphaNum * upperPmf.denominator)
      return true
    const nextSum = addExactRationals(exactUnionNum, exactUnionDen, fatalCount, upperPmf.denominator)
    exactUnionNum = nextSum.num
    exactUnionDen = nextSum.den
  }

  return exactUnionNum * alphaDen >= alphaNum * exactUnionDen
}

function computeEffectiveSurvivalBalance(
  balances: ReadonlyMap<string, number>,
  initialBalances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
): { hasSurvivalConstraint: boolean, minSurvival: number } {
  const { unconfirmedGroupSurvivalMemberIds } = collectIndividuallyProtectedSurvivalIds(
    initialBalances,
    allChannels,
    capabilityRequirements,
  )
  const pureSurvivalGroupChannelIds = new Set<string>()
  let minSurv = Number.POSITIVE_INFINITY
  let hasConstraint = false

  for (const req of capabilityRequirements) {
    const allInGroupAreSurvival = req.channelIds.length > 0 && req.channelIds.every((chId) => {
      const ch = getOwnRecordValue(allChannels, chId)
      return Boolean(ch && isTerminalSurvivalChannel(ch))
    })
    if (!allInGroupAreSurvival)
      continue

    const groupBals: number[] = []
    for (const chId of req.channelIds) {
      if (!unconfirmedGroupSurvivalMemberIds.has(chId))
        pureSurvivalGroupChannelIds.add(chId)
      const ch = getOwnRecordValue(allChannels, chId)
      if (!ch?.estimate || !balances.has(chId))
        continue
      const currBal = balances.get(chId)!
      const initBal = initialBalances.get(chId) ?? currBal
      groupBals.push(currBal)
      if (initBal > 0) {
        hasConstraint = true
        minSurv = Math.min(minSurv, currBal)
      }
    }

    if (groupBals.length >= req.minSatisfiedCount) {
      groupBals.sort((a, b) => b - a)
      hasConstraint = true
      minSurv = Math.min(minSurv, groupBals[req.minSatisfiedCount - 1]!)
    }
  }

  for (const ch of getOrderedChannels(allChannels)) {
    if (!isTerminalSurvivalChannel(ch))
      continue
    if (pureSurvivalGroupChannelIds.has(ch.channelId))
      continue
    if (!ch.estimate || !balances.has(ch.channelId))
      continue
    hasConstraint = true
    minSurv = Math.min(minSurv, balances.get(ch.channelId)!)
  }

  return {
    hasSurvivalConstraint: hasConstraint,
    minSurvival: hasConstraint ? minSurv : Number.POSITIVE_INFINITY,
  }
}

/**
 * Computes the exact `BigInt` single-step multi-source joint survival fatality fraction
 * `N_fatal / D_total = 1 - prod_j (safeCount_j / |S_j|)` in `O(sum_j |S_j|)` time directly
 * from `step.rawSources` without Cartesian expansion or 1D marginal under-estimation!
 */
function computeSingleStepExactJointFatalRational(
  step: ResolvedStepRisk,
  balances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
): { fatalNum: bigint, totalDen: bigint, hasConstraint: boolean } {
  const initialCheck = computeEffectiveSurvivalBalance(
    balances,
    balances,
    allChannels,
    capabilityRequirements,
  )
  if (!initialCheck.hasSurvivalConstraint)
    return { fatalNum: 0n, totalDen: 1n, hasConstraint: false }
  if (initialCheck.minSurvival <= 0)
    return { fatalNum: 1n, totalDen: 1n, hasConstraint: true }
  if (step.rawSources.length === 0)
    return { fatalNum: 0n, totalDen: 1n, hasConstraint: true }

  const activeSurvivalThresholds = new Map<string, number>()
  for (const ch of getOrderedChannels(allChannels)) {
    if (!isTerminalSurvivalChannel(ch) || !ch.estimate || !balances.has(ch.channelId))
      continue
    const initBal = balances.get(ch.channelId)!
    if (initBal > 0)
      activeSurvivalThresholds.set(ch.channelId, initBal)
  }
  if (activeSurvivalThresholds.size === 0)
    return { fatalNum: 0n, totalDen: 1n, hasConstraint: false }

  let totalDen = 1n
  let safeProd = 1n
  for (const src of step.rawSources) {
    if (src.denominator <= 0n || src.outcomes.length === 0)
      continue
    totalDen *= src.denominator
    let srcSafeCount = 0n
    for (const out of src.outcomes) {
      let outcomeSurvivesAll = true
      for (const item of out.losses) {
        const thresh = activeSurvivalThresholds.get(item.channelId)
        if (thresh !== undefined && item.amount >= thresh) {
          outcomeSurvivesAll = false
          break
        }
      }
      if (outcomeSurvivesAll)
        srcSafeCount += out.count
    }
    safeProd *= srcSafeCount
  }

  return {
    fatalNum: totalDen - safeProd,
    totalDen,
    hasConstraint: true,
  }
}

type TrajectorySurvivalFatalityVerdict = 'proven_safe' | 'proven_fatal' | 'ambiguous_overflow'

function classifyTrajectorySurvivalFatality(
  steps: ReadonlyArray<ResolvedStepRisk>,
  balances: ReadonlyMap<string, number>,
  state: HomeostaticLogisticsState,
  capabilityRequirements: readonly CapabilityGroupRequirement[] = state.capabilityRequirements,
): TrajectorySurvivalFatalityVerdict {
  if (steps.length === 0)
    return 'proven_safe'
  const initialCheck = computeEffectiveSurvivalBalance(
    balances,
    balances,
    state.channels,
    capabilityRequirements,
  )
  if (!initialCheck.hasSurvivalConstraint)
    return 'proven_safe'
  if (initialCheck.minSurvival <= 0)
    return 'proven_fatal'

  const { num: alphaNum, den: alphaDen } = parseAlphaToExactRational(
    state.thresholds.riskQuantileAlpha,
    state.thresholds.riskQuantileAlphaRational,
  )

  // Single-step closed-form exact multi-source joint survival evaluation (never overflows, zero 1D dilution!)
  if (steps.length === 1) {
    const singleStep = steps[0]!
    if (singleStep.outcomes.length === 0 || singleStep.denominator <= 0n)
      return 'proven_safe'
    const exactSingle = computeSingleStepExactJointFatalRational(
      singleStep,
      balances,
      state.channels,
      capabilityRequirements,
    )
    if (!exactSingle.hasConstraint)
      return 'proven_safe'
    return exactSingle.fatalNum * alphaDen >= alphaNum * exactSingle.totalDen
      ? 'proven_fatal'
      : 'proven_safe'
  }

  let hasOverflow = false
  let product = 1
  let totalDenominator = 1n
  for (const step of steps) {
    if (step.outcomes.length === 0 || step.denominator <= 0n)
      return 'proven_safe'
    totalDenominator *= step.denominator
    if (step.exactJointOverflow) {
      hasOverflow = true
      break
    }
    product *= step.outcomes.length
    if (product > MAX_EXACT_SCENARIO_PRODUCT) {
      hasOverflow = true
      break
    }
  }

  if (hasOverflow) {
    const firstStepExact = computeSingleStepExactJointFatalRational(
      steps[0]!,
      balances,
      state.channels,
      capabilityRequirements,
    )
    if (
      (firstStepExact.hasConstraint && firstStepExact.fatalNum * alphaDen >= alphaNum * firstStepExact.totalDen)
      || isProven1DSurvivalFatal(
        steps,
        balances,
        state.channels,
        capabilityRequirements,
        state.thresholds.riskQuantileAlpha,
        state.thresholds.riskQuantileAlphaRational,
      )
    ) {
      return 'proven_fatal'
    }

    if (
      isConvolvedSurvivalUnionFatal(
        steps,
        balances,
        state.channels,
        capabilityRequirements,
        state.thresholds.riskQuantileAlpha,
        state.thresholds.riskQuantileAlphaRational,
      )
    ) {
      return 'ambiguous_overflow'
    }

    const posBound = evaluateConvolvedSurvivalPositiveBalanceBound(
      steps,
      balances,
      state.channels,
      capabilityRequirements,
      state.thresholds.riskQuantileAlpha,
      state.thresholds.riskQuantileAlphaRational,
    )
    return posBound > 0 ? 'proven_safe' : 'ambiguous_overflow'
  }

  const countedMinSurvivals: Array<{ value: number, count: bigint }> = []
  const indices = Array.from({ length: steps.length }, () => 0)

  const enumerate = (depth: number, accCount: bigint): void => {
    if (depth === steps.length) {
      const workingBalances = new Map(balances)
      let minSurv = Number.POSITIVE_INFINITY
      for (let stepIdx = 0; stepIdx < steps.length; stepIdx += 1) {
        const outcome = steps[stepIdx]!.outcomes[indices[stepIdx]!]!
        for (const loss of outcome.losses) {
          if (workingBalances.has(loss.channelId))
            workingBalances.set(loss.channelId, workingBalances.get(loss.channelId)! - loss.amount)
        }
        const stepSurv = computeEffectiveSurvivalBalance(
          workingBalances,
          balances,
          state.channels,
          capabilityRequirements,
        )
        minSurv = Math.min(minSurv, stepSurv.minSurvival)
      }
      countedMinSurvivals.push({ value: minSurv, count: accCount })
      return
    }
    const outcomes = steps[depth]!.outcomes
    for (let i = 0; i < outcomes.length; i += 1) {
      indices[depth] = i
      enumerate(depth + 1, accCount * outcomes[i]!.count)
    }
  }

  enumerate(0, 1n)

  const tailMinSurv = computeExactRationalLowerQuantile(
    countedMinSurvivals,
    totalDenominator,
    state.thresholds.riskQuantileAlpha,
    state.thresholds.riskQuantileAlphaRational,
  )
  return tailMinSurv <= 0 ? 'proven_fatal' : 'proven_safe'
}

function isTrajectoryFatalToKnownSurvival(
  steps: ReadonlyArray<ResolvedStepRisk>,
  balances: ReadonlyMap<string, number>,
  state: HomeostaticLogisticsState,
  capabilityRequirements: readonly CapabilityGroupRequirement[] = state.capabilityRequirements,
): boolean {
  return classifyTrajectorySurvivalFatality(steps, balances, state, capabilityRequirements) === 'proven_fatal'
}

interface DecisionEdgeRiskResolver {
  resolveEdgeSamples: (edge: {
    fromNode: string
    actionSignature: string
    toNode: string
    contextKey: string
    implicitContextKey?: boolean
    resourceLossSamples?: ResourceAmount[][]
    lossMeasuredFlags?: boolean[]
  }) => ResolvedStepRisk | 'unknown'
  resolveOptionSamples: (option: ProposedAdvanceOption) => ResolvedStepRisk | 'unknown'
  isStepVetoedAsFatal: (
    step: {
      fromNode: string
      actionSignature: string
      toNode: string
      contextKey?: string
      implicitContextKey?: boolean
      unexploredDestination?: boolean
    },
    balances: ReadonlyMap<string, number>,
  ) => boolean
  computeStepConservativeConsumedLoss: (
    step: {
      fromNode: string
      actionSignature: string
      toNode: string
      contextKey?: string
      implicitContextKey?: boolean
      unexploredDestination?: boolean
    } | undefined,
    channelId: string,
  ) => number
  pooledByContext: ReadonlyMap<string, ResolvedStepRisk>
}

function collectEvaluationRelevantChannelIds(
  state: HomeostaticLogisticsState,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
): Set<string> {
  const catalog = inspectCriticalChannels(state, capabilityRequirements)
  const relevant = new Set<string>(catalog.registeredCriticalChannels.map(ch => ch.channelId))
  for (const req of capabilityRequirements) {
    for (const chId of req.channelIds)
      relevant.add(chId)
  }
  for (const ch of getOrderedChannels(state.channels)) {
    if (isTerminalSurvivalChannel(ch))
      relevant.add(ch.channelId)
  }
  return relevant
}

function createDecisionEdgeRiskResolver(
  state: HomeostaticLogisticsState,
  liveOptions: ReadonlyArray<ProposedAdvanceOption>,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
): DecisionEdgeRiskResolver {
  const relevantChannelIds = collectEvaluationRelevantChannelIds(state, capabilityRequirements)
  const edgesByFullKey = new Map<string, RouteEdgeEvidence>()
  const measuredHistoryByFullKey = new Map<string, ResourceAmount[][]>()
  const rawPooledByContext = new Map<string, ResourceAmount[][]>()

  for (const rawEdge of getOrderedRouteEdges(state.routeEdges)) {
    const edge = normalizeRouteEdgeEvidence(rawEdge, state.channels)
    const explicitCtx = getExplicitContextKey(edge)
    const fullKey = makeRouteEdgeKey(
      edge.fromNode,
      edge.actionSignature,
      edge.toNode,
      explicitCtx,
      explicitCtx === undefined,
    )
    const prevSamples = measuredHistoryByFullKey.get(fullKey) ?? []
    const measured = getMeasuredEdgeLossSamples(edge)
    edgesByFullKey.set(fullKey, edge)
    if (measured.length > 0) {
      measuredHistoryByFullKey.set(fullKey, [...prevSamples, ...measured])
      // `I2-01-A`: Only pool explicit domain `contextKey`s into `pooledByContext`; NEVER pool
      // implicit-context edges (`implicitContextKey === true`) under string `'default'`!
      if (explicitCtx !== undefined) {
        const ctxPool = rawPooledByContext.get(explicitCtx) ?? []
        for (const sample of measured)
          ctxPool.push(sample)
        rawPooledByContext.set(explicitCtx, ctxPool)
      }
    }
  }

  const pooledByContext = new Map<string, ResolvedStepRisk>()
  for (const [ctx, samples] of rawPooledByContext.entries()) {
    if (samples.length > 0)
      pooledByContext.set(ctx, mergeWeightedStepSources([samples], relevantChannelIds))
  }

  const samePhysicalStep = (
    a: { fromNode: string, actionSignature: string, toNode: string, unexploredDestination?: boolean },
    b: { fromNode: string, actionSignature: string, toNode: string, unexploredDestination?: boolean },
  ): boolean => {
    const aUnexplored = Boolean(a.unexploredDestination)
    const bUnexplored = Boolean(b.unexploredDestination)
    if (aUnexplored !== bUnexplored)
      return false
    if (aUnexplored)
      return a.fromNode === b.fromNode && a.actionSignature === b.actionSignature
    return a.fromNode === b.fromNode
      && a.toNode === b.toNode
      && a.actionSignature === b.actionSignature
  }

  const makeScopedStepCacheKey = (
    fromNode: string,
    actionSignature: string,
    toNode: string,
    explicitContextKey: string | undefined,
    unexploredDestination?: boolean,
  ): string =>
    unexploredDestination
      ? JSON.stringify([1, fromNode, actionSignature, null, explicitContextKey ?? null])
      : JSON.stringify([0, fromNode, actionSignature, toNode, explicitContextKey ?? null])

  const projectSamplesToEvaluationChannels = (
    samples: ReadonlyArray<readonly ResourceAmount[]>,
  ): ResourceAmount[][] =>
    samples.map(vec => projectLossVectorToChannels(vec, relevantChannelIds))

  // `P1-NEW`: Compare live loss sample multisets AFTER projecting onto `relevantChannelIds`
  // so irrelevant non-critical `stock` losses (`bag:dust`) on one live view (`candidateUnexploredExits`)
  // NEVER prevent deduplicating the same physical action's critical survival distribution (`proposedAdvance`),
  // unless two live options explicitly declare distinct `riskSourceId`s!
  const areProjectedSamplesEquivalent = (
    samplesA: ReadonlyArray<readonly ResourceAmount[]>,
    samplesB: ReadonlyArray<readonly ResourceAmount[]>,
  ): boolean =>
    areLossSampleMultisetsEquivalent(
      projectSamplesToEvaluationChannels(samplesA),
      projectSamplesToEvaluationChannels(samplesB),
    )

  const haveIncompatibleExplicitRiskSourceIds = (
    a: { riskSourceId?: string },
    b: { riskSourceId?: string },
  ): boolean =>
    a.riskSourceId !== undefined
    && b.riskSourceId !== undefined
    && a.riskSourceId !== b.riskSourceId

  const indexedLiveOptions: Array<{
    liveSourceId: number
    opt: ProposedAdvanceOption
    canonicalSamples?: ResourceAmount[][]
  }> = []
  let nextLiveSourceId = 0

  const isOptionContextCompatibleWithStep = (
    opt: { contextKey?: string, implicitContextKey?: boolean },
    step: { contextKey?: string, implicitContextKey?: boolean },
  ): boolean => {
    const optIsWildcard = opt.contextKey === undefined && !opt.implicitContextKey
    const stepIsWildcard = step.contextKey === undefined && !step.implicitContextKey
    if (optIsWildcard || stepIsWildcard)
      return true
    return getExplicitContextKey(opt) === getExplicitContextKey(step)
  }

  const isEquivalentToRegisteredLiveOption = (
    step: {
      fromNode: string
      actionSignature: string
      toNode: string
      contextKey?: string
      implicitContextKey?: boolean
      unexploredDestination?: boolean
      riskSourceId?: string
    },
    samples: ReadonlyArray<ResourceAmount[]>,
  ): boolean =>
    indexedLiveOptions.some(
      existing =>
        existing.canonicalSamples !== undefined
        && !haveIncompatibleExplicitRiskSourceIds(existing.opt, step)
        && samePhysicalStep(existing.opt, step)
        && isOptionContextCompatibleWithStep(existing.opt, step)
        && areProjectedSamplesEquivalent(existing.canonicalSamples, samples),
    )

  for (const opt of liveOptions) {
    const canonicalSamples = opt.estimatedLossSamples && opt.estimatedLossSamples.length > 0
      ? opt.estimatedLossSamples.map(s => canonicalizeLossSample(s))
      : undefined
    if (canonicalSamples && isEquivalentToRegisteredLiveOption(opt, canonicalSamples))
      continue
    indexedLiveOptions.push({
      liveSourceId: nextLiveSourceId++,
      opt,
      canonicalSamples,
    })
  }

  const fourTupleCache = new Map<string, ResolvedStepRisk | 'unknown'>()
  const fourTupleSourcesCache = new Map<string, ResourceAmount[][][]>()

  const collectFourTupleSources = (
    fromNode: string,
    actionSignature: string,
    toNode: string,
    explicitContextKey: string | undefined,
    adHocMeasured?: ResourceAmount[][],
    unexploredDestination?: boolean,
  ): ResourceAmount[][][] => {
    const isUnexploredDest = Boolean(unexploredDestination)
    const isImplicit = explicitContextKey === undefined
    const fullKey = makeRouteEdgeKey(fromNode, actionSignature, toNode, explicitContextKey, isImplicit)
    const cacheKey = makeScopedStepCacheKey(fromNode, actionSignature, toNode, explicitContextKey, isUnexploredDest)
    const cachedSources = fourTupleSourcesCache.get(cacheKey)
    if (cachedSources && (!adHocMeasured || (!isUnexploredDest && edgesByFullKey.has(fullKey))))
      return cachedSources

    const sources: ResourceAmount[][][] = []
    const includedLiveEntries: Array<{ samples: ResourceAmount[][], riskSourceId?: string }> = []
    const hasEquivalentLocalLive = (cand: ReadonlyArray<ResourceAmount[]>, riskSourceId?: string): boolean =>
      includedLiveEntries.some(
        prev =>
          !haveIncompatibleExplicitRiskSourceIds(prev, { riskSourceId })
          && areProjectedSamplesEquivalent(prev.samples, cand),
      )

    const stepIdentity = {
      fromNode,
      actionSignature,
      toNode,
      ...(explicitContextKey !== undefined ? { contextKey: explicitContextKey } : { implicitContextKey: true }),
      unexploredDestination: isUnexploredDest,
    }

    const histMeasured = !isUnexploredDest ? measuredHistoryByFullKey.get(fullKey) : undefined
    if (histMeasured && histMeasured.length > 0) {
      sources.push(histMeasured)
    }
    else if ((isUnexploredDest || !edgesByFullKey.has(fullKey)) && adHocMeasured && adHocMeasured.length > 0) {
      if (!isEquivalentToRegisteredLiveOption(stepIdentity, adHocMeasured)) {
        includedLiveEntries.push({ samples: adHocMeasured })
        sources.push(adHocMeasured)
      }
    }

    for (const item of indexedLiveOptions) {
      if (!item.canonicalSamples || item.canonicalSamples.length === 0)
        continue
      if (!samePhysicalStep(item.opt, { fromNode, actionSignature, toNode, unexploredDestination: isUnexploredDest }))
        continue
      const itemIsWildcard = item.opt.contextKey === undefined && !item.opt.implicitContextKey
      if (itemIsWildcard || getExplicitContextKey(item.opt) === explicitContextKey) {
        if (!hasEquivalentLocalLive(item.canonicalSamples, item.opt.riskSourceId)) {
          includedLiveEntries.push({ samples: item.canonicalSamples, riskSourceId: item.opt.riskSourceId })
          sources.push(item.canonicalSamples)
        }
      }
    }

    if (!adHocMeasured || (!isUnexploredDest && edgesByFullKey.has(fullKey)))
      fourTupleSourcesCache.set(cacheKey, sources)
    return sources
  }

  const resolveFourTuple = (
    fromNode: string,
    actionSignature: string,
    toNode: string,
    explicitContextKey: string | undefined,
    adHocMeasured?: ResourceAmount[][],
    unexploredDestination?: boolean,
  ): ResolvedStepRisk | 'unknown' => {
    const isUnexploredDest = Boolean(unexploredDestination)
    const fullKey = makeRouteEdgeKey(
      fromNode,
      actionSignature,
      toNode,
      explicitContextKey,
      explicitContextKey === undefined,
    )
    const cacheKey = makeScopedStepCacheKey(fromNode, actionSignature, toNode, explicitContextKey, isUnexploredDest)
    if (fourTupleCache.has(cacheKey) && (!adHocMeasured || (!isUnexploredDest && edgesByFullKey.has(fullKey))))
      return fourTupleCache.get(cacheKey)!

    const sources = collectFourTupleSources(
      fromNode,
      actionSignature,
      toNode,
      explicitContextKey,
      adHocMeasured,
      isUnexploredDest,
    )
    const resolved: ResolvedStepRisk | 'unknown' = sources.length > 0
      ? mergeWeightedStepSources(sources, relevantChannelIds)
      : 'unknown'

    if (!adHocMeasured || (!isUnexploredDest && edgesByFullKey.has(fullKey)))
      fourTupleCache.set(cacheKey, resolved)
    return resolved
  }

  const resolveEdgeSamples: DecisionEdgeRiskResolver['resolveEdgeSamples'] = (edge) => {
    const explicitCtx = getExplicitContextKey(edge)
    const adHocMeasured = !edgesByFullKey.has(
      makeRouteEdgeKey(edge.fromNode, edge.actionSignature, edge.toNode, explicitCtx, explicitCtx === undefined),
    ) && edge.resourceLossSamples
      ? edge.resourceLossSamples
          .filter((_, idx) => !edge.lossMeasuredFlags || edge.lossMeasuredFlags[idx] !== false)
          .map(s => canonicalizeLossSample(s))
      : undefined

    return resolveFourTuple(
      edge.fromNode,
      edge.actionSignature,
      edge.toNode,
      explicitCtx,
      adHocMeasured,
    )
  }

  const collectWildcardOptionSources = (option: ProposedAdvanceOption): ResourceAmount[][][] => {
    const sources: ResourceAmount[][][] = []
    const includedLiveEntries: Array<{ samples: ResourceAmount[][], riskSourceId?: string }> = []
    const hasEquivalentLocalLive = (cand: ReadonlyArray<ResourceAmount[]>, riskSourceId?: string): boolean =>
      includedLiveEntries.some(
        prev =>
          !haveIncompatibleExplicitRiskSourceIds(prev, { riskSourceId })
          && areProjectedSamplesEquivalent(prev.samples, cand),
      )

    for (const [fullKey, edge] of edgesByFullKey.entries()) {
      if (!samePhysicalStep(edge, option))
        continue
      const histMeasured = measuredHistoryByFullKey.get(fullKey)
      if (histMeasured && histMeasured.length > 0)
        sources.push(histMeasured)
    }

    for (const item of indexedLiveOptions) {
      if (!item.canonicalSamples || item.canonicalSamples.length === 0)
        continue
      if (!samePhysicalStep(item.opt, option))
        continue
      if (!hasEquivalentLocalLive(item.canonicalSamples, item.opt.riskSourceId)) {
        includedLiveEntries.push({ samples: item.canonicalSamples, riskSourceId: item.opt.riskSourceId })
        sources.push(item.canonicalSamples)
      }
    }

    if (option.estimatedLossSamples && option.estimatedLossSamples.length > 0) {
      const canonicalOpt = option.estimatedLossSamples.map(s => canonicalizeLossSample(s))
      if (
        !hasEquivalentLocalLive(canonicalOpt, option.riskSourceId)
        && !isEquivalentToRegisteredLiveOption(option, canonicalOpt)
      ) {
        includedLiveEntries.push({ samples: canonicalOpt, riskSourceId: option.riskSourceId })
        sources.push(canonicalOpt)
      }
    }
    return sources
  }

  const resolveOptionSamples: DecisionEdgeRiskResolver['resolveOptionSamples'] = (option) => {
    const hasScopedFourTupleContext = option.contextKey !== undefined || option.implicitContextKey === true
    if (hasScopedFourTupleContext) {
      const explicitCtx = getExplicitContextKey(option)
      const canonicalOpt = option.estimatedLossSamples && option.estimatedLossSamples.length > 0
        ? option.estimatedLossSamples.map(s => canonicalizeLossSample(s))
        : undefined
      const baseSources = collectFourTupleSources(
        option.fromNode,
        option.actionSignature,
        option.toNode,
        explicitCtx,
        undefined,
        option.unexploredDestination,
      )
      const isNewAdHocSource = Boolean(
        canonicalOpt
        && !isEquivalentToRegisteredLiveOption(option, canonicalOpt)
        && !baseSources.some(src => areProjectedSamplesEquivalent(src, canonicalOpt)),
      )
      if (!isNewAdHocSource) {
        return resolveFourTuple(
          option.fromNode,
          option.actionSignature,
          option.toNode,
          explicitCtx,
          undefined,
          option.unexploredDestination,
        )
      }
      return mergeWeightedStepSources([...baseSources, canonicalOpt!], relevantChannelIds)
    }

    const wildcardSources = collectWildcardOptionSources(option)
    if (wildcardSources.length > 0)
      return mergeWeightedStepSources(wildcardSources, relevantChannelIds)

    return 'unknown'
  }

  const isDistributionFatal = (
    stepRisk: ResolvedStepRisk | 'unknown',
    balances: ReadonlyMap<string, number>,
  ): boolean =>
    stepRisk !== 'unknown'
    && (stepRisk.outcomes.length > 0 || stepRisk.rawSources.length > 0)
    && classifyTrajectorySurvivalFatality([stepRisk], balances, state, capabilityRequirements) !== 'proven_safe'

  const isRawSourceFatal = (
    rawSamples: ResourceAmount[][],
    balances: ReadonlyMap<string, number>,
  ): boolean =>
    rawSamples.length > 0
    && isDistributionFatal(mergeWeightedStepSources([rawSamples], relevantChannelIds), balances)

  const isStepVetoedAsFatal: DecisionEdgeRiskResolver['isStepVetoedAsFatal'] = (step, balances) => {
    // 1) Physical-triple cross-context historical veto: ALWAYS check every historical edge
    // sharing `(fromNode, actionSignature, toNode)` even when `step.contextKey` is explicit!
    for (const [fullKey, edge] of edgesByFullKey.entries()) {
      if (!samePhysicalStep(edge, step))
        continue
      const hist = measuredHistoryByFullKey.get(fullKey)
      if (hist && isRawSourceFatal(hist, balances))
        return true
      const resolvedHist = resolveFourTuple(
        edge.fromNode,
        edge.actionSignature,
        edge.toNode,
        getExplicitContextKey(edge),
      )
      if (isDistributionFatal(resolvedHist, balances))
        return true
    }

    // 2) Scoped 4-tuple source & combined check when `step.contextKey` or `step.implicitContextKey` is provided
    if (step.contextKey !== undefined || step.implicitContextKey === true) {
      const explicitCtx = getExplicitContextKey(step)
      const sources = collectFourTupleSources(
        step.fromNode,
        step.actionSignature,
        step.toNode,
        explicitCtx,
        undefined,
        step.unexploredDestination,
      )
      for (const src of sources) {
        if (isRawSourceFatal(src, balances))
          return true
      }
      const combined = resolveFourTuple(
        step.fromNode,
        step.actionSignature,
        step.toNode,
        explicitCtx,
        undefined,
        step.unexploredDestination,
      )
      if (isDistributionFatal(combined, balances))
        return true
    }

    // 3) Physical-triple cross-context live veto
    for (const item of indexedLiveOptions) {
      if (!samePhysicalStep(item.opt, step))
        continue
      if (item.canonicalSamples && isRawSourceFatal(item.canonicalSamples, balances))
        return true
      const resolvedOpt = resolveOptionSamples(item.opt)
      if (isDistributionFatal(resolvedOpt, balances))
        return true
    }

    // 4) Physical-triple cross-context joint envelope veto (combines all sources on the physical action,
    // catching multi-channel joint fatality like `C1: 1/8 X` + `C2: 1/8 Y` = `15/64 >= 0.2` even when
    // an explicit `C3` context has 0 survival loss!)
    const wildcardEnvelopeSources = collectWildcardOptionSources({
      optionId: 'phys_envelope_veto',
      fromNode: step.fromNode,
      toNode: step.toNode,
      actionSignature: step.actionSignature,
      ...(step.unexploredDestination ? { unexploredDestination: true } : {}),
    })
    if (wildcardEnvelopeSources.length > 1) {
      const wildcardDist = mergeWeightedStepSources(wildcardEnvelopeSources, relevantChannelIds)
      if (isDistributionFatal(wildcardDist, balances))
        return true
    }

    return false
  }

  const consumedLossCache = new Map<string, number>()

  const computeStepConservativeConsumedLoss: DecisionEdgeRiskResolver['computeStepConservativeConsumedLoss'] = (
    step,
    channelId,
  ) => {
    if (!step)
      return 0
    const isUnexplored = Boolean(step.unexploredDestination)
    const explicitCtx = getExplicitContextKey(step)
    const cacheKey = JSON.stringify([
      isUnexplored ? 1 : 0,
      step.fromNode,
      step.actionSignature,
      isUnexplored ? null : step.toNode,
      explicitCtx ?? null,
      channelId,
    ])
    const cached = consumedLossCache.get(cacheKey)
    if (cached !== undefined)
      return cached

    const candidateSources: ResourceAmount[][][] = []
    for (const [fullKey, edge] of edgesByFullKey.entries()) {
      if (!samePhysicalStep(edge, step))
        continue
      const hist = measuredHistoryByFullKey.get(fullKey)
      if (hist && hist.length > 0)
        candidateSources.push(hist)
    }
    for (const item of indexedLiveOptions) {
      if (!item.canonicalSamples || item.canonicalSamples.length === 0)
        continue
      if (!samePhysicalStep(item.opt, step))
        continue
      candidateSources.push(item.canonicalSamples)
    }

    let maxConservativeLoss = 0
    for (const rawSrc of candidateSources) {
      if (rawSrc.length === 0)
        continue
      let anyPositive = false
      const countedNegLosses: Array<{ value: number, count: bigint }> = []
      for (const sample of rawSrc) {
        let chLoss = 0
        for (const item of sample) {
          if (item.channelId === channelId && item.amount > 0)
            chLoss += item.amount
        }
        if (chLoss > 0)
          anyPositive = true
        countedNegLosses.push({ value: -chLoss, count: 1n })
      }
      if (!anyPositive)
        continue
      const lowerNeg = computeExactRationalLowerQuantile(
        countedNegLosses,
        BigInt(rawSrc.length),
        state.thresholds.riskQuantileAlpha,
        state.thresholds.riskQuantileAlphaRational,
      )
      const upperLoss = -lowerNeg
      if (upperLoss > maxConservativeLoss)
        maxConservativeLoss = upperLoss
    }

    consumedLossCache.set(cacheKey, maxConservativeLoss)
    return maxConservativeLoss
  }

  return {
    resolveEdgeSamples,
    resolveOptionSamples,
    isStepVetoedAsFatal,
    computeStepConservativeConsumedLoss,
    pooledByContext,
  }
}

type StageCapabilityOutcome
  = | {
    status: 'evaluated'
    margin: number
    bottleneckChannelId?: string
  }
  | {
    status: 'unconfirmed'
    bottleneckChannelId: string
  }

function evaluateStageCapabilities(
  balances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  registeredCriticalChannels: readonly ResourceChannel[],
  capabilityRequirements: readonly CapabilityGroupRequirement[],
  thresholds: HomeostaticLogisticsThresholds,
): StageCapabilityOutcome {
  if (registeredCriticalChannels.length === 0 && capabilityRequirements.length === 0)
    return { status: 'evaluated', margin: 1 }

  const groupedIds = new Set<string>()
  let worstMargin = Number.POSITIVE_INFINITY
  let bottleneckChannelId: string | undefined

  for (const req of capabilityRequirements) {
    const groupEntries: Array<{ channelId: string, margin: number }> = []
    let firstMissingId: string | undefined

    for (const chId of req.channelIds) {
      groupedIds.add(chId)
      const ch = getOwnRecordValue(allChannels, chId)
      if (!ch?.estimate || !balances.has(chId)) {
        if (!firstMissingId)
          firstMissingId = chId
        continue
      }
      const bal = balances.get(chId)!
      const reserve = getChannelSafetyReserve(ch, thresholds)
      const scale = getChannelScale(ch)
      groupEntries.push({
        channelId: chId,
        margin: (bal - reserve) / scale,
      })
    }

    if (groupEntries.length < req.minSatisfiedCount) {
      return {
        status: 'unconfirmed',
        bottleneckChannelId: firstMissingId ?? req.channelIds[0]!,
      }
    }

    groupEntries.sort((a, b) => b.margin - a.margin)
    const kthEntry = groupEntries[req.minSatisfiedCount - 1]!
    if (kthEntry.margin < worstMargin) {
      worstMargin = kthEntry.margin
      bottleneckChannelId = kthEntry.channelId
    }
  }

  for (const ch of registeredCriticalChannels) {
    if (groupedIds.has(ch.channelId))
      continue
    if (!ch.estimate || !balances.has(ch.channelId)) {
      return {
        status: 'unconfirmed',
        bottleneckChannelId: ch.channelId,
      }
    }
    const bal = balances.get(ch.channelId)!
    const reserve = getChannelSafetyReserve(ch, thresholds)
    const scale = getChannelScale(ch)
    const margin = (bal - reserve) / scale
    if (margin < worstMargin) {
      worstMargin = margin
      bottleneckChannelId = ch.channelId
    }
  }

  return {
    status: 'evaluated',
    margin: Number.isFinite(worstMargin) ? worstMargin : 1,
    ...(bottleneckChannelId ? { bottleneckChannelId } : {}),
  }
}

type TrajectoryQuantileOutcome
  = | {
    kind: 'evaluated'
    quantileMargin: number
    minSurvivalBalanceAfter: number
    bottleneckChannelId?: string
  }
  | {
    kind: 'insufficient_evidence'
    bottleneckChannelId?: string
  }

function evaluateConvolvedFrechetLowerMargin(
  steps: ReadonlyArray<ResolvedStepRisk>,
  initialBalances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  registeredCriticalChannels: readonly ResourceChannel[],
  capabilityRequirements: readonly CapabilityGroupRequirement[],
  thresholds: HomeostaticLogisticsThresholds,
  stage0Margin: number,
): number {
  const { num: alphaNum, den: alphaDen } = parseAlphaToExactRational(
    thresholds.riskQuantileAlpha,
    thresholds.riskQuantileAlphaRational,
  )
  const exactPmfByCh = new Map<string, { points: Array<{ margin: number, count: bigint }>, denominator: bigint }>()
  const candidateMargins = new Set<number>([stage0Margin])

  const getExactMarginPmf = (
    ch: ResourceChannel,
  ): { points: Array<{ margin: number, count: bigint }>, denominator: bigint } => {
    const cached = exactPmfByCh.get(ch.channelId)
    if (cached)
      return cached
    const upperLossPmf = convolve1DChannelLossExactBinned(steps, ch.channelId, 'upward')
    const initBal = initialBalances.get(ch.channelId) ?? 0
    const reserve = getChannelSafetyReserve(ch, thresholds)
    const scale = getChannelScale(ch)
    const mapped = {
      denominator: upperLossPmf.denominator,
      points: upperLossPmf.points.map((pt) => {
        const m = (initBal - pt.loss - reserve) / scale
        candidateMargins.add(m)
        return { margin: m, count: pt.count }
      }),
    }
    exactPmfByCh.set(ch.channelId, mapped)
    return mapped
  }

  const probMarginLeqExact = (
    ch: ResourceChannel,
    thresholdM: number,
  ): { num: bigint, den: bigint } => {
    const exact = getExactMarginPmf(ch)
    let cnt = 0n
    for (const pt of exact.points) {
      if (pt.margin <= thresholdM)
        cnt += pt.count
    }
    return { num: cnt, den: exact.denominator }
  }

  const groupedIds = new Set<string>()
  const activeGroups: Array<{ channels: ResourceChannel[], failuresNeeded: number }> = []
  for (const req of capabilityRequirements) {
    const members: ResourceChannel[] = []
    for (const chId of req.channelIds) {
      groupedIds.add(chId)
      const ch = getOwnRecordValue(allChannels, chId)
      if (ch?.estimate && initialBalances.has(chId)) {
        getExactMarginPmf(ch)
        members.push(ch)
      }
    }
    if (members.length >= req.minSatisfiedCount) {
      activeGroups.push({
        channels: members,
        failuresNeeded: Math.max(1, members.length - req.minSatisfiedCount + 1),
      })
    }
  }

  const ungroupedCritical: ResourceChannel[] = []
  for (const ch of registeredCriticalChannels) {
    if (groupedIds.has(ch.channelId) || !ch.estimate || !initialBalances.has(ch.channelId))
      continue
    getExactMarginPmf(ch)
    ungroupedCritical.push(ch)
  }

  const sortedThresholds = [...candidateMargins].sort((a, b) => a - b)
  for (const m of sortedThresholds) {
    let unionNum = 0n
    let unionDen = 1n
    for (const ch of ungroupedCritical) {
      const p = probMarginLeqExact(ch, m)
      const nextSum = addExactRationals(unionNum, unionDen, p.num, p.den)
      unionNum = nextSum.num
      unionDen = nextSum.den
    }
    for (const grp of activeGroups) {
      const memberProbs = grp.channels.map(ch => probMarginLeqExact(ch, m))
      const cappedGrp = computeTightGroupFailureUpperBoundExact(memberProbs, grp.failuresNeeded)
      const nextUnion = addExactRationals(unionNum, unionDen, cappedGrp.num, cappedGrp.den)
      unionNum = nextUnion.num
      unionDen = nextUnion.den
    }
    if (unionNum * alphaDen >= alphaNum * unionDen)
      return Math.min(stage0Margin, m)
  }

  return Math.min(stage0Margin, sortedThresholds[sortedThresholds.length - 1] ?? stage0Margin)
}

function evaluateConvolvedSurvivalPositiveBalanceBound(
  steps: ReadonlyArray<ResolvedStepRisk>,
  initialBalances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  capabilityRequirements: readonly CapabilityGroupRequirement[],
  alpha: number,
  rationalOverride?: RiskQuantileAlphaRational,
): number {
  const initialSurvCheck = computeEffectiveSurvivalBalance(
    initialBalances,
    initialBalances,
    allChannels,
    capabilityRequirements,
  )
  if (!initialSurvCheck.hasSurvivalConstraint)
    return Number.POSITIVE_INFINITY
  if (initialSurvCheck.minSurvival <= 0)
    return initialSurvCheck.minSurvival

  // Unified with `<= 4096` `computeEffectiveSurvivalBalance`: when `initialSurvCheck.minSurvival > 0`,
  // every ungrouped survival channel, mandatory `k-of-n` member, and unconfirmed group member is
  // already strictly positive (`initBal > 0`); any channel with `initBal <= 0` is an already-downed
  // optional member of a satisfied substitutable capability group (e.g. `1-of-2 [X=0, Y=100]`) and
  // does not violate group survival unless an initially-positive member drops to `<= 0`.
  let minPost = Number.POSITIVE_INFINITY
  for (const ch of getOrderedChannels(allChannels)) {
    if (!isTerminalSurvivalChannel(ch) || !ch.estimate || !initialBalances.has(ch.channelId))
      continue
    const initBal = initialBalances.get(ch.channelId)!
    if (initBal <= 0)
      continue
    const upperLossPmf = convolve1DChannelLossExactBinned(steps, ch.channelId, 'upward')
    const upperLoss = -computeExactRationalLowerQuantile(
      upperLossPmf.points.map(pt => ({ value: -pt.loss, count: pt.count })),
      upperLossPmf.denominator,
      alpha,
      rationalOverride,
    )
    minPost = Math.min(minPost, initBal - Math.max(0, upperLoss))
  }
  return Number.isFinite(minPost) ? minPost : initialSurvCheck.minSurvival
}

function evaluateTrajectoryQuantileMargin(
  stepSampleSets: ReadonlyArray<ResolvedStepRisk | 'unknown'>,
  initialBalances: ReadonlyMap<string, number>,
  allChannels: Record<string, ResourceChannel>,
  registeredCriticalChannels: readonly ResourceChannel[],
  capabilityRequirements: readonly CapabilityGroupRequirement[],
  thresholds: HomeostaticLogisticsThresholds,
): TrajectoryQuantileOutcome {
  const stage0 = evaluateStageCapabilities(
    initialBalances,
    allChannels,
    registeredCriticalChannels,
    capabilityRequirements,
    thresholds,
  )
  if (stage0.status === 'unconfirmed') {
    return {
      kind: 'insufficient_evidence',
      bottleneckChannelId: stage0.bottleneckChannelId,
    }
  }

  if (registeredCriticalChannels.length === 0 && capabilityRequirements.length === 0) {
    return {
      kind: 'evaluated',
      quantileMargin: 1,
      minSurvivalBalanceAfter: Number.POSITIVE_INFINITY,
    }
  }

  for (const samples of stepSampleSets) {
    if (samples === 'unknown') {
      return {
        kind: 'insufficient_evidence',
        ...(stage0.bottleneckChannelId ? { bottleneckChannelId: stage0.bottleneckChannelId } : {}),
      }
    }
  }

  const validSteps = stepSampleSets as ReadonlyArray<ResolvedStepRisk>
  const initialSurvCheck = computeEffectiveSurvivalBalance(
    initialBalances,
    initialBalances,
    allChannels,
    capabilityRequirements,
  )

  if (validSteps.length === 0) {
    return {
      kind: 'evaluated',
      quantileMargin: stage0.margin,
      minSurvivalBalanceAfter: initialSurvCheck.minSurvival,
      ...(stage0.bottleneckChannelId ? { bottleneckChannelId: stage0.bottleneckChannelId } : {}),
    }
  }

  let hasOverflow = false
  let product = 1
  let totalDenominator = 1n
  for (const step of validSteps) {
    if (step.outcomes.length === 0 || step.denominator <= 0n) {
      return {
        kind: 'insufficient_evidence',
        ...(stage0.bottleneckChannelId ? { bottleneckChannelId: stage0.bottleneckChannelId } : {}),
      }
    }
    totalDenominator *= step.denominator
    if (step.exactJointOverflow) {
      hasOverflow = true
      break
    }
    product *= step.outcomes.length
    if (product > MAX_EXACT_SCENARIO_PRODUCT) {
      hasOverflow = true
      break
    }
  }

  if (hasOverflow) {
    const frechetMargin = evaluateConvolvedFrechetLowerMargin(
      validSteps,
      initialBalances,
      allChannels,
      registeredCriticalChannels,
      capabilityRequirements,
      thresholds,
      stage0.margin,
    )

    if (initialSurvCheck.hasSurvivalConstraint && validSteps.length === 1) {
      const { num: alphaNum, den: alphaDen } = parseAlphaToExactRational(
        thresholds.riskQuantileAlpha,
        thresholds.riskQuantileAlphaRational,
      )
      const exactSingle = computeSingleStepExactJointFatalRational(
        validSteps[0]!,
        initialBalances,
        allChannels,
        capabilityRequirements,
      )
      if (exactSingle.hasConstraint && exactSingle.fatalNum * alphaDen >= alphaNum * exactSingle.totalDen) {
        return {
          kind: 'evaluated',
          quantileMargin: Math.min(0, frechetMargin),
          minSurvivalBalanceAfter: 0,
          ...(stage0.bottleneckChannelId ? { bottleneckChannelId: stage0.bottleneckChannelId } : {}),
        }
      }
      const rawMinSurvSingle = evaluateConvolvedSurvivalPositiveBalanceBound(
        validSteps,
        initialBalances,
        allChannels,
        capabilityRequirements,
        thresholds.riskQuantileAlpha,
        thresholds.riskQuantileAlphaRational,
      )
      return {
        kind: 'evaluated',
        quantileMargin: frechetMargin,
        minSurvivalBalanceAfter: Math.max(Number.MIN_VALUE, rawMinSurvSingle),
        ...(stage0.bottleneckChannelId ? { bottleneckChannelId: stage0.bottleneckChannelId } : {}),
      }
    }

    if (
      initialSurvCheck.hasSurvivalConstraint
      && isProven1DSurvivalFatal(
        validSteps,
        initialBalances,
        allChannels,
        capabilityRequirements,
        thresholds.riskQuantileAlpha,
        thresholds.riskQuantileAlphaRational,
      )
    ) {
      return {
        kind: 'evaluated',
        quantileMargin: Math.min(0, frechetMargin),
        minSurvivalBalanceAfter: 0,
        ...(stage0.bottleneckChannelId ? { bottleneckChannelId: stage0.bottleneckChannelId } : {}),
      }
    }

    if (
      initialSurvCheck.hasSurvivalConstraint
      && isConvolvedSurvivalUnionFatal(
        validSteps,
        initialBalances,
        allChannels,
        capabilityRequirements,
        thresholds.riskQuantileAlpha,
        thresholds.riskQuantileAlphaRational,
      )
    ) {
      return {
        kind: 'insufficient_evidence',
        ...(stage0.bottleneckChannelId ? { bottleneckChannelId: stage0.bottleneckChannelId } : {}),
      }
    }

    if (initialSurvCheck.hasSurvivalConstraint) {
      const rawMinSurvBound = evaluateConvolvedSurvivalPositiveBalanceBound(
        validSteps,
        initialBalances,
        allChannels,
        capabilityRequirements,
        thresholds.riskQuantileAlpha,
        thresholds.riskQuantileAlphaRational,
      )
      if (rawMinSurvBound <= 0) {
        return {
          kind: 'insufficient_evidence',
          ...(stage0.bottleneckChannelId ? { bottleneckChannelId: stage0.bottleneckChannelId } : {}),
        }
      }
      return {
        kind: 'evaluated',
        quantileMargin: frechetMargin,
        minSurvivalBalanceAfter: rawMinSurvBound,
        ...(stage0.bottleneckChannelId ? { bottleneckChannelId: stage0.bottleneckChannelId } : {}),
      }
    }

    return {
      kind: 'evaluated',
      quantileMargin: frechetMargin,
      minSurvivalBalanceAfter: Number.POSITIVE_INFINITY,
      ...(stage0.bottleneckChannelId ? { bottleneckChannelId: stage0.bottleneckChannelId } : {}),
    }
  }

  const countedMargins: Array<{ value: number, count: bigint }> = []
  const countedMinSurvivals: Array<{ value: number, count: bigint }> = []
  const bottleneckCounts = new Map<string, bigint>()
  const indices = Array.from({ length: validSteps.length }, () => 0)

  const enumerate = (depth: number, accCount: bigint): void => {
    if (depth === validSteps.length) {
      const balances = new Map(initialBalances)
      let minMargin = stage0.margin
      let worstCh = stage0.bottleneckChannelId
      let minSurvival = initialSurvCheck.minSurvival

      for (let stepIdx = 0; stepIdx < validSteps.length; stepIdx += 1) {
        const outcome = validSteps[stepIdx]!.outcomes[indices[stepIdx]!]!
        for (const loss of outcome.losses) {
          if (balances.has(loss.channelId))
            balances.set(loss.channelId, balances.get(loss.channelId)! - loss.amount)
        }
        const stepSurv = computeEffectiveSurvivalBalance(
          balances,
          initialBalances,
          allChannels,
          capabilityRequirements,
        )
        minSurvival = Math.min(minSurvival, stepSurv.minSurvival)

        const stageEval = evaluateStageCapabilities(
          balances,
          allChannels,
          registeredCriticalChannels,
          capabilityRequirements,
          thresholds,
        )
        if (stageEval.status === 'evaluated' && stageEval.margin < minMargin) {
          minMargin = stageEval.margin
          worstCh = stageEval.bottleneckChannelId
        }
      }

      countedMargins.push({ value: minMargin, count: accCount })
      countedMinSurvivals.push({ value: minSurvival, count: accCount })
      if (worstCh && minMargin <= thresholds.exitThresholdH)
        bottleneckCounts.set(worstCh, (bottleneckCounts.get(worstCh) ?? 0n) + accCount)
      return
    }

    const stepOutcomes = validSteps[depth]!.outcomes
    for (let i = 0; i < stepOutcomes.length; i += 1) {
      indices[depth] = i
      enumerate(depth + 1, accCount * stepOutcomes[i]!.count)
    }
  }

  enumerate(0, 1n)

  const quantileMargin = computeExactRationalLowerQuantile(
    countedMargins,
    totalDenominator,
    thresholds.riskQuantileAlpha,
    thresholds.riskQuantileAlphaRational,
  )
  const quantileMinSurvival = initialSurvCheck.hasSurvivalConstraint
    ? computeExactRationalLowerQuantile(
        countedMinSurvivals,
        totalDenominator,
        thresholds.riskQuantileAlpha,
        thresholds.riskQuantileAlphaRational,
      )
    : Number.POSITIVE_INFINITY

  let topBottleneck: string | undefined
  let topCount = -1n
  for (const ch of getOrderedChannels(allChannels)) {
    const cnt = bottleneckCounts.get(ch.channelId)
    if (cnt !== undefined && cnt > topCount) {
      topCount = cnt
      topBottleneck = ch.channelId
    }
  }

  return {
    kind: 'evaluated',
    quantileMargin,
    minSurvivalBalanceAfter: quantileMinSurvival,
    ...(topBottleneck ?? stage0.bottleneckChannelId
      ? { bottleneckChannelId: topBottleneck ?? stage0.bottleneckChannelId }
      : {}),
  }
}

interface CandidatePath {
  targetNode: string
  anchorId?: string
  edges: RouteEdgeEvidence[]
  heuristicScalarCost: number
  tailTruncated?: boolean
}

interface CandidatePathSearchResult {
  paths: CandidatePath[]
  truncatedFirstStepKeys: string[]
  anyTruncated: boolean
}

function estimateScalarSamplesConservativeCost(
  stepRisk: ResolvedStepRisk | 'unknown',
  criticalChannels: readonly ResourceChannel[],
  alpha: number,
  rationalOverride?: RiskQuantileAlphaRational,
): number {
  if (stepRisk === 'unknown')
    return 1000
  if (criticalChannels.length === 0)
    return 0.01

  let maxUpperLossFrac = 0
  for (const ch of criticalChannels) {
    const exact1D = computeExactStep1DChannelMaxPmf(stepRisk, ch.channelId)
    const upperLoss = -computeExactRationalLowerQuantile(
      exact1D.points.map(pt => ({ value: -pt.loss, count: pt.count })),
      exact1D.denominator,
      alpha,
      rationalOverride,
    )
    maxUpperLossFrac = Math.max(maxUpperLossFrac, Math.max(0, upperLoss) / getChannelScale(ch))
  }

  return maxUpperLossFrac + 0.001
}

function computePostStepConservativeBalances(
  stepRisk: ResolvedStepRisk,
  preBalances: ReadonlyMap<string, number>,
  alpha: number,
  rationalOverride?: RiskQuantileAlphaRational,
): Map<string, number> {
  const postBalances = new Map<string, number>()
  for (const [chId, bal] of preBalances.entries()) {
    const exact1D = computeExactStep1DChannelMaxPmf(stepRisk, chId)
    const upperLoss = -computeExactRationalLowerQuantile(
      exact1D.points.map(pt => ({ value: -pt.loss, count: pt.count })),
      exact1D.denominator,
      alpha,
      rationalOverride,
    )
    postBalances.set(chId, bal - Math.max(0, upperLoss))
  }
  return postBalances
}

function areResolvedStepRisksDistributionEquivalent(
  a: ResolvedStepRisk | 'unknown',
  b: ResolvedStepRisk | 'unknown',
): boolean {
  if (a === 'unknown' || b === 'unknown')
    return a === b
  if (
    a.exactJointOverflow !== b.exactJointOverflow
    || a.outcomes.length !== b.outcomes.length
    || a.denominator !== b.denominator
  ) {
    return false
  }
  if (a.exactJointOverflow)
    return false
  const matchedB = Array.from({ length: b.outcomes.length }, () => false)
  for (const outA of a.outcomes) {
    let found = false
    for (let j = 0; j < b.outcomes.length; j += 1) {
      const outB = b.outcomes[j]!
      if (!matchedB[j] && outA.count === outB.count && areLossVectorsEquivalent(outA.losses, outB.losses)) {
        matchedB[j] = true
        found = true
        break
      }
    }
    if (!found)
      return false
  }
  return true
}

function findCandidateDirectedPathsWithMeta(
  state: HomeostaticLogisticsState,
  startNode: string,
  targetNodes: ReadonlyMap<string, string>,
  criticalChannels: readonly ResourceChannel[],
  riskResolver: DecisionEdgeRiskResolver,
  predicateCtx?: SemanticPredicateContext,
): CandidatePathSearchResult {
  if (targetNodes.has(startNode)) {
    return {
      paths: [{
        targetNode: startNode,
        anchorId: targetNodes.get(startNode),
        edges: [],
        heuristicScalarCost: 0,
      }],
      truncatedFirstStepKeys: [],
      anyTruncated: false,
    }
  }

  const outgoingByNode = new Map<string, RouteEdgeEvidence[]>()
  const reverseAdj = new Map<string, string[]>()
  for (const rawEdge of getOrderedRouteEdges(state.routeEdges)) {
    const edge = normalizeRouteEdgeEvidence(rawEdge, state.channels)
    if (classifyEdgeVerification(edge, predicateCtx) !== 'verified_traversable')
      continue
    const list = outgoingByNode.get(edge.fromNode) ?? []
    list.push(edge)
    outgoingByNode.set(edge.fromNode, list)

    const rev = reverseAdj.get(edge.toNode) ?? []
    rev.push(edge.fromNode)
    reverseAdj.set(edge.toNode, rev)
  }

  // `P1-NEW-02` Step 1: Exact O(V + E) reverse-reachability pre-filter toward `targetNodes`
  // so unreachable deep parallel graphs (e.g. 10 layers x 5 parallel actions = 5^10 combinations)
  // terminate immediately with 0 wasted expansions and `truncated = false`!
  const canReachAnyTarget = new Set<string>()
  const revQueue: string[] = []
  for (const tNode of targetNodes.keys()) {
    if (!canReachAnyTarget.has(tNode)) {
      canReachAnyTarget.add(tNode)
      revQueue.push(tNode)
    }
  }
  while (revQueue.length > 0) {
    const curr = revQueue.shift()!
    for (const prev of reverseAdj.get(curr) ?? []) {
      if (!canReachAnyTarget.has(prev)) {
        canReachAnyTarget.add(prev)
        revQueue.push(prev)
      }
    }
  }

  if (!canReachAnyTarget.has(startNode)) {
    return {
      paths: [],
      truncatedFirstStepKeys: [],
      anyTruncated: false,
    }
  }

  interface SearchItem {
    node: string
    nodeSeq: string[]
    edges: RouteEdgeEvidence[]
    visited: Set<string>
    cost: number
  }

  interface TailSearchOutcome {
    paths: CandidatePath[]
    truncated: boolean
  }

  const MAX_SAFETY_TAIL_RETURN_PATHS = Math.max(64, MAX_CANDIDATE_RETURN_PATHS)
  const MAX_TAIL_SEARCH_EXPANSIONS = 512
  const MAX_TOTAL_SEARCH_EXPANSIONS = 2048
  let totalExpansionsUsed = 0

  const edgeHeuristicCostCache = new Map<RouteEdgeEvidence, number>()
  const computeEdgeHeuristicCost = (edge: RouteEdgeEvidence): number => {
    const cached = edgeHeuristicCostCache.get(edge)
    if (cached !== undefined)
      return cached
    const stepSamples = riskResolver.resolveEdgeSamples(edge)
    const cost = estimateScalarSamplesConservativeCost(
      stepSamples,
      criticalChannels,
      state.thresholds.riskQuantileAlpha,
      state.thresholds.riskQuantileAlphaRational,
    )
    edgeHeuristicCostCache.set(edge, cost)
    return cost
  }

  // `P1-NEW-02` Step 2: Deduplicate tail parallel multi-edges `(u -> v)` that induce the exact
  // same projected `ResolvedStepRisk` AND exact same physical-envelope `ResolvedStepRisk`
  // (collapsing identical parallel actions without losing any distinct multi-channel profile!).
  const tailPrunedOutgoingByNode = new Map<string, RouteEdgeEvidence[]>()
  const getTailPrunedOutgoing = (u: string): RouteEdgeEvidence[] => {
    const cached = tailPrunedOutgoingByNode.get(u)
    if (cached)
      return cached
    const rawList = outgoingByNode.get(u) ?? []
    const keptByDest = new Map<string, Array<{
      edge: RouteEdgeEvidence
      samples: ResolvedStepRisk | 'unknown'
      envSamples: ResolvedStepRisk | 'unknown'
    }>>()
    const kept: RouteEdgeEvidence[] = []
    for (const edge of rawList) {
      if (!canReachAnyTarget.has(edge.toNode))
        continue
      const samples = riskResolver.resolveEdgeSamples(edge)
      const envSamples = resolvePhysicalEnvelopeStepRiskForState(riskResolver, { step: edge, samples })
      const bucket = keptByDest.get(edge.toNode) ?? []
      const isExactDuplicateRisk = samples !== 'unknown'
        && envSamples !== 'unknown'
        && bucket.some(
          prev =>
            areResolvedStepRisksDistributionEquivalent(prev.samples, samples)
            && areResolvedStepRisksDistributionEquivalent(prev.envSamples, envSamples),
        )
      if (isExactDuplicateRisk)
        continue
      bucket.push({ edge, samples, envSamples })
      keptByDest.set(edge.toNode, bucket)
      kept.push(edge)
    }
    tailPrunedOutgoingByNode.set(u, kept)
    return kept
  }

  const findTailPathsFromMid = (midNode: string): TailSearchOutcome => {
    if (targetNodes.has(midNode)) {
      return {
        paths: [{
          targetNode: midNode,
          anchorId: targetNodes.get(midNode),
          edges: [],
          heuristicScalarCost: 0,
        }],
        truncated: false,
      }
    }
    if (!canReachAnyTarget.has(midNode)) {
      return {
        paths: [],
        truncated: false,
      }
    }

    const queue: SearchItem[] = [{
      node: midNode,
      nodeSeq: [midNode],
      edges: [],
      visited: new Set([startNode, midNode]),
      cost: 0,
    }]
    const tailFound: CandidatePath[] = []
    const distinctNodeSeqsPerNode = new Map<string, Set<string>>()
    let truncated = false
    let localExpansions = 0

    while (
      queue.length > 0
      && tailFound.length < MAX_SAFETY_TAIL_RETURN_PATHS
      && localExpansions < MAX_TAIL_SEARCH_EXPANSIONS
      && totalExpansionsUsed < MAX_TOTAL_SEARCH_EXPANSIONS
    ) {
      let bestIdx = 0
      for (let qIdx = 1; qIdx < queue.length; qIdx += 1) {
        const cand = queue[qIdx]!
        const best = queue[bestIdx]!
        if (cand.cost < best.cost || (cand.cost === best.cost && cand.edges.length < best.edges.length))
          bestIdx = qIdx
      }
      const curr = queue[bestIdx]!
      queue.splice(bestIdx, 1)

      if (targetNodes.has(curr.node)) {
        tailFound.push({
          targetNode: curr.node,
          anchorId: targetNodes.get(curr.node),
          edges: curr.edges,
          heuristicScalarCost: curr.cost,
        })
        continue
      }

      const seqKey = JSON.stringify(curr.nodeSeq)
      const seenSeqs = distinctNodeSeqsPerNode.get(curr.node) ?? new Set<string>()
      if (!seenSeqs.has(seqKey)) {
        if (seenSeqs.size >= 4) {
          truncated = true
          continue
        }
        seenSeqs.add(seqKey)
        distinctNodeSeqsPerNode.set(curr.node, seenSeqs)
      }

      localExpansions += 1
      totalExpansionsUsed += 1

      for (const edge of getTailPrunedOutgoing(curr.node)) {
        if (curr.visited.has(edge.toNode))
          continue
        const stepCost = computeEdgeHeuristicCost(edge)
        const nextVisited = new Set(curr.visited)
        nextVisited.add(edge.toNode)
        queue.push({
          node: edge.toNode,
          nodeSeq: [...curr.nodeSeq, edge.toNode],
          edges: [...curr.edges, edge],
          visited: nextVisited,
          cost: curr.cost + stepCost,
        })
      }
    }

    if (queue.length > 0)
      truncated = true

    return {
      paths: tailFound,
      truncated,
    }
  }

  const tailCache = new Map<string, TailSearchOutcome>()
  const found: CandidatePath[] = []
  const truncatedFirstStepKeys: string[] = []
  const seenTruncatedKeys = new Set<string>()
  let anyTruncated = false
  const addTruncatedKey = (k: string): void => {
    if (!seenTruncatedKeys.has(k)) {
      seenTruncatedKeys.add(k)
      truncatedFirstStepKeys.push(k)
    }
  }

  for (const firstEdge of outgoingByNode.get(startNode) ?? []) {
    if (firstEdge.toNode === startNode || !canReachAnyTarget.has(firstEdge.toNode))
      continue
    let tailRes = tailCache.get(firstEdge.toNode)
    if (!tailRes) {
      tailRes = findTailPathsFromMid(firstEdge.toNode)
      tailCache.set(firstEdge.toNode, tailRes)
    }
    if (tailRes.truncated) {
      anyTruncated = true
      addTruncatedKey(makeStepTripletKey(firstEdge.fromNode, firstEdge.actionSignature, firstEdge.toNode))
      addTruncatedKey(makeRouteEdgeKey(
        firstEdge.fromNode,
        firstEdge.actionSignature,
        firstEdge.toNode,
        firstEdge.contextKey,
        firstEdge.implicitContextKey,
      ))
    }
    if (tailRes.paths.length === 0)
      continue
    const firstCost = computeEdgeHeuristicCost(firstEdge)
    for (const tail of tailRes.paths) {
      found.push({
        targetNode: tail.targetNode,
        anchorId: tail.anchorId,
        edges: [firstEdge, ...tail.edges],
        heuristicScalarCost: firstCost + tail.heuristicScalarCost,
        ...(tailRes.truncated ? { tailTruncated: true } : {}),
      })
    }
  }

  found.sort((a, b) => a.heuristicScalarCost - b.heuristicScalarCost || a.edges.length - b.edges.length)
  return {
    paths: found,
    truncatedFirstStepKeys,
    anyTruncated,
  }
}

function toRouteSteps(edges: readonly RouteEdgeEvidence[]): LogisticsRouteStep[] {
  return edges.map(e => ({
    fromNode: e.fromNode,
    toNode: e.toNode,
    actionSignature: e.actionSignature,
    contextKey: e.contextKey,
    ...(e.implicitContextKey ? { implicitContextKey: true } : {}),
  }))
}

interface VetoableStepDescriptor {
  step?: {
    fromNode: string
    actionSignature: string
    toNode: string
    contextKey?: string
    implicitContextKey?: boolean
    unexploredDestination?: boolean
  }
  samples: ResolvedStepRisk | 'unknown'
}

type PhysicalSequenceVetoResult = 'safe' | 'proven_fatal' | 'unconfirmed_overflow'

function resolvePhysicalEnvelopeStepRiskForState(
  riskResolver: DecisionEdgeRiskResolver,
  stepDesc: VetoableStepDescriptor,
): ResolvedStepRisk | 'unknown' {
  if (!stepDesc.step)
    return stepDesc.samples
  const wildcardRisk = riskResolver.resolveOptionSamples({
    optionId: JSON.stringify([
      stepDesc.step.unexploredDestination ? 1 : 0,
      stepDesc.step.fromNode,
      stepDesc.step.actionSignature,
      stepDesc.step.unexploredDestination ? null : stepDesc.step.toNode,
    ]),
    fromNode: stepDesc.step.fromNode,
    toNode: stepDesc.step.toNode,
    actionSignature: stepDesc.step.actionSignature,
    ...(stepDesc.step.unexploredDestination ? { unexploredDestination: true } : {}),
  })
  if (wildcardRisk !== 'unknown')
    return wildcardRisk
  return stepDesc.samples
}

function advanceRunningBalancesConservativelyForState(
  state: HomeostaticLogisticsState,
  riskResolver: DecisionEdgeRiskResolver,
  item: VetoableStepDescriptor,
  preBalances: ReadonlyMap<string, number>,
): Map<string, number> {
  let nextBalances = new Map(preBalances)
  if (item.samples !== 'unknown' && item.samples.outcomes.length > 0) {
    nextBalances = computePostStepConservativeBalances(
      item.samples,
      preBalances,
      state.thresholds.riskQuantileAlpha,
      state.thresholds.riskQuantileAlphaRational,
    )
  }
  const envRisk = resolvePhysicalEnvelopeStepRiskForState(riskResolver, item)
  if (envRisk !== 'unknown' && envRisk.outcomes.length > 0) {
    const wildcardPost = computePostStepConservativeBalances(
      envRisk,
      preBalances,
      state.thresholds.riskQuantileAlpha,
      state.thresholds.riskQuantileAlphaRational,
    )
    for (const [chId, wBal] of wildcardPost.entries()) {
      const curr = nextBalances.get(chId) ?? wBal
      nextBalances.set(chId, Math.min(curr, wBal))
    }
  }
  return nextBalances
}

function evaluateMultiHopPhysicalSequenceSafetyForState(
  state: HomeostaticLogisticsState,
  riskResolver: DecisionEdgeRiskResolver,
  validatedCapabilityRequirements: readonly CapabilityGroupRequirement[],
  sequence: ReadonlyArray<VetoableStepDescriptor>,
  initialBalances: ReadonlyMap<string, number>,
): PhysicalSequenceVetoResult {
  let runningBalances: ReadonlyMap<string, number> = new Map(initialBalances)
  const envelopePrefix: ResolvedStepRisk[] = []
  let sawAmbiguousOverflow = false
  for (const item of sequence) {
    if (item.step && riskResolver.isStepVetoedAsFatal(item.step, runningBalances))
      return 'proven_fatal'
    runningBalances = advanceRunningBalancesConservativelyForState(state, riskResolver, item, runningBalances)
    const envRisk = resolvePhysicalEnvelopeStepRiskForState(riskResolver, item)
    if (envRisk !== 'unknown' && (envRisk.outcomes.length > 0 || envRisk.rawSources.length > 0)) {
      envelopePrefix.push(envRisk)
      const prefixVerdict = classifyTrajectorySurvivalFatality(
        envelopePrefix,
        initialBalances,
        state,
        validatedCapabilityRequirements,
      )
      if (prefixVerdict === 'proven_fatal')
        return 'proven_fatal'
      if (prefixVerdict === 'ambiguous_overflow')
        sawAmbiguousOverflow = true
    }
  }
  return sawAmbiguousOverflow ? 'unconfirmed_overflow' : 'safe'
}

function buildBalanceMap(
  allChannels: Record<string, ResourceChannel>,
  useFullCapacity: boolean,
): Map<string, number> {
  const balances = new Map<string, number>()
  for (const ch of getOrderedChannels(allChannels)) {
    if (!ch.estimate)
      continue
    const val = useFullCapacity
      ? (ch.estimate.capacity ?? ch.estimate.upper)
      : ch.estimate.lower
    balances.set(ch.channelId, val)
  }
  return balances
}

export interface ActiveFrontierContext {
  campaignId: string
  timelineEpoch: number
  parentGoalId: string
  activeObjectiveId: string
  linkedLeadIds?: readonly string[]
  frontierFingerprint?: string
  resumePredicates?: readonly SemanticPredicate[]
  remainingActiveBudget: number
  progressEvidenceRefs?: readonly string[]
}

export interface EvaluateHomeostaticLogisticsParams {
  currentNode: string
  stepIndex: number
  proposedAdvance?: ProposedAdvanceOption
  nextFrontierPush?: ProposedAdvanceOption
  candidateUnexploredExits?: ReadonlyArray<CandidateUnexploredExitInput>
  frontierContext?: ActiveFrontierContext
  predicateCtx?: SemanticPredicateContext
}

function classifyCandidateExitIdentity(
  currentNode: string,
  candExit: CandidateUnexploredExitInput,
): {
  isUnexploredDestination: boolean
  hasKnownDestination: boolean
  toNode: string
  isWildcardContext: boolean
  isImplicitContext: boolean
  explicitContextKey: string | undefined
  outputContextKey: string
} {
  const isUnexploredDestination = candExit.unexploredDestination === true || candExit.toNode === undefined
  const hasKnownDestination = !isUnexploredDestination
  const toNode = hasKnownDestination
    ? candExit.toNode!
    : JSON.stringify([currentNode, candExit.actionSignature])
  const isWildcardContext = candExit.contextKey === undefined && candExit.implicitContextKey !== true
  const isImplicitContext = candExit.implicitContextKey === true || candExit.contextKey === undefined
  const explicitContextKey = isImplicitContext ? undefined : candExit.contextKey
  const outputContextKey = explicitContextKey ?? 'default'
  return {
    isUnexploredDestination,
    hasKnownDestination,
    toNode,
    isWildcardContext,
    isImplicitContext,
    explicitContextKey,
    outputContextKey,
  }
}

export interface EvaluateHomeostaticLogisticsResult {
  state: HomeostaticLogisticsState
  decision: LogisticsDecision
  sccSummary: DirectedGraphSccSummary
}

function findServiceableAnchorMap(
  state: HomeostaticLogisticsState,
  deficitChannelIds: readonly string[],
  predicateCtx?: SemanticPredicateContext,
): Map<string, string> {
  const byNode = new Map<string, string>()
  const indexedAnchors = getOrderedAnchors(state.anchors).map((anchor, orderIdx) => ({
    anchor,
    orderIdx,
  }))
  indexedAnchors.sort((a, b) => {
    const tierRank = (tier: VerifiedServiceAnchor['verification']): number =>
      tier === 'effect_verified' ? 2 : (tier === 'interface_verified' ? 1 : 0)
    return tierRank(b.anchor.verification) - tierRank(a.anchor.verification)
      || b.anchor.successfulUses - a.anchor.successfulUses
      || a.orderIdx - b.orderIdx
  })

  for (const { anchor } of indexedAnchors) {
    if (!isAnchorServiceableForDeficit(anchor, state, deficitChannelIds, predicateCtx))
      continue
    const nodeId = getAnchorNodeId(anchor)
    if (nodeId && !byNode.has(nodeId))
      byNode.set(nodeId, anchor.anchorId)
  }
  return byNode
}

function selectRecommendedFieldConversion(
  state: HomeostaticLogisticsState,
  deficitChannelIds: readonly string[],
  currentBalances: ReadonlyMap<string, number>,
  registeredCriticalChannels: readonly ResourceChannel[],
  validatedRequirements: readonly CapabilityGroupRequirement[],
  predicateCtx?: SemanticPredicateContext,
): string | undefined {
  const targetSet = new Set(deficitChannelIds)
  const epsilon = state.thresholds.causalVerificationEpsilon
  const preStage = evaluateStageCapabilities(
    currentBalances,
    state.channels,
    registeredCriticalChannels,
    validatedRequirements,
    state.thresholds,
  )

  for (const conv of getOrderedConversions(state.fieldConversions)) {
    if (!isConversionAffordable(conv, state.channels, predicateCtx))
      continue

    const postBalances = simulateConversionBalancesSafely(
      conv,
      currentBalances,
      state.channels,
      state.thresholds,
    )
    if (!postBalances)
      continue

    const postStage = evaluateStageCapabilities(
      postBalances,
      state.channels,
      registeredCriticalChannels,
      validatedRequirements,
      state.thresholds,
    )
    if (
      preStage.status === 'evaluated'
      && postStage.status === 'evaluated'
      && postStage.margin < preStage.margin
    ) {
      continue
    }

    if (
      doesConversionDegradeSurvivalMargin(
        conv,
        currentBalances,
        postBalances,
        state.channels,
        validatedRequirements,
        state.thresholds,
      )
    ) {
      continue
    }

    const helpsDeficit = [...postBalances.entries()].some(([chId, postVal]) => {
      const preVal = currentBalances.get(chId) ?? 0
      if (postVal <= preVal + epsilon)
        return false
      const ch = getOwnRecordValue(state.channels, chId)
      if (!ch || (!isTerminalSurvivalChannel(ch) && ch.role !== 'survival' && ch.role !== 'action'))
        return false
      return targetSet.size === 0 || targetSet.has(chId)
    })

    if (helpsDeficit)
      return conv.conversionId
  }
  return undefined
}

function classifyAnchorDestinationNodes(
  state: HomeostaticLogisticsState,
  deficitChannelIds: readonly string[],
  predicateCtx?: SemanticPredicateContext,
  deadEndNonReturningNodes: ReadonlySet<string> = new Set(),
): {
  unverifiedCandidateAnchorNodes: Set<string>
  verifiedServiceableAnchorNodes: Set<string>
  genuineCandidateAnchorNodes: Set<string>
  knownUnserviceableAnchorNodes: Set<string>
} {
  const unverifiedCandidateAnchorNodes = new Set<string>()
  const verifiedServiceableAnchorNodes = new Set<string>()
  const genuineCandidateAnchorNodes = new Set<string>()
  const knownUnserviceableAnchorNodes = new Set<string>()

  for (const anchor of getOrderedAnchors(state.anchors)) {
    const nodeId = getAnchorNodeId(anchor)
    if (!nodeId)
      continue
    if (deadEndNonReturningNodes.has(nodeId))
      continue
    if (anchor.verification === 'candidate') {
      unverifiedCandidateAnchorNodes.add(nodeId)
      genuineCandidateAnchorNodes.add(nodeId)
    }
    else if (isAnchorServiceableForDeficit(anchor, state, deficitChannelIds, predicateCtx)) {
      verifiedServiceableAnchorNodes.add(nodeId)
      genuineCandidateAnchorNodes.add(nodeId)
    }
    else {
      knownUnserviceableAnchorNodes.add(nodeId)
    }
  }

  return {
    unverifiedCandidateAnchorNodes,
    verifiedServiceableAnchorNodes,
    genuineCandidateAnchorNodes,
    knownUnserviceableAnchorNodes,
  }
}

type UnserviceableAnchorTransitVerdict
  = | { kind: 'safe', bestMargin: number }
    | { kind: 'margin_below_threshold', bestMargin: number }
    | { kind: 'physical_joint_fatality' }
    | { kind: 'unconfirmed_overflow' }
    | { kind: 'insufficient_evidence' }
    | { kind: 'no_forward_exit' }

/**
 * Shared 2-step actual-topology survival & margin verification (`P0-02-B` & `P2-01`) for entering
 * & traversing beyond a known non-serviceable anchor node `destNode`, returning a structured
 * discriminated verdict (`safe` | `margin_below_threshold` | `physical_joint_fatality` |
 * `unconfirmed_overflow` | `insufficient_evidence` | `no_forward_exit`).
 */
function evaluateForwardTransitThroughUnserviceableAnchor(
  state: HomeostaticLogisticsState,
  originNode: string,
  destNode: string,
  entryStepDesc: VetoableStepDescriptor,
  combinedEntrySamples: ResolvedStepRisk | 'unknown',
  registeredCriticalChannels: readonly ResourceChannel[],
  validatedRequirements: readonly CapabilityGroupRequirement[],
  balances: ReadonlyMap<string, number>,
  riskResolver: DecisionEdgeRiskResolver,
  excludedStepKeys: ReadonlySet<string>,
  stage0Status: 'evaluated' | 'unconfirmed',
  minRequiredTwoStepQuantileMargin: number,
  predicateCtx?: SemanticPredicateContext,
  allowEqualThreshold = false,
  prefixStepDescs: ReadonlyArray<VetoableStepDescriptor> = [],
): UnserviceableAnchorTransitVerdict {
  const seqThroughEntry: VetoableStepDescriptor[] = [...prefixStepDescs, entryStepDesc]
  let postEntryBalances: ReadonlyMap<string, number> = new Map(balances)
  for (const d of seqThroughEntry) {
    postEntryBalances = advanceRunningBalancesConservativelyForState(
      state,
      riskResolver,
      d,
      postEntryBalances,
    )
  }
  const prefixSamples = prefixStepDescs.map(d => d.samples)
  const prefixEnvSamples = prefixStepDescs.map(d => resolvePhysicalEnvelopeStepRiskForState(riskResolver, d))
  const entryEnvSamples = resolvePhysicalEnvelopeStepRiskForState(riskResolver, entryStepDesc)

  let sawCandidateExit = false
  let sawSafeExit = false
  let bestSafeMargin = Number.NEGATIVE_INFINITY
  let sawMarginBelowThreshold = false
  let bestSubThresholdMargin = Number.NEGATIVE_INFINITY
  let sawInsufficientEvidence = false
  let sawUnconfirmedOverflow = false

  for (const rawOut of getOrderedRouteEdges(state.routeEdges)) {
    if (
      rawOut.fromNode !== destNode
      || rawOut.toNode === originNode
      || rawOut.toNode === destNode
    ) {
      continue
    }
    const normOut = normalizeRouteEdgeEvidence(rawOut, state.channels)
    if (classifyEdgeVerification(normOut, predicateCtx) !== 'verified_traversable')
      continue
    if (
      isStepInExcludedSet(
        excludedStepKeys,
        normOut.fromNode,
        normOut.actionSignature,
        normOut.toNode,
        getExplicitContextKey(normOut),
        Boolean(normOut.implicitContextKey),
      )
    ) {
      continue
    }
    sawCandidateExit = true
    const outSamples = riskResolver.resolveEdgeSamples(normOut)
    const outStepDesc: VetoableStepDescriptor = {
      step: normOut,
      samples: outSamples,
    }
    // `P0-02-B` & `P1-NEW-02`: Run cross-context physical envelope sequence check across
    // `[...prefixStepDescs, entryStepDesc, outStepDesc]` BEFORE any `combinedEntrySamples === 'unknown'`
    // or `outSamples === 'unknown'` check so unmeasured local context NEVER masks physical joint fatality!
    const physVerdict = evaluateMultiHopPhysicalSequenceSafetyForState(
      state,
      riskResolver,
      validatedRequirements,
      [...seqThroughEntry, outStepDesc],
      balances,
    )
    if (
      physVerdict === 'proven_fatal'
      || riskResolver.isStepVetoedAsFatal(normOut, balances)
      || riskResolver.isStepVetoedAsFatal(normOut, postEntryBalances)
    ) {
      continue
    }
    if (physVerdict === 'unconfirmed_overflow') {
      sawUnconfirmedOverflow = true
      continue
    }
    if (
      combinedEntrySamples === 'unknown'
      || outSamples === 'unknown'
      || !prefixSamples.every((s): s is ResolvedStepRisk => s !== 'unknown')
    ) {
      sawInsufficientEvidence = true
      continue
    }
    const knownSeqSamples: ResolvedStepRisk[] = [...prefixSamples, combinedEntrySamples, outSamples]
    const survFatality = classifyTrajectorySurvivalFatality(
      knownSeqSamples,
      balances,
      state,
      validatedRequirements,
    )
    if (survFatality === 'proven_fatal')
      continue
    if (survFatality === 'ambiguous_overflow') {
      sawUnconfirmedOverflow = true
      continue
    }
    const twoStepEval = evaluateTrajectoryQuantileMargin(
      knownSeqSamples,
      balances,
      state.channels,
      registeredCriticalChannels,
      validatedRequirements,
      state.thresholds,
    )
    const outEnvSamples = resolvePhysicalEnvelopeStepRiskForState(riskResolver, outStepDesc)
    const twoStepEnvEval = evaluateTrajectoryQuantileMargin(
      [...prefixEnvSamples, entryEnvSamples, outEnvSamples],
      balances,
      state.channels,
      registeredCriticalChannels,
      validatedRequirements,
      state.thresholds,
    )
    if (
      stage0Status === 'evaluated'
      && (twoStepEval.kind !== 'evaluated' || twoStepEnvEval.kind !== 'evaluated')
    ) {
      sawUnconfirmedOverflow = true
      continue
    }
    if (
      (twoStepEval.kind === 'evaluated' && twoStepEval.minSurvivalBalanceAfter <= 0)
      || (twoStepEnvEval.kind === 'evaluated' && twoStepEnvEval.minSurvivalBalanceAfter <= 0)
    ) {
      continue
    }
    const effectiveMargin = twoStepEval.kind === 'evaluated' && twoStepEnvEval.kind === 'evaluated'
      ? Math.min(twoStepEval.quantileMargin, twoStepEnvEval.quantileMargin)
      : (twoStepEval.kind === 'evaluated' ? twoStepEval.quantileMargin : 0)
    const failsThreshold = (marginVal: number): boolean =>
      allowEqualThreshold
        ? marginVal < minRequiredTwoStepQuantileMargin
        : marginVal <= minRequiredTwoStepQuantileMargin
    if (
      (twoStepEval.kind === 'evaluated' && failsThreshold(twoStepEval.quantileMargin))
      || (twoStepEnvEval.kind === 'evaluated' && failsThreshold(twoStepEnvEval.quantileMargin))
    ) {
      sawMarginBelowThreshold = true
      bestSubThresholdMargin = Math.max(bestSubThresholdMargin, effectiveMargin)
      continue
    }
    sawSafeExit = true
    bestSafeMargin = Math.max(bestSafeMargin, effectiveMargin)
  }

  if (sawSafeExit)
    return { kind: 'safe', bestMargin: bestSafeMargin }
  if (!sawCandidateExit)
    return { kind: 'no_forward_exit' }
  // `NEW P1-01`: Undecided (`insufficient_evidence` / `unconfirmed_overflow`) non-vetoed forward exits
  // MUST take precedence over `margin_below_threshold` when no safe exit has been found yet, so a shop
  // having one sub-threshold exit `W` (`-0.05`) plus an unmeasured exit `V` is never permanently
  // locked into `logisticsCycleInfeasible = true` before `V` is measured!
  if (sawInsufficientEvidence)
    return { kind: 'insufficient_evidence' }
  if (sawUnconfirmedOverflow)
    return { kind: 'unconfirmed_overflow' }
  if (sawMarginBelowThreshold)
    return { kind: 'margin_below_threshold', bestMargin: bestSubThresholdMargin }
  return { kind: 'physical_joint_fatality' }
}

/**
 * Shared real `[entry, exit]` 2-step forward lookahead check (`P0-02-B`) for known-destination
 * candidates whose entry is irreversible (`reverseReachability === 'blocked'` or no verified
 * return path `destNode ->* originNode`) and where `destNode` already has forward outgoing
 * topology in `state.routeEdges`.
 * Runs cross-context physical envelope fatality checks BEFORE any `outSamples === 'unknown'` or
 * unverified-arrival early exit so an unmeasured context `forward @new` NEVER masks proven
 * physical fatality on `forward @old` (`60 - 10 - 55 = -5`)!
 */
function isIrreversibleKnownForwardTopologyAllFatalOrAmbiguous(
  state: HomeostaticLogisticsState,
  originNode: string,
  destNode: string,
  actionSignature: string,
  entryStepDesc: VetoableStepDescriptor,
  combinedEntrySamples: ResolvedStepRisk | 'unknown',
  registeredCriticalChannels: readonly ResourceChannel[],
  validatedRequirements: readonly CapabilityGroupRequirement[],
  balances: ReadonlyMap<string, number>,
  riskResolver: DecisionEdgeRiskResolver,
  stage0Status: 'evaluated' | 'unconfirmed',
  isVerifiedSurvivalRecoveryDest: boolean,
  predicateCtx?: SemanticPredicateContext,
  includeReturnToOriginEscape = false,
): boolean {
  // `NEW P0-01`: Only a VERIFIED survival-recovery anchor at `destNode` may terminate physical
  // survival checks! Unverified `candidate` anchors retain exploration ranking bonus (`-0.5`)
  // without EVER exempting lethal irreversible forward topology (`100 - 10 - 95 = -5`)!
  if (isVerifiedSurvivalRecoveryDest)
    return false

  const entryExplicitlyBlocked = getOrderedRouteEdges(state.routeEdges).some(
    e =>
      e.fromNode === originNode
      && e.actionSignature === actionSignature
      && e.toNode === destNode
      && e.reverseReachability === 'blocked',
  )
  const lacksReturnToOrigin = !hasVerifiedDirectedPath(state, destNode, originNode, predicateCtx)
  if (!entryExplicitlyBlocked && !lacksReturnToOrigin && !includeReturnToOriginEscape)
    return false

  const candidateForwardEdges: Array<{ edge: RouteEdgeEvidence, status: EdgeVerificationStatus }> = []
  let sawAnyRecordedForwardEdge = false
  for (const rawOut of getOrderedRouteEdges(state.routeEdges)) {
    if (
      rawOut.fromNode !== destNode
      || rawOut.toNode === destNode
      || (!includeReturnToOriginEscape && rawOut.toNode === originNode)
    ) {
      continue
    }
    sawAnyRecordedForwardEdge = true
    const normOut = normalizeRouteEdgeEvidence(rawOut, state.channels)
    const status = classifyEdgeVerification(normOut, predicateCtx)
    if (status === 'blocked_preconditions')
      continue
    if (status === 'unverified_arrival' && normOut.traversalCount > 0 && normOut.successfulArrivalCount === 0)
      continue
    candidateForwardEdges.push({ edge: normOut, status })
  }

  if (!sawAnyRecordedForwardEdge)
    return false
  if (candidateForwardEdges.length === 0)
    return true

  const postEntryBalances = advanceRunningBalancesConservativelyForState(
    state,
    riskResolver,
    entryStepDesc,
    balances,
  )
  const entryEnvSamples = resolvePhysicalEnvelopeStepRiskForState(riskResolver, entryStepDesc)

  for (const { edge: outEdge, status } of candidateForwardEdges) {
    const outSamples = riskResolver.resolveEdgeSamples(outEdge)
    const outStepDesc: VetoableStepDescriptor = { step: outEdge, samples: outSamples }
    // `P0-02-B`: ALWAYS check cross-context physical envelope & post-entry step fatality FIRST,
    // BEFORE allowing an unmeasured entry (`combinedEntrySamples === 'unknown'`) or unmeasured
    // exit (`outSamples === 'unknown'` / `traversalCount === 0`) to prevent all-fatal classification!
    const seqPhys = evaluateMultiHopPhysicalSequenceSafetyForState(
      state,
      riskResolver,
      validatedRequirements,
      [entryStepDesc, outStepDesc],
      balances,
    )
    if (
      seqPhys !== 'safe'
      || riskResolver.isStepVetoedAsFatal(outEdge, balances)
      || riskResolver.isStepVetoedAsFatal(outEdge, postEntryBalances)
    ) {
      continue
    }
    const outEnvSamples = resolvePhysicalEnvelopeStepRiskForState(riskResolver, outStepDesc)
    if (entryEnvSamples !== 'unknown' && outEnvSamples !== 'unknown') {
      const twoStepEnvEval = evaluateTrajectoryQuantileMargin(
        [entryEnvSamples, outEnvSamples],
        balances,
        state.channels,
        registeredCriticalChannels,
        validatedRequirements,
        state.thresholds,
      )
      if (stage0Status === 'evaluated' && twoStepEnvEval.kind !== 'evaluated')
        continue
      if (
        twoStepEnvEval.kind === 'evaluated'
        && (
          twoStepEnvEval.minSurvivalBalanceAfter <= 0
          || twoStepEnvEval.quantileMargin <= state.thresholds.emergencyThreshold
        )
      ) {
        continue
      }
    }
    if (
      combinedEntrySamples === 'unknown'
      || (status === 'unverified_arrival' && outEdge.traversalCount === 0)
      || status === 'pending_preconditions'
      || outSamples === 'unknown'
    ) {
      return false
    }
    if (
      classifyTrajectorySurvivalFatality(
        [combinedEntrySamples, outSamples],
        balances,
        state,
        validatedRequirements,
      ) !== 'proven_safe'
    ) {
      continue
    }
    const twoStepEval = evaluateTrajectoryQuantileMargin(
      [combinedEntrySamples, outSamples],
      balances,
      state.channels,
      registeredCriticalChannels,
      validatedRequirements,
      state.thresholds,
    )
    if (stage0Status === 'evaluated' && twoStepEval.kind !== 'evaluated')
      continue
    if (
      twoStepEval.kind === 'evaluated'
      && (
        twoStepEval.minSurvivalBalanceAfter <= 0
        || twoStepEval.quantileMargin <= state.thresholds.emergencyThreshold
      )
    ) {
      continue
    }
    return false
  }

  return true
}

function selectConservationExplorationEdge(
  state: HomeostaticLogisticsState,
  currentNode: string,
  registeredCriticalChannels: readonly ResourceChannel[],
  validatedRequirements: readonly CapabilityGroupRequirement[],
  currentBalances: ReadonlyMap<string, number>,
  riskResolver: DecisionEdgeRiskResolver,
  deficitChannelIds: readonly string[],
  excludedStepKeys: ReadonlySet<string>,
  verifiedSurvivalRecoveryNodes: ReadonlySet<string>,
  candidateUnexploredExits?: EvaluateHomeostaticLogisticsParams['candidateUnexploredExits'],
  predicateCtx?: SemanticPredicateContext,
  deadEndNonReturningNodes: ReadonlySet<string> = new Set(),
  isCandidatePostStepReturnAllFatalOrAmbiguous?: (stepDesc: VetoableStepDescriptor, destNode: string) => boolean,
  isVerifiedSurvivalRecoveryAtArrival?: (stepDesc: VetoableStepDescriptor, destNode: string) => boolean,
  isUnanchoredWorld = false,
): LogisticsRouteStep | undefined {
  const { genuineCandidateAnchorNodes, knownUnserviceableAnchorNodes } = classifyAnchorDestinationNodes(
    state,
    deficitChannelIds,
    predicateCtx,
    deadEndNonReturningNodes,
  )

  interface MergedExitCandidate {
    step: LogisticsRouteStep
    explicitContextKey: string | undefined
    isWildcardContext: boolean
    fromHistory: boolean
    hasKnownDestination: boolean
    resolvedSamples: ResolvedStepRisk | 'unknown'
    isUnexplored: boolean
    blockedByPreconditions: boolean
    orderIdx: number
  }

  const mergedByFullKey = new Map<string, MergedExitCandidate>()
  let nextOrderIdx = 0

  for (const rawEdge of getOrderedRouteEdges(state.routeEdges)) {
    const edge = normalizeRouteEdgeEvidence(rawEdge, state.channels)
    if (edge.fromNode !== currentNode)
      continue
    const edgeStatus = classifyEdgeVerification(edge, predicateCtx)
    const explicitCtx = getExplicitContextKey(edge)
    const fullKey = JSON.stringify([0, edge.fromNode, edge.actionSignature, edge.toNode, explicitCtx ?? null])
    const resolvedSamples = riskResolver.resolveEdgeSamples(edge)
    const existingOrder = mergedByFullKey.get(fullKey)?.orderIdx ?? (nextOrderIdx++)
    mergedByFullKey.set(fullKey, {
      step: {
        fromNode: edge.fromNode,
        toNode: edge.toNode,
        actionSignature: edge.actionSignature,
        contextKey: edge.contextKey,
        ...(edge.implicitContextKey ? { implicitContextKey: true } : {}),
      },
      explicitContextKey: explicitCtx,
      isWildcardContext: false,
      fromHistory: true,
      hasKnownDestination: true,
      resolvedSamples,
      isUnexplored: edge.successfulArrivalCount === 0,
      blockedByPreconditions: edgeStatus === 'blocked_preconditions',
      orderIdx: existingOrder,
    })
  }

  for (const unexplored of candidateUnexploredExits ?? []) {
    if (unexplored.fromNode !== undefined && unexplored.fromNode !== currentNode)
      continue
    const candIdentity = classifyCandidateExitIdentity(currentNode, unexplored)
    const matchingExistingEntry = [...mergedByFullKey.entries()].find(([, entry]) =>
      entry.step.actionSignature === unexplored.actionSignature
      && (
        !candIdentity.hasKnownDestination
        || (entry.hasKnownDestination && entry.step.toNode === candIdentity.toNode)
      )
      && (
        entry.fromHistory
          ? (candIdentity.isWildcardContext || entry.explicitContextKey === candIdentity.explicitContextKey)
          : entry.explicitContextKey === candIdentity.explicitContextKey
      ),
    )

    if (matchingExistingEntry)
      continue

    const {
      explicitContextKey,
      outputContextKey,
      hasKnownDestination,
      toNode,
    } = candIdentity
    const fullKey = hasKnownDestination
      ? JSON.stringify([0, currentNode, unexplored.actionSignature, toNode, explicitContextKey ?? null])
      : JSON.stringify([1, currentNode, unexplored.actionSignature, null, explicitContextKey ?? null])
    const resolvedSamples = riskResolver.resolveOptionSamples({
      optionId: JSON.stringify([hasKnownDestination ? 0 : 1, fullKey]),
      fromNode: currentNode,
      toNode,
      actionSignature: unexplored.actionSignature,
      ...(!hasKnownDestination ? { unexploredDestination: true } : {}),
      ...(explicitContextKey !== undefined
        ? { contextKey: explicitContextKey }
        : (unexplored.implicitContextKey === true ? { implicitContextKey: true } : {})),
      ...(unexplored.estimatedLossSamples ? { estimatedLossSamples: unexplored.estimatedLossSamples } : {}),
    })

    mergedByFullKey.set(fullKey, {
      step: {
        fromNode: currentNode,
        toNode,
        actionSignature: unexplored.actionSignature,
        contextKey: outputContextKey,
        ...(explicitContextKey === undefined ? { implicitContextKey: true } : {}),
        ...(!hasKnownDestination ? { unexploredDestination: true } : {}),
      },
      explicitContextKey,
      isWildcardContext: candIdentity.isWildcardContext,
      fromHistory: false,
      hasKnownDestination,
      resolvedSamples,
      isUnexplored: true,
      blockedByPreconditions: false,
      orderIdx: nextOrderIdx++,
    })
  }

  if (mergedByFullKey.size === 0)
    return undefined

  const stage0ForExplore = evaluateStageCapabilities(
    currentBalances,
    state.channels,
    registeredCriticalChannels,
    validatedRequirements,
    state.thresholds,
  )

  const survivableScored: Array<{ step: LogisticsRouteStep, score: number, orderIdx: number }> = []

  for (const [, cand] of mergedByFullKey.entries()) {
    if (cand.blockedByPreconditions)
      continue
    if (cand.hasKnownDestination && cand.step.toNode === currentNode)
      continue
    if (cand.hasKnownDestination && deadEndNonReturningNodes.has(cand.step.toNode))
      continue
    if (
      cand.hasKnownDestination
      && isStepInExcludedSet(
        excludedStepKeys,
        cand.step.fromNode,
        cand.step.actionSignature,
        cand.step.toNode,
        cand.explicitContextKey,
        cand.fromHistory || cand.step.implicitContextKey === true,
      )
    ) {
      continue
    }
    if (!cand.hasKnownDestination && excludedStepKeys.has(JSON.stringify([1, cand.step.fromNode, cand.step.actionSignature])))
      continue
    if (
      riskResolver.isStepVetoedAsFatal(
        {
          fromNode: cand.step.fromNode,
          actionSignature: cand.step.actionSignature,
          toNode: cand.step.toNode,
          ...(cand.explicitContextKey !== undefined
            ? { contextKey: cand.explicitContextKey }
            : ((cand.fromHistory || !cand.isWildcardContext) ? { implicitContextKey: true } : {})),
          ...(cand.step.unexploredDestination ? { unexploredDestination: true } : {}),
        },
        currentBalances,
      )
    ) {
      continue
    }

    const combinedSamples = cand.resolvedSamples

    let stepCost = 0.08
    if (combinedSamples !== 'unknown') {
      if (classifyTrajectorySurvivalFatality([combinedSamples], currentBalances, state, validatedRequirements) !== 'proven_safe')
        continue

      const stepEval = evaluateTrajectoryQuantileMargin(
        [combinedSamples],
        currentBalances,
        state.channels,
        registeredCriticalChannels,
        validatedRequirements,
        state.thresholds,
      )
      if (stage0ForExplore.status === 'evaluated' && stepEval.kind !== 'evaluated')
        continue
      if (stepEval.kind === 'evaluated') {
        if (
          stepEval.minSurvivalBalanceAfter <= 0
          || stepEval.quantileMargin <= state.thresholds.emergencyThreshold
        ) {
          continue
        }
      }

      stepCost = estimateScalarSamplesConservativeCost(
        combinedSamples,
        registeredCriticalChannels,
        state.thresholds.riskQuantileAlpha,
        state.thresholds.riskQuantileAlphaRational,
      )
    }
    else {
      // Context priors may rank unmeasured exploration exits ONLY when an explicit domain `contextKey` was supplied
      // (NEVER matching omitted `contextKey === undefined` against a real historical context named `'default'`!).
      const contextPrior = cand.explicitContextKey !== undefined
        ? riskResolver.pooledByContext.get(cand.explicitContextKey)
        : undefined
      if (contextPrior && contextPrior.outcomes.length > 0) {
        stepCost = Math.max(
          0.08,
          estimateScalarSamplesConservativeCost(
            contextPrior,
            registeredCriticalChannels,
            state.thresholds.riskQuantileAlpha,
            state.thresholds.riskQuantileAlphaRational,
          ),
        )
      }
    }

    const candStepIdentity = {
      fromNode: cand.step.fromNode,
      actionSignature: cand.step.actionSignature,
      toNode: cand.step.toNode,
      ...(cand.explicitContextKey !== undefined
        ? { contextKey: cand.explicitContextKey }
        : ((cand.fromHistory || !cand.isWildcardContext) ? { implicitContextKey: true } : {})),
      ...(cand.step.unexploredDestination ? { unexploredDestination: true } : {}),
    }

    // `P0-02-B` & `P1-07-B` Part B: Run post-step return continuation & irreversible 2-step forward
    // topology checks for ALL known-destination candidates (even when `combinedSamples === 'unknown'`
    // locally!) so cross-context physical envelope evidence (`enter_2 @base` + `forward @old`) vetoes
    // `enter_2 @new`, while genuinely unmeasured physical triples remain eligible!
    if (
      cand.hasKnownDestination
      && isCandidatePostStepReturnAllFatalOrAmbiguous
      && isCandidatePostStepReturnAllFatalOrAmbiguous(
        { step: candStepIdentity, samples: combinedSamples },
        cand.step.toNode,
      )
    ) {
      continue
    }

    const isUnserviceableAnchorDest = cand.hasKnownDestination
      && knownUnserviceableAnchorNodes.has(cand.step.toNode)
      && !genuineCandidateAnchorNodes.has(cand.step.toNode)

    const candStepDesc: VetoableStepDescriptor = { step: candStepIdentity, samples: combinedSamples }
    const verifiedRecoveryUponArrival = isVerifiedSurvivalRecoveryAtArrival
      ? isVerifiedSurvivalRecoveryAtArrival(candStepDesc, cand.step.toNode)
      : verifiedSurvivalRecoveryNodes.has(cand.step.toNode)

    if (
      cand.hasKnownDestination
      && isIrreversibleKnownForwardTopologyAllFatalOrAmbiguous(
        state,
        currentNode,
        cand.step.toNode,
        cand.step.actionSignature,
        candStepDesc,
        combinedSamples,
        registeredCriticalChannels,
        validatedRequirements,
        currentBalances,
        riskResolver,
        stage0ForExplore.status,
        verifiedRecoveryUponArrival,
        predicateCtx,
        isUnanchoredWorld,
      )
    ) {
      continue
    }

    if (isUnserviceableAnchorDest) {
      const entryStepDesc: VetoableStepDescriptor = {
        step: candStepIdentity,
        samples: combinedSamples,
      }
      if (
        evaluateForwardTransitThroughUnserviceableAnchor(
          state,
          currentNode,
          cand.step.toNode,
          entryStepDesc,
          combinedSamples,
          registeredCriticalChannels,
          validatedRequirements,
          currentBalances,
          riskResolver,
          excludedStepKeys,
          stage0ForExplore.status,
          state.thresholds.emergencyThreshold,
          predicateCtx,
        ).kind !== 'safe'
      ) {
        continue
      }
    }

    const candidateBonus = (cand.hasKnownDestination && genuineCandidateAnchorNodes.has(cand.step.toNode)) ? -0.5 : 0
    const unexploredBonus = cand.isUnexplored ? -0.25 : 0
    const unserviceablePenalty = isUnserviceableAnchorDest ? 0.6 : 0

    survivableScored.push({
      step: cand.step,
      score: stepCost + candidateBonus + unexploredBonus + unserviceablePenalty,
      orderIdx: cand.orderIdx,
    })
  }

  if (survivableScored.length === 0)
    return undefined

  survivableScored.sort((a, b) => a.score - b.score || a.orderIdx - b.orderIdx)
  return survivableScored[0]!.step
}

function extractCorridorNodeIds(
  frontierNodeId: string,
  routeEdges: readonly RouteEdgeEvidence[],
  existing?: readonly string[],
): string[] {
  const nodes = new Set<string>(existing ?? [])
  for (const e of routeEdges) {
    if (e.fromNode !== frontierNodeId)
      nodes.add(e.fromNode)
    if (e.toNode !== frontierNodeId)
      nodes.add(e.toNode)
  }
  nodes.delete(frontierNodeId)
  return [...nodes]
}

function buildOrKeepBookmark(
  state: HomeostaticLogisticsState,
  currentNode: string,
  stepIndex: number,
  reason: string,
  deficitChannelIds: readonly string[],
  frontierContext?: ActiveFrontierContext,
  activeCycleSignature?: string,
  corridorEdges?: readonly RouteEdgeEvidence[],
  originAnchorIds?: readonly string[],
  originAnchorNodeIds?: readonly string[],
): SuspendedFrontierBookmark {
  if (
    state.activeBookmark
    && (!frontierContext || state.activeBookmark.timelineEpoch === frontierContext.timelineEpoch)
  ) {
    const mergedCorridor = corridorEdges && corridorEdges.length > 0
      ? extractCorridorNodeIds(
          state.activeBookmark.frontierNodeId,
          corridorEdges,
          state.activeBookmark.corridorNodeIds,
        )
      : state.activeBookmark.corridorNodeIds
    const mergedAnchorIds = [
      ...new Set([...(state.activeBookmark.originAnchorIds ?? []), ...(originAnchorIds ?? [])]),
    ]
    const mergedAnchorNodeIds = [
      ...new Set([...(state.activeBookmark.originAnchorNodeIds ?? []), ...(originAnchorNodeIds ?? [])]),
    ]
    return {
      ...structuredClone(state.activeBookmark),
      ...(activeCycleSignature ? { activeCycleSignature } : {}),
      ...(mergedCorridor && mergedCorridor.length > 0 ? { corridorNodeIds: mergedCorridor } : {}),
      ...(mergedAnchorIds.length > 0 ? { originAnchorIds: mergedAnchorIds } : {}),
      ...(mergedAnchorNodeIds.length > 0 ? { originAnchorNodeIds: mergedAnchorNodeIds } : {}),
    }
  }

  const triggerDeficits = [...deficitChannelIds]
  const epoch = frontierContext?.timelineEpoch ?? state.timelineEpoch
  const initialCorridor = corridorEdges && corridorEdges.length > 0
    ? extractCorridorNodeIds(currentNode, corridorEdges)
    : []
  const initialAnchorIds = [...new Set(originAnchorIds ?? [])]
  const initialAnchorNodeIds = [...new Set(originAnchorNodeIds ?? [])]

  if (!frontierContext) {
    return {
      bookmarkId: JSON.stringify([currentNode, stepIndex]),
      campaignId: 'campaign-default',
      timelineEpoch: epoch,
      parentGoalId: 'goal-root',
      suspendedObjectiveId: 'objective-active',
      linkedLeadIds: [],
      frontierNodeId: currentNode,
      frontierFingerprint: currentNode,
      ...(triggerDeficits.length > 0 ? { triggerDeficitChannelIds: triggerDeficits } : {}),
      ...(activeCycleSignature ? { activeCycleSignature } : {}),
      ...(initialCorridor.length > 0 ? { corridorNodeIds: initialCorridor } : {}),
      ...(initialAnchorIds.length > 0 ? { originAnchorIds: initialAnchorIds } : {}),
      ...(initialAnchorNodeIds.length > 0 ? { originAnchorNodeIds: initialAnchorNodeIds } : {}),
      resumePredicates: [{ kind: 'scene_matches', prefixOrExact: currentNode }],
      remainingActiveBudget: 16,
      progressEvidenceRefs: [],
      suspendedAtStep: stepIndex,
      reason,
    }
  }

  return {
    bookmarkId: JSON.stringify([frontierContext.activeObjectiveId, stepIndex]),
    campaignId: frontierContext.campaignId,
    timelineEpoch: epoch,
    parentGoalId: frontierContext.parentGoalId,
    suspendedObjectiveId: frontierContext.activeObjectiveId,
    linkedLeadIds: [...(frontierContext.linkedLeadIds ?? [])],
    frontierNodeId: currentNode,
    frontierFingerprint: frontierContext.frontierFingerprint ?? currentNode,
    ...(triggerDeficits.length > 0 ? { triggerDeficitChannelIds: triggerDeficits } : {}),
    ...(activeCycleSignature ? { activeCycleSignature } : {}),
    ...(initialCorridor.length > 0 ? { corridorNodeIds: initialCorridor } : {}),
    ...(initialAnchorIds.length > 0 ? { originAnchorIds: initialAnchorIds } : {}),
    ...(initialAnchorNodeIds.length > 0 ? { originAnchorNodeIds: initialAnchorNodeIds } : {}),
    resumePredicates: frontierContext.resumePredicates
      ? frontierContext.resumePredicates.map(p => structuredClone(p))
      : [{ kind: 'scene_matches', prefixOrExact: currentNode }],
    remainingActiveBudget: frontierContext.remainingActiveBudget,
    progressEvidenceRefs: [...(frontierContext.progressEvidenceRefs ?? [])],
    suspendedAtStep: stepIndex,
    reason,
  }
}

interface ParsedCycleSignatureMeta {
  timelineEpoch: number
  anchorId: string | undefined
  capabilityVersion: string
  routeConditionVersion: string
}

function makeCycleSignature(
  bookmark: SuspendedFrontierBookmark,
  anchorId: string | undefined,
  deficitChannelIds: readonly string[],
  state: HomeostaticLogisticsState,
): string {
  const effectiveDeficits = bookmark.triggerDeficitChannelIds && bookmark.triggerDeficitChannelIds.length > 0
    ? bookmark.triggerDeficitChannelIds
    : deficitChannelIds
  return JSON.stringify([
    state.timelineEpoch,
    bookmark.suspendedObjectiveId,
    bookmark.frontierFingerprint,
    anchorId ?? null,
    [...effectiveDeficits],
    state.capabilityVersion,
    state.routeConditionVersion,
  ])
}

function parseCycleSignatureMeta(signature: string | undefined): ParsedCycleSignatureMeta | undefined {
  if (!signature)
    return undefined
  if (signature.startsWith('[')) {
    try {
      const parsed: unknown = JSON.parse(signature)
      if (
        Array.isArray(parsed)
        && parsed.length === 7
        && typeof parsed[0] === 'number'
        && (typeof parsed[3] === 'string' || parsed[3] === null)
        && typeof parsed[5] === 'string'
        && typeof parsed[6] === 'string'
      ) {
        return {
          timelineEpoch: parsed[0],
          anchorId: parsed[3] === null ? undefined : parsed[3],
          capabilityVersion: parsed[5],
          routeConditionVersion: parsed[6],
        }
      }
    }
    catch {
      return undefined
    }
  }
  const parts = signature.split('|')
  if (parts.length >= 7 && parts[0]?.startsWith('ep')) {
    const epochNum = Number.parseInt(parts[0].slice(2), 10)
    if (Number.isFinite(epochNum)) {
      return {
        timelineEpoch: epochNum,
        anchorId: parts[3]!,
        capabilityVersion: parts[parts.length - 2]!,
        routeConditionVersion: parts[parts.length - 1]!,
      }
    }
  }
  return undefined
}

function isCycleSignatureCurrentForState(
  signature: string | undefined,
  state: HomeostaticLogisticsState,
): boolean {
  const meta = parseCycleSignatureMeta(signature)
  if (!meta)
    return false
  return meta.timelineEpoch === state.timelineEpoch
    && meta.capabilityVersion === state.capabilityVersion
    && meta.routeConditionVersion === state.routeConditionVersion
}

function getEffectiveCycleCount(
  state: HomeostaticLogisticsState,
  signature: string,
): number {
  if (!isCycleSignatureCurrentForState(signature, state))
    return 0
  const rec = getOwnRecordValue(state.cycleHistory, signature)
  if (!rec)
    return 0
  if (state.frontierProgressVersion > rec.bestFrontierProgressVersion)
    return 0
  return rec.count
}

function isCycleRecordTripped(
  state: HomeostaticLogisticsState,
  signature: string,
): boolean {
  if (!isCycleSignatureCurrentForState(signature, state))
    return false
  const rec = getOwnRecordValue(state.cycleHistory, signature)
  if (!rec)
    return false
  if (state.frontierProgressVersion > rec.bestFrontierProgressVersion)
    return false
  return Boolean(rec.markedInfeasible) || rec.count >= state.thresholds.maxCycleRepeatsBeforeInfeasible
}

function parseAnchorIdFromCycleSignature(signature: string | undefined): string | undefined {
  return parseCycleSignatureMeta(signature)?.anchorId
}

function hasVerifiedDirectedPath(
  state: HomeostaticLogisticsState,
  startNode: string,
  targetNode: string,
  predicateCtx?: SemanticPredicateContext,
): boolean {
  if (startNode === targetNode)
    return true
  const forwardAdj = new Map<string, string[]>()
  for (const rawEdge of getOrderedRouteEdges(state.routeEdges)) {
    const edge = normalizeRouteEdgeEvidence(rawEdge, state.channels)
    if (classifyEdgeVerification(edge, predicateCtx) !== 'verified_traversable')
      continue
    const list = forwardAdj.get(edge.fromNode) ?? []
    list.push(edge.toNode)
    forwardAdj.set(edge.fromNode, list)
  }
  const visited = new Set<string>([startNode])
  const queue: string[] = [startNode]
  while (queue.length > 0) {
    const curr = queue.shift()!
    for (const next of forwardAdj.get(curr) ?? []) {
      if (next === targetNode)
        return true
      if (!visited.has(next)) {
        visited.add(next)
        queue.push(next)
      }
    }
  }
  return false
}

function collectExactCorridorNodesBetweenAnchorsAndFrontier(
  state: HomeostaticLogisticsState,
  anchorNodes: Iterable<string>,
  frontierNodeId: string,
  predicateCtx?: SemanticPredicateContext,
): Set<string> {
  const forwardAdj = new Map<string, string[]>()
  const reverseAdj = new Map<string, string[]>()

  for (const rawEdge of getOrderedRouteEdges(state.routeEdges)) {
    const edge = normalizeRouteEdgeEvidence(rawEdge, state.channels)
    if (classifyEdgeVerification(edge, predicateCtx) !== 'verified_traversable')
      continue
    const fwd = forwardAdj.get(edge.fromNode) ?? []
    fwd.push(edge.toNode)
    forwardAdj.set(edge.fromNode, fwd)

    const rev = reverseAdj.get(edge.toNode) ?? []
    rev.push(edge.fromNode)
    reverseAdj.set(edge.toNode, rev)
  }

  const reachableFromAnchorWithoutCrossingFrontier = new Set<string>()
  const fwdQueue: string[] = []
  for (const aNode of anchorNodes) {
    if (aNode === frontierNodeId || reachableFromAnchorWithoutCrossingFrontier.has(aNode))
      continue
    reachableFromAnchorWithoutCrossingFrontier.add(aNode)
    fwdQueue.push(aNode)
  }
  while (fwdQueue.length > 0) {
    const curr = fwdQueue.shift()!
    for (const next of forwardAdj.get(curr) ?? []) {
      if (next === frontierNodeId || reachableFromAnchorWithoutCrossingFrontier.has(next))
        continue
      reachableFromAnchorWithoutCrossingFrontier.add(next)
      fwdQueue.push(next)
    }
  }

  const canReachFrontier = new Set<string>([frontierNodeId])
  const revQueue: string[] = [frontierNodeId]
  while (revQueue.length > 0) {
    const curr = revQueue.shift()!
    for (const prev of reverseAdj.get(curr) ?? []) {
      if (canReachFrontier.has(prev))
        continue
      canReachFrontier.add(prev)
      revQueue.push(prev)
    }
  }

  const corridor = new Set<string>()
  for (const node of reachableFromAnchorWithoutCrossingFrontier) {
    if (canReachFrontier.has(node) && node !== frontierNodeId)
      corridor.add(node)
  }
  return corridor
}

/**
 * Uncapped exact reverse-BFS reachability collecting EVERY verified outgoing retreat edge
 * `(origin, action, toNode)` whose `toNode` can reach `anchorNode` without passing back through `origin`
 * (eliminating the 4-visit cap of heuristic path enumeration so 5+ parallel `F -> K` edges are all excluded,
 * while preserving bidirectional side exploration branches `origin <-> side_bypass`).
 */
function collectRetreatFirstStepKeysToAnchor(
  state: HomeostaticLogisticsState,
  originNodes: readonly string[],
  anchorId: string | undefined,
  predicateCtx?: SemanticPredicateContext,
): string[] {
  if (anchorId === undefined)
    return []
  const anchor = getOwnRecordValue(state.anchors, anchorId)
  const anchorNode = anchor ? getAnchorNodeId(anchor) : undefined
  if (!anchorNode)
    return []

  const verifiedEdges: RouteEdgeEvidence[] = []
  const reverseAdj = new Map<string, string[]>()
  for (const rawEdge of getOrderedRouteEdges(state.routeEdges)) {
    const edge = normalizeRouteEdgeEvidence(rawEdge, state.channels)
    if (classifyEdgeVerification(edge, predicateCtx) !== 'verified_traversable')
      continue
    verifiedEdges.push(edge)
    const rev = reverseAdj.get(edge.toNode) ?? []
    rev.push(edge.fromNode)
    reverseAdj.set(edge.toNode, rev)
  }

  const keys = new Set<string>()
  for (const origin of new Set(originNodes)) {
    if (origin === anchorNode)
      continue

    const canReachAnchorWithoutOrigin: Set<string> = new Set<string>([anchorNode])
    const queue: string[] = [anchorNode]
    while (queue.length > 0) {
      const curr = queue.shift()!
      for (const prev of reverseAdj.get(curr) ?? []) {
        if (canReachAnchorWithoutOrigin.has(prev))
          continue
        canReachAnchorWithoutOrigin.add(prev)
        if (prev !== origin)
          queue.push(prev)
      }
    }

    const exactCorridor = collectExactCorridorNodesBetweenAnchorsAndFrontier(
      state,
      [anchorNode],
      origin,
      predicateCtx,
    )

    // `P1-09-A`: Compute nodes that can return to `origin` WITHOUT passing through `anchorNode`.
    // Any neighbor `B` (`origin <-> B`) that has an independent verified return path `B ->* origin`
    // in `G \ {anchorNode}` and does NOT lie on `anchorNode ->* origin` is a return-capable exploration
    // bypass (even if `B` also has a side edge `B -> M -> anchorNode`!) and MUST NOT be killed as a
    // dedicated retreat step!
    const canReachOriginWithoutAnchor: Set<string> = new Set<string>([origin])
    const returnQueue: string[] = [origin]
    while (returnQueue.length > 0) {
      const curr = returnQueue.shift()!
      for (const prev of reverseAdj.get(curr) ?? []) {
        if (prev === anchorNode || canReachOriginWithoutAnchor.has(prev))
          continue
        canReachOriginWithoutAnchor.add(prev)
        returnQueue.push(prev)
      }
    }

    for (const edge of verifiedEdges) {
      if (
        edge.fromNode === origin
        && edge.toNode !== origin
        && canReachAnchorWithoutOrigin.has(edge.toNode)
        && (
          edge.toNode === anchorNode
          || exactCorridor.has(edge.toNode)
          || !canReachOriginWithoutAnchor.has(edge.toNode)
        )
      ) {
        keys.add(makeStepTripletKey(edge.fromNode, edge.actionSignature, edge.toNode))
      }
    }
  }
  return [...keys]
}

function collectActiveInfeasibleExcludedSteps(
  state: HomeostaticLogisticsState,
  originNodes: readonly string[],
  predicateCtx?: SemanticPredicateContext,
): Set<string> {
  const excluded = new Set<string>()

  for (const rec of valuesOwnRecord(state.cycleHistory)) {
    if (!isCycleSignatureCurrentForState(rec.signature, state))
      continue
    if (state.frontierProgressVersion > rec.bestFrontierProgressVersion)
      continue
    const isTripped = Boolean(rec.markedInfeasible)
      || rec.count >= state.thresholds.maxCycleRepeatsBeforeInfeasible
    if (!isTripped)
      continue

    for (const k of rec.excludedStepKeys ?? []) {
      const migrated = migrateLegacyExcludedStepKey(k)
      if (migrated)
        excluded.add(migrated)
    }

    const anchorId = parseAnchorIdFromCycleSignature(rec.signature)
    for (const k of collectRetreatFirstStepKeysToAnchor(
      state,
      originNodes,
      anchorId,
      predicateCtx,
    )) {
      excluded.add(k)
    }
  }

  return excluded
}

function markCycleRecordInfeasible(
  history: Record<string, LogisticsCycleRecord>,
  signature: string,
  stepIndex: number,
  frontierProgressVersion: number,
  excludedKeys: Iterable<string>,
): Record<string, LogisticsCycleRecord> {
  const prev = getOwnRecordValue(history, signature)
  const progressed = prev !== undefined && frontierProgressVersion > prev.bestFrontierProgressVersion
  const mergedKeys = new Set<string>([
    ...(!progressed && prev?.excludedStepKeys ? prev.excludedStepKeys : []),
    ...excludedKeys,
  ])

  const nextHistory = cloneToNullProtoRecord(history)
  setOwnRecordValue(nextHistory, signature, {
    signature,
    count: (!prev || progressed) ? 1 : prev.count,
    lastStep: stepIndex,
    bestFrontierProgressVersion: frontierProgressVersion,
    markedInfeasible: true,
    ...(mergedKeys.size > 0 ? { excludedStepKeys: [...mergedKeys] } : {}),
  })
  return nextHistory
}

function recordDistinctLogisticsCycleTransition(
  state: HomeostaticLogisticsState,
  bookmark: SuspendedFrontierBookmark,
  signature: string,
  stepIndex: number,
  cycleStepExclusions: readonly string[] = [],
): {
  nextHistory: Record<string, LogisticsCycleRecord>
  nextBookmark: SuspendedFrontierBookmark
  repeatCount: number
} {
  if (
    state.activeBookmark?.activeCycleSignature === signature
    && isCycleSignatureCurrentForState(signature, state)
  ) {
    const existingCount = getEffectiveCycleCount(state, signature)
    const alreadyTripped = isCycleRecordTripped(state, signature)
    return {
      nextHistory: state.cycleHistory,
      nextBookmark: {
        ...bookmark,
        activeCycleSignature: signature,
      },
      repeatCount: alreadyTripped
        ? Math.max(state.thresholds.maxCycleRepeatsBeforeInfeasible, existingCount)
        : Math.max(1, existingCount),
    }
  }

  const prev = getOwnRecordValue(state.cycleHistory, signature)
  const progressed = prev !== undefined && state.frontierProgressVersion > prev.bestFrontierProgressVersion
  const alreadyMarkedInfeasible = !progressed && Boolean(prev?.markedInfeasible) && isCycleSignatureCurrentForState(signature, state)
  const nextCount = getEffectiveCycleCount(state, signature) + 1
  const tripped = alreadyMarkedInfeasible || nextCount >= state.thresholds.maxCycleRepeatsBeforeInfeasible
  const mergedExclusions = new Set<string>([
    ...(!progressed && prev?.excludedStepKeys ? prev.excludedStepKeys : []),
    ...cycleStepExclusions,
  ])

  const nextHistory = cloneToNullProtoRecord(state.cycleHistory)
  setOwnRecordValue(nextHistory, signature, {
    signature,
    count: nextCount,
    lastStep: stepIndex,
    bestFrontierProgressVersion: state.frontierProgressVersion,
    ...(tripped ? { markedInfeasible: true } : {}),
    ...(mergedExclusions.size > 0 ? { excludedStepKeys: [...mergedExclusions] } : {}),
  })

  return {
    nextHistory,
    nextBookmark: {
      ...bookmark,
      activeCycleSignature: signature,
    },
    repeatCount: nextCount,
  }
}

/**
 * Computes the complete reverse-reachable non-returning dead-end basin `{ v | v ->* K && !(v ->* ref) }`
 * for all non-returning serviceable anchor nodes `K` (`P1-09-A`), so intermediate trapped corridor nodes
 * `M` in `F -> M -> K` are excluded even for brand-new known-destination `candidateUnexploredExits`
 * (`new_way_to_m`), while preserving return-capable side bypasses `F <-> B` (`hasVerifiedDirectedPath(B, ref)`).
 */
function collectNonReturningDeadEndBasinNodes(
  state: HomeostaticLogisticsState,
  referenceReturnNodes: readonly string[],
  nonReturningAnchorNodes: ReadonlySet<string>,
  predicateCtx?: SemanticPredicateContext,
): Set<string> {
  if (nonReturningAnchorNodes.size === 0)
    return new Set<string>()

  const reverseAdj = new Map<string, string[]>()
  for (const rawEdge of getOrderedRouteEdges(state.routeEdges)) {
    const edge = normalizeRouteEdgeEvidence(rawEdge, state.channels)
    if (classifyEdgeVerification(edge, predicateCtx) !== 'verified_traversable')
      continue
    const rev = reverseAdj.get(edge.toNode) ?? []
    rev.push(edge.fromNode)
    reverseAdj.set(edge.toNode, rev)
  }

  const refSet = new Set(referenceReturnNodes)
  const reachesDeadAnchor = new Set<string>(nonReturningAnchorNodes)
  const queue: string[] = [...nonReturningAnchorNodes]
  while (queue.length > 0) {
    const curr = queue.shift()!
    for (const prev of reverseAdj.get(curr) ?? []) {
      if (reachesDeadAnchor.has(prev) || refSet.has(prev))
        continue
      reachesDeadAnchor.add(prev)
      queue.push(prev)
    }
  }

  const trappedBasin = new Set<string>()
  for (const node of reachesDeadAnchor) {
    if (refSet.has(node))
      continue
    const lacksReturnToAnyRequiredRef = [...refSet].some(
      ref => !hasVerifiedDirectedPath(state, node, ref, predicateCtx),
    )
    if (lacksReturnToAnyRequiredRef)
      trappedBasin.add(node)
  }
  return trappedBasin
}

type ReturnPathOutcome
  = | {
    kind: 'reachable_evaluated'
    margin: number
    minSurvivalBalanceAfter: number
    bottleneckChannelId?: string
    anchorId?: string
    routeEdges: RouteEdgeEvidence[]
    searchTruncated?: boolean
    fatalFirstStepKeys: string[]
    unconfirmedOverflowFirstStepKeys: string[]
    excludedFirstStepKeys: string[]
    allContinuationsFatalOrAmbiguous: false
  }
  | {
    kind: 'all_routes_fatal'
    bestFatalMargin: number | 'unknown'
    bottleneckChannelId?: string
    searchTruncated?: boolean
    fatalFirstStepKeys: string[]
    unconfirmedOverflowFirstStepKeys: string[]
    excludedFirstStepKeys: string[]
    allContinuationsFatalOrAmbiguous: true
  }
  | {
    kind: 'insufficient_evidence'
    reasonKind: 'missing_measurement' | 'ambiguous_overflow'
    bottleneckChannelId?: string
    searchTruncated?: boolean
    fatalFirstStepKeys: string[]
    unconfirmedOverflowFirstStepKeys: string[]
    excludedFirstStepKeys: string[]
    allContinuationsFatalOrAmbiguous: boolean
  }
  | {
    kind: 'unreachable'
    searchTruncated?: boolean
    fatalFirstStepKeys: string[]
    unconfirmedOverflowFirstStepKeys: string[]
    excludedFirstStepKeys: string[]
    allContinuationsFatalOrAmbiguous: false
  }

function extractExcludedFirstStepKeys(outcome: ReturnPathOutcome): string[] {
  return outcome.excludedFirstStepKeys
}

export function evaluateHomeostaticLogistics(
  state: HomeostaticLogisticsState,
  params: EvaluateHomeostaticLogisticsParams,
): EvaluateHomeostaticLogisticsResult {
  const { currentNode, stepIndex, proposedAdvance, predicateCtx } = params
  assertUnambiguousRecordRegistrationOrder(state.channels, 'state.channels')
  assertUnambiguousRecordRegistrationOrder(state.fieldConversions, 'state.fieldConversions')
  assertUnambiguousRecordRegistrationOrder(state.anchors, 'state.anchors')
  assertUnambiguousRecordRegistrationOrder(state.routeEdges, 'state.routeEdges')

  const validatedCapabilityRequirements = state.capabilityRequirements.map(req =>
    v.parse(CapabilityGroupRequirementSchema, req),
  )
  const previousMode = state.mode
  const catalog = inspectCriticalChannels(state, validatedCapabilityRequirements)
  const { registeredCriticalChannels, missingEstimateChannelIds } = catalog
  const deficits = identifyDeficitChannelIds(
    state,
    registeredCriticalChannels,
    validatedCapabilityRequirements,
  )
  const effectiveDeficitIds = deficits.urgentDeficitIds.length > 0
    ? deficits.urgentDeficitIds
    : deficits.subCapacityDeficitIds

  const sccSummary = analyzeDirectedSccTopology(state, {
    deficitChannelIds: effectiveDeficitIds,
    predicateCtx,
  })

  const isStructurallyValidTransitStep = (step: {
    fromNode: string
    toNode: string
    unexploredDestination?: boolean
  }): boolean => {
    if (step.fromNode !== currentNode)
      return false
    const dest = classifyStepDestination(step)
    return !dest.known || dest.nodeId !== step.fromNode
  }

  if (
    registeredCriticalChannels.length === 0
    && validatedCapabilityRequirements.length === 0
    && (!proposedAdvance || isStructurallyValidTransitStep(proposedAdvance))
    && !state.activeBookmark
  ) {
    const decision: LogisticsDecision = {
      mode: 'normal',
      previousMode,
      preemptActiveObjective: false,
      shadowOnly: state.shadowMode,
      safetyMargin: 1,
      conservationDirectives: [],
      crossedIrreversibleBoundary: false,
      reason: 'No cross-map survival or non-auto-refresh critical action channels require logistics.',
    }
    return {
      state: { ...state, mode: 'normal' },
      decision,
      sccSummary,
    }
  }

  const liveOverlayInputs: ProposedAdvanceOption[] = []
  if (proposedAdvance)
    liveOverlayInputs.push(proposedAdvance)
  if (params.nextFrontierPush)
    liveOverlayInputs.push(params.nextFrontierPush)
  for (const candExit of params.candidateUnexploredExits ?? []) {
    if (candExit.fromNode !== undefined && candExit.fromNode !== currentNode)
      continue
    if (candExit.estimatedLossSamples && candExit.estimatedLossSamples.length > 0) {
      const candIdentity = classifyCandidateExitIdentity(currentNode, candExit)
      const contextFields = candIdentity.explicitContextKey !== undefined
        ? { contextKey: candIdentity.explicitContextKey }
        : (candExit.implicitContextKey === true ? { implicitContextKey: true } : {})
      if (candIdentity.hasKnownDestination) {
        liveOverlayInputs.push({
          optionId: JSON.stringify(['cand_overlay', candExit.actionSignature, candIdentity.toNode]),
          fromNode: currentNode,
          toNode: candIdentity.toNode,
          actionSignature: candExit.actionSignature,
          ...contextFields,
          estimatedLossSamples: candExit.estimatedLossSamples,
        })
      }
      else {
        let matchedKnownEdge = false
        for (const rawEdge of getOrderedRouteEdges(state.routeEdges)) {
          if (
            rawEdge.fromNode === currentNode
            && rawEdge.actionSignature === candExit.actionSignature
            && (candIdentity.isWildcardContext || getExplicitContextKey(rawEdge) === candIdentity.explicitContextKey)
          ) {
            matchedKnownEdge = true
            liveOverlayInputs.push({
              optionId: JSON.stringify(['cand_overlay', candExit.actionSignature, rawEdge.toNode]),
              fromNode: currentNode,
              toNode: rawEdge.toNode,
              actionSignature: candExit.actionSignature,
              ...contextFields,
              estimatedLossSamples: candExit.estimatedLossSamples,
            })
          }
        }
        if (!matchedKnownEdge) {
          liveOverlayInputs.push({
            optionId: JSON.stringify([1, currentNode, candExit.actionSignature]),
            fromNode: currentNode,
            toNode: candIdentity.toNode,
            actionSignature: candExit.actionSignature,
            unexploredDestination: true,
            ...contextFields,
            estimatedLossSamples: candExit.estimatedLossSamples,
          })
        }
      }
    }
  }

  const riskResolver = createDecisionEdgeRiskResolver(state, liveOverlayInputs, validatedCapabilityRequirements)
  const currentBalances = buildBalanceMap(state.channels, false)
  const fullCapacityBalances = buildBalanceMap(state.channels, true)
  const serviceableAnchorsByNode = findServiceableAnchorMap(state, effectiveDeficitIds, predicateCtx)
  const observedTerminalSurvivalChannels = getOrderedChannels(state.channels).filter(
    ch => isTerminalSurvivalChannel(ch) && ch.estimate !== undefined,
  )

  const criticalChannelIdSet = new Set<string>(registeredCriticalChannels.map(ch => ch.channelId))
  const nonCriticalConsumedChannelIds: string[] = []
  const seenNonCriticalConsumed = new Set<string>()
  const collectConsumedChannelIdsFromConv = (conv: ResourceConversion): void => {
    for (const item of conv.consumes) {
      if (item.amount <= 0 || criticalChannelIdSet.has(item.channelId) || seenNonCriticalConsumed.has(item.channelId))
        continue
      const ch = getOwnRecordValue(state.channels, item.channelId)
      if (ch && ch.estimate !== undefined && !isTerminalSurvivalChannel(ch)) {
        seenNonCriticalConsumed.add(item.channelId)
        nonCriticalConsumedChannelIds.push(item.channelId)
      }
    }
  }
  for (const anchor of getOrderedAnchors(state.anchors)) {
    for (const conv of anchor.conversions)
      collectConsumedChannelIdsFromConv(conv)
  }
  for (const fc of getOrderedConversions(state.fieldConversions))
    collectConsumedChannelIdsFromConv(fc)

  const resolvePhysicalEnvelopeStepRisk = (
    stepDesc: VetoableStepDescriptor,
  ): ResolvedStepRisk | 'unknown' =>
    resolvePhysicalEnvelopeStepRiskForState(riskResolver, stepDesc)

  const evaluateMultiHopPhysicalSequenceSafety = (
    sequence: ReadonlyArray<VetoableStepDescriptor>,
    initialBalances: ReadonlyMap<string, number>,
  ): PhysicalSequenceVetoResult =>
    evaluateMultiHopPhysicalSequenceSafetyForState(
      state,
      riskResolver,
      validatedCapabilityRequirements,
      sequence,
      initialBalances,
    )

  // `P0-02`: Compute conservative arrival balances along a trajectory including non-critical
  // conversion-consumed stock/currency channels (never inflating currency to `capacity` under
  // `fullCapacityBalances`!), so catalog serviceability is verified at ACTUAL arrival balances!
  const computeConservativeArrivalBalances = (
    sequence: ReadonlyArray<VetoableStepDescriptor>,
    initialBalances: ReadonlyMap<string, number>,
  ): Map<string, number> => {
    let running = new Map<string, number>(initialBalances)
    for (const chId of nonCriticalConsumedChannelIds) {
      const realCur = currentBalances.get(chId)
      const initVal = running.get(chId)
      if (realCur !== undefined)
        running.set(chId, initVal !== undefined ? Math.min(initVal, realCur) : realCur)
    }
    for (const item of sequence) {
      const preStepRunning = running
      running = advanceRunningBalancesConservativelyForState(state, riskResolver, item, preStepRunning)
      for (const chId of nonCriticalConsumedChannelIds) {
        const preVal = preStepRunning.get(chId)
        if (preVal === undefined)
          continue
        const stepLoss = riskResolver.computeStepConservativeConsumedLoss(item.step, chId)
        if (stepLoss > 0) {
          const postFromStep = running.get(chId) ?? preVal
          running.set(chId, Math.min(postFromStep, preVal - stepLoss))
        }
      }
    }
    return running
  }

  const buildStateAtArrivalBalances = (
    baseState: HomeostaticLogisticsState,
    arrivalBalances: ReadonlyMap<string, number>,
  ): HomeostaticLogisticsState => {
    const arrivalChannels = cloneToNullProtoRecord(baseState.channels)
    for (const [chId, ch] of entriesOwnRecord(arrivalChannels)) {
      if (!ch.estimate || !arrivalBalances.has(chId))
        continue
      const rawArr = arrivalBalances.get(chId)!
      const effectiveArr = nonCriticalConsumedChannelIds.includes(chId)
        ? Math.min(rawArr, currentBalances.get(chId) ?? rawArr)
        : rawArr
      const clampedArr = ch.estimate.capacity !== undefined
        ? Math.min(ch.estimate.capacity, effectiveArr)
        : effectiveArr
      setOwnRecordValue(arrivalChannels, chId, {
        ...ch,
        estimate: {
          ...ch.estimate,
          lower: clampedArr,
          upper: clampedArr,
        },
      })
    }
    return {
      ...baseState,
      channels: arrivalChannels,
    }
  }

  const doesAnchorCoverObservedSurvivalAtState = (
    anchor: VerifiedServiceAnchor,
    evalState: HomeostaticLogisticsState,
    obsCh: ResourceChannel,
  ): boolean => {
    if (isAnchorServiceableForDeficit(anchor, evalState, [obsCh.channelId], predicateCtx))
      return true
    const evalCh = getOwnRecordValue(evalState.channels, obsCh.channelId)
    if (evalCh?.estimate?.capacity !== undefined && evalCh.estimate.capacity > 0 && evalCh.estimate.lower > 0) {
      const hypotheticalChannels = cloneToNullProtoRecord(evalState.channels)
      setOwnRecordValue(hypotheticalChannels, obsCh.channelId, {
        ...evalCh,
        estimate: {
          ...evalCh.estimate,
          lower: 0,
          upper: 0,
        },
      })
      return isAnchorServiceableForDeficit(
        anchor,
        {
          ...evalState,
          channels: hypotheticalChannels,
        },
        [obsCh.channelId],
        predicateCtx,
      )
    }
    return false
  }

  const isAnchorValidAtArrival = (
    anchorId: string,
    arrivalBalances: ReadonlyMap<string, number>,
    requiredTargetChannelIds?: readonly string[],
  ): boolean => {
    const anchor = getOwnRecordValue(state.anchors, anchorId)
    if (!anchor)
      return false
    if (anchor.conversions.length === 0)
      return true
    const arrivalState = buildStateAtArrivalBalances(state, arrivalBalances)
    if (requiredTargetChannelIds && requiredTargetChannelIds.length > 0) {
      return requiredTargetChannelIds.some((chId) => {
        const ch = getOwnRecordValue(state.channels, chId)
        return ch && isTerminalSurvivalChannel(ch)
          ? doesAnchorCoverObservedSurvivalAtState(anchor, arrivalState, ch)
          : isAnchorServiceableForDeficit(anchor, arrivalState, [chId], predicateCtx)
      })
    }
    if (effectiveDeficitIds.length > 0)
      return isAnchorServiceableForDeficit(anchor, arrivalState, effectiveDeficitIds, predicateCtx)
    if (observedTerminalSurvivalChannels.length > 0)
      return observedTerminalSurvivalChannels.some(ch => doesAnchorCoverObservedSurvivalAtState(anchor, arrivalState, ch))
    return isAnchorServiceableForDeficit(anchor, arrivalState, [], predicateCtx)
  }

  type FirstStepContinuationClass
    = | 'proven_safe'
      | 'proven_fatal'
      | 'ambiguous_overflow'
      | 'insufficient_evidence'

  const evaluateBestReturnFrom = (
    originNode: string,
    prefixSteps: ReadonlyArray<VetoableStepDescriptor>,
    balances: ReadonlyMap<string, number>,
    anchorsByNode: ReadonlyMap<string, string>,
    requiredTargetChannelIds?: readonly string[],
  ): ReturnPathOutcome => {
    const hasCatalogAnchor = [...anchorsByNode.values()].some((aId) => {
      const aObj = getOwnRecordValue(state.anchors, aId)
      return Boolean(aObj && aObj.conversions.length > 0)
    })

    const effectiveAnchors = new Map<string, string>()
    if (hasCatalogAnchor && prefixSteps.length > 0) {
      const prefixArrivalBalances = computeConservativeArrivalBalances(prefixSteps, balances)
      for (const [aNode, aId] of anchorsByNode.entries()) {
        if (isAnchorValidAtArrival(aId, prefixArrivalBalances, requiredTargetChannelIds))
          effectiveAnchors.set(aNode, aId)
      }
    }
    else {
      for (const [aNode, aId] of anchorsByNode.entries())
        effectiveAnchors.set(aNode, aId)
    }

    while (true) {
      const candidateSearch = findCandidateDirectedPathsWithMeta(
        state,
        originNode,
        effectiveAnchors,
        registeredCriticalChannels,
        riskResolver,
        predicateCtx,
      )
      const candidates = candidateSearch.paths
      if (
        candidates.length === 0
        && candidateSearch.truncatedFirstStepKeys.length === 0
        && !candidateSearch.anyTruncated
      ) {
        return {
          kind: 'unreachable',
          fatalFirstStepKeys: [],
          unconfirmedOverflowFirstStepKeys: [],
          excludedFirstStepKeys: [],
          allContinuationsFatalOrAmbiguous: false,
        }
      }

      const stage0Check = evaluateStageCapabilities(
        balances,
        state.channels,
        registeredCriticalChannels,
        validatedCapabilityRequirements,
        state.thresholds,
      )

      let bestNumeric = Number.NEGATIVE_INFINITY
      let bestMinSurvival = Number.NEGATIVE_INFINITY
      let bestCandidate: CandidatePath | undefined
      let bestBottleneck: string | undefined
      let sawGenuineInsufficientEvidence = candidateSearch.anyTruncated
        || candidateSearch.truncatedFirstStepKeys.length > 0
      let sawAmbiguousOverflowRoute = false
      let fallbackUnknownBottleneck: string | undefined
      let sawFatalRoute = false
      let bestFatalMargin = Number.NEGATIVE_INFINITY
      let fatalBottleneck: string | undefined
      const failedArrivalAnchorNodes = new Set<string>()
      const succeededArrivalAnchorNodes = new Set<string>()

      interface FirstStepEvidenceSummary {
        rKeys: Set<string>
        sawSafe: boolean
        sawFatal: boolean
        sawOverflow: boolean
        sawInsufficient: boolean
        sawTruncated: boolean
      }
      const tripletSummary = new Map<string, FirstStepEvidenceSummary>()
      const fourTupleSummary = new Map<string, Omit<FirstStepEvidenceSummary, 'rKeys'>>()
      const truncatedKeySet = new Set<string>(candidateSearch.truncatedFirstStepKeys)

      const recordFirstStepClass = (
        firstEdge: RouteEdgeEvidence | undefined,
        cls: FirstStepContinuationClass,
        tailTruncated = false,
      ): void => {
        if (!firstEdge)
          return
        const tKey = makeStepTripletKey(firstEdge.fromNode, firstEdge.actionSignature, firstEdge.toNode)
        const rKey = makeRouteEdgeKey(
          firstEdge.fromNode,
          firstEdge.actionSignature,
          firstEdge.toNode,
          firstEdge.contextKey,
          firstEdge.implicitContextKey,
        )
        const isTrunc = tailTruncated || truncatedKeySet.has(tKey) || truncatedKeySet.has(rKey)
        const tSum = tripletSummary.get(tKey) ?? {
          rKeys: new Set<string>(),
          sawSafe: false,
          sawFatal: false,
          sawOverflow: false,
          sawInsufficient: false,
          sawTruncated: false,
        }
        tSum.rKeys.add(rKey)
        if (isTrunc)
          tSum.sawTruncated = true
        if (cls === 'proven_safe')
          tSum.sawSafe = true
        else if (cls === 'proven_fatal')
          tSum.sawFatal = true
        else if (cls === 'ambiguous_overflow')
          tSum.sawOverflow = true
        else
          tSum.sawInsufficient = true
        tripletSummary.set(tKey, tSum)

        const rSum = fourTupleSummary.get(rKey) ?? {
          sawSafe: false,
          sawFatal: false,
          sawOverflow: false,
          sawInsufficient: false,
          sawTruncated: false,
        }
        if (isTrunc)
          rSum.sawTruncated = true
        if (cls === 'proven_safe')
          rSum.sawSafe = true
        else if (cls === 'proven_fatal')
          rSum.sawFatal = true
        else if (cls === 'ambiguous_overflow')
          rSum.sawOverflow = true
        else
          rSum.sawInsufficient = true
        fourTupleSummary.set(rKey, rSum)
      }

      for (const cand of candidates) {
        if (cand.tailTruncated)
          sawGenuineInsufficientEvidence = true
        const candStepDescs: VetoableStepDescriptor[] = cand.edges.map(e => ({
          step: e,
          samples: riskResolver.resolveEdgeSamples(e),
        }))
        const fullSequence: VetoableStepDescriptor[] = [...prefixSteps, ...candStepDescs]

        // `P0-02`: Re-verify catalog anchor affordability & recovery capability using actual arrival
        // balances after traversing `fullSequence` (preventing a toll corridor that spends the last
        // currency from certifying a shop anchor at `cand.targetNode` as serviceable!).
        if (hasCatalogAnchor && cand.anchorId && cand.edges.length > 0) {
          const anchorObj = getOwnRecordValue(state.anchors, cand.anchorId)
          if (anchorObj && anchorObj.conversions.length > 0) {
            const candArrivalBalances = computeConservativeArrivalBalances(fullSequence, balances)
            if (!isAnchorValidAtArrival(cand.anchorId, candArrivalBalances, requiredTargetChannelIds)) {
              failedArrivalAnchorNodes.add(cand.targetNode)
              continue
            }
            succeededArrivalAnchorNodes.add(cand.targetNode)
          }
        }

        const stepSamples: Array<ResolvedStepRisk | 'unknown'> = fullSequence.map(s => s.samples)

        const physSeqSafety = evaluateMultiHopPhysicalSequenceSafety(fullSequence, balances)
        const res = evaluateTrajectoryQuantileMargin(
          stepSamples,
          balances,
          state.channels,
          registeredCriticalChannels,
          validatedCapabilityRequirements,
          state.thresholds,
        )
        if (physSeqSafety === 'proven_fatal') {
          sawFatalRoute = true
          if (res.kind === 'evaluated' && res.quantileMargin > bestFatalMargin) {
            bestFatalMargin = res.quantileMargin
            fatalBottleneck = res.bottleneckChannelId
          }
          else if (fatalBottleneck === undefined && res.bottleneckChannelId !== undefined) {
            fatalBottleneck = res.bottleneckChannelId
          }
          recordFirstStepClass(cand.edges[0], 'proven_fatal', Boolean(cand.tailTruncated))
          continue
        }

        const allStepsHaveMeasuredSamples = stepSamples.every(
          (s): s is ResolvedStepRisk =>
            s !== 'unknown' && (s.outcomes.length > 0 || s.rawSources.length > 0),
        )

        // `P1-07-A`: Even when an unrelated critical channel `Y` is unobserved (`stage0Check.status === 'unconfirmed'`),
        // check survival fatality across all observed survival channels (`X = 18 - 10 - 9 = -1 <= 0`) FIRST
        // so proven fatality on `X` is NEVER erased by `stage0Check === 'unconfirmed'`!
        if (allStepsHaveMeasuredSamples && stepSamples.length > 0) {
          const observedSurvivalVerdict = classifyTrajectorySurvivalFatality(
            stepSamples,
            balances,
            state,
            validatedCapabilityRequirements,
          )
          if (observedSurvivalVerdict === 'proven_fatal') {
            sawFatalRoute = true
            recordFirstStepClass(cand.edges[0], 'proven_fatal', Boolean(cand.tailTruncated))
            continue
          }
          if (observedSurvivalVerdict === 'ambiguous_overflow') {
            sawAmbiguousOverflowRoute = true
            fallbackUnknownBottleneck = fallbackUnknownBottleneck ?? res.bottleneckChannelId
            recordFirstStepClass(cand.edges[0], 'ambiguous_overflow', Boolean(cand.tailTruncated))
            continue
          }
        }

        const hasUnmeasuredStep = stage0Check.status === 'unconfirmed'
          || !allStepsHaveMeasuredSamples

        if (physSeqSafety === 'unconfirmed_overflow') {
          sawAmbiguousOverflowRoute = true
          fallbackUnknownBottleneck = fallbackUnknownBottleneck ?? res.bottleneckChannelId
          recordFirstStepClass(cand.edges[0], 'ambiguous_overflow', Boolean(cand.tailTruncated))
          continue
        }

        if (res.kind === 'insufficient_evidence') {
          if (hasUnmeasuredStep) {
            sawGenuineInsufficientEvidence = true
            fallbackUnknownBottleneck = fallbackUnknownBottleneck ?? res.bottleneckChannelId
            recordFirstStepClass(cand.edges[0], 'insufficient_evidence', Boolean(cand.tailTruncated))
          }
          else {
            sawAmbiguousOverflowRoute = true
            fallbackUnknownBottleneck = fallbackUnknownBottleneck ?? res.bottleneckChannelId
            recordFirstStepClass(cand.edges[0], 'ambiguous_overflow', Boolean(cand.tailTruncated))
          }
          continue
        }

        const knownSteps = stepSamples as ReadonlyArray<ResolvedStepRisk>
        const survivalVerdict = knownSteps.length > 0
          ? classifyTrajectorySurvivalFatality(knownSteps, balances, state, validatedCapabilityRequirements)
          : 'proven_safe'

        if (knownSteps.length > 0 && (res.minSurvivalBalanceAfter <= 0 || survivalVerdict === 'proven_fatal')) {
          sawFatalRoute = true
          if (res.quantileMargin > bestFatalMargin) {
            bestFatalMargin = res.quantileMargin
            fatalBottleneck = res.bottleneckChannelId
          }
          recordFirstStepClass(cand.edges[0], 'proven_fatal', Boolean(cand.tailTruncated))
          continue
        }

        if (survivalVerdict === 'ambiguous_overflow') {
          sawAmbiguousOverflowRoute = true
          fallbackUnknownBottleneck = fallbackUnknownBottleneck ?? res.bottleneckChannelId
          recordFirstStepClass(cand.edges[0], 'ambiguous_overflow', Boolean(cand.tailTruncated))
          continue
        }

        recordFirstStepClass(cand.edges[0], 'proven_safe', Boolean(cand.tailTruncated))

        if (res.quantileMargin > bestNumeric) {
          bestNumeric = res.quantileMargin
          bestMinSurvival = res.minSurvivalBalanceAfter
          bestCandidate = cand
          bestBottleneck = res.bottleneckChannelId
        }
      }

      if (failedArrivalAnchorNodes.size > 0) {
        let removedAny = false
        for (const failedNode of failedArrivalAnchorNodes) {
          if (succeededArrivalAnchorNodes.has(failedNode))
            continue
          if (effectiveAnchors.delete(failedNode))
            removedAny = true
        }
        if (removedAny)
          continue
      }

      const confirmedFatalFirstStepKeys: string[] = []
      const confirmedOverflowFirstStepKeys: string[] = []
      const confirmedExcludedFirstStepKeys: string[] = []
      const seenFatal = new Set<string>()
      const seenOverflow = new Set<string>()
      const seenExcluded = new Set<string>()

      const addUnique = (arr: string[], set: Set<string>, key: string): void => {
        if (!set.has(key)) {
          set.add(key)
          arr.push(key)
        }
      }

      for (const [tKey, sum] of tripletSummary.entries()) {
        if (!sum.sawSafe && !sum.sawInsufficient && !sum.sawTruncated) {
          if (sum.sawFatal && !sum.sawOverflow) {
            addUnique(confirmedFatalFirstStepKeys, seenFatal, tKey)
            for (const rk of sum.rKeys)
              addUnique(confirmedFatalFirstStepKeys, seenFatal, rk)
          }
          if (sum.sawOverflow) {
            addUnique(confirmedOverflowFirstStepKeys, seenOverflow, tKey)
            for (const rk of sum.rKeys)
              addUnique(confirmedOverflowFirstStepKeys, seenOverflow, rk)
          }
          if (sum.sawFatal || sum.sawOverflow) {
            addUnique(confirmedExcludedFirstStepKeys, seenExcluded, tKey)
            for (const rk of sum.rKeys)
              addUnique(confirmedExcludedFirstStepKeys, seenExcluded, rk)
          }
        }
      }

      for (const [rKey, sum] of fourTupleSummary.entries()) {
        if (!sum.sawSafe && !sum.sawInsufficient && !sum.sawTruncated) {
          if (sum.sawFatal && !sum.sawOverflow)
            addUnique(confirmedFatalFirstStepKeys, seenFatal, rKey)
          if (sum.sawOverflow)
            addUnique(confirmedOverflowFirstStepKeys, seenOverflow, rKey)
          if (sum.sawFatal || sum.sawOverflow)
            addUnique(confirmedExcludedFirstStepKeys, seenExcluded, rKey)
        }
      }

      const anySearchTruncated = Boolean(
        candidateSearch.anyTruncated
        || candidateSearch.truncatedFirstStepKeys.length > 0
        || candidates.some(c => c.tailTruncated),
      )

      if (bestCandidate) {
        return {
          kind: 'reachable_evaluated',
          margin: bestNumeric,
          minSurvivalBalanceAfter: bestMinSurvival,
          ...(bestBottleneck ? { bottleneckChannelId: bestBottleneck } : {}),
          ...(bestCandidate.anchorId ? { anchorId: bestCandidate.anchorId } : {}),
          routeEdges: bestCandidate.edges,
          ...(anySearchTruncated ? { searchTruncated: true } : {}),
          fatalFirstStepKeys: confirmedFatalFirstStepKeys,
          unconfirmedOverflowFirstStepKeys: confirmedOverflowFirstStepKeys,
          excludedFirstStepKeys: confirmedExcludedFirstStepKeys,
          allContinuationsFatalOrAmbiguous: false,
        }
      }

      if (sawGenuineInsufficientEvidence || sawAmbiguousOverflowRoute) {
        return {
          kind: 'insufficient_evidence',
          reasonKind: sawGenuineInsufficientEvidence ? 'missing_measurement' : 'ambiguous_overflow',
          ...(fallbackUnknownBottleneck ? { bottleneckChannelId: fallbackUnknownBottleneck } : {}),
          ...(anySearchTruncated ? { searchTruncated: true } : {}),
          fatalFirstStepKeys: confirmedFatalFirstStepKeys,
          unconfirmedOverflowFirstStepKeys: confirmedOverflowFirstStepKeys,
          excludedFirstStepKeys: confirmedExcludedFirstStepKeys,
          allContinuationsFatalOrAmbiguous: !sawGenuineInsufficientEvidence
            && (sawFatalRoute || sawAmbiguousOverflowRoute),
        }
      }

      if (sawFatalRoute) {
        return {
          kind: 'all_routes_fatal',
          bestFatalMargin: sanitizeDecisionMargin(bestFatalMargin),
          ...(fatalBottleneck ? { bottleneckChannelId: fatalBottleneck } : {}),
          ...(anySearchTruncated ? { searchTruncated: true } : {}),
          fatalFirstStepKeys: confirmedFatalFirstStepKeys,
          unconfirmedOverflowFirstStepKeys: confirmedOverflowFirstStepKeys,
          excludedFirstStepKeys: confirmedExcludedFirstStepKeys,
          allContinuationsFatalOrAmbiguous: true,
        }
      }

      return {
        kind: 'unreachable',
        ...(anySearchTruncated ? { searchTruncated: true } : {}),
        fatalFirstStepKeys: [],
        unconfirmedOverflowFirstStepKeys: [],
        excludedFirstStepKeys: [],
        allContinuationsFatalOrAmbiguous: false,
      }
    }
  }

  // `P1-07-A`, `NEW P0-01` & `P0-01`: Construct `physicalSafetyAnchorsByNode` AND per-channel
  // `physicalSafetyAnchorsByChannel` strictly from observed **`isTerminalSurvivalChannel`** channels
  // (including `terminal_risk` stock, EXCLUDING non-terminal `action_disabled` channels like `Z`)!
  const physicalSafetyAnchorsByNode = new Map<string, string>()
  const physicalSafetyAnchorsByChannel = new Map<string, Map<string, string>>()
  const verifiedSurvivalRecoveryNodes = new Set<string>()
  if (observedTerminalSurvivalChannels.length > 0) {
    const coveredByNode = new Map<string, Set<string>>()
    for (const anchor of getOrderedAnchors(state.anchors)) {
      if (anchor.verification !== 'effect_verified' && anchor.verification !== 'interface_verified')
        continue
      const nodeId = getAnchorNodeId(anchor)
      if (!nodeId)
        continue
      let nodeCoveredSet = coveredByNode.get(nodeId)
      for (const obsCh of observedTerminalSurvivalChannels) {
        if (doesAnchorCoverObservedSurvivalAtState(anchor, state, obsCh)) {
          if (!physicalSafetyAnchorsByNode.has(nodeId))
            physicalSafetyAnchorsByNode.set(nodeId, anchor.anchorId)
          let chMap = physicalSafetyAnchorsByChannel.get(obsCh.channelId)
          if (!chMap) {
            chMap = new Map<string, string>()
            physicalSafetyAnchorsByChannel.set(obsCh.channelId, chMap)
          }
          if (!chMap.has(nodeId))
            chMap.set(nodeId, anchor.anchorId)
          if (!nodeCoveredSet) {
            nodeCoveredSet = new Set<string>()
            coveredByNode.set(nodeId, nodeCoveredSet)
          }
          nodeCoveredSet.add(obsCh.channelId)
        }
      }
    }
    for (const [nodeId, covSet] of coveredByNode.entries()) {
      if (observedTerminalSurvivalChannels.every(ch => covSet.has(ch.channelId)))
        verifiedSurvivalRecoveryNodes.add(nodeId)
    }
  }

  const isVerifiedSurvivalRecoveryNodeAtArrival = (
    stepDesc: VetoableStepDescriptor,
    destNode: string,
  ): boolean => {
    if (!verifiedSurvivalRecoveryNodes.has(destNode))
      return false
    if (observedTerminalSurvivalChannels.length === 0)
      return false
    const arrivalBalances = computeConservativeArrivalBalances([stepDesc], currentBalances)
    const arrivalState = buildStateAtArrivalBalances(state, arrivalBalances)
    const covered = new Set<string>()
    for (const anchor of getOrderedAnchors(state.anchors)) {
      if (anchor.verification !== 'effect_verified' && anchor.verification !== 'interface_verified')
        continue
      if (getAnchorNodeId(anchor) !== destNode)
        continue
      for (const obsCh of observedTerminalSurvivalChannels) {
        if (doesAnchorCoverObservedSurvivalAtState(anchor, arrivalState, obsCh))
          covered.add(obsCh.channelId)
      }
    }
    return observedTerminalSurvivalChannels.every(ch => covered.has(ch.channelId))
  }

  const hasIdenticalAnchorMapEntries = (
    mapA: ReadonlyMap<string, string>,
    mapB: ReadonlyMap<string, string>,
  ): boolean => {
    if (mapA.size !== mapB.size)
      return false
    for (const [k, v] of mapA.entries()) {
      if (mapB.get(k) !== v)
        return false
    }
    return true
  }

  const pickMoreRestrictiveReturnOutcome = (
    a: ReturnPathOutcome,
    b: ReturnPathOutcome,
  ): ReturnPathOutcome => {
    const rank = (o: ReturnPathOutcome): number => {
      if (o.kind === 'all_routes_fatal')
        return 4
      if (o.kind === 'unreachable')
        return 3
      if (o.kind === 'insufficient_evidence')
        return 2
      return 1
    }
    const rA = rank(a)
    const rB = rank(b)
    if (rB > rA)
      return b
    if (rA > rB)
      return a
    if (a.kind === 'reachable_evaluated' && b.kind === 'reachable_evaluated')
      return b.margin < a.margin - 1e-12 ? b : a
    return a
  }

  // `P0-01`: Enforce that only anchors actually capable of relieving constrained survival channels
  // can certify survival return safety (preventing `action_disabled` `Z`-only or unobserved `Y`-only
  // anchors from truncating fatal survival returns across normal advance and bookmark round-trips!).
  const refineReturnOutcomeWithSurvivalSafety = (
    originNode: string,
    prefixSteps: ReadonlyArray<VetoableStepDescriptor>,
    balances: ReadonlyMap<string, number>,
    baseAnchors: ReadonlyMap<string, string>,
    baseOutcome: ReturnPathOutcome,
    restrictToBaseNodes = false,
  ): ReturnPathOutcome => {
    if (observedTerminalSurvivalChannels.length === 0)
      return baseOutcome

    const filterMap = (src: ReadonlyMap<string, string>): Map<string, string> => {
      if (!restrictToBaseNodes)
        return new Map(src)
      const out = new Map<string, string>()
      for (const [nodeId, aId] of src.entries()) {
        if (baseAnchors.has(nodeId))
          out.set(nodeId, aId)
      }
      return out
    }

    const checks: Array<{ anchors: Map<string, string>, requiredIds?: readonly string[] }> = []
    const overallPhys = filterMap(physicalSafetyAnchorsByNode)
    checks.push({
      anchors: overallPhys,
      requiredIds: observedTerminalSurvivalChannels.map(ch => ch.channelId),
    })

    const effectiveDeficitSet = new Set(effectiveDeficitIds)
    for (const obsCh of observedTerminalSurvivalChannels) {
      const chMapRaw = physicalSafetyAnchorsByChannel.get(obsCh.channelId)
      if (!chMapRaw || chMapRaw.size === 0)
        continue
      const suffersPrefixLoss = prefixSteps.some(
        d => riskResolver.computeStepConservativeConsumedLoss(d.step, obsCh.channelId) > 0,
      )
      if (!suffersPrefixLoss && !effectiveDeficitSet.has(obsCh.channelId))
        continue
      const chMap = filterMap(chMapRaw)
      if (!hasIdenticalAnchorMapEntries(chMap, overallPhys))
        checks.push({ anchors: chMap, requiredIds: [obsCh.channelId] })
    }

    let governing = baseOutcome
    for (const chk of checks) {
      const out = hasIdenticalAnchorMapEntries(chk.anchors, baseAnchors)
        ? baseOutcome
        : evaluateBestReturnFrom(originNode, prefixSteps, balances, chk.anchors, chk.requiredIds)
      governing = pickMoreRestrictiveReturnOutcome(governing, out)
    }
    return governing
  }

  // `P1-07-A`: Compute `standingReturn` and `physicalSafetyStandingReturn` BEFORE any missing-critical-channel
  // early return so proven survival fatalities on observed channels are ALWAYS populated before
  // `buildConservationResponse` executes!
  const standingReturn = evaluateBestReturnFrom(
    currentNode,
    [],
    currentBalances,
    serviceableAnchorsByNode,
  )
  const activeStandingReturn: ReturnPathOutcome = standingReturn
  const physicalSafetyStandingReturn: ReturnPathOutcome = hasIdenticalAnchorMapEntries(
    physicalSafetyAnchorsByNode,
    serviceableAnchorsByNode,
  )
    ? standingReturn
    : evaluateBestReturnFrom(
        currentNode,
        [],
        currentBalances,
        physicalSafetyAnchorsByNode,
        observedTerminalSurvivalChannels.map(ch => ch.channelId),
      )

  let activeBookmarkCurrentRtExcludedKeys: string[] = []

  const standingStage = evaluateStageCapabilities(
    currentBalances,
    state.channels,
    registeredCriticalChannels,
    validatedCapabilityRequirements,
    state.thresholds,
  )

  const allPhysicalAnchorNodeSet = new Set<string>(physicalSafetyAnchorsByNode.keys())
  const anchorToCurrentCorridorSet = collectExactCorridorNodesBetweenAnchorsAndFrontier(
    state,
    allPhysicalAnchorNodeSet,
    currentNode,
    predicateCtx,
  )

  const activeBmForbiddenBypassNodes = new Set<string>(
    state.activeBookmark
      ? [
          ...(state.activeBookmark.frontierNodeId !== currentNode ? [state.activeBookmark.frontierNodeId] : []),
          ...(state.activeBookmark.corridorNodeIds ?? []),
          ...(state.activeBookmark.originAnchorNodeIds ?? []),
        ]
      : [],
  )

  // `P1-09-A`: Distinguish simple-path-to-anchor exclusion (which bans revisiting `currentNode` at step 0,
  // making `F -> B -> M -> K` look all-fatal when `B -> M` loses 10) from full exploration first-step
  // survivability when `B` possesses a verified survivable independent return `B ->* F` (`10 - 1 - 1 = 8 > 0`)!
  const hasProvenSafeReturnToCurrentNode = (
    firstStepDesc: VetoableStepDescriptor,
    destNode: string,
  ): boolean => {
    if (
      destNode === currentNode
      || allPhysicalAnchorNodeSet.has(destNode)
      || anchorToCurrentCorridorSet.has(destNode)
      || activeBmForbiddenBypassNodes.has(destNode)
    ) {
      return false
    }
    if (firstStepDesc.step && riskResolver.isStepVetoedAsFatal(firstStepDesc.step, currentBalances))
      return false
    if (firstStepDesc.samples === 'unknown')
      return false

    const retToOriginSearch = findCandidateDirectedPathsWithMeta(
      state,
      destNode,
      new Map([[currentNode, currentNode]]),
      registeredCriticalChannels,
      riskResolver,
      predicateCtx,
    )
    for (const retCand of retToOriginSearch.paths) {
      if (retCand.edges.length === 0)
        continue
      const crossesForbiddenOrAnchorNode = retCand.edges.some(
        e =>
          allPhysicalAnchorNodeSet.has(e.fromNode)
          || activeBmForbiddenBypassNodes.has(e.fromNode)
          || (
            e.toNode !== currentNode
            && (allPhysicalAnchorNodeSet.has(e.toNode) || activeBmForbiddenBypassNodes.has(e.toNode))
          ),
      )
      if (crossesForbiddenOrAnchorNode)
        continue

      const retStepDescs: VetoableStepDescriptor[] = retCand.edges.map(e => ({
        step: e,
        samples: riskResolver.resolveEdgeSamples(e),
      }))
      const fullLoopSeq: VetoableStepDescriptor[] = [firstStepDesc, ...retStepDescs]
      if (evaluateMultiHopPhysicalSequenceSafety(fullLoopSeq, currentBalances) !== 'safe')
        continue

      const loopSamples = fullLoopSeq.map(s => s.samples)
      if (!loopSamples.every((s): s is ResolvedStepRisk => s !== 'unknown'))
        continue
      if (
        classifyTrajectorySurvivalFatality(
          loopSamples,
          currentBalances,
          state,
          validatedCapabilityRequirements,
        ) !== 'proven_safe'
      ) {
        continue
      }

      if (standingStage.status === 'evaluated') {
        const loopEval = evaluateTrajectoryQuantileMargin(
          loopSamples,
          currentBalances,
          state.channels,
          registeredCriticalChannels,
          validatedCapabilityRequirements,
          state.thresholds,
        )
        if (loopEval.kind !== 'evaluated' || loopEval.minSurvivalBalanceAfter <= 0)
          continue
        const loopEnvSamples = fullLoopSeq.map(resolvePhysicalEnvelopeStepRisk)
        const loopEnvEval = evaluateTrajectoryQuantileMargin(
          loopEnvSamples,
          currentBalances,
          state.channels,
          registeredCriticalChannels,
          validatedCapabilityRequirements,
          state.thresholds,
        )
        if (loopEnvEval.kind !== 'evaluated' || loopEnvEval.minSurvivalBalanceAfter <= 0)
          continue
      }

      return true
    }
    return false
  }

  const filterReturnExcludedKeysPreservingSafeOriginBypass = (
    rawKeys: Iterable<string>,
  ): string[] => {
    const filtered: string[] = []
    for (const key of rawKeys) {
      let parsed: unknown
      try {
        parsed = JSON.parse(key)
      }
      catch {
        filtered.push(key)
        continue
      }
      if (
        Array.isArray(parsed)
        && (parsed.length === 3 || parsed.length === 4)
        && typeof parsed[0] === 'string'
        && typeof parsed[1] === 'string'
        && typeof parsed[2] === 'string'
        && parsed[0] === currentNode
        && parsed[2] !== currentNode
      ) {
        const fromN = parsed[0]
        const actSig = parsed[1]
        const toN = parsed[2]
        const hasFourTupleCtx = parsed.length === 4
        const expectedExplicitCtx = hasFourTupleCtx
          ? (parsed[3] === null ? undefined : (typeof parsed[3] === 'string' ? parsed[3] : undefined))
          : undefined

        const matchingEdges = getOrderedRouteEdges(state.routeEdges)
          .map(raw => normalizeRouteEdgeEvidence(raw, state.channels))
          .filter(
            e =>
              e.fromNode === fromN
              && e.actionSignature === actSig
              && e.toNode === toN
              && classifyEdgeVerification(e, predicateCtx) === 'verified_traversable'
              && (!hasFourTupleCtx || getExplicitContextKey(e) === expectedExplicitCtx),
          )

        if (
          matchingEdges.length > 0
          && matchingEdges.some(e =>
            hasProvenSafeReturnToCurrentNode(
              { step: e, samples: riskResolver.resolveEdgeSamples(e) },
              toN,
            ),
          )
        ) {
          continue
        }
      }
      filtered.push(key)
    }
    return filtered
  }

  const extractExplorationSafeReturnExclusions = (ret: ReturnPathOutcome): string[] =>
    filterReturnExcludedKeysPreservingSafeOriginBypass(extractExcludedFirstStepKeys(ret))

  const collectBookmarkAnchorSeeds = (
    st: HomeostaticLogisticsState,
    bm: SuspendedFrontierBookmark,
    bmDeficits: readonly string[],
  ): { anchorIds: string[], anchorNodeIds: string[] } => {
    const anchorIds = new Set<string>(bm.originAnchorIds ?? [])
    const anchorNodes = new Set<string>(bm.originAnchorNodeIds ?? [])
    const sigAnchorId = parseAnchorIdFromCycleSignature(bm.activeCycleSignature)
    if (sigAnchorId)
      anchorIds.add(sigAnchorId)
    if (st.targetAnchorId)
      anchorIds.add(st.targetAnchorId)
    for (const aId of anchorIds) {
      const aObj = getOwnRecordValue(st.anchors, aId)
      const nId = aObj ? getAnchorNodeId(aObj) : undefined
      if (nId)
        anchorNodes.add(nId)
    }

    // Only when a manually constructed bookmark lacks any persisted `originAnchorIds` / `originAnchorNodeIds` /
    // `activeCycleSignature` / `targetAnchorId`, fall back strictly to anchors genuinely serviceable for the
    // bookmark's deficit channels (NEVER adding unrelated or unserviceable `effect_verified` / `interface_verified` shops!).
    if (anchorIds.size === 0 && anchorNodes.size === 0) {
      const fallbackDeficits = bm.triggerDeficitChannelIds && bm.triggerDeficitChannelIds.length > 0
        ? bm.triggerDeficitChannelIds
        : [...new Set([...bmDeficits, ...deficits.urgentDeficitIds, ...deficits.subCapacityDeficitIds])]
      const bmServiceable = findServiceableAnchorMap(st, fallbackDeficits, predicateCtx)
      for (const [nId, aId] of bmServiceable.entries()) {
        anchorIds.add(aId)
        anchorNodes.add(nId)
      }
    }

    return {
      anchorIds: [...anchorIds],
      anchorNodeIds: [...anchorNodes],
    }
  }

  const buildConservationResponse = (
    baseState: HomeostaticLogisticsState,
    opts: {
      safetyMargin: number | 'unknown'
      roundTripMargin?: number | 'unknown'
      bottleneckChannelId?: string
      crossedIrreversibleBoundary: boolean
      logisticsCycleInfeasible?: boolean
      cycleSignature?: string
      cycleHistory?: Record<string, LogisticsCycleRecord>
      excludedStepKeys?: ReadonlySet<string>
      reason: string
    },
  ): EvaluateHomeostaticLogisticsResult => {
    const workingHistory = opts.cycleHistory ?? baseState.cycleHistory
    const stateWithHistory: HomeostaticLogisticsState = {
      ...baseState,
      cycleHistory: workingHistory,
    }
    const originNodes = baseState.activeBookmark
      ? [...new Set([currentNode, baseState.activeBookmark.frontierNodeId])]
      : [currentNode]
    const persistedExclusions = collectActiveInfeasibleExcludedSteps(
      stateWithHistory,
      originNodes,
      predicateCtx,
    )
    // `P1-07-A`, `P1-09-A` & `P0-02-A`: Centrally merge `activeStandingReturn` & `physicalSafetyStandingReturn`
    // (preserving verified safe return-to-origin exploration bypasses `F -> B -> F`), AND merge full bookmark
    // round-trip `activeBookmarkCurrentRtExcludedKeys` DIRECTLY (NEVER passing `currentRt` vetoes through
    // origin-bypass filtering so `A -> S -> F -> A` cutting through bookmark frontier `F` never cancels `A -> S`!)!
    if (activeStandingReturn) {
      for (const fk of filterReturnExcludedKeysPreservingSafeOriginBypass(activeStandingReturn.excludedFirstStepKeys))
        persistedExclusions.add(fk)
    }
    if (physicalSafetyStandingReturn && physicalSafetyStandingReturn !== activeStandingReturn) {
      for (const fk of filterReturnExcludedKeysPreservingSafeOriginBypass(physicalSafetyStandingReturn.excludedFirstStepKeys))
        persistedExclusions.add(fk)
    }
    for (const bk of activeBookmarkCurrentRtExcludedKeys)
      persistedExclusions.add(bk)
    for (const k of opts.excludedStepKeys ?? [])
      persistedExclusions.add(k)

    // Pre-exclude dead-end one-way retreat routes AND their entire non-returning intermediate basin
    // `{ v | v ->* K && !(v ->* ref) }` (`P1-09-A`) across ALL conservation returns!
    const allDeficitsForDeadEndCheck = [
      ...new Set([...effectiveDeficitIds, ...deficits.urgentDeficitIds, ...deficits.subCapacityDeficitIds]),
    ]
    const deadEndCheckAnchorsByNode = findServiceableAnchorMap(
      stateWithHistory,
      allDeficitsForDeadEndCheck,
      predicateCtx,
    )
    const returnReferenceNode = stateWithHistory.activeBookmark
      ? stateWithHistory.activeBookmark.frontierNodeId
      : currentNode
    const rawDeadEndAnchorNodes = new Set<string>()
    for (const [aNode] of deadEndCheckAnchorsByNode.entries()) {
      const lacksReturnToCurrent = aNode !== currentNode
        && !hasVerifiedDirectedPath(stateWithHistory, aNode, currentNode, predicateCtx)
      const lacksReturnToFrontier = aNode !== returnReferenceNode
        && !hasVerifiedDirectedPath(stateWithHistory, aNode, returnReferenceNode, predicateCtx)
      if (lacksReturnToCurrent || lacksReturnToFrontier)
        rawDeadEndAnchorNodes.add(aNode)
    }
    const deadEndNonReturningNodes = collectNonReturningDeadEndBasinNodes(
      stateWithHistory,
      [...new Set([currentNode, returnReferenceNode])],
      rawDeadEndAnchorNodes,
      predicateCtx,
    )

    let discoveredBookmarkCorridorNodes: string[] = []
    let discoveredOriginAnchorIds: string[] = []
    let discoveredOriginAnchorNodeIds: string[] = []

    if (stateWithHistory.activeBookmark) {
      const bm = stateWithHistory.activeBookmark
      const bmDeficits = bm.triggerDeficitChannelIds && bm.triggerDeficitChannelIds.length > 0
        ? bm.triggerDeficitChannelIds
        : effectiveDeficitIds
      const seeds = collectBookmarkAnchorSeeds(stateWithHistory, bm, bmDeficits)
      discoveredOriginAnchorIds = seeds.anchorIds
      discoveredOriginAnchorNodeIds = seeds.anchorNodeIds

      const anchorSeedNodes = new Set<string>(seeds.anchorNodeIds)
      const exactBmCorridor = collectExactCorridorNodesBetweenAnchorsAndFrontier(
        stateWithHistory,
        anchorSeedNodes,
        bm.frontierNodeId,
        predicateCtx,
      )
      discoveredBookmarkCorridorNodes = [
        ...new Set([...(bm.corridorNodeIds ?? []), ...exactBmCorridor]),
      ].filter(n => n !== bm.frontierNodeId)

      const bmCorridorAndAnchors = new Set<string>([
        ...(currentNode !== bm.frontierNodeId ? [currentNode] : []),
        ...anchorSeedNodes,
        ...discoveredBookmarkCorridorNodes,
      ])
      bmCorridorAndAnchors.delete(bm.frontierNodeId)

      const isLegalBookmarkForwardPush = (opt: {
        fromNode: string
        toNode: string
        unexploredDestination?: boolean
      }): boolean => {
        if (opt.fromNode !== bm.frontierNodeId)
          return false
        const dest = classifyStepDestination(opt)
        if (!dest.known)
          return true
        return dest.nodeId !== bm.frontierNodeId
          && dest.nodeId !== opt.fromNode
          && !bmCorridorAndAnchors.has(dest.nodeId)
      }

      for (const rawEdge of getOrderedRouteEdges(stateWithHistory.routeEdges)) {
        if (rawEdge.toNode === rawEdge.fromNode) {
          persistedExclusions.add(makeStepTripletKey(rawEdge.fromNode, rawEdge.actionSignature, rawEdge.toNode))
        }
        else if (rawEdge.fromNode === bm.frontierNodeId && !isLegalBookmarkForwardPush(rawEdge)) {
          persistedExclusions.add(makeStepTripletKey(rawEdge.fromNode, rawEdge.actionSignature, rawEdge.toNode))
        }
      }
      if (params.nextFrontierPush && !isLegalBookmarkForwardPush(params.nextFrontierPush))
        persistedExclusions.add(makeStepExclusionKey(params.nextFrontierPush))
      if (proposedAdvance) {
        const propDest = classifyStepDestination(proposedAdvance)
        if (
          (propDest.known && propDest.nodeId === proposedAdvance.fromNode)
          || (proposedAdvance.fromNode === bm.frontierNodeId && !isLegalBookmarkForwardPush(proposedAdvance))
        ) {
          persistedExclusions.add(makeStepExclusionKey(proposedAdvance))
        }
      }
      for (const candExit of params.candidateUnexploredExits ?? []) {
        if (candExit.fromNode !== undefined && candExit.fromNode !== currentNode)
          continue
        const candIdentity = classifyCandidateExitIdentity(currentNode, candExit)
        if (!candIdentity.hasKnownDestination)
          continue
        if (
          candIdentity.toNode === currentNode
          || (
            currentNode === bm.frontierNodeId
            && !isLegalBookmarkForwardPush({
              fromNode: currentNode,
              toNode: candIdentity.toNode,
              unexploredDestination: candIdentity.isUnexploredDestination,
            })
          )
        ) {
          persistedExclusions.add(
            makeStepTripletKey(currentNode, candExit.actionSignature, candIdentity.toNode),
          )
        }
      }
    }
    else {
      const cycleAnchorId = parseAnchorIdFromCycleSignature(opts.cycleSignature)
      const cycleAnchorObj = cycleAnchorId ? getOwnRecordValue(stateWithHistory.anchors, cycleAnchorId) : undefined
      const cycleAnchorNode = cycleAnchorObj ? getAnchorNodeId(cycleAnchorObj) : undefined
      discoveredOriginAnchorIds = cycleAnchorId ? [cycleAnchorId] : []
      discoveredOriginAnchorNodeIds = cycleAnchorNode ? [cycleAnchorNode] : []
    }

    const fieldConvId = selectRecommendedFieldConversion(
      stateWithHistory,
      effectiveDeficitIds,
      currentBalances,
      registeredCriticalChannels,
      validatedCapabilityRequirements,
      predicateCtx,
    )
    const exploreEdge = selectConservationExplorationEdge(
      stateWithHistory,
      currentNode,
      registeredCriticalChannels,
      validatedCapabilityRequirements,
      currentBalances,
      riskResolver,
      effectiveDeficitIds,
      persistedExclusions,
      verifiedSurvivalRecoveryNodes,
      params.candidateUnexploredExits,
      predicateCtx,
      deadEndNonReturningNodes,
      (candStepDesc, destNode) => {
        if (physicalSafetyAnchorsByNode.size === 0)
          return false
        const destAnchorId = physicalSafetyAnchorsByNode.get(destNode)
        if (
          destAnchorId !== undefined
          && isAnchorValidAtArrival(
            destAnchorId,
            computeConservativeArrivalBalances([candStepDesc], currentBalances),
            observedTerminalSurvivalChannels.map(ch => ch.channelId),
          )
        ) {
          return false
        }
        if (hasProvenSafeReturnToCurrentNode(candStepDesc, destNode))
          return false
        const postRet = evaluateBestReturnFrom(
          destNode,
          [candStepDesc],
          currentBalances,
          physicalSafetyAnchorsByNode,
          observedTerminalSurvivalChannels.map(ch => ch.channelId),
        )
        return postRet.allContinuationsFatalOrAmbiguous
      },
      isVerifiedSurvivalRecoveryNodeAtArrival,
      physicalSafetyAnchorsByNode.size === 0,
    )
    const candidateAtHere = getOrderedAnchors(stateWithHistory.anchors).find(
      a => a.verification === 'candidate' && getAnchorNodeId(a) === currentNode,
    )
    const directives: ConservationDirective[] = [
      ...(fieldConvId ? ['use_field_stock_conversion' as const] : []),
      ...(candidateAtHere ? ['interact_candidate_anchor' as const] : []),
      'avoid_high_loss_optional_edges',
      ...(exploreEdge ? ['explore_low_loss_high_info_exit' as const] : []),
      'hold_survival_reserve',
    ]
    const rawBuiltBookmark = buildOrKeepBookmark(
      stateWithHistory,
      currentNode,
      stepIndex,
      opts.reason,
      effectiveDeficitIds,
      params.frontierContext,
      opts.cycleSignature,
      undefined,
      discoveredOriginAnchorIds,
      discoveredOriginAnchorNodeIds,
    )
    const mergedBmCorridor = [
      ...new Set([...(rawBuiltBookmark.corridorNodeIds ?? []), ...discoveredBookmarkCorridorNodes]),
    ].filter(n => n !== rawBuiltBookmark.frontierNodeId)
    const bookmark: SuspendedFrontierBookmark = mergedBmCorridor.length > 0
      ? { ...rawBuiltBookmark, corridorNodeIds: mergedBmCorridor }
      : rawBuiltBookmark

    return {
      state: {
        ...stateWithHistory,
        mode: 'conserve_and_seek_anchor',
        activeBookmark: bookmark,
        targetAnchorId: undefined,
      },
      sccSummary,
      decision: {
        mode: 'conserve_and_seek_anchor',
        previousMode,
        preemptActiveObjective: !stateWithHistory.shadowMode,
        shadowOnly: stateWithHistory.shadowMode,
        safetyMargin: sanitizeDecisionMargin(opts.safetyMargin),
        ...(opts.roundTripMargin !== undefined
          ? { roundTripMargin: sanitizeDecisionMargin(opts.roundTripMargin) }
          : {}),
        ...(opts.bottleneckChannelId ? { bottleneckChannelId: opts.bottleneckChannelId } : {}),
        ...(fieldConvId ? { recommendedFieldConversionId: fieldConvId } : {}),
        ...(exploreEdge ? { recommendedExplorationEdge: exploreEdge } : {}),
        conservationDirectives: directives,
        bookmark,
        crossedIrreversibleBoundary: opts.crossedIrreversibleBoundary,
        ...(opts.logisticsCycleInfeasible ? { logisticsCycleInfeasible: true } : {}),
        ...(opts.cycleSignature ? { cycleSignature: opts.cycleSignature } : {}),
        reason: opts.reason,
      },
    }
  }

  const selectSemanticBestOutgoingOption = (
    originNode: string,
    anchorsByNode: ReadonlyMap<string, string>,
    optionPrefix: string,
    extraFilter?: (edge: RouteEdgeEvidence) => boolean,
  ): ProposedAdvanceOption | undefined => {
    const candidates = getOrderedRouteEdges(state.routeEdges)
      .map((raw, orderIdx) => ({
        edge: normalizeRouteEdgeEvidence(raw, state.channels),
        orderIdx,
      }))
      .filter(
        ({ edge }) =>
          edge.fromNode === originNode
          && edge.toNode !== edge.fromNode
          && classifyEdgeVerification(edge, predicateCtx) === 'verified_traversable'
          && (!extraFilter || extraFilter(edge)),
      )

    if (candidates.length === 0)
      return undefined

    const scored = candidates.map(({ edge, orderIdx }) => {
      const vetoed = riskResolver.isStepVetoedAsFatal(edge, currentBalances)
      const stepSamples = riskResolver.resolveEdgeSamples(edge)
      const retEval = evaluateBestReturnFrom(
        edge.toNode,
        [{ step: edge, samples: stepSamples }],
        currentBalances,
        anchorsByNode,
      )
      const pushEval = evaluateTrajectoryQuantileMargin(
        [stepSamples],
        currentBalances,
        state.channels,
        registeredCriticalChannels,
        validatedCapabilityRequirements,
        state.thresholds,
      )
      const scalarCost = estimateScalarSamplesConservativeCost(
        stepSamples,
        registeredCriticalChannels,
        state.thresholds.riskQuantileAlpha,
        state.thresholds.riskQuantileAlphaRational,
      )

      let tierRank = 0
      let primaryMargin = Number.NEGATIVE_INFINITY
      if (!vetoed) {
        if (retEval.kind === 'reachable_evaluated') {
          tierRank = 3
          primaryMargin = retEval.margin
        }
        else if (
          retEval.kind === 'unreachable'
          && pushEval.kind === 'evaluated'
          && pushEval.minSurvivalBalanceAfter > 0
        ) {
          tierRank = 2
          primaryMargin = pushEval.quantileMargin
        }
        else if (
          (retEval.kind === 'insufficient_evidence' && !retEval.allContinuationsFatalOrAmbiguous)
          || pushEval.kind === 'insufficient_evidence'
        ) {
          tierRank = 1
          primaryMargin = -scalarCost
        }
        else if (retEval.kind === 'all_routes_fatal') {
          tierRank = 0
          primaryMargin = typeof retEval.bestFatalMargin === 'number'
            ? retEval.bestFatalMargin
            : Number.NEGATIVE_INFINITY
        }
      }
      else if (retEval.kind === 'all_routes_fatal') {
        primaryMargin = typeof retEval.bestFatalMargin === 'number'
          ? retEval.bestFatalMargin
          : Number.NEGATIVE_INFINITY
      }

      return {
        edge,
        orderIdx,
        tierRank,
        primaryMargin,
        scalarCost,
      }
    })

    scored.sort((a, b) => {
      if (b.tierRank !== a.tierRank)
        return b.tierRank - a.tierRank
      if (Math.abs(b.primaryMargin - a.primaryMargin) > 1e-12)
        return b.primaryMargin - a.primaryMargin
      if (Math.abs(a.scalarCost - b.scalarCost) > 1e-12)
        return a.scalarCost - b.scalarCost
      if (b.edge.successfulArrivalCount !== a.edge.successfulArrivalCount)
        return b.edge.successfulArrivalCount - a.edge.successfulArrivalCount
      return a.orderIdx - b.orderIdx
    })

    const best = scored[0]!.edge
    return {
      optionId: JSON.stringify([optionPrefix, best.fromNode, best.actionSignature, best.toNode]),
      fromNode: best.fromNode,
      toNode: best.toNode,
      actionSignature: best.actionSignature,
      ...(best.implicitContextKey ? { implicitContextKey: true } : { contextKey: best.contextKey }),
    }
  }

  // `P0-02-A`: Pre-compute active-bookmark physical round-trip first-step exclusions over observed
  // survival channels BEFORE the missing-critical-channel early conservation return (`P9219+`) so
  // `Y = unobserved` keeps `safetyMargin: 'unknown'` while still excluding proven-fatal bookmark
  // round-trip steps like `A -> S (-40) -> F (0) -> B (-60) -> A (0)`!
  if (
    (
      state.activeBookmark !== undefined
      || previousMode === 'return_to_service'
      || previousMode === 'service_interaction'
      || previousMode === 'conserve_and_seek_anchor'
      || previousMode === 'resume_frontier'
    )
    && state.activeBookmark
    && (standingStage.status === 'unconfirmed' || missingEstimateChannelIds.length > 0)
  ) {
    const preBm = state.activeBookmark
    const preBmDeficits = preBm.triggerDeficitChannelIds && preBm.triggerDeficitChannelIds.length > 0
      ? preBm.triggerDeficitChannelIds
      : effectiveDeficitIds
    const preServiceableForBm = findServiceableAnchorMap(state, preBmDeficits, predicateCtx)
    // `P0-01`: Keep `preReturnCapablePhysForBm` strictly within `physicalSafetyAnchorsByNode`
    // (observed terminal survival anchors ONLY!) — NEVER merge `preServiceableForBm` back into
    // physical survival return targets so anchors covering only unobserved `Y` or action `Z`
    // cannot truncate active-bookmark physical survival checks!
    const preReturnCapablePhysForBm = new Map<string, string>()
    for (const [aNode, aId] of physicalSafetyAnchorsByNode.entries()) {
      if (aNode === preBm.frontierNodeId || hasVerifiedDirectedPath(state, aNode, preBm.frontierNodeId, predicateCtx))
        preReturnCapablePhysForBm.set(aNode, aId)
    }

    const preBmTargetMap = new Map<string, string>([[preBm.frontierNodeId, preBm.bookmarkId]])
    const preOutSearch = findCandidateDirectedPathsWithMeta(
      state,
      currentNode,
      preBmTargetMap,
      registeredCriticalChannels,
      riskResolver,
      predicateCtx,
    )
    const preSeeds = collectBookmarkAnchorSeeds(state, preBm, preBmDeficits)
    const preCorridor = collectExactCorridorNodesBetweenAnchorsAndFrontier(
      state,
      preSeeds.anchorNodeIds,
      preBm.frontierNodeId,
      predicateCtx,
    )
    const preCorridorNodes = new Set<string>([
      ...(currentNode !== preBm.frontierNodeId ? [currentNode] : []),
      ...preServiceableForBm.keys(),
      ...preReturnCapablePhysForBm.keys(),
      ...preSeeds.anchorNodeIds,
      ...(preBm.corridorNodeIds ?? []),
      ...preCorridor,
    ])
    preCorridorNodes.delete(preBm.frontierNodeId)
    for (const outCand of preOutSearch.paths) {
      for (const e of outCand.edges) {
        if (e.fromNode !== preBm.frontierNodeId)
          preCorridorNodes.add(e.fromNode)
        if (e.toNode !== preBm.frontierNodeId)
          preCorridorNodes.add(e.toNode)
      }
    }
    const isPreLegalPush = (opt: ProposedAdvanceOption): boolean => {
      if (opt.fromNode !== preBm.frontierNodeId)
        return false
      const dest = classifyStepDestination(opt)
      if (!dest.known)
        return true
      return dest.nodeId !== preBm.frontierNodeId
        && dest.nodeId !== opt.fromNode
        && !preServiceableForBm.has(dest.nodeId)
        && !preReturnCapablePhysForBm.has(dest.nodeId)
        && !preCorridorNodes.has(dest.nodeId)
    }
    const preLivePush = currentNode === preBm.frontierNodeId && proposedAdvance ? proposedAdvance : undefined
    const prePush: ProposedAdvanceOption | undefined = preLivePush
      ? (isPreLegalPush(preLivePush) ? preLivePush : undefined)
      : (params.nextFrontierPush
          ? (isPreLegalPush(params.nextFrontierPush) ? params.nextFrontierPush : undefined)
          : selectSemanticBestOutgoingOption(
              preBm.frontierNodeId,
              preReturnCapablePhysForBm,
              'pre_frontier',
              e => isPreLegalPush({
                optionId: 'check',
                fromNode: e.fromNode,
                toNode: e.toNode,
                actionSignature: e.actionSignature,
                ...(e.implicitContextKey ? { implicitContextKey: true } : { contextKey: e.contextKey }),
              }),
            ))

    if (prePush && isPreLegalPush(prePush) && preOutSearch.paths.length > 0) {
      const {
        genuineCandidateAnchorNodes: preBmGenuineCandidates,
        knownUnserviceableAnchorNodes: preBmKnownUnserviceable,
      } = classifyAnchorDestinationNodes(state, preBmDeficits, predicateCtx)
      const preTruncSet = new Set<string>(preOutSearch.truncatedFirstStepKeys)
      interface PreSum {
        rKeys: Set<string>
        sawNonFatal: boolean
        sawFatalOrOverflow: boolean
        sawTrunc: boolean
      }
      const preByTriplet = new Map<string, PreSum>()
      const preByFourTuple = new Map<string, Omit<PreSum, 'rKeys'>>()
      const prePushSamples = riskResolver.resolveOptionSamples(prePush)
      const prePushDest = classifyStepDestination(prePush)
      const prePushIsUnserviceableAnchor = prePushDest.known
        && preBmKnownUnserviceable.has(prePushDest.nodeId)
        && !preBmGenuineCandidates.has(prePushDest.nodeId)

      for (const outCand of preOutSearch.paths) {
        const outEnd = outCand.edges.length > 0 ? outCand.edges[outCand.edges.length - 1]!.toNode : currentNode
        if (outEnd !== preBm.frontierNodeId || prePush.fromNode !== outEnd)
          continue
        const firstOut = outCand.edges[0]
        const tKey = firstOut
          ? makeStepTripletKey(firstOut.fromNode, firstOut.actionSignature, firstOut.toNode)
          : makeStepExclusionKey(prePush)
        const rKey = firstOut
          ? makeRouteEdgeKey(
              firstOut.fromNode,
              firstOut.actionSignature,
              firstOut.toNode,
              firstOut.contextKey,
              firstOut.implicitContextKey,
            )
          : undefined
        const sum = preByTriplet.get(tKey) ?? {
          rKeys: new Set<string>(),
          sawNonFatal: false,
          sawFatalOrOverflow: false,
          sawTrunc: false,
        }
        const rSum = rKey !== undefined
          ? (preByFourTuple.get(rKey) ?? {
              sawNonFatal: false,
              sawFatalOrOverflow: false,
              sawTrunc: false,
            })
          : undefined
        if (rKey)
          sum.rKeys.add(rKey)
        if (outCand.tailTruncated || preTruncSet.has(tKey) || (rKey !== undefined && preTruncSet.has(rKey))) {
          sum.sawTrunc = true
          if (rSum)
            rSum.sawTrunc = true
        }

        const outStepDescs: VetoableStepDescriptor[] = outCand.edges.map(e => ({
          step: e,
          samples: riskResolver.resolveEdgeSamples(e),
        }))
        const outAndPushSeq: VetoableStepDescriptor[] = [
          ...outStepDescs,
          { step: prePush, samples: prePushSamples },
        ]
        const outPushPhys = evaluateMultiHopPhysicalSequenceSafety(outAndPushSeq, currentBalances)
        const preTransitVerdict = prePushIsUnserviceableAnchor && prePushDest.known
          ? evaluateForwardTransitThroughUnserviceableAnchor(
              state,
              preBm.frontierNodeId,
              prePushDest.nodeId,
              { step: prePush, samples: prePushSamples },
              prePushSamples,
              registeredCriticalChannels,
              validatedCapabilityRequirements,
              currentBalances,
              riskResolver,
              new Set(),
              'unconfirmed',
              state.thresholds.exitThresholdH,
              predicateCtx,
              true,
              outStepDescs,
            )
          : undefined
        if (
          outPushPhys === 'proven_fatal'
          || outPushPhys === 'unconfirmed_overflow'
          || preTransitVerdict?.kind === 'physical_joint_fatality'
          || preTransitVerdict?.kind === 'unconfirmed_overflow'
        ) {
          sum.sawFatalOrOverflow = true
          if (rSum)
            rSum.sawFatalOrOverflow = true
        }
        else if (!prePushDest.known || preReturnCapablePhysForBm.size === 0) {
          sum.sawNonFatal = true
          if (rSum)
            rSum.sawNonFatal = true
        }
        else {
          const preRet = evaluateBestReturnFrom(
            prePushDest.nodeId,
            outAndPushSeq,
            currentBalances,
            preReturnCapablePhysForBm,
          )
          if (preRet.searchTruncated) {
            sum.sawTrunc = true
            if (rSum)
              rSum.sawTrunc = true
          }
          if (preRet.allContinuationsFatalOrAmbiguous) {
            sum.sawFatalOrOverflow = true
            if (rSum)
              rSum.sawFatalOrOverflow = true
          }
          else {
            sum.sawNonFatal = true
            if (rSum)
              rSum.sawNonFatal = true
          }
        }
        preByTriplet.set(tKey, sum)
        if (rKey !== undefined && rSum !== undefined)
          preByFourTuple.set(rKey, rSum)
      }

      const preExcl: string[] = []
      const preExclSeen = new Set<string>()
      for (const [tKey, sum] of preByTriplet.entries()) {
        if (sum.sawFatalOrOverflow && !sum.sawNonFatal && !sum.sawTrunc) {
          if (!preExclSeen.has(tKey)) {
            preExclSeen.add(tKey)
            preExcl.push(tKey)
          }
          for (const rk of sum.rKeys) {
            if (!preExclSeen.has(rk)) {
              preExclSeen.add(rk)
              preExcl.push(rk)
            }
          }
        }
      }
      for (const [rKey, rSum] of preByFourTuple.entries()) {
        if (rSum.sawFatalOrOverflow && !rSum.sawNonFatal && !rSum.sawTrunc) {
          if (!preExclSeen.has(rKey)) {
            preExclSeen.add(rKey)
            preExcl.push(rKey)
          }
        }
      }
      activeBookmarkCurrentRtExcludedKeys = preExcl
    }
  }

  if (standingStage.status === 'unconfirmed' || missingEstimateChannelIds.length > 0) {
    const missingId = standingStage.status === 'unconfirmed'
      ? standingStage.bottleneckChannelId
      : missingEstimateChannelIds[0]!
    return buildConservationResponse(state, {
      safetyMargin: 'unknown',
      bottleneckChannelId: missingId,
      crossedIrreversibleBoundary: false,
      reason: `Critical capability or survival channel ${JSON.stringify(missingId)} lacks confirmed observation estimate; conserving until verified.`,
    })
  }

  if (standingStage.margin <= state.thresholds.emergencyThreshold) {
    const anchorAtCurrent = serviceableAnchorsByNode.get(currentNode)
    const emergencyConvId = selectRecommendedFieldConversion(
      state,
      effectiveDeficitIds,
      currentBalances,
      registeredCriticalChannels,
      validatedCapabilityRequirements,
      predicateCtx,
    )
    const safeRetreatRoute = standingReturn.kind === 'reachable_evaluated'
      ? toRouteSteps(standingReturn.routeEdges)
      : undefined
    const selectedEmergencyAnchor = anchorAtCurrent
      ?? (standingReturn.kind === 'reachable_evaluated' ? standingReturn.anchorId : undefined)
    const selectedEmergencyAnchorObj = selectedEmergencyAnchor
      ? getOwnRecordValue(state.anchors, selectedEmergencyAnchor)
      : undefined
    const selectedEmergencyAnchorNode = anchorAtCurrent
      ? currentNode
      : (selectedEmergencyAnchorObj ? getAnchorNodeId(selectedEmergencyAnchorObj) : undefined)
    const reason = `Critical survival margin (${standingStage.margin.toFixed(3)}) breached emergencyThreshold (${state.thresholds.emergencyThreshold}).`
    const bookmark = buildOrKeepBookmark(
      state,
      currentNode,
      stepIndex,
      reason,
      effectiveDeficitIds,
      params.frontierContext,
      undefined,
      standingReturn.kind === 'reachable_evaluated' ? standingReturn.routeEdges : undefined,
      selectedEmergencyAnchor ? [selectedEmergencyAnchor] : undefined,
      selectedEmergencyAnchorNode ? [selectedEmergencyAnchorNode] : undefined,
    )
    const directives: ConservationDirective[] = [
      ...(emergencyConvId ? ['use_field_stock_conversion' as const] : []),
      'hold_survival_reserve',
      'avoid_high_loss_optional_edges',
    ]

    return {
      state: {
        ...state,
        mode: 'emergency_survival',
        activeBookmark: bookmark,
        ...(selectedEmergencyAnchor ? { targetAnchorId: selectedEmergencyAnchor } : {}),
      },
      sccSummary,
      decision: {
        mode: 'emergency_survival',
        previousMode,
        preemptActiveObjective: !state.shadowMode,
        shadowOnly: state.shadowMode,
        safetyMargin: sanitizeDecisionMargin(standingStage.margin),
        ...(standingStage.bottleneckChannelId ? { bottleneckChannelId: standingStage.bottleneckChannelId } : {}),
        ...(selectedEmergencyAnchor ? { selectedAnchorId: selectedEmergencyAnchor } : {}),
        ...(safeRetreatRoute ? { plannedRoute: safeRetreatRoute } : {}),
        ...(emergencyConvId ? { recommendedFieldConversionId: emergencyConvId } : {}),
        conservationDirectives: directives,
        bookmark,
        crossedIrreversibleBoundary: false,
        reason,
      },
    }
  }

  let workingState: HomeostaticLogisticsState = state
  let resumedBookmarkFromCompletedCycle: SuspendedFrontierBookmark | undefined
  let completedCycleSignature: string | undefined

  const inActiveBookmarkLifecycle = workingState.activeBookmark !== undefined
    || previousMode === 'return_to_service'
    || previousMode === 'service_interaction'
    || previousMode === 'conserve_and_seek_anchor'
    || previousMode === 'resume_frontier'

  if (inActiveBookmarkLifecycle && workingState.activeBookmark) {
    const bookmark = workingState.activeBookmark
    const bookmarkDeficits = bookmark.triggerDeficitChannelIds && bookmark.triggerDeficitChannelIds.length > 0
      ? bookmark.triggerDeficitChannelIds
      : effectiveDeficitIds
    const allServiceableForBookmark = findServiceableAnchorMap(workingState, bookmarkDeficits, predicateCtx)
    const returnCapableServiceableForBookmark = new Map<string, string>()
    for (const [aNode, aId] of allServiceableForBookmark.entries()) {
      if (
        aNode === bookmark.frontierNodeId
        || hasVerifiedDirectedPath(workingState, aNode, bookmark.frontierNodeId, predicateCtx)
      ) {
        returnCapableServiceableForBookmark.set(aNode, aId)
      }
    }

    const bookmarkTargetMap = new Map<string, string>([[bookmark.frontierNodeId, bookmark.bookmarkId]])
    const outboundSearch = findCandidateDirectedPathsWithMeta(
      workingState,
      currentNode,
      bookmarkTargetMap,
      registeredCriticalChannels,
      riskResolver,
      predicateCtx,
    )
    const outboundCandidates = outboundSearch.paths
    const outboundTruncatedKeySet = new Set<string>(outboundSearch.truncatedFirstStepKeys)

    const {
      genuineCandidateAnchorNodes: bmGenuineCandidateAnchorNodes,
      knownUnserviceableAnchorNodes: bmKnownUnserviceableAnchorNodes,
    } = classifyAnchorDestinationNodes(workingState, bookmarkDeficits, predicateCtx)

    const bookmarkSeeds = collectBookmarkAnchorSeeds(workingState, bookmark, bookmarkDeficits)
    const exactCorridor = collectExactCorridorNodesBetweenAnchorsAndFrontier(
      workingState,
      bookmarkSeeds.anchorNodeIds,
      bookmark.frontierNodeId,
      predicateCtx,
    )

    const outboundCorridorNodes = new Set<string>([
      ...(currentNode !== bookmark.frontierNodeId ? [currentNode] : []),
      ...allServiceableForBookmark.keys(),
      ...bookmarkSeeds.anchorNodeIds,
      ...(bookmark.corridorNodeIds ?? []),
      ...exactCorridor,
    ])
    outboundCorridorNodes.delete(bookmark.frontierNodeId)

    for (const outCand of outboundCandidates) {
      for (const e of outCand.edges) {
        if (e.fromNode !== bookmark.frontierNodeId)
          outboundCorridorNodes.add(e.fromNode)
        if (e.toNode !== bookmark.frontierNodeId)
          outboundCorridorNodes.add(e.toNode)
      }
    }

    const isLegalForwardFrontierPush = (opt: ProposedAdvanceOption): boolean => {
      if (opt.fromNode !== bookmark.frontierNodeId)
        return false
      const dest = classifyStepDestination(opt)
      if (!dest.known)
        return true
      return dest.nodeId !== bookmark.frontierNodeId
        && dest.nodeId !== opt.fromNode
        && !allServiceableForBookmark.has(dest.nodeId)
        && !outboundCorridorNodes.has(dest.nodeId)
    }

    const explicitPushIllegal = Boolean(
      params.nextFrontierPush && !isLegalForwardFrontierPush(params.nextFrontierPush),
    )

    const liveFrontierProposal: ProposedAdvanceOption | undefined = currentNode === bookmark.frontierNodeId
      && proposedAdvance
      ? proposedAdvance
      : undefined

    const liveProposalIllegal = Boolean(
      liveFrontierProposal && !isLegalForwardFrontierPush(liveFrontierProposal),
    )

    const frontierPush: ProposedAdvanceOption | undefined = liveFrontierProposal
      ? (liveProposalIllegal ? undefined : liveFrontierProposal)
      : (explicitPushIllegal
          ? undefined
          : (params.nextFrontierPush
            ?? selectSemanticBestOutgoingOption(
              bookmark.frontierNodeId,
              allServiceableForBookmark,
              'frontier',
              e => isLegalForwardFrontierPush({
                optionId: 'check',
                fromNode: e.fromNode,
                toNode: e.toNode,
                actionSignature: e.actionSignature,
                ...(e.implicitContextKey ? { implicitContextKey: true } : { contextKey: e.contextKey }),
              }),
            )))

    type RoundTripVetoReason
      = | 'margin_below_threshold'
        | 'physical_joint_fatality'
        | 'unconfirmed_overflow'
        | 'insufficient_evidence'
        | 'unreachable'

    type RoundTripOutcome
      = | {
        kind: 'reachable_evaluated'
        margin: number
        outboundRoute: RouteEdgeEvidence[]
        bottleneckChannelId?: string
        vetoReason?: 'margin_below_threshold'
        searchTruncated?: boolean
        fatalFirstStepKeys: string[]
        unconfirmedOverflowFirstStepKeys: string[]
        excludedFirstStepKeys: string[]
      }
      | {
        kind: 'unreachable'
        stage: 'outbound_to_bookmark' | 'retreat_from_frontier_push'
        vetoReason: 'unreachable'
        searchTruncated?: boolean
        fatalFirstStepKeys: string[]
        unconfirmedOverflowFirstStepKeys: string[]
        excludedFirstStepKeys: string[]
      }
      | {
        kind: 'all_routes_fatal'
        vetoReason: 'physical_joint_fatality'
        bestFatalMargin: number | 'unknown'
        bottleneckChannelId?: string
        searchTruncated?: boolean
        fatalFirstStepKeys: string[]
        unconfirmedOverflowFirstStepKeys: string[]
        excludedFirstStepKeys: string[]
      }
      | {
        kind: 'insufficient_evidence'
        reasonKind: 'missing_measurement' | 'ambiguous_overflow'
        vetoReason: RoundTripVetoReason
        bottleneckChannelId?: string
        searchTruncated?: boolean
        undecidedForwardExit?: boolean
        fatalFirstStepKeys: string[]
        unconfirmedOverflowFirstStepKeys: string[]
        excludedFirstStepKeys: string[]
      }

    const computeStrictRoundTrip = (
      balances: ReadonlyMap<string, number>,
    ): RoundTripOutcome => {
      if (
        outboundCandidates.length === 0
        && outboundSearch.truncatedFirstStepKeys.length === 0
        && !outboundSearch.anyTruncated
      ) {
        return {
          kind: 'unreachable',
          stage: 'outbound_to_bookmark',
          vetoReason: 'unreachable',
          fatalFirstStepKeys: [],
          unconfirmedOverflowFirstStepKeys: [],
          excludedFirstStepKeys: [],
        }
      }
      if (
        liveProposalIllegal
        || (!liveFrontierProposal && explicitPushIllegal)
        || !frontierPush
        || !isLegalForwardFrontierPush(frontierPush)
      ) {
        return {
          kind: 'insufficient_evidence',
          reasonKind: 'missing_measurement',
          vetoReason: 'insufficient_evidence',
          fatalFirstStepKeys: [],
          unconfirmedOverflowFirstStepKeys: [],
          excludedFirstStepKeys: [],
        }
      }

      const frontierDest = classifyStepDestination(frontierPush)
      const isFrontierPushUnserviceableAnchor = frontierDest.known
        && bmKnownUnserviceableAnchorNodes.has(frontierDest.nodeId)
        && !bmGenuineCandidateAnchorNodes.has(frontierDest.nodeId)

      let bestRt = Number.NEGATIVE_INFINITY
      let bestOutbound: RouteEdgeEvidence[] | undefined
      let bestBottleneck: string | undefined
      let sawTruncatedInRt = Boolean(
        outboundSearch.anyTruncated
        || outboundSearch.truncatedFirstStepKeys.length > 0,
      )
      let sawGenuineInsufficient = sawTruncatedInRt
      let sawAmbiguousOverflow = false
      let sawUndecidedForwardExit = false
      let fallbackBottleneck: string | undefined
      let sawFatal = false
      let bestFatal = Number.NEGATIVE_INFINITY

      interface RtFirstStepSummary {
        rKeys: Set<string>
        sawSafe: boolean
        sawFatal: boolean
        sawOverflow: boolean
        sawInsufficient: boolean
        sawTruncated: boolean
      }
      const rtTripletSummary = new Map<string, RtFirstStepSummary>()
      const rtFourTupleSummary = new Map<string, Omit<RtFirstStepSummary, 'rKeys'>>()

      const recordRtFirstStepClass = (
        firstOutboundEdge: RouteEdgeEvidence | undefined,
        pushOpt: ProposedAdvanceOption,
        cls: FirstStepContinuationClass,
        tailTruncated = false,
      ): void => {
        let tKey: string
        let rKey: string | undefined
        if (firstOutboundEdge) {
          tKey = makeStepTripletKey(
            firstOutboundEdge.fromNode,
            firstOutboundEdge.actionSignature,
            firstOutboundEdge.toNode,
          )
          rKey = makeRouteEdgeKey(
            firstOutboundEdge.fromNode,
            firstOutboundEdge.actionSignature,
            firstOutboundEdge.toNode,
            firstOutboundEdge.contextKey,
            firstOutboundEdge.implicitContextKey,
          )
        }
        else {
          tKey = makeStepExclusionKey(pushOpt)
          const pDest = classifyStepDestination(pushOpt)
          if (pDest.known && (pushOpt.contextKey !== undefined || pushOpt.implicitContextKey === true)) {
            const expCtx = getExplicitContextKey(pushOpt)
            rKey = makeRouteEdgeKey(
              pushOpt.fromNode,
              pushOpt.actionSignature,
              pDest.nodeId,
              expCtx,
              expCtx === undefined,
            )
          }
        }
        const isTrunc = tailTruncated
          || outboundTruncatedKeySet.has(tKey)
          || (rKey !== undefined && outboundTruncatedKeySet.has(rKey))
        const tSum = rtTripletSummary.get(tKey) ?? {
          rKeys: new Set<string>(),
          sawSafe: false,
          sawFatal: false,
          sawOverflow: false,
          sawInsufficient: false,
          sawTruncated: false,
        }
        if (rKey !== undefined)
          tSum.rKeys.add(rKey)
        if (isTrunc)
          tSum.sawTruncated = true
        if (cls === 'proven_safe')
          tSum.sawSafe = true
        else if (cls === 'proven_fatal')
          tSum.sawFatal = true
        else if (cls === 'ambiguous_overflow')
          tSum.sawOverflow = true
        else
          tSum.sawInsufficient = true
        rtTripletSummary.set(tKey, tSum)

        if (rKey !== undefined) {
          const rSum = rtFourTupleSummary.get(rKey) ?? {
            sawSafe: false,
            sawFatal: false,
            sawOverflow: false,
            sawInsufficient: false,
            sawTruncated: false,
          }
          if (isTrunc)
            rSum.sawTruncated = true
          if (cls === 'proven_safe')
            rSum.sawSafe = true
          else if (cls === 'proven_fatal')
            rSum.sawFatal = true
          else if (cls === 'ambiguous_overflow')
            rSum.sawOverflow = true
          else
            rSum.sawInsufficient = true
          rtFourTupleSummary.set(rKey, rSum)
        }
      }

      const pushSamples = riskResolver.resolveOptionSamples(frontierPush)
      const stage0ForRt = evaluateStageCapabilities(
        balances,
        workingState.channels,
        registeredCriticalChannels,
        validatedCapabilityRequirements,
        workingState.thresholds,
      )

      for (const outCand of outboundCandidates) {
        if (outCand.tailTruncated) {
          sawGenuineInsufficient = true
          sawTruncatedInRt = true
        }
        const outEndNode = outCand.edges.length > 0
          ? outCand.edges[outCand.edges.length - 1]!.toNode
          : currentNode
        if (outEndNode !== bookmark.frontierNodeId || frontierPush.fromNode !== outEndNode)
          continue
        const outStepDescs: VetoableStepDescriptor[] = outCand.edges.map(e => ({
          step: e,
          samples: riskResolver.resolveEdgeSamples(e),
        }))
        const pushStepDescForRt: VetoableStepDescriptor = {
          step: frontierPush,
          samples: pushSamples,
        }
        const outAndPushSeq: VetoableStepDescriptor[] = [
          ...outStepDescs,
          pushStepDescForRt,
        ]
        const outSamples = outStepDescs.map(d => d.samples)
        const outPushSafety = evaluateMultiHopPhysicalSequenceSafety(outAndPushSeq, balances)
        if (outPushSafety === 'proven_fatal') {
          sawFatal = true
          const vetoPrefixEval = evaluateTrajectoryQuantileMargin(
            [...outSamples, pushSamples],
            balances,
            workingState.channels,
            registeredCriticalChannels,
            validatedCapabilityRequirements,
            workingState.thresholds,
          )
          if (vetoPrefixEval.kind === 'evaluated' && vetoPrefixEval.quantileMargin > bestFatal) {
            bestFatal = vetoPrefixEval.quantileMargin
            fallbackBottleneck = vetoPrefixEval.bottleneckChannelId
          }
          recordRtFirstStepClass(outCand.edges[0], frontierPush, 'proven_fatal', Boolean(outCand.tailTruncated))
          continue
        }
        if (outPushSafety === 'unconfirmed_overflow') {
          sawAmbiguousOverflow = true
          recordRtFirstStepClass(outCand.edges[0], frontierPush, 'ambiguous_overflow', Boolean(outCand.tailTruncated))
          continue
        }

        // `P0-02-B`, `P1-NEW-02`, `NEW P1-01` & `P2-01`: If `frontierPush` targets a known
        // non-serviceable anchor `S`, evaluate `[...outStepDescs, pushStepDescForRt, exit]` jointly
        // from `balances` (checking cross-context physical envelope BEFORE `pushSamples === 'unknown'`
        // or `outSamples === 'unknown'`), propagating undecided forward exits (`insufficient_evidence`
        // / `unconfirmed_overflow`) cleanly into `RoundTripOutcome`!
        let transitMarginCap: number | undefined
        if (isFrontierPushUnserviceableAnchor && frontierDest.known) {
          const transitVerdict = evaluateForwardTransitThroughUnserviceableAnchor(
            workingState,
            bookmark.frontierNodeId,
            frontierDest.nodeId,
            pushStepDescForRt,
            pushSamples,
            registeredCriticalChannels,
            validatedCapabilityRequirements,
            balances,
            riskResolver,
            new Set(),
            stage0ForRt.status,
            workingState.thresholds.exitThresholdH,
            predicateCtx,
            true,
            outStepDescs,
          )
          if (transitVerdict.kind === 'physical_joint_fatality') {
            sawFatal = true
            recordRtFirstStepClass(outCand.edges[0], frontierPush, 'proven_fatal', Boolean(outCand.tailTruncated))
            continue
          }
          if (transitVerdict.kind === 'unconfirmed_overflow') {
            sawAmbiguousOverflow = true
            sawUndecidedForwardExit = true
            recordRtFirstStepClass(outCand.edges[0], frontierPush, 'ambiguous_overflow', Boolean(outCand.tailTruncated))
            continue
          }
          if (transitVerdict.kind === 'insufficient_evidence') {
            sawGenuineInsufficient = true
            sawUndecidedForwardExit = true
            recordRtFirstStepClass(outCand.edges[0], frontierPush, 'insufficient_evidence', Boolean(outCand.tailTruncated))
            continue
          }
          if (transitVerdict.kind === 'no_forward_exit') {
            continue
          }
          if (transitVerdict.kind === 'margin_below_threshold') {
            transitMarginCap = transitVerdict.bestMargin
          }
        }

        // An unexplored push destination (`frontierDest.known === false`) MUST NEVER borrow a
        // real node's return topology even if a real node happens to be named after the synthetic placeholder!
        if (!frontierDest.known) {
          sawGenuineInsufficient = true
          recordRtFirstStepClass(outCand.edges[0], frontierPush, 'insufficient_evidence', Boolean(outCand.tailTruncated))
          continue
        }

        const rawRetEval = evaluateBestReturnFrom(
          frontierDest.nodeId,
          outAndPushSeq,
          balances,
          returnCapableServiceableForBookmark,
        )
        const retEval = refineReturnOutcomeWithSurvivalSafety(
          frontierDest.nodeId,
          outAndPushSeq,
          balances,
          returnCapableServiceableForBookmark,
          rawRetEval,
          true,
        )
        const rtStepTruncated = Boolean(outCand.tailTruncated || retEval.searchTruncated)
        if (retEval.searchTruncated)
          sawTruncatedInRt = true

        if (retEval.kind === 'reachable_evaluated') {
          const retEndNode = retEval.routeEdges.length > 0
            ? retEval.routeEdges[retEval.routeEdges.length - 1]!.toNode
            : frontierDest.nodeId
          if (!returnCapableServiceableForBookmark.has(retEndNode))
            continue

          const effectiveRtMargin = transitMarginCap !== undefined
            ? Math.min(retEval.margin, transitMarginCap)
            : retEval.margin
          recordRtFirstStepClass(outCand.edges[0], frontierPush, 'proven_safe', rtStepTruncated)
          if (effectiveRtMargin > bestRt) {
            bestRt = effectiveRtMargin
            bestOutbound = outCand.edges
            bestBottleneck = retEval.bottleneckChannelId
          }
        }
        else if (retEval.kind === 'insufficient_evidence') {
          if (retEval.reasonKind === 'ambiguous_overflow') {
            sawAmbiguousOverflow = true
            recordRtFirstStepClass(outCand.edges[0], frontierPush, 'ambiguous_overflow', rtStepTruncated)
          }
          else {
            // `P1-01`: Genuine missing loss measurement on a normal return leg (e.g., `F -0-> S -unmeasured-> V -0-> F`)
            // is undecided forward evidence, NOT permanent structural infeasibility (`markedInfeasible = true`)!
            sawGenuineInsufficient = true
            sawUndecidedForwardExit = true
            recordRtFirstStepClass(outCand.edges[0], frontierPush, 'insufficient_evidence', rtStepTruncated)
          }
          fallbackBottleneck = fallbackBottleneck ?? retEval.bottleneckChannelId
        }
        else if (retEval.kind === 'all_routes_fatal') {
          if (retEval.searchTruncated)
            sawGenuineInsufficient = true
          sawFatal = true
          if (typeof retEval.bestFatalMargin === 'number' && retEval.bestFatalMargin > bestFatal) {
            bestFatal = retEval.bestFatalMargin
            fallbackBottleneck = retEval.bottleneckChannelId
          }
          else {
            fallbackBottleneck = fallbackBottleneck ?? retEval.bottleneckChannelId
          }
          recordRtFirstStepClass(outCand.edges[0], frontierPush, 'proven_fatal', rtStepTruncated)
        }
        else if (retEval.kind === 'unreachable') {
          if (retEval.searchTruncated) {
            sawGenuineInsufficient = true
            recordRtFirstStepClass(outCand.edges[0], frontierPush, 'insufficient_evidence', rtStepTruncated)
          }
          else if (!isFrontierPushUnserviceableAnchor) {
            // `NEW P1-01`: Even for non-anchor irreversible destinations `S`, check whether `S` has
            // a non-vetoed unmeasured/pending forward exit `S -> V` so turn-2 bookmark re-evaluation
            // never locks an unmeasured forward exit into permanent `logisticsCycleInfeasible: true`!
            let postOutPushBal: ReadonlyMap<string, number> = new Map(balances)
            for (const d of outAndPushSeq)
              postOutPushBal = advanceRunningBalancesConservativelyForState(workingState, riskResolver, d, postOutPushBal)
            let hasUndecidedUnreachableForward = false
            for (const rawFwd of getOrderedRouteEdges(workingState.routeEdges)) {
              if (
                rawFwd.fromNode !== frontierDest.nodeId
                || rawFwd.toNode === bookmark.frontierNodeId
                || rawFwd.toNode === frontierDest.nodeId
              ) {
                continue
              }
              const normFwd = normalizeRouteEdgeEvidence(rawFwd, workingState.channels)
              const fwdStatus = classifyEdgeVerification(normFwd, predicateCtx)
              if (fwdStatus === 'blocked_preconditions')
                continue
              if (fwdStatus === 'unverified_arrival' && normFwd.traversalCount > 0 && normFwd.successfulArrivalCount === 0)
                continue
              const fwdSamples = riskResolver.resolveEdgeSamples(normFwd)
              const isUndecidedEdge = fwdSamples === 'unknown'
                || (fwdStatus === 'unverified_arrival' && normFwd.traversalCount === 0)
                || fwdStatus === 'pending_preconditions'
              if (!isUndecidedEdge)
                continue
              const fwdDesc: VetoableStepDescriptor = { step: normFwd, samples: fwdSamples }
              const fwdPhys = evaluateMultiHopPhysicalSequenceSafety([...outAndPushSeq, fwdDesc], balances)
              if (
                fwdPhys === 'proven_fatal'
                || riskResolver.isStepVetoedAsFatal(normFwd, balances)
                || riskResolver.isStepVetoedAsFatal(normFwd, postOutPushBal)
              ) {
                continue
              }
              hasUndecidedUnreachableForward = true
              break
            }
            if (hasUndecidedUnreachableForward) {
              sawGenuineInsufficient = true
              sawUndecidedForwardExit = true
              recordRtFirstStepClass(outCand.edges[0], frontierPush, 'insufficient_evidence', rtStepTruncated)
            }
          }
        }
      }

      const rtFatalKeys: string[] = []
      const rtOverflowKeys: string[] = []
      const rtExcludedKeys: string[] = []
      const seenRtFatal = new Set<string>()
      const seenRtOverflow = new Set<string>()
      const seenRtExcluded = new Set<string>()
      const addRtUnique = (arr: string[], set: Set<string>, key: string): void => {
        if (!set.has(key)) {
          set.add(key)
          arr.push(key)
        }
      }

      for (const [tKey, sum] of rtTripletSummary.entries()) {
        if (!sum.sawSafe && !sum.sawInsufficient && !sum.sawTruncated) {
          if (sum.sawFatal && !sum.sawOverflow) {
            addRtUnique(rtFatalKeys, seenRtFatal, tKey)
            for (const rk of sum.rKeys)
              addRtUnique(rtFatalKeys, seenRtFatal, rk)
          }
          if (sum.sawOverflow) {
            addRtUnique(rtOverflowKeys, seenRtOverflow, tKey)
            for (const rk of sum.rKeys)
              addRtUnique(rtOverflowKeys, seenRtOverflow, rk)
          }
          if (sum.sawFatal || sum.sawOverflow) {
            addRtUnique(rtExcludedKeys, seenRtExcluded, tKey)
            for (const rk of sum.rKeys)
              addRtUnique(rtExcludedKeys, seenRtExcluded, rk)
          }
        }
      }
      for (const [rKey, sum] of rtFourTupleSummary.entries()) {
        if (!sum.sawSafe && !sum.sawInsufficient && !sum.sawTruncated) {
          if (sum.sawFatal && !sum.sawOverflow)
            addRtUnique(rtFatalKeys, seenRtFatal, rKey)
          if (sum.sawOverflow)
            addRtUnique(rtOverflowKeys, seenRtOverflow, rKey)
          if (sum.sawFatal || sum.sawOverflow)
            addRtUnique(rtExcludedKeys, seenRtExcluded, rKey)
        }
      }

      if (bestOutbound) {
        return {
          kind: 'reachable_evaluated',
          margin: bestRt,
          outboundRoute: bestOutbound,
          ...(bestBottleneck ? { bottleneckChannelId: bestBottleneck } : {}),
          ...(bestRt < workingState.thresholds.exitThresholdH ? { vetoReason: 'margin_below_threshold' as const } : {}),
          ...(sawTruncatedInRt ? { searchTruncated: true } : {}),
          fatalFirstStepKeys: rtFatalKeys,
          unconfirmedOverflowFirstStepKeys: rtOverflowKeys,
          excludedFirstStepKeys: rtExcludedKeys,
        }
      }
      if (sawGenuineInsufficient || sawAmbiguousOverflow) {
        return {
          kind: 'insufficient_evidence',
          reasonKind: sawGenuineInsufficient ? 'missing_measurement' : 'ambiguous_overflow',
          vetoReason: sawGenuineInsufficient ? 'insufficient_evidence' : 'unconfirmed_overflow',
          ...(fallbackBottleneck ? { bottleneckChannelId: fallbackBottleneck } : {}),
          ...(sawTruncatedInRt ? { searchTruncated: true } : {}),
          ...(sawUndecidedForwardExit ? { undecidedForwardExit: true } : {}),
          fatalFirstStepKeys: rtFatalKeys,
          unconfirmedOverflowFirstStepKeys: rtOverflowKeys,
          excludedFirstStepKeys: rtExcludedKeys,
        }
      }
      if (sawFatal) {
        return {
          kind: 'all_routes_fatal',
          vetoReason: 'physical_joint_fatality',
          bestFatalMargin: sanitizeDecisionMargin(bestFatal),
          ...(fallbackBottleneck ? { bottleneckChannelId: fallbackBottleneck } : {}),
          ...(sawTruncatedInRt ? { searchTruncated: true } : {}),
          fatalFirstStepKeys: rtFatalKeys,
          unconfirmedOverflowFirstStepKeys: rtOverflowKeys,
          excludedFirstStepKeys: rtExcludedKeys,
        }
      }
      return {
        kind: 'unreachable',
        stage: 'retreat_from_frontier_push',
        vetoReason: 'unreachable',
        ...(sawTruncatedInRt ? { searchTruncated: true } : {}),
        fatalFirstStepKeys: rtFatalKeys,
        unconfirmedOverflowFirstStepKeys: rtOverflowKeys,
        excludedFirstStepKeys: rtExcludedKeys,
      }
    }

    const currentRt = computeStrictRoundTrip(currentBalances)
    activeBookmarkCurrentRtExcludedKeys = currentRt.excludedFirstStepKeys
    const fullCapRt = computeStrictRoundTrip(fullCapacityBalances)
    const anchorAtCurrent = allServiceableForBookmark.get(currentNode)
    const savedSigCurrent = isCycleSignatureCurrentForState(
      bookmark.activeCycleSignature,
      workingState,
    )
    const activeAnchorId: string | undefined = anchorAtCurrent
      ?? workingState.targetAnchorId
      ?? (savedSigCurrent ? parseAnchorIdFromCycleSignature(bookmark.activeCycleSignature!) : undefined)
    const cycleSig = savedSigCurrent && bookmark.activeCycleSignature
      ? bookmark.activeCycleSignature
      : makeCycleSignature(bookmark, activeAnchorId, bookmarkDeficits, workingState)
    const effectiveCycleCount = getEffectiveCycleCount(workingState, cycleSig)
    const activeCycleTripped = isCycleRecordTripped(workingState, cycleSig)

    if (
      currentRt.kind === 'reachable_evaluated'
      && currentRt.margin >= workingState.thresholds.exitThresholdH
      && !activeCycleTripped
    ) {
      if (currentNode !== bookmark.frontierNodeId) {
        let liveProposalUnsafeOrDivergent = false
        let liveProposalBlockKey: string | undefined
        let liveProposalBlockKind: 'physical_joint_fatality' | 'unconfirmed_overflow' | 'insufficient_evidence' | undefined
        if (proposedAdvance) {
          if (!isStructurallyValidTransitStep(proposedAdvance)) {
            liveProposalUnsafeOrDivergent = true
          }
          const propDest = classifyStepDestination(proposedAdvance)
          const firstOutbound = currentRt.outboundRoute[0]
          const matchesFirstOutboundFullKey = Boolean(
            firstOutbound
            && propDest.known
            && proposedAdvance.fromNode === firstOutbound.fromNode
            && propDest.nodeId === firstOutbound.toNode
            && proposedAdvance.actionSignature === firstOutbound.actionSignature
            && (
              (proposedAdvance.contextKey === undefined && !proposedAdvance.implicitContextKey)
              || getExplicitContextKey(proposedAdvance) === getExplicitContextKey(firstOutbound)
            ),
          )
          const propSamples = riskResolver.resolveOptionSamples(proposedAdvance)
          const propStepEval = evaluateTrajectoryQuantileMargin(
            [propSamples],
            currentBalances,
            workingState.channels,
            registeredCriticalChannels,
            validatedCapabilityRequirements,
            workingState.thresholds,
          )
          const propPhysSafety = evaluateMultiHopPhysicalSequenceSafety(
            [{ step: proposedAdvance, samples: propSamples }],
            currentBalances,
          )
          const propSurvFatality = propSamples !== 'unknown'
            ? classifyTrajectorySurvivalFatality(
                [propSamples],
                currentBalances,
                workingState,
                validatedCapabilityRequirements,
              )
            : undefined
          const propKillsSurvival = riskResolver.isStepVetoedAsFatal(proposedAdvance, currentBalances)
            || propPhysSafety === 'proven_fatal'
            || propSurvFatality === 'proven_fatal'
            || (propStepEval.kind === 'evaluated' && propStepEval.minSurvivalBalanceAfter <= 0)
          const propHasMeasuredRisk = propSamples !== 'unknown'
            && (propSamples.outcomes.length > 0 || propSamples.rawSources.length > 0)
          const propOverflowAmbiguous = propPhysSafety === 'unconfirmed_overflow'
            || propSurvFatality === 'ambiguous_overflow'
            || (propHasMeasuredRisk && propStepEval.kind !== 'evaluated')

          if (propKillsSurvival) {
            liveProposalBlockKey = makeStepExclusionKey(proposedAdvance)
            liveProposalBlockKind = 'physical_joint_fatality'
            liveProposalUnsafeOrDivergent = true
          }
          else if (propOverflowAmbiguous) {
            liveProposalBlockKey = makeStepExclusionKey(proposedAdvance)
            liveProposalBlockKind = 'unconfirmed_overflow'
            liveProposalUnsafeOrDivergent = true
          }
          else if (propStepEval.kind !== 'evaluated') {
            liveProposalBlockKey = makeStepExclusionKey(proposedAdvance)
            liveProposalBlockKind = 'insufficient_evidence'
            liveProposalUnsafeOrDivergent = true
          }
          else if (
            !matchesFirstOutboundFullKey
            || propStepEval.quantileMargin <= workingState.thresholds.enterThresholdL
          ) {
            liveProposalUnsafeOrDivergent = true
          }
        }

        if (liveProposalBlockKey && liveProposalBlockKind && proposedAdvance) {
          const propDest = classifyStepDestination(proposedAdvance)
          const firstOutbound = currentRt.outboundRoute[0]
          const blockedMatchesOutboundStep = Boolean(
            firstOutbound
            && propDest.known
            && proposedAdvance.fromNode === firstOutbound.fromNode
            && propDest.nodeId === firstOutbound.toNode
            && proposedAdvance.actionSignature === firstOutbound.actionSignature,
          )
          if (blockedMatchesOutboundStep && propDest.known) {
            const liveBlockReason = liveProposalBlockKind === 'physical_joint_fatality'
              ? `Proposed outbound step (${JSON.stringify(proposedAdvance.fromNode)} -> ${JSON.stringify(propDest.nodeId)}) is fatal under live evidence; blocking frontier resume.`
              : (liveProposalBlockKind === 'unconfirmed_overflow'
                  ? `Proposed outbound step (${JSON.stringify(proposedAdvance.fromNode)} -> ${JSON.stringify(propDest.nodeId)}) triggers unconfirmed survival overflow under live evidence; blocking frontier resume.`
                  : `Proposed outbound step (${JSON.stringify(proposedAdvance.fromNode)} -> ${JSON.stringify(propDest.nodeId)}) lacks sufficient loss evidence under live context; blocking frontier resume.`)
            return buildConservationResponse(workingState, {
              safetyMargin: 'unknown',
              crossedIrreversibleBoundary: false,
              cycleSignature: cycleSig,
              excludedStepKeys: new Set([
                liveProposalBlockKey,
                ...(proposedAdvance.contextKey !== undefined || proposedAdvance.implicitContextKey
                  ? [makeRouteEdgeKey(
                      proposedAdvance.fromNode,
                      proposedAdvance.actionSignature,
                      propDest.nodeId,
                      proposedAdvance.contextKey,
                      proposedAdvance.implicitContextKey,
                    )]
                  : []),
                ...currentRt.excludedFirstStepKeys,
              ]),
              reason: liveBlockReason,
            })
          }
        }

        const resumedCopy = structuredClone(bookmark)
        const updatedCorridor = extractCorridorNodeIds(
          bookmark.frontierNodeId,
          currentRt.outboundRoute,
          resumedCopy.corridorNodeIds,
        )
        return {
          state: {
            ...workingState,
            mode: 'resume_frontier',
            activeBookmark: {
              ...resumedCopy,
              activeCycleSignature: cycleSig,
              ...(updatedCorridor.length > 0 ? { corridorNodeIds: updatedCorridor } : {}),
            },
            targetAnchorId: undefined,
          },
          sccSummary,
          decision: {
            mode: 'resume_frontier',
            previousMode,
            preemptActiveObjective: liveProposalUnsafeOrDivergent ? !workingState.shadowMode : false,
            shadowOnly: workingState.shadowMode,
            safetyMargin: sanitizeDecisionMargin(currentRt.margin),
            roundTripMargin: sanitizeDecisionMargin(currentRt.margin),
            plannedRoute: toRouteSteps(currentRt.outboundRoute),
            conservationDirectives: [],
            resumedBookmark: resumedCopy,
            crossedIrreversibleBoundary: false,
            cycleSignature: cycleSig,
            reason: `Full round-trip safety margin (${currentRt.margin.toFixed(3)}) >= exitThresholdH (${workingState.thresholds.exitThresholdH}); resuming suspended frontier.`,
          },
        }
      }

      if (!proposedAdvance) {
        const resumedCopy = structuredClone(bookmark)
        return {
          state: {
            ...workingState,
            mode: 'normal',
            activeBookmark: undefined,
            targetAnchorId: undefined,
          },
          sccSummary,
          decision: {
            mode: 'normal',
            previousMode,
            preemptActiveObjective: false,
            shadowOnly: workingState.shadowMode,
            safetyMargin: sanitizeDecisionMargin(currentRt.margin),
            roundTripMargin: sanitizeDecisionMargin(currentRt.margin),
            plannedRoute: toRouteSteps(currentRt.outboundRoute),
            conservationDirectives: [],
            resumedBookmark: resumedCopy,
            crossedIrreversibleBoundary: false,
            cycleSignature: cycleSig,
            reason: `Full round-trip safety margin (${currentRt.margin.toFixed(3)}) >= exitThresholdH (${workingState.thresholds.exitThresholdH}); arrived at frontier and popped bookmark.`,
          },
        }
      }

      resumedBookmarkFromCompletedCycle = structuredClone(bookmark)
      completedCycleSignature = cycleSig
      workingState = {
        ...workingState,
        mode: 'normal',
        activeBookmark: undefined,
        targetAnchorId: undefined,
      }
    }
    else {
      const isAtFullCapacity = deficits.subCapacityDeficitIds.length === 0
        || registeredCriticalChannels.every(
          ch =>
            ch.estimate?.capacity !== undefined
            && ch.estimate.lower >= ch.estimate.capacity - workingState.thresholds.causalVerificationEpsilon,
        )

      const fullCapRtTruncated = Boolean(fullCapRt.searchTruncated)
      const currentRtTruncated = Boolean(currentRt.searchTruncated)
      const anyRtUndecidedForwardExit = (
        (currentRt.kind === 'insufficient_evidence' && Boolean(currentRt.undecidedForwardExit))
        || (fullCapRt.kind === 'insufficient_evidence' && Boolean(fullCapRt.undecidedForwardExit))
      )
      const fullCapStructurallyInfeasible = !fullCapRtTruncated
        && !anyRtUndecidedForwardExit
        && (
          fullCapRt.kind === 'unreachable'
          || fullCapRt.kind === 'all_routes_fatal'
          || (
            fullCapRt.kind === 'reachable_evaluated'
            && fullCapRt.margin < workingState.thresholds.exitThresholdH
          )
        )

      const exceededCycleLimit = activeCycleTripped
      const anyRtTruncationBlocksPermanentInfeasible = (
        outboundSearch.anyTruncated
        || fullCapRtTruncated
        || currentRtTruncated
      )
      && !fullCapStructurallyInfeasible
      && !exceededCycleLimit
      const anyRtUndecidedForwardBlocksPermanentInfeasible = anyRtUndecidedForwardExit
        && !fullCapStructurallyInfeasible
        && !exceededCycleLimit

      if (
        !anyRtTruncationBlocksPermanentInfeasible
        && !anyRtUndecidedForwardBlocksPermanentInfeasible
        && (
          fullCapStructurallyInfeasible
          || exceededCycleLimit
          || (isAtFullCapacity && (currentRt.kind !== 'reachable_evaluated' || currentRt.margin < workingState.thresholds.exitThresholdH))
        )
      ) {
        const excluded = new Set<string>(currentRt.excludedFirstStepKeys)
        if (frontierPush) {
          const frontierDest = classifyStepDestination(frontierPush)
          const pushSamplesForExcl = riskResolver.resolveOptionSamples(frontierPush)
          const frontierPushItselfFatal = riskResolver.isStepVetoedAsFatal(frontierPush, currentBalances)
            || (
              pushSamplesForExcl !== 'unknown'
              && classifyTrajectorySurvivalFatality(
                [pushSamplesForExcl],
                currentBalances,
                workingState,
                validatedCapabilityRequirements,
              ) !== 'proven_safe'
            )
          const lacksReturnToBookmark = frontierDest.known
            && !hasVerifiedDirectedPath(workingState, frontierDest.nodeId, bookmark.frontierNodeId, predicateCtx)
          if (
            (frontierDest.known && (returnCapableServiceableForBookmark.size > 0 || lacksReturnToBookmark))
            || frontierPushItselfFatal
          ) {
            excluded.add(makeStepExclusionKey(frontierPush))
          }
        }
        if (explicitPushIllegal && params.nextFrontierPush)
          excluded.add(makeStepExclusionKey(params.nextFrontierPush))
        if (liveFrontierProposal) {
          const liveDest = classifyStepDestination(liveFrontierProposal)
          const liveSamplesForExcl = riskResolver.resolveOptionSamples(liveFrontierProposal)
          const livePushItselfFatal = riskResolver.isStepVetoedAsFatal(liveFrontierProposal, currentBalances)
            || (
              liveSamplesForExcl !== 'unknown'
              && classifyTrajectorySurvivalFatality(
                [liveSamplesForExcl],
                currentBalances,
                workingState,
                validatedCapabilityRequirements,
              ) !== 'proven_safe'
            )
          const liveLacksReturnToBookmark = liveDest.known
            && !hasVerifiedDirectedPath(workingState, liveDest.nodeId, bookmark.frontierNodeId, predicateCtx)
          if (
            liveProposalIllegal
            || livePushItselfFatal
            || (liveDest.known && (returnCapableServiceableForBookmark.size > 0 || liveLacksReturnToBookmark))
          ) {
            excluded.add(makeStepExclusionKey(liveFrontierProposal))
          }
        }
        for (const rawEdge of getOrderedRouteEdges(workingState.routeEdges)) {
          if (
            rawEdge.fromNode === bookmark.frontierNodeId
            && (outboundCorridorNodes.has(rawEdge.toNode) || allServiceableForBookmark.has(rawEdge.toNode))
          ) {
            excluded.add(makeStepTripletKey(rawEdge.fromNode, rawEdge.actionSignature, rawEdge.toNode))
          }
        }
        if (proposedAdvance) {
          const propSamples = riskResolver.resolveOptionSamples(proposedAdvance)
          if (
            riskResolver.isStepVetoedAsFatal(proposedAdvance, currentBalances)
            || (
              propSamples !== 'unknown'
              && isTrajectoryFatalToKnownSurvival(
                [propSamples],
                currentBalances,
                workingState,
                validatedCapabilityRequirements,
              )
            )
          ) {
            excluded.add(makeStepExclusionKey(proposedAdvance))
          }
        }
        const anchorIdsToExclude = new Set<string>([
          ...(activeAnchorId !== undefined ? [activeAnchorId] : []),
          ...allServiceableForBookmark.values(),
          ...bookmarkSeeds.anchorIds,
        ])
        for (const aId of anchorIdsToExclude) {
          for (const k of collectRetreatFirstStepKeysToAnchor(
            workingState,
            [currentNode, bookmark.frontierNodeId],
            aId,
            predicateCtx,
          )) {
            excluded.add(k)
          }
        }

        const updatedHistory = markCycleRecordInfeasible(
          workingState.cycleHistory,
          cycleSig,
          stepIndex,
          workingState.frontierProgressVersion,
          excluded,
        )

        const reportedRt: number | 'unknown' = sanitizeDecisionMargin(
          fullCapRt.kind === 'reachable_evaluated'
            ? fullCapRt.margin
            : (fullCapRt.kind === 'all_routes_fatal'
                ? fullCapRt.bestFatalMargin
                : (currentRt.kind === 'reachable_evaluated' ? currentRt.margin : 'unknown')),
        )

        const reportedRtLabel = typeof reportedRt === 'number' ? reportedRt.toFixed(3) : 'unknown'
        const effectiveVetoReason: RoundTripVetoReason = fullCapStructurallyInfeasible
          ? (fullCapRt.vetoReason ?? 'margin_below_threshold')
          : (currentRt.vetoReason ?? 'margin_below_threshold')

        const infeasibilityReason = exceededCycleLimit
          ? `Logistics cycle ${JSON.stringify(cycleSig)} repeated ${effectiveCycleCount} times without frontier progress; rerouting.`
          : (fullCapRt.kind === 'unreachable'
              ? (fullCapRt.stage === 'outbound_to_bookmark'
                  ? `Suspended bookmark node ${JSON.stringify(bookmark.frontierNodeId)} is unreachable in verified directed topology; breaking logistics loop.`
                  : 'Post-push frontier destination lacks a verified return path; closed round-trip cycle infeasible.')
              : (effectiveVetoReason === 'physical_joint_fatality'
                  ? `Full-capacity round-trip route violates physical joint survival safety bounds (context-local margin ${reportedRtLabel}); cycle flagged infeasible.`
                  : (effectiveVetoReason === 'unconfirmed_overflow'
                      ? 'Full-capacity round-trip route triggers unconfirmed high-risk multi-step survival overflow; excluding unsafe branch and flagging cycle infeasible.'
                      : (effectiveVetoReason === 'insufficient_evidence'
                          ? 'At full capacity while round-trip route lacks sufficient loss evidence to certify return safety; cycle flagged infeasible.'
                          : `Full-capacity round-trip margin (${reportedRtLabel}) remains below exitThresholdH (${workingState.thresholds.exitThresholdH}); cycle flagged infeasible.`))))

        return buildConservationResponse(workingState, {
          safetyMargin: currentRt.kind === 'reachable_evaluated' ? currentRt.margin : 'unknown',
          roundTripMargin: reportedRt,
          bottleneckChannelId: currentRt.kind !== 'unreachable' ? currentRt.bottleneckChannelId : undefined,
          crossedIrreversibleBoundary: fullCapRt.kind === 'unreachable' && fullCapRt.stage === 'retreat_from_frontier_push',
          logisticsCycleInfeasible: true,
          cycleSignature: cycleSig,
          cycleHistory: updatedHistory,
          excludedStepKeys: excluded,
          reason: infeasibilityReason,
        })
      }

      if (isAtFullCapacity && (anyRtTruncationBlocksPermanentInfeasible || anyRtUndecidedForwardBlocksPermanentInfeasible)) {
        const deferExclusions = new Set<string>(currentRt.excludedFirstStepKeys)
        if (explicitPushIllegal && params.nextFrontierPush)
          deferExclusions.add(makeStepExclusionKey(params.nextFrontierPush))
        if (liveProposalIllegal && liveFrontierProposal)
          deferExclusions.add(makeStepExclusionKey(liveFrontierProposal))
        const deferReason = anyRtUndecidedForwardBlocksPermanentInfeasible
          ? 'Forward continuation beyond frontier destination still has unmeasured or undecided exit evidence while at full capacity; conserving without declaring permanent structural infeasibility.'
          : 'Round-trip path search hit bounded visit/expansion truncation while at full capacity; conserving without declaring permanent structural infeasibility.'
        return buildConservationResponse(workingState, {
          safetyMargin: currentRt.kind === 'reachable_evaluated' ? currentRt.margin : 'unknown',
          roundTripMargin: currentRt.kind === 'reachable_evaluated' ? currentRt.margin : 'unknown',
          bottleneckChannelId: currentRt.kind !== 'unreachable' ? currentRt.bottleneckChannelId : undefined,
          crossedIrreversibleBoundary: false,
          cycleSignature: cycleSig,
          excludedStepKeys: deferExclusions,
          reason: deferReason,
        })
      }

      if (anchorAtCurrent) {
        const updatedBm: SuspendedFrontierBookmark = {
          ...structuredClone(bookmark),
          originAnchorIds: [...new Set([...(bookmark.originAnchorIds ?? []), anchorAtCurrent])],
          originAnchorNodeIds: [...new Set([...(bookmark.originAnchorNodeIds ?? []), currentNode])],
        }
        return {
          state: {
            ...workingState,
            mode: 'service_interaction',
            activeBookmark: updatedBm,
            targetAnchorId: anchorAtCurrent,
          },
          sccSummary,
          decision: {
            mode: 'service_interaction',
            previousMode,
            preemptActiveObjective: !workingState.shadowMode,
            shadowOnly: workingState.shadowMode,
            safetyMargin: sanitizeDecisionMargin(standingStage.margin),
            roundTripMargin: sanitizeDecisionMargin(
              currentRt.kind === 'reachable_evaluated' ? currentRt.margin : 'unknown',
            ),
            selectedAnchorId: anchorAtCurrent,
            conservationDirectives: [],
            bookmark: updatedBm,
            crossedIrreversibleBoundary: false,
            cycleSignature: cycleSig,
            reason: `At serviceable anchor ${JSON.stringify(anchorAtCurrent)}; continuing service recovery until full round-trip margin reaches H (${workingState.thresholds.exitThresholdH}).`,
          },
        }
      }

      const retreatToAnchor = evaluateBestReturnFrom(
        currentNode,
        [],
        currentBalances,
        returnCapableServiceableForBookmark,
      )
      if (
        retreatToAnchor.kind === 'reachable_evaluated'
        && retreatToAnchor.anchorId
      ) {
        const retreatAnchorObj = getOwnRecordValue(workingState.anchors, retreatToAnchor.anchorId)
        const retreatAnchorNode = retreatAnchorObj ? getAnchorNodeId(retreatAnchorObj) : undefined
        if (
          retreatAnchorNode !== undefined
          && (
            retreatAnchorNode === bookmark.frontierNodeId
            || hasVerifiedDirectedPath(workingState, retreatAnchorNode, bookmark.frontierNodeId, predicateCtx)
          )
        ) {
          const updatedCorridor = extractCorridorNodeIds(
            bookmark.frontierNodeId,
            retreatToAnchor.routeEdges,
            bookmark.corridorNodeIds,
          )
          const mergedOriginIds = [
            ...new Set([...(bookmark.originAnchorIds ?? []), retreatToAnchor.anchorId]),
          ]
          const mergedOriginNodes = [
            ...new Set([
              ...(bookmark.originAnchorNodeIds ?? []),
              retreatAnchorNode,
            ]),
          ]
          const updatedBm: SuspendedFrontierBookmark = {
            ...structuredClone(bookmark),
            ...(updatedCorridor.length > 0 ? { corridorNodeIds: updatedCorridor } : {}),
            ...(mergedOriginIds.length > 0 ? { originAnchorIds: mergedOriginIds } : {}),
            ...(mergedOriginNodes.length > 0 ? { originAnchorNodeIds: mergedOriginNodes } : {}),
          }
          return {
            state: {
              ...workingState,
              mode: 'return_to_service',
              activeBookmark: updatedBm,
              targetAnchorId: retreatToAnchor.anchorId,
            },
            sccSummary,
            decision: {
              mode: 'return_to_service',
              previousMode,
              preemptActiveObjective: !workingState.shadowMode,
              shadowOnly: workingState.shadowMode,
              safetyMargin: sanitizeDecisionMargin(retreatToAnchor.margin),
              roundTripMargin: sanitizeDecisionMargin(
                currentRt.kind === 'reachable_evaluated' ? currentRt.margin : 'unknown',
              ),
              ...(retreatToAnchor.bottleneckChannelId ? { bottleneckChannelId: retreatToAnchor.bottleneckChannelId } : {}),
              selectedAnchorId: retreatToAnchor.anchorId,
              plannedRoute: toRouteSteps(retreatToAnchor.routeEdges),
              conservationDirectives: [],
              bookmark: updatedBm,
              crossedIrreversibleBoundary: false,
              cycleSignature: cycleSig,
              reason: `Round-trip margin (${currentRt.kind === 'reachable_evaluated' ? currentRt.margin.toFixed(3) : 'unknown'}) has not yet reached exitThresholdH (${workingState.thresholds.exitThresholdH}); continuing survivable return_to_service toward ${JSON.stringify(retreatToAnchor.anchorId)}.`,
            },
          }
        }
      }

      const fatalRetreatExclusions = new Set<string>([
        ...currentRt.excludedFirstStepKeys,
        ...extractExplorationSafeReturnExclusions(retreatToAnchor),
        ...extractExplorationSafeReturnExclusions(standingReturn),
      ])
      if (explicitPushIllegal && params.nextFrontierPush)
        fatalRetreatExclusions.add(makeStepExclusionKey(params.nextFrontierPush))
      if (liveProposalIllegal && liveFrontierProposal)
        fatalRetreatExclusions.add(makeStepExclusionKey(liveFrontierProposal))
      return buildConservationResponse(workingState, {
        safetyMargin: currentRt.kind === 'reachable_evaluated' ? currentRt.margin : 'unknown',
        roundTripMargin: currentRt.kind === 'reachable_evaluated' ? currentRt.margin : 'unknown',
        crossedIrreversibleBoundary: false,
        cycleSignature: cycleSig,
        excludedStepKeys: fatalRetreatExclusions,
        reason: 'Active bookmark recovery lacks a survivable verified path to a serviceable anchor; conserving in place and seeking safe anchor.',
      })
    }
  }

  const anchorAtOriginId = serviceableAnchorsByNode.get(currentNode)
  const originHasServiceableAnchor = Boolean(anchorAtOriginId)
    || standingReturn.kind === 'reachable_evaluated'

  if (proposedAdvance && !isStructurallyValidTransitStep(proposedAdvance)) {
    const illegalKey = makeStepExclusionKey(proposedAdvance)
    if (standingStage.margin > workingState.thresholds.enterThresholdL || !originHasServiceableAnchor) {
      return buildConservationResponse(workingState, {
        safetyMargin: standingStage.margin,
        bottleneckChannelId: standingStage.bottleneckChannelId,
        crossedIrreversibleBoundary: false,
        excludedStepKeys: new Set([illegalKey]),
        reason: `Proposed advance (${JSON.stringify(proposedAdvance.fromNode)} -> ${JSON.stringify(proposedAdvance.toNode)}) is a self-loop or origin-mismatched illegal transit step; preempting and selecting valid exploration.`,
      })
    }
  }

  const defaultAdvance: ProposedAdvanceOption | undefined = (
    proposedAdvance && isStructurallyValidTransitStep(proposedAdvance)
      ? proposedAdvance
      : undefined
  ) ?? selectSemanticBestOutgoingOption(currentNode, serviceableAnchorsByNode, 'auto')

  const crossedDiagnostic = defaultAdvance && !defaultAdvance.unexploredDestination
    ? sccSummary.crossComponentEdges.find(
        e =>
          e.fromNode === defaultAdvance.fromNode
          && e.toNode === defaultAdvance.toNode
          && e.actionSignature === defaultAdvance.actionSignature,
      )
    : undefined

  const crossesDistinctScc = Boolean(
    defaultAdvance
    && !defaultAdvance.unexploredDestination
    && defaultAdvance.fromNode !== defaultAdvance.toNode
    && (
      getOwnRecordValue(sccSummary.componentByNode, defaultAdvance.fromNode) === undefined
      || getOwnRecordValue(sccSummary.componentByNode, defaultAdvance.toNode) === undefined
      || getOwnRecordValue(sccSummary.componentByNode, defaultAdvance.fromNode)
      !== getOwnRecordValue(sccSummary.componentByNode, defaultAdvance.toNode)
    ),
  )

  if (defaultAdvance) {
    const pushSamples = riskResolver.resolveOptionSamples(defaultAdvance)
    const pushStepDesc: VetoableStepDescriptor = {
      step: defaultAdvance,
      samples: pushSamples,
    }
    const pushOnlyCurrent = evaluateTrajectoryQuantileMargin(
      [pushSamples],
      currentBalances,
      workingState.channels,
      registeredCriticalChannels,
      validatedCapabilityRequirements,
      workingState.thresholds,
    )
    const pushOnlyFullCap = evaluateTrajectoryQuantileMargin(
      [pushSamples],
      fullCapacityBalances,
      workingState.channels,
      registeredCriticalChannels,
      validatedCapabilityRequirements,
      workingState.thresholds,
    )

    const defaultDest = classifyStepDestination(defaultAdvance)
    const rawRetAfterPush: ReturnPathOutcome = !defaultDest.known
      ? {
          kind: 'insufficient_evidence',
          reasonKind: 'missing_measurement',
          fatalFirstStepKeys: [],
          unconfirmedOverflowFirstStepKeys: [],
          excludedFirstStepKeys: [],
          allContinuationsFatalOrAmbiguous: false,
        }
      : evaluateBestReturnFrom(
          defaultDest.nodeId,
          [pushStepDesc],
          currentBalances,
          serviceableAnchorsByNode,
        )
    const retAfterPush: ReturnPathOutcome = !defaultDest.known
      ? rawRetAfterPush
      : refineReturnOutcomeWithSurvivalSafety(
          defaultDest.nodeId,
          [pushStepDesc],
          currentBalances,
          serviceableAnchorsByNode,
          rawRetAfterPush,
        )

    const pushStepKey = makeStepExclusionKey(defaultAdvance)
    const postPushArrivalState = buildStateAtArrivalBalances(
      workingState,
      computeConservativeArrivalBalances([pushStepDesc], currentBalances),
    )
    const {
      genuineCandidateAnchorNodes: advanceGenuineCandidateAnchors,
      knownUnserviceableAnchorNodes: advanceKnownUnserviceableAnchors,
    } = classifyAnchorDestinationNodes(postPushArrivalState, effectiveDeficitIds, predicateCtx)
    const isKnownUnserviceableAnchorAdvance = defaultDest.known
      && advanceKnownUnserviceableAnchors.has(defaultDest.nodeId)
      && !advanceGenuineCandidateAnchors.has(defaultDest.nodeId)

    const isOneWayUnserviceableAdvance = retAfterPush.kind === 'unreachable'
    const requiredUnserviceableTwoStepMargin = isOneWayUnserviceableAdvance
      ? workingState.thresholds.oneWayEntryThreshold
      : workingState.thresholds.enterThresholdL
    const unserviceableTransitVerdictCurrent: UnserviceableAnchorTransitVerdict = !isKnownUnserviceableAnchorAdvance || !defaultDest.known
      ? { kind: 'safe', bestMargin: 0 }
      : evaluateForwardTransitThroughUnserviceableAnchor(
          workingState,
          currentNode,
          defaultDest.nodeId,
          pushStepDesc,
          pushSamples,
          registeredCriticalChannels,
          validatedCapabilityRequirements,
          currentBalances,
          riskResolver,
          new Set(),
          standingStage.status,
          requiredUnserviceableTwoStepMargin,
          predicateCtx,
          isOneWayUnserviceableAdvance,
        )
    const unserviceableTransitVerdictExplore: UnserviceableAnchorTransitVerdict = !isKnownUnserviceableAnchorAdvance || !defaultDest.known
      ? { kind: 'safe', bestMargin: 0 }
      : evaluateForwardTransitThroughUnserviceableAnchor(
          workingState,
          currentNode,
          defaultDest.nodeId,
          pushStepDesc,
          pushSamples,
          registeredCriticalChannels,
          validatedCapabilityRequirements,
          currentBalances,
          riskResolver,
          new Set(),
          standingStage.status,
          workingState.thresholds.emergencyThreshold,
          predicateCtx,
          false,
        )
    const unserviceableTransitVerdictFullCap: UnserviceableAnchorTransitVerdict = !isKnownUnserviceableAnchorAdvance || !defaultDest.known
      ? { kind: 'safe', bestMargin: 0 }
      : evaluateForwardTransitThroughUnserviceableAnchor(
          workingState,
          currentNode,
          defaultDest.nodeId,
          pushStepDesc,
          pushSamples,
          registeredCriticalChannels,
          validatedCapabilityRequirements,
          fullCapacityBalances,
          riskResolver,
          new Set(),
          'evaluated',
          Math.max(workingState.thresholds.exitThresholdH, requiredUnserviceableTwoStepMargin),
          predicateCtx,
          true,
        )
    const unserviceableTransitSafeCurrent = unserviceableTransitVerdictCurrent.kind === 'safe'
    const unserviceableTransitSurvivableExplore = unserviceableTransitVerdictExplore.kind === 'safe'
    const unserviceableTransitSafeFullCap = unserviceableTransitVerdictFullCap.kind === 'safe'
    const pushPreservedAsSafeOriginBypass = defaultDest.known
      && !isKnownUnserviceableAnchorAdvance
      && hasProvenSafeReturnToCurrentNode(pushStepDesc, defaultDest.nodeId)

    // Pre-`insufficient_evidence` structural outbound reachability check (`P1-09`):
    // Identify any reachable serviceable anchor at `anchorNode !== currentNode` that lacks a verified
    // directed return path `anchorNode -> currentNode`. Even when push loss is unmeasured (`insufficient_evidence`),
    // a one-way push whose resupply anchor cannot return to `currentNode` MUST trip `logisticsCycleInfeasible`
    // immediately and exclude all dead-end retreat routes `F -> K` while preserving `safetyMargin: 'unknown'`!
    const nonReturningAnchorIds: string[] = []
    const nonReturningRetreatStepKeys = new Set<string>()
    for (const [aNode, aId] of serviceableAnchorsByNode.entries()) {
      if (aNode === currentNode)
        continue
      if (!hasVerifiedDirectedPath(workingState, aNode, currentNode, predicateCtx)) {
        nonReturningAnchorIds.push(aId)
        for (const k of collectRetreatFirstStepKeysToAnchor(workingState, [currentNode], aId, predicateCtx))
          nonReturningRetreatStepKeys.add(k)
      }
    }

    if (retAfterPush.kind === 'unreachable' && originHasServiceableAnchor) {
      const candidateAnchorId = anchorAtOriginId
        ?? (standingReturn.kind === 'reachable_evaluated' ? standingReturn.anchorId : undefined)
      const candidateAnchorObj = candidateAnchorId
        ? getOwnRecordValue(workingState.anchors, candidateAnchorId)
        : undefined
      const anchorNodeId = candidateAnchorObj
        ? getAnchorNodeId(candidateAnchorObj)
        : undefined
      const missingOutboundFromAnchorToOrigin = anchorNodeId !== undefined
        && anchorNodeId !== currentNode
        && !hasVerifiedDirectedPath(workingState, anchorNodeId, currentNode, predicateCtx)

      if (missingOutboundFromAnchorToOrigin && candidateAnchorId) {
        const infeasibilityReason = `Service anchor ${JSON.stringify(candidateAnchorId)} lacks a verified outbound return path back to ${JSON.stringify(currentNode)} before irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}); blocking futile resupply trip and rerouting.`
        const rawBm = buildOrKeepBookmark(
          workingState,
          currentNode,
          stepIndex,
          infeasibilityReason,
          effectiveDeficitIds,
          params.frontierContext,
          undefined,
          standingReturn.kind === 'reachable_evaluated' ? standingReturn.routeEdges : undefined,
          [candidateAnchorId],
          anchorNodeId ? [anchorNodeId] : undefined,
        )
        const sig = makeCycleSignature(
          rawBm,
          candidateAnchorId,
          effectiveDeficitIds,
          workingState,
        )
        const excluded = new Set<string>([
          pushStepKey,
          ...nonReturningRetreatStepKeys,
          ...collectRetreatFirstStepKeysToAnchor(
            workingState,
            [currentNode],
            candidateAnchorId,
            predicateCtx,
          ),
        ])
        const updatedHistory = markCycleRecordInfeasible(
          workingState.cycleHistory,
          sig,
          stepIndex,
          workingState.frontierProgressVersion,
          excluded,
        )

        return buildConservationResponse(workingState, {
          safetyMargin: pushOnlyCurrent.kind === 'evaluated' ? pushOnlyCurrent.quantileMargin : 'unknown',
          bottleneckChannelId: pushOnlyCurrent.bottleneckChannelId ?? standingStage.bottleneckChannelId,
          crossedIrreversibleBoundary: true,
          logisticsCycleInfeasible: true,
          cycleSignature: sig,
          cycleHistory: updatedHistory,
          excludedStepKeys: excluded,
          reason: infeasibilityReason,
        })
      }
    }

    if (
      pushOnlyCurrent.kind === 'insufficient_evidence'
      || retAfterPush.kind === 'insufficient_evidence'
      || (
        isKnownUnserviceableAnchorAdvance
        && (
          unserviceableTransitVerdictCurrent.kind === 'insufficient_evidence'
          || unserviceableTransitVerdictCurrent.kind === 'unconfirmed_overflow'
        )
      )
    ) {
      const excluded = new Set<string>([
        ...nonReturningRetreatStepKeys,
        ...extractExplorationSafeReturnExclusions(standingReturn),
      ])
      const pushHasUnmeasuredOnly = pushSamples === 'unknown'
        || (pushSamples.outcomes.length === 0 && pushSamples.rawSources.length === 0)
      const directPushFatalOrOverflow = riskResolver.isStepVetoedAsFatal(defaultAdvance, currentBalances)
        || evaluateMultiHopPhysicalSequenceSafety([pushStepDesc], currentBalances) !== 'safe'
        || (!pushHasUnmeasuredOnly && pushOnlyCurrent.kind === 'insufficient_evidence')
        || (isKnownUnserviceableAnchorAdvance && unserviceableTransitVerdictCurrent.kind === 'unconfirmed_overflow')
        || (
          pushSamples !== 'unknown'
          && classifyTrajectorySurvivalFatality([pushSamples], currentBalances, workingState, validatedCapabilityRequirements) !== 'proven_safe'
        )
      const pushOrReturnVetoedOrOverflow = directPushFatalOrOverflow
        || (retAfterPush.allContinuationsFatalOrAmbiguous && !pushPreservedAsSafeOriginBypass)
      if (pushOrReturnVetoedOrOverflow)
        excluded.add(pushStepKey)

      const isOverflowAmbiguity = (retAfterPush.kind === 'insufficient_evidence' && retAfterPush.reasonKind === 'ambiguous_overflow')
        || (!pushHasUnmeasuredOnly && pushOnlyCurrent.kind === 'insufficient_evidence')
        || (isKnownUnserviceableAnchorAdvance && unserviceableTransitVerdictCurrent.kind === 'unconfirmed_overflow')
      const insufficientReason = isOverflowAmbiguity
        ? `Proposed advance (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) triggers unconfirmed high-risk multi-step survival overflow; excluding unsafe branch and conserving.`
        : `Proposed advance (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) lacks sufficient loss evidence to certify return safety; conserving while gathering evidence.`

      return buildConservationResponse(workingState, {
        safetyMargin: 'unknown',
        bottleneckChannelId: retAfterPush.kind === 'insufficient_evidence'
          ? (retAfterPush.bottleneckChannelId ?? pushOnlyCurrent.bottleneckChannelId ?? standingStage.bottleneckChannelId)
          : (pushOnlyCurrent.bottleneckChannelId ?? standingStage.bottleneckChannelId),
        crossedIrreversibleBoundary: crossesDistinctScc,
        excludedStepKeys: excluded,
        reason: insufficientReason,
      })
    }

    if (retAfterPush.kind === 'unreachable') {
      // `NEW P0-01` & `NEW P1-01`: Hoist actual 2-step irreversible forward topology verification
      // (`[...(outbound), A -> S, S -> W]`) ABOVE `originHasServiceableAnchor` so standing on a
      // repeatable anchor at full capacity (`X = 100/100`) NEVER approves an irreversible push
      // `A -> S (-10)` whose sole forward continuation `S -> W (-95)` is lethal (`100 - 10 - 95 = -5`),
      // while preserving undecided (`insufficient_evidence`) status whenever an unmeasured non-vetoed
      // forward exit `S -> V` exists beyond `S`!
      // `P0-03`: When `!originHasServiceableAnchor` (unanchored world), retain verified/measured
      // reverse escape edges targeting `currentNode` (`S -> A`) so physical escape survival is
      // adjudicated over real exits (`60 - 10 - 55 = -5`) rather than falling back to `10 + 10`!
      const includeOriginEscapeExits = !originHasServiceableAnchor
      const verifiedActualForwardExitsFromDest: RouteEdgeEvidence[] = []
      const unexploredOrPendingForwardExitsFromDest: RouteEdgeEvidence[] = []
      let sawRecordedForwardTopologyBeyondDest = false
      if (defaultDest.known) {
        for (const rawOut of getOrderedRouteEdges(workingState.routeEdges)) {
          if (
            rawOut.fromNode !== defaultDest.nodeId
            || (!includeOriginEscapeExits && rawOut.toNode === currentNode)
            || rawOut.toNode === defaultDest.nodeId
          ) {
            continue
          }
          sawRecordedForwardTopologyBeyondDest = true
          const normOut = normalizeRouteEdgeEvidence(rawOut, workingState.channels)
          const outStatus = classifyEdgeVerification(normOut, predicateCtx)
          if (outStatus === 'verified_traversable') {
            verifiedActualForwardExitsFromDest.push(normOut)
          }
          else if (
            (outStatus === 'unverified_arrival' && normOut.traversalCount === 0)
            || outStatus === 'pending_preconditions'
          ) {
            unexploredOrPendingForwardExitsFromDest.push(normOut)
          }
        }
      }

      type IrreversibleActualForwardVerdict
        = | { kind: 'no_known_forward_topology' }
          | { kind: 'safe', bestEval: TrajectoryQuantileOutcome, bestEnvEval: TrajectoryQuantileOutcome }
          | { kind: 'insufficient_evidence' }
          | { kind: 'unconfirmed_overflow' }
          | { kind: 'margin_below_threshold', bestEval?: TrajectoryQuantileOutcome, bestEnvEval?: TrajectoryQuantileOutcome }
          | { kind: 'physical_joint_fatality', bestEval?: TrajectoryQuantileOutcome, bestEnvEval?: TrajectoryQuantileOutcome }

      const evaluateIrreversibleActualForwardHorizon = (
        balancesForCheck: ReadonlyMap<string, number>,
        prefixStepDescs: ReadonlyArray<VetoableStepDescriptor>,
      ): IrreversibleActualForwardVerdict => {
        if (isKnownUnserviceableAnchorAdvance || !defaultDest.known || !sawRecordedForwardTopologyBeyondDest)
          return { kind: 'no_known_forward_topology' }

        const seqThroughPush: VetoableStepDescriptor[] = [...prefixStepDescs, pushStepDesc]
        let postPushBalances: ReadonlyMap<string, number> = new Map(balancesForCheck)
        for (const d of seqThroughPush)
          postPushBalances = advanceRunningBalancesConservativelyForState(workingState, riskResolver, d, postPushBalances)

        const prefixSamples = prefixStepDescs.map(d => d.samples)
        const prefixEnvSamples = prefixStepDescs.map(resolvePhysicalEnvelopeStepRisk)
        const pushEnvSamplesForCheck = resolvePhysicalEnvelopeStepRisk(pushStepDesc)

        let sawSafeForward = false
        let sawUndecidedForward = false
        let sawOverflowForward = false
        let sawSubThresholdForward = false
        let bestMargin = Number.NEGATIVE_INFINITY
        let bestEval: TrajectoryQuantileOutcome | undefined
        let bestEnvEval: TrajectoryQuantileOutcome | undefined

        for (const pendingEdge of unexploredOrPendingForwardExitsFromDest) {
          const pendSamples = riskResolver.resolveEdgeSamples(pendingEdge)
          const pendStepDesc: VetoableStepDescriptor = { step: pendingEdge, samples: pendSamples }
          const pendPhys = evaluateMultiHopPhysicalSequenceSafety([...seqThroughPush, pendStepDesc], balancesForCheck)
          if (
            pendPhys === 'proven_fatal'
            || riskResolver.isStepVetoedAsFatal(pendingEdge, balancesForCheck)
            || riskResolver.isStepVetoedAsFatal(pendingEdge, postPushBalances)
          ) {
            continue
          }
          if (pendPhys === 'unconfirmed_overflow') {
            sawOverflowForward = true
            continue
          }
          sawUndecidedForward = true
        }

        for (const outEdge of verifiedActualForwardExitsFromDest) {
          const outSamples = riskResolver.resolveEdgeSamples(outEdge)
          const outStepDesc: VetoableStepDescriptor = { step: outEdge, samples: outSamples }
          const seqPhys = evaluateMultiHopPhysicalSequenceSafety([...seqThroughPush, outStepDesc], balancesForCheck)
          const outEnvSamples = resolvePhysicalEnvelopeStepRisk(outStepDesc)
          const seqEval = evaluateTrajectoryQuantileMargin(
            [...prefixSamples, pushSamples, outSamples],
            balancesForCheck,
            workingState.channels,
            registeredCriticalChannels,
            validatedCapabilityRequirements,
            workingState.thresholds,
          )
          const seqEnvEval = evaluateTrajectoryQuantileMargin(
            [...prefixEnvSamples, pushEnvSamplesForCheck, outEnvSamples],
            balancesForCheck,
            workingState.channels,
            registeredCriticalChannels,
            validatedCapabilityRequirements,
            workingState.thresholds,
          )
          const effMargin = seqEval.kind === 'evaluated' && seqEnvEval.kind === 'evaluated'
            ? Math.min(seqEval.quantileMargin, seqEnvEval.quantileMargin)
            : (seqEval.kind === 'evaluated' ? seqEval.quantileMargin : Number.NEGATIVE_INFINITY)
          if (effMargin > bestMargin || !bestEval) {
            bestMargin = effMargin
            bestEval = seqEval
            bestEnvEval = seqEnvEval
          }

          if (
            seqPhys === 'proven_fatal'
            || riskResolver.isStepVetoedAsFatal(outEdge, balancesForCheck)
            || riskResolver.isStepVetoedAsFatal(outEdge, postPushBalances)
          ) {
            continue
          }
          if (seqPhys === 'unconfirmed_overflow') {
            sawOverflowForward = true
            continue
          }
          if (outSamples === 'unknown') {
            sawUndecidedForward = true
            continue
          }

          const knownSeqSamples = [...prefixSamples, pushSamples, outSamples]
          if (!knownSeqSamples.every((s): s is ResolvedStepRisk => s !== 'unknown')) {
            sawUndecidedForward = true
            continue
          }
          const survVerdict = classifyTrajectorySurvivalFatality(
            knownSeqSamples,
            balancesForCheck,
            workingState,
            validatedCapabilityRequirements,
          )
          if (survVerdict === 'proven_fatal')
            continue
          if (survVerdict === 'ambiguous_overflow') {
            sawOverflowForward = true
            continue
          }
          if (seqEval.kind !== 'evaluated' || seqEnvEval.kind !== 'evaluated') {
            sawOverflowForward = true
            continue
          }
          if (seqEval.minSurvivalBalanceAfter <= 0 || seqEnvEval.minSurvivalBalanceAfter <= 0)
            continue
          if (
            seqEval.quantileMargin <= workingState.thresholds.enterThresholdL
            || seqEnvEval.quantileMargin <= workingState.thresholds.enterThresholdL
          ) {
            sawSubThresholdForward = true
            continue
          }
          sawSafeForward = true
        }

        if (sawSafeForward && bestEval && bestEnvEval)
          return { kind: 'safe', bestEval, bestEnvEval }
        if (sawUndecidedForward)
          return { kind: 'insufficient_evidence' }
        if (sawOverflowForward)
          return { kind: 'unconfirmed_overflow' }
        if (sawSubThresholdForward)
          return { kind: 'margin_below_threshold', bestEval, bestEnvEval }
        return { kind: 'physical_joint_fatality', bestEval, bestEnvEval }
      }

      const currentForwardHorizon = evaluateIrreversibleActualForwardHorizon(currentBalances, [])
      const fullCapStandaloneForwardHorizon = evaluateIrreversibleActualForwardHorizon(fullCapacityBalances, [])

      if (currentForwardHorizon.kind === 'insufficient_evidence') {
        const undecidedExcl = new Set<string>([
          ...nonReturningRetreatStepKeys,
          ...extractExplorationSafeReturnExclusions(standingReturn),
        ])
        return buildConservationResponse(workingState, {
          safetyMargin: 'unknown',
          bottleneckChannelId: pushOnlyCurrent.bottleneckChannelId ?? standingStage.bottleneckChannelId,
          crossedIrreversibleBoundary: true,
          excludedStepKeys: undecidedExcl,
          reason: `Irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) leads to unmeasured forward continuation topology; conserving while gathering forward exit evidence.`,
        })
      }

      const pushKillsKnownSurvival = riskResolver.isStepVetoedAsFatal(defaultAdvance, currentBalances)
        || (
          pushSamples !== 'unknown'
          && isTrajectoryFatalToKnownSurvival([pushSamples], currentBalances, workingState, validatedCapabilityRequirements)
        )
      const currentPushSafe = pushOnlyCurrent.kind === 'evaluated'
        && !pushKillsKnownSurvival
        && unserviceableTransitSafeCurrent
        && (currentForwardHorizon.kind === 'no_known_forward_topology' || currentForwardHorizon.kind === 'safe')
        && pushOnlyCurrent.minSurvivalBalanceAfter > 0
        && pushOnlyCurrent.quantileMargin >= workingState.thresholds.oneWayEntryThreshold

      if (originHasServiceableAnchor) {
        const candidateAnchorId = anchorAtOriginId
          ?? (standingReturn.kind === 'reachable_evaluated' ? standingReturn.anchorId : undefined)
        const candidateAnchorObj = candidateAnchorId
          ? getOwnRecordValue(workingState.anchors, candidateAnchorId)
          : undefined
        const anchorNodeId = candidateAnchorObj
          ? getAnchorNodeId(candidateAnchorObj)
          : undefined

        const outboundSearchToOrigin = anchorNodeId
          ? findCandidateDirectedPathsWithMeta(
              workingState,
              anchorNodeId,
              new Map([[currentNode, currentNode]]),
              registeredCriticalChannels,
              riskResolver,
              predicateCtx,
            )
          : { paths: [], truncatedFirstStepKeys: [], anyTruncated: false }
        const outboundPathsFromAnchorToOrigin = outboundSearchToOrigin.paths
        const missingOutboundFromAnchorToOrigin = anchorNodeId !== undefined
          && anchorNodeId !== currentNode
          && (
            !hasVerifiedDirectedPath(workingState, anchorNodeId, currentNode, predicateCtx)
            || (outboundPathsFromAnchorToOrigin.length === 0 && !outboundSearchToOrigin.anyTruncated)
          )

        let healingMakesCrossingViable = false
        let bestNetPrepGain = 0
        let sawFullCapEvaluatedBelowOneWayThreshold = false
        let sawFullCapOverflowOrInsufficient = outboundSearchToOrigin.anyTruncated
        let sawFullCapPhysicalVeto = false
        let sawFullCapNoForwardExit = false
        let sawOutForwardInsufficient = false

        const pushStepAloneViableAtFullCap = (!isKnownUnserviceableAnchorAdvance || unserviceableTransitSafeFullCap)
          && (fullCapStandaloneForwardHorizon.kind === 'no_known_forward_topology' || fullCapStandaloneForwardHorizon.kind === 'safe')
          && evaluateMultiHopPhysicalSequenceSafety([pushStepDesc], fullCapacityBalances) === 'safe'
          && pushOnlyFullCap.kind === 'evaluated'
          && pushOnlyFullCap.minSurvivalBalanceAfter > 0
          && pushOnlyFullCap.quantileMargin >= workingState.thresholds.oneWayEntryThreshold

        if (!missingOutboundFromAnchorToOrigin) {
          if (isKnownUnserviceableAnchorAdvance && !unserviceableTransitSafeFullCap) {
            if (unserviceableTransitVerdictFullCap.kind === 'margin_below_threshold') {
              sawFullCapEvaluatedBelowOneWayThreshold = true
            }
            else if (unserviceableTransitVerdictFullCap.kind === 'no_forward_exit') {
              sawFullCapNoForwardExit = true
            }
            else if (
              unserviceableTransitVerdictFullCap.kind === 'insufficient_evidence'
              || unserviceableTransitVerdictFullCap.kind === 'unconfirmed_overflow'
            ) {
              sawFullCapOverflowOrInsufficient = true
            }
            else {
              sawFullCapPhysicalVeto = true
            }
          }
          else if (
            fullCapStandaloneForwardHorizon.kind !== 'no_known_forward_topology'
            && fullCapStandaloneForwardHorizon.kind !== 'safe'
          ) {
            if (fullCapStandaloneForwardHorizon.kind === 'margin_below_threshold') {
              sawFullCapEvaluatedBelowOneWayThreshold = true
            }
            else if (
              fullCapStandaloneForwardHorizon.kind === 'insufficient_evidence'
              || fullCapStandaloneForwardHorizon.kind === 'unconfirmed_overflow'
            ) {
              sawFullCapOverflowOrInsufficient = true
            }
            else {
              sawFullCapPhysicalVeto = true
            }
          }
          else if (anchorNodeId === currentNode) {
            const fullCapPushPhys = evaluateMultiHopPhysicalSequenceSafety([pushStepDesc], fullCapacityBalances)
            if (fullCapPushPhys === 'proven_fatal') {
              sawFullCapPhysicalVeto = true
            }
            else if (fullCapPushPhys === 'unconfirmed_overflow' || pushOnlyFullCap.kind !== 'evaluated') {
              sawFullCapOverflowOrInsufficient = true
            }
            else if (pushOnlyFullCap.minSurvivalBalanceAfter <= 0) {
              sawFullCapPhysicalVeto = true
            }
            else if (pushOnlyFullCap.quantileMargin < workingState.thresholds.oneWayEntryThreshold) {
              sawFullCapEvaluatedBelowOneWayThreshold = true
            }
            else {
              healingMakesCrossingViable = true
              const fullOriginStage = evaluateStageCapabilities(
                fullCapacityBalances,
                workingState.channels,
                registeredCriticalChannels,
                validatedCapabilityRequirements,
                workingState.thresholds,
              )
              if (fullOriginStage.status === 'evaluated')
                bestNetPrepGain = fullOriginStage.margin - standingStage.margin
            }
          }
          else {
            for (const outPath of outboundPathsFromAnchorToOrigin) {
              if (outPath.tailTruncated)
                sawFullCapOverflowOrInsufficient = true
              const outStepDescs: VetoableStepDescriptor[] = outPath.edges.map(e => ({
                step: e,
                samples: riskResolver.resolveEdgeSamples(e),
              }))
              const outAndPushSeq: VetoableStepDescriptor[] = [...outStepDescs, pushStepDesc]
              const outPushPhys = evaluateMultiHopPhysicalSequenceSafety(outAndPushSeq, fullCapacityBalances)
              if (outPushPhys === 'proven_fatal') {
                sawFullCapPhysicalVeto = true
                continue
              }
              if (outPushPhys === 'unconfirmed_overflow') {
                sawFullCapOverflowOrInsufficient = true
                continue
              }
              const outSamples = outStepDescs.map(d => d.samples)
              const fullCapAtOriginAndPush = evaluateTrajectoryQuantileMargin(
                [...outSamples, pushSamples],
                fullCapacityBalances,
                workingState.channels,
                registeredCriticalChannels,
                validatedCapabilityRequirements,
                workingState.thresholds,
              )
              if (fullCapAtOriginAndPush.kind !== 'evaluated') {
                sawFullCapOverflowOrInsufficient = true
                continue
              }
              if (fullCapAtOriginAndPush.minSurvivalBalanceAfter <= 0) {
                sawFullCapPhysicalVeto = true
                continue
              }
              if (fullCapAtOriginAndPush.quantileMargin < workingState.thresholds.oneWayEntryThreshold) {
                sawFullCapEvaluatedBelowOneWayThreshold = true
                continue
              }
              // `P1-NEW-02`: Do NOT skip known non-serviceable anchors (`S`) during remote-resupply
              // preparation (`K -> F -> S -> W`); evaluate the full `[...outStepDescs, pushStepDesc, exit]`
              // sequence jointly so `K -> F (-30) -> S (-10) -> W (-60)` = `0` (margin `-0.10`) is caught
              // and `healingMakesCrossingViable` stays `false`!
              if (isKnownUnserviceableAnchorAdvance && defaultDest.known) {
                const outUnserviceableTransit = evaluateForwardTransitThroughUnserviceableAnchor(
                  workingState,
                  currentNode,
                  defaultDest.nodeId,
                  pushStepDesc,
                  pushSamples,
                  registeredCriticalChannels,
                  validatedCapabilityRequirements,
                  fullCapacityBalances,
                  riskResolver,
                  new Set(),
                  'evaluated',
                  Math.max(workingState.thresholds.exitThresholdH, requiredUnserviceableTwoStepMargin),
                  predicateCtx,
                  true,
                  outStepDescs,
                )
                if (outUnserviceableTransit.kind === 'physical_joint_fatality') {
                  sawFullCapPhysicalVeto = true
                  continue
                }
                if (outUnserviceableTransit.kind === 'margin_below_threshold') {
                  sawFullCapEvaluatedBelowOneWayThreshold = true
                  continue
                }
                if (outUnserviceableTransit.kind === 'no_forward_exit') {
                  sawFullCapNoForwardExit = true
                  continue
                }
                if (outUnserviceableTransit.kind === 'insufficient_evidence') {
                  sawFullCapOverflowOrInsufficient = true
                  sawOutForwardInsufficient = true
                  continue
                }
                if (outUnserviceableTransit.kind === 'unconfirmed_overflow') {
                  sawFullCapOverflowOrInsufficient = true
                  continue
                }
              }
              const outForwardHorizon = evaluateIrreversibleActualForwardHorizon(fullCapacityBalances, outStepDescs)
              if (outForwardHorizon.kind === 'physical_joint_fatality') {
                sawFullCapPhysicalVeto = true
                continue
              }
              if (outForwardHorizon.kind === 'margin_below_threshold') {
                sawFullCapEvaluatedBelowOneWayThreshold = true
                continue
              }
              if (outForwardHorizon.kind === 'insufficient_evidence') {
                sawFullCapOverflowOrInsufficient = true
                sawOutForwardInsufficient = true
                continue
              }
              if (outForwardHorizon.kind === 'unconfirmed_overflow') {
                sawFullCapOverflowOrInsufficient = true
                continue
              }
              healingMakesCrossingViable = true
              const fullCapAtOriginOnly = evaluateTrajectoryQuantileMargin(
                outSamples,
                fullCapacityBalances,
                workingState.channels,
                registeredCriticalChannels,
                validatedCapabilityRequirements,
                workingState.thresholds,
              )
              if (fullCapAtOriginOnly.kind === 'evaluated')
                bestNetPrepGain = Math.max(bestNetPrepGain, fullCapAtOriginOnly.quantileMargin - standingStage.margin)
            }
          }
        }

        // `P1-07-B`: When outbound search from `anchorNodeId` to `currentNode` was truncated (`anyTruncated === true`)
        // while `pushStepAloneViableAtFullCap` holds, an unsearched branch (e.g., 5th intermediate corridor `S -> I5 -> M -> F`)
        // may still satisfy full-capacity crossing! NEVER promote truncated candidate failure into global structural infeasibility!
        const outboundTruncatedMayRecoverWithTopUp = !currentPushSafe
          && !healingMakesCrossingViable
          && !missingOutboundFromAnchorToOrigin
          && outboundSearchToOrigin.anyTruncated
          && pushStepAloneViableAtFullCap

        const shouldTopUpBeforeOneWay = (!currentPushSafe && healingMakesCrossingViable)
          || (outboundTruncatedMayRecoverWithTopUp && deficits.subCapacityDeficitIds.length > 0)
          || (
            currentPushSafe
            && deficits.subCapacityDeficitIds.length > 0
            && bestNetPrepGain >= workingState.thresholds.exitThresholdH
            && healingMakesCrossingViable
          )

        if (!currentPushSafe && !healingMakesCrossingViable && !shouldTopUpBeforeOneWay) {
          if (
            outboundTruncatedMayRecoverWithTopUp
            || sawOutForwardInsufficient
            || (isKnownUnserviceableAnchorAdvance && unserviceableTransitVerdictFullCap.kind === 'insufficient_evidence')
            || fullCapStandaloneForwardHorizon.kind === 'insufficient_evidence'
          ) {
            const unconfirmedExcl = new Set<string>([
              pushStepKey,
              ...extractExplorationSafeReturnExclusions(standingReturn),
            ])
            return buildConservationResponse(workingState, {
              safetyMargin: outboundTruncatedMayRecoverWithTopUp ? 'unknown' : pushOnlyCurrent.quantileMargin,
              bottleneckChannelId: pushOnlyCurrent.bottleneckChannelId ?? standingStage.bottleneckChannelId,
              crossedIrreversibleBoundary: true,
              excludedStepKeys: unconfirmedExcl,
              reason: outboundTruncatedMayRecoverWithTopUp
                ? `Full-capacity outbound search from ${JSON.stringify(candidateAnchorId)} before irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) hit search-expansion truncation; conserving without flagging permanent structural infeasibility.`
                : `Non-serviceable anchor pass-through (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) lacks measured exit loss evidence; conserving while gathering evidence.`,
            })
          }

          const infeasibilityReason = missingOutboundFromAnchorToOrigin && candidateAnchorId
            ? `Service anchor ${JSON.stringify(candidateAnchorId)} lacks a verified outbound return path back to ${JSON.stringify(currentNode)} before irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}); blocking futile resupply trip and rerouting.`
            : (isKnownUnserviceableAnchorAdvance && !unserviceableTransitSafeFullCap
                ? (sawFullCapNoForwardExit
                    ? `Non-serviceable anchor pass-through (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) lacks any verified forward exit beyond ${JSON.stringify(defaultAdvance.toNode)}; blocking dead-end transit and rerouting.`
                    : (sawFullCapEvaluatedBelowOneWayThreshold
                        ? `Non-serviceable anchor pass-through (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) fails oneWayEntryThreshold (${workingState.thresholds.oneWayEntryThreshold}) even at full capacity; blocking sub-threshold transit and rerouting.`
                        : (sawFullCapOverflowOrInsufficient && !sawFullCapPhysicalVeto
                            ? `Non-serviceable anchor pass-through (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) triggers unconfirmed multi-step survival overflow even at full capacity; blocking unverified transit and rerouting.`
                            : `Non-serviceable anchor pass-through (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) violates physical joint survival safety even at full capacity; blocking fatal transit and rerouting.`)))
                : (sawFullCapEvaluatedBelowOneWayThreshold
                    ? (anchorNodeId !== currentNode && candidateAnchorId
                        ? `Full-capacity resupply outbound route from ${JSON.stringify(candidateAnchorId)} plus irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) fails oneWayEntryThreshold (${workingState.thresholds.oneWayEntryThreshold}); blocking futile resupply trip and rerouting.`
                        : `Irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) fails oneWayEntryThreshold (${workingState.thresholds.oneWayEntryThreshold}) even at full capacity; blocking fatal crossing and rerouting.`)
                    : (sawFullCapOverflowOrInsufficient && !sawFullCapPhysicalVeto
                        ? `Irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) lacks confirmed multi-step survival proof even at full capacity; blocking unverified crossing and rerouting.`
                        : `Irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) violates physical joint survival safety even at full capacity; blocking fatal crossing and rerouting.`)))
          const rawBm = buildOrKeepBookmark(
            workingState,
            currentNode,
            stepIndex,
            infeasibilityReason,
            effectiveDeficitIds,
            params.frontierContext,
            undefined,
            standingReturn.kind === 'reachable_evaluated' ? standingReturn.routeEdges : undefined,
            candidateAnchorId ? [candidateAnchorId] : undefined,
            anchorNodeId ? [anchorNodeId] : undefined,
          )
          const sig = makeCycleSignature(
            rawBm,
            candidateAnchorId,
            effectiveDeficitIds,
            workingState,
          )
          const excluded = new Set<string>([
            pushStepKey,
            ...collectRetreatFirstStepKeysToAnchor(
              workingState,
              [currentNode],
              candidateAnchorId,
              predicateCtx,
            ),
          ])
          const updatedHistory = markCycleRecordInfeasible(
            workingState.cycleHistory,
            sig,
            stepIndex,
            workingState.frontierProgressVersion,
            excluded,
          )

          return buildConservationResponse(workingState, {
            safetyMargin: pushOnlyCurrent.quantileMargin,
            bottleneckChannelId: pushOnlyCurrent.bottleneckChannelId ?? standingStage.bottleneckChannelId,
            crossedIrreversibleBoundary: true,
            logisticsCycleInfeasible: true,
            cycleSignature: sig,
            cycleHistory: updatedHistory,
            excludedStepKeys: excluded,
            reason: infeasibilityReason,
          })
        }

        if (shouldTopUpBeforeOneWay && candidateAnchorId) {
          if (anchorAtOriginId) {
            const reason = `Standing on serviceable anchor ${JSON.stringify(anchorAtOriginId)} with resource deficit before irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}); entering service_interaction first.`
            const rawBm = buildOrKeepBookmark(
              workingState,
              currentNode,
              stepIndex,
              reason,
              deficits.subCapacityDeficitIds,
              params.frontierContext,
              undefined,
              undefined,
              [anchorAtOriginId],
              [currentNode],
            )
            const sig = makeCycleSignature(rawBm, anchorAtOriginId, deficits.subCapacityDeficitIds, workingState)
            const cycleRec = recordDistinctLogisticsCycleTransition(
              workingState,
              rawBm,
              sig,
              stepIndex,
              [pushStepKey],
            )
            if (cycleRec.repeatCount >= workingState.thresholds.maxCycleRepeatsBeforeInfeasible) {
              const fatalKey = new Set([pushStepKey])
              return buildConservationResponse(workingState, {
                safetyMargin: pushOnlyCurrent.quantileMargin,
                bottleneckChannelId: pushOnlyCurrent.bottleneckChannelId,
                crossedIrreversibleBoundary: true,
                logisticsCycleInfeasible: true,
                cycleSignature: sig,
                cycleHistory: cycleRec.nextHistory,
                excludedStepKeys: fatalKey,
                reason: `Repeated resupply cycle ${JSON.stringify(sig)} before irreversible boundary without frontier progress; rerouting.`,
              })
            }

            return {
              state: {
                ...workingState,
                mode: 'service_interaction',
                activeBookmark: cycleRec.nextBookmark,
                targetAnchorId: anchorAtOriginId,
                cycleHistory: cycleRec.nextHistory,
              },
              sccSummary,
              decision: {
                mode: 'service_interaction',
                previousMode,
                preemptActiveObjective: !workingState.shadowMode,
                shadowOnly: workingState.shadowMode,
                safetyMargin: sanitizeDecisionMargin(pushOnlyCurrent.quantileMargin),
                ...(pushOnlyCurrent.bottleneckChannelId ? { bottleneckChannelId: pushOnlyCurrent.bottleneckChannelId } : {}),
                selectedAnchorId: anchorAtOriginId,
                conservationDirectives: [],
                bookmark: cycleRec.nextBookmark,
                crossedIrreversibleBoundary: true,
                cycleSignature: sig,
                reason,
              },
            }
          }

          if (
            standingReturn.kind === 'reachable_evaluated'
            && standingReturn.margin > workingState.thresholds.enterThresholdL
          ) {
            const firstRetreatEdge = standingReturn.routeEdges[0]
            const cycleExclusions = [
              pushStepKey,
              ...(firstRetreatEdge
                ? [makeStepTripletKey(firstRetreatEdge.fromNode, firstRetreatEdge.actionSignature, firstRetreatEdge.toNode)]
                : []),
            ]
            const reason = `Preempting before irreversible boundary (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}); retreating to ${JSON.stringify(candidateAnchorId)} to prepare safe crossing.`
            const rawBm = buildOrKeepBookmark(
              workingState,
              currentNode,
              stepIndex,
              reason,
              deficits.subCapacityDeficitIds,
              params.frontierContext,
              undefined,
              standingReturn.routeEdges,
              [candidateAnchorId],
              anchorNodeId ? [anchorNodeId] : undefined,
            )
            const sig = makeCycleSignature(rawBm, candidateAnchorId, deficits.subCapacityDeficitIds, workingState)
            const cycleRec = recordDistinctLogisticsCycleTransition(
              workingState,
              rawBm,
              sig,
              stepIndex,
              cycleExclusions,
            )
            if (cycleRec.repeatCount >= workingState.thresholds.maxCycleRepeatsBeforeInfeasible) {
              return buildConservationResponse(workingState, {
                safetyMargin: pushOnlyCurrent.quantileMargin,
                bottleneckChannelId: pushOnlyCurrent.bottleneckChannelId,
                crossedIrreversibleBoundary: true,
                logisticsCycleInfeasible: true,
                cycleSignature: sig,
                cycleHistory: cycleRec.nextHistory,
                excludedStepKeys: new Set(cycleExclusions),
                reason: `Logistics cycle ${JSON.stringify(sig)} repeated ${cycleRec.repeatCount} times without frontier progress; rerouting.`,
              })
            }

            return {
              state: {
                ...workingState,
                mode: 'return_to_service',
                activeBookmark: cycleRec.nextBookmark,
                targetAnchorId: candidateAnchorId,
                cycleHistory: cycleRec.nextHistory,
              },
              sccSummary,
              decision: {
                mode: 'return_to_service',
                previousMode,
                preemptActiveObjective: !workingState.shadowMode,
                shadowOnly: workingState.shadowMode,
                safetyMargin: sanitizeDecisionMargin(pushOnlyCurrent.quantileMargin),
                ...(pushOnlyCurrent.bottleneckChannelId ? { bottleneckChannelId: pushOnlyCurrent.bottleneckChannelId } : {}),
                selectedAnchorId: candidateAnchorId,
                plannedRoute: toRouteSteps(standingReturn.routeEdges),
                conservationDirectives: [],
                bookmark: cycleRec.nextBookmark,
                crossedIrreversibleBoundary: true,
                cycleSignature: sig,
                reason,
              },
            }
          }

          const excluded = new Set<string>([
            pushStepKey,
            ...extractExplorationSafeReturnExclusions(standingReturn),
          ])
          return buildConservationResponse(workingState, {
            safetyMargin: pushOnlyCurrent.quantileMargin,
            bottleneckChannelId: pushOnlyCurrent.bottleneckChannelId ?? standingStage.bottleneckChannelId,
            crossedIrreversibleBoundary: true,
            excludedStepKeys: excluded,
            reason: `Irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) is unsafe and no survivable retreat route > enterThresholdL exists; conserving in place.`,
          })
        }
      }
      else {
        const pushPhysicalEnvelopeSamples = resolvePhysicalEnvelopeStepRisk(pushStepDesc)
        let localHorizonPhysSafety: PhysicalSequenceVetoResult = 'safe'
        let localHorizonEval: TrajectoryQuantileOutcome = pushOnlyCurrent
        let localHorizonEnvEval: TrajectoryQuantileOutcome = pushOnlyCurrent
        const usedActualForwardTopology = currentForwardHorizon.kind !== 'no_known_forward_topology'

        if (usedActualForwardTopology) {
          // `P0-02-B` & `P2-03`: Reuse the structured `currentForwardHorizon` verdict computed by
          // `evaluateIrreversibleActualForwardHorizon` so positive-balance sub-threshold exits
          // (`100 - 10 - 85 = 5`, margin `-0.05`) preserve `margin_below_threshold` (`localHorizonPhysSafety = 'safe'`)
          // instead of being misclassified as `physical_joint_fatality`!
          if (currentForwardHorizon.kind === 'physical_joint_fatality') {
            localHorizonPhysSafety = 'proven_fatal'
            if (currentForwardHorizon.bestEval)
              localHorizonEval = currentForwardHorizon.bestEval
            if (currentForwardHorizon.bestEnvEval)
              localHorizonEnvEval = currentForwardHorizon.bestEnvEval
          }
          else if (currentForwardHorizon.kind === 'unconfirmed_overflow') {
            localHorizonPhysSafety = 'unconfirmed_overflow'
          }
          else if (currentForwardHorizon.kind === 'margin_below_threshold') {
            localHorizonPhysSafety = 'safe'
            if (currentForwardHorizon.bestEval)
              localHorizonEval = currentForwardHorizon.bestEval
            if (currentForwardHorizon.bestEnvEval)
              localHorizonEnvEval = currentForwardHorizon.bestEnvEval
          }
          else if (currentForwardHorizon.kind === 'safe') {
            localHorizonPhysSafety = 'safe'
            localHorizonEval = currentForwardHorizon.bestEval
            localHorizonEnvEval = currentForwardHorizon.bestEnvEval
          }
        }
        else {
          const localHorizonSeq: VetoableStepDescriptor[] = Array.from(
            { length: 1 + UNANCHORED_LOCAL_HORIZON_STEPS },
            () => pushStepDesc,
          )
          localHorizonPhysSafety = evaluateMultiHopPhysicalSequenceSafety(
            localHorizonSeq,
            currentBalances,
          )
          const localHorizonSamples: Array<ResolvedStepRisk | 'unknown'> = Array.from(
            { length: 1 + UNANCHORED_LOCAL_HORIZON_STEPS },
            () => pushSamples,
          )
          const localHorizonEnvSamples: Array<ResolvedStepRisk | 'unknown'> = Array.from(
            { length: 1 + UNANCHORED_LOCAL_HORIZON_STEPS },
            () => pushPhysicalEnvelopeSamples,
          )
          localHorizonEval = evaluateTrajectoryQuantileMargin(
            localHorizonSamples,
            currentBalances,
            workingState.channels,
            registeredCriticalChannels,
            validatedCapabilityRequirements,
            workingState.thresholds,
          )
          localHorizonEnvEval = evaluateTrajectoryQuantileMargin(
            localHorizonEnvSamples,
            currentBalances,
            workingState.channels,
            registeredCriticalChannels,
            validatedCapabilityRequirements,
            workingState.thresholds,
          )
        }

        const unanchoredUnsafe = !currentPushSafe
          || !unserviceableTransitSafeCurrent
          || localHorizonPhysSafety !== 'safe'
          || localHorizonEval.kind !== 'evaluated'
          || localHorizonEval.minSurvivalBalanceAfter <= 0
          || localHorizonEval.quantileMargin <= workingState.thresholds.enterThresholdL
          || localHorizonEnvEval.kind !== 'evaluated'
          || localHorizonEnvEval.minSurvivalBalanceAfter <= 0
          || localHorizonEnvEval.quantileMargin <= workingState.thresholds.enterThresholdL
          || standingStage.margin <= workingState.thresholds.exitThresholdH

        if (unanchoredUnsafe) {
          const singlePushPhysSafety = evaluateMultiHopPhysicalSequenceSafety(
            [pushStepDesc],
            currentBalances,
          )
          const hasConfirmedIrreversiblePhysicalPush = Boolean(
            crossedDiagnostic && crossedDiagnostic.reverseReachability === 'blocked',
          )
          || Boolean(
            defaultDest.known
            && getOrderedRouteEdges(workingState.routeEdges).some(
              e =>
                e.fromNode === defaultAdvance.fromNode
                && e.actionSignature === defaultAdvance.actionSignature
                && e.toNode === defaultDest.nodeId
                && e.reverseReachability === 'blocked',
            ),
          )
          const realOrIrreversibleTwoStepPhysVeto = localHorizonPhysSafety !== 'safe'
            && (usedActualForwardTopology || hasConfirmedIrreversiblePhysicalPush)
          const excluded = new Set<string>()
          if (
            pushKillsKnownSurvival
            || singlePushPhysSafety !== 'safe'
            || realOrIrreversibleTwoStepPhysVeto
            || !unserviceableTransitSurvivableExplore
            || pushOnlyCurrent.minSurvivalBalanceAfter <= 0
            || pushOnlyCurrent.quantileMargin <= workingState.thresholds.emergencyThreshold
          ) {
            excluded.add(pushStepKey)
          }
          const reportedHorizonMargin = localHorizonEnvEval.kind === 'evaluated' && localHorizonEval.kind === 'evaluated'
            ? Math.min(localHorizonEval.quantileMargin, localHorizonEnvEval.quantileMargin)
            : (localHorizonEval.kind === 'evaluated' ? localHorizonEval.quantileMargin : pushOnlyCurrent.quantileMargin)
          const anchorlessReason = (isKnownUnserviceableAnchorAdvance && !unserviceableTransitSafeCurrent)
            ? (unserviceableTransitVerdictCurrent.kind === 'margin_below_threshold'
                ? `Non-serviceable anchor pass-through (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) falls below conservation margin threshold; preempting and rerouting.`
                : `Non-serviceable anchor pass-through (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) violates two-step forward survival bounds; preempting and rerouting.`)
            : (localHorizonPhysSafety === 'proven_fatal'
                ? 'No reachable serviceable anchor while physical cross-context survival horizon violates joint fatality bounds; prioritizing stock conversion and safe exit discovery.'
                : (localHorizonPhysSafety === 'unconfirmed_overflow'
                    ? 'No reachable serviceable anchor while physical cross-context survival horizon triggers unconfirmed multi-step overflow; prioritizing stock conversion and safe exit discovery.'
                    : 'No reachable serviceable anchor while forward survival horizon fails conservation threshold; prioritizing stock conversion and safe exit discovery.'))
          return buildConservationResponse(workingState, {
            safetyMargin: localHorizonPhysSafety === 'unconfirmed_overflow' ? 'unknown' : reportedHorizonMargin,
            bottleneckChannelId: localHorizonEnvEval.bottleneckChannelId ?? localHorizonEval.bottleneckChannelId ?? pushOnlyCurrent.bottleneckChannelId ?? standingStage.bottleneckChannelId,
            crossedIrreversibleBoundary: crossesDistinctScc,
            excludedStepKeys: excluded,
            reason: anchorlessReason,
          })
        }
      }

      return {
        state: {
          ...workingState,
          mode: 'normal',
          activeBookmark: undefined,
        },
        sccSummary,
        decision: {
          mode: 'normal',
          previousMode,
          preemptActiveObjective: false,
          shadowOnly: workingState.shadowMode,
          safetyMargin: sanitizeDecisionMargin(pushOnlyCurrent.quantileMargin),
          ...(pushOnlyCurrent.bottleneckChannelId ? { bottleneckChannelId: pushOnlyCurrent.bottleneckChannelId } : {}),
          conservationDirectives: [],
          ...(resumedBookmarkFromCompletedCycle ? { resumedBookmark: resumedBookmarkFromCompletedCycle } : {}),
          ...(completedCycleSignature ? { cycleSignature: completedCycleSignature } : {}),
          crossedIrreversibleBoundary: true,
          reason: `Irreversible crossing (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) meets oneWayEntryThreshold (${workingState.thresholds.oneWayEntryThreshold}); proceeding.`,
        },
      }
    }

    const pushVetoedByPhysicalRisk = riskResolver.isStepVetoedAsFatal(defaultAdvance, currentBalances)
      || evaluateMultiHopPhysicalSequenceSafety([pushStepDesc], currentBalances) !== 'safe'
    const unserviceableTransitFailed = isKnownUnserviceableAnchorAdvance && !unserviceableTransitSafeCurrent
    const returnAllFatal = retAfterPush.kind === 'all_routes_fatal'
    const marginBreachedL = retAfterPush.kind === 'reachable_evaluated'
      && retAfterPush.margin <= workingState.thresholds.enterThresholdL
    const pushOrReturnRequiresPreemption = returnAllFatal
      || marginBreachedL
      || pushVetoedByPhysicalRisk
      || unserviceableTransitFailed

    if (pushOrReturnRequiresPreemption) {
      const reportedMargin = sanitizeDecisionMargin(
        retAfterPush.kind === 'reachable_evaluated'
          ? retAfterPush.margin
          : retAfterPush.bestFatalMargin,
      )
      const reportedMarginLabel = typeof reportedMargin === 'number'
        ? reportedMargin.toFixed(3)
        : 'unknown'
      const preemptionTriggerClause = marginBreachedL
        ? `Lower-quantile safety margin M(u) = ${reportedMarginLabel} <= L (${workingState.thresholds.enterThresholdL})`
        : (unserviceableTransitFailed
            ? `Non-serviceable anchor pass-through (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) lacks survivable forward transit`
            : (pushVetoedByPhysicalRisk
                ? `Physical cross-context joint fatality risk veto triggered on (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) (context-local M(u) = ${reportedMarginLabel})`
                : `All post-advance return routes from ${JSON.stringify(defaultAdvance.toNode)} violate survival safety bounds (M(u) = ${reportedMarginLabel})`))
      const bottleneckId = retAfterPush.bottleneckChannelId
      const bottleneckChannelObj = bottleneckId
        ? getOwnRecordValue(workingState.channels, bottleneckId)
        : undefined
      const pushTriggerDeficits = bottleneckId
        ? (bottleneckChannelObj && isTerminalSurvivalChannel(bottleneckChannelObj)
            ? [bottleneckId]
            : [...new Set([bottleneckId, ...effectiveDeficitIds])])
        : ((returnAllFatal || pushVetoedByPhysicalRisk) && observedTerminalSurvivalChannels.length > 0
            ? observedTerminalSurvivalChannels.map(ch => ch.channelId)
            : effectiveDeficitIds)
      const anchorsForTrigger = findServiceableAnchorMap(workingState, pushTriggerDeficits, predicateCtx)
      const anchorHere = anchorsForTrigger.get(currentNode)
      const retreatForTrigger = evaluateBestReturnFrom(
        currentNode,
        [],
        currentBalances,
        anchorsForTrigger,
      )

      const candidateTriggerAnchorId = anchorHere
        ?? (retreatForTrigger.kind === 'reachable_evaluated' ? retreatForTrigger.anchorId : undefined)

      if (candidateTriggerAnchorId) {
        const triggerAnchorObj = getOwnRecordValue(workingState.anchors, candidateTriggerAnchorId)
        const triggerAnchorNode = triggerAnchorObj ? getAnchorNodeId(triggerAnchorObj) : undefined
        const isAlreadyAtFullCapacity = deficits.subCapacityDeficitIds.length === 0
          || registeredCriticalChannels.every(
            ch =>
              ch.estimate?.capacity !== undefined
              && ch.estimate.lower >= ch.estimate.capacity - workingState.thresholds.causalVerificationEpsilon,
          )

        const fullCapPushAndReturn = evaluateBestReturnFrom(
          defaultAdvance.toNode,
          [pushStepDesc],
          fullCapacityBalances,
          anchorsForTrigger,
        )
        const unserviceableFullCapProvenInfeasible = isKnownUnserviceableAnchorAdvance
          && (
            unserviceableTransitVerdictFullCap.kind === 'physical_joint_fatality'
            || unserviceableTransitVerdictFullCap.kind === 'margin_below_threshold'
            || unserviceableTransitVerdictFullCap.kind === 'no_forward_exit'
          )
        const unserviceableFullCapUnknown = isKnownUnserviceableAnchorAdvance
          && (
            unserviceableTransitVerdictFullCap.kind === 'insufficient_evidence'
            || unserviceableTransitVerdictFullCap.kind === 'unconfirmed_overflow'
          )
        const fullCapPushAndReturnTruncated = Boolean(fullCapPushAndReturn.searchTruncated)
        const fullCapOptimisticFailsH = riskResolver.isStepVetoedAsFatal(defaultAdvance, fullCapacityBalances)
          || unserviceableFullCapProvenInfeasible
          || (
            !fullCapPushAndReturnTruncated
            && (
              fullCapPushAndReturn.kind === 'all_routes_fatal'
              || fullCapPushAndReturn.kind === 'unreachable'
              || (
                fullCapPushAndReturn.kind === 'reachable_evaluated'
                && fullCapPushAndReturn.margin < workingState.thresholds.exitThresholdH
              )
            )
          )

        if (triggerAnchorNode) {
          const outboundFromTriggerSearch = findCandidateDirectedPathsWithMeta(
            workingState,
            triggerAnchorNode,
            new Map([[currentNode, currentNode]]),
            registeredCriticalChannels,
            riskResolver,
            predicateCtx,
          )
          const outboundFromTriggerPaths = outboundFromTriggerSearch.paths
          const missingVerifiedOutboundFromAnchor = triggerAnchorNode !== currentNode
            && (
              !hasVerifiedDirectedPath(workingState, triggerAnchorNode, currentNode, predicateCtx)
              || (outboundFromTriggerPaths.length === 0 && !outboundFromTriggerSearch.anyTruncated)
            )

          let fullCapClosedLoopMeetsH = false
          let fullCapSawUnknown = fullCapPushAndReturn.kind === 'insufficient_evidence'
            || fullCapPushAndReturnTruncated
            || outboundFromTriggerSearch.anyTruncated
            || unserviceableFullCapUnknown
          let bestFullCapMargin = fullCapPushAndReturn.kind === 'reachable_evaluated'
            ? fullCapPushAndReturn.margin
            : (fullCapPushAndReturn.kind === 'all_routes_fatal' && typeof fullCapPushAndReturn.bestFatalMargin === 'number'
                ? fullCapPushAndReturn.bestFatalMargin
                : Number.NEGATIVE_INFINITY)

          if (
            outboundFromTriggerPaths.length > 0
            && !riskResolver.isStepVetoedAsFatal(defaultAdvance, fullCapacityBalances)
          ) {
            bestFullCapMargin = Number.NEGATIVE_INFINITY
            for (const outP of outboundFromTriggerPaths) {
              if (outP.tailTruncated)
                fullCapSawUnknown = true
              const outStepDescs: VetoableStepDescriptor[] = outP.edges.map(e => ({
                step: e,
                samples: riskResolver.resolveEdgeSamples(e),
              }))
              const outAndPushSeq: VetoableStepDescriptor[] = [...outStepDescs, pushStepDesc]
              const outStepSamples = outStepDescs.map(d => d.samples)
              const outPushFullCapSafety = evaluateMultiHopPhysicalSequenceSafety(outAndPushSeq, fullCapacityBalances)
              if (outPushFullCapSafety !== 'safe') {
                if (outPushFullCapSafety === 'unconfirmed_overflow') {
                  fullCapSawUnknown = true
                }
                else {
                  const vetoEval = evaluateTrajectoryQuantileMargin(
                    [...outStepSamples, pushSamples],
                    fullCapacityBalances,
                    workingState.channels,
                    registeredCriticalChannels,
                    validatedCapabilityRequirements,
                    workingState.thresholds,
                  )
                  if (vetoEval.kind === 'evaluated')
                    bestFullCapMargin = Math.max(bestFullCapMargin, vetoEval.quantileMargin)
                }
                continue
              }
              if (isKnownUnserviceableAnchorAdvance && defaultDest.known) {
                const outUnserviceableLoopVerdict = evaluateForwardTransitThroughUnserviceableAnchor(
                  workingState,
                  currentNode,
                  defaultDest.nodeId,
                  pushStepDesc,
                  pushSamples,
                  registeredCriticalChannels,
                  validatedCapabilityRequirements,
                  fullCapacityBalances,
                  riskResolver,
                  new Set(),
                  'evaluated',
                  workingState.thresholds.exitThresholdH,
                  predicateCtx,
                  true,
                  outStepDescs,
                )
                if (
                  outUnserviceableLoopVerdict.kind === 'insufficient_evidence'
                  || outUnserviceableLoopVerdict.kind === 'unconfirmed_overflow'
                ) {
                  fullCapSawUnknown = true
                  continue
                }
                if (outUnserviceableLoopVerdict.kind !== 'safe') {
                  if (outUnserviceableLoopVerdict.kind === 'margin_below_threshold')
                    bestFullCapMargin = Math.max(bestFullCapMargin, outUnserviceableLoopVerdict.bestMargin)
                  continue
                }
              }
              const fullCapRet = evaluateBestReturnFrom(
                defaultAdvance.toNode,
                outAndPushSeq,
                fullCapacityBalances,
                anchorsForTrigger,
              )
              if (fullCapRet.searchTruncated)
                fullCapSawUnknown = true
              if (fullCapRet.kind === 'insufficient_evidence') {
                fullCapSawUnknown = true
              }
              else if (fullCapRet.kind === 'reachable_evaluated') {
                bestFullCapMargin = Math.max(bestFullCapMargin, fullCapRet.margin)
                if (fullCapRet.margin >= workingState.thresholds.exitThresholdH)
                  fullCapClosedLoopMeetsH = true
              }
              else if (fullCapRet.kind === 'all_routes_fatal' && typeof fullCapRet.bestFatalMargin === 'number') {
                bestFullCapMargin = Math.max(bestFullCapMargin, fullCapRet.bestFatalMargin)
              }
            }
          }

          const closedLoopProvenBelowH = outboundFromTriggerPaths.length > 0
            && !fullCapSawUnknown
            && !fullCapClosedLoopMeetsH
          const alreadyFullAndBelowH = isAlreadyAtFullCapacity
            && !fullCapSawUnknown
            && (
              fullCapOptimisticFailsH
              || missingVerifiedOutboundFromAnchor
              || (outboundFromTriggerPaths.length > 0 && !fullCapClosedLoopMeetsH)
            )

          if (
            fullCapOptimisticFailsH
            || missingVerifiedOutboundFromAnchor
            || closedLoopProvenBelowH
            || alreadyFullAndBelowH
          ) {
            const infeasibilityReason = missingVerifiedOutboundFromAnchor
              ? `Service anchor ${JSON.stringify(candidateTriggerAnchorId)} lacks a verified outbound return path back to ${JSON.stringify(currentNode)}; blocking futile resupply trip and rerouting.`
              : `Full-capacity closed round-trip through ${JSON.stringify(candidateTriggerAnchorId)} for (${JSON.stringify(defaultAdvance.fromNode)} -> ${JSON.stringify(defaultAdvance.toNode)}) remains structurally infeasible; blocking doomed resupply loop and rerouting.`
            const rawBm = buildOrKeepBookmark(
              workingState,
              currentNode,
              stepIndex,
              infeasibilityReason,
              pushTriggerDeficits,
              params.frontierContext,
              undefined,
              retreatForTrigger.kind === 'reachable_evaluated' ? retreatForTrigger.routeEdges : undefined,
              [candidateTriggerAnchorId],
              [triggerAnchorNode],
            )
            const sig = makeCycleSignature(rawBm, candidateTriggerAnchorId, pushTriggerDeficits, workingState)
            // `P1-09-A`: Distinguish direct physical veto of `defaultAdvance` from resupply-route
            // structural failure (`missingVerifiedOutboundFromAnchor` etc.) by reusing
            // `pushPreservedAsSafeOriginBypass`, preserving proven safe origin bypasses like
            // `F -> B (-1) -> F (-1)` while still excluding dedicated retreat edges `F -> M -> K`!
            const excluded = new Set<string>(collectRetreatFirstStepKeysToAnchor(
              workingState,
              [currentNode],
              candidateTriggerAnchorId,
              predicateCtx,
            ))
            if (
              pushVetoedByPhysicalRisk
              || !unserviceableTransitSurvivableExplore
              || !pushPreservedAsSafeOriginBypass
            ) {
              excluded.add(pushStepKey)
            }
            const updatedHistory = markCycleRecordInfeasible(
              workingState.cycleHistory,
              sig,
              stepIndex,
              workingState.frontierProgressVersion,
              excluded,
            )

            return buildConservationResponse(workingState, {
              safetyMargin: reportedMargin,
              roundTripMargin: sanitizeDecisionMargin(bestFullCapMargin),
              bottleneckChannelId: bottleneckId,
              crossedIrreversibleBoundary: Boolean(crossedDiagnostic),
              logisticsCycleInfeasible: true,
              cycleSignature: sig,
              cycleHistory: updatedHistory,
              excludedStepKeys: excluded,
              reason: infeasibilityReason,
            })
          }
        }
      }

      if (anchorHere) {
        const reason = `${preemptionTriggerClause} while standing on ${JSON.stringify(anchorHere)}; entering service_interaction.`
        const rawBm = buildOrKeepBookmark(
          workingState,
          currentNode,
          stepIndex,
          reason,
          pushTriggerDeficits,
          params.frontierContext,
          undefined,
          undefined,
          [anchorHere],
          [currentNode],
        )
        const sig = makeCycleSignature(rawBm, anchorHere, pushTriggerDeficits, workingState)
        const cycleRec = recordDistinctLogisticsCycleTransition(
          workingState,
          rawBm,
          sig,
          stepIndex,
          [pushStepKey],
        )
        if (cycleRec.repeatCount >= workingState.thresholds.maxCycleRepeatsBeforeInfeasible) {
          const excluded = new Set([pushStepKey])
          return buildConservationResponse(workingState, {
            safetyMargin: reportedMargin,
            bottleneckChannelId: bottleneckId,
            crossedIrreversibleBoundary: Boolean(crossedDiagnostic),
            logisticsCycleInfeasible: true,
            cycleSignature: sig,
            cycleHistory: cycleRec.nextHistory,
            excludedStepKeys: excluded,
            reason: `Logistics cycle ${JSON.stringify(sig)} repeated ${cycleRec.repeatCount} times without frontier progress; rerouting.`,
          })
        }

        return {
          state: {
            ...workingState,
            mode: 'service_interaction',
            activeBookmark: cycleRec.nextBookmark,
            targetAnchorId: anchorHere,
            cycleHistory: cycleRec.nextHistory,
          },
          sccSummary,
          decision: {
            mode: 'service_interaction',
            previousMode,
            preemptActiveObjective: !workingState.shadowMode,
            shadowOnly: workingState.shadowMode,
            safetyMargin: reportedMargin,
            ...(bottleneckId ? { bottleneckChannelId: bottleneckId } : {}),
            selectedAnchorId: anchorHere,
            conservationDirectives: [],
            bookmark: cycleRec.nextBookmark,
            crossedIrreversibleBoundary: Boolean(crossedDiagnostic),
            cycleSignature: sig,
            reason,
          },
        }
      }

      if (
        retreatForTrigger.kind === 'reachable_evaluated'
        && retreatForTrigger.anchorId
      ) {
        const retreatAnchorObj = getOwnRecordValue(workingState.anchors, retreatForTrigger.anchorId)
        const retreatAnchorNode = retreatAnchorObj ? getAnchorNodeId(retreatAnchorObj) : undefined
        const firstRetreat = retreatForTrigger.routeEdges[0]
        const cycleExclusions = [
          pushStepKey,
          ...(firstRetreat
            ? [makeStepTripletKey(firstRetreat.fromNode, firstRetreat.actionSignature, firstRetreat.toNode)]
            : []),
        ]
        const reason = `${preemptionTriggerClause}; retreating along survivable verified route to ${JSON.stringify(retreatForTrigger.anchorId)}.`
        const rawBm = buildOrKeepBookmark(
          workingState,
          currentNode,
          stepIndex,
          reason,
          pushTriggerDeficits,
          params.frontierContext,
          undefined,
          retreatForTrigger.routeEdges,
          [retreatForTrigger.anchorId],
          retreatAnchorNode ? [retreatAnchorNode] : undefined,
        )
        const sig = makeCycleSignature(rawBm, retreatForTrigger.anchorId, pushTriggerDeficits, workingState)
        const cycleRec = recordDistinctLogisticsCycleTransition(
          workingState,
          rawBm,
          sig,
          stepIndex,
          cycleExclusions,
        )

        if (cycleRec.repeatCount >= workingState.thresholds.maxCycleRepeatsBeforeInfeasible) {
          return buildConservationResponse(workingState, {
            safetyMargin: reportedMargin,
            bottleneckChannelId: bottleneckId,
            crossedIrreversibleBoundary: Boolean(crossedDiagnostic),
            logisticsCycleInfeasible: true,
            cycleSignature: sig,
            cycleHistory: cycleRec.nextHistory,
            excludedStepKeys: new Set(cycleExclusions),
            reason: `Logistics cycle ${JSON.stringify(sig)} repeated ${cycleRec.repeatCount} times without frontier progress; breaking loop and rerouting.`,
          })
        }

        return {
          state: {
            ...workingState,
            mode: 'return_to_service',
            activeBookmark: cycleRec.nextBookmark,
            targetAnchorId: retreatForTrigger.anchorId,
            cycleHistory: cycleRec.nextHistory,
          },
          sccSummary,
          decision: {
            mode: 'return_to_service',
            previousMode,
            preemptActiveObjective: !workingState.shadowMode,
            shadowOnly: workingState.shadowMode,
            safetyMargin: reportedMargin,
            ...(bottleneckId ? { bottleneckChannelId: bottleneckId } : {}),
            selectedAnchorId: retreatForTrigger.anchorId,
            plannedRoute: toRouteSteps(retreatForTrigger.routeEdges),
            conservationDirectives: [],
            bookmark: cycleRec.nextBookmark,
            crossedIrreversibleBoundary: Boolean(crossedDiagnostic),
            cycleSignature: sig,
            reason,
          },
        }
      }

      const excludedFatalSteps = new Set<string>([
        ...extractExplorationSafeReturnExclusions(retreatForTrigger),
        ...extractExplorationSafeReturnExclusions(standingReturn),
      ])
      if (
        pushVetoedByPhysicalRisk
        || !unserviceableTransitSurvivableExplore
        || (retAfterPush.allContinuationsFatalOrAmbiguous && !pushPreservedAsSafeOriginBypass)
      ) {
        excludedFatalSteps.add(pushStepKey)
      }

      return buildConservationResponse(workingState, {
        safetyMargin: reportedMargin,
        bottleneckChannelId: bottleneckId,
        crossedIrreversibleBoundary: Boolean(crossedDiagnostic),
        excludedStepKeys: excludedFatalSteps,
        reason: `${preemptionTriggerClause} with no survivable route to a serviceable anchor; entering conserve_and_seek_anchor.`,
      })
    }

    return {
      state: {
        ...workingState,
        mode: 'normal',
        activeBookmark: undefined,
      },
      sccSummary,
      decision: {
        mode: 'normal',
        previousMode,
        preemptActiveObjective: false,
        shadowOnly: workingState.shadowMode,
        safetyMargin: sanitizeDecisionMargin(retAfterPush.margin),
        ...(retAfterPush.bottleneckChannelId ? { bottleneckChannelId: retAfterPush.bottleneckChannelId } : {}),
        ...(retAfterPush.anchorId ? { selectedAnchorId: retAfterPush.anchorId } : {}),
        plannedRoute: toRouteSteps(retAfterPush.routeEdges),
        conservationDirectives: [],
        ...(resumedBookmarkFromCompletedCycle ? { resumedBookmark: resumedBookmarkFromCompletedCycle } : {}),
        ...(completedCycleSignature ? { cycleSignature: completedCycleSignature } : {}),
        crossedIrreversibleBoundary: Boolean(crossedDiagnostic),
        reason: 'Safety margin above enterThresholdL along survivable verified return route; continuing frontier advance.',
      },
    }
  }

  if (!originHasServiceableAnchor && standingStage.margin <= workingState.thresholds.exitThresholdH) {
    const fatalStandingExclusions = new Set<string>(extractExplorationSafeReturnExclusions(standingReturn))
    return buildConservationResponse(workingState, {
      safetyMargin: standingStage.margin,
      bottleneckChannelId: standingStage.bottleneckChannelId,
      crossedIrreversibleBoundary: false,
      excludedStepKeys: fatalStandingExclusions,
      reason: 'No survivable reachable serviceable anchor while standing margin is at or below conservation hysteresis threshold; conserving and seeking service anchor.',
    })
  }

  if (standingStage.margin <= workingState.thresholds.enterThresholdL && originHasServiceableAnchor) {
    if (anchorAtOriginId) {
      const reason = `Standing margin (${standingStage.margin.toFixed(3)}) <= enterThresholdL at serviceable anchor ${JSON.stringify(anchorAtOriginId)}; entering service_interaction.`
      const rawBm = buildOrKeepBookmark(
        workingState,
        currentNode,
        stepIndex,
        reason,
        effectiveDeficitIds,
        params.frontierContext,
        undefined,
        undefined,
        [anchorAtOriginId],
        [currentNode],
      )
      const sig = makeCycleSignature(rawBm, anchorAtOriginId, effectiveDeficitIds, workingState)
      const cycleRec = recordDistinctLogisticsCycleTransition(workingState, rawBm, sig, stepIndex)
      if (cycleRec.repeatCount >= workingState.thresholds.maxCycleRepeatsBeforeInfeasible) {
        return buildConservationResponse(workingState, {
          safetyMargin: standingStage.margin,
          bottleneckChannelId: standingStage.bottleneckChannelId,
          crossedIrreversibleBoundary: false,
          logisticsCycleInfeasible: true,
          cycleSignature: sig,
          cycleHistory: cycleRec.nextHistory,
          reason: `Logistics cycle ${JSON.stringify(sig)} repeated ${cycleRec.repeatCount} times without frontier progress; rerouting.`,
        })
      }
      return {
        state: {
          ...workingState,
          mode: 'service_interaction',
          activeBookmark: cycleRec.nextBookmark,
          targetAnchorId: anchorAtOriginId,
          cycleHistory: cycleRec.nextHistory,
        },
        sccSummary,
        decision: {
          mode: 'service_interaction',
          previousMode,
          preemptActiveObjective: !workingState.shadowMode,
          shadowOnly: workingState.shadowMode,
          safetyMargin: sanitizeDecisionMargin(standingStage.margin),
          ...(standingStage.bottleneckChannelId ? { bottleneckChannelId: standingStage.bottleneckChannelId } : {}),
          selectedAnchorId: anchorAtOriginId,
          conservationDirectives: [],
          bookmark: cycleRec.nextBookmark,
          crossedIrreversibleBoundary: false,
          cycleSignature: sig,
          reason,
        },
      }
    }

    if (standingReturn.kind === 'reachable_evaluated' && standingReturn.anchorId) {
      const standingAnchorObj = getOwnRecordValue(workingState.anchors, standingReturn.anchorId)
      const standingAnchorNode = standingAnchorObj ? getAnchorNodeId(standingAnchorObj) : undefined
      const firstRetreat = standingReturn.routeEdges[0]
      const cycleExclusions = firstRetreat
        ? [makeStepTripletKey(firstRetreat.fromNode, firstRetreat.actionSignature, firstRetreat.toNode)]
        : []
      const reason = `Standing margin (${standingStage.margin.toFixed(3)}) <= enterThresholdL; retreating along survivable route to ${JSON.stringify(standingReturn.anchorId)}.`
      const rawBm = buildOrKeepBookmark(
        workingState,
        currentNode,
        stepIndex,
        reason,
        effectiveDeficitIds,
        params.frontierContext,
        undefined,
        standingReturn.routeEdges,
        [standingReturn.anchorId],
        standingAnchorNode ? [standingAnchorNode] : undefined,
      )
      const sig = makeCycleSignature(rawBm, standingReturn.anchorId, effectiveDeficitIds, workingState)
      const cycleRec = recordDistinctLogisticsCycleTransition(
        workingState,
        rawBm,
        sig,
        stepIndex,
        cycleExclusions,
      )
      if (cycleRec.repeatCount >= workingState.thresholds.maxCycleRepeatsBeforeInfeasible) {
        return buildConservationResponse(workingState, {
          safetyMargin: standingStage.margin,
          bottleneckChannelId: standingStage.bottleneckChannelId,
          crossedIrreversibleBoundary: false,
          logisticsCycleInfeasible: true,
          cycleSignature: sig,
          cycleHistory: cycleRec.nextHistory,
          excludedStepKeys: new Set(cycleExclusions),
          reason: `Logistics cycle ${JSON.stringify(sig)} repeated ${cycleRec.repeatCount} times without frontier progress; rerouting.`,
        })
      }
      return {
        state: {
          ...workingState,
          mode: 'return_to_service',
          activeBookmark: cycleRec.nextBookmark,
          targetAnchorId: standingReturn.anchorId,
          cycleHistory: cycleRec.nextHistory,
        },
        sccSummary,
        decision: {
          mode: 'return_to_service',
          previousMode,
          preemptActiveObjective: !workingState.shadowMode,
          shadowOnly: workingState.shadowMode,
          safetyMargin: sanitizeDecisionMargin(standingReturn.margin),
          ...(standingReturn.bottleneckChannelId ? { bottleneckChannelId: standingReturn.bottleneckChannelId } : {}),
          selectedAnchorId: standingReturn.anchorId,
          plannedRoute: toRouteSteps(standingReturn.routeEdges),
          conservationDirectives: [],
          bookmark: cycleRec.nextBookmark,
          crossedIrreversibleBoundary: false,
          cycleSignature: sig,
          reason,
        },
      }
    }
  }

  return {
    state: {
      ...workingState,
      mode: 'normal',
      activeBookmark: undefined,
    },
    sccSummary,
    decision: {
      mode: 'normal',
      previousMode,
      preemptActiveObjective: false,
      shadowOnly: workingState.shadowMode,
      safetyMargin: sanitizeDecisionMargin(standingStage.margin),
      ...(standingStage.bottleneckChannelId ? { bottleneckChannelId: standingStage.bottleneckChannelId } : {}),
      conservationDirectives: [],
      ...(resumedBookmarkFromCompletedCycle ? { resumedBookmark: resumedBookmarkFromCompletedCycle } : {}),
      ...(completedCycleSignature ? { cycleSignature: completedCycleSignature } : {}),
      crossedIrreversibleBoundary: false,
      reason: 'Safety margin above enterThresholdL; continuing frontier advance.',
    },
  }
}

export function captureLogisticsCheckpoint(
  state: HomeostaticLogisticsState,
  params: {
    checkpointId: string
    stepIndex?: number
  },
): HomeostaticLogisticsState {
  const savedStep = params.stepIndex ?? state.lastUpdatedAtStep
  const rawSnapshotChannels = createNullProtoRecord<ResourceChannel>()
  for (const [chId, ch] of entriesOwnRecord(state.channels)) {
    const cloned = structuredClone(ch)
    if (cloned.estimate)
      cloned.lastMutatedAtStep = Math.max(cloned.lastObservedAt, cloned.lastMutatedAtStep ?? savedStep)
    setOwnRecordValue(rawSnapshotChannels, chId, cloned)
  }
  const snapshotChannels = normalizeSingleUnorderedRecordEntry(rawSnapshotChannels, 'snapshot.channels')

  const anchorUsage = createNullProtoRecord<AnchorWorldlineUsageSnapshot>()
  for (const [anchorId, rawAnchor] of entriesOwnRecord(state.anchors)) {
    const anchor = normalizeAnchorUseBaselines(rawAnchor)
    const conversionUsedCounts = createNullProtoRecord<number>()
    const conversionBaselineUsedCounts = createNullProtoRecord<number>()
    const conversionBaselineExplicit = createNullProtoRecord<boolean>()
    const conversionUsageEvents = createNullProtoRecord<ConversionUsageEvent[]>()
    for (const conv of anchor.conversions) {
      // `P1-04`: Record every known limited conversion's identity in the checkpoint (even when
      // `usedCount` was omitted and implicitly `0`) so restoring the checkpoint treats it as
      // authoritative (`wasInSnapshot = true`) and wipes same-step post-checkpoint purchases!
      if (conv.usedCount !== undefined || conv.repeatability === 'limited')
        setOwnRecordValue(conversionUsedCounts, conv.conversionId, conv.usedCount ?? 0)
      const convExplicit = hasExplicitConversionBaseline(conv)
      const derivedBaseline = conv.baselineUsedCount
        ?? (conv.usageEvents && conv.usageEvents.length > 0
          ? Math.max(0, (conv.usedCount ?? conv.usageEvents.length) - conv.usageEvents.length)
          : undefined)
      if (derivedBaseline !== undefined && (derivedBaseline > 0 || convExplicit))
        setOwnRecordValue(conversionBaselineUsedCounts, conv.conversionId, derivedBaseline)
      if (convExplicit || conv.baselineExplicit !== undefined)
        setOwnRecordValue(conversionBaselineExplicit, conv.conversionId, convExplicit)
      if (conv.usageEvents && conv.usageEvents.length > 0)
        setOwnRecordValue(conversionUsageEvents, conv.conversionId, structuredClone(conv.usageEvents))
    }
    setOwnRecordValue(anchorUsage, anchorId, {
      verification: anchor.verification,
      successfulUses: anchor.successfulUses,
      failedUses: anchor.failedUses,
      ...(anchor.consumedInTimelineEpoch !== undefined
        ? { consumedInTimelineEpoch: anchor.consumedInTimelineEpoch }
        : {}),
      ...(anchor.consumedAtStep !== undefined
        ? { consumedAtStep: anchor.consumedAtStep }
        : {}),
      ...(anchor.lastSuccessfulUseEpoch !== undefined
        ? { lastSuccessfulUseEpoch: anchor.lastSuccessfulUseEpoch }
        : {}),
      ...(anchor.lastSuccessfulUseStep !== undefined
        ? { lastSuccessfulUseStep: anchor.lastSuccessfulUseStep }
        : {}),
      ...(anchor.lastDispatchedReceiptId !== undefined
        ? { lastDispatchedReceiptId: anchor.lastDispatchedReceiptId }
        : {}),
      ...(anchor.processedReceiptEvents && anchor.processedReceiptEvents.length > 0
        ? { processedReceiptEvents: structuredClone(anchor.processedReceiptEvents) }
        : {}),
      ...(anchor.successfulUseEvents && anchor.successfulUseEvents.length > 0
        ? { successfulUseEvents: structuredClone(anchor.successfulUseEvents) }
        : {}),
      ...(anchor.failedUseEvents && anchor.failedUseEvents.length > 0
        ? { failedUseEvents: structuredClone(anchor.failedUseEvents) }
        : {}),
      ...(anchor.transactionEvidences && anchor.transactionEvidences.length > 0
        ? { transactionEvidences: structuredClone(anchor.transactionEvidences) }
        : {}),
      ...(anchor.baselineSuccessfulUses !== undefined
        ? { baselineSuccessfulUses: anchor.baselineSuccessfulUses }
        : {}),
      ...(anchor.baselineSuccessfulUsesExplicit !== undefined
        ? { baselineSuccessfulUsesExplicit: anchor.baselineSuccessfulUsesExplicit }
        : {}),
      ...(anchor.baselineFailedUses !== undefined
        ? { baselineFailedUses: anchor.baselineFailedUses }
        : {}),
      ...(anchor.baselineFailedUsesExplicit !== undefined
        ? { baselineFailedUsesExplicit: anchor.baselineFailedUsesExplicit }
        : {}),
      conversionUsedCounts,
      ...(keysOwnRecord(conversionBaselineUsedCounts).length > 0 ? { conversionBaselineUsedCounts } : {}),
      ...(keysOwnRecord(conversionBaselineExplicit).length > 0 ? { conversionBaselineExplicit } : {}),
      ...(keysOwnRecord(conversionUsageEvents).length > 0 ? { conversionUsageEvents } : {}),
    })
  }

  const snapshot: LogisticsWorldlineSnapshot = {
    checkpointId: params.checkpointId,
    timelineEpoch: state.timelineEpoch,
    savedAtStep: savedStep,
    mode: state.mode,
    channels: snapshotChannels,
    fieldConversions: normalizeSingleUnorderedRecordEntry(
      cloneToNullProtoRecord(state.fieldConversions),
      'snapshot.fieldConversions',
    ),
    anchorUsage,
    ...(state.activeBookmark ? { activeBookmark: structuredClone(state.activeBookmark) } : {}),
    ...(state.targetAnchorId ? { targetAnchorId: state.targetAnchorId } : {}),
    capabilityVersion: state.capabilityVersion,
    routeConditionVersion: state.routeConditionVersion,
    frontierProgressVersion: state.frontierProgressVersion,
    cycleHistory: cloneToNullProtoRecord(state.cycleHistory),
  }

  const nextCheckpoints = cloneToNullProtoRecord(state.checkpoints)
  setOwnRecordValue(nextCheckpoints, params.checkpointId, snapshot)

  return {
    ...state,
    checkpoints: nextCheckpoints,
  }
}

export interface ReconcileTimelineEpochParams {
  timelineEpoch: number
  restoredStep?: number
  checkpointId?: string
  snapshot?: LogisticsWorldlineSnapshot
}

function doesWorldlineEventSurviveRollback(
  ev: { timelineEpoch: number, stepIndex: number },
  sourceEpoch: number,
  epochChanged: boolean,
  targetStep?: number,
): boolean {
  if (targetStep !== undefined && ev.stepIndex > targetStep)
    return false
  if (epochChanged && ev.timelineEpoch === sourceEpoch && targetStep === undefined)
    return false
  return true
}

function rollbackConversionWorldlineUsage(
  conv: ResourceConversion,
  sourceEpoch: number,
  _targetEpoch: number,
  epochChanged: boolean,
  targetStep?: number,
): ResourceConversion {
  const cloned = structuredClone(conv)
  if (cloned.repeatability !== 'limited')
    return cloned

  const preservedExplicit = hasExplicitConversionBaseline(cloned)
  const hasEventLog = cloned.usageEvents !== undefined && cloned.usageEvents.length > 0
  const totalLogged = cloned.usageEvents?.length ?? 0
  const preLogBaseline = preservedExplicit
    ? Math.max(0, cloned.baselineUsedCount ?? 0)
    : (cloned.baselineUsedCount !== undefined
        ? cloned.baselineUsedCount
        : (hasEventLog
            ? Math.max(0, (cloned.usedCount ?? totalLogged) - totalLogged)
            : undefined))

  const stampBaseAndExplicit = (target: ResourceConversion, baseVal: number): void => {
    if (preservedExplicit) {
      target.baselineUsedCount = baseVal
      target.baselineExplicit = true
    }
    else if (baseVal > 0) {
      target.baselineUsedCount = baseVal
      target.baselineExplicit = false
    }
    else {
      delete target.baselineUsedCount
      delete target.baselineExplicit
    }
  }

  if (hasEventLog) {
    // `P1-05`: Use the exact same `doesWorldlineEventSurviveRollback` survival rule as anchor
    // `successfulUseEvents`, `failedUseEvents`, `processedReceiptEvents`, and `transactionEvidences`
    // so multi-epoch restores (`Epoch 0 -> Epoch 1 (step 14) -> Epoch 2 (epoch-only)`) keep every
    // worldline ledger strictly synchronized!
    const survivingEvents = cloned.usageEvents!.filter(ev =>
      doesWorldlineEventSurviveRollback(ev, sourceEpoch, epochChanged, targetStep),
    )

    const effectiveBase = preLogBaseline ?? 0
    const nextUsedCount = effectiveBase + survivingEvents.length
    if (survivingEvents.length === 0)
      delete cloned.usageEvents
    else
      cloned.usageEvents = survivingEvents

    stampBaseAndExplicit(cloned, effectiveBase)

    return {
      ...cloned,
      usedCount: nextUsedCount,
    }
  }

  if (preLogBaseline !== undefined) {
    stampBaseAndExplicit(cloned, preLogBaseline)
    return {
      ...cloned,
      usedCount: preLogBaseline,
    }
  }

  return normalizeResourceConversionBaseline(cloned)
}

function rollbackAnchorAttributionEvents(
  currentCount: number,
  explicitBaseline: number | undefined,
  events: readonly AnchorUseAttributionEvent[] | undefined,
  sourceEpoch: number,
  epochChanged: boolean,
  targetStep?: number,
): {
  count: number
  baseline: number
  survivingEvents: AnchorUseAttributionEvent[] | undefined
  rolledBackCount: number
} {
  const totalLogged = events?.length ?? 0
  const baseline = explicitBaseline !== undefined
    ? Math.max(0, explicitBaseline)
    : Math.max(0, currentCount - totalLogged)
  if (!events || events.length === 0) {
    return {
      count: baseline,
      baseline,
      survivingEvents: undefined,
      rolledBackCount: Math.max(0, currentCount - baseline),
    }
  }
  const surviving = events
    .filter(ev => doesWorldlineEventSurviveRollback(ev, sourceEpoch, epochChanged, targetStep))
    .map(ev => structuredClone(ev))

  return {
    count: baseline + surviving.length,
    baseline,
    survivingEvents: surviving.length > 0 ? surviving : undefined,
    rolledBackCount: events.length - surviving.length,
  }
}

function reconcileSingleAnchorToWorldlineHorizon(params: {
  rawAnchor: VerifiedServiceAnchor
  sourceEpoch: number
  targetEpoch: number
  epochChanged: boolean
  targetStep?: number
  preserveExplicitZeroSuccessBaseline: boolean
  preserveExplicitZeroFailBaseline: boolean
}): VerifiedServiceAnchor {
  const {
    rawAnchor,
    sourceEpoch,
    targetEpoch,
    epochChanged,
    targetStep,
    preserveExplicitZeroSuccessBaseline,
    preserveExplicitZeroFailBaseline,
  } = params

  const cloned = normalizeAnchorUseBaselines(rawAnchor)
  const rolledConversions = cloned.conversions.map(c =>
    rollbackConversionWorldlineUsage(
      c,
      sourceEpoch,
      targetEpoch,
      epochChanged,
      targetStep,
    ),
  )

  const hasLoggedSuccessEvents = Boolean(cloned.successfulUseEvents && cloned.successfulUseEvents.length > 0)
  const rolledSuccess = rollbackAnchorAttributionEvents(
    cloned.successfulUses,
    cloned.baselineSuccessfulUses,
    cloned.successfulUseEvents,
    sourceEpoch,
    epochChanged,
    targetStep,
  )
  const hasLoggedFailEvents = Boolean(cloned.failedUseEvents && cloned.failedUseEvents.length > 0)
  const rolledFail = rollbackAnchorAttributionEvents(
    cloned.failedUses,
    cloned.baselineFailedUses,
    cloned.failedUseEvents,
    sourceEpoch,
    epochChanged,
    targetStep,
  )

  // `P1-10-C`: When no attribution event log exists (`!hasLoggedSuccessEvents`), treat `consumedAtStep` /
  // `consumedInTimelineEpoch` on an exhausted anchor (`successfulUses > 0`) as rollback timestamp evidence
  // whenever `lastSuccessfulUseStep` / `lastSuccessfulUseEpoch` was omitted!
  const effectiveUnloggedUseStep = cloned.lastSuccessfulUseStep
    ?? (cloned.consumedAtStep !== undefined && cloned.successfulUses > 0 ? cloned.consumedAtStep : undefined)
  const effectiveUnloggedUseEpoch = cloned.lastSuccessfulUseEpoch
    ?? (cloned.consumedInTimelineEpoch !== undefined && cloned.successfulUses > 0 ? cloned.consumedInTimelineEpoch : undefined)

  const lastUseInRolledBackFuture = (
    targetStep !== undefined
    && effectiveUnloggedUseStep !== undefined
    && effectiveUnloggedUseStep > targetStep
  )
  || (
    epochChanged
    && effectiveUnloggedUseEpoch === sourceEpoch
    && (targetStep === undefined || (effectiveUnloggedUseStep ?? Number.POSITIVE_INFINITY) > targetStep)
  )

  const legacyUnloggedRollback = !hasLoggedSuccessEvents && lastUseInRolledBackFuture ? 1 : 0
  const nextSuccessUses = hasLoggedSuccessEvents
    ? rolledSuccess.count
    : Math.max(0, cloned.successfulUses - legacyUnloggedRollback)

  const allRolledConversionsSpent = rolledConversions.length > 0
    && (cloned.verifiedCoveredChannelIds?.length ?? 0) === 0
    && rolledConversions.every(rc => !hasRemainingConversionUses(rc))

  const consumedInRolledBackFuture = cloned.verification === 'exhausted'
    && (
      cloned.availability === 'single_use'
        ? nextSuccessUses === 0
        : (
            (
              epochChanged
              && cloned.consumedInTimelineEpoch === sourceEpoch
              && (targetStep === undefined || (cloned.consumedAtStep ?? Number.POSITIVE_INFINITY) > targetStep)
            )
            || (targetStep !== undefined && (cloned.consumedAtStep ?? Number.POSITIVE_INFINITY) > targetStep)
            || (rolledConversions.length > 0 && rolledConversions.some(c => hasRemainingConversionUses(c)))
          )
    )

  const prevReceiptEvents = cloned.processedReceiptEvents ?? []
  const survivingReceiptEvents = cloned.processedReceiptEvents
    ? cloned.processedReceiptEvents
        .filter(ev => doesWorldlineEventSurviveRollback(ev, sourceEpoch, epochChanged, targetStep))
        .map(ev => structuredClone(ev))
    : undefined
  const survivingTransactionEvidences = cloned.transactionEvidences
    ? cloned.transactionEvidences
        .filter(ev => doesWorldlineEventSurviveRollback(ev, sourceEpoch, epochChanged, targetStep))
        .map(ev => structuredClone(ev))
    : undefined
  const survivingReceiptIds = new Set((survivingReceiptEvents ?? []).map(ev => ev.receiptId))
  const rolledBackFailedReceipts = prevReceiptEvents.filter(
    ev => ev.outcome === 'failed' && !survivingReceiptIds.has(ev.receiptId),
  ).length
  const nextFailedUses = hasLoggedFailEvents
    ? rolledFail.count
    : Math.max(0, cloned.failedUses - rolledBackFailedReceipts)
  const rolledBackFailCount = hasLoggedFailEvents ? rolledFail.rolledBackCount : rolledBackFailedReceipts

  if (survivingReceiptEvents && survivingReceiptEvents.length > 0) {
    cloned.processedReceiptEvents = survivingReceiptEvents
    cloned.lastDispatchedReceiptId = survivingReceiptEvents[survivingReceiptEvents.length - 1]!.receiptId
  }
  else {
    delete cloned.processedReceiptEvents
    if (prevReceiptEvents.length > 0 || lastUseInRolledBackFuture || rolledBackFailCount > 0)
      delete cloned.lastDispatchedReceiptId
  }

  if (rolledSuccess.survivingEvents) {
    cloned.successfulUseEvents = rolledSuccess.survivingEvents
    const latestSucc = rolledSuccess.survivingEvents[rolledSuccess.survivingEvents.length - 1]!
    cloned.lastSuccessfulUseEpoch = latestSucc.timelineEpoch
    cloned.lastSuccessfulUseStep = latestSucc.stepIndex
  }
  else {
    delete cloned.successfulUseEvents
    if (lastUseInRolledBackFuture || rolledSuccess.rolledBackCount > 0) {
      delete cloned.lastSuccessfulUseEpoch
      delete cloned.lastSuccessfulUseStep
      if (!survivingReceiptEvents || survivingReceiptEvents.length === 0)
        delete cloned.lastDispatchedReceiptId
    }
  }

  if (rolledFail.survivingEvents)
    cloned.failedUseEvents = rolledFail.survivingEvents
  else
    delete cloned.failedUseEvents

  if (survivingTransactionEvidences && survivingTransactionEvidences.length > 0)
    cloned.transactionEvidences = survivingTransactionEvidences
  else
    delete cloned.transactionEvidences

  // `P1-10-C`: Never fabricate `consumedAtStep = targetStep` out of thin air!
  // If `nextSuccessUses > 0` on a `single_use` anchor and `consumedAtStep > targetStep`, restore
  // `consumedAtStep` strictly from `earliestSurvivingSucc` if one exists; otherwise clear the rolled-back
  // future timestamp rather than inventing `targetStep`!
  if (cloned.availability === 'single_use' && nextSuccessUses > 0) {
    const earliestSurvivingSucc = rolledSuccess.survivingEvents?.[0]
    if (
      (targetStep !== undefined && (cloned.consumedAtStep ?? Number.POSITIVE_INFINITY) > targetStep)
      || (epochChanged && cloned.consumedInTimelineEpoch === sourceEpoch && targetStep === undefined)
    ) {
      if (earliestSurvivingSucc) {
        cloned.consumedInTimelineEpoch = earliestSurvivingSucc.timelineEpoch
        cloned.consumedAtStep = earliestSurvivingSucc.stepIndex
      }
      else {
        delete cloned.consumedInTimelineEpoch
        delete cloned.consumedAtStep
      }
    }
    cloned.verification = 'exhausted'
  }

  const finalFailBaseline = hasLoggedFailEvents ? rolledFail.baseline : nextFailedUses
  delete cloned.baselineSuccessfulUses
  delete cloned.baselineSuccessfulUsesExplicit
  delete cloned.baselineFailedUses
  delete cloned.baselineFailedUsesExplicit

  if (consumedInRolledBackFuture && !allRolledConversionsSpent) {
    delete cloned.consumedInTimelineEpoch
    delete cloned.consumedAtStep
    const restoredConsumedSuccessUses = hasLoggedSuccessEvents
      ? nextSuccessUses
      : Math.max(0, cloned.successfulUses - Math.max(1, legacyUnloggedRollback))
    const finalSuccessBaseline = hasLoggedSuccessEvents
      ? rolledSuccess.baseline
      : restoredConsumedSuccessUses
    const restoredVerification: VerifiedServiceAnchor['verification'] = (cloned.verifiedCoveredChannelIds?.length ?? 0) > 0
      || (cloned.verifiedCatalogCoveredChannelIds?.length ?? 0) > 0
      || restoredConsumedSuccessUses > 0
      ? 'effect_verified'
      : (rolledConversions.length > 0 ? 'interface_verified' : 'effect_verified')
    return {
      ...cloned,
      verification: restoredVerification,
      successfulUses: restoredConsumedSuccessUses,
      failedUses: nextFailedUses,
      ...((finalSuccessBaseline > 0 || preserveExplicitZeroSuccessBaseline)
        ? {
            baselineSuccessfulUses: finalSuccessBaseline,
            baselineSuccessfulUsesExplicit: preserveExplicitZeroSuccessBaseline,
          }
        : {}),
      ...((finalFailBaseline > 0 || preserveExplicitZeroFailBaseline)
        ? {
            baselineFailedUses: finalFailBaseline,
            baselineFailedUsesExplicit: preserveExplicitZeroFailBaseline,
          }
        : {}),
      conversions: rolledConversions,
    }
  }

  const unStaleVerification: VerifiedServiceAnchor['verification'] = allRolledConversionsSpent
    ? 'exhausted'
    : (cloned.verification === 'stale'
      && rolledBackFailCount > 0
      && nextFailedUses < 2
      && cloned.availability !== 'conditional'
        ? ((cloned.verifiedCoveredChannelIds?.length ?? 0) > 0 || nextSuccessUses > 0
            ? 'effect_verified'
            : (rolledConversions.length > 0 ? 'interface_verified' : 'candidate'))
        : cloned.verification)
  const finalSuccessBaseline = hasLoggedSuccessEvents
    ? rolledSuccess.baseline
    : nextSuccessUses
  return {
    ...cloned,
    verification: unStaleVerification,
    successfulUses: nextSuccessUses,
    failedUses: nextFailedUses,
    ...((finalSuccessBaseline > 0 || preserveExplicitZeroSuccessBaseline)
      ? {
          baselineSuccessfulUses: finalSuccessBaseline,
          baselineSuccessfulUsesExplicit: preserveExplicitZeroSuccessBaseline,
        }
      : {}),
    ...((finalFailBaseline > 0 || preserveExplicitZeroFailBaseline)
      ? {
          baselineFailedUses: finalFailBaseline,
          baselineFailedUsesExplicit: preserveExplicitZeroFailBaseline,
        }
      : {}),
    conversions: rolledConversions,
  }
}

export function reconcileLogisticsTimelineEpoch(
  state: HomeostaticLogisticsState,
  targetOrParams: number | ReconcileTimelineEpochParams,
): HomeostaticLogisticsState {
  const normalized: ReconcileTimelineEpochParams = typeof targetOrParams === 'number'
    ? { timelineEpoch: targetOrParams }
    : targetOrParams

  const resolvedSnapshot = normalized.snapshot
    ?? (normalized.checkpointId ? getOwnRecordValue(state.checkpoints, normalized.checkpointId) : undefined)

  const bookmarkMismatch = Boolean(
    state.activeBookmark && state.activeBookmark.timelineEpoch !== normalized.timelineEpoch,
  )
  const hasFutureWorldlineMutation = normalized.restoredStep !== undefined
    && (
      normalized.restoredStep < state.lastUpdatedAtStep
      || valuesOwnRecord(state.channels).some(
        ch =>
          ch.lastObservedAt > normalized.restoredStep!
          || (ch.lastMutatedAtStep ?? ch.lastObservedAt) > normalized.restoredStep!,
      )
      || valuesOwnRecord(state.anchors).some(
        a =>
          (a.consumedAtStep ?? 0) > normalized.restoredStep!
          || (a.lastSuccessfulUseStep ?? 0) > normalized.restoredStep!
          || (a.processedReceiptEvents ?? []).some(ev => ev.stepIndex > normalized.restoredStep!)
          || (a.successfulUseEvents ?? []).some(ev => ev.stepIndex > normalized.restoredStep!)
          || (a.failedUseEvents ?? []).some(ev => ev.stepIndex > normalized.restoredStep!)
          || (a.transactionEvidences ?? []).some(ev => ev.stepIndex > normalized.restoredStep!)
          || a.conversions.some(c =>
            (c.usageEvents ?? []).some(ev => ev.stepIndex > normalized.restoredStep!),
          ),
      )
      || valuesOwnRecord(state.fieldConversions).some(c =>
        (c.usageEvents ?? []).some(ev => ev.stepIndex > normalized.restoredStep!),
      )
      || valuesOwnRecord(state.cycleHistory).some(rec => rec.lastStep > normalized.restoredStep!)
    )
  const epochChanged = normalized.timelineEpoch !== state.timelineEpoch

  if (!resolvedSnapshot && !epochChanged && !bookmarkMismatch && !hasFutureWorldlineMutation)
    return state

  const preservedRouteEdges = canonicalizeRouteEdgesRecord(state.routeEdges, state.channels)
  const preservedCheckpoints = cloneToNullProtoRecord(state.checkpoints, snap => ({
    ...structuredClone(snap),
    channels: cloneToNullProtoRecord(snap.channels),
    fieldConversions: cloneToNullProtoRecord(snap.fieldConversions),
    anchorUsage: cloneToNullProtoRecord(snap.anchorUsage, au => ({
      ...structuredClone(au),
      conversionUsedCounts: cloneToNullProtoRecord(au.conversionUsedCounts),
      ...(au.conversionBaselineUsedCounts
        ? { conversionBaselineUsedCounts: cloneToNullProtoRecord(au.conversionBaselineUsedCounts) }
        : {}),
      ...(au.conversionBaselineExplicit
        ? { conversionBaselineExplicit: cloneToNullProtoRecord(au.conversionBaselineExplicit) }
        : {}),
      ...(au.conversionUsageEvents
        ? { conversionUsageEvents: cloneToNullProtoRecord(au.conversionUsageEvents) }
        : {}),
    })),
    cycleHistory: cloneToNullProtoRecord(snap.cycleHistory),
  }))

  if (resolvedSnapshot) {
    const effectiveRestoreStep = normalized.restoredStep ?? resolvedSnapshot.savedAtStep
    const trimEarlierThanSnapshot = effectiveRestoreStep < resolvedSnapshot.savedAtStep
    const snapshotStageAnchors = createNullProtoRecord<VerifiedServiceAnchor>()

    for (const [anchorId, currAnchor] of entriesOwnRecord(state.anchors)) {
      const snapUsage = getOwnRecordValue(resolvedSnapshot.anchorUsage, anchorId)
      const cloned = structuredClone(currAnchor)
      if (snapUsage) {
        let restoredVerification = snapUsage.verification
        if (
          (snapUsage.verification === 'candidate' || snapUsage.verification === 'interface_verified')
          && snapUsage.successfulUses === 0
          && (
            currAnchor.verification === 'effect_verified'
            || (currAnchor.verifiedCoveredChannelIds && currAnchor.verifiedCoveredChannelIds.length > 0)
            || (currAnchor.verifiedCatalogCoveredChannelIds && currAnchor.verifiedCatalogCoveredChannelIds.length > 0)
          )
        ) {
          restoredVerification = (currAnchor.verifiedCoveredChannelIds?.length ?? 0) > 0
            ? 'effect_verified'
            : (currAnchor.conversions.length > 0 ? 'interface_verified' : 'effect_verified')
        }

        delete cloned.consumedInTimelineEpoch
        delete cloned.consumedAtStep
        delete cloned.lastSuccessfulUseEpoch
        delete cloned.lastSuccessfulUseStep
        delete cloned.lastDispatchedReceiptId
        delete cloned.processedReceiptEvents
        delete cloned.successfulUseEvents
        delete cloned.failedUseEvents
        delete cloned.transactionEvidences
        delete cloned.baselineSuccessfulUses
        delete cloned.baselineSuccessfulUsesExplicit
        delete cloned.baselineFailedUses
        delete cloned.baselineFailedUsesExplicit

        const snapReceiptEvents = snapUsage.processedReceiptEvents
          ? snapUsage.processedReceiptEvents.map(ev => structuredClone(ev))
          : undefined

        setOwnRecordValue(snapshotStageAnchors, anchorId, normalizeAnchorUseBaselines({
          ...cloned,
          verification: restoredVerification,
          successfulUses: snapUsage.successfulUses,
          failedUses: snapUsage.failedUses,
          ...(snapUsage.consumedInTimelineEpoch !== undefined
            ? { consumedInTimelineEpoch: snapUsage.consumedInTimelineEpoch }
            : {}),
          ...(snapUsage.consumedAtStep !== undefined
            ? { consumedAtStep: snapUsage.consumedAtStep }
            : {}),
          ...(snapUsage.lastSuccessfulUseEpoch !== undefined
            ? { lastSuccessfulUseEpoch: snapUsage.lastSuccessfulUseEpoch }
            : {}),
          ...(snapUsage.lastSuccessfulUseStep !== undefined
            ? { lastSuccessfulUseStep: snapUsage.lastSuccessfulUseStep }
            : {}),
          ...(snapUsage.lastDispatchedReceiptId !== undefined
            ? { lastDispatchedReceiptId: snapUsage.lastDispatchedReceiptId }
            : {}),
          ...(snapReceiptEvents && snapReceiptEvents.length > 0
            ? { processedReceiptEvents: snapReceiptEvents }
            : {}),
          ...(snapUsage.successfulUseEvents && snapUsage.successfulUseEvents.length > 0
            ? { successfulUseEvents: snapUsage.successfulUseEvents.map(ev => structuredClone(ev)) }
            : {}),
          ...(snapUsage.failedUseEvents && snapUsage.failedUseEvents.length > 0
            ? { failedUseEvents: snapUsage.failedUseEvents.map(ev => structuredClone(ev)) }
            : {}),
          ...(snapUsage.transactionEvidences && snapUsage.transactionEvidences.length > 0
            ? { transactionEvidences: snapUsage.transactionEvidences.map(ev => structuredClone(ev)) }
            : {}),
          ...(snapUsage.baselineSuccessfulUses !== undefined
            ? { baselineSuccessfulUses: snapUsage.baselineSuccessfulUses }
            : {}),
          ...(snapUsage.baselineSuccessfulUsesExplicit !== undefined
            ? { baselineSuccessfulUsesExplicit: snapUsage.baselineSuccessfulUsesExplicit }
            : {}),
          ...(snapUsage.baselineFailedUses !== undefined
            ? { baselineFailedUses: snapUsage.baselineFailedUses }
            : {}),
          ...(snapUsage.baselineFailedUsesExplicit !== undefined
            ? { baselineFailedUsesExplicit: snapUsage.baselineFailedUsesExplicit }
            : {}),
          conversions: cloned.conversions.map((c) => {
            const wasInSnapshot = hasOwnRecordKey(snapUsage.conversionUsedCounts, c.conversionId)
              || hasOwnRecordKey(snapUsage.conversionBaselineUsedCounts, c.conversionId)
              || hasOwnRecordKey(snapUsage.conversionBaselineExplicit, c.conversionId)
              || hasOwnRecordKey(snapUsage.conversionUsageEvents, c.conversionId)
            if (!wasInSnapshot) {
              return rollbackConversionWorldlineUsage(
                c,
                state.timelineEpoch,
                resolvedSnapshot.timelineEpoch,
                normalized.timelineEpoch !== state.timelineEpoch,
                effectiveRestoreStep,
              )
            }
            const snapEvents = getOwnRecordValue(snapUsage.conversionUsageEvents, c.conversionId)
            const snapCount = getOwnRecordValue(snapUsage.conversionUsedCounts, c.conversionId)
            const snapBase = getOwnRecordValue(snapUsage.conversionBaselineUsedCounts, c.conversionId)
            const rawSnapExplicit = getOwnRecordValue(snapUsage.conversionBaselineExplicit, c.conversionId)
            const snapExplicit = rawSnapExplicit ?? (snapBase !== undefined ? true : undefined)
            const convCopy = structuredClone(c)
            delete convCopy.usageEvents
            delete convCopy.baselineUsedCount
            delete convCopy.baselineExplicit
            return normalizeResourceConversionBaseline({
              ...convCopy,
              ...(c.repeatability === 'limited' || snapCount !== undefined
                ? { usedCount: snapCount ?? 0 }
                : {}),
              ...(snapBase !== undefined && (snapBase > 0 || snapExplicit === true) ? { baselineUsedCount: snapBase } : {}),
              ...(snapExplicit !== undefined ? { baselineExplicit: snapExplicit } : {}),
              ...(snapEvents ? { usageEvents: structuredClone(snapEvents) } : {}),
            })
          }),
        }))
      }
      else {
        setOwnRecordValue(
          snapshotStageAnchors,
          anchorId,
          reconcileSingleAnchorToWorldlineHorizon({
            rawAnchor: cloned,
            sourceEpoch: state.timelineEpoch,
            targetEpoch: resolvedSnapshot.timelineEpoch,
            epochChanged: normalized.timelineEpoch !== state.timelineEpoch,
            targetStep: effectiveRestoreStep,
            preserveExplicitZeroSuccessBaseline: currAnchor.baselineSuccessfulUsesExplicit === true,
            preserveExplicitZeroFailBaseline: currAnchor.baselineFailedUsesExplicit === true,
          }),
        )
      }
    }

    const reconciledAnchors = createNullProtoRecord<VerifiedServiceAnchor>()
    if (!trimEarlierThanSnapshot) {
      for (const [aId, aVal] of entriesOwnRecord(snapshotStageAnchors))
        setOwnRecordValue(reconciledAnchors, aId, aVal)
    }
    else {
      for (const [anchorId, snapAnchor] of entriesOwnRecord(snapshotStageAnchors)) {
        const snapUsage = getOwnRecordValue(resolvedSnapshot.anchorUsage, anchorId)
        setOwnRecordValue(
          reconciledAnchors,
          anchorId,
          reconcileSingleAnchorToWorldlineHorizon({
            rawAnchor: snapAnchor,
            sourceEpoch: resolvedSnapshot.timelineEpoch,
            targetEpoch: normalized.timelineEpoch,
            epochChanged: false,
            targetStep: effectiveRestoreStep,
            preserveExplicitZeroSuccessBaseline: snapAnchor.baselineSuccessfulUsesExplicit === true
              || (snapUsage?.baselineSuccessfulUses === 0 && snapUsage?.baselineSuccessfulUsesExplicit !== false),
            preserveExplicitZeroFailBaseline: snapAnchor.baselineFailedUsesExplicit === true
              || (snapUsage?.baselineFailedUses === 0 && snapUsage?.baselineFailedUsesExplicit !== false),
          }),
        )
      }
    }

    const reconciledSnapChannels = createNullProtoRecord<ResourceChannel>()
    for (const [chId, ch] of entriesOwnRecord(resolvedSnapshot.channels)) {
      const effectiveMutatedStep = Math.max(ch.lastObservedAt, ch.lastMutatedAtStep ?? ch.lastObservedAt)
      if (trimEarlierThanSnapshot && effectiveMutatedStep > effectiveRestoreStep) {
        const stripped = structuredClone(ch)
        delete stripped.estimate
        delete stripped.lastMutatedAtStep
        setOwnRecordValue(reconciledSnapChannels, chId, {
          ...stripped,
          lastObservedAt: effectiveRestoreStep,
        })
      }
      else {
        setOwnRecordValue(reconciledSnapChannels, chId, structuredClone(ch))
      }
    }

    const reconciledSnapFieldConversions = createNullProtoRecord<ResourceConversion>()
    for (const [convId, conv] of entriesOwnRecord(resolvedSnapshot.fieldConversions)) {
      setOwnRecordValue(
        reconciledSnapFieldConversions,
        convId,
        trimEarlierThanSnapshot
          ? rollbackConversionWorldlineUsage(
              conv,
              resolvedSnapshot.timelineEpoch,
              normalized.timelineEpoch,
              false,
              effectiveRestoreStep,
            )
          : structuredClone(conv),
      )
    }

    const reconciledSnapCycleHistory = createNullProtoRecord<LogisticsCycleRecord>()
    for (const [sig, rec] of entriesOwnRecord(resolvedSnapshot.cycleHistory)) {
      if (!trimEarlierThanSnapshot || rec.lastStep <= effectiveRestoreStep)
        setOwnRecordValue(reconciledSnapCycleHistory, sig, structuredClone(rec))
    }

    const restoredBookmark = resolvedSnapshot.activeBookmark
      && resolvedSnapshot.activeBookmark.timelineEpoch === normalized.timelineEpoch
      && (!trimEarlierThanSnapshot || resolvedSnapshot.activeBookmark.suspendedAtStep <= effectiveRestoreStep)
      ? structuredClone(resolvedSnapshot.activeBookmark)
      : undefined

    return {
      ...state,
      timelineEpoch: normalized.timelineEpoch,
      mode: restoredBookmark ? resolvedSnapshot.mode : 'normal',
      channels: normalizeSingleUnorderedRecordEntry(
        reconciledSnapChannels,
        'snapshot.channels',
      ),
      fieldConversions: normalizeSingleUnorderedRecordEntry(
        reconciledSnapFieldConversions,
        'snapshot.fieldConversions',
      ),
      anchors: normalizeSingleUnorderedRecordEntry(reconciledAnchors, 'state.anchors'),
      routeEdges: preservedRouteEdges,
      activeBookmark: restoredBookmark,
      targetAnchorId: restoredBookmark ? resolvedSnapshot.targetAnchorId : undefined,
      capabilityVersion: resolvedSnapshot.capabilityVersion,
      routeConditionVersion: resolvedSnapshot.routeConditionVersion,
      frontierProgressVersion: resolvedSnapshot.frontierProgressVersion,
      cycleHistory: reconciledSnapCycleHistory,
      checkpoints: preservedCheckpoints,
      lastUpdatedAtStep: effectiveRestoreStep,
    }
  }

  const targetStep = normalized.restoredStep
  const reconciledChannels = createNullProtoRecord<ResourceChannel>()
  for (const [chId, ch] of entriesOwnRecord(state.channels)) {
    const effectiveMutatedStep = Math.max(ch.lastObservedAt, ch.lastMutatedAtStep ?? ch.lastObservedAt)
    const isFutureUnconfirmed = targetStep === undefined || effectiveMutatedStep > targetStep
    if (isFutureUnconfirmed) {
      const stripped = structuredClone(ch)
      delete stripped.estimate
      delete stripped.lastMutatedAtStep
      setOwnRecordValue(reconciledChannels, chId, {
        ...stripped,
        lastObservedAt: targetStep ?? 0,
      })
    }
    else {
      setOwnRecordValue(reconciledChannels, chId, structuredClone(ch))
    }
  }

  const reconciledFieldConversions = createNullProtoRecord<ResourceConversion>()
  for (const [convId, conv] of entriesOwnRecord(state.fieldConversions)) {
    setOwnRecordValue(
      reconciledFieldConversions,
      convId,
      rollbackConversionWorldlineUsage(
        conv,
        state.timelineEpoch,
        normalized.timelineEpoch,
        epochChanged,
        targetStep,
      ),
    )
  }

  const reconciledAnchors = createNullProtoRecord<VerifiedServiceAnchor>()
  for (const [anchorId, rawAnchor] of entriesOwnRecord(state.anchors)) {
    setOwnRecordValue(
      reconciledAnchors,
      anchorId,
      reconcileSingleAnchorToWorldlineHorizon({
        rawAnchor,
        sourceEpoch: state.timelineEpoch,
        targetEpoch: normalized.timelineEpoch,
        epochChanged,
        targetStep,
        preserveExplicitZeroSuccessBaseline: rawAnchor.baselineSuccessfulUsesExplicit === true
          || (rawAnchor.baselineSuccessfulUses === 0 && rawAnchor.baselineSuccessfulUsesExplicit !== false),
        preserveExplicitZeroFailBaseline: rawAnchor.baselineFailedUsesExplicit === true
          || (rawAnchor.baselineFailedUses === 0 && rawAnchor.baselineFailedUsesExplicit !== false),
      }),
    )
  }

  return {
    ...state,
    timelineEpoch: normalized.timelineEpoch,
    mode: 'normal',
    channels: normalizeSingleUnorderedRecordEntry(reconciledChannels, 'state.channels'),
    fieldConversions: normalizeSingleUnorderedRecordEntry(reconciledFieldConversions, 'state.fieldConversions'),
    anchors: normalizeSingleUnorderedRecordEntry(reconciledAnchors, 'state.anchors'),
    routeEdges: preservedRouteEdges,
    activeBookmark: undefined,
    targetAnchorId: undefined,
    cycleHistory: createNullProtoRecord<LogisticsCycleRecord>(),
    checkpoints: preservedCheckpoints,
    lastUpdatedAtStep: targetStep ?? 0,
  }
}
