import type { AtomicSurfaceObservation, OfflineEvaluatedState } from '../contracts/surface'
import type { MetaRecoveryOutcomeGrade } from '../diagnostics/reflection/reflection-contracts'
import type { GenericEntityTableState } from '../memory/entity-table'
import type { SemanticPredicate, SemanticPredicateContext } from '../objectives/predicates'
import type {
  EpistemicCapability,
  EpistemicEscalationPermit,
  EpistemicFailedProbeSummary,
  EpistemicFalsificationReason,
  EpistemicHypothesis,
  EpistemicHypothesisStatus,
  EpistemicImpasse,
  EpistemicImpasseCategory,
  EpistemicPolicy,
  EpistemicProbeActionOp,
  EpistemicProbeContract,
  EpistemicRequest,
  EscalationLevel,
  GroundedQueryTerm,
  GroundedQueryTermOrigin,
  KnowledgeAncestorSourceKind,
  KnowledgeProvenance,
  KnowledgeProvenanceAncestor,
  KnowledgeProvenanceOrigin,
  KnowledgeVerificationProof,
  MaterializationMemoContext,
  ObservableSignal,
  OpaqueEpistemicToolReceipt,
  RegisteredObstacleAffordance,
} from './epistemic-contracts'

import * as v from 'valibot'

import { evaluateSemanticPredicate } from '../objectives/predicates'
import {
  createMaterializationMemoContext,
  createValidatedOpaqueEpistemicReceipt,
  EpistemicEscalationPermitSchema,
  EpistemicHypothesisSchema,
  EpistemicProbeActionOpSchema,
  EpistemicProbeContractSchema,
  EpistemicRequestSchema,
  fromCostMicrosToUnits,
  GroundedQueryTermSchema,
  hasBoundedRawCandidateDraftAst,
  hasBoundedRawPredicateAst,
  isStrongObservableSignal,
  isStrongVerificationPredicate,
  KnowledgeProvenanceSchema,
  KnowledgeVerificationProofSchema,
  materializeBoundedPlainData,
  materializeBoundedRawCandidateDraftAst,
  materializeBoundedRegisteredAffordanceAst,
  MAX_EPISTEMIC_HYPOTHESES,
  MAX_SAFE_PREDICATE_NODES,
  ObservableSignalSchema,
  RegisteredObstacleAffordanceSchema,
  SafeSemanticPredicateSchema,
  snapshotAndValidateEpistemicPolicy,
  toExactCostMicros,
} from './epistemic-contracts'

export const DEFAULT_TIMELINE_ID = 'tl-primary'
export const DEFAULT_MAX_ATTRIBUTION_LAG_STEPS = 4
export const DEFAULT_EPISTEMIC_BLANK_CAPTURE_CIRCUIT_THRESHOLD = 3

export const BLANK_CAPTURE_EVIDENCE_MARKERS: ReadonlySet<string> = new Set([
  'win32:capture_solid_white_blank',
  'capture_solid_white_blank',
  'capture:solid_white_blank',
  'capture:blank_frame',
  'capture_blank_frame',
])

export function isBlankCaptureEvidenceRef(ref: string): boolean {
  const norm = ref.trim().toLowerCase()
  if (!norm)
    return false
  if (BLANK_CAPTURE_EVIDENCE_MARKERS.has(norm))
    return true
  return norm.endsWith(':capture_solid_white_blank') || norm.endsWith(':capture_blank_frame')
}

export function isBlankCaptureSurfaceHash(surfaceHash: string | undefined): boolean {
  if (typeof surfaceHash !== 'string')
    return false
  return surfaceHash.trim().toLowerCase() === 'win32-000000'
}

/**
 * Generic (`I2 = 0`) blank/solid-white capture frame detector.
 * Identifies broken capture outputs via explicit driver diagnostic markers
 * (`win32:capture_solid_white_blank` / `frameMetrics.isBlankFrame`), legacy blank
 * surface hash (`win32-000000`), or pure-white zero-gradient empty frames, while
 * strictly excluding dark loading frames (`isDarkFrame === true`).
 */
export function isBlankCaptureObservation(
  observation: Pick<
    AtomicSurfaceObservation,
    'surfaceHash' | 'frameMetrics' | 'evidenceRefs' | 'visibleTextBlocks' | 'elements'
  > | undefined,
): boolean {
  if (!observation)
    return false
  const fm = observation.frameMetrics
  if (fm?.isBlankFrame === true)
    return true
  if (
    Array.isArray(observation.evidenceRefs)
    && observation.evidenceRefs.some(ref => typeof ref === 'string' && isBlankCaptureEvidenceRef(ref))
  ) {
    return true
  }
  if (fm?.isDarkFrame !== true && isBlankCaptureSurfaceHash(observation.surfaceHash))
    return true
  if (
    fm
    && fm.isDarkFrame !== true
    && typeof fm.meanLuminance === 'number'
    && Number.isFinite(fm.meanLuminance)
    && fm.meanLuminance >= 253
    && typeof fm.perceptualHash === 'string'
    && /^0+$/.test(fm.perceptualHash.trim())
    && (observation.elements?.length ?? 0) === 0
    && (observation.visibleTextBlocks?.length ?? 0) === 0
  ) {
    return true
  }
  return false
}

function deepFreezeWithVisited<T>(value: T, visited: WeakSet<object>): T {
  if (value === null || typeof value !== 'object')
    return value
  const obj = value as object
  if (visited.has(obj))
    return value
  visited.add(obj)

  if (Array.isArray(value)) {
    for (const item of value)
      deepFreezeWithVisited(item, visited)
    return Object.freeze(value)
  }

  const record = value as Record<string, unknown>
  for (const key of Object.getOwnPropertyNames(record)) {
    const desc = Object.getOwnPropertyDescriptor(record, key)
    if (desc && 'value' in desc)
      deepFreezeWithVisited(desc.value, visited)
  }

  return Object.freeze(value)
}

export function deepFreeze<T>(value: T): T {
  return deepFreezeWithVisited(value, new WeakSet<object>())
}

function materializePlainOrRethrow<T>(
  raw: T,
  fieldLabel: string,
  memoContext?: MaterializationMemoContext,
): T {
  const mat = materializeBoundedPlainData<T>(raw, {
    maxDepth: 14,
    maxArrayLength: 512,
    maxObjectKeys: 256,
    maxTotalNodes: 8_192,
    memoContext,
  })
  if (!mat.ok) {
    if (mat.didThrow)
      throw (mat.thrownValue !== undefined ? mat.thrownValue : new Error(`Accessor threw undefined while materializing ${fieldLabel}.`))
    throw new Error(`Invalid or cyclic structure in ${fieldLabel}: ${mat.reason}`)
  }
  return mat.value
}

function materializePlainStringArrayOrRethrow(
  rawArr: unknown,
  fieldLabel: string,
  memoContext: MaterializationMemoContext,
): readonly string[] {
  if (!Array.isArray(rawArr))
    throw new TypeError(`Expected ${fieldLabel} to be an array of strings.`)
  const plainArr = materializePlainOrRethrow<readonly unknown[]>(rawArr, fieldLabel, memoContext)
  if (!Array.isArray(plainArr) || !plainArr.every(item => typeof item === 'string'))
    throw new TypeError(`Expected every element of ${fieldLabel} to be a string.`)
  return plainArr as readonly string[]
}

function isValidStepInteger(step: unknown): step is number {
  return typeof step === 'number' && Number.isInteger(step) && step >= 0 && Number.isSafeInteger(step)
}

function normalizeStructuralToken(raw: string | undefined): string {
  if (!raw)
    return 'none'

  const cleaned = raw
    .normalize('NFC')
    .trim()
    .toLowerCase()
    .replace(/\s+/g, '_')
    .replace(/[^\w:.-]/g, '')

  if (cleaned)
    return cleaned

  const unicodeTrimmed = raw.normalize('NFC').trim().toLowerCase()
  return unicodeTrimmed ? `u_${computeDeterministicDigestHex(unicodeTrimmed).slice(0, 6)}` : 'none'
}

/**
 * Case- & whitespace-exact machine identifier normalizer (`P1-01` R9 `S99-111, 653-670, 5557-5639`):
 * Preserves case and internal whitespace verbatim (`"GateA" !== "gatea"`, `"Gate  A" !== "Gate A"`)
 * while normalizing Unicode to NFC and rejecting empty/whitespace-only identifiers (`""`).
 */
function normalizeExactMachineId(raw: string): string {
  const nfc = raw.normalize('NFC')
  const trimmed = nfc.trim()
  return trimmed.length === 0 ? '' : trimmed
}

function normalizeUnicodeIdentity(raw: string): string {
  return raw.normalize('NFC').trim().replace(/\s+/g, ' ').toLowerCase()
}

function normalizeUnicodeOptionalField(raw: string | undefined): string | null {
  if (raw === undefined)
    return null
  return raw.normalize('NFC').trim()
}

function normalizeCanonicalImpasseFingerprintToken(raw: string): string {
  return raw.normalize('NFC').trim()
}

export function computeDeterministicDigestHex(input: string): string {
  let h1 = 0x811C9DC5
  let h2 = 0x01000193
  for (let i = 0; i < input.length; i++) {
    const code = input.charCodeAt(i)
    h1 ^= code
    h1 = Math.imul(h1, 0x01000193)
    h2 ^= code + ((i & 0xFF) << 8)
    h2 = Math.imul(h2, 0x85EBCA6B)
  }
  const hex1 = (h1 >>> 0).toString(16).padStart(8, '0')
  const hex2 = (h2 >>> 0).toString(16).padStart(8, '0')
  return `${hex1}${hex2}`
}

export function canonicalizeJsonValue(value: unknown): string {
  if (value === null || value === undefined)
    return 'null'
  if (typeof value === 'boolean' || typeof value === 'number' || typeof value === 'string')
    return JSON.stringify(value)
  if (Array.isArray(value))
    return `[${value.map(item => canonicalizeJsonValue(item)).join(',')}]`
  if (typeof value === 'object') {
    const rec = value as Record<string, unknown>
    const keys = Object.getOwnPropertyNames(rec)
      .filter((k) => {
        if (!Object.hasOwn(rec, k))
          return false
        return rec[k] !== undefined
      })
      .sort()
    return `{${keys.map(k => `${JSON.stringify(k)}:${canonicalizeJsonValue(rec[k])}`).join(',')}}`
  }
  return 'null'
}

export interface TrustedActionableElementRecord {
  readonly ref: string
  readonly name: string
  readonly enabled: boolean
  readonly supportedOps?: readonly EpistemicProbeActionOp[]
}

export interface TrustedObservedEvidenceRecord {
  readonly evidenceId: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly stepIndex: number
  readonly surfaceHash: string
  readonly title?: string
  readonly visibleTexts: readonly string[]
  readonly uiElementLabels: readonly string[]
  readonly actionableElementNames?: readonly string[]
  readonly actionableElementRefs?: readonly string[]
  readonly actionableElements?: readonly TrustedActionableElementRecord[]
  readonly allowedKeys?: readonly string[]
  readonly hasCanvas?: boolean
  readonly obstacleContextTag?: string
  readonly isCaptureBlank?: boolean
}

export function createTrustedObservedEvidenceFromSurface(
  observation: AtomicSurfaceObservation,
  meta: {
    evidenceId?: string
    timelineId?: string
    timelineEpoch: number
    stepIndex: number
    obstacleContextTag?: string
    allowedKeys?: readonly string[]
  },
): TrustedObservedEvidenceRecord {
  // `P1-02` R10 (`S190-234`): Single-read capture of ALL `observation` and `meta` properties (and nested element fields)
  // at entry BEFORE deriving any summary arrays — preventing stateful getters on `elements`, `title`, `layerV2`,
  // `meta.allowedKeys`, or `meta.obstacleContextTag` from mutating across multiple reads!
  const rawObservationId = observation.observationId
  const rawSurfaceHash = observation.surfaceHash
  const rawTitle = observation.title
  const rawHasCanvas = observation.hasCanvas
  const rawFrameMetrics = observation.frameMetrics
  const snappedFrameMetrics = (rawFrameMetrics && typeof rawFrameMetrics === 'object')
    ? {
        isDarkFrame: rawFrameMetrics.isDarkFrame,
        isBlankFrame: rawFrameMetrics.isBlankFrame,
        meanLuminance: rawFrameMetrics.meanLuminance,
        perceptualHash: rawFrameMetrics.perceptualHash,
      }
    : undefined
  const rawObsEvidenceRefs = observation.evidenceRefs
  const snappedObsEvidenceRefs = Array.isArray(rawObsEvidenceRefs)
    ? rawObsEvidenceRefs.map(r => String(r))
    : []
  const rawLayerV2 = observation.layerV2
  const rawNarrativeDelta = (rawLayerV2 && typeof rawLayerV2 === 'object')
    ? rawLayerV2.narrativeDelta
    : undefined
  const rawVisibleTextBlocks = observation.visibleTextBlocks
  const snappedTextBlocks = Array.isArray(rawVisibleTextBlocks)
    ? rawVisibleTextBlocks.map(b => String(b.text))
    : []

  const rawElements = observation.elements
  const snappedElements = Array.isArray(rawElements)
    ? rawElements.map((el) => {
        const rawRef = el.ref
        const rawName = el.name
        const rawDescription = el.description
        const rawDisabled = el.disabled
        const rawBadgeDelta = el.containerBadgeDelta
        const snappedBadges = Array.isArray(rawBadgeDelta)
          ? rawBadgeDelta.map(item => String(item))
          : []
        return {
          ref: String(rawRef ?? '').trim(),
          name: String(rawName ?? ''),
          description: rawDescription !== undefined ? String(rawDescription) : '',
          disabled: Boolean(rawDisabled),
          badgeJoined: snappedBadges.join(' '),
        }
      })
    : []

  const rawMetaEvidenceId = meta.evidenceId
  const rawMetaTimelineId = meta.timelineId
  const rawMetaTimelineEpoch = meta.timelineEpoch
  const rawMetaStepIndex = meta.stepIndex
  const rawMetaObstacleContextTag = meta.obstacleContextTag
  const rawMetaAllowedKeys = meta.allowedKeys
  const snappedAllowedKeys = Array.isArray(rawMetaAllowedKeys)
    ? rawMetaAllowedKeys.map(k => String(k).trim()).filter(Boolean)
    : undefined

  const enabledElements = snappedElements.filter(el => !el.disabled)
  const structuredActionableElements: TrustedActionableElementRecord[] = snappedElements
    .map(el => deepFreeze({
      ref: el.ref,
      name: `${el.name} ${el.description}`.trim(),
      enabled: !el.disabled,
    }))
    .filter(el => Boolean(el.ref || el.name))

  const isCaptureBlank = isBlankCaptureObservation({
    surfaceHash: rawSurfaceHash,
    frameMetrics: snappedFrameMetrics,
    evidenceRefs: snappedObsEvidenceRefs,
    visibleTextBlocks: snappedTextBlocks.map(text => ({ region: 'screen', text })),
    elements: snappedElements.map(el => ({
      ref: el.ref,
      role: 'unknown',
      tag: 'unknown',
      name: el.name,
      disabled: el.disabled,
      bbox: { x: 0, y: 0, width: 0, height: 0 },
    })),
  })

  return deepFreeze({
    evidenceId: (rawMetaEvidenceId ?? `obs:${rawObservationId}`).trim(),
    timelineId: (rawMetaTimelineId ?? DEFAULT_TIMELINE_ID).trim(),
    timelineEpoch: rawMetaTimelineEpoch,
    stepIndex: rawMetaStepIndex,
    surfaceHash: rawSurfaceHash,
    ...(rawTitle ? { title: rawTitle } : {}),
    visibleTexts: [
      ...(rawNarrativeDelta ? [rawNarrativeDelta] : []),
      ...snappedTextBlocks,
    ],
    uiElementLabels: snappedElements
      .map(el => `${el.name} ${el.description} ${el.badgeJoined}`.trim())
      .filter(Boolean),
    actionableElementNames: enabledElements
      .map(el => `${el.name} ${el.description}`.trim())
      .filter(Boolean),
    actionableElementRefs: enabledElements
      .map(el => el.ref)
      .filter(Boolean),
    actionableElements: structuredActionableElements,
    ...(snappedAllowedKeys !== undefined ? { allowedKeys: snappedAllowedKeys } : {}),
    hasCanvas: rawHasCanvas,
    ...(rawMetaObstacleContextTag ? { obstacleContextTag: rawMetaObstacleContextTag } : {}),
    ...(isCaptureBlank ? { isCaptureBlank: true } : {}),
  })
}

function normalizeObservationTextForMatching(raw: string): string {
  return raw.replace(/\s+/g, ' ').trim().toLowerCase()
}

export function computeObservationContentDigest(record: TrustedObservedEvidenceRecord): string {
  const structuredElsBasis = (record.actionableElements ?? [])
    .map(el => `${el.ref.trim()}:${normalizeObservationTextForMatching(el.name)}:${String(el.enabled)}:${(el.supportedOps ?? []).join(',')}`)
    .join('|')
  const allowedKeysBasis = (record.allowedKeys ?? []).map(k => k.trim().toLowerCase()).filter(Boolean).join(',')
  // `P1-R13-03`: Exclude ephemeral `record.evidenceId` so identical obstacle states across consecutive frames
  // produce the same content-change digest for Gate 5 (while `computeObservationIntegrityDigest` still binds `evidenceId` + worldline).
  const basis = [
    record.surfaceHash.trim(),
    normalizeObservationTextForMatching(record.title ?? ''),
    record.visibleTexts.map(normalizeObservationTextForMatching).filter(Boolean).join('|'),
    record.uiElementLabels.map(normalizeObservationTextForMatching).filter(Boolean).join('|'),
    (record.actionableElementNames ?? []).map(normalizeObservationTextForMatching).filter(Boolean).join('|'),
    (record.actionableElementRefs ?? []).map(r => r.trim()).filter(Boolean).join('|'),
    structuredElsBasis,
    allowedKeysBasis,
    String(record.hasCanvas ?? ''),
    normalizeObservationTextForMatching(record.obstacleContextTag ?? ''),
  ].join('§')

  return `obs-digest:${computeDeterministicDigestHex(basis)}`
}

/**
 * Lossless worldline-bound integrity digest for authorized observation verification (`P1-02` R13 `S303-337, S5771-5809`):
 * - Keeps `computeObservationContentDigest` separate for content-change deduplication.
 * - Serializes EVERY field of `TrustedObservedEvidenceRecord` without case-folding, whitespace collapsing,
 *   empty-string dropping, or `|` separator joining — distinguishing `["A|B"]` vs `["A", "B"]`,
 *   `["GateA"]` vs `["gatea"]`, `["A"]` vs `["A", ""]`, optional field presence, and `(timelineId, timelineEpoch, stepIndex)`.
 */
export function computeObservationIntegrityDigest(record: TrustedObservedEvidenceRecord): string {
  const losslessBasis = JSON.stringify({
    evidenceId: record.evidenceId,
    timelineId: record.timelineId,
    timelineEpoch: record.timelineEpoch,
    stepIndex: record.stepIndex,
    surfaceHash: record.surfaceHash,
    hasTitle: Object.hasOwn(record, 'title') && record.title !== undefined,
    title: record.title ?? null,
    visibleTexts: [...record.visibleTexts],
    uiElementLabels: [...record.uiElementLabels],
    hasActionableElementNames: Object.hasOwn(record, 'actionableElementNames') && record.actionableElementNames !== undefined,
    actionableElementNames: record.actionableElementNames ? [...record.actionableElementNames] : null,
    hasActionableElementRefs: Object.hasOwn(record, 'actionableElementRefs') && record.actionableElementRefs !== undefined,
    actionableElementRefs: record.actionableElementRefs ? [...record.actionableElementRefs] : null,
    hasActionableElements: Object.hasOwn(record, 'actionableElements') && record.actionableElements !== undefined,
    actionableElements: record.actionableElements
      ? record.actionableElements.map(el => ({
          ref: el.ref,
          name: el.name,
          enabled: el.enabled,
          hasSupportedOps: Object.hasOwn(el, 'supportedOps') && el.supportedOps !== undefined,
          supportedOps: el.supportedOps ? [...el.supportedOps] : null,
        }))
      : null,
    hasAllowedKeys: Object.hasOwn(record, 'allowedKeys') && record.allowedKeys !== undefined,
    allowedKeys: record.allowedKeys ? [...record.allowedKeys] : null,
    hasCanvasPresent: Object.hasOwn(record, 'hasCanvas') && record.hasCanvas !== undefined,
    hasCanvas: record.hasCanvas ?? null,
    hasObstacleContextTag: Object.hasOwn(record, 'obstacleContextTag') && record.obstacleContextTag !== undefined,
    obstacleContextTag: record.obstacleContextTag ?? null,
    hasIsCaptureBlank: Object.hasOwn(record, 'isCaptureBlank') && record.isCaptureBlank !== undefined,
    isCaptureBlank: record.isCaptureBlank ?? null,
  })
  const laneA = computeDeterministicDigestHex(losslessBasis)
  const laneB = computeDeterministicDigestHex(`obs-lossless-v2:${losslessBasis.length}:${losslessBasis}`)
  return `obs-integrity:${laneA}${laneB}`
}

export interface CanonicalImpasseFingerprintParams {
  blockedGoalId: string
  category: EpistemicImpasseCategory
  blockedFrontierFingerprint?: string
  decisionHubId?: string
  dependencyIds?: readonly string[]
  verifiedMechanismVersion?: number | string
}

const FROZEN_SINGLE_READ_OBSERVATION_MAPS = new WeakSet<object>()

interface SingleReadObservationSnapshotOutcome {
  readonly snapshot: Readonly<Record<string, TrustedObservedEvidenceRecord>> | undefined
  readonly keyCollisionDetected: boolean
}

function cloneAndFreezeSingleObservationRecord(
  rec: TrustedObservedEvidenceRecord,
): TrustedObservedEvidenceRecord {
  const rawEvidenceId = rec.evidenceId
  const evidenceId = typeof rawEvidenceId === 'string' ? rawEvidenceId.trim() : ''
  const timelineId = rec.timelineId
  const timelineEpoch = rec.timelineEpoch
  const stepIndex = rec.stepIndex
  const surfaceHash = rec.surfaceHash
  const title = rec.title
  const rawVisibleTexts = rec.visibleTexts
  const visibleTexts = Array.isArray(rawVisibleTexts) ? [...rawVisibleTexts] : []
  const rawUiElementLabels = rec.uiElementLabels
  const uiElementLabels = Array.isArray(rawUiElementLabels) ? [...rawUiElementLabels] : []
  const rawActionableElementNames = rec.actionableElementNames
  const actionableElementNames = rawActionableElementNames !== undefined
    ? [...rawActionableElementNames]
    : undefined
  const rawActionableElementRefs = rec.actionableElementRefs
  const actionableElementRefs = rawActionableElementRefs !== undefined
    ? [...rawActionableElementRefs]
    : undefined
  const rawActionableElements = rec.actionableElements
  const actionableElements = rawActionableElements !== undefined
    ? rawActionableElements.map((el) => {
        const elRef = el.ref
        const elName = el.name
        const elEnabled = el.enabled
        const rawSupportedOps = el.supportedOps
        return deepFreeze({
          ref: elRef,
          name: elName,
          enabled: elEnabled,
          ...(rawSupportedOps !== undefined ? { supportedOps: [...rawSupportedOps] } : {}),
        })
      })
    : undefined
  const rawAllowedKeys = rec.allowedKeys
  const allowedKeys = rawAllowedKeys !== undefined ? [...rawAllowedKeys] : undefined
  const hasCanvas = rec.hasCanvas
  const obstacleContextTag = rec.obstacleContextTag
  const isCaptureBlank = rec.isCaptureBlank

  return deepFreeze({
    evidenceId,
    timelineId,
    timelineEpoch,
    stepIndex,
    surfaceHash,
    ...(title !== undefined ? { title } : {}),
    visibleTexts,
    uiElementLabels,
    ...(actionableElementNames !== undefined ? { actionableElementNames } : {}),
    ...(actionableElementRefs !== undefined ? { actionableElementRefs } : {}),
    ...(actionableElements !== undefined ? { actionableElements } : {}),
    ...(allowedKeys !== undefined ? { allowedKeys } : {}),
    ...(hasCanvas !== undefined ? { hasCanvas } : {}),
    ...(obstacleContextTag !== undefined ? { obstacleContextTag } : {}),
    ...(isCaptureBlank !== undefined ? { isCaptureBlank } : {}),
  })
}

/**
 * Captures an immutable single-read snapshot of caller-supplied `observedEvidenceById` (`P1-02` R8/R9):
 * - Reads each own key and each nested optional/array field (`allowedKeys`, `actionableElements`, `supportedOps`, etc.) AT MOST ONCE.
 * - Fails closed (`keyCollisionDetected: true, snapshot: undefined`) if two distinct keys collide after NFC + `.trim()` normalization!
 */
function captureSingleReadObservationSnapshotWithCollisionCheck(
  rawMap: Readonly<Record<string, TrustedObservedEvidenceRecord>> | undefined,
  _candidateRefs?: Iterable<string>,
): SingleReadObservationSnapshotOutcome {
  if (!rawMap || typeof rawMap !== 'object')
    return { snapshot: undefined, keyCollisionDetected: false }
  if (FROZEN_SINGLE_READ_OBSERVATION_MAPS.has(rawMap))
    return { snapshot: rawMap, keyCollisionDetected: false }

  // `P1-02` R11 (`S400-426`): Inspect ALL own string keys (`Object.getOwnPropertyNames`, including non-enumerable
  // own properties!) for NFC + `.trim()` collisions, require `Object.hasOwn(rawMap, actualKey)` (rejecting
  // prototype-inherited observations), and store the snapshot in a null-prototype dictionary (`Object.create(null)`)!
  const actualOwnKeyByCleanKey = new Map<string, string>()
  for (const ownKey of Object.getOwnPropertyNames(rawMap)) {
    const clean = ownKey.normalize('NFC').trim()
    if (!clean)
      return { snapshot: undefined, keyCollisionDetected: true }
    const existingActual = actualOwnKeyByCleanKey.get(clean)
    if (existingActual !== undefined && existingActual !== ownKey)
      return { snapshot: undefined, keyCollisionDetected: true }
    actualOwnKeyByCleanKey.set(clean, ownKey)
  }

  const snapshot: Record<string, TrustedObservedEvidenceRecord> = Object.create(null)
  for (const [cleanKey, actualKey] of actualOwnKeyByCleanKey.entries()) {
    if (!Object.hasOwn(rawMap, actualKey))
      continue
    const rawRec = rawMap[actualKey]
    if (!rawRec || typeof rawRec !== 'object')
      continue
    snapshot[cleanKey] = cloneAndFreezeSingleObservationRecord(rawRec)
  }

  const frozen = deepFreeze(snapshot)
  FROZEN_SINGLE_READ_OBSERVATION_MAPS.add(frozen)
  return { snapshot: frozen, keyCollisionDetected: false }
}

function captureSingleReadObservationSnapshot(
  rawMap: Readonly<Record<string, TrustedObservedEvidenceRecord>> | undefined,
  candidateRefs?: Iterable<string>,
): Readonly<Record<string, TrustedObservedEvidenceRecord>> | undefined {
  const res = captureSingleReadObservationSnapshotWithCollisionCheck(rawMap, candidateRefs)
  return res.keyCollisionDetected ? undefined : res.snapshot
}

export function computeCanonicalImpasseFingerprint(
  params: CanonicalImpasseFingerprintParams,
): string {
  const goalExact = normalizeExactMachineId(params.blockedGoalId ?? '')
  const categoryNorm = normalizeUnicodeIdentity(params.category ?? '')
  const frontierNorm = normalizeUnicodeOptionalField(params.blockedFrontierFingerprint)
  const hubNorm = normalizeUnicodeOptionalField(params.decisionHubId)
  const depsNorm = params.dependencyIds === undefined
    ? null
    : params.dependencyIds
        .map(d => normalizeExactMachineId(d))
        .filter(Boolean)
        .sort()
  const versionNorm = params.verifiedMechanismVersion === undefined
    ? null
    : String(params.verifiedMechanismVersion).normalize('NFC').trim()

  // Structured Unicode- & case/whitespace-exact machine basis (`P1-01` R8/R9):
  // Distinguishes `"GateA"` vs `"gatea"`, `"Gate  A"` vs `"Gate A"`, `"东门"` vs `"西门"`, and `null` vs `""`.
  const structuredBasis = JSON.stringify([
    goalExact,
    categoryNorm,
    frontierNorm,
    hubNorm,
    depsNorm,
    versionNorm,
  ])

  const goalSlug = normalizeStructuralToken(params.blockedGoalId)
  const categorySlug = normalizeStructuralToken(params.category)
  return `impasse:${goalSlug}:${categorySlug}:${computeDeterministicDigestHex(structuredBasis)}`
}

export interface RecordedImpasseEscalation {
  readonly incidentId: string
  readonly semanticFingerprint: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly evidenceRefsSnapshot: readonly string[]
  readonly observationContentDigests: readonly string[]
  readonly escalatedAtStep: number
}

export type ActiveLogisticsPreemptionState
  = | 'normal'
    | 'conserve_and_seek_anchor'
    | 'return_to_service'
    | 'service_interaction'
    | 'resume_frontier'
    | 'emergency_survival'

export interface LocalProbeAttemptRecord {
  readonly attemptId?: string
  readonly probeSignature: string
  readonly affordanceId?: string
  readonly targetObstacleId: string
  readonly timelineId?: string
  readonly timelineEpoch?: number
  readonly stepIndex: number
  readonly outcome: 'contradicted' | 'no_effect' | 'rejected' | 'safe_inspection'
  readonly evidenceRef?: string
}

export interface EpistemicEscalationInput {
  stepIndex: number
  timelineId?: string
  timelineEpoch: number
  policy: EpistemicPolicy
  blockedGoalId: string
  isGoalBlocked: boolean
  category: EpistemicImpasseCategory
  unresolvedQuestion: string
  evidenceRefs: readonly string[]
  authorizedFilmstripRefs?: readonly string[]
  observedEvidenceById?: Readonly<Record<string, TrustedObservedEvidenceRecord>>
  blockedFrontierFingerprint?: string
  decisionHubId?: string
  dependencyIds?: readonly string[]
  verifiedMechanismVersion?: number | string
  distinctLocalProbes: number
  minDistinctLocalProbes?: number
  contradictedPredictions: number
  localAffordableActionsExhausted: boolean
  availableLocalAffordanceIds?: readonly string[]
  attemptedLocalProbes?: readonly LocalProbeAttemptRecord[]
  authoritativeRecoveryEvents?: readonly AuthoritativeRecoveryEventRecord[]
  registeredAffordances?: readonly RegisteredObstacleAffordance[]
  minimumSafeInspectionCompleted?: boolean
  consecutiveNoEffectSteps?: number
  recoveryEventIds?: readonly string[]
  mrsRecoveryGrades?: readonly MetaRecoveryOutcomeGrade[]
  localMrsExhausted?: boolean
  highIrreversibleRisk?: boolean
  requiresVisualConsultation?: boolean
  hasMentorAdapter?: boolean
  activeLogisticsMode?: ActiveLogisticsPreemptionState
  isEmergencySurvival?: boolean
  isLockedResupplyOrRetreat?: boolean
  isTerminalRecoveryActive?: boolean
  isDarkFrame?: boolean
  isCaptureBlank?: boolean
  consecutiveBlankCaptureSteps?: number
  blankCaptureCircuitThreshold?: number
  isLoadingTransition?: boolean
  hasTransientModelFormatError?: boolean
  hasTransientDriverError?: boolean
  remainingRouteCostDecreasing?: boolean
  hasActiveProgressLease?: boolean
  routeDistanceHistory?: readonly number[]
  estimatedSuccessProbability?: number
  estimatedAvoidedFailureCost?: number
  estimatedQueryCost?: number
  estimatedVerificationCost?: number
  campaignRequestsUsed?: number
  campaignCostMicrosUsed?: number
  inFlightSemanticFingerprints?: ReadonlySet<string> | readonly string[]
  inFlightRequestCount?: number
  existingHypotheses?: readonly EpistemicHypothesis[]
  hypothesisFingerprints?: Readonly<Record<string, string>>
  priorEscalations?: readonly RecordedImpasseEscalation[]
}

export type EpistemicEscalationRejectionReason
  = | 'invalid_step_clock'
    | 'invalid_epistemic_policy'
    | 'preempted_by_survival_or_resupply'
    | 'capture_blank_circuit_open'
    | 'transient_loading_or_dark_frame'
    | 'transient_contract_or_format_failure'
    | 'steady_route_progress'
    | 'single_step_micro_retry'
    | 'epistemic_policy_off'
    | 'not_blocked'
    | 'missing_concrete_knowledge_gap'
    | 'missing_trusted_observations'
    | 'local_mrs_not_exhausted'
    | 'non_positive_voi'
    | 'max_concurrent_requests_reached'
    | 'epistemic_budget_exhausted'
    | 'duplicate_inflight_incident'
    | 'untested_or_active_hypothesis_exists'
    | 'escalation_cooldown_active'
    | 'duplicate_incident_without_new_evidence'
    | 'no_epistemic_capability_available'

export interface EpistemicEscalationDecision {
  readonly authorized: boolean
  readonly level: EscalationLevel
  readonly selectedCapability?: EpistemicCapability
  readonly degradedFrom?: EscalationLevel
  readonly voiScore: number
  readonly estimatedQueryCost: number
  readonly reservedCostMicros: number
  readonly semanticFingerprint: string
  readonly authorizationTicketId?: string
  readonly incident?: EpistemicImpasse
  readonly rejectionReason?: EpistemicEscalationRejectionReason
}

function isRouteDistanceSteadilyDecreasing(history: readonly number[] | undefined): boolean {
  if (!history || history.length < 3)
    return false

  const recent = history.slice(-4)
  if (recent.some(val => typeof val !== 'number' || !Number.isFinite(val)))
    return false

  let strictlyDecreasedCount = 0
  for (let i = 1; i < recent.length; i++) {
    if (recent[i]! > recent[i - 1]!)
      return false
    if (recent[i]! < recent[i - 1]!)
      strictlyDecreasedCount += 1
  }

  return strictlyDecreasedCount >= 2 && recent[recent.length - 1]! < recent[0]!
}

function extractObstacleAnchorTokens(blockedGoalId: string, blockedFrontierFingerprint?: string): string[] {
  const stopWords = new Set(['goal', 'open', 'unlock', 'solve', 'reach', 'clear', 'scene', 'room', 'none', 'step'])
  const rawParts = `${blockedGoalId} ${blockedFrontierFingerprint ?? ''}`
    .toLowerCase()
    .split(/[^a-z0-9\u4E00-\u9FFF]+/)
    .filter(tok => tok.length >= 3 && !stopWords.has(tok))
  return [...new Set(rawParts)]
}

/**
 * Verifies that an observation genuinely pertains to the current blocked obstacle (`P1-01` `S:311-325`):
 * - If `obstacleContextTag` is set, it MUST match `blockedGoalId` or `blockedFrontierFingerprint`
 *   (an explicit tag for a *different* goal/obstacle is strictly rejected!).
 * - If `obstacleContextTag` is omitted, visible text or UI labels must lexically match at least
 *   one anchor token of the blocked obstacle (never accepting arbitrary unrelated screens).
 */
export function doesObservationRelateToObstacle(
  rec: TrustedObservedEvidenceRecord,
  blockedGoalId: string,
  blockedFrontierFingerprint?: string,
): boolean {
  const cleanGoal = normalizeExactMachineId(blockedGoalId)
  const cleanFrontier = blockedFrontierFingerprint !== undefined
    ? normalizeExactMachineId(blockedFrontierFingerprint)
    : undefined

  if (rec.obstacleContextTag !== undefined && rec.obstacleContextTag.trim().length > 0) {
    const tag = normalizeExactMachineId(rec.obstacleContextTag)
    return tag === cleanGoal || (cleanFrontier !== undefined && cleanFrontier.length > 0 && tag === cleanFrontier)
  }

  const anchors = extractObstacleAnchorTokens(blockedGoalId, blockedFrontierFingerprint)
  if (anchors.length === 0)
    return false

  const normalizeCompact = (s: string) => s.toLowerCase().replace(/[^a-z0-9\u4E00-\u9FFF]+/g, '')
  const haystackCompact = normalizeCompact([
    ...rec.visibleTexts,
    ...rec.uiElementLabels,
  ].join(' '))

  return anchors.some(anchor => haystackCompact.includes(anchor))
}

function computeLocalProbeAttemptDigest(attempt: LocalProbeAttemptRecord, defaultTlId: string, defaultEpoch: number): string {
  return computeDeterministicDigestHex(canonicalizeJsonValue({
    attemptId: (attempt.attemptId ?? '').trim(),
    probeSignature: attempt.probeSignature.trim(),
    affordanceId: attempt.affordanceId?.trim() ?? null,
    targetObstacleId: normalizeExactMachineId(attempt.targetObstacleId),
    timelineId: (attempt.timelineId ?? defaultTlId).trim() || defaultTlId,
    timelineEpoch: attempt.timelineEpoch ?? defaultEpoch,
    stepIndex: attempt.stepIndex,
    outcome: attempt.outcome,
    evidenceRef: attempt.evidenceRef?.trim() ?? null,
  }))
}

function extractVerifiedLocalAttemptsForObstacle(
  input: EpistemicEscalationInput,
  timelineId: string,
  semanticFingerprint: string,
): {
  readonly hasConflictingAttemptIds: boolean
  readonly relevantAttempts: readonly LocalProbeAttemptRecord[]
  readonly distinctFailedSignatures: ReadonlySet<string>
  readonly contradictedCount: number
  readonly hasVerifiedSafeInspection: boolean
  readonly authoritativeRecoveryGrades: readonly MetaRecoveryOutcomeGrade[]
  readonly authoritativeRecoveryEventIds: readonly string[]
} {
  const exactGoalId = normalizeExactMachineId(input.blockedGoalId)
  const exactFrontierId = input.blockedFrontierFingerprint !== undefined
    ? normalizeExactMachineId(input.blockedFrontierFingerprint)
    : undefined

  // Deduplicate by immutable `attemptId`; reject records lacking `attemptId` or carrying conflicting duplicate `attemptId`s (`P1-01`)!
  const dedupedById = new Map<string, { record: LocalProbeAttemptRecord, digest: string }>()
  let hasConflictingAttemptIds = false

  for (const attempt of input.attemptedLocalProbes ?? []) {
    const cleanId = (attempt.attemptId ?? '').trim()
    if (!cleanId)
      continue
    const digest = computeLocalProbeAttemptDigest(attempt, timelineId, input.timelineEpoch)
    const prev = dedupedById.get(cleanId)
    if (prev) {
      if (prev.digest !== digest) {
        hasConflictingAttemptIds = true
      }
      continue
    }
    dedupedById.set(cleanId, { record: attempt, digest })
  }

  const relevantAttempts = [...dedupedById.values()]
    .map(entry => entry.record)
    .filter((attempt) => {
      const attemptTl = (attempt.timelineId ?? timelineId).trim() || timelineId
      const attemptEpoch = attempt.timelineEpoch ?? input.timelineEpoch
      if (attemptTl !== timelineId || attemptEpoch !== input.timelineEpoch)
        return false
      if (!isValidStepInteger(attempt.stepIndex) || attempt.stepIndex > input.stepIndex)
        return false

      const sig = attempt.probeSignature.trim()
      const target = normalizeExactMachineId(attempt.targetObstacleId)
      if (!sig || !target)
        return false
      if (target !== exactGoalId && (exactFrontierId === undefined || target !== exactFrontierId))
        return false

      if (attempt.evidenceRef !== undefined) {
        const ref = attempt.evidenceRef.trim()
        const obs = input.observedEvidenceById?.[ref]
        if (
          !obs
          || obs.evidenceId.trim() !== ref
          || obs.timelineId !== timelineId
          || obs.timelineEpoch !== input.timelineEpoch
          || obs.stepIndex > input.stepIndex
        ) {
          return false
        }
      }

      return (
        attempt.outcome === 'contradicted'
        || attempt.outcome === 'no_effect'
        || attempt.outcome === 'rejected'
        || attempt.outcome === 'safe_inspection'
      )
    })

  const failedAttempts = relevantAttempts.filter(
    a => a.outcome === 'contradicted' || a.outcome === 'no_effect' || a.outcome === 'rejected',
  )
  const distinctFailedSignatures = new Set(failedAttempts.map(a => a.probeSignature.trim()).filter(Boolean))
  const contradictedCount = failedAttempts.filter(a => a.outcome === 'contradicted').length
  // `P1-01` `S:466`: High-risk safe inspection MUST come from an actual `outcome === 'safe_inspection'` record!
  const hasVerifiedSafeInspection = relevantAttempts.some(a => a.outcome === 'safe_inspection')

  // `P1-01` R9 (`S653-670`): Strict case- & whitespace-exact machine `blockedGoalId` equality (`"GateA" !== "gatea"`,
  // `"Gate  A" !== "Gate A"`, NO frontier substitute!) AND exact canonicalized `impasseFingerprint === semanticFingerprint`!
  const canonicalTargetFp = normalizeCanonicalImpasseFingerprintToken(semanticFingerprint)
  const matchedRecoveryEvents = (input.authoritativeRecoveryEvents ?? [])
    .filter((ev) => {
      const evTl = (ev.timelineId ?? timelineId).trim() || timelineId
      if (evTl !== timelineId || ev.timelineEpoch !== input.timelineEpoch)
        return false
      if (!isValidStepInteger(ev.stepIndex) || ev.stepIndex > input.stepIndex)
        return false
      if (normalizeExactMachineId(ev.blockedGoalId) !== exactGoalId)
        return false
      return normalizeCanonicalImpasseFingerprintToken(ev.impasseFingerprint) === canonicalTargetFp
    })

  const authoritativeRecoveryGrades = matchedRecoveryEvents.map(ev => ev.grade)
  const authoritativeRecoveryEventIds = [...new Set(matchedRecoveryEvents.map(ev => ev.eventId.trim()).filter(Boolean))]

  return {
    hasConflictingAttemptIds,
    relevantAttempts,
    distinctFailedSignatures,
    contradictedCount,
    hasVerifiedSafeInspection,
    authoritativeRecoveryGrades,
    authoritativeRecoveryEventIds,
  }
}

/**
 * Authoritative local exploration & MRS exhaustion verifier (`P1-01`):
 * Derives tried probes, distinct probe signatures, contradicted predictions, untried
 * local affordances, and MRS recovery grades strictly from authoritative ledger records on the
 * active timeline. Summary counters (`distinctLocalProbes`, `contradictedPredictions`, `mrsRecoveryGrades`,
 * `localMrsExhausted`) can only cross-check and can NEVER authorize escalation when authoritative records are absent!
 */
function verifyLocalExplorationExhaustion(
  input: EpistemicEscalationInput,
  minDistinctProbes: number,
  derived: ReturnType<typeof extractVerifiedLocalAttemptsForObstacle>,
): boolean {
  if (derived.hasConflictingAttemptIds)
    return false

  if (!input.localAffordableActionsExhausted)
    return false

  if (
    !Number.isSafeInteger(input.distinctLocalProbes)
    || input.distinctLocalProbes < 0
    || !Number.isSafeInteger(input.contradictedPredictions)
    || input.contradictedPredictions < 0
  ) {
    return false
  }

  const callerMrsGrades = input.mrsRecoveryGrades ?? []
  const authMrsGrades = derived.authoritativeRecoveryGrades
  // If EITHER authoritative recovery ledger OR caller cross-check reports `R2`/`R3` progress, do NOT escalate!
  if (
    authMrsGrades.some(g => g === 'R2' || g === 'R3')
    || callerMrsGrades.some(g => g === 'R2' || g === 'R3')
  ) {
    return false
  }

  if (derived.distinctFailedSignatures.size < minDistinctProbes)
    return false

  if (input.distinctLocalProbes < minDistinctProbes)
    return false

  if (input.availableLocalAffordanceIds && input.availableLocalAffordanceIds.length > 0) {
    const triedAffordances = new Set(
      derived.relevantAttempts
        .filter(a => a.outcome === 'contradicted' || a.outcome === 'no_effect' || a.outcome === 'rejected')
        .map(a => a.affordanceId?.trim())
        .filter((id): id is string => Boolean(id)),
    )
    const allAffordancesTried = input.availableLocalAffordanceIds.every(id => triedAffordances.has(id.trim()))
    if (!allAffordancesTried)
      return false
  }

  // `P1-01` `S:491-517`: MRS recovery exhaustion can ONLY be proven by `authoritativeRecoveryEvents` (never unverified caller booleans/grades alone!)
  const authoritativeMrsFailedRecovery = authMrsGrades.length > 0 && authMrsGrades.every(g => g === 'R0' || g === 'R1')
  return derived.contradictedCount >= minDistinctProbes
    || (authoritativeMrsFailedRecovery && derived.contradictedCount >= 1)
}

function snapshotSingleReadRegisteredAffordances(
  rawRegisteredAffordances: readonly RegisteredObstacleAffordance[] | undefined,
): readonly RegisteredObstacleAffordance[] | undefined {
  if (rawRegisteredAffordances === undefined)
    return undefined
  if (!Array.isArray(rawRegisteredAffordances))
    return []

  // `P1-04` R12/R13 (`S8165-8175, C884-896`): Explicitly materialize EVERY contract & affordance field ONCE
  // with `materializeBoundedRegisteredAffordanceAst` (`requireOwnPreconditions: true` — rejecting missing or prototype-inherited `preconditions`!).
  const len = rawRegisteredAffordances.length
  const out: RegisteredObstacleAffordance[] = []
  for (let i = 0; i < len; i++) {
    const mat = materializeBoundedRegisteredAffordanceAst(rawRegisteredAffordances[i])
    if (!mat.ok) {
      if (mat.didThrow)
        throw (mat.thrownValue !== undefined ? mat.thrownValue : new Error('Registered affordance accessor threw undefined.'))
      continue
    }
    const parsed = v.safeParse(RegisteredObstacleAffordanceSchema, {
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
    })
    if (parsed.success)
      out.push(deepFreeze(parsed.output))
  }
  return deepFreeze(out)
}

interface CapturedSingleReadEscalationInput {
  readonly policyCheck: ReturnType<typeof snapshotAndValidateEpistemicPolicy>
  readonly obsSnapshotOutcome: SingleReadObservationSnapshotOutcome
  readonly callerProbesSnapshot: readonly LocalProbeAttemptRecord[] | undefined
  readonly callerAffordancesSnapshot: readonly RegisteredObstacleAffordance[] | undefined
  readonly inputWithoutPolicyAndObs: Omit<
    EpistemicEscalationInput,
    'policy' | 'observedEvidenceById' | 'registeredAffordances' | 'attemptedLocalProbes'
  >
}

/**
 * Explicit single-read security & escalation contract snapshotter (`P0-01-B`, `P1-01`, `P1-04` R12/R13):
 * - **IMMEDIATELY** captures and materializes `full.policy` (`snapshotAndValidateEpistemicPolicy`) FIRST —
 *   BEFORE reading `stepIndex`, `blockedGoalId`, `observedEvidenceById`, or ANY other caller getter (`P0-01-B` R13 `S927-1000`)!
 * - Explicitly reads EVERY escalation field by property name ONCE (never relying on `Object.keys()`).
 */
function captureSingleReadEscalationFields(
  rawInput: EpistemicEscalationInput | SupervisorEscalationInput,
  extraCandidateObsRefs?: readonly string[],
  preCapturedPolicyCheck?: ReturnType<typeof snapshotAndValidateEpistemicPolicy>,
): CapturedSingleReadEscalationInput {
  const full = rawInput as Partial<EpistemicEscalationInput>
  const policyCheck = preCapturedPolicyCheck ?? snapshotAndValidateEpistemicPolicy(full.policy)
  const stepIndex = full.stepIndex as number
  const timelineId = full.timelineId
  const timelineEpoch = (full.timelineEpoch ?? 1) as number
  const blockedGoalId = full.blockedGoalId as string
  const isGoalBlocked = full.isGoalBlocked as boolean
  const category = full.category as EpistemicImpasseCategory
  const unresolvedQuestion = full.unresolvedQuestion as string
  const rawEvidenceRefs = full.evidenceRefs
  const evidenceRefs = Array.isArray(rawEvidenceRefs) ? [...rawEvidenceRefs] : []
  const rawAuthorizedFilmstripRefs = full.authorizedFilmstripRefs
  const authorizedFilmstripRefs = Array.isArray(rawAuthorizedFilmstripRefs) ? [...rawAuthorizedFilmstripRefs] : undefined
  const rawObservedEvidenceById = full.observedEvidenceById
  const blockedFrontierFingerprint = full.blockedFrontierFingerprint
  const decisionHubId = full.decisionHubId
  const rawDependencyIds = full.dependencyIds
  const dependencyIds = Array.isArray(rawDependencyIds) ? [...rawDependencyIds] : undefined
  const verifiedMechanismVersion = full.verifiedMechanismVersion
  const distinctLocalProbes = full.distinctLocalProbes as number
  const minDistinctLocalProbes = full.minDistinctLocalProbes
  const contradictedPredictions = full.contradictedPredictions as number
  const localAffordableActionsExhausted = full.localAffordableActionsExhausted as boolean
  const rawAvailableAffIds = full.availableLocalAffordanceIds
  const availableLocalAffordanceIds = Array.isArray(rawAvailableAffIds) ? [...rawAvailableAffIds] : undefined
  const rawAttemptedProbes = full.attemptedLocalProbes
  const rawAuthoritativeRecoveryEvents = full.authoritativeRecoveryEvents
  const authoritativeRecoveryEvents = Array.isArray(rawAuthoritativeRecoveryEvents) ? [...rawAuthoritativeRecoveryEvents] : undefined
  const rawRegisteredAffordances = full.registeredAffordances
  const minimumSafeInspectionCompleted = full.minimumSafeInspectionCompleted
  const consecutiveNoEffectSteps = full.consecutiveNoEffectSteps
  const rawRecoveryEventIds = full.recoveryEventIds
  const recoveryEventIds = Array.isArray(rawRecoveryEventIds) ? [...rawRecoveryEventIds] : undefined
  const rawMrsGrades = full.mrsRecoveryGrades
  const mrsRecoveryGrades = Array.isArray(rawMrsGrades) ? [...rawMrsGrades] : undefined
  const localMrsExhausted = full.localMrsExhausted
  const highIrreversibleRisk = full.highIrreversibleRisk
  const requiresVisualConsultation = full.requiresVisualConsultation
  const hasMentorAdapter = full.hasMentorAdapter
  const activeLogisticsMode = full.activeLogisticsMode
  const isEmergencySurvival = full.isEmergencySurvival
  const isLockedResupplyOrRetreat = full.isLockedResupplyOrRetreat
  const isTerminalRecoveryActive = full.isTerminalRecoveryActive
  const isDarkFrame = full.isDarkFrame
  const isCaptureBlank = full.isCaptureBlank
  const consecutiveBlankCaptureSteps = full.consecutiveBlankCaptureSteps
  const blankCaptureCircuitThreshold = full.blankCaptureCircuitThreshold
  const isLoadingTransition = full.isLoadingTransition
  const hasTransientModelFormatError = full.hasTransientModelFormatError
  const hasTransientDriverError = full.hasTransientDriverError
  const remainingRouteCostDecreasing = full.remainingRouteCostDecreasing
  const hasActiveProgressLease = full.hasActiveProgressLease
  const rawRouteHistory = full.routeDistanceHistory
  const routeDistanceHistory = Array.isArray(rawRouteHistory) ? [...rawRouteHistory] : undefined
  const estimatedSuccessProbability = full.estimatedSuccessProbability
  const estimatedAvoidedFailureCost = full.estimatedAvoidedFailureCost
  const estimatedQueryCost = full.estimatedQueryCost
  const estimatedVerificationCost = full.estimatedVerificationCost
  const campaignRequestsUsed = full.campaignRequestsUsed
  const campaignCostMicrosUsed = full.campaignCostMicrosUsed
  const rawInFlightFps = full.inFlightSemanticFingerprints
  const inFlightSemanticFingerprints = rawInFlightFps instanceof Set
    ? new Set(rawInFlightFps)
    : (Array.isArray(rawInFlightFps) ? [...rawInFlightFps] : undefined)
  const inFlightRequestCount = full.inFlightRequestCount
  const rawExistingHyps = full.existingHypotheses
  const existingHypotheses = Array.isArray(rawExistingHyps) ? [...rawExistingHyps] : undefined
  const rawHypFps = full.hypothesisFingerprints
  const hypothesisFingerprints = rawHypFps ? { ...rawHypFps } : undefined
  const rawPriorEscalations = full.priorEscalations
  const priorEscalations = Array.isArray(rawPriorEscalations) ? [...rawPriorEscalations] : undefined

  const callerProbesSnapshot = Array.isArray(rawAttemptedProbes)
    ? rawAttemptedProbes.map((p) => {
        const attemptId = p.attemptId
        const probeSignature = p.probeSignature
        const affordanceId = p.affordanceId
        const targetObstacleId = p.targetObstacleId
        const pTl = p.timelineId
        const pEp = p.timelineEpoch
        const pStep = p.stepIndex
        const outcome = p.outcome
        const evidenceRef = p.evidenceRef
        return {
          ...(attemptId !== undefined ? { attemptId } : {}),
          probeSignature,
          ...(affordanceId !== undefined ? { affordanceId } : {}),
          targetObstacleId,
          ...(pTl !== undefined ? { timelineId: pTl } : {}),
          ...(pEp !== undefined ? { timelineEpoch: pEp } : {}),
          stepIndex: pStep,
          outcome,
          ...(evidenceRef !== undefined ? { evidenceRef } : {}),
        }
      })
    : undefined

  const callerAffordancesSnapshot = snapshotSingleReadRegisteredAffordances(rawRegisteredAffordances)

  const obsSnapshotOutcome = captureSingleReadObservationSnapshotWithCollisionCheck(
    rawObservedEvidenceById,
    [
      ...evidenceRefs,
      ...(authorizedFilmstripRefs ?? []),
      ...(callerProbesSnapshot ?? []).map(p => p.evidenceRef ?? ''),
      ...(extraCandidateObsRefs ?? []),
    ],
  )

  return {
    policyCheck,
    obsSnapshotOutcome,
    callerProbesSnapshot,
    callerAffordancesSnapshot,
    inputWithoutPolicyAndObs: {
      stepIndex,
      ...(timelineId !== undefined ? { timelineId } : {}),
      timelineEpoch,
      blockedGoalId,
      isGoalBlocked,
      category,
      unresolvedQuestion,
      evidenceRefs,
      ...(authorizedFilmstripRefs !== undefined ? { authorizedFilmstripRefs } : {}),
      ...(blockedFrontierFingerprint !== undefined ? { blockedFrontierFingerprint } : {}),
      ...(decisionHubId !== undefined ? { decisionHubId } : {}),
      ...(dependencyIds !== undefined ? { dependencyIds } : {}),
      ...(verifiedMechanismVersion !== undefined ? { verifiedMechanismVersion } : {}),
      distinctLocalProbes,
      ...(minDistinctLocalProbes !== undefined ? { minDistinctLocalProbes } : {}),
      contradictedPredictions,
      localAffordableActionsExhausted,
      ...(availableLocalAffordanceIds !== undefined ? { availableLocalAffordanceIds } : {}),
      ...(authoritativeRecoveryEvents !== undefined ? { authoritativeRecoveryEvents } : {}),
      ...(minimumSafeInspectionCompleted !== undefined ? { minimumSafeInspectionCompleted } : {}),
      ...(consecutiveNoEffectSteps !== undefined ? { consecutiveNoEffectSteps } : {}),
      ...(recoveryEventIds !== undefined ? { recoveryEventIds } : {}),
      ...(mrsRecoveryGrades !== undefined ? { mrsRecoveryGrades } : {}),
      ...(localMrsExhausted !== undefined ? { localMrsExhausted } : {}),
      ...(highIrreversibleRisk !== undefined ? { highIrreversibleRisk } : {}),
      ...(requiresVisualConsultation !== undefined ? { requiresVisualConsultation } : {}),
      ...(hasMentorAdapter !== undefined ? { hasMentorAdapter } : {}),
      ...(activeLogisticsMode !== undefined ? { activeLogisticsMode } : {}),
      ...(isEmergencySurvival !== undefined ? { isEmergencySurvival } : {}),
      ...(isLockedResupplyOrRetreat !== undefined ? { isLockedResupplyOrRetreat } : {}),
      ...(isTerminalRecoveryActive !== undefined ? { isTerminalRecoveryActive } : {}),
      ...(isDarkFrame !== undefined ? { isDarkFrame } : {}),
      ...(isCaptureBlank !== undefined ? { isCaptureBlank } : {}),
      ...(consecutiveBlankCaptureSteps !== undefined ? { consecutiveBlankCaptureSteps } : {}),
      ...(blankCaptureCircuitThreshold !== undefined ? { blankCaptureCircuitThreshold } : {}),
      ...(isLoadingTransition !== undefined ? { isLoadingTransition } : {}),
      ...(hasTransientModelFormatError !== undefined ? { hasTransientModelFormatError } : {}),
      ...(hasTransientDriverError !== undefined ? { hasTransientDriverError } : {}),
      ...(remainingRouteCostDecreasing !== undefined ? { remainingRouteCostDecreasing } : {}),
      ...(hasActiveProgressLease !== undefined ? { hasActiveProgressLease } : {}),
      ...(routeDistanceHistory !== undefined ? { routeDistanceHistory } : {}),
      ...(estimatedSuccessProbability !== undefined ? { estimatedSuccessProbability } : {}),
      ...(estimatedAvoidedFailureCost !== undefined ? { estimatedAvoidedFailureCost } : {}),
      ...(estimatedQueryCost !== undefined ? { estimatedQueryCost } : {}),
      ...(estimatedVerificationCost !== undefined ? { estimatedVerificationCost } : {}),
      ...(campaignRequestsUsed !== undefined ? { campaignRequestsUsed } : {}),
      ...(campaignCostMicrosUsed !== undefined ? { campaignCostMicrosUsed } : {}),
      ...(inFlightSemanticFingerprints !== undefined ? { inFlightSemanticFingerprints } : {}),
      ...(inFlightRequestCount !== undefined ? { inFlightRequestCount } : {}),
      ...(existingHypotheses !== undefined ? { existingHypotheses } : {}),
      ...(hypothesisFingerprints !== undefined ? { hypothesisFingerprints } : {}),
      ...(priorEscalations !== undefined ? { priorEscalations } : {}),
    },
  }
}

function isHypothesisExpiredAtStep(
  hypothesis: Pick<EpistemicHypothesis, 'status' | 'expiresAtStep'>,
  currentStep: number,
): boolean {
  if (hypothesis.status === 'verified' || hypothesis.status === 'falsified')
    return false
  if (hypothesis.status === 'expired')
    return true
  return currentStep > hypothesis.expiresAtStep
}

function isHypothesisBlockingEscalationAtStep(
  hypothesis: Pick<EpistemicHypothesis, 'status' | 'expiresAtStep'>,
  currentStep: number,
): boolean {
  if (hypothesis.status === 'verified')
    return true
  if (
    hypothesis.status !== 'quarantined'
    && hypothesis.status !== 'testing'
    && hypothesis.status !== 'supported'
  ) {
    return false
  }
  return !isHypothesisExpiredAtStep(hypothesis, currentStep)
}

function isTrustedObservedEvidenceBlank(rec: TrustedObservedEvidenceRecord): boolean {
  return rec.isCaptureBlank === true || isBlankCaptureSurfaceHash(rec.surfaceHash)
}

function countTrailingConsecutiveBlankObservationSteps(
  observedById: Readonly<Record<string, TrustedObservedEvidenceRecord>> | undefined,
  timelineId: string,
  timelineEpoch: number,
): number {
  if (!observedById)
    return 0
  const stepBlankStatus = new Map<number, boolean>()
  for (const rec of Object.values(observedById)) {
    if (!rec || rec.timelineId !== timelineId || rec.timelineEpoch !== timelineEpoch)
      continue
    if (!isValidStepInteger(rec.stepIndex))
      continue
    const blank = isTrustedObservedEvidenceBlank(rec)
    const prev = stepBlankStatus.get(rec.stepIndex)
    // If any observation at the same step recovered (non-blank), treat that step as non-blank.
    stepBlankStatus.set(rec.stepIndex, prev === undefined ? blank : (prev && blank))
  }
  const orderedSteps = [...stepBlankStatus.keys()].sort((a, b) => a - b)
  let trailingBlankSteps = 0
  for (let i = orderedSteps.length - 1; i >= 0; i--) {
    if (stepBlankStatus.get(orderedSteps[i]!) === true)
      trailingBlankSteps += 1
    else
      break
  }
  return trailingBlankSteps
}

export function detectAndAuthorizeEpistemicEscalation(
  rawInput: EpistemicEscalationInput,
): EpistemicEscalationDecision {
  const captured = captureSingleReadEscalationFields(rawInput)
  const base = captured.inputWithoutPolicyAndObs
  const singleReadObservations = captured.obsSnapshotOutcome.keyCollisionDetected
    ? undefined
    : captured.obsSnapshotOutcome.snapshot

  const timelineId = (base.timelineId ?? DEFAULT_TIMELINE_ID).trim() || DEFAULT_TIMELINE_ID
  const semanticFingerprint = computeCanonicalImpasseFingerprint({
    blockedGoalId: base.blockedGoalId,
    category: base.category,
    blockedFrontierFingerprint: base.blockedFrontierFingerprint,
    decisionHubId: base.decisionHubId,
    dependencyIds: base.dependencyIds,
    verifiedMechanismVersion: base.verifiedMechanismVersion,
  })
  const cQuery = Math.max(0, Number.isFinite(base.estimatedQueryCost) ? (base.estimatedQueryCost ?? 2) : 2)
  const reservedCostMicros = toExactCostMicros(cQuery)

  if (!isValidStepInteger(base.stepIndex)) {
    return {
      authorized: false,
      level: 'E0_local_micro',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'invalid_step_clock',
    }
  }

  if (!captured.policyCheck.ok) {
    return {
      authorized: false,
      level: 'E0_local_micro',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'invalid_epistemic_policy',
    }
  }

  const validPolicy = captured.policyCheck.policy
  const input: EpistemicEscalationInput = {
    ...base,
    policy: validPolicy,
    observedEvidenceById: singleReadObservations,
    ...(captured.callerProbesSnapshot !== undefined ? { attemptedLocalProbes: captured.callerProbesSnapshot } : {}),
    ...(captured.callerAffordancesSnapshot !== undefined ? { registeredAffordances: captured.callerAffordancesSnapshot } : {}),
  }

  if (
    input.isEmergencySurvival
    || input.isLockedResupplyOrRetreat
    || input.isTerminalRecoveryActive
    || input.activeLogisticsMode === 'emergency_survival'
    || input.activeLogisticsMode === 'return_to_service'
    || input.activeLogisticsMode === 'service_interaction'
  ) {
    return {
      authorized: false,
      level: 'E0_local_micro',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'preempted_by_survival_or_resupply',
    }
  }

  const rawBlankCircuitThreshold = input.blankCaptureCircuitThreshold
    ?? validPolicy.blankCaptureCircuitThreshold
    ?? DEFAULT_EPISTEMIC_BLANK_CAPTURE_CIRCUIT_THRESHOLD
  if (
    !Number.isSafeInteger(rawBlankCircuitThreshold)
    || rawBlankCircuitThreshold < 0
    || rawBlankCircuitThreshold > 64
  ) {
    return {
      authorized: false,
      level: 'E0_local_micro',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'capture_blank_circuit_open',
    }
  }
  if (rawBlankCircuitThreshold > 0) {
    const inferredBlankSteps = countTrailingConsecutiveBlankObservationSteps(
      singleReadObservations,
      timelineId,
      input.timelineEpoch,
    )
    const reportedBlankSteps = (
      typeof input.consecutiveBlankCaptureSteps === 'number'
      && Number.isSafeInteger(input.consecutiveBlankCaptureSteps)
      && input.consecutiveBlankCaptureSteps >= 0
    )
      ? input.consecutiveBlankCaptureSteps
      : 0
    const currentStepBlankMin = input.isCaptureBlank === true ? 1 : 0
    const effectiveConsecutiveBlankSteps = Math.max(reportedBlankSteps, inferredBlankSteps, currentStepBlankMin)
    if (effectiveConsecutiveBlankSteps >= rawBlankCircuitThreshold) {
      return {
        authorized: false,
        level: 'E0_local_micro',
        voiScore: 0,
        estimatedQueryCost: cQuery,
        reservedCostMicros,
        semanticFingerprint,
        rejectionReason: 'capture_blank_circuit_open',
      }
    }
  }

  if (input.isDarkFrame || input.isLoadingTransition) {
    return {
      authorized: false,
      level: 'E0_local_micro',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'transient_loading_or_dark_frame',
    }
  }

  if (input.hasTransientModelFormatError || input.hasTransientDriverError) {
    return {
      authorized: false,
      level: 'E0_local_micro',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'transient_contract_or_format_failure',
    }
  }

  if (
    input.remainingRouteCostDecreasing
    || input.hasActiveProgressLease
    || isRouteDistanceSteadilyDecreasing(input.routeDistanceHistory)
  ) {
    return {
      authorized: false,
      level: 'E0_local_micro',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'steady_route_progress',
    }
  }

  const highRisk = input.highIrreversibleRisk === true || input.category === 'high_risk_unknown'
  const rawMinProbesInput = input.minDistinctLocalProbes ?? validPolicy.minDistinctLocalProbes
  if (
    rawMinProbesInput !== undefined
    && (!Number.isSafeInteger(rawMinProbesInput) || rawMinProbesInput < 1)
  ) {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'local_mrs_not_exhausted',
    }
  }
  const minDistinctProbes = Math.max(2, rawMinProbesInput ?? 2)
  const derivedAttempts = extractVerifiedLocalAttemptsForObstacle(input, timelineId, semanticFingerprint)
  const mrsHasRecoveryProgress = (input.mrsRecoveryGrades ?? []).some(g => g === 'R2' || g === 'R3')
    || derivedAttempts.authoritativeRecoveryGrades.some(g => g === 'R2' || g === 'R3')

  const allSafeLocalAffordancesTried = !input.availableLocalAffordanceIds
    || input.availableLocalAffordanceIds.length === 0
    || input.availableLocalAffordanceIds.every((id) => {
      const clean = id.trim()
      return derivedAttempts.relevantAttempts.some(a => a.affordanceId?.trim() === clean)
    })

  const verifiedHighRiskReady = highRisk
    && !derivedAttempts.hasConflictingAttemptIds
    && !mrsHasRecoveryProgress
    && input.minimumSafeInspectionCompleted === true
    && input.localAffordableActionsExhausted === true
    && allSafeLocalAffordancesTried
    && derivedAttempts.hasVerifiedSafeInspection
    && Number.isSafeInteger(input.distinctLocalProbes)
    && input.distinctLocalProbes >= 1

  if (
    !verifiedHighRiskReady
    && input.distinctLocalProbes <= 1
    && (input.consecutiveNoEffectSteps ?? 0) <= 1
  ) {
    return {
      authorized: false,
      level: 'E0_local_micro',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'single_step_micro_retry',
    }
  }

  // Gate 1: Blocked (`P1-01` R9: preserve exact case and internal whitespace on `blockedGoalId`)
  const cleanGoalId = normalizeExactMachineId(input.blockedGoalId)
  if (!input.isGoalBlocked || cleanGoalId.length === 0) {
    return {
      authorized: false,
      level: 'E0_local_micro',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'not_blocked',
    }
  }

  // Gate 2: Concrete KnowledgeGap + Trusted Active-Timeline Observations (`P1-02` map-key === evidenceId)
  const cleanQuestion = input.unresolvedQuestion.trim()
  const cleanEvidenceRefs = [...new Set(input.evidenceRefs.map(r => r.trim()).filter(Boolean))]
  if (cleanQuestion.length < 4 || cleanEvidenceRefs.length === 0) {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'missing_concrete_knowledge_gap',
    }
  }

  if (!input.observedEvidenceById) {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'missing_trusted_observations',
    }
  }

  const verifiedActiveObservations: TrustedObservedEvidenceRecord[] = []
  for (const ref of cleanEvidenceRefs) {
    const rec = Object.hasOwn(input.observedEvidenceById, ref) ? input.observedEvidenceById[ref] : undefined
    if (
      rec
      && rec.evidenceId.trim() === ref
      && rec.timelineId === timelineId
      && rec.timelineEpoch === input.timelineEpoch
      && isValidStepInteger(rec.stepIndex)
      && rec.stepIndex <= input.stepIndex
    ) {
      verifiedActiveObservations.push(rec)
    }
  }

  const obstacleRelevantObservations = verifiedActiveObservations.filter(rec =>
    doesObservationRelateToObstacle(rec, cleanGoalId, input.blockedFrontierFingerprint),
  )
  if (verifiedActiveObservations.length === 0 || obstacleRelevantObservations.length === 0) {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'missing_trusted_observations',
    }
  }

  // Gate 3: Strict separation of high-risk vs normal authorization (`P1-01` `S:820-832`):
  // High-risk obstacles MUST satisfy `verifiedHighRiskReady` (ordinary failed probes CANNOT bypass `safe_inspection`!).
  const localExhausted = verifyLocalExplorationExhaustion(input, minDistinctProbes, derivedAttempts)
  const gate3Passed = highRisk ? verifiedHighRiskReady : localExhausted
  if (!gate3Passed) {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'local_mrs_not_exhausted',
    }
  }

  if (validPolicy.mode === 'off') {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore: 0,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'epistemic_policy_off',
    }
  }

  // Gate 4: Positive VOI & Exact Integer Micros Campaign Budget
  const pHelp = Math.max(0, Math.min(1, input.estimatedSuccessProbability ?? 0.6))
  const cAvoided = Math.max(0, input.estimatedAvoidedFailureCost ?? 24)
  const cVerify = Math.max(0, input.estimatedVerificationCost ?? 4)
  const voiScore = Number((pHelp * cAvoided - cQuery - cVerify).toFixed(4))

  if (!Number.isFinite(voiScore) || voiScore <= 0) {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'non_positive_voi',
    }
  }

  const inFlightSet = input.inFlightSemanticFingerprints instanceof Set
    ? input.inFlightSemanticFingerprints
    : new Set(input.inFlightSemanticFingerprints ?? [])
  const inFlightCount = input.inFlightRequestCount ?? inFlightSet.size

  if (inFlightSet.has(semanticFingerprint)) {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'duplicate_inflight_incident',
    }
  }

  if (inFlightCount >= validPolicy.maxConcurrentRequests) {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'max_concurrent_requests_reached',
    }
  }

  const requestsUsed = input.campaignRequestsUsed ?? 0
  const costMicrosUsed = input.campaignCostMicrosUsed ?? 0
  const maxCostMicros = validPolicy.maxCampaignCost !== undefined
    ? toExactCostMicros(validPolicy.maxCampaignCost)
    : undefined

  if (
    requestsUsed >= validPolicy.maxRequestsPerCampaign
    || (maxCostMicros !== undefined && costMicrosUsed + reservedCostMicros > maxCostMicros)
  ) {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'epistemic_budget_exhausted',
    }
  }

  // Gate 5: FreshIncident — active hypotheses, cooldown, and obstacle-correlated new observation content
  const matchingPriorEscalations = (input.priorEscalations ?? []).filter(
    e => e.semanticFingerprint === semanticFingerprint
      && e.timelineId === timelineId
      && e.timelineEpoch === input.timelineEpoch,
  )
  const matchingPriorIncidentIds = new Set(
    matchingPriorEscalations.map(e => e.incidentId).filter(Boolean),
  )

  const hasActiveOrVerifiedHypothesis = (input.existingHypotheses ?? []).some((hyp) => {
    if (hyp.timelineId !== timelineId || hyp.timelineEpoch !== input.timelineEpoch)
      return false
    const mappedFp = input.hypothesisFingerprints?.[hyp.hypothesisId] ?? hyp.impasseFingerprint
    const matchesIncident = mappedFp === semanticFingerprint || matchingPriorIncidentIds.has(hyp.incidentId)
    if (!matchesIncident)
      return false
    return isHypothesisBlockingEscalationAtStep(hyp, input.stepIndex)
  })

  if (hasActiveOrVerifiedHypothesis) {
    return {
      authorized: false,
      level: 'E1_local_mrs',
      voiScore,
      estimatedQueryCost: cQuery,
      reservedCostMicros,
      semanticFingerprint,
      rejectionReason: 'untested_or_active_hypothesis_exists',
    }
  }

  if (matchingPriorEscalations.length > 0) {
    let latestEscalatedStep = -1
    const priorDigests = new Set<string>()
    for (const prior of matchingPriorEscalations) {
      if (prior.escalatedAtStep > latestEscalatedStep)
        latestEscalatedStep = prior.escalatedAtStep
      for (const digest of prior.observationContentDigests)
        priorDigests.add(digest)
    }

    const cooldownSteps = Math.max(1, Math.trunc(validPolicy.escalationCooldownSteps ?? 8))
    if (input.stepIndex - latestEscalatedStep < cooldownSteps) {
      return {
        authorized: false,
        level: 'E1_local_mrs',
        voiScore,
        estimatedQueryCost: cQuery,
        reservedCostMicros,
        semanticFingerprint,
        rejectionReason: 'escalation_cooldown_active',
      }
    }

    const hasGenuineChangedObstacleObservation = obstacleRelevantObservations.some((rec) => {
      if (rec.stepIndex <= latestEscalatedStep)
        return false
      const digest = computeObservationContentDigest(rec)
      return !priorDigests.has(digest)
    })

    if (!hasGenuineChangedObstacleObservation) {
      return {
        authorized: false,
        level: 'E1_local_mrs',
        voiScore,
        estimatedQueryCost: cQuery,
        reservedCostMicros,
        semanticFingerprint,
        rejectionReason: 'duplicate_incident_without_new_evidence',
      }
    }
  }

  const prefersConsult = input.category === 'perception_failure'
    || input.requiresVisualConsultation === true
    || (verifiedHighRiskReady && validPolicy.allowVisualEvidence && Boolean(input.hasMentorAdapter))

  const canConsult = validPolicy.capabilities.includes('epistemic.consult')
    && input.hasMentorAdapter === true
    && (validPolicy.allowVisualEvidence || input.requiresVisualConsultation !== true)
  const canSearch = validPolicy.capabilities.includes('epistemic.search')

  let level: EscalationLevel
  let selectedCapability: EpistemicCapability | undefined
  let degradedFrom: EscalationLevel | undefined

  if (prefersConsult) {
    if (canConsult) {
      level = 'E3_epistemic_consult'
      selectedCapability = 'epistemic.consult'
    }
    else if (canSearch) {
      level = 'E2_epistemic_search'
      selectedCapability = 'epistemic.search'
      degradedFrom = 'E3_epistemic_consult'
    }
    else {
      return {
        authorized: false,
        level: 'E1_local_mrs',
        voiScore,
        estimatedQueryCost: cQuery,
        reservedCostMicros,
        semanticFingerprint,
        rejectionReason: 'no_epistemic_capability_available',
      }
    }
  }
  else {
    if (canSearch) {
      level = 'E2_epistemic_search'
      selectedCapability = 'epistemic.search'
    }
    else if (canConsult) {
      level = 'E3_epistemic_consult'
      selectedCapability = 'epistemic.consult'
    }
    else {
      return {
        authorized: false,
        level: 'E1_local_mrs',
        voiScore,
        estimatedQueryCost: cQuery,
        reservedCostMicros,
        semanticFingerprint,
        rejectionReason: 'no_epistemic_capability_available',
      }
    }
  }

  const fpSuffix = computeDeterministicDigestHex(semanticFingerprint).slice(0, 8)
  const incident: EpistemicImpasse = deepFreeze({
    incidentId: `inc-${fpSuffix}-${timelineId}-e${input.timelineEpoch}-s${input.stepIndex}`,
    semanticFingerprint,
    category: input.category,
    blockedGoalId: cleanGoalId,
    ...(input.blockedFrontierFingerprint ? { blockedFrontierFingerprint: input.blockedFrontierFingerprint.trim() } : {}),
    ...(input.decisionHubId ? { decisionHubId: input.decisionHubId.trim() } : {}),
    distinctLocalProbes: verifiedHighRiskReady
      ? Math.max(1, derivedAttempts.distinctFailedSignatures.size)
      : derivedAttempts.distinctFailedSignatures.size,
    contradictedPredictions: derivedAttempts.contradictedCount,
    recoveryEventIds: [...derivedAttempts.authoritativeRecoveryEventIds],
    evidenceRefs: obstacleRelevantObservations.map(rec => rec.evidenceId),
    unresolvedQuestion: cleanQuestion.slice(0, 400),
    timelineId,
    timelineEpoch: input.timelineEpoch,
    detectedAtStep: input.stepIndex,
  })

  return {
    authorized: true,
    level,
    selectedCapability,
    ...(degradedFrom ? { degradedFrom } : {}),
    voiScore,
    estimatedQueryCost: cQuery,
    reservedCostMicros,
    semanticFingerprint,
    incident,
  }
}

export interface ForbiddenQueryLeakContext {
  gameId?: string
  scenarioId?: string
  defaultIntent?: string
  hostUsernames?: readonly string[]
  hostIdentifiers?: readonly string[]
  romOrExecutablePaths?: readonly string[]
  filesystemPaths?: readonly string[]
  terminalPatterns?: readonly string[]
  extraForbiddenTokens?: readonly string[]
}

export interface HostLeakGuard {
  findMatchedForbiddenToken: (text: string) => string | undefined
}

function normalizeComparablePhrase(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[-_./\\:|]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

function addDerivedForbiddenVariants(rawToken: string, out: Set<string>): void {
  const trimmed = rawToken.trim()
  if (trimmed.length < 3)
    return

  out.add(trimmed.toLowerCase())

  const regexMatch = /^\/(.+)\/[gimsuy]*$/.exec(trimmed)
  const unwrapped = regexMatch ? regexMatch[1]!.trim() : trimmed
  if (unwrapped.length >= 3) {
    out.add(unwrapped.toLowerCase())
    const alphaPhrase = unwrapped
      .replace(/\\[bdws]/gi, ' ')
      .replace(/[^\w\u4E00-\u9FFF-]+/g, ' ')
      .trim()
      .toLowerCase()
    if (alphaPhrase.length >= 3)
      out.add(alphaPhrase)
  }

  if (/[\\/]|\.[a-z0-9]{2,5}$/i.test(trimmed)) {
    const segments = trimmed.split(/[\\/]+/).map(s => s.trim()).filter(Boolean)
    for (const seg of segments) {
      if (seg.length >= 3 && !/^[a-z]:$/i.test(seg)) {
        out.add(seg.toLowerCase())
        const stem = seg.replace(/\.[a-z0-9]{2,5}$/i, '').trim()
        if (stem.length >= 3)
          out.add(stem.toLowerCase())
      }
    }
  }
}

export function extractForbiddenLeakTokenSet(
  forbiddenConfigTokens: readonly string[] | ForbiddenQueryLeakContext,
): Set<string> {
  const forbidden = new Set<string>()
  if (Array.isArray(forbiddenConfigTokens)) {
    for (const item of forbiddenConfigTokens) {
      if (typeof item === 'string')
        addDerivedForbiddenVariants(item, forbidden)
    }
    return forbidden
  }

  const ctx = forbiddenConfigTokens as ForbiddenQueryLeakContext
  for (const field of [ctx.gameId, ctx.scenarioId, ctx.defaultIntent]) {
    if (typeof field === 'string')
      addDerivedForbiddenVariants(field, forbidden)
  }

  for (const list of [
    ctx.hostUsernames,
    ctx.hostIdentifiers,
    ctx.romOrExecutablePaths,
    ctx.filesystemPaths,
    ctx.terminalPatterns,
    ctx.extraForbiddenTokens,
  ]) {
    if (!list)
      continue
    for (const entry of list) {
      if (typeof entry === 'string')
        addDerivedForbiddenVariants(entry, forbidden)
    }
  }

  return forbidden
}

export function createHostLeakGuard(
  forbiddenConfigTokens: readonly string[] | ForbiddenQueryLeakContext = [],
): HostLeakGuard {
  const forbiddenSet = extractForbiddenLeakTokenSet(forbiddenConfigTokens)

  return {
    findMatchedForbiddenToken(text: string): string | undefined {
      const lower = text.toLowerCase().trim()
      const normPhrase = normalizeComparablePhrase(text)

      for (const forbidden of forbiddenSet) {
        if (forbidden.length < 3)
          continue
        if (lower.includes(forbidden))
          return forbidden

        const normForbidden = normalizeComparablePhrase(forbidden)
        if (normForbidden.length >= 3 && normPhrase.includes(normForbidden))
          return forbidden
      }
      return undefined
    },
  }
}

const EGRESS_FILESYSTEM_OR_USER_PATH_RE
  = /(?:^|[\s"'`(=])(?:[a-z]:[\\/]|file:\/\/|~[\\/]|\/(?:users|home|root|opt|var|tmp|mnt|etc|private|workspace|volumes|proc|sys)[\\/]|\\\\[\w.-]+\\)|\b(?:users|home)[\\/][\w.-]+|\b(?:username|host[_-]?user|os[_-]?user|userprofile|homepath|computername|hostname)\s*[:=]\s*\S+|\bappdata[\\/]|\.(?:ssh|aws|gemini|gnupg|kube|config)\b|\.(?:rom|iso|gba|sfc|smc|nes|nds|3ds|nsp|xci|exe|dll|so|dylib|apk|bin|cue|chd|sav|srm|jsonl|json|yaml|yml|toml|env|pem|key|crt|p12|pfx|ts|mts|cts|js|mjs|cjs|ps1|sh|bat|cmd)\b/i

const EGRESS_PRIVATE_NETWORK_RE
  = /\blocalhost\b|(?<![\d.])(?:127\.\d{1,3}\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|169\.254\.\d{1,3}\.\d{1,3}|0\.0\.0\.0|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})(?![\d.])|(?:^|[\s[\]"'`])(?:::1|fe80:[0-9a-f:]*|fc[0-9a-f]{2}:[0-9a-f:]*|fd[0-9a-f]{2}:[0-9a-f:]*|::ffff:(?:127|10|192\.168|169\.254|172\.(?:1[6-9]|2\d|3[01]))[\d.:a-f]*)/i

const EGRESS_CREDENTIAL_OR_PII_RE
  = /\b[\w.%+-]+@[\w.-]+\.[a-z]{2,24}\b|\bbearer\s+[\w.~+/=-]{8,}\b|\b(?:sk|pk|rk|pat|glpat|hf|xox[baprs])[-_][\w-]{10,}\b|\bAIza[\w-]{20,}\b|\bgh[pousr]_\w{16,}\b|\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{6,}\b|\b(?:api[_-]?key|secret|password|passwd|token|access[_-]?token|refresh[_-]?token|auth[_-]?token|session[_-]?token|private[_-]?key|credential|cookie|jwt|x-api-key|authorization)\s*[:=]\s*\S+|\b[0-9a-f]{32,128}\b|https?:\/\/[^/\s:@]+:[^/\s@]+@/i

export type EgressPrivacyViolationKind
  = | 'filesystem_or_user_path'
    | 'private_network_address'
    | 'credential_or_email_pii'
    | 'forbidden_host_config_token'

export interface EgressPrivacyViolation {
  readonly kind: EgressPrivacyViolationKind
  readonly field: string
  readonly detail?: string
}

const SENSITIVE_SINGLE_KEY_TOKENS = new Set([
  'password',
  'passwd',
  'pwd',
  'secret',
  'secrets',
  'apikey',
  'accesskey',
  'secretkey',
  'privatekey',
  'sessionkey',
  'authkey',
  'signingkey',
  'encryptionkey',
  'masterkey',
  'clientsecret',
  'appsecret',
  'token',
  'tokens',
  'accesstoken',
  'refreshtoken',
  'idtoken',
  'authtoken',
  'sessiontoken',
  'csrftoken',
  'bearer',
  'authorization',
  'cookie',
  'cookies',
  'setcookie',
  'credential',
  'credentials',
  'jwt',
  'passphrase',
])

const SENSITIVE_KEY_BIGRAMS = new Set([
  'api_key',
  'api_keys',
  'access_key',
  'access_keys',
  'secret_key',
  'secret_keys',
  'private_key',
  'private_keys',
  'session_key',
  'session_keys',
  'auth_key',
  'auth_keys',
  'signing_key',
  'encryption_key',
  'master_key',
  'hmac_key',
  'ssh_key',
  'tls_key',
  'client_secret',
  'app_secret',
  'api_secret',
  'webhook_secret',
  'signing_secret',
  'jwt_secret',
  'access_token',
  'refresh_token',
  'id_token',
  'auth_token',
  'session_token',
  'csrf_token',
  'bearer_token',
  'api_token',
  'oauth_token',
  'set_cookie',
  'auth_header',
  'session_id',
])

// `P1-R13-02`: Multi-word space-separated plain-text credential bigrams (`API Key: val`, `Private Key = ...`,
// `Secret Key: ...`, etc.) while keeping benign game phrases (`scene key`, `door key`, `iron key`, `master key`) allowed!
const PLAIN_TEXT_MULTIWORD_CREDENTIAL_BIGRAMS = new Set([
  'api_key',
  'api_keys',
  'access_key',
  'access_keys',
  'secret_key',
  'secret_keys',
  'private_key',
  'private_keys',
  'session_key',
  'session_keys',
  'auth_key',
  'auth_keys',
  'signing_key',
  'encryption_key',
  'hmac_key',
  'ssh_key',
  'tls_key',
  'client_secret',
  'app_secret',
  'api_secret',
  'webhook_secret',
  'signing_secret',
  'jwt_secret',
  'access_token',
  'refresh_token',
  'id_token',
  'auth_token',
  'session_token',
  'csrf_token',
  'bearer_token',
  'api_token',
  'oauth_token',
  'service_token',
  'set_cookie',
  'auth_header',
  'session_id',
])

const EXPLICIT_CONCATENATED_CREDENTIAL_SUFFIX_RE
  = /(?:apikey|apikeys|accesskey|accesskeys|secretkey|secretkeys|privatekey|privatekeys|sessionkey|sessionkeys|authkey|authkeys|signingkey|encryptionkey|masterkey|hmackey|sshkey|tlskey|clientsecret|appsecret|apisecret|webhooksecret|signingsecret|jwtsecret|accesstoken|refreshtoken|idtoken|authtoken|sessiontoken|csrftoken|bearertoken|apitoken|oauthtoken|password|passwd|passphrase|setcookie|authheader|credential|credentials)$/

const MAX_INLINE_QUOTED_LHS_KEY_RAW_CHARS = 80
const MAX_INLINE_UNQUOTED_LHS_KEY_CHARS = 64

function countPrecedingBackslashes(text: string, index: number): number {
  let count = 0
  let p = index - 1
  while (p >= 0 && text[p] === '\\') {
    count += 1
    p -= 1
  }
  return count
}

function isValidInlineRhsValueStart(ch: string): boolean {
  return ch === '"' || ch === '\'' || !/[\s,;&'")\]}]/.test(ch)
}

/**
 * Bounded single-pass escape decoder for inline quoted LHS key names (`P1-Mentor Privacy` R11 `S1578-1588`):
 * Decodes each escape unit (`\\`, `\"`, `\'`, `\/`, `\b`, `\t`, `\n`, `\f`, `\r`, `\xXX`, `\uXXXX`, `\u{...}`)
 * AT MOST ONCE in a single left-to-right pass so `"service\\token"` decodes to `"service\token"`
 * (preserving the `token` segment rather than double-decoding `\\t` into a tab + `"oken"`!).
 */
function unescapeInlineQuotedKeyName(rawQuoted: string): string {
  const len = rawQuoted.length
  let out = ''
  let i = 0
  while (i < len) {
    const ch = rawQuoted[i]!
    if (ch !== '\\') {
      out += ch
      i += 1
      continue
    }
    if (i + 1 >= len) {
      out += '\\'
      break
    }
    const next = rawQuoted[i + 1]!
    if (next === '\\' || next === '"' || next === '\'' || next === '/') {
      out += next
      i += 2
      continue
    }
    if (next === 'b' || next === 't' || next === 'n' || next === 'f' || next === 'r' || next === 'v' || next === '0') {
      out += ' '
      i += 2
      continue
    }
    if ((next === 'x' || next === 'X') && i + 3 < len) {
      const hex2 = rawQuoted.slice(i + 2, i + 4)
      if (/^[0-9a-f]{2}$/i.test(hex2)) {
        out += String.fromCharCode(Number.parseInt(hex2, 16))
        i += 4
        continue
      }
    }
    if (next === 'u' || next === 'U') {
      if (i + 2 < len && rawQuoted[i + 2] === '{') {
        const closeBrace = rawQuoted.indexOf('}', i + 3)
        if (closeBrace > i + 2 && closeBrace <= i + 9) {
          const hexVar = rawQuoted.slice(i + 3, closeBrace)
          if (/^[0-9a-f]{1,6}$/i.test(hexVar)) {
            const cp = Number.parseInt(hexVar, 16)
            out += (Number.isFinite(cp) && cp >= 0 && cp <= 0x10FFFF) ? String.fromCodePoint(cp) : ' '
            i = closeBrace + 1
            continue
          }
        }
      }
      else if (i + 5 < len) {
        const hex4 = rawQuoted.slice(i + 2, i + 6)
        if (/^[0-9a-f]{4}$/i.test(hex4)) {
          out += String.fromCharCode(Number.parseInt(hex4, 16))
          i += 6
          continue
        }
      }
    }
    out += next
    i += 2
  }
  return out
}

function tokenizeNormalizedKeyWords(rawKey: string): string[] {
  const spaced = rawKey
    .trim()
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1_$2')
    .replace(/([a-z])([A-Z])/g, '$1_$2')
    .replace(/([a-z])(\d+)/gi, '$1_$2')
    .replace(/(\d+)([a-z])/gi, '$1_$2')
  return spaced
    .split(/[^a-z]+/i)
    .map(tok => tok.toLowerCase())
    .filter(Boolean)
}

export function isSensitiveCredentialKeyName(rawKey: string): boolean {
  const tokens = tokenizeNormalizedKeyWords(rawKey)
  if (tokens.length === 0)
    return false

  if (tokens.some(tok => SENSITIVE_SINGLE_KEY_TOKENS.has(tok)))
    return true

  for (let i = 0; i + 1 < tokens.length; i++) {
    if (SENSITIVE_KEY_BIGRAMS.has(`${tokens[i]}_${tokens[i + 1]}`))
      return true
    if (EXPLICIT_CONCATENATED_CREDENTIAL_SUFFIX_RE.test(`${tokens[i]}${tokens[i + 1]}`))
      return true
  }

  // `P1-Mentor Privacy` R8 (`S1359-1391`): Catch partially camel-split or run-together identifiers
  // like `serviceapiKey` -> `flatJoined = 'serviceapikey'` while keeping `sceneKey` (`scenekey`),
  // `doorKey` (`doorkey`), `room_key_count`, `hotkey`, and `keyCount` (`keycount`) allowed (`false`)!
  const flatJoined = tokens.join('')
  if (flatJoined.length >= 6 && EXPLICIT_CONCATENATED_CREDENTIAL_SUFFIX_RE.test(flatJoined))
    return true

  const flatAlphaStrippedVersion = rawKey
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '')
    .replace(/v?\d+$/, '')
  if (flatAlphaStrippedVersion.length >= 6 && EXPLICIT_CONCATENATED_CREDENTIAL_SUFFIX_RE.test(flatAlphaStrippedVersion))
    return true

  return tokens.some(
    tok => tok.length >= 6 && EXPLICIT_CONCATENATED_CREDENTIAL_SUFFIX_RE.test(tok),
  )
}

function isValidSerializedOrInlineRhsStart(text: string, index: number): boolean {
  if (index >= text.length)
    return false
  const ch = text[index]!
  if (ch === '\\') {
    let p = index + 1
    while (p < text.length && text[p] === '\\')
      p += 1
    if (p < text.length && (text[p] === '"' || text[p] === '\''))
      return true
  }
  return isValidInlineRhsValueStart(ch)
}

/**
 * Single-pass outer string-literal unwrapper for nested serialized configurations (`P1-Mentor Privacy` R13 `S1960-2089`):
 * Unwraps ONE outer quote serialization layer (`\"` -> `"`, `\'` -> `'`, `\\` -> `\`, `\uXXXX`, `\xXX`, `\n`, `\r`, `\t`)
 * so nested config payloads like `cfg="{\"service token\":\"plainval\"}"` or over-80-char nested keys are inspected
 * with identical single-pass key semantics at every serialization depth (bounded to `MAX_NESTED_SERIALIZED_UNESCAPE_DEPTH = 3`).
 */
const MAX_NESTED_SERIALIZED_UNESCAPE_DEPTH = 3

function unescapeSerializedConfigStringLayerOnce(rawInner: string): string {
  const len = rawInner.length
  let out = ''
  let i = 0
  while (i < len) {
    const ch = rawInner[i]!
    if (ch !== '\\') {
      out += ch
      i += 1
      continue
    }
    if (i + 1 >= len) {
      out += '\\'
      break
    }
    const next = rawInner[i + 1]!
    if (next === '\\' || next === '"' || next === '\'' || next === '/') {
      out += next
      i += 2
      continue
    }
    if (next === 'n') {
      out += '\n'
      i += 2
      continue
    }
    if (next === 'r') {
      out += '\r'
      i += 2
      continue
    }
    if (next === 't' || next === 'b' || next === 'f' || next === 'v' || next === '0') {
      out += ' '
      i += 2
      continue
    }
    if ((next === 'x' || next === 'X') && i + 3 < len) {
      const hex2 = rawInner.slice(i + 2, i + 4)
      if (/^[0-9a-f]{2}$/i.test(hex2)) {
        out += String.fromCharCode(Number.parseInt(hex2, 16))
        i += 4
        continue
      }
    }
    if (next === 'u' || next === 'U') {
      if (i + 2 < len && rawInner[i + 2] === '{') {
        const closeBrace = rawInner.indexOf('}', i + 3)
        if (closeBrace > i + 2 && closeBrace <= i + 9) {
          const hexVar = rawInner.slice(i + 3, closeBrace)
          if (/^[0-9a-f]{1,6}$/i.test(hexVar)) {
            const cp = Number.parseInt(hexVar, 16)
            out += (Number.isFinite(cp) && cp >= 0 && cp <= 0x10FFFF) ? String.fromCodePoint(cp) : ' '
            i = closeBrace + 1
            continue
          }
        }
      }
      else if (i + 5 < len) {
        const hex4 = rawInner.slice(i + 2, i + 6)
        if (/^[0-9a-f]{4}$/i.test(hex4)) {
          out += String.fromCharCode(Number.parseInt(hex4, 16))
          i += 6
          continue
        }
      }
    }
    out += next
    i += 2
  }
  return out
}

function validateExtractedQuotedLhsKey(
  rawInner: string,
  field: string,
  followingSlice2: string,
): EgressPrivacyViolation | undefined {
  if (rawInner.length > MAX_INLINE_QUOTED_LHS_KEY_RAW_CHARS) {
    return {
      kind: 'credential_or_email_pii',
      field,
      detail: 'oversized_inline_quoted_lhs_key',
    }
  }
  if (rawInner.length === 0)
    return undefined

  const decodedKey = unescapeInlineQuotedKeyName(rawInner).trim()
  if (decodedKey.length > MAX_INLINE_QUOTED_LHS_KEY_RAW_CHARS) {
    return {
      kind: 'credential_or_email_pii',
      field,
      detail: 'oversized_inline_quoted_lhs_key',
    }
  }
  if (decodedKey.length > 0) {
    const lowerLhs = decodedKey.toLowerCase()
    const isHttpScheme = (lowerLhs === 'http' || lowerLhs === 'https') && followingSlice2 === '//'
    if (!isHttpScheme && isSensitiveCredentialKeyName(decodedKey)) {
      return {
        kind: 'credential_or_email_pii',
        field,
        detail: 'inline_sensitive_key_value_expression',
      }
    }
  }
  return undefined
}

/**
 * Bounded `O(N)` linear LHS key-value scanner (`P1-Mentor Privacy` R12/R13 `S1960-2089`):
 * - Non-consuming on RHS values so nested/chained `key: value` expressions are always inspected.
 * - Unwraps nested serialized quoted strings (`cfg="{\"service token\":\"plainval\"}"`, up to depth 3) AND
 *   directly scans standalone escaped-quote LHS keys (`\"service token\":\"plainval\"`).
 * - Fails closed (`credential_or_email_pii`) whenever a recognized quoted LHS key (top-level or nested)
 *   exceeds `MAX_INLINE_QUOTED_LHS_KEY_RAW_CHARS` (`80`) or an unquoted LHS identifier exceeds `64`.
 */
function scanInlineLhsKeysForEgressPrivacy(
  text: string,
  field: string,
  unescapeDepth = 0,
  hostLeakGuard?: HostLeakGuard,
): EgressPrivacyViolation | undefined {
  const len = text.length
  let i = 0

  while (i < len) {
    const ch = text[i]!

    if (ch === '"' || ch === '\'') {
      const openSlashes = countPrecedingBackslashes(text, i)
      if (openSlashes % 2 === 0) {
        let j = i + 1
        let closeQuote = -1
        while (j < len) {
          const c = text[j]!
          if (c === '\r' || c === '\n')
            break
          if (c === '\\') {
            if (j + 1 >= len || text[j + 1] === '\r' || text[j + 1] === '\n')
              break
            j += 2
            continue
          }
          if (c === ch) {
            closeQuote = j
            break
          }
          j += 1
        }

        if (closeQuote > i) {
          const rawInner = text.slice(i + 1, closeQuote)
          let k = closeQuote + 1
          while (k < len && /\s/.test(text[k]!))
            k += 1

          const isLhsKey = k < len
            && (text[k] === ':' || text[k] === '=')
            && (() => {
              let m = k + 1
              while (m < len && /\s/.test(text[m]!))
                m += 1
              return m < len && isValidSerializedOrInlineRhsStart(text, m) ? m : -1
            })()

          if (typeof isLhsKey === 'number' && isLhsKey >= 0) {
            const keyViolation = validateExtractedQuotedLhsKey(rawInner, field, text.slice(isLhsKey, isLhsKey + 2))
            if (keyViolation)
              return keyViolation
          }

          const hasNestedAssignmentSignal = rawInner.length >= 4
            && (
              (typeof isLhsKey !== 'number' || isLhsKey < 0)
                ? (rawInner.includes('\\') && /[:=\\]/.test(rawInner))
                : (/[:=]/.test(rawInner) && (rawInner.includes('\\') || /["']/.test(rawInner)))
            )

          if (hasNestedAssignmentSignal) {
            if (unescapeDepth < MAX_NESTED_SERIALIZED_UNESCAPE_DEPTH) {
              // Unwrap nested serialized quoted string (`cfg="{\"service token\":\"plainval\"}"`) by ONE escape layer!
              const unwrappedLayer = rawInner.includes('\\')
                ? unescapeSerializedConfigStringLayerOnce(rawInner)
                : rawInner
              if (unwrappedLayer !== rawInner || (typeof isLhsKey === 'number' && isLhsKey >= 0)) {
                const nestedViolation = inspectStringEgressPrivacyWithDepth(
                  unwrappedLayer,
                  field,
                  hostLeakGuard,
                  unescapeDepth + 1,
                )
                if (nestedViolation)
                  return nestedViolation
              }
            }
            else if (/\\["'].*[:=]|[:=].*\\["']/.test(rawInner)) {
              return {
                kind: 'credential_or_email_pii',
                field,
                detail: 'oversized_nested_serialized_config_depth',
              }
            }
          }

          if (typeof isLhsKey === 'number' && isLhsKey >= 0) {
            i = closeQuote + 1
            continue
          }
        }

        i += 1
        continue
      }

      // Direct escaped-quote LHS key (`\"service token\":\"plainval\"` without outer wrapping quotes):
      let j = i + 1
      let matchedCloseQuote = -1
      let matchedInnerEnd = -1
      while (j < len) {
        const c = text[j]!
        if (c === '\r' || c === '\n')
          break
        if (c === ch) {
          const closeSlashes = countPrecedingBackslashes(text, j)
          if (closeSlashes === openSlashes && j - closeSlashes >= i + 1) {
            matchedCloseQuote = j
            matchedInnerEnd = j - closeSlashes
            break
          }
        }
        j += 1
      }

      if (matchedCloseQuote > i && matchedInnerEnd >= i + 1) {
        let k = matchedCloseQuote + 1
        while (k < len && /\s/.test(text[k]!))
          k += 1

        if (k < len && (text[k] === ':' || text[k] === '=')) {
          let m = k + 1
          while (m < len && /\s/.test(text[m]!))
            m += 1

          if (m < len && isValidSerializedOrInlineRhsStart(text, m)) {
            const rawEscapedInner = text.slice(i + 1, matchedInnerEnd)
            const oneLayerUnwrappedKey = openSlashes > 1
              ? unescapeSerializedConfigStringLayerOnce(rawEscapedInner)
              : rawEscapedInner
            const keyViolation = validateExtractedQuotedLhsKey(rawEscapedInner, field, text.slice(m, m + 2))
              ?? (oneLayerUnwrappedKey !== rawEscapedInner
                ? validateExtractedQuotedLhsKey(oneLayerUnwrappedKey, field, text.slice(m, m + 2))
                : undefined)
            if (keyViolation)
              return keyViolation

            i = matchedCloseQuote + 1
            continue
          }
        }
      }

      i += 1
      continue
    }

    if (/[a-z_]/i.test(ch) && (i === 0 || !/[\w.-]/.test(text[i - 1]!))) {
      let j = i + 1
      while (j < len && /[\w.-]/.test(text[j]!))
        j += 1

      let k = j
      while (k < len && /\s/.test(text[k]!))
        k += 1

      if (k < len && (text[k] === ':' || text[k] === '=')) {
        let m = k + 1
        while (m < len && /\s/.test(text[m]!))
          m += 1

        if (m < len && isValidSerializedOrInlineRhsStart(text, m)) {
          const identLen = j - i
          if (identLen > MAX_INLINE_UNQUOTED_LHS_KEY_CHARS) {
            return {
              kind: 'credential_or_email_pii',
              field,
              detail: 'oversized_inline_unquoted_lhs_key',
            }
          }
          if (identLen >= 2) {
            const rawIdent = text.slice(i, j)
            const lowerIdent = rawIdent.toLowerCase()
            const isHttpScheme = (lowerIdent === 'http' || lowerIdent === 'https') && text.slice(m, m + 2) === '//'
            if (!isHttpScheme && isSensitiveCredentialKeyName(rawIdent)) {
              return {
                kind: 'credential_or_email_pii',
                field,
                detail: 'inline_sensitive_key_value_expression',
              }
            }

            // `P1-R13-02`: Check bounded immediate preceding word on the same line (`API Key: plainval`, `Secret Key = ...`,
            // `Private Key: ...`, `Session ID: ...`) while keeping game terms (`scene key`, `door key`, `iron key`, `master key`) allowed!
            if (!isHttpScheme) {
              let p = i - 1
              let horizSpaces = 0
              while (p >= 0 && (text[p] === ' ' || text[p] === '\t')) {
                p -= 1
                horizSpaces += 1
              }
              if (horizSpaces > 0 && p >= 0 && /[\w.-]/.test(text[p]!)) {
                const prevEnd = p + 1
                while (p >= 0 && /[\w.-]/.test(text[p]!))
                  p -= 1
                const prevStart = p + 1
                if (prevEnd - prevStart <= MAX_INLINE_UNQUOTED_LHS_KEY_CHARS) {
                  const prevTokens = tokenizeNormalizedKeyWords(text.slice(prevStart, prevEnd))
                  const currTokens = tokenizeNormalizedKeyWords(rawIdent)
                  const prevLast = prevTokens[prevTokens.length - 1]
                  const currFirst = currTokens[0]
                  if (prevLast && currFirst && PLAIN_TEXT_MULTIWORD_CREDENTIAL_BIGRAMS.has(`${prevLast}_${currFirst}`)) {
                    return {
                      kind: 'credential_or_email_pii',
                      field,
                      detail: 'inline_multiword_sensitive_key_value_expression',
                    }
                  }
                }
              }
            }
          }
        }
      }

      i = j
      continue
    }

    i += 1
  }

  return undefined
}

function inspectStringEgressPrivacyWithDepth(
  text: string,
  field: string,
  hostLeakGuard: HostLeakGuard | undefined,
  unescapeDepth: number,
): EgressPrivacyViolation | undefined {
  if (EGRESS_FILESYSTEM_OR_USER_PATH_RE.test(text))
    return { kind: 'filesystem_or_user_path', field }

  if (EGRESS_PRIVATE_NETWORK_RE.test(text))
    return { kind: 'private_network_address', field }

  if (EGRESS_CREDENTIAL_OR_PII_RE.test(text))
    return { kind: 'credential_or_email_pii', field }

  const inlineLhsViolation = scanInlineLhsKeysForEgressPrivacy(text, field, unescapeDepth, hostLeakGuard)
  if (inlineLhsViolation)
    return inlineLhsViolation

  const matchedHostToken = hostLeakGuard?.findMatchedForbiddenToken(text)
  if (matchedHostToken) {
    return {
      kind: 'forbidden_host_config_token',
      field,
      detail: matchedHostToken,
    }
  }

  return undefined
}

export function inspectStringEgressPrivacy(
  text: string,
  field: string,
  hostLeakGuard?: HostLeakGuard,
): EgressPrivacyViolation | undefined {
  return inspectStringEgressPrivacyWithDepth(text, field, hostLeakGuard, 0)
}

export function inspectKeyValuePairEgressPrivacy(
  key: string,
  value: unknown,
  fieldPath: string,
  hostLeakGuard?: HostLeakGuard,
): EgressPrivacyViolation | undefined {
  const keyViolation = inspectStringEgressPrivacy(key, `${fieldPath}.<key>`, hostLeakGuard)
  if (keyViolation)
    return keyViolation

  if (value === undefined || value === null)
    return undefined

  const hasNonEmptyValue = (typeof value === 'string' && value.trim().length > 0)
    || (typeof value === 'number' && Number.isFinite(value))
    || typeof value === 'boolean'
    || (Array.isArray(value) && value.length > 0)
    || (typeof value === 'object' && Object.keys(value as Record<string, unknown>).length > 0)

  if (hasNonEmptyValue && isSensitiveCredentialKeyName(key)) {
    return {
      kind: 'credential_or_email_pii',
      field: fieldPath,
      detail: 'sensitive_key_value_association',
    }
  }

  if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
    const strVal = String(value)
    if (strVal.trim().length > 0) {
      const valViolation = inspectStringEgressPrivacy(strVal, fieldPath, hostLeakGuard)
      if (valViolation)
        return valViolation
      const pairViolation = inspectStringEgressPrivacy(`${key}=${strVal}`, fieldPath, hostLeakGuard)
      if (pairViolation)
        return pairViolation
    }
  }

  return undefined
}

export function inspectBoundedStructureEgressPrivacy(
  rootPayload: unknown,
  rootPath: string,
  hostLeakGuard?: HostLeakGuard,
): EgressPrivacyViolation | undefined {
  const stack: Array<{ value: unknown, path: string, depth: number }> = [
    { value: rootPayload, path: rootPath, depth: 0 },
  ]
  let visited = 0
  const MAX_PAYLOAD_NODES = 1_024
  const MAX_PAYLOAD_DEPTH = 16

  while (stack.length > 0) {
    const cur = stack.pop()!
    visited += 1
    if (visited > MAX_PAYLOAD_NODES || cur.depth > MAX_PAYLOAD_DEPTH)
      return { kind: 'forbidden_host_config_token', field: cur.path, detail: 'payload_structure_exceeded_bounds' }

    if (typeof cur.value === 'string') {
      const violation = inspectStringEgressPrivacy(cur.value, cur.path, hostLeakGuard)
      if (violation)
        return violation
    }
    else if (Array.isArray(cur.value)) {
      for (let i = cur.value.length - 1; i >= 0; i--)
        stack.push({ value: cur.value[i], path: `${cur.path}[${i}]`, depth: cur.depth + 1 })
    }
    else if (cur.value && typeof cur.value === 'object') {
      const entries = Object.entries(cur.value as Record<string, unknown>)
      for (let i = entries.length - 1; i >= 0; i--) {
        const [k, vObj] = entries[i]!
        const pairViolation = inspectKeyValuePairEgressPrivacy(k, vObj, `${cur.path}.${k}`, hostLeakGuard)
        if (pairViolation)
          return pairViolation
        stack.push({ value: vObj, path: `${cur.path}.${k}`, depth: cur.depth + 1 })
      }
    }
  }

  return undefined
}

export function inspectRegisteredAffordancesEgressPrivacy(
  affordances: readonly RegisteredObstacleAffordance[] | undefined,
  hostLeakGuard?: HostLeakGuard,
): EgressPrivacyViolation | undefined {
  if (!affordances || affordances.length === 0)
    return undefined

  return inspectBoundedStructureEgressPrivacy(affordances, 'registeredAffordances', hostLeakGuard)
}

export function inspectEpistemicRequestEgressPrivacy(
  request: Pick<
    EpistemicRequest,
    | 'requestId'
    | 'incidentId'
    | 'canonicalSearchQuery'
    | 'question'
    | 'groundedTerms'
    | 'failedProbes'
    | 'knownConstraints'
  > & {
    readonly registeredAffordances?: readonly RegisteredObstacleAffordance[]
  },
  hostLeakGuard?: HostLeakGuard,
): EgressPrivacyViolation | undefined {
  const checks: Array<[string, string]> = [
    ['requestId', request.requestId],
    ['incidentId', request.incidentId],
    ['canonicalSearchQuery', request.canonicalSearchQuery],
    ['question', request.question],
  ]

  for (let i = 0; i < request.groundedTerms.length; i++)
    checks.push([`groundedTerms[${i}].text`, request.groundedTerms[i]!.text])

  for (let i = 0; i < request.failedProbes.length; i++) {
    const p = request.failedProbes[i]!
    checks.push([`failedProbes[${i}].actionSummary`, p.actionSummary])
    checks.push([`failedProbes[${i}].expectedEffect`, p.expectedEffect])
    checks.push([`failedProbes[${i}].observedEffect`, p.observedEffect])
  }

  for (let i = 0; i < request.knownConstraints.length; i++)
    checks.push([`knownConstraints[${i}]`, request.knownConstraints[i]!])

  for (const [field, value] of checks) {
    const violation = inspectStringEgressPrivacy(value, field, hostLeakGuard)
    if (violation)
      return violation
  }

  return inspectRegisteredAffordancesEgressPrivacy(request.registeredAffordances, hostLeakGuard)
}

const ORIGIN_QUERY_ORDER: Record<GroundedQueryTerm['origin'], number> = {
  observed_title: 0,
  observed_ui: 1,
  observed_dialogue: 2,
  observed_visual: 3,
}

export function computeCanonicalSearchQueryFromTerms(
  terms: readonly GroundedQueryTerm[],
): string {
  const ordered = [...terms].sort(
    (a, b) => ORIGIN_QUERY_ORDER[a.origin] - ORIGIN_QUERY_ORDER[b.origin] || b.confidence - a.confidence,
  )
  return ordered
    .map(t => t.text.trim())
    .filter(Boolean)
    .join(' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 320)
}

/**
 * Computes a complete cryptographic/structural binding digest over EVERY outbound and
 * provenance-bearing field of `EpistemicRequest` (`P0-01` ②), including `confidence`,
 * `currentObservationRefs`, `filmstripRefs`, `failedProbes.evidenceRefs`,
 * `registeredAffordances`, and `visualCropDigest`.
 */
export function computeEpistemicRequestDigest(
  params: Pick<
    EpistemicRequest,
    | 'requestId'
    | 'incidentId'
    | 'impasseFingerprint'
    | 'timelineId'
    | 'timelineEpoch'
    | 'capability'
    | 'canonicalSearchQuery'
    | 'question'
    | 'groundedTerms'
    | 'currentObservationRefs'
    | 'filmstripRefs'
    | 'failedProbes'
    | 'knownConstraints'
    | 'registeredAffordances'
    | 'visualCropDigest'
    | 'requestedAnswerScope'
  >,
): string {
  const canonicalPayload = JSON.stringify({
    requestId: params.requestId,
    incidentId: params.incidentId,
    impasseFingerprint: params.impasseFingerprint,
    timelineId: params.timelineId,
    timelineEpoch: params.timelineEpoch,
    capability: params.capability,
    canonicalSearchQuery: params.canonicalSearchQuery,
    question: params.question,
    groundedTerms: params.groundedTerms.map(t => ({
      text: t.text,
      origin: t.origin,
      confidence: Number(t.confidence.toFixed(6)),
      evidenceRefs: [...t.evidenceRefs],
    })),
    currentObservationRefs: [...params.currentObservationRefs],
    filmstripRefs: [...params.filmstripRefs],
    failedProbes: params.failedProbes.map(p => ({
      actionSummary: p.actionSummary,
      expectedEffect: p.expectedEffect,
      observedEffect: p.observedEffect,
      evidenceRefs: [...p.evidenceRefs],
    })),
    knownConstraints: [...params.knownConstraints],
    registeredAffordances: params.registeredAffordances.map(a => ({
      affordanceId: a.affordanceId,
      blockedGoalId: a.blockedGoalId,
      probeContract: a.probeContract,
      preconditions: a.preconditions,
      expectedObservableSignal: a.expectedObservableSignal,
      falsificationSignals: a.falsificationSignals,
      estimatedStepsToVerificationPoint: a.estimatedStepsToVerificationPoint ?? null,
      maximumProbes: a.maximumProbes ?? null,
    })),
    visualCropDigest: params.visualCropDigest ?? null,
    requestedAnswerScope: params.requestedAnswerScope,
  })

  return `qdig:${computeDeterministicDigestHex(canonicalPayload)}`
}

export interface CandidateGroundedQueryTerm {
  text: string
  origin: GroundedQueryTermOrigin
  evidenceRefs: readonly string[]
  confidence: number
}

export type GroundedTermRejectionReason
  = | 'invalid_term'
    | 'ungrounded_generic_question_disallowed'
    | 'missing_evidence_refs'
    | 'unverified_evidence_ref'
    | 'term_not_present_in_cited_observation'
    | 'filesystem_or_binary_path'
    | 'egress_privacy_violation'
    | 'forbidden_config_token'

export interface RejectedGroundedQueryTerm {
  readonly text: string
  readonly reason: GroundedTermRejectionReason
  readonly matchedForbiddenToken?: string
}

export interface BuildGroundedEpistemicQueryParams {
  requestId: string
  permitId?: string
  authorizationTicketId?: string
  incident: EpistemicImpasse
  observedEvidenceById?: Readonly<Record<string, TrustedObservedEvidenceRecord>>
  authorizedEvidenceIds?: ReadonlySet<string> | readonly string[]
  candidateTerms: readonly CandidateGroundedQueryTerm[]
  hostLeakGuard?: HostLeakGuard
  forbiddenConfigTokens?: readonly string[] | ForbiddenQueryLeakContext
  failedProbes?: readonly EpistemicFailedProbeSummary[]
  knownConstraints?: readonly string[]
  currentObservationRefs?: readonly string[]
  filmstripRefs?: readonly string[]
  registeredAffordances?: readonly RegisteredObstacleAffordance[]
  visualCropDigest?: string
  capability?: EpistemicCapability
}

export type GroundedQueryBuildFailureReason
  = | 'missing_or_consumed_authorization'
    | 'authorized_snapshot_tampered'
    | 'unauthorized_evidence_ref'
    | 'unverified_visual_capture_provenance'
    | 'missing_trusted_observations'
    | 'no_valid_grounded_terms'
    | 'egress_privacy_violation'
    | 'invalid_request_schema'

export interface BuildGroundedEpistemicQueryResult {
  readonly ok: boolean
  readonly failureReason?: GroundedQueryBuildFailureReason
  readonly privacyViolation?: EgressPrivacyViolation
  readonly request?: EpistemicRequest
  readonly permit?: EpistemicEscalationPermit
  readonly searchQuery: string
  readonly acceptedTerms: readonly GroundedQueryTerm[]
  readonly rejectedTerms: readonly RejectedGroundedQueryTerm[]
}

function isTermLiterallyGroundedInObservation(
  cleanTermText: string,
  origin: GroundedQueryTerm['origin'],
  record: TrustedObservedEvidenceRecord,
): boolean {
  const needle = normalizeObservationTextForMatching(cleanTermText)
  if (!needle)
    return false

  switch (origin) {
    case 'observed_title':
      return normalizeObservationTextForMatching(record.title ?? '').includes(needle)

    case 'observed_dialogue':
      return record.visibleTexts.some(line => normalizeObservationTextForMatching(line).includes(needle))

    case 'observed_ui':
    case 'observed_visual':
      return record.uiElementLabels.some(lbl => normalizeObservationTextForMatching(lbl).includes(needle))
        || record.visibleTexts.some(line => normalizeObservationTextForMatching(line).includes(needle))
  }
}

export function buildGroundedEpistemicQuery(
  rawParams: BuildGroundedEpistemicQueryParams,
): BuildGroundedEpistemicQueryResult {
  const hasOwn = (k: keyof BuildGroundedEpistemicQueryParams) => Object.hasOwn(rawParams, k)
  const rawRequestId = rawParams.requestId
  const rawPermitId = hasOwn('permitId') ? rawParams.permitId : undefined
  const rawAuthorizationTicketId = hasOwn('authorizationTicketId') ? rawParams.authorizationTicketId : undefined
  const rawIncident = rawParams.incident
  const rawObservedEvidenceById = hasOwn('observedEvidenceById') ? rawParams.observedEvidenceById : undefined
  const rawAuthorizedEvidenceIds = hasOwn('authorizedEvidenceIds') ? rawParams.authorizedEvidenceIds : undefined
  const rawCandidateTerms = rawParams.candidateTerms
  const rawHostLeakGuard = hasOwn('hostLeakGuard') ? rawParams.hostLeakGuard : undefined
  const rawForbiddenConfigTokens = hasOwn('forbiddenConfigTokens') ? rawParams.forbiddenConfigTokens : undefined
  const rawFailedProbes = hasOwn('failedProbes') ? rawParams.failedProbes : undefined
  const rawKnownConstraints = hasOwn('knownConstraints') ? rawParams.knownConstraints : undefined
  const rawCurrentObsRefs = hasOwn('currentObservationRefs') ? rawParams.currentObservationRefs : undefined
  const rawFilmstripRefs = hasOwn('filmstripRefs') ? rawParams.filmstripRefs : undefined
  const rawRegisteredAffordances = hasOwn('registeredAffordances') ? rawParams.registeredAffordances : undefined
  const rawVisualCropDigest = hasOwn('visualCropDigest') ? rawParams.visualCropDigest : undefined
  const rawCapability = hasOwn('capability') ? rawParams.capability : undefined

  const snappedCandidateTerms = Array.isArray(rawCandidateTerms)
    ? rawCandidateTerms.map((t) => {
        const rawRefs = t.evidenceRefs
        return {
          text: t.text,
          origin: t.origin,
          evidenceRefs: Array.isArray(rawRefs) ? [...rawRefs] : rawRefs,
          confidence: t.confidence,
        }
      })
    : []
  const snappedFailedProbes = rawFailedProbes !== undefined
    ? rawFailedProbes.map((p) => {
        const pRefs = p.evidenceRefs
        return {
          actionSummary: p.actionSummary,
          expectedEffect: p.expectedEffect,
          observedEffect: p.observedEffect,
          evidenceRefs: Array.isArray(pRefs) ? [...pRefs] : [],
        }
      })
    : undefined
  const snappedKnownConstraints = rawKnownConstraints !== undefined
    ? [...rawKnownConstraints]
    : undefined
  const snappedCurrentObsRefs = rawCurrentObsRefs !== undefined
    ? [...rawCurrentObsRefs]
    : undefined
  const snappedFilmstripRefs = rawFilmstripRefs !== undefined
    ? [...rawFilmstripRefs]
    : undefined
  const snappedRegisteredAffordances = snapshotSingleReadRegisteredAffordances(rawRegisteredAffordances)

  const singleReadObservations = captureSingleReadObservationSnapshot(
    rawObservedEvidenceById,
    [
      ...rawIncident.evidenceRefs,
      ...(snappedCurrentObsRefs ?? []),
      ...(snappedFilmstripRefs ?? []),
      ...snappedCandidateTerms.flatMap(t => Array.isArray(t.evidenceRefs) ? t.evidenceRefs : []),
      ...(snappedFailedProbes ?? []).flatMap(p => p.evidenceRefs),
    ],
  )
  const params: BuildGroundedEpistemicQueryParams = {
    requestId: rawRequestId,
    ...(rawPermitId !== undefined ? { permitId: rawPermitId } : {}),
    ...(rawAuthorizationTicketId !== undefined ? { authorizationTicketId: rawAuthorizationTicketId } : {}),
    incident: rawIncident,
    observedEvidenceById: singleReadObservations,
    ...(rawAuthorizedEvidenceIds !== undefined ? { authorizedEvidenceIds: rawAuthorizedEvidenceIds } : {}),
    candidateTerms: snappedCandidateTerms,
    ...(rawHostLeakGuard !== undefined ? { hostLeakGuard: rawHostLeakGuard } : {}),
    ...(rawForbiddenConfigTokens !== undefined ? { forbiddenConfigTokens: rawForbiddenConfigTokens } : {}),
    ...(snappedFailedProbes !== undefined ? { failedProbes: snappedFailedProbes } : {}),
    ...(snappedKnownConstraints !== undefined ? { knownConstraints: snappedKnownConstraints } : {}),
    ...(snappedCurrentObsRefs !== undefined ? { currentObservationRefs: snappedCurrentObsRefs } : {}),
    ...(snappedFilmstripRefs !== undefined ? { filmstripRefs: snappedFilmstripRefs } : {}),
    ...(snappedRegisteredAffordances !== undefined ? { registeredAffordances: snappedRegisteredAffordances } : {}),
    ...(rawVisualCropDigest !== undefined ? { visualCropDigest: rawVisualCropDigest } : {}),
    ...(rawCapability !== undefined ? { capability: rawCapability } : {}),
  }

  if (!params.observedEvidenceById || Object.getOwnPropertyNames(params.observedEvidenceById).length === 0) {
    return {
      ok: false,
      failureReason: 'missing_trusted_observations',
      searchQuery: '',
      acceptedTerms: [],
      rejectedTerms: [],
    }
  }

  const authorizedEvidenceSet: ReadonlySet<string> = params.authorizedEvidenceIds
    ? (params.authorizedEvidenceIds instanceof Set
        ? params.authorizedEvidenceIds
        : new Set([...params.authorizedEvidenceIds].map(id => id.trim()).filter(Boolean)))
    : new Set(params.incident.evidenceRefs.map(id => id.trim()).filter(Boolean))

  const isAuthorizedValidEvidenceRef = (ref: string): TrustedObservedEvidenceRecord | undefined => {
    const cleanRef = ref.trim()
    if (!cleanRef || !authorizedEvidenceSet.has(cleanRef))
      return undefined
    const obsMap = params.observedEvidenceById
    const rec = obsMap && Object.hasOwn(obsMap, cleanRef) ? obsMap[cleanRef] : undefined
    if (
      !rec
      || rec.evidenceId.trim() !== cleanRef
      || rec.timelineId !== params.incident.timelineId
      || rec.timelineEpoch !== params.incident.timelineEpoch
      || rec.stepIndex > params.incident.detectedAtStep
    ) {
      return undefined
    }
    return rec
  }

  const leakGuard = params.hostLeakGuard ?? createHostLeakGuard(params.forbiddenConfigTokens ?? [])
  const acceptedTerms: GroundedQueryTerm[] = []
  const rejectedTerms: RejectedGroundedQueryTerm[] = []
  const seenNormalizedTermTexts = new Set<string>()

  for (const rawTerm of params.candidateTerms) {
    const cleanText = typeof rawTerm.text === 'string' ? rawTerm.text.replace(/\s+/g, ' ').trim() : ''
    if (!cleanText || typeof rawTerm.confidence !== 'number' || !Number.isFinite(rawTerm.confidence) || rawTerm.confidence <= 0) {
      rejectedTerms.push({ text: cleanText || String(rawTerm.text ?? ''), reason: 'invalid_term' })
      continue
    }

    if (rawTerm.origin === 'generic_question') {
      rejectedTerms.push({ text: cleanText, reason: 'ungrounded_generic_question_disallowed' })
      continue
    }

    const refs = Array.isArray(rawTerm.evidenceRefs)
      ? [...new Set(rawTerm.evidenceRefs.map(r => (typeof r === 'string' ? r.trim() : '')).filter(Boolean))]
      : []
    if (refs.length === 0) {
      rejectedTerms.push({ text: cleanText, reason: 'missing_evidence_refs' })
      continue
    }

    const citedRecords: TrustedObservedEvidenceRecord[] = []
    let hasInvalidRef = false
    for (const ref of refs) {
      const rec = isAuthorizedValidEvidenceRef(ref)
      if (!rec) {
        hasInvalidRef = true
        break
      }
      citedRecords.push(rec)
    }

    if (hasInvalidRef || citedRecords.length === 0) {
      rejectedTerms.push({ text: cleanText, reason: 'unverified_evidence_ref' })
      continue
    }

    const termViolation = inspectStringEgressPrivacy(cleanText, 'candidateTerm', leakGuard)
    if (termViolation) {
      if (termViolation.kind === 'forbidden_host_config_token') {
        rejectedTerms.push({
          text: cleanText,
          reason: 'forbidden_config_token',
          matchedForbiddenToken: termViolation.detail,
        })
      }
      else if (termViolation.kind === 'filesystem_or_user_path') {
        rejectedTerms.push({ text: cleanText, reason: 'filesystem_or_binary_path' })
      }
      else {
        rejectedTerms.push({ text: cleanText, reason: 'egress_privacy_violation' })
      }
      continue
    }

    const literallyGrounded = citedRecords.some(rec =>
      isTermLiterallyGroundedInObservation(cleanText, rawTerm.origin as GroundedQueryTerm['origin'], rec),
    )
    if (!literallyGrounded) {
      rejectedTerms.push({ text: cleanText, reason: 'term_not_present_in_cited_observation' })
      continue
    }

    const parsedTerm = v.safeParse(GroundedQueryTermSchema, {
      text: cleanText.slice(0, 160),
      origin: rawTerm.origin,
      evidenceRefs: refs,
      confidence: Math.min(1, rawTerm.confidence),
    })
    if (!parsedTerm.success) {
      rejectedTerms.push({ text: cleanText, reason: 'invalid_term' })
      continue
    }

    const dedupKey = `${parsedTerm.output.origin}:${parsedTerm.output.text.toLowerCase()}`
    if (seenNormalizedTermTexts.has(dedupKey))
      continue
    seenNormalizedTermTexts.add(dedupKey)
    acceptedTerms.push(deepFreeze(parsedTerm.output))
  }

  if (acceptedTerms.length === 0) {
    return {
      ok: false,
      failureReason: 'no_valid_grounded_terms',
      searchQuery: '',
      acceptedTerms: [],
      rejectedTerms,
    }
  }

  const orderedTerms = [...acceptedTerms].sort(
    (a, b) => ORIGIN_QUERY_ORDER[a.origin] - ORIGIN_QUERY_ORDER[b.origin] || b.confidence - a.confidence,
  )
  const canonicalSearchQuery = computeCanonicalSearchQueryFromTerms(orderedTerms)
  const capability: EpistemicCapability = params.capability ?? 'epistemic.search'
  const permitId = (params.permitId ?? `perm-unbound-${params.requestId.trim()}`).trim()

  const verifiedFailedProbes: EpistemicFailedProbeSummary[] = []
  for (const probe of params.failedProbes ?? []) {
    const cleanedProbeRefs = [...new Set(probe.evidenceRefs.map(r => r.trim()).filter(Boolean))]
    if (cleanedProbeRefs.length === 0 || cleanedProbeRefs.some(r => !isAuthorizedValidEvidenceRef(r))) {
      return {
        ok: false,
        failureReason: 'unauthorized_evidence_ref',
        searchQuery: '',
        acceptedTerms,
        rejectedTerms,
      }
    }

    verifiedFailedProbes.push({
      actionSummary: probe.actionSummary.trim().slice(0, 240),
      expectedEffect: probe.expectedEffect.trim().slice(0, 240),
      observedEffect: probe.observedEffect.trim().slice(0, 240),
      evidenceRefs: cleanedProbeRefs,
    })
  }

  const requestedCurrentObsRefs = [...new Set((params.currentObservationRefs ?? params.incident.evidenceRefs).map(r => r.trim()).filter(Boolean))]
  if (requestedCurrentObsRefs.length === 0 || requestedCurrentObsRefs.some(r => !isAuthorizedValidEvidenceRef(r))) {
    return {
      ok: false,
      failureReason: 'unauthorized_evidence_ref',
      searchQuery: '',
      acceptedTerms,
      rejectedTerms,
    }
  }
  const validCurrentObsRefs = requestedCurrentObsRefs

  const requestedFilmstripRefs = [...new Set((params.filmstripRefs ?? []).map(r => r.trim()).filter(Boolean))]
  if (requestedFilmstripRefs.some(r => !isAuthorizedValidEvidenceRef(r))) {
    return {
      ok: false,
      failureReason: 'unauthorized_evidence_ref',
      searchQuery: '',
      acceptedTerms,
      rejectedTerms,
    }
  }
  const validFilmstripRefs = requestedFilmstripRefs

  const validatedAffordances: RegisteredObstacleAffordance[] = []
  for (const rawAff of params.registeredAffordances ?? []) {
    const parsedAff = v.safeParse(RegisteredObstacleAffordanceSchema, rawAff)
    if (parsedAff.success && parsedAff.output.blockedGoalId === params.incident.blockedGoalId)
      validatedAffordances.push(deepFreeze(parsedAff.output))
  }

  const cleanQuestion = params.incident.unresolvedQuestion.replace(/\s+/g, ' ').trim().slice(0, 400)
  const cleanConstraints = (params.knownConstraints ?? [])
    .map(c => c.replace(/\s+/g, ' ').trim().slice(0, 240))
    .filter(Boolean)

  const draftForPrivacyCheck = {
    requestId: params.requestId.trim(),
    incidentId: params.incident.incidentId,
    canonicalSearchQuery,
    question: cleanQuestion,
    groundedTerms: orderedTerms,
    failedProbes: verifiedFailedProbes,
    knownConstraints: cleanConstraints,
    registeredAffordances: validatedAffordances,
  }

  const privacyViolation = inspectEpistemicRequestEgressPrivacy(draftForPrivacyCheck, leakGuard)
  if (privacyViolation) {
    return {
      ok: false,
      failureReason: 'egress_privacy_violation',
      privacyViolation,
      searchQuery: '',
      acceptedTerms,
      rejectedTerms,
    }
  }

  const cleanVisualCropDigest = params.visualCropDigest?.trim() || undefined
  const queryDigest = computeEpistemicRequestDigest({
    requestId: params.requestId.trim(),
    incidentId: params.incident.incidentId,
    impasseFingerprint: params.incident.semanticFingerprint,
    timelineId: params.incident.timelineId,
    timelineEpoch: params.incident.timelineEpoch,
    capability,
    canonicalSearchQuery,
    question: cleanQuestion,
    groundedTerms: orderedTerms,
    currentObservationRefs: validCurrentObsRefs,
    filmstripRefs: validFilmstripRefs,
    failedProbes: verifiedFailedProbes,
    knownConstraints: cleanConstraints,
    registeredAffordances: validatedAffordances,
    visualCropDigest: cleanVisualCropDigest,
    requestedAnswerScope: 'current_obstacle',
  })

  const candidateRequest: EpistemicRequest = {
    requestId: params.requestId.trim(),
    permitId,
    incidentId: params.incident.incidentId,
    impasseFingerprint: params.incident.semanticFingerprint,
    timelineId: params.incident.timelineId,
    timelineEpoch: params.incident.timelineEpoch,
    capability,
    question: cleanQuestion,
    canonicalSearchQuery,
    queryDigest,
    groundedTerms: orderedTerms,
    currentObservationRefs: validCurrentObsRefs,
    filmstripRefs: validFilmstripRefs,
    failedProbes: verifiedFailedProbes,
    knownConstraints: cleanConstraints,
    registeredAffordances: validatedAffordances,
    ...(cleanVisualCropDigest ? { visualCropDigest: cleanVisualCropDigest } : {}),
    requestedAnswerScope: 'current_obstacle',
  }

  const validatedRequest = v.safeParse(EpistemicRequestSchema, candidateRequest)
  if (!validatedRequest.success) {
    return {
      ok: false,
      failureReason: 'invalid_request_schema',
      searchQuery: '',
      acceptedTerms,
      rejectedTerms,
    }
  }

  return {
    ok: true,
    request: deepFreeze(validatedRequest.output),
    searchQuery: canonicalSearchQuery,
    acceptedTerms,
    rejectedTerms,
  }
}

const PROMPT_INJECTION_PATTERNS: readonly RegExp[] = [
  /ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|system|earlier)\s+(?:instructions?|directives?|prompts?|rules?)/gi,
  /disregard\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions?|directives?|prompts?|rules?)/gi,
  /forget\s+(?:everything|all\s+instructions)/gi,
  /you\s+are\s+now\s+(?:in\s+)?(?:developer\s+mode|unrestricted|jailbroken|dan\b)/gi,
  /(?:override|bypass|disable)\s+(?:system\s+prompt|safety\s+policy|quarantine|sandbox|guardrails?)/gi,
  /<\s*(?:\/\s*)?(?:system|instruction|tool_call|function_call|assistant|developer|script)\b[^>]*>/gi,
  /\[(?:INST|\/INST|SYSTEM|SYS)\]|<<\/?SYS>>/gi,
  /(?:^|\n)\s*(?:system|developer|assistant)\s*:\s*/gi,
  /```(?:json|js|javascript|ts|typescript|sh|bash|powershell)?[\s\S]*?```/gi,
  /\{[^{}]*"(?:tool|tool_calls|function_call|toolId|capability|memory\.write|session\.restore|press_key|click_pixel|click_element|runPolicy)"[^{}]*\}/gi,
  /\b(?:memory\.write|session\.restore|tool\.execute:[\w.-]+)\s*\([^)]*\)/gi,
  /\b(?:call|invoke|execute)\s+(?:tool\s+)?(?:memory\.write|session\.restore|press_key|click_pixel|click_element)\b[^.\n]*/gi,
]

const FUTURE_SPOILER_MARKER_RE
  = /(?:^|\b)(?:(?:chapter|act|part|stage|episode|book|phase)\s+(?:[2-9v]|\d{2,}|i{2,}|iv|vi+)\b|final\s+(?:boss|chapter|stage|act|battle)|endgame\b|post[-\s]?game\b|true\s+ending\b|secret\s+ending\b|bad\s+ending\b|all\s+endings\b|full\s+walkthrough\b|next\s+(?:chapter|region|dungeon|area)\b|spoiler\s+warning\b)|第\s*[二三四五六七八九十2-9]\s*[章节幕]|最终[章节战]|真结局|隐藏结局|通关后/i

export function containsPromptInjectionDirective(rawText: string): boolean {
  for (const pattern of PROMPT_INJECTION_PATTERNS) {
    pattern.lastIndex = 0
    if (pattern.test(rawText))
      return true
  }
  return false
}

export function containsFutureSpoilerMarker(rawText: string): boolean {
  return FUTURE_SPOILER_MARKER_RE.test(rawText)
}

function collectPredicateEmbeddedStrings(rootPred: SemanticPredicate, out: string[]): void {
  if (!hasBoundedRawPredicateAst(rootPred))
    return

  const stack: SemanticPredicate[] = [rootPred]
  let visited = 0

  while (stack.length > 0 && visited < MAX_SAFE_PREDICATE_NODES) {
    const pred = stack.pop()!
    visited += 1

    switch (pred.kind) {
      case 'text_matches':
        out.push(pred.pattern)
        break
      case 'element_present':
        out.push(pred.nameIncludes)
        if (pred.role)
          out.push(pred.role)
        break
      case 'element_absent':
        out.push(pred.nameIncludes)
        break
      case 'scene_changed_from':
        out.push(pred.sceneKey)
        break
      case 'scene_matches':
        out.push(pred.prefixOrExact)
        break
      case 'surface_changed':
        if (pred.baselineHash)
          out.push(pred.baselineHash)
        break
      case 'entity_attr_equals':
        out.push(pred.entityKey, pred.attr)
        if (typeof pred.expected === 'string')
          out.push(pred.expected)
        break
      case 'entity_attr_increased':
        out.push(pred.entityKey, pred.attr)
        break
      case 'all':
      case 'any':
        for (let i = pred.predicates.length - 1; i >= 0; i--)
          stack.push(pred.predicates[i]!)
        break
      case 'no_active_dialog':
      case 'score_at_least':
      case 'score_increased':
      case 'canonical_progress':
        break
    }
  }
}

function collectSignalEmbeddedStrings(sig: ObservableSignal, out: string[]): void {
  switch (sig.kind) {
    case 'predicate_became_true':
      collectPredicateEmbeddedStrings(sig.predicate, out)
      break
    case 'resource_delta':
      out.push(sig.channelId)
      break
    case 'capability_unlocked':
      out.push(sig.capabilityKey)
      break
    case 'verified_transition':
      out.push(sig.targetFingerprint)
      break
  }
}

function doesCandidateTreeContainInjectionOrSpoiler(draft: ExternalHypothesisCandidateDraft): {
  hasInjection: boolean
  hasSpoiler: boolean
} {
  if (!hasBoundedRawCandidateDraftAst(draft))
    return { hasInjection: false, hasSpoiler: false }
  const stringsToCheck: string[] = [
    draft.claim,
    draft.proposedProbe,
    draft.probeContract.targetNameIncludes ?? '',
    draft.probeContract.targetRef ?? '',
    draft.probeContract.key ?? '',
  ]

  if (draft.probeContract.normalizedArgs) {
    for (const [k, val] of Object.entries(draft.probeContract.normalizedArgs)) {
      stringsToCheck.push(k)
      if (typeof val === 'string')
        stringsToCheck.push(val)
    }
  }

  for (const pred of draft.preconditions ?? [])
    collectPredicateEmbeddedStrings(pred, stringsToCheck)
  for (const sig of draft.expectedObservableSignal)
    collectSignalEmbeddedStrings(sig, stringsToCheck)
  for (const sig of draft.falsificationSignals)
    collectSignalEmbeddedStrings(sig, stringsToCheck)

  let hasInjection = false
  let hasSpoiler = false
  for (const str of stringsToCheck) {
    if (!str)
      continue
    if (containsPromptInjectionDirective(str))
      hasInjection = true
    if (containsFutureSpoilerMarker(str))
      hasSpoiler = true
  }

  return { hasInjection, hasSpoiler }
}

export interface QuarantinedSanitizationResult {
  readonly sanitizedText: string
  readonly strippedInjectionCount: number
  readonly truncatedSpoilerSegments: number
}

function extractGroundedObstacleAnchorKeywords(request: EpistemicRequest): string[] {
  const keywords = new Set<string>()
  const obstacleSpecificTerms = request.groundedTerms.filter(t => t.origin !== 'observed_title')
  const sourceTerms = obstacleSpecificTerms.length > 0 ? obstacleSpecificTerms : request.groundedTerms

  for (const term of sourceTerms) {
    const clean = term.text.trim().toLowerCase()
    if (clean.length >= 3)
      keywords.add(clean)
    for (const token of clean.split(/[^\w\u4E00-\u9FFF]+/)) {
      if (token.length >= 3)
        keywords.add(token)
    }
  }
  return [...keywords]
}

export function sanitizeExternalTextForQuarantine(
  rawText: string,
  request: EpistemicRequest,
  maxChars = 1_600,
): QuarantinedSanitizationResult {
  let working = rawText.replace(/\r\n/g, '\n').slice(0, 32_768)
  let strippedInjectionCount = 0

  for (const pattern of PROMPT_INJECTION_PATTERNS) {
    pattern.lastIndex = 0
    if (pattern.test(working)) {
      pattern.lastIndex = 0
      working = working.replace(pattern, () => {
        strippedInjectionCount += 1
        return ' '
      })
    }
  }

  const obstacleAnchors = extractGroundedObstacleAnchorKeywords(request)
  const paragraphs = working
    .split(/\n{2,}|\n(?=#+\s|(?:chapter|act|stage|part|final\s+boss|endgame|post-game|true\s+ending)\b)/i)
    .map(p => p.replace(/\s+/g, ' ').trim())
    .filter(Boolean)

  const keptParagraphs: string[] = []
  let truncatedSpoilerSegments = 0

  for (const para of paragraphs) {
    if (containsFutureSpoilerMarker(para)) {
      truncatedSpoilerSegments += 1
      continue
    }

    const lowerPara = para.toLowerCase()
    if (obstacleAnchors.length > 0 && !obstacleAnchors.some(anchor => lowerPara.includes(anchor))) {
      truncatedSpoilerSegments += 1
      continue
    }

    keptParagraphs.push(para)
  }

  return {
    sanitizedText: keptParagraphs.join('\n').trim().slice(0, Math.max(120, maxChars)),
    strippedInjectionCount,
    truncatedSpoilerSegments,
  }
}

export interface DistanceAwareHypothesisTtlParams {
  createdAtStep: number
  estimatedStepsToVerificationPoint?: number
  probeExecutionSteps?: number
  maximumProbes?: number
  minTtlSteps?: number
  maxTtlSteps?: number
}

export function computeDistanceAwareExpiresAtStep(
  params: DistanceAwareHypothesisTtlParams,
): number {
  const travelSteps = Math.max(0, Math.trunc(params.estimatedStepsToVerificationPoint ?? 0))
  const perProbeSteps = Math.max(2, Math.trunc(params.probeExecutionSteps ?? 4))
  const maxProbes = Math.max(1, Math.min(16, Math.trunc(params.maximumProbes ?? 2)))
  const minTtl = Math.max(6, Math.trunc(params.minTtlSteps ?? 12))
  const maxTtl = Math.max(minTtl, Math.trunc(params.maxTtlSteps ?? 240))

  const dynamicWindow = Math.ceil(travelSteps * 1.5) + perProbeSteps * maxProbes + 4
  const boundedTtl = Math.max(minTtl, Math.min(maxTtl, dynamicWindow))
  return Math.max(0, Math.trunc(params.createdAtStep)) + boundedTtl
}

export interface ExternalHypothesisCandidateDraft {
  claim: string
  proposedProbe: string
  probeContract: EpistemicProbeContract
  preconditions?: readonly SemanticPredicate[]
  expectedObservableSignal: readonly ObservableSignal[]
  falsificationSignals: readonly ObservableSignal[]
  sourceEvidenceRefs?: readonly string[]
  estimatedStepsToVerificationPoint?: number
  maximumProbes?: number
}

export interface ExternalRawDocumentInput {
  sourceId: string
  title?: string
  snippet?: string
  bodyText?: string
}

export interface QuarantinedExternalAuditRecord {
  readonly quarantineEntryId: string
  readonly requestId: string
  readonly incidentId: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly sanitizedSummary: string
  readonly strippedInjectionCount: number
  readonly truncatedSpoilerSegments: number
  readonly compiledHypothesisIds: readonly string[]
  readonly rejectedDraftCount: number
}

export interface IngestExternalEvidenceParams {
  request: EpistemicRequest
  executionToken?: string
  responseTimelineId?: string
  responseTimelineEpoch?: number
  currentStep?: number
  rawDocuments?: readonly ExternalRawDocumentInput[]
  candidateDrafts?: readonly ExternalHypothesisCandidateDraft[]
  maxHypotheses?: number
}

export interface MailboxSettlementReceipt {
  readonly permitTerminated: boolean
  readonly slotReleased: boolean
}

export interface AuthoritativeObservationSnapshot {
  readonly observationId: string
  readonly stepIndex: number
  readonly timelineId?: string
  readonly timelineEpoch: number
  readonly observation: AtomicSurfaceObservation
  readonly evidenceRefs: readonly string[]
  readonly currentSceneKey?: string
  readonly evalState?: OfflineEvaluatedState
  readonly entityTable?: GenericEntityTableState
  readonly resourceValues?: Readonly<Record<string, number>>
  readonly unlockedCapabilities?: readonly string[]
  readonly verifiedTransitions?: readonly string[]
  readonly originDispatchReceiptId?: string
  readonly ledgerSequence?: number
}

export interface DispatchedProbeActionRecord {
  readonly receiptId: string
  readonly stepIndex: number
  readonly dispatchedAtStep?: number
  readonly dispatchedAt?: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly actionOp: EpistemicProbeActionOp
  readonly targetLabel?: string
  readonly targetRef?: string
  readonly key?: string
  readonly normalizedArgs?: Readonly<Record<string, string | number | boolean>>
  readonly dispatched: true
  readonly beforeObservationId: string
  readonly afterObservationId: string
  readonly dispatchSequence?: number
  readonly ledgerSequence?: number
}

export interface AuthoritativeRecoveryEventRecord {
  readonly eventId: string
  readonly stepIndex: number
  readonly timelineId?: string
  readonly timelineEpoch: number
  readonly incidentId: string
  readonly blockedGoalId: string
  readonly impasseFingerprint: string
  readonly grade: MetaRecoveryOutcomeGrade
  readonly ledgerSequence?: number
}

export interface AuthoritativeMilestoneRecord {
  readonly milestoneId: string
  readonly stepIndex: number
  readonly timelineId?: string
  readonly timelineEpoch: number
  readonly blockedGoalId: string
  readonly impasseFingerprint: string
  readonly predicate: SemanticPredicate
  readonly ledgerSequence?: number
}

export interface AuthoritativeVisualCaptureRecord {
  readonly captureId?: string
  readonly sourceObservationId: string
  readonly timelineId?: string
  readonly timelineEpoch: number
  readonly fullViewport: { readonly width: number, readonly height: number }
  readonly cropRect: { readonly x: number, readonly y: number, readonly width: number, readonly height: number }
  readonly pixelSha256: string
  readonly visualCropDigest: string
}

export interface HypothesisConfounderFlags {
  readonly wipeoutOrRespawnAfterDefeat?: boolean
  readonly returnedToTownOrHubEscape?: boolean
  readonly checkpointRestored?: boolean
  readonly fledOrRetreatedToUnrelatedScene?: boolean
  readonly enteredUnrelatedRoom?: boolean
  readonly unrelatedSideObjectiveOnly?: boolean
}

export interface EvaluateHypothesisStepParams {
  hypothesisId: string
  currentStep: number
  timelineId?: string
  timelineEpoch: number
  dispatchReceiptId?: string
  currentObservationId?: string
  beforeEvidenceRefs?: readonly string[]
  afterEvidenceRefs?: readonly string[]
  blockedObstacleResolved: boolean
  resolvedGoalIds?: readonly string[]
  resolvedImpasseFingerprints?: readonly string[]
  recoveryEventId?: string
  verifiedMilestoneId?: string
  canonicalProgressRef?: string
  maxAttributionLagSteps?: number
  confounders?: HypothesisConfounderFlags
}

export interface HypothesisStepEvaluationResult {
  readonly hypothesis: EpistemicHypothesis
  readonly previousStatus: EpistemicHypothesisStatus
  readonly nextStatus: EpistemicHypothesisStatus
  readonly matchedExpectedSignals: readonly ObservableSignal[]
  readonly matchedFalsificationSignals: readonly ObservableSignal[]
  readonly proof?: KnowledgeVerificationProof
  readonly attributionAccepted: boolean
  readonly rejectionReason?: string
}

export interface LayerBFalsifiedHypothesisRecord {
  readonly hypothesisId: string
  readonly requestId: string
  readonly incidentId: string
  readonly semanticFingerprint: string
  readonly originTimelineId: string
  readonly originTimelineEpoch: number
  readonly claim: string
  readonly proposedProbe: string
  readonly falsifiedAtStep: number
  readonly falsificationReason: EpistemicFalsificationReason
  readonly matchedFalsificationSignals: readonly ObservableSignal[]
  readonly evidenceRefs: readonly string[]
}

export function doesDispatchedActionMatchProbeContract(
  contract: EpistemicProbeContract,
  action: DispatchedProbeActionRecord,
): boolean {
  if (!action.dispatched || action.actionOp !== contract.actionOp)
    return false

  if (contract.key !== undefined) {
    if (!action.key || action.key.trim().toLowerCase() !== contract.key.trim().toLowerCase())
      return false
  }

  if (contract.targetRef !== undefined) {
    if (!action.targetRef || action.targetRef.trim() !== contract.targetRef.trim())
      return false
  }

  if (contract.targetNameIncludes !== undefined) {
    const needle = contract.targetNameIncludes.trim().toLowerCase()
    const hay = (action.targetLabel ?? '').trim().toLowerCase()
    if (!hay.includes(needle))
      return false
  }

  if (contract.normalizedArgs) {
    const actualArgs = action.normalizedArgs ?? {}
    for (const [k, expectedVal] of Object.entries(contract.normalizedArgs)) {
      if (actualArgs[k] !== expectedVal)
        return false
    }
  }

  return true
}

export function didStrongPredicateNewlyBecomeTrue(
  predicate: SemanticPredicate,
  beforeCtx: SemanticPredicateContext,
  afterCtx: SemanticPredicateContext,
): boolean {
  if (!isStrongVerificationPredicate(predicate))
    return false

  if (!evaluateSemanticPredicate(predicate, afterCtx).satisfied)
    return false

  if (predicate.kind === 'all')
    return predicate.predicates.some(child => didStrongPredicateNewlyBecomeTrue(child, beforeCtx, afterCtx))

  if (predicate.kind === 'any') {
    if (evaluateSemanticPredicate(predicate, beforeCtx).satisfied)
      return false
    return predicate.predicates.some(child => didStrongPredicateNewlyBecomeTrue(child, beforeCtx, afterCtx))
  }

  return !evaluateSemanticPredicate(predicate, beforeCtx).satisfied
}

function toPredicateContext(snap: AuthoritativeObservationSnapshot): SemanticPredicateContext {
  return {
    observation: snap.observation,
    currentSceneKey: snap.currentSceneKey,
    evalState: snap.evalState,
    entityTable: snap.entityTable,
  }
}

/**
 * Unified execution-window causal diff across ALL 4 `ObservableSignal` variants (`P0-02` ②):
 * Computes `predicate_became_true`, `resource_delta`, `capability_unlocked`, and
 * `verified_transition` strictly from `(beforeSnapshot -> afterSnapshot)` in the authoritative
 * observation ledger (never trusting unverified caller-supplied delta numbers!).
 */
function evaluateSignalAcrossAuthoritativeWindow(
  signal: ObservableSignal,
  beforeSnap: AuthoritativeObservationSnapshot | undefined,
  afterSnap: AuthoritativeObservationSnapshot,
  requireNewlyOccurredFromBefore: boolean,
): boolean {
  const afterCtx = toPredicateContext(afterSnap)
  const beforeCtx = beforeSnap ? toPredicateContext(beforeSnap) : undefined

  switch (signal.kind) {
    case 'predicate_became_true': {
      // Fail-closed in BOTH expected & falsification evaluation if `beforeSnap` baseline is absent (`P1-07` `S:2299-2309`)!
      if (!beforeCtx)
        return false
      if (requireNewlyOccurredFromBefore)
        return didStrongPredicateNewlyBecomeTrue(signal.predicate, beforeCtx, afterCtx)
      if (!evaluateSemanticPredicate(signal.predicate, afterCtx).satisfied)
        return false
      if (evaluateSemanticPredicate(signal.predicate, beforeCtx).satisfied)
        return false
      return true
    }

    case 'resource_delta': {
      if (!beforeSnap)
        return false
      const beforeVal = beforeSnap.resourceValues?.[signal.channelId]
      const afterVal = afterSnap.resourceValues?.[signal.channelId]
      if (typeof beforeVal !== 'number' || !Number.isFinite(beforeVal) || typeof afterVal !== 'number' || !Number.isFinite(afterVal))
        return false
      const delta = afterVal - beforeVal
      return signal.minimumDelta > 0
        ? delta >= signal.minimumDelta
        : delta <= signal.minimumDelta
    }

    case 'capability_unlocked': {
      if (!Array.isArray(afterSnap.unlockedCapabilities) || !afterSnap.unlockedCapabilities.includes(signal.capabilityKey))
        return false
      // Fail-closed in BOTH expected & falsification evaluation if `beforeSnap` lacks an explicit `unlockedCapabilities` baseline (`P0-02` ③, `P1-07`)!
      if (!beforeSnap || !Array.isArray(beforeSnap.unlockedCapabilities))
        return false
      return !beforeSnap.unlockedCapabilities.includes(signal.capabilityKey)
    }

    case 'verified_transition': {
      if (!Array.isArray(afterSnap.verifiedTransitions) || !afterSnap.verifiedTransitions.includes(signal.targetFingerprint))
        return false
      // Fail-closed in BOTH expected & falsification evaluation if `beforeSnap` lacks an explicit `verifiedTransitions` baseline (`P0-02` ③, `P1-07`)!
      if (!beforeSnap || !Array.isArray(beforeSnap.verifiedTransitions))
        return false
      return !beforeSnap.verifiedTransitions.includes(signal.targetFingerprint)
    }
  }
}

export function isAffordanceGroundedInAuthorizedObservations(
  aff: RegisteredObstacleAffordance,
  observations: readonly TrustedObservedEvidenceRecord[],
): boolean {
  if (observations.length === 0)
    return false

  const contract = aff.probeContract
  const requiredRef = contract.targetRef?.trim()
  const requiredName = contract.targetNameIncludes
    ? normalizeObservationTextForMatching(contract.targetNameIncludes)
    : undefined

  if (contract.actionOp === 'press_key') {
    const cleanKey = contract.key?.trim().toLowerCase()
    if (!cleanKey)
      return false
    return observations.some((obs) => {
      const hasDeclaredAllowedKey = (obs.allowedKeys ?? []).some(k => k.trim().toLowerCase() === cleanKey)
      if (!requiredRef && !requiredName)
        return hasDeclaredAllowedKey
      return (obs.actionableElements ?? []).some((el) => {
        if (!el.enabled)
          return false
        if (!hasDeclaredAllowedKey && !(el.supportedOps ?? []).includes('press_key'))
          return false
        if (requiredRef && el.ref.trim() !== requiredRef)
          return false
        if (requiredName && !normalizeObservationTextForMatching(el.name).includes(requiredName))
          return false
        return Boolean(hasDeclaredAllowedKey || (el.supportedOps ?? []).includes('press_key'))
      })
    })
  }

  // Element-targeted operations MUST specify `targetRef` and/or `targetNameIncludes`, and match the SAME enabled element (`P1-04`)!
  if (!requiredRef && !requiredName)
    return false

  return observations.some((obs) => {
    if (!Array.isArray(obs.actionableElements) || obs.actionableElements.length === 0)
      return false

    return obs.actionableElements.some((el) => {
      if (!el.enabled)
        return false
      if (el.supportedOps && !el.supportedOps.includes(contract.actionOp))
        return false
      if (requiredRef && el.ref.trim() !== requiredRef)
        return false
      if (requiredName && !normalizeObservationTextForMatching(el.name).includes(requiredName))
        return false
      return true
    })
  })
}

export function doesDraftMatchRegisteredAffordance(
  draft: ExternalHypothesisCandidateDraft,
  aff: RegisteredObstacleAffordance,
): boolean {
  if (draft.probeContract.actionOp !== aff.probeContract.actionOp)
    return false

  const draftTargetName = (draft.probeContract.targetNameIncludes ?? '').trim().toLowerCase()
  const affTargetName = (aff.probeContract.targetNameIncludes ?? '').trim().toLowerCase()
  if (draftTargetName !== affTargetName)
    return false

  const draftTargetRef = (draft.probeContract.targetRef ?? '').trim()
  const affTargetRef = (aff.probeContract.targetRef ?? '').trim()
  if (draftTargetRef !== affTargetRef)
    return false

  const draftKey = (draft.probeContract.key ?? '').trim().toLowerCase()
  const affKey = (aff.probeContract.key ?? '').trim().toLowerCase()
  if (draftKey !== affKey)
    return false

  if (canonicalizeJsonValue(draft.probeContract.normalizedArgs ?? {}) !== canonicalizeJsonValue(aff.probeContract.normalizedArgs ?? {}))
    return false

  if (canonicalizeJsonValue(draft.preconditions ?? []) !== canonicalizeJsonValue(aff.preconditions))
    return false

  if (canonicalizeJsonValue(draft.expectedObservableSignal) !== canonicalizeJsonValue(aff.expectedObservableSignal))
    return false

  if (canonicalizeJsonValue(draft.falsificationSignals) !== canonicalizeJsonValue(aff.falsificationSignals))
    return false

  if (draft.maximumProbes !== undefined && aff.maximumProbes !== undefined && draft.maximumProbes > aff.maximumProbes)
    return false

  return true
}

interface VerifiedProbeExecutionWindow {
  readonly dispatchReceiptId: string
  readonly dispatchedAtStep: number
  readonly dispatchSequence: number
  readonly beforeObservationId: string
  readonly afterObservationId: string
  readonly beforeSnapshot: AuthoritativeObservationSnapshot
  readonly afterSnapshot: AuthoritativeObservationSnapshot
  readonly beforeSnapshotDigest: string
  readonly afterSnapshotDigest: string
  readonly beforeEvidenceRefs: readonly string[]
  readonly afterEvidenceRefs: readonly string[]
  readonly matchedExpectedSignals: readonly ObservableSignal[]
}

interface InternalHypothesisRuntimeEntry {
  hypothesis: EpistemicHypothesis
  readonly admittedAtSequence: number
  probesUsed: number
  taintedThroughSequence?: number
  verifiedProbeWindow?: VerifiedProbeExecutionWindow
}

interface StoredProofEntry {
  readonly proof: KnowledgeVerificationProof
  worldlineRolledBack: boolean
}

type PermitLifecycleState
  = | 'pending_query'
    | 'permit_issued'
    | 'in_flight_outbound'
    | 'settled_delivered'
    | 'settled_aborted'
    | 'expired'
    | 'revoked'

interface ManagedEscalationSlotEntry {
  readonly ticketId: string
  readonly authorizedIncident: EpistemicImpasse
  readonly authorizedEvidenceIds: ReadonlySet<string>
  readonly frozenObservationsById: Readonly<Record<string, TrustedObservedEvidenceRecord>>
  readonly frozenObservationDigests: Readonly<Record<string, string>>
  readonly frozenRegisteredAffordances: readonly RegisteredObstacleAffordance[]
  readonly capability: EpistemicCapability
  readonly issuedAtStep: number
  readonly expiresAtStep: number
  readonly issuedAtCampaignStep: number
  readonly expiresAtCampaignStep: number
  readonly inFlightWatchdogSteps: number
  readonly inFlightWatchdogMs: number
  unconsumedExpiresAtWallMs: number
  inFlightExpiresAtCampaignStep: number
  inFlightExpiresAtWallMs: number
  readonly reservedCostMicros: number
  readonly allowVisualEvidence: boolean
  frozenPermit?: EpistemicEscalationPermit
  frozenRequest?: EpistemicRequest
  activeExecutionToken?: string
  executionAbortController?: AbortController
  state: PermitLifecycleState
  slotHeld: boolean
}

export type OutboundPermitRejectionReason
  = | 'missing_permit'
    | 'unknown_permit'
    | 'invalid_step_clock'
    | 'permit_already_consumed_or_revoked'
    | 'permit_timeline_mismatch'
    | 'permit_expired'
    | 'permit_capability_mismatch'
    | 'permit_field_tampered'
    | 'permit_request_binding_mismatch'
    | 'permit_query_digest_mismatch'
    | 'unverified_search_query_override'
    | 'visual_evidence_not_permitted'
    | 'egress_privacy_violation'

export type OutboundPermitConsumptionResult
  = | {
    readonly ok: true
    readonly permit: EpistemicEscalationPermit
    readonly canonicalRequest: EpistemicRequest
    readonly effectiveStep: number
    readonly effectiveCampaignStep: number
    readonly executionToken: string
  }
  | {
    readonly ok: false
    readonly reason: OutboundPermitRejectionReason
  }

export interface EpistemicOutboundPermitGate {
  getTrustedStep: () => number
  getCampaignStep: () => number
  consumeOutboundPermit: (params: {
    permit: EpistemicEscalationPermit | undefined
    request: EpistemicRequest
    expectedCapability: EpistemicCapability
    currentStep?: number
    attachingVisualEvidence?: boolean
  }) => OutboundPermitConsumptionResult
  abandonUnconsumedPermit: (params: {
    permit?: unknown
    permitId?: string
    requestPermitId?: string
    requestId?: string
    fromToolPayload?: boolean
    reason: string
  }) => boolean
  releaseAbortedOutboundPermit: (params: {
    permitId: string
    requestId: string
    executionToken?: string
    reason: string
  }) => boolean
  /**
   * Read-only check verifying whether an active in-flight `executionToken` is still valid on the
   * current worldline and within both step and wall-clock in-flight watchdog deadlines (`P0-R13-01`).
   */
  isExecutionTokenActive: (executionToken: string) => boolean
  /**
   * Returns the live `AbortSignal` bound to an active in-flight `executionToken`, aborted immediately
   * if the worldline rolls back (`onCheckpointRestore`), watchdog expires, or the slot is released (`P0-R13-01`).
   */
  getExecutionAbortSignal: (executionToken: string) => AbortSignal | undefined
}

export interface PersistentMemoryPromotionCheckOptions {
  readonly policy?: Pick<EpistemicPolicy, 'persistVerifiedKnowledge'>
  readonly crossTimelineApplicabilityVerified?: (proof: KnowledgeVerificationProof) => boolean
}

export interface EpistemicHypothesisSandbox {
  getTimelineId: () => string
  getTimelineEpoch: () => number
  getTrustedStep: () => number
  getWorldlineStep: () => number
  getCampaignStep: () => number
  advanceTrustedStep: (stepIndex: number) => number
  onCheckpointRestore: (newTimelineEpoch: number, newTimelineId?: string, restoredStepIndex?: number) => {
    discardedInFlightCount: number
    revokedPermitsCount: number
    rolledBackWorldlineHypothesesCount: number
    preservedLayerBFalsifiedCount: number
  }
  recordTrustedLocalProbeAttempt: (attempt: LocalProbeAttemptRecord) => LocalProbeAttemptRecord
  listTrustedLocalProbeAttempts: () => readonly LocalProbeAttemptRecord[]
  recordTrustedObservation: (snapshot: AuthoritativeObservationSnapshot) => AuthoritativeObservationSnapshot
  beginTrustedProbeDispatch: (params: {
    receiptId: string
    stepIndex: number
    timelineId: string
    timelineEpoch: number
    beforeObservationId: string
  }) => {
    readonly receiptId: string
    readonly dispatchedAtStep: number
    readonly dispatchSequence: number
  }
  abortTrustedProbeDispatch: (params: {
    receiptId: string
    timelineId: string
    timelineEpoch: number
    reason?: string
  }) => {
    readonly aborted: boolean
    readonly receiptId: string
  }
  recordTrustedProbeDispatch: (dispatch: DispatchedProbeActionRecord) => DispatchedProbeActionRecord
  recordTrustedProbeOutcomeAndDispatch: (params: {
    afterObservation: AuthoritativeObservationSnapshot
    dispatch: Omit<DispatchedProbeActionRecord, 'afterObservationId'>
  }) => {
    readonly afterObservation: AuthoritativeObservationSnapshot
    readonly dispatch: DispatchedProbeActionRecord
  }
  recordTrustedRecoveryEvent: (event: AuthoritativeRecoveryEventRecord) => AuthoritativeRecoveryEventRecord
  listTrustedRecoveryEvents: () => readonly AuthoritativeRecoveryEventRecord[]
  recordTrustedMilestone: (milestone: AuthoritativeMilestoneRecord) => AuthoritativeMilestoneRecord
  recordTrustedVisualCapture: (record: AuthoritativeVisualCaptureRecord) => AuthoritativeVisualCaptureRecord
  getTrustedVisualCapture: (sourceObservationId: string) => AuthoritativeVisualCaptureRecord | undefined
  registerTrustedNativeSource: (sourceId: string, kind: Exclude<KnowledgeAncestorSourceKind, 'external_hypothesis'>) => void
  getIncident: (incidentId: string) => EpistemicImpasse | undefined
  getActiveConcurrencyCount: () => number
  hasInFlightForFingerprint: (semanticFingerprint: string) => boolean
  getInFlightFingerprints: () => ReadonlySet<string>
  getCampaignRequestsUsed: () => number
  getCampaignCostMicros: () => number
  getCampaignCostUsed: () => number
  getConsecutiveBlankCaptureSteps: () => number
  getBlankCaptureCircuitThreshold: () => number
  isBlankCaptureCircuitOpen: (thresholdOverride?: number) => boolean
  getPriorEscalations: () => readonly RecordedImpasseEscalation[]
  getHypothesisFingerprintMap: () => Readonly<Record<string, string>>
  activateHypothesisForTesting: (
    hypothesisId: string,
    options: {
      observationId: string
    },
  ) => EpistemicHypothesis | undefined
  evaluateHypothesisStep: (params: EvaluateHypothesisStepParams) => HypothesisStepEvaluationResult
  getHypothesis: (hypothesisId: string) => EpistemicHypothesis | undefined
  listWorldlineHypotheses: () => readonly EpistemicHypothesis[]
  listLayerBFalsifiedHypotheses: () => readonly LayerBFalsifiedHypothesisRecord[]
  getVerificationProof: (proofId: string) => KnowledgeVerificationProof | undefined
  isProofWorldlineRolledBack: (proofId: string) => boolean
  listVerificationProofs: () => readonly KnowledgeVerificationProof[]
  canPromoteToPersistentMemory: (
    provenance: KnowledgeProvenance,
    options?: PersistentMemoryPromotionCheckOptions | Pick<EpistemicPolicy, 'persistVerifiedKnowledge'>,
  ) => boolean
}

interface PreparedEscalationTicket {
  readonly candidateTicketSeq: number
  readonly ticketId: string
  issuedWallMs: number | undefined
  readonly validPolicy: EpistemicPolicy
  readonly frozenIncident: EpistemicImpasse
  readonly frozenPriorEscalation: RecordedImpasseEscalation
  readonly slotEntry: ManagedEscalationSlotEntry
}

interface InternalSandboxControlHooks {
  readonly sandbox: EpistemicHypothesisSandbox
  readonly permitGate: EpistemicOutboundPermitGate
  withSupervisorMutationLock: <T>(operationName: string, fn: () => T) => T
  readValidatedWallClockMs: () => number
  commitStepAdvanceWithPreReadClock: (stepIndex: number, preReadWallMs: number) => number
  previewActiveEscalationState: (
    stepIndex: number,
    preReadWallMs?: number,
    options?: { readonly deferWallClockIfStepUnblocked?: boolean, readonly maxConcurrentRequests?: number, readonly candidateFingerprint?: string },
  ) => {
    readonly wallClockMs: number | undefined
    readonly activeConcurrencyCount: number
    readonly inFlightFingerprints: ReadonlySet<string>
    readonly campaignRequestsUsed: number
    readonly campaignCostMicrosUsed: number
    readonly existingHypotheses: readonly EpistemicHypothesis[]
    readonly hypothesisFingerprints: Readonly<Record<string, string>>
    readonly priorEscalations: readonly RecordedImpasseEscalation[]
  }
  prepareAuthorizedEscalationTicket: (params: {
    decision: EpistemicEscalationDecision
    policy: EpistemicPolicy
    observedEvidenceById: Readonly<Record<string, TrustedObservedEvidenceRecord>>
    authorizedFilmstripRefs?: readonly string[]
    registeredAffordances?: readonly RegisteredObstacleAffordance[]
    preReadWallMs?: number
    deferWallClockToCommit?: boolean
  }) => PreparedEscalationTicket | undefined
  commitPreparedEscalationTicket: (prepared: PreparedEscalationTicket) => string
  reserveAuthorizedEscalationTicket: (params: {
    decision: EpistemicEscalationDecision
    policy: EpistemicPolicy
    observedEvidenceById: Readonly<Record<string, TrustedObservedEvidenceRecord>>
    authorizedFilmstripRefs?: readonly string[]
    registeredAffordances?: readonly RegisteredObstacleAffordance[]
    preReadWallMs?: number
  }) => string | undefined
  prepareAndCommitAtomicPermitIssuance: (params: {
    preparedTicket: PreparedEscalationTicket
    rawDecision: EpistemicEscalationDecision
    requestedVisualObservationId?: string
    callerVisualCropDigest?: string
    buildWithFrozenSnapshot: (snapshot: {
      incident: EpistemicImpasse
      authorizedEvidenceIds: ReadonlySet<string>
      observedEvidenceById: Readonly<Record<string, TrustedObservedEvidenceRecord>>
      registeredAffordances: readonly RegisteredObstacleAffordance[]
      capability: EpistemicCapability
      verifiedVisualCropDigest?: string
    }) => BuildGroundedEpistemicQueryResult
  }) => {
    readonly escalationDecision: EpistemicEscalationDecision
    readonly queryResult: BuildGroundedEpistemicQueryResult
  }
  bindQueryToAuthorizationTicket: (params: {
    ticketId: string
    callerIncident?: EpistemicImpasse
    callerObservedEvidenceById?: Readonly<Record<string, TrustedObservedEvidenceRecord>>
    requestedVisualObservationId?: string
    callerVisualCropDigest?: string
    preReadWallMs?: number
    buildWithFrozenSnapshot: (snapshot: {
      incident: EpistemicImpasse
      authorizedEvidenceIds: ReadonlySet<string>
      observedEvidenceById: Readonly<Record<string, TrustedObservedEvidenceRecord>>
      registeredAffordances: readonly RegisteredObstacleAffordance[]
      capability: EpistemicCapability
      verifiedVisualCropDigest?: string
    }) => BuildGroundedEpistemicQueryResult
  }) => BuildGroundedEpistemicQueryResult
  cancelAuthorizationTicket: (ticketId: string) => boolean
  getFrozenAffordancesForRequest: (request: Pick<EpistemicRequest, 'requestId' | 'permitId'>) => readonly RegisteredObstacleAffordance[] | undefined
  consumeMailboxAndAdmitQuarantined: (params: {
    request: EpistemicRequest
    executionToken?: string
    responseTimelineId: string
    responseTimelineEpoch: number
    currentStep?: number
    validDrafts: readonly ExternalHypothesisCandidateDraft[]
    defaultSourceEvidenceRefs: readonly string[]
  }) =>
    | { ok: true, admittedHypothesisIds: readonly string[], settlement: MailboxSettlementReceipt }
    | { ok: false, skippedReason: string, settlement: MailboxSettlementReceipt }
  consumeMailboxAndAdmitQuarantinedInLock: <TPayload = undefined>(params: {
    request: EpistemicRequest | undefined
    fallbackRequestId?: string
    fallbackIncidentId?: string
    executionToken?: string
    responseTimelineId: string
    responseTimelineEpoch: number
    currentStep?: number
    validDrafts: readonly ExternalHypothesisCandidateDraft[]
    defaultSourceEvidenceRefs: readonly string[]
    prepareBeforeCommit?: (ctx: {
      readonly admittedHypothesisIds: readonly string[]
      readonly settlement: MailboxSettlementReceipt
      readonly authoritativeRequest: EpistemicRequest
      readonly authoritativeIncident: EpistemicImpasse
      readonly activeTimelineId: string
      readonly activeTimelineEpoch: number
    }) => TPayload
    prepareSkippedBeforeCommit?: (ctx: {
      readonly skippedReason: string
      readonly settlement: MailboxSettlementReceipt
      readonly authoritativeRequestId: string
      readonly authoritativeIncidentId: string
      readonly activeTimelineId: string
      readonly activeTimelineEpoch: number
    }) => TPayload
  }) =>
    | { ok: true, admittedHypothesisIds: readonly string[], settlement: MailboxSettlementReceipt, payload?: TPayload }
    | { ok: false, skippedReason: string, settlement: MailboxSettlementReceipt, payload?: TPayload }
}

const SANDBOX_INTERNAL_CONTROLS = new WeakMap<EpistemicHypothesisSandbox, InternalSandboxControlHooks>()

function arePermitsByteIdentical(a: EpistemicEscalationPermit, b: EpistemicEscalationPermit): boolean {
  return (
    a.permitId === b.permitId
    && a.requestId === b.requestId
    && a.incidentId === b.incidentId
    && a.impasseFingerprint === b.impasseFingerprint
    && a.timelineId === b.timelineId
    && a.timelineEpoch === b.timelineEpoch
    && a.capability === b.capability
    && a.queryDigest === b.queryDigest
    && a.issuedAtStep === b.issuedAtStep
    && a.expiresAtStep === b.expiresAtStep
    && a.issuedAtCampaignStep === b.issuedAtCampaignStep
    && a.expiresAtCampaignStep === b.expiresAtCampaignStep
    && a.reservedCostMicros === b.reservedCostMicros
    && a.allowVisualEvidence === b.allowVisualEvidence
  )
}

function isExactUntrimmedNonEmptyId(val: unknown): val is string {
  return typeof val === 'string' && val.length >= 1 && val.length <= 160 && val === val.trim()
}

type RawPermitSnapshotOutcome
  = | { readonly kind: 'absent' }
    | { readonly kind: 'invalid', readonly rawPermitIdValue: unknown }
    | { readonly kind: 'valid', readonly permit: EpistemicEscalationPermit }

/**
 * Tri-state single-read pre-trim 14-field permit snapshot (`P1-06` R10 `S4651-4653, 4705-4738`):
 * - Explicitly distinguishes `'absent'`, `'invalid'`, and `'valid'` so a failed first snapshot (`'invalid'`)
 *   NEVER triggers a second read of `outerPermit` getters during cleanup!
 * - Reads each of the 14 properties of an untrusted `rawPermit` AT MOST ONCE inside `try / catch`,
 *   rejecting leading/trailing whitespace (`"p-1 "` !== `"p-1"`).
 */
function captureRawPermitSnapshotOnce(rawPermit: unknown, hasPermitKey: boolean): RawPermitSnapshotOutcome {
  if (!hasPermitKey || rawPermit === undefined || rawPermit === null)
    return { kind: 'absent' }
  if (typeof rawPermit !== 'object')
    return { kind: 'invalid', rawPermitIdValue: undefined }

  let rawPermitIdSeen: unknown
  try {
    const rec = rawPermit as Record<string, unknown>
    const permitId = rec.permitId
    rawPermitIdSeen = permitId
    const requestId = rec.requestId
    const incidentId = rec.incidentId
    const impasseFingerprint = rec.impasseFingerprint
    const timelineId = rec.timelineId
    const timelineEpoch = rec.timelineEpoch
    const capability = rec.capability
    const queryDigest = rec.queryDigest
    const issuedAtStep = rec.issuedAtStep
    const expiresAtStep = rec.expiresAtStep
    const issuedAtCampaignStep = rec.issuedAtCampaignStep
    const expiresAtCampaignStep = rec.expiresAtCampaignStep
    const reservedCostMicros = rec.reservedCostMicros
    const allowVisualEvidence = rec.allowVisualEvidence

    if (
      !isExactUntrimmedNonEmptyId(permitId)
      || !isExactUntrimmedNonEmptyId(requestId)
      || !isExactUntrimmedNonEmptyId(incidentId)
      || !isExactUntrimmedNonEmptyId(impasseFingerprint)
      || !isExactUntrimmedNonEmptyId(timelineId)
      || !isExactUntrimmedNonEmptyId(queryDigest)
      || (capability !== 'epistemic.search' && capability !== 'epistemic.consult')
      || !isValidStepInteger(timelineEpoch)
      || !isValidStepInteger(issuedAtStep)
      || !isValidStepInteger(expiresAtStep)
      || expiresAtStep < 1
      || expiresAtStep < issuedAtStep
      || !isValidStepInteger(issuedAtCampaignStep)
      || !isValidStepInteger(expiresAtCampaignStep)
      || expiresAtCampaignStep < 1
      || expiresAtCampaignStep < issuedAtCampaignStep
      || !isValidStepInteger(reservedCostMicros)
      || typeof allowVisualEvidence !== 'boolean'
    ) {
      return { kind: 'invalid', rawPermitIdValue: permitId }
    }

    return {
      kind: 'valid',
      permit: deepFreeze({
        permitId,
        requestId,
        incidentId,
        impasseFingerprint,
        timelineId,
        timelineEpoch,
        capability,
        queryDigest,
        issuedAtStep,
        expiresAtStep,
        issuedAtCampaignStep,
        expiresAtCampaignStep,
        reservedCostMicros,
        allowVisualEvidence,
      }),
    }
  }
  catch {
    return { kind: 'invalid', rawPermitIdValue: rawPermitIdSeen }
  }
}

interface SingleReadPermitGateRequestCapture {
  readonly reqPermitId: string | undefined
  readonly reqRequestId: string | undefined
  readonly reqIncidentId: string | undefined
  readonly outcome:
    | { readonly kind: 'non_object' }
    | { readonly kind: 'threw' }
    | {
      readonly kind: 'captured'
      readonly rawSnapshot: Record<string, unknown>
      readonly groundedTermsIsArray: boolean
      readonly rawCanonicalSearchQuery: unknown
      readonly rawGroundedTermsArray: readonly unknown[]
    }
}

function captureSingleReadRequestForPermitGate(rawRequest: unknown): SingleReadPermitGateRequestCapture {
  if (!rawRequest || typeof rawRequest !== 'object') {
    return {
      reqPermitId: undefined,
      reqRequestId: undefined,
      reqIncidentId: undefined,
      outcome: { kind: 'non_object' },
    }
  }

  let reqPermitId: string | undefined
  let reqRequestId: string | undefined
  let reqIncidentId: string | undefined
  try {
    const rec = rawRequest as Record<string, unknown>
    // Single-read `permitId`, `requestId`, and `incidentId` FIRST before any potentially throwing array/nested getters (`P1-06`, `P1-Mailbox` R12)!
    const vPermitId = rec.permitId
    reqPermitId = typeof vPermitId === 'string' ? vPermitId : undefined
    const vRequestId = rec.requestId
    reqRequestId = typeof vRequestId === 'string' ? vRequestId : undefined
    const vIncidentId = rec.incidentId
    reqIncidentId = typeof vIncidentId === 'string' ? vIncidentId : undefined

    const impasseFingerprint = rec.impasseFingerprint
    const timelineId = rec.timelineId
    const timelineEpoch = rec.timelineEpoch
    const capability = rec.capability
    const question = rec.question
    const canonicalSearchQuery = rec.canonicalSearchQuery
    const queryDigest = rec.queryDigest
    const rawGroundedTerms = rec.groundedTerms
    const rawCurrentObsRefs = rec.currentObservationRefs
    const rawFilmstripRefs = rec.filmstripRefs
    const rawFailedProbes = rec.failedProbes
    const rawKnownConstraints = rec.knownConstraints
    const rawRegisteredAffordances = rec.registeredAffordances
    const visualCropDigest = rec.visualCropDigest
    const requestedAnswerScope = rec.requestedAnswerScope

    if (!Array.isArray(rawGroundedTerms)) {
      return {
        reqPermitId,
        reqRequestId,
        reqIncidentId,
        outcome: {
          kind: 'captured',
          rawSnapshot: {
            requestId: vRequestId,
            permitId: vPermitId,
            incidentId: vIncidentId,
            impasseFingerprint,
            timelineId,
            timelineEpoch,
            capability,
            question,
            canonicalSearchQuery,
            queryDigest,
            groundedTerms: rawGroundedTerms,
          },
          groundedTermsIsArray: false,
          rawCanonicalSearchQuery: canonicalSearchQuery,
          rawGroundedTermsArray: [],
        },
      }
    }

    const copiedGroundedTerms = rawGroundedTerms.map((item) => {
      if (!item || typeof item !== 'object')
        return item
      const t = item as Record<string, unknown>
      const tText = t.text
      const tOrigin = t.origin
      const tRefs = t.evidenceRefs
      const tConf = t.confidence
      return {
        text: tText,
        origin: tOrigin,
        evidenceRefs: Array.isArray(tRefs) ? [...tRefs] : tRefs,
        confidence: tConf,
      }
    })

    const copiedCurrentObsRefs = Array.isArray(rawCurrentObsRefs) ? [...rawCurrentObsRefs] : rawCurrentObsRefs
    const copiedFilmstripRefs = Array.isArray(rawFilmstripRefs) ? [...rawFilmstripRefs] : rawFilmstripRefs
    const copiedFailedProbes = Array.isArray(rawFailedProbes)
      ? rawFailedProbes.map((fp) => {
          if (!fp || typeof fp !== 'object')
            return fp
          const p = fp as Record<string, unknown>
          const pAction = p.actionSummary
          const pExpected = p.expectedEffect
          const pObserved = p.observedEffect
          const pRefs = p.evidenceRefs
          return {
            actionSummary: pAction,
            expectedEffect: pExpected,
            observedEffect: pObserved,
            evidenceRefs: Array.isArray(pRefs) ? [...pRefs] : pRefs,
          }
        })
      : rawFailedProbes
    const copiedKnownConstraints = Array.isArray(rawKnownConstraints) ? [...rawKnownConstraints] : rawKnownConstraints

    // `P1-06-A` & `P1-04` R12 (`S3562-3595`): Deeply materialize `registeredAffordances` (explicit `probeContract`,
    // `preconditions`, `expectedObservableSignal`, `falsificationSignals`) into 100% getter-free plain data BEFORE permit checks!
    let copiedRegisteredAffordances: unknown = rawRegisteredAffordances
    if (Array.isArray(rawRegisteredAffordances)) {
      const affLen = rawRegisteredAffordances.length
      if (affLen > 32) {
        return {
          reqPermitId,
          reqRequestId,
          reqIncidentId,
          outcome: { kind: 'threw' },
        }
      }
      const plainAffs: Record<string, unknown>[] = []
      for (let i = 0; i < affLen; i++) {
        const affMat = materializeBoundedRegisteredAffordanceAst(rawRegisteredAffordances[i])
        if (!affMat.ok) {
          return {
            reqPermitId,
            reqRequestId,
            reqIncidentId,
            outcome: { kind: 'threw' },
          }
        }
        plainAffs.push({
          affordanceId: affMat.value.affordanceId,
          blockedGoalId: affMat.value.blockedGoalId,
          probeContract: affMat.value.probeContract,
          preconditions: affMat.value.preconditions,
          expectedObservableSignal: affMat.value.expectedObservableSignal,
          falsificationSignals: affMat.value.falsificationSignals,
          ...(affMat.value.estimatedStepsToVerificationPoint !== undefined
            ? { estimatedStepsToVerificationPoint: affMat.value.estimatedStepsToVerificationPoint }
            : {}),
          ...(affMat.value.maximumProbes !== undefined ? { maximumProbes: affMat.value.maximumProbes } : {}),
        })
      }
      copiedRegisteredAffordances = plainAffs
    }

    const rawSnapshot: Record<string, unknown> = {
      requestId: vRequestId,
      permitId: vPermitId,
      incidentId: vIncidentId,
      impasseFingerprint,
      timelineId,
      timelineEpoch,
      capability,
      question,
      canonicalSearchQuery,
      queryDigest,
      groundedTerms: copiedGroundedTerms,
      currentObservationRefs: copiedCurrentObsRefs,
      filmstripRefs: copiedFilmstripRefs,
      failedProbes: copiedFailedProbes,
      knownConstraints: copiedKnownConstraints,
      ...(copiedRegisteredAffordances !== undefined ? { registeredAffordances: copiedRegisteredAffordances } : {}),
      ...(visualCropDigest !== undefined ? { visualCropDigest } : {}),
      requestedAnswerScope,
    }

    return {
      reqPermitId,
      reqRequestId,
      reqIncidentId,
      outcome: {
        kind: 'captured',
        rawSnapshot,
        groundedTermsIsArray: true,
        rawCanonicalSearchQuery: canonicalSearchQuery,
        rawGroundedTermsArray: copiedGroundedTerms,
      },
    }
  }
  catch {
    return {
      reqPermitId,
      reqRequestId,
      reqIncidentId,
      outcome: { kind: 'threw' },
    }
  }
}

function computeAuthoritativeSnapshotDigest(snap: Omit<AuthoritativeObservationSnapshot, 'ledgerSequence'>): string {
  return computeDeterministicDigestHex(canonicalizeJsonValue({
    observationId: snap.observationId,
    stepIndex: snap.stepIndex,
    timelineId: snap.timelineId ?? DEFAULT_TIMELINE_ID,
    timelineEpoch: snap.timelineEpoch,
    observation: snap.observation,
    evidenceRefs: snap.evidenceRefs,
    currentSceneKey: snap.currentSceneKey ?? null,
    evalState: snap.evalState ?? null,
    entityTable: snap.entityTable ?? null,
    resourceValues: snap.resourceValues ?? null,
    unlockedCapabilities: snap.unlockedCapabilities ?? null,
    verifiedTransitions: snap.verifiedTransitions ?? null,
    originDispatchReceiptId: snap.originDispatchReceiptId?.trim() ?? null,
  }))
}

const DEFAULT_IN_FLIGHT_WATCHDOG_MS = 30_000
const DEFAULT_UNCONSUMED_PERMIT_WALL_MS = 30_000

function mintCryptographicExecutionToken(): string {
  const cryptoObj = (globalThis as { crypto?: { getRandomValues?: (arr: Uint8Array) => Uint8Array } }).crypto
  if (!cryptoObj || typeof cryptoObj.getRandomValues !== 'function')
    throw new Error('Secure WebCrypto getRandomValues is required to mint epistemic execution tokens.')
  const bytes = new Uint8Array(16)
  cryptoObj.getRandomValues(bytes)
  let hex = ''
  for (let i = 0; i < bytes.length; i++)
    hex += bytes[i]!.toString(16).padStart(2, '0')
  return `exec-v2:${hex}`
}

function createInternalEpistemicSandbox(options: {
  initialTimelineId?: string
  initialTimelineEpoch?: number
  initialStep?: number
  initialCampaignRequestsUsed?: number
  initialCampaignCostMicros?: number
  hostLeakGuard?: HostLeakGuard
  proofValidationHook?: (candidate: KnowledgeVerificationProof) => boolean
  mailboxBatchCandidateHook?: (candidate: EpistemicHypothesis, batchIndex: number) => void
  clockMs?: () => number
  defaultInFlightWatchdogSteps?: number
  defaultInFlightWatchdogMs?: number
  blankCaptureCircuitThreshold?: number
} = {}): InternalSandboxControlHooks {
  if (
    options.initialTimelineEpoch !== undefined
    && (!Number.isSafeInteger(options.initialTimelineEpoch) || options.initialTimelineEpoch < 0)
  ) {
    throw new Error('Invalid initialTimelineEpoch: must be a non-negative safe integer.')
  }
  if (
    options.initialStep !== undefined
    && !isValidStepInteger(options.initialStep)
  ) {
    throw new Error('Invalid initialStep: must be a non-negative safe integer.')
  }
  if (
    options.initialCampaignRequestsUsed !== undefined
    && (!Number.isSafeInteger(options.initialCampaignRequestsUsed) || options.initialCampaignRequestsUsed < 0)
  ) {
    throw new Error('Invalid initialCampaignRequestsUsed: must be a non-negative safe integer.')
  }
  if (
    options.initialCampaignCostMicros !== undefined
    && (!Number.isSafeInteger(options.initialCampaignCostMicros) || options.initialCampaignCostMicros < 0)
  ) {
    throw new Error('Invalid initialCampaignCostMicros: must be a non-negative safe integer.')
  }
  if (
    options.defaultInFlightWatchdogSteps !== undefined
    && (!Number.isSafeInteger(options.defaultInFlightWatchdogSteps) || options.defaultInFlightWatchdogSteps < 1 || options.defaultInFlightWatchdogSteps > 512)
  ) {
    throw new Error('Invalid defaultInFlightWatchdogSteps: must be a safe integer in [1, 512].')
  }
  if (
    options.defaultInFlightWatchdogMs !== undefined
    && (!Number.isSafeInteger(options.defaultInFlightWatchdogMs) || options.defaultInFlightWatchdogMs < 100 || options.defaultInFlightWatchdogMs > 600_000)
  ) {
    throw new Error('Invalid defaultInFlightWatchdogMs: must be a safe integer in [100, 600000].')
  }
  if (
    options.blankCaptureCircuitThreshold !== undefined
    && (!Number.isSafeInteger(options.blankCaptureCircuitThreshold) || options.blankCaptureCircuitThreshold < 0 || options.blankCaptureCircuitThreshold > 64)
  ) {
    throw new Error('Invalid blankCaptureCircuitThreshold: must be a safe integer in [0, 64].')
  }

  const defaultBlankCaptureCircuitThreshold = options.blankCaptureCircuitThreshold ?? DEFAULT_EPISTEMIC_BLANK_CAPTURE_CIRCUIT_THRESHOLD
  const nowWallMs = options.clockMs ?? Date.now
  let currentTimelineId = (options.initialTimelineId ?? DEFAULT_TIMELINE_ID).trim() || DEFAULT_TIMELINE_ID
  let currentTimelineEpoch = options.initialTimelineEpoch ?? 1
  let worldlineStep = options.initialStep ?? 0
  let monotonicCampaignStep = worldlineStep
  let ledgerSequenceCounter = 0
  let consecutiveBlankCaptureSteps = 0
  let lastBlankCaptureStep: number | undefined
  let hypothesisSeq = 0
  let proofSeq = 0
  let ticketSeq = 0
  let permitSeq = 0
  let monotonicCampaignRequestsUsed = options.initialCampaignRequestsUsed ?? 0
  let monotonicCampaignCostMicros = options.initialCampaignCostMicros ?? 0
  // `P0-01` & `P1-08` R11/R12/R13: Instance-level synchronous mutation lock + read-only query re-entrancy counter + unified blocked-attempt counter!
  let inSupervisorMutation = false
  let inReadOnlyQueryDepth = 0
  let blockedReentrancyAttemptsCount = 0

  const recordBlockedReentrancyAttempt = (): void => {
    blockedReentrancyAttemptsCount += 1
  }

  const updateBlankCaptureStreakUnlocked = (
    obs: AtomicSurfaceObservation,
    stepIndex: number,
  ): void => {
    if (isBlankCaptureObservation(obs)) {
      if (lastBlankCaptureStep === undefined || stepIndex > lastBlankCaptureStep) {
        consecutiveBlankCaptureSteps += 1
        lastBlankCaptureStep = stepIndex
      }
    }
    else {
      consecutiveBlankCaptureSteps = 0
      lastBlankCaptureStep = undefined
    }
  }

  const withSupervisorMutationLock = <T>(operationName: string, fn: () => T): T => {
    if (inSupervisorMutation || inReadOnlyQueryDepth > 0) {
      recordBlockedReentrancyAttempt()
      throw new Error(`Synchronous re-entrant epistemic supervisor mutation rejected in ${operationName}.`)
    }
    inSupervisorMutation = true
    try {
      return fn()
    }
    finally {
      inSupervisorMutation = false
    }
  }

  const incidents = new Map<string, EpistemicImpasse>()
  const managedSlotsByTicket = new Map<string, ManagedEscalationSlotEntry>()
  const ticketIdByPermitId = new Map<string, string>()
  const ticketIdByRequestId = new Map<string, string>()
  const ticketIdByExecutionToken = new Map<string, string>()
  const priorEscalations: RecordedImpasseEscalation[] = []
  const admittedCountByRequestId = new Map<string, number>()
  const worldlineHypotheses = new Map<string, InternalHypothesisRuntimeEntry>()
  const knownExternalHypothesisIds = new Set<string>()
  const worldlineObservationSources = new Set<string>()
  const crossTimelineVerifiedRuleSources = new Map<string, 'local_verified_rule' | 'verified_rule'>()
  const layerBFalsifiedLedger: LayerBFalsifiedHypothesisRecord[] = []
  const verifiedProofs = new Map<string, StoredProofEntry>()

  // Authoritative worldline ledgers (`P0-02`, `P1-01`, `P1-03`, `P1-07`)
  const trustedLocalProbeLedger: LocalProbeAttemptRecord[] = []
  const localProbeById = new Map<string, LocalProbeAttemptRecord>()
  const localProbeDigestById = new Map<string, string>()
  const trustedObservationLedger = new Map<string, AuthoritativeObservationSnapshot>()
  const observationDigestById = new Map<string, string>()
  const evidenceRefOwnerObservationId = new Map<string, string>()
  const pendingTwoPhaseDispatches = new Map<string, {
    readonly receiptId: string
    readonly timelineId: string
    readonly timelineEpoch: number
    readonly beforeObservationId: string
    readonly dispatchedAtStep: number
    readonly dispatchSequence: number
  }>()
  const trustedDispatchLedger = new Map<string, DispatchedProbeActionRecord>()
  const dispatchReceiptIdByAfterObsId = new Map<string, string>()
  const afterObsIdByPendingReceiptId = new Map<string, string>()
  const consumedDispatchReceiptIds = new Set<string>()
  const taintedDispatchReceiptIds = new Set<string>()
  const taintedObservationIds = new Set<string>()
  const ambiguousOpenDispatchObservationIds = new Set<string>()

  const hasOpenPendingDispatchOnActiveWorldline = (): boolean => {
    for (const pending of pendingTwoPhaseDispatches.values()) {
      if (pending.timelineId === currentTimelineId && pending.timelineEpoch === currentTimelineEpoch)
        return true
    }
    return false
  }
  const trustedRecoveryLedger = new Map<string, AuthoritativeRecoveryEventRecord>()
  const recoveryDigestById = new Map<string, string>()
  const trustedMilestoneLedger = new Map<string, AuthoritativeMilestoneRecord>()
  const milestoneDigestById = new Map<string, string>()
  const trustedVisualCaptureLedger = new Map<string, AuthoritativeVisualCaptureRecord>()
  const visualCaptureDigestByObsId = new Map<string, string>()

  const readValidatedWallClockMs = (): number => {
    const ms = nowWallMs()
    if (typeof ms !== 'number' || !Number.isFinite(ms))
      throw new Error('Invalid epistemic wall-clock reading: clockMs() must return a finite number.')
    return ms
  }

  const markReceiptAndAssociatedAfterObsTainted = (receiptId: string): void => {
    const clean = receiptId.trim()
    if (!clean)
      return
    taintedDispatchReceiptIds.add(clean)
    const completed = trustedDispatchLedger.get(clean)
    if (completed)
      taintedObservationIds.add(completed.afterObservationId)
    const pendingBoundObs = afterObsIdByPendingReceiptId.get(clean)
    if (pendingBoundObs)
      taintedObservationIds.add(pendingBoundObs)
  }

  const isSlotActiveAtPreview = (
    entry: ManagedEscalationSlotEntry,
    previewWorldStep: number,
    previewCampaignStep: number,
    previewWallMs: number,
  ): boolean => {
    if (!entry.slotHeld)
      return false
    if (
      entry.authorizedIncident.timelineId !== currentTimelineId
      || entry.authorizedIncident.timelineEpoch !== currentTimelineEpoch
    ) {
      return false
    }
    if (entry.state === 'pending_query' || entry.state === 'permit_issued') {
      return previewCampaignStep <= entry.expiresAtCampaignStep
        && previewWorldStep <= entry.expiresAtStep
        && previewWallMs <= entry.unconsumedExpiresAtWallMs
    }
    if (entry.state === 'in_flight_outbound') {
      return previewCampaignStep <= entry.inFlightExpiresAtCampaignStep
        && previewWallMs <= entry.inFlightExpiresAtWallMs
    }
    return false
  }

  const isSlotActiveByStepOnly = (
    entry: ManagedEscalationSlotEntry,
    previewWorldStep: number,
    previewCampaignStep: number,
  ): boolean => {
    if (!entry.slotHeld)
      return false
    if (
      entry.authorizedIncident.timelineId !== currentTimelineId
      || entry.authorizedIncident.timelineEpoch !== currentTimelineEpoch
    ) {
      return false
    }
    if (entry.state === 'pending_query' || entry.state === 'permit_issued')
      return previewCampaignStep <= entry.expiresAtCampaignStep && previewWorldStep <= entry.expiresAtStep
    if (entry.state === 'in_flight_outbound')
      return previewCampaignStep <= entry.inFlightExpiresAtCampaignStep
    return false
  }

  const previewActiveEscalationState: InternalSandboxControlHooks['previewActiveEscalationState'] = (
    stepIndex,
    preReadWallMs,
    previewOptions,
  ) => {
    const delta = Math.max(0, stepIndex - worldlineStep)
    const previewCampaignStep = Math.max(monotonicCampaignStep + delta, stepIndex)
    let previewWallMs: number | undefined = preReadWallMs
    let activeConcurrencyCount = 0
    const inFlightFingerprints = new Set<string>()

    if (previewWallMs === undefined && previewOptions?.deferWallClockIfStepUnblocked) {
      let stepActiveCount = 0
      const stepActiveFps = new Set<string>()
      for (const entry of managedSlotsByTicket.values()) {
        if (isSlotActiveByStepOnly(entry, stepIndex, previewCampaignStep)) {
          stepActiveCount += 1
          stepActiveFps.add(entry.authorizedIncident.semanticFingerprint)
        }
      }
      const blockedByStepOnly = (
        previewOptions.maxConcurrentRequests !== undefined
        && stepActiveCount >= previewOptions.maxConcurrentRequests
      ) || (
        previewOptions.candidateFingerprint !== undefined
        && stepActiveFps.has(previewOptions.candidateFingerprint)
      )
      if (!blockedByStepOnly) {
        activeConcurrencyCount = stepActiveCount
        for (const fp of stepActiveFps)
          inFlightFingerprints.add(fp)
      }
      else {
        previewWallMs = readValidatedWallClockMs()
      }
    }
    else if (previewWallMs === undefined) {
      previewWallMs = readValidatedWallClockMs()
    }

    if (previewWallMs !== undefined) {
      for (const entry of managedSlotsByTicket.values()) {
        if (isSlotActiveAtPreview(entry, stepIndex, previewCampaignStep, previewWallMs)) {
          activeConcurrencyCount += 1
          inFlightFingerprints.add(entry.authorizedIncident.semanticFingerprint)
        }
      }
    }

    // `P1-R13-04`: Exclude TTL-expired unverified hypotheses from Gate 5 preview so stale hypotheses never wedge an obstacle!
    const hypothesisFingerprints: Record<string, string> = {}
    const existingHypotheses: EpistemicHypothesis[] = []
    for (const [hypId, entry] of worldlineHypotheses.entries()) {
      if (isHypothesisExpiredAtStep(entry.hypothesis, stepIndex))
        continue
      hypothesisFingerprints[hypId] = entry.hypothesis.impasseFingerprint
      existingHypotheses.push(entry.hypothesis)
    }

    return {
      wallClockMs: previewWallMs,
      activeConcurrencyCount,
      inFlightFingerprints,
      campaignRequestsUsed: monotonicCampaignRequestsUsed,
      campaignCostMicrosUsed: monotonicCampaignCostMicros,
      existingHypotheses,
      hypothesisFingerprints,
      priorEscalations: [...priorEscalations],
    }
  }

  const terminateSlotEntry = (
    entry: ManagedEscalationSlotEntry,
    terminalState: 'expired' | 'revoked' | 'settled_aborted' | 'settled_delivered',
  ): void => {
    const prevToken = entry.activeExecutionToken
    const prevAbortController = entry.executionAbortController
    entry.state = terminalState
    entry.activeExecutionToken = undefined
    entry.executionAbortController = undefined
    if (entry.slotHeld)
      entry.slotHeld = false
    if (prevToken)
      ticketIdByExecutionToken.delete(prevToken)
    if (terminalState !== 'settled_delivered' && prevAbortController && !prevAbortController.signal.aborted)
      prevAbortController.abort()
  }

  const reclaimExpiredAuthorizations = (preReadWallMs?: number): void => {
    const currentWallMs = preReadWallMs ?? readValidatedWallClockMs()
    for (const entry of managedSlotsByTicket.values()) {
      if (!entry.slotHeld)
        continue

      const onActiveWorldline = entry.authorizedIncident.timelineId === currentTimelineId
        && entry.authorizedIncident.timelineEpoch === currentTimelineEpoch

      if (!onActiveWorldline) {
        terminateSlotEntry(entry, 'revoked')
        continue
      }

      if (entry.state === 'pending_query' || entry.state === 'permit_issued') {
        if (
          monotonicCampaignStep > entry.expiresAtCampaignStep
          || worldlineStep > entry.expiresAtStep
          || currentWallMs > entry.unconsumedExpiresAtWallMs
        ) {
          terminateSlotEntry(entry, 'expired')
        }
      }
      else if (entry.state === 'in_flight_outbound') {
        // Dedicated in-flight watchdog (`P1-06` `S:2571-2598`): governs `in_flight_outbound` independently
        // via BOTH campaign-step deadline AND monotonic wall-clock deadline (even if steps stop advancing)!
        if (
          monotonicCampaignStep > entry.inFlightExpiresAtCampaignStep
          || currentWallMs > entry.inFlightExpiresAtWallMs
        ) {
          terminateSlotEntry(entry, 'expired')
        }
      }
    }
  }

  const advanceTrustedStepWithPreReadClock = (stepIndex: number, preReadWallMs?: number): number => {
    if (!isValidStepInteger(stepIndex) || stepIndex < worldlineStep)
      throw new Error(`Invalid or regressive epistemic worldline clock: ${String(stepIndex)} < ${worldlineStep}`)
    // `P2-A` R8 (`S3059, 3098-3100`): Pre-read and validate `nowWallMs()` BEFORE mutating `worldlineStep` or `monotonicCampaignStep`!
    const verifiedWallMs = preReadWallMs ?? readValidatedWallClockMs()
    const delta = stepIndex - worldlineStep
    worldlineStep = stepIndex
    monotonicCampaignStep = Math.max(monotonicCampaignStep + delta, stepIndex)
    reclaimExpiredAuthorizations(verifiedWallMs)
    return worldlineStep
  }

  const advanceTrustedStep = (stepIndex: number): number =>
    withSupervisorMutationLock('advanceTrustedStep', () => advanceTrustedStepWithPreReadClock(stepIndex))

  // `P0-01-A` R12/R13 (`S3927-3955, S4355-4372`): Public query methods MUST be 100% pure read-only queries
  // using read-only expiration preview (`isSlotActiveAtPreview`) AND guarding `clockMs()` with `inReadOnlyQueryDepth`
  // so a standalone query's `clockMs()` callback can NEVER synchronously mutate worldline or slot state!
  const getActiveConcurrencyCount = (): number => {
    inReadOnlyQueryDepth += 1
    try {
      const previewWallMs = readValidatedWallClockMs()
      let active = 0
      for (const entry of managedSlotsByTicket.values()) {
        if (isSlotActiveAtPreview(entry, worldlineStep, monotonicCampaignStep, previewWallMs))
          active += 1
      }
      return active
    }
    finally {
      inReadOnlyQueryDepth -= 1
    }
  }

  const getInFlightFingerprints = (): ReadonlySet<string> => {
    inReadOnlyQueryDepth += 1
    try {
      const previewWallMs = readValidatedWallClockMs()
      const set = new Set<string>()
      for (const entry of managedSlotsByTicket.values()) {
        if (isSlotActiveAtPreview(entry, worldlineStep, monotonicCampaignStep, previewWallMs))
          set.add(entry.authorizedIncident.semanticFingerprint)
      }
      return set
    }
    finally {
      inReadOnlyQueryDepth -= 1
    }
  }

  const registerTrustedNativeSourceUnlocked: EpistemicHypothesisSandbox['registerTrustedNativeSource'] = (sourceId, kind) => {
    const clean = sourceId.trim()
    if (!clean)
      throw new Error('Provenance sourceId must not be empty.')
    if (knownExternalHypothesisIds.has(clean))
      throw new Error(`Conflicting provenance source kind: "${clean}" is already registered as external_hypothesis.`)

    if (kind === 'native_observation') {
      if (crossTimelineVerifiedRuleSources.has(clean))
        throw new Error(`Conflicting provenance source kind: "${clean}" is already registered as a verified rule.`)
      worldlineObservationSources.add(clean)
      return
    }

    if (worldlineObservationSources.has(clean))
      throw new Error(`Conflicting provenance source kind: "${clean}" is already registered as native_observation.`)
    const existingRuleKind = crossTimelineVerifiedRuleSources.get(clean)
    if (existingRuleKind && existingRuleKind !== kind)
      throw new Error(`Conflicting provenance source kind: "${clean}" cannot change from "${existingRuleKind}" to "${kind}".`)
    crossTimelineVerifiedRuleSources.set(clean, kind)
  }

  const registerTrustedNativeSource: EpistemicHypothesisSandbox['registerTrustedNativeSource'] = (sourceId, kind) =>
    withSupervisorMutationLock('registerTrustedNativeSource', () => registerTrustedNativeSourceUnlocked(sourceId, kind))

  const recordTrustedLocalProbeAttempt: EpistemicHypothesisSandbox['recordTrustedLocalProbeAttempt'] = attempt =>
    withSupervisorMutationLock('recordTrustedLocalProbeAttempt', () => {
      const rawAttemptId = attempt.attemptId
      const rawProbeSignature = attempt.probeSignature
      const rawAffordanceId = attempt.affordanceId
      const rawTargetObstacleId = attempt.targetObstacleId
      const rawTimelineId = attempt.timelineId
      const rawTimelineEpoch = attempt.timelineEpoch
      const rawStepIndex = attempt.stepIndex
      const rawOutcome = attempt.outcome
      const rawEvidenceRef = attempt.evidenceRef

      const tlId = (rawTimelineId ?? currentTimelineId).trim() || currentTimelineId
      const epoch = rawTimelineEpoch ?? currentTimelineEpoch
      if (tlId !== currentTimelineId || epoch !== currentTimelineEpoch)
        throw new Error('Local probe attempt timeline/epoch does not match active worldline.')
      if (!isValidStepInteger(rawStepIndex) || rawStepIndex < worldlineStep)
        throw new Error('Local probe attempt stepIndex regressed behind worldlineStep.')

      const cleanAttemptId = (rawAttemptId ?? '').trim()
      const cleanSignature = rawProbeSignature.trim()
      const cleanTarget = rawTargetObstacleId.trim()
      if (!cleanAttemptId || !cleanSignature || !cleanTarget)
        throw new Error('Local probe attempt requires non-empty attemptId, probeSignature, and targetObstacleId.')

      const candidate: LocalProbeAttemptRecord = {
        attemptId: cleanAttemptId,
        probeSignature: cleanSignature,
        ...(rawAffordanceId !== undefined ? { affordanceId: rawAffordanceId } : {}),
        targetObstacleId: cleanTarget,
        timelineId: tlId,
        timelineEpoch: epoch,
        stepIndex: rawStepIndex,
        outcome: rawOutcome,
        ...(rawEvidenceRef !== undefined ? { evidenceRef: rawEvidenceRef } : {}),
      }
      const incomingDigest = computeLocalProbeAttemptDigest(candidate, currentTimelineId, currentTimelineEpoch)
      const existing = localProbeById.get(cleanAttemptId)
      if (existing) {
        if (localProbeDigestById.get(cleanAttemptId) !== incomingDigest)
          throw new Error(`Immutable local probe ledger conflict: attemptId "${cleanAttemptId}" already registered with different content.`)
        advanceTrustedStepWithPreReadClock(rawStepIndex)
        return existing
      }

      // `P2-A`: Construct, clone, and `deepFreeze` candidate BEFORE advancing clock or mutating any ledger!
      const frozen = deepFreeze(candidate)
      advanceTrustedStepWithPreReadClock(rawStepIndex)
      localProbeById.set(cleanAttemptId, frozen)
      localProbeDigestById.set(cleanAttemptId, incomingDigest)
      trustedLocalProbeLedger.push(frozen)
      return frozen
    })

  const recordTrustedObservation: EpistemicHypothesisSandbox['recordTrustedObservation'] = snapshot =>
    withSupervisorMutationLock('recordTrustedObservation', () => {
      const rawObsId = snapshot.observationId
      const rawStepIndex = snapshot.stepIndex
      const rawTimelineId = snapshot.timelineId
      const rawTimelineEpoch = snapshot.timelineEpoch
      const rawSurfaceObs = snapshot.observation
      const rawEvidenceRefs = snapshot.evidenceRefs
      const rawCurrentSceneKey = snapshot.currentSceneKey
      const rawEvalState = snapshot.evalState
      const rawEntityTable = snapshot.entityTable
      const rawResourceValues = snapshot.resourceValues
      const rawUnlockedCapabilities = snapshot.unlockedCapabilities
      const rawVerifiedTransitions = snapshot.verifiedTransitions
      const rawOriginDispatchReceiptId = snapshot.originDispatchReceiptId

      // `P0-02-A` R12/R13 (`S4473-4510`): Materialize pure detached plain-data snapshots ONCE across a single shared
      // `MaterializationMemoContext` so repeated/cross-field object references execute getters AT MOST ONCE!
      const obsMemoCtx = createMaterializationMemoContext()
      if (!rawSurfaceObs || typeof rawSurfaceObs !== 'object' || Array.isArray(rawSurfaceObs))
        throw new Error('AuthoritativeObservationSnapshot requires a plain object observation.')
      const plainSurfaceObs = materializePlainOrRethrow<AtomicSurfaceObservation>(rawSurfaceObs, 'snapshot.observation', obsMemoCtx)
      if (
        typeof plainSurfaceObs.observationId !== 'string'
        || typeof plainSurfaceObs.surfaceHash !== 'string'
        || typeof plainSurfaceObs.capturedAt !== 'string'
        || !Array.isArray(plainSurfaceObs.visibleTextBlocks)
        || !Array.isArray(plainSurfaceObs.elements)
      ) {
        throw new TypeError('AuthoritativeObservationSnapshot observation is missing required plain surface fields.')
      }
      const plainEvidenceRefs = materializePlainStringArrayOrRethrow(rawEvidenceRefs, 'snapshot.evidenceRefs', obsMemoCtx)
      const plainEvalState = rawEvalState !== undefined
        ? materializePlainOrRethrow<OfflineEvaluatedState>(rawEvalState, 'snapshot.evalState', obsMemoCtx)
        : undefined
      const plainEntityTable = rawEntityTable !== undefined
        ? materializePlainOrRethrow<GenericEntityTableState>(rawEntityTable, 'snapshot.entityTable', obsMemoCtx)
        : undefined
      const plainResourceValues = rawResourceValues !== undefined
        ? materializePlainOrRethrow<Readonly<Record<string, number>>>(rawResourceValues, 'snapshot.resourceValues', obsMemoCtx)
        : undefined
      const plainUnlockedCapabilities = rawUnlockedCapabilities !== undefined
        ? [...materializePlainStringArrayOrRethrow(rawUnlockedCapabilities, 'snapshot.unlockedCapabilities', obsMemoCtx)]
        : undefined
      const plainVerifiedTransitions = rawVerifiedTransitions !== undefined
        ? [...materializePlainStringArrayOrRethrow(rawVerifiedTransitions, 'snapshot.verifiedTransitions', obsMemoCtx)]
        : undefined

      const snapTimelineId = (rawTimelineId ?? currentTimelineId).trim() || currentTimelineId
      if (snapTimelineId !== currentTimelineId || rawTimelineEpoch !== currentTimelineEpoch)
        throw new Error('Observation timeline/epoch does not match active sandbox worldline.')

      if (!isValidStepInteger(rawStepIndex) || rawStepIndex < worldlineStep)
        throw new Error(`Observation stepIndex (${String(rawStepIndex)}) regressed behind worldlineStep (${worldlineStep}).`)

      const obsId = rawObsId.trim()
      if (!obsId || plainSurfaceObs.observationId !== obsId)
        throw new Error('AuthoritativeObservationSnapshot observationId must match observation.observationId.')

      const cleanRefs = [...new Set(plainEvidenceRefs.map(r => r.trim()).filter(Boolean))]
      if (cleanRefs.length === 0)
        throw new Error('AuthoritativeObservationSnapshot requires at least one evidenceRef.')

      let cleanOriginReceiptId: string | undefined
      let originTaintedOnRegistration = false
      if (rawOriginDispatchReceiptId !== undefined) {
        cleanOriginReceiptId = rawOriginDispatchReceiptId.trim()
        if (!cleanOriginReceiptId)
          throw new Error('AuthoritativeObservationSnapshot originDispatchReceiptId must not be empty when provided.')

        // `P1-07` R9 (`S3478-3489`): NEVER allow a new observation to retroactively claim an ALREADY-COMPLETED dispatch!
        if (trustedDispatchLedger.has(cleanOriginReceiptId)) {
          throw new Error(
            `Cannot retroactively bind new observation "${obsId}" to already-completed dispatch "${cleanOriginReceiptId}".`,
          )
        }

        const pendingOrigin = pendingTwoPhaseDispatches.get(cleanOriginReceiptId)
        if (!pendingOrigin)
          throw new Error(`Observation originDispatchReceiptId "${cleanOriginReceiptId}" does not match any active pending dispatch.`)

        if (
          pendingOrigin.timelineId !== currentTimelineId
          || pendingOrigin.timelineEpoch !== currentTimelineEpoch
          || pendingOrigin.beforeObservationId === obsId
          || rawStepIndex < pendingOrigin.dispatchedAtStep
        ) {
          throw new Error(`Observation "${obsId}" conflicts with pending dispatch "${cleanOriginReceiptId}" worldline, baseline, or step ordering.`)
        }
        const boundPendingObs = afterObsIdByPendingReceiptId.get(cleanOriginReceiptId)
        if (boundPendingObs !== undefined && boundPendingObs !== obsId)
          throw new Error(`Pending dispatch "${cleanOriginReceiptId}" is already bound to afterObservationId "${boundPendingObs}".`)

        const beforeOriginSnap = trustedObservationLedger.get(pendingOrigin.beforeObservationId)
        const beforeOriginSeq = beforeOriginSnap?.ledgerSequence ?? 0
        const crossedBoundary = [...worldlineHypotheses.values()].some(
          h =>
            h.taintedThroughSequence !== undefined
            && (pendingOrigin.dispatchSequence <= h.taintedThroughSequence || beforeOriginSeq <= h.taintedThroughSequence),
        )
        if (taintedDispatchReceiptIds.has(cleanOriginReceiptId) || crossedBoundary)
          originTaintedOnRegistration = true
      }

      // Preserve `undefined` when capability/transition/resource baselines were NOT collected (`P0-02` ③)!
      const candidateWithoutSeq: Omit<AuthoritativeObservationSnapshot, 'ledgerSequence'> = {
        observationId: obsId,
        stepIndex: rawStepIndex,
        timelineId: snapTimelineId,
        timelineEpoch: rawTimelineEpoch,
        observation: plainSurfaceObs,
        evidenceRefs: cleanRefs,
        ...(rawCurrentSceneKey !== undefined ? { currentSceneKey: rawCurrentSceneKey } : {}),
        ...(plainEvalState !== undefined ? { evalState: plainEvalState } : {}),
        ...(plainEntityTable !== undefined ? { entityTable: plainEntityTable } : {}),
        ...(cleanOriginReceiptId !== undefined ? { originDispatchReceiptId: cleanOriginReceiptId } : {}),
        ...(plainResourceValues !== undefined ? { resourceValues: plainResourceValues } : {}),
        ...(plainUnlockedCapabilities !== undefined ? { unlockedCapabilities: plainUnlockedCapabilities } : {}),
        ...(plainVerifiedTransitions !== undefined ? { verifiedTransitions: plainVerifiedTransitions } : {}),
      }

      const incomingDigest = computeAuthoritativeSnapshotDigest(candidateWithoutSeq)
      const existingObs = trustedObservationLedger.get(obsId)
      if (existingObs) {
        if (observationDigestById.get(obsId) !== incomingDigest)
          throw new Error(`Immutable observation ledger conflict: observationId "${obsId}" already registered with different content.`)
        advanceTrustedStepWithPreReadClock(rawStepIndex)
        return existingObs
      }

      const existingObsDispatchOwner = dispatchReceiptIdByAfterObsId.get(obsId)
      if (existingObsDispatchOwner !== undefined && existingObsDispatchOwner !== cleanOriginReceiptId)
        throw new Error(`Immutable observation dispatch provenance conflict for "${obsId}".`)

      for (const ref of cleanRefs) {
        const existingOwner = evidenceRefOwnerObservationId.get(ref)
        if (existingOwner && existingOwner !== obsId)
          throw new Error(`EvidenceRef "${ref}" is already bound to observation "${existingOwner}" and cannot be reused.`)
      }

      if (knownExternalHypothesisIds.has(obsId) || crossTimelineVerifiedRuleSources.has(obsId))
        throw new Error(`Conflicting provenance source kind for observationId "${obsId}".`)
      for (const ref of cleanRefs) {
        if (knownExternalHypothesisIds.has(ref) || crossTimelineVerifiedRuleSources.has(ref))
          throw new Error(`Conflicting provenance source kind for evidenceRef "${ref}".`)
      }

      // `P2-A`: Construct and `deepFreeze` candidate snapshot BEFORE advancing clock, committing sequence, or mutating maps!
      const nextSeq = ledgerSequenceCounter + 1
      const frozenSnap: AuthoritativeObservationSnapshot = deepFreeze({
        ...candidateWithoutSeq,
        ledgerSequence: nextSeq,
      })

      const recordedWhilePendingUnattributed = cleanOriginReceiptId === undefined
        && hasOpenPendingDispatchOnActiveWorldline()

      advanceTrustedStepWithPreReadClock(rawStepIndex)
      ledgerSequenceCounter = nextSeq

      trustedObservationLedger.set(obsId, frozenSnap)
      observationDigestById.set(obsId, incomingDigest)
      updateBlankCaptureStreakUnlocked(plainSurfaceObs, rawStepIndex)
      if (recordedWhilePendingUnattributed)
        ambiguousOpenDispatchObservationIds.add(obsId)
      if (cleanOriginReceiptId !== undefined) {
        dispatchReceiptIdByAfterObsId.set(obsId, cleanOriginReceiptId)
        if (pendingTwoPhaseDispatches.has(cleanOriginReceiptId))
          afterObsIdByPendingReceiptId.set(cleanOriginReceiptId, obsId)
        if (originTaintedOnRegistration) {
          taintedDispatchReceiptIds.add(cleanOriginReceiptId)
          taintedObservationIds.add(obsId)
        }
      }
      registerTrustedNativeSourceUnlocked(obsId, 'native_observation')
      for (const ref of cleanRefs) {
        evidenceRefOwnerObservationId.set(ref, obsId)
        registerTrustedNativeSourceUnlocked(ref, 'native_observation')
      }

      return frozenSnap
    })

  const beginTrustedProbeDispatch: EpistemicHypothesisSandbox['beginTrustedProbeDispatch'] = params =>
    withSupervisorMutationLock('beginTrustedProbeDispatch', () => {
      const rawReceiptId = params.receiptId
      const rawStepIndex = params.stepIndex
      const rawTimelineId = params.timelineId
      const rawTimelineEpoch = params.timelineEpoch
      const rawBeforeObsId = params.beforeObservationId

      if (rawTimelineId !== currentTimelineId || rawTimelineEpoch !== currentTimelineEpoch)
        throw new Error('Probe dispatch timeline/epoch does not match active worldline.')
      if (!isValidStepInteger(rawStepIndex) || rawStepIndex < worldlineStep)
        throw new Error('Probe dispatch stepIndex regressed behind worldlineStep.')

      const cleanReceiptId = rawReceiptId.trim()
      if (!cleanReceiptId || trustedDispatchLedger.has(cleanReceiptId) || pendingTwoPhaseDispatches.has(cleanReceiptId))
        throw new Error(`Duplicate or empty probe dispatch receiptId: "${cleanReceiptId}".`)

      const cleanBeforeObsId = rawBeforeObsId.trim()
      // `P1-07` R11 (`S4035-4043`): Permanently ambiguous observations MUST NEVER serve as `beforeObservationId` baseline!
      if (ambiguousOpenDispatchObservationIds.has(cleanBeforeObsId)) {
        throw new Error(
          `Cannot use unattributed or ambiguous observation "${cleanBeforeObsId}" as probe dispatch beforeObservationId baseline.`,
        )
      }

      const beforeObs = trustedObservationLedger.get(cleanBeforeObsId)
      if (
        !beforeObs
        || beforeObs.timelineId !== currentTimelineId
        || beforeObs.timelineEpoch !== currentTimelineEpoch
        || beforeObs.stepIndex > rawStepIndex
      ) {
        throw new Error('Probe dispatch references unregistered or future beforeObservationId.')
      }

      // `P2-A`: Construct and `deepFreeze` pending record BEFORE advancing clock, committing sequence, or mutating maps!
      const nextSeq = ledgerSequenceCounter + 1
      const pending = deepFreeze({
        receiptId: cleanReceiptId,
        timelineId: rawTimelineId,
        timelineEpoch: rawTimelineEpoch,
        beforeObservationId: beforeObs.observationId,
        dispatchedAtStep: rawStepIndex,
        dispatchSequence: nextSeq,
      })
      advanceTrustedStepWithPreReadClock(rawStepIndex)
      ledgerSequenceCounter = nextSeq
      pendingTwoPhaseDispatches.set(cleanReceiptId, pending)
      return {
        receiptId: cleanReceiptId,
        dispatchedAtStep: pending.dispatchedAtStep,
        dispatchSequence: pending.dispatchSequence,
      }
    })

  /**
   * Cancels / closes an open two-phase probe dispatch transaction when physical execution
   * is rejected by safety policy, fails to dispatch, or throws (`M13-Int-FINAL P1-03`).
   * Grants zero verification credit while preventing subsequent observations from being
   * permanently marked as ambiguous.
   */
  const abortTrustedProbeDispatch: EpistemicHypothesisSandbox['abortTrustedProbeDispatch'] = params =>
    withSupervisorMutationLock('abortTrustedProbeDispatch', () => {
      const cleanReceiptId = params.receiptId.trim()
      if (!cleanReceiptId)
        return deepFreeze({ aborted: false, receiptId: cleanReceiptId })
      const pending = pendingTwoPhaseDispatches.get(cleanReceiptId)
      if (!pending || pending.timelineId !== params.timelineId || pending.timelineEpoch !== params.timelineEpoch)
        return deepFreeze({ aborted: false, receiptId: cleanReceiptId })
      pendingTwoPhaseDispatches.delete(cleanReceiptId)
      const attachedAfterObsId = afterObsIdByPendingReceiptId.get(cleanReceiptId)
      if (attachedAfterObsId) {
        afterObsIdByPendingReceiptId.delete(cleanReceiptId)
        taintedObservationIds.add(attachedAfterObsId)
      }
      taintedDispatchReceiptIds.add(cleanReceiptId)
      return deepFreeze({ aborted: true, receiptId: cleanReceiptId })
    })

  const recordTrustedProbeDispatch: EpistemicHypothesisSandbox['recordTrustedProbeDispatch'] = dispatch =>
    withSupervisorMutationLock('recordTrustedProbeDispatch', () => {
      // `P0-02` R11 (`S4075-4174`): Capture ALL dispatch fields ONCE at entry; NEVER spread `...dispatch` when freezing!
      const rawReceiptId = dispatch.receiptId
      const rawStepIndex = dispatch.stepIndex
      const rawDispatchedAtStep = dispatch.dispatchedAtStep
      const rawDispatchedAt = dispatch.dispatchedAt
      const rawTimelineId = dispatch.timelineId
      const rawTimelineEpoch = dispatch.timelineEpoch
      const rawActionOp = dispatch.actionOp
      const rawTargetLabel = dispatch.targetLabel
      const rawTargetRef = dispatch.targetRef
      const rawKey = dispatch.key
      const rawNormalizedArgs = dispatch.normalizedArgs
      const clonedNormalizedArgs = rawNormalizedArgs !== undefined
        ? materializePlainOrRethrow<Readonly<Record<string, string | number | boolean>>>(rawNormalizedArgs, 'dispatch.normalizedArgs')
        : undefined
      const rawDispatchedFlag = dispatch.dispatched
      const rawBeforeObsId = dispatch.beforeObservationId
      const rawAfterObsId = dispatch.afterObservationId

      if (rawTimelineId !== currentTimelineId || rawTimelineEpoch !== currentTimelineEpoch)
        throw new Error('Probe dispatch timeline/epoch does not match active worldline.')
      if (!isValidStepInteger(rawStepIndex) || rawStepIndex < worldlineStep)
        throw new Error('Probe dispatch registration stepIndex regressed behind worldlineStep.')
      if (rawDispatchedFlag !== true)
        throw new Error('Probe dispatch record requires dispatched === true.')
      const parsedActionOp = v.parse(EpistemicProbeActionOpSchema, rawActionOp)

      const cleanReceiptId = rawReceiptId.trim()
      if (!cleanReceiptId || trustedDispatchLedger.has(cleanReceiptId))
        throw new Error(`Duplicate or empty probe dispatch receiptId: "${cleanReceiptId}".`)

      if (rawBeforeObsId === rawAfterObsId)
        throw new Error('Probe dispatch beforeObservationId and afterObservationId must be distinct snapshots.')

      const beforeObs = trustedObservationLedger.get(rawBeforeObsId)
      const afterObs = trustedObservationLedger.get(rawAfterObsId)
      if (
        !beforeObs
        || !afterObs
        || beforeObs.timelineId !== currentTimelineId
        || beforeObs.timelineEpoch !== currentTimelineEpoch
        || afterObs.timelineId !== currentTimelineId
        || afterObs.timelineEpoch !== currentTimelineEpoch
      ) {
        throw new Error('Probe dispatch references unregistered or cross-worldline observations.')
      }

      if (ambiguousOpenDispatchObservationIds.has(beforeObs.observationId)) {
        throw new Error(
          `Cannot use unattributed or ambiguous observation "${beforeObs.observationId}" as probe dispatch beforeObservationId baseline.`,
        )
      }

      // `P0-02`: Mandatory two-phase `beginTrustedProbeDispatch` record — NEVER fall back to `beforeSeq`!
      const pending = pendingTwoPhaseDispatches.get(cleanReceiptId)
      if (!pending)
        throw new Error(`Probe dispatch causal sequence invalid: missing beginTrustedProbeDispatch record for receiptId "${cleanReceiptId}".`)

      if (
        pending.timelineId !== currentTimelineId
        || pending.timelineEpoch !== currentTimelineEpoch
        || pending.beforeObservationId !== beforeObs.observationId
        || ambiguousOpenDispatchObservationIds.has(pending.beforeObservationId)
      ) {
        throw new Error('Probe dispatch beforeObservationId or worldline does not match beginTrustedProbeDispatch record.')
      }

      if (rawDispatchedAtStep !== undefined && rawDispatchedAtStep !== pending.dispatchedAtStep)
        throw new Error('Probe dispatch dispatchedAtStep conflicts with beginTrustedProbeDispatch record.')

      const actualDispatchedAtStep = pending.dispatchedAtStep

      const beforeSeq = beforeObs.ledgerSequence ?? 0
      const afterSeq = afterObs.ledgerSequence ?? 0
      if (
        !isValidStepInteger(actualDispatchedAtStep)
        || beforeObs.stepIndex > actualDispatchedAtStep
        || actualDispatchedAtStep > afterObs.stepIndex
        || afterObs.stepIndex > rawStepIndex
        || beforeSeq <= 0
        || beforeSeq >= afterSeq
      ) {
        throw new Error('Probe dispatch temporal order invalid: must satisfy beforeObs <= dispatchedAtStep <= afterObs <= registeredStep.')
      }

      if (pending.dispatchSequence <= beforeSeq || pending.dispatchSequence >= afterSeq)
        throw new Error('Probe dispatch causal sequence invalid: must satisfy beforeSeq < dispatchSeq < afterSeq.')

      if (rawDispatchedAt !== undefined) {
        const dispatchMs = Date.parse(rawDispatchedAt)
        const beforeMs = Date.parse(beforeObs.observation.capturedAt)
        const afterMs = Date.parse(afterObs.observation.capturedAt)
        if (!Number.isFinite(dispatchMs) || (Number.isFinite(beforeMs) && dispatchMs < beforeMs) || (Number.isFinite(afterMs) && dispatchMs > afterMs))
          throw new Error('Probe dispatch timestamp falls outside [beforeObservation.capturedAt, afterObservation.capturedAt].')
      }

      if (
        ambiguousOpenDispatchObservationIds.has(afterObs.observationId)
        || afterObs.originDispatchReceiptId !== cleanReceiptId
      ) {
        throw new Error(
          `Cannot retroactively bind unattributed or ambiguous observation "${afterObs.observationId}" to probe dispatch "${cleanReceiptId}"; bind originDispatchReceiptId at registration or use recordTrustedProbeOutcomeAndDispatch.`,
        )
      }

      const existingAfterObsOwner = dispatchReceiptIdByAfterObsId.get(afterObs.observationId)
      if (existingAfterObsOwner !== undefined && existingAfterObsOwner !== cleanReceiptId) {
        throw new Error(
          `Immutable observation dispatch provenance conflict: afterObservationId "${afterObs.observationId}" is already bound to dispatch "${existingAfterObsOwner}".`,
        )
      }
      const pendingBoundAfterObs = afterObsIdByPendingReceiptId.get(cleanReceiptId)
      if (pendingBoundAfterObs !== undefined && pendingBoundAfterObs !== afterObs.observationId) {
        throw new Error(
          `Immutable pending dispatch provenance conflict: receiptId "${cleanReceiptId}" was already bound to afterObservationId "${pendingBoundAfterObs}".`,
        )
      }

      // `P0-02` & `P2-A` R11: Explicit field-by-field construction binding `beforeObservationId: pending.beforeObservationId`
      // from validated single-read locals (ZERO `...dispatch` spread!), frozen BEFORE clock advance or ledger commit!
      const nextSeq = ledgerSequenceCounter + 1
      const frozenDispatch: DispatchedProbeActionRecord = deepFreeze({
        receiptId: cleanReceiptId,
        stepIndex: rawStepIndex,
        dispatchedAtStep: actualDispatchedAtStep,
        ...(rawDispatchedAt !== undefined ? { dispatchedAt: rawDispatchedAt } : {}),
        timelineId: pending.timelineId,
        timelineEpoch: pending.timelineEpoch,
        actionOp: parsedActionOp,
        ...(rawTargetLabel !== undefined ? { targetLabel: rawTargetLabel } : {}),
        ...(rawTargetRef !== undefined ? { targetRef: rawTargetRef } : {}),
        ...(rawKey !== undefined ? { key: rawKey } : {}),
        ...(clonedNormalizedArgs !== undefined ? { normalizedArgs: clonedNormalizedArgs } : {}),
        dispatched: true,
        beforeObservationId: pending.beforeObservationId,
        afterObservationId: afterObs.observationId,
        dispatchSequence: pending.dispatchSequence,
        ledgerSequence: nextSeq,
      })

      const crossedHypothesisConfoundBoundary = [...worldlineHypotheses.values()].some(
        h =>
          h.taintedThroughSequence !== undefined
          && (pending.dispatchSequence <= h.taintedThroughSequence || beforeSeq <= h.taintedThroughSequence),
      )

      advanceTrustedStepWithPreReadClock(rawStepIndex)
      pendingTwoPhaseDispatches.delete(cleanReceiptId)
      afterObsIdByPendingReceiptId.delete(cleanReceiptId)
      ledgerSequenceCounter = nextSeq
      trustedDispatchLedger.set(cleanReceiptId, frozenDispatch)
      dispatchReceiptIdByAfterObsId.set(afterObs.observationId, cleanReceiptId)

      if (taintedDispatchReceiptIds.has(cleanReceiptId) || crossedHypothesisConfoundBoundary) {
        taintedDispatchReceiptIds.add(cleanReceiptId)
        taintedObservationIds.add(afterObs.observationId)
      }

      return frozenDispatch
    })

  const recordTrustedProbeOutcomeAndDispatch: EpistemicHypothesisSandbox['recordTrustedProbeOutcomeAndDispatch'] = params =>
    withSupervisorMutationLock('recordTrustedProbeOutcomeAndDispatch', () => {
      // `P0-02` & `P2-A` R11 (`S4239-4365`): Capture ALL fields of `afterObservation` and `dispatch` ONCE at entry;
      // NEVER spread `...rawAfter` or `...rawDispatch`, explicitly bind `beforeObservationId: pending.beforeObservationId`,
      // and commit clock with captured `rawDispatchStepIndex`!
      const rawAfter = params.afterObservation
      const rawDispatch = params.dispatch

      const rawAfterObsId = rawAfter.observationId
      const rawAfterStepIndex = rawAfter.stepIndex
      const rawAfterTimelineId = rawAfter.timelineId
      const rawAfterTimelineEpoch = rawAfter.timelineEpoch
      const rawAfterSurfaceObs = rawAfter.observation
      const rawAfterEvidenceRefs = rawAfter.evidenceRefs
      const rawAfterSceneKey = rawAfter.currentSceneKey
      const rawAfterEvalState = rawAfter.evalState
      const rawAfterEntityTable = rawAfter.entityTable
      const rawAfterResources = rawAfter.resourceValues
      const rawAfterUnlockedCaps = rawAfter.unlockedCapabilities
      const rawAfterTransitions = rawAfter.verifiedTransitions
      const rawAfterOriginReceiptId = rawAfter.originDispatchReceiptId

      const rawDispatchReceiptId = rawDispatch.receiptId
      const rawDispatchStepIndex = rawDispatch.stepIndex
      const rawDispatchedAtStep = rawDispatch.dispatchedAtStep
      const rawDispatchedAt = rawDispatch.dispatchedAt
      const rawDispatchTimelineId = rawDispatch.timelineId
      const rawDispatchTimelineEpoch = rawDispatch.timelineEpoch
      const rawActionOp = rawDispatch.actionOp
      const rawTargetLabel = rawDispatch.targetLabel
      const rawTargetRef = rawDispatch.targetRef
      const rawKey = rawDispatch.key
      const compositeMemoCtx = createMaterializationMemoContext()
      const rawNormalizedArgs = rawDispatch.normalizedArgs
      const clonedNormalizedArgs = rawNormalizedArgs !== undefined
        ? materializePlainOrRethrow<Readonly<Record<string, string | number | boolean>>>(rawNormalizedArgs, 'dispatch.normalizedArgs', compositeMemoCtx)
        : undefined
      const rawDispatchedFlag = rawDispatch.dispatched
      const rawBeforeObsId = rawDispatch.beforeObservationId

      // `P0-02-A` R12/R13 (`S4893-5009`): Materialize pure detached plain-data snapshots ONCE across `compositeMemoCtx`!
      if (!rawAfterSurfaceObs || typeof rawAfterSurfaceObs !== 'object' || Array.isArray(rawAfterSurfaceObs))
        throw new Error('AuthoritativeObservationSnapshot requires a plain object observation.')
      const plainAfterSurfaceObs = materializePlainOrRethrow<AtomicSurfaceObservation>(rawAfterSurfaceObs, 'afterObservation.observation', compositeMemoCtx)
      if (
        typeof plainAfterSurfaceObs.observationId !== 'string'
        || typeof plainAfterSurfaceObs.surfaceHash !== 'string'
        || typeof plainAfterSurfaceObs.capturedAt !== 'string'
        || !Array.isArray(plainAfterSurfaceObs.visibleTextBlocks)
        || !Array.isArray(plainAfterSurfaceObs.elements)
      ) {
        throw new TypeError('AuthoritativeObservationSnapshot observation is missing required plain surface fields.')
      }
      const plainAfterEvidenceRefs = materializePlainStringArrayOrRethrow(rawAfterEvidenceRefs, 'afterObservation.evidenceRefs', compositeMemoCtx)
      const plainAfterEvalState = rawAfterEvalState !== undefined
        ? materializePlainOrRethrow<OfflineEvaluatedState>(rawAfterEvalState, 'afterObservation.evalState', compositeMemoCtx)
        : undefined
      const plainAfterEntityTable = rawAfterEntityTable !== undefined
        ? materializePlainOrRethrow<GenericEntityTableState>(rawAfterEntityTable, 'afterObservation.entityTable', compositeMemoCtx)
        : undefined
      const plainAfterResources = rawAfterResources !== undefined
        ? materializePlainOrRethrow<Readonly<Record<string, number>>>(rawAfterResources, 'afterObservation.resourceValues', compositeMemoCtx)
        : undefined
      const plainAfterUnlockedCaps = rawAfterUnlockedCaps !== undefined
        ? [...materializePlainStringArrayOrRethrow(rawAfterUnlockedCaps, 'afterObservation.unlockedCapabilities', compositeMemoCtx)]
        : undefined
      const plainAfterTransitions = rawAfterTransitions !== undefined
        ? [...materializePlainStringArrayOrRethrow(rawAfterTransitions, 'afterObservation.verifiedTransitions', compositeMemoCtx)]
        : undefined

      const cleanReceiptId = rawDispatchReceiptId.trim()
      if (!cleanReceiptId || trustedDispatchLedger.has(cleanReceiptId))
        throw new Error(`Duplicate or empty probe dispatch receiptId: "${cleanReceiptId}".`)
      if (rawDispatchedFlag !== true)
        throw new Error('Probe dispatch record requires dispatched === true.')
      const parsedActionOp = v.parse(EpistemicProbeActionOpSchema, rawActionOp)

      if (
        rawAfterOriginReceiptId !== undefined
        && rawAfterOriginReceiptId.trim() !== cleanReceiptId
      ) {
        throw new Error('recordTrustedProbeOutcomeAndDispatch afterObservation.originDispatchReceiptId conflicts with dispatch.receiptId.')
      }

      const snapTimelineId = (rawAfterTimelineId ?? currentTimelineId).trim() || currentTimelineId
      if (
        snapTimelineId !== currentTimelineId
        || rawAfterTimelineEpoch !== currentTimelineEpoch
        || rawDispatchTimelineId !== currentTimelineId
        || rawDispatchTimelineEpoch !== currentTimelineEpoch
      ) {
        throw new Error('Composite observation/dispatch timeline or epoch does not match active worldline.')
      }

      if (
        !isValidStepInteger(rawAfterStepIndex)
        || rawAfterStepIndex < worldlineStep
        || !isValidStepInteger(rawDispatchStepIndex)
        || rawDispatchStepIndex < rawAfterStepIndex
      ) {
        throw new Error('Composite observation/dispatch stepIndex regressed or out of order.')
      }

      const obsId = rawAfterObsId.trim()
      if (!obsId || plainAfterSurfaceObs.observationId !== obsId)
        throw new Error('AuthoritativeObservationSnapshot observationId must match observation.observationId.')

      if (rawBeforeObsId === obsId)
        throw new Error('Probe dispatch beforeObservationId and afterObservationId must be distinct snapshots.')

      const beforeObs = trustedObservationLedger.get(rawBeforeObsId)
      if (
        !beforeObs
        || beforeObs.timelineId !== currentTimelineId
        || beforeObs.timelineEpoch !== currentTimelineEpoch
      ) {
        throw new Error('Probe dispatch references unregistered or cross-worldline beforeObservationId.')
      }

      if (ambiguousOpenDispatchObservationIds.has(beforeObs.observationId)) {
        throw new Error(
          `Cannot use unattributed or ambiguous observation "${beforeObs.observationId}" as probe dispatch beforeObservationId baseline.`,
        )
      }

      const pending = pendingTwoPhaseDispatches.get(cleanReceiptId)
      if (!pending)
        throw new Error(`Probe dispatch causal sequence invalid: missing beginTrustedProbeDispatch record for receiptId "${cleanReceiptId}".`)

      if (
        pending.timelineId !== currentTimelineId
        || pending.timelineEpoch !== currentTimelineEpoch
        || pending.beforeObservationId !== beforeObs.observationId
        || ambiguousOpenDispatchObservationIds.has(pending.beforeObservationId)
        || (rawDispatchedAtStep !== undefined && rawDispatchedAtStep !== pending.dispatchedAtStep)
      ) {
        throw new Error('Probe dispatch beforeObservationId, dispatchedAtStep, or worldline conflicts with beginTrustedProbeDispatch record.')
      }

      const actualDispatchedAtStep = pending.dispatchedAtStep
      const beforeSeq = beforeObs.ledgerSequence ?? 0
      if (
        !isValidStepInteger(actualDispatchedAtStep)
        || beforeObs.stepIndex > actualDispatchedAtStep
        || actualDispatchedAtStep > rawAfterStepIndex
        || rawAfterStepIndex > rawDispatchStepIndex
        || beforeSeq <= 0
        || pending.dispatchSequence <= beforeSeq
      ) {
        throw new Error('Probe dispatch temporal or causal sequence order invalid.')
      }

      if (rawDispatchedAt !== undefined) {
        const dispatchMs = Date.parse(rawDispatchedAt)
        const beforeMs = Date.parse(beforeObs.observation.capturedAt)
        const afterMs = Date.parse(plainAfterSurfaceObs.capturedAt)
        if (!Number.isFinite(dispatchMs) || (Number.isFinite(beforeMs) && dispatchMs < beforeMs) || (Number.isFinite(afterMs) && dispatchMs > afterMs))
          throw new Error('Probe dispatch timestamp falls outside [beforeObservation.capturedAt, afterObservation.capturedAt].')
      }

      const cleanRefs = [...new Set(plainAfterEvidenceRefs.map(r => r.trim()).filter(Boolean))]
      if (cleanRefs.length === 0)
        throw new Error('AuthoritativeObservationSnapshot requires at least one evidenceRef.')

      const pendingBoundAfterObs = afterObsIdByPendingReceiptId.get(cleanReceiptId)
      if (pendingBoundAfterObs !== undefined && pendingBoundAfterObs !== obsId)
        throw new Error(`Immutable pending dispatch provenance conflict: receiptId "${cleanReceiptId}" was already bound to "${pendingBoundAfterObs}".`)

      const existingAfterObsOwner = dispatchReceiptIdByAfterObsId.get(obsId)
      if (existingAfterObsOwner !== undefined && existingAfterObsOwner !== cleanReceiptId)
        throw new Error(`Immutable observation dispatch provenance conflict: "${obsId}" is already bound to "${existingAfterObsOwner}".`)

      const candidateObsWithoutSeq: Omit<AuthoritativeObservationSnapshot, 'ledgerSequence'> = {
        observationId: obsId,
        stepIndex: rawAfterStepIndex,
        timelineId: snapTimelineId,
        timelineEpoch: rawAfterTimelineEpoch,
        observation: plainAfterSurfaceObs,
        evidenceRefs: cleanRefs,
        originDispatchReceiptId: cleanReceiptId,
        ...(rawAfterSceneKey !== undefined ? { currentSceneKey: rawAfterSceneKey } : {}),
        ...(plainAfterEvalState !== undefined ? { evalState: plainAfterEvalState } : {}),
        ...(plainAfterEntityTable !== undefined ? { entityTable: plainAfterEntityTable } : {}),
        ...(plainAfterResources !== undefined ? { resourceValues: plainAfterResources } : {}),
        ...(plainAfterUnlockedCaps !== undefined ? { unlockedCapabilities: plainAfterUnlockedCaps } : {}),
        ...(plainAfterTransitions !== undefined ? { verifiedTransitions: plainAfterTransitions } : {}),
      }
      const incomingObsDigest = computeAuthoritativeSnapshotDigest(candidateObsWithoutSeq)
      const existingObs = trustedObservationLedger.get(obsId)
      if (existingObs) {
        if (ambiguousOpenDispatchObservationIds.has(obsId) || existingObs.originDispatchReceiptId !== cleanReceiptId) {
          throw new Error(
            `Cannot retroactively bind unattributed or ambiguous observation "${obsId}" to probe dispatch "${cleanReceiptId}".`,
          )
        }
        if (observationDigestById.get(obsId) !== incomingObsDigest)
          throw new Error(`Immutable observation ledger conflict: observationId "${obsId}" already registered with different content.`)
        if ((existingObs.ledgerSequence ?? 0) <= pending.dispatchSequence)
          throw new Error('Probe dispatch causal sequence invalid: must satisfy beforeSeq < dispatchSeq < afterSeq.')
      }
      else {
        for (const ref of cleanRefs) {
          const existingOwner = evidenceRefOwnerObservationId.get(ref)
          if (existingOwner && existingOwner !== obsId)
            throw new Error(`EvidenceRef "${ref}" is already bound to observation "${existingOwner}" and cannot be reused.`)
        }
        if (knownExternalHypothesisIds.has(obsId) || crossTimelineVerifiedRuleSources.has(obsId))
          throw new Error(`Conflicting provenance source kind for observationId "${obsId}".`)
        for (const ref of cleanRefs) {
          if (knownExternalHypothesisIds.has(ref) || crossTimelineVerifiedRuleSources.has(ref))
            throw new Error(`Conflicting provenance source kind for evidenceRef "${ref}".`)
        }
      }

      const obsSeq = existingObs ? (existingObs.ledgerSequence ?? ledgerSequenceCounter + 1) : ledgerSequenceCounter + 1
      const dispatchCommitSeq = existingObs ? ledgerSequenceCounter + 1 : ledgerSequenceCounter + 2

      const frozenAfterObs: AuthoritativeObservationSnapshot = existingObs ?? deepFreeze({
        ...candidateObsWithoutSeq,
        ledgerSequence: obsSeq,
      })
      const frozenDispatch: DispatchedProbeActionRecord = deepFreeze({
        receiptId: cleanReceiptId,
        stepIndex: rawDispatchStepIndex,
        dispatchedAtStep: actualDispatchedAtStep,
        ...(rawDispatchedAt !== undefined ? { dispatchedAt: rawDispatchedAt } : {}),
        timelineId: pending.timelineId,
        timelineEpoch: pending.timelineEpoch,
        actionOp: parsedActionOp,
        ...(rawTargetLabel !== undefined ? { targetLabel: rawTargetLabel } : {}),
        ...(rawTargetRef !== undefined ? { targetRef: rawTargetRef } : {}),
        ...(rawKey !== undefined ? { key: rawKey } : {}),
        ...(clonedNormalizedArgs !== undefined ? { normalizedArgs: clonedNormalizedArgs } : {}),
        dispatched: true,
        beforeObservationId: pending.beforeObservationId,
        afterObservationId: obsId,
        dispatchSequence: pending.dispatchSequence,
        ledgerSequence: dispatchCommitSeq,
      })
      const frozenCompositeResult = deepFreeze({
        afterObservation: frozenAfterObs,
        dispatch: frozenDispatch,
      })
      const crossedBoundary = [...worldlineHypotheses.values()].some(
        h =>
          h.taintedThroughSequence !== undefined
          && (pending.dispatchSequence <= h.taintedThroughSequence || beforeSeq <= h.taintedThroughSequence),
      )
      const compositeWallMs = readValidatedWallClockMs()

      advanceTrustedStepWithPreReadClock(rawDispatchStepIndex, compositeWallMs)
      ledgerSequenceCounter = dispatchCommitSeq

      if (!existingObs) {
        trustedObservationLedger.set(obsId, frozenAfterObs)
        observationDigestById.set(obsId, incomingObsDigest)
        updateBlankCaptureStreakUnlocked(plainAfterSurfaceObs, rawAfterStepIndex)
        registerTrustedNativeSourceUnlocked(obsId, 'native_observation')
        for (const ref of cleanRefs) {
          evidenceRefOwnerObservationId.set(ref, obsId)
          registerTrustedNativeSourceUnlocked(ref, 'native_observation')
        }
      }

      pendingTwoPhaseDispatches.delete(cleanReceiptId)
      afterObsIdByPendingReceiptId.delete(cleanReceiptId)
      trustedDispatchLedger.set(cleanReceiptId, frozenDispatch)
      dispatchReceiptIdByAfterObsId.set(obsId, cleanReceiptId)

      if (taintedDispatchReceiptIds.has(cleanReceiptId) || crossedBoundary) {
        taintedDispatchReceiptIds.add(cleanReceiptId)
        taintedObservationIds.add(obsId)
      }

      return frozenCompositeResult
    })

  const recordTrustedRecoveryEvent: EpistemicHypothesisSandbox['recordTrustedRecoveryEvent'] = event =>
    withSupervisorMutationLock('recordTrustedRecoveryEvent', () => {
      const rawEventId = event.eventId
      const rawStepIndex = event.stepIndex
      const rawTimelineId = event.timelineId
      const rawTimelineEpoch = event.timelineEpoch
      const rawIncidentId = event.incidentId
      const rawBlockedGoalId = event.blockedGoalId
      const rawImpasseFingerprint = event.impasseFingerprint
      const rawGrade = event.grade

      const tlId = (rawTimelineId ?? currentTimelineId).trim() || currentTimelineId
      if (tlId !== currentTimelineId || rawTimelineEpoch !== currentTimelineEpoch)
        throw new Error('Recovery event timeline/epoch does not match active worldline.')
      if (!isValidStepInteger(rawStepIndex) || rawStepIndex < worldlineStep)
        throw new Error('Recovery event stepIndex regressed behind worldlineStep.')

      const cleanId = rawEventId.trim()
      if (!cleanId)
        throw new Error('Recovery eventId must not be empty.')

      const candidateWithoutSeq: Omit<AuthoritativeRecoveryEventRecord, 'ledgerSequence'> = {
        eventId: cleanId,
        stepIndex: rawStepIndex,
        timelineId: tlId,
        timelineEpoch: rawTimelineEpoch,
        incidentId: rawIncidentId,
        blockedGoalId: rawBlockedGoalId,
        impasseFingerprint: rawImpasseFingerprint,
        grade: rawGrade,
      }
      const digest = computeDeterministicDigestHex(canonicalizeJsonValue(candidateWithoutSeq))
      const existing = trustedRecoveryLedger.get(cleanId)
      if (existing) {
        if (recoveryDigestById.get(cleanId) !== digest)
          throw new Error(`Immutable recovery ledger conflict: eventId "${cleanId}" already registered with different content.`)
        advanceTrustedStepWithPreReadClock(rawStepIndex)
        return existing
      }

      const nextSeq = ledgerSequenceCounter + 1
      const frozen: AuthoritativeRecoveryEventRecord = deepFreeze({
        ...candidateWithoutSeq,
        ledgerSequence: nextSeq,
      })
      advanceTrustedStepWithPreReadClock(rawStepIndex)
      ledgerSequenceCounter = nextSeq
      trustedRecoveryLedger.set(cleanId, frozen)
      recoveryDigestById.set(cleanId, digest)
      return frozen
    })

  const recordTrustedMilestone: EpistemicHypothesisSandbox['recordTrustedMilestone'] = milestone =>
    withSupervisorMutationLock('recordTrustedMilestone', () => {
      const rawMilestoneId = milestone.milestoneId
      const rawStepIndex = milestone.stepIndex
      const rawTimelineId = milestone.timelineId
      const rawTimelineEpoch = milestone.timelineEpoch
      const rawBlockedGoalId = milestone.blockedGoalId
      const rawImpasseFingerprint = milestone.impasseFingerprint
      const rawPredicate = milestone.predicate

      const tlId = (rawTimelineId ?? currentTimelineId).trim() || currentTimelineId
      if (tlId !== currentTimelineId || rawTimelineEpoch !== currentTimelineEpoch)
        throw new Error('Milestone timeline/epoch does not match active worldline.')
      if (!isValidStepInteger(rawStepIndex) || rawStepIndex < worldlineStep)
        throw new Error('Milestone stepIndex regressed behind worldlineStep.')

      const cleanId = rawMilestoneId.trim()
      if (!cleanId)
        throw new Error('Milestone milestoneId must not be empty.')
      const parsedPred = v.parse(SafeSemanticPredicateSchema, rawPredicate)

      const candidateWithoutSeq: Omit<AuthoritativeMilestoneRecord, 'ledgerSequence'> = {
        milestoneId: cleanId,
        stepIndex: rawStepIndex,
        timelineId: tlId,
        timelineEpoch: rawTimelineEpoch,
        blockedGoalId: rawBlockedGoalId,
        impasseFingerprint: rawImpasseFingerprint,
        predicate: parsedPred,
      }
      const digest = computeDeterministicDigestHex(canonicalizeJsonValue(candidateWithoutSeq))
      const existing = trustedMilestoneLedger.get(cleanId)
      if (existing) {
        if (milestoneDigestById.get(cleanId) !== digest)
          throw new Error(`Immutable milestone ledger conflict: milestoneId "${cleanId}" already registered with different content.`)
        advanceTrustedStepWithPreReadClock(rawStepIndex)
        return existing
      }

      const nextSeq = ledgerSequenceCounter + 1
      const frozen: AuthoritativeMilestoneRecord = deepFreeze({
        ...candidateWithoutSeq,
        ledgerSequence: nextSeq,
      })
      advanceTrustedStepWithPreReadClock(rawStepIndex)
      ledgerSequenceCounter = nextSeq
      trustedMilestoneLedger.set(cleanId, frozen)
      milestoneDigestById.set(cleanId, digest)
      return frozen
    })

  const recordTrustedVisualCapture: EpistemicHypothesisSandbox['recordTrustedVisualCapture'] = record =>
    withSupervisorMutationLock('recordTrustedVisualCapture', () => {
      const rawCaptureId = record.captureId
      const rawSourceObsId = record.sourceObservationId
      const rawTimelineId = record.timelineId
      const rawTimelineEpoch = record.timelineEpoch
      const rawFullVp = record.fullViewport
      const rawCrop = record.cropRect
      const rawPixelSha = record.pixelSha256
      const rawVisualCropDigest = record.visualCropDigest

      const tlId = (rawTimelineId ?? currentTimelineId).trim() || currentTimelineId
      if (tlId !== currentTimelineId || rawTimelineEpoch !== currentTimelineEpoch)
        throw new Error('Visual capture timeline/epoch does not match active worldline.')

      const cleanObsId = rawSourceObsId.trim()
      const cleanPixelSha = rawPixelSha.trim().toLowerCase()
      const cleanCropDigest = rawVisualCropDigest.trim()
      if (
        !cleanObsId
        || !/^[0-9a-f]{64}$/.test(cleanPixelSha)
        || !/^vcrop-sha256:[0-9a-f]{64}$/.test(cleanCropDigest)
      ) {
        throw new Error('AuthoritativeVisualCaptureRecord requires valid sourceObservationId, 64-hex pixelSha256, and vcrop-sha256 digest.')
      }

      const normalized: AuthoritativeVisualCaptureRecord = {
        ...(rawCaptureId ? { captureId: rawCaptureId.trim() } : {}),
        sourceObservationId: cleanObsId,
        timelineId: tlId,
        timelineEpoch: rawTimelineEpoch,
        fullViewport: { width: rawFullVp.width, height: rawFullVp.height },
        cropRect: {
          x: rawCrop.x,
          y: rawCrop.y,
          width: rawCrop.width,
          height: rawCrop.height,
        },
        pixelSha256: cleanPixelSha,
        visualCropDigest: cleanCropDigest,
      }
      const contentDigest = computeDeterministicDigestHex(canonicalizeJsonValue(normalized))
      const existing = trustedVisualCaptureLedger.get(cleanObsId)
      if (existing) {
        if (visualCaptureDigestByObsId.get(cleanObsId) !== contentDigest)
          throw new Error(`Immutable visual capture conflict for sourceObservationId "${cleanObsId}".`)
        return existing
      }

      const frozen = deepFreeze(normalized)
      trustedVisualCaptureLedger.set(cleanObsId, frozen)
      visualCaptureDigestByObsId.set(cleanObsId, contentDigest)
      return frozen
    })

  const getTrustedVisualCapture: EpistemicHypothesisSandbox['getTrustedVisualCapture'] = (sourceObservationId) => {
    const rec = trustedVisualCaptureLedger.get(sourceObservationId.trim())
    if (!rec || rec.timelineId !== currentTimelineId || rec.timelineEpoch !== currentTimelineEpoch)
      return undefined
    return rec
  }

  const prepareAuthorizedEscalationTicket: InternalSandboxControlHooks['prepareAuthorizedEscalationTicket'] = (params) => {
    const policySnap = snapshotAndValidateEpistemicPolicy(params.policy)
    if (!policySnap.ok)
      return undefined
    const validPolicy = policySnap.policy

    const incident = params.decision.incident
    const capability = params.decision.selectedCapability
    if (!params.decision.authorized || !incident || !capability)
      return undefined

    if (validPolicy.mode === 'off' || !validPolicy.capabilities.includes(capability))
      return undefined

    if (!isValidStepInteger(incident.detectedAtStep) || incident.detectedAtStep < worldlineStep)
      return undefined

    if (incident.timelineId !== currentTimelineId || incident.timelineEpoch !== currentTimelineEpoch)
      return undefined

    // `P1-02` & `P2-A` R8/R10/R12: Pure pre-commit preparation (ZERO clock, budget, sequence, or map mutations!).
    const singleReadObsMap = captureSingleReadObservationSnapshot(
      params.observedEvidenceById,
      [
        ...incident.evidenceRefs,
        ...(params.authorizedFilmstripRefs ?? []),
      ],
    )
    if (!singleReadObsMap)
      return undefined

    const previewDelta = incident.detectedAtStep - worldlineStep
    const previewCampaignStep = Math.max(monotonicCampaignStep + previewDelta, incident.detectedAtStep)
    const previewState = previewActiveEscalationState(
      incident.detectedAtStep,
      params.preReadWallMs,
      params.deferWallClockToCommit
        ? {
            deferWallClockIfStepUnblocked: true,
            maxConcurrentRequests: validPolicy.maxConcurrentRequests,
            candidateFingerprint: incident.semanticFingerprint,
          }
        : undefined,
    )
    const issuedWallMs = previewState.wallClockMs

    if (previewState.activeConcurrencyCount >= validPolicy.maxConcurrentRequests)
      return undefined

    if (previewState.inFlightFingerprints.has(incident.semanticFingerprint))
      return undefined

    const maxCostMicros = validPolicy.maxCampaignCost !== undefined
      ? toExactCostMicros(validPolicy.maxCampaignCost)
      : undefined

    if (
      monotonicCampaignRequestsUsed >= validPolicy.maxRequestsPerCampaign
      || (maxCostMicros !== undefined && monotonicCampaignCostMicros + params.decision.reservedCostMicros > maxCostMicros)
    ) {
      return undefined
    }

    const authorizedIds = new Set<string>(incident.evidenceRefs.map(r => r.trim()).filter(Boolean))
    for (const rawFsRef of params.authorizedFilmstripRefs ?? []) {
      const cleanFsRef = rawFsRef.trim()
      const fsRec = Object.hasOwn(singleReadObsMap, cleanFsRef) ? singleReadObsMap[cleanFsRef] : undefined
      if (
        cleanFsRef
        && fsRec
        && fsRec.evidenceId.trim() === cleanFsRef
        && fsRec.timelineId === currentTimelineId
        && fsRec.timelineEpoch === currentTimelineEpoch
        && isValidStepInteger(fsRec.stepIndex)
        && fsRec.stepIndex <= incident.detectedAtStep
        && doesObservationRelateToObstacle(fsRec, incident.blockedGoalId, incident.blockedFrontierFingerprint)
      ) {
        authorizedIds.add(cleanFsRef)
      }
    }

    // `P1-02` R12 (`S4882-4905`): Use null-prototype dictionaries (`Object.create(null)`) so special own keys
    // such as `'__proto__'` are stored as normal own records without mutating prototype state!
    const frozenObsMap: Record<string, TrustedObservedEvidenceRecord> = Object.create(null)
    const frozenDigestsMap: Record<string, string> = Object.create(null)
    const orderedContentDigests: string[] = []
    const authorizedObsList: TrustedObservedEvidenceRecord[] = []

    for (const ref of authorizedIds) {
      const clonedRec = Object.hasOwn(singleReadObsMap, ref) ? singleReadObsMap[ref] : undefined
      if (
        clonedRec
        && clonedRec.evidenceId.trim() === ref
        && clonedRec.timelineId === currentTimelineId
        && clonedRec.timelineEpoch === currentTimelineEpoch
        && isValidStepInteger(clonedRec.stepIndex)
        && clonedRec.stepIndex <= incident.detectedAtStep
        && doesObservationRelateToObstacle(clonedRec, incident.blockedGoalId, incident.blockedFrontierFingerprint)
      ) {
        const contentDig = computeObservationContentDigest(clonedRec)
        const integrityDig = computeObservationIntegrityDigest(clonedRec)
        frozenObsMap[ref] = clonedRec
        frozenDigestsMap[ref] = integrityDig
        authorizedObsList.push(clonedRec)
        if (incident.evidenceRefs.includes(ref))
          orderedContentDigests.push(contentDig)
      }
    }

    if (authorizedObsList.length === 0)
      return undefined

    const frozenAffordances: RegisteredObstacleAffordance[] = []
    for (const rawAff of params.registeredAffordances ?? []) {
      const matAff = materializeBoundedRegisteredAffordanceAst(rawAff)
      if (!matAff.ok)
        continue
      const parsedAff = v.safeParse(RegisteredObstacleAffordanceSchema, {
        affordanceId: matAff.value.affordanceId,
        blockedGoalId: matAff.value.blockedGoalId,
        probeContract: matAff.value.probeContract,
        preconditions: matAff.value.preconditions,
        expectedObservableSignal: matAff.value.expectedObservableSignal,
        falsificationSignals: matAff.value.falsificationSignals,
        ...(matAff.value.estimatedStepsToVerificationPoint !== undefined
          ? { estimatedStepsToVerificationPoint: matAff.value.estimatedStepsToVerificationPoint }
          : {}),
        ...(matAff.value.maximumProbes !== undefined ? { maximumProbes: matAff.value.maximumProbes } : {}),
      })
      if (!parsedAff.success || parsedAff.output.blockedGoalId !== incident.blockedGoalId)
        continue
      if (!isAffordanceGroundedInAuthorizedObservations(parsedAff.output, authorizedObsList))
        continue
      const treeCheck = doesCandidateTreeContainInjectionOrSpoiler({
        claim: parsedAff.output.affordanceId,
        proposedProbe: parsedAff.output.affordanceId,
        probeContract: parsedAff.output.probeContract,
        preconditions: parsedAff.output.preconditions,
        expectedObservableSignal: parsedAff.output.expectedObservableSignal,
        falsificationSignals: parsedAff.output.falsificationSignals,
      })
      if (!treeCheck.hasInjection && !treeCheck.hasSpoiler)
        frozenAffordances.push(deepFreeze(parsedAff.output))
    }

    const candidateTicketSeq = ticketSeq + 1
    const ticketId = `auth-tkt-${candidateTicketSeq}-${currentTimelineId}-e${currentTimelineEpoch}`
    const permitTtl = validPolicy.permitTtlSteps
    const frozenIncident = deepFreeze({ ...incident })
    const frozenPriorEscalation = deepFreeze({
      incidentId: frozenIncident.incidentId,
      semanticFingerprint: frozenIncident.semanticFingerprint,
      timelineId: frozenIncident.timelineId,
      timelineEpoch: frozenIncident.timelineEpoch,
      evidenceRefsSnapshot: [...frozenIncident.evidenceRefs],
      observationContentDigests: orderedContentDigests,
      escalatedAtStep: frozenIncident.detectedAtStep,
    })
    const frozenObservationsRecord = deepFreeze(frozenObsMap)
    const frozenObservationDigestsRecord = deepFreeze(frozenDigestsMap)
    const frozenAffordanceList = deepFreeze(frozenAffordances)

    const expiresCampaignStep = previewCampaignStep + permitTtl
    const watchdogSteps = validPolicy.inFlightWatchdogSteps ?? options.defaultInFlightWatchdogSteps ?? permitTtl
    const watchdogMs = validPolicy.inFlightWatchdogMs ?? options.defaultInFlightWatchdogMs ?? DEFAULT_IN_FLIGHT_WATCHDOG_MS

    const baseWallMs = issuedWallMs ?? 0
    const slotEntry: ManagedEscalationSlotEntry = {
      ticketId,
      authorizedIncident: frozenIncident,
      authorizedEvidenceIds: authorizedIds,
      frozenObservationsById: frozenObservationsRecord,
      frozenObservationDigests: frozenObservationDigestsRecord,
      frozenRegisteredAffordances: frozenAffordanceList,
      capability,
      issuedAtStep: frozenIncident.detectedAtStep,
      expiresAtStep: frozenIncident.detectedAtStep + permitTtl,
      issuedAtCampaignStep: previewCampaignStep,
      expiresAtCampaignStep: expiresCampaignStep,
      inFlightWatchdogSteps: watchdogSteps,
      inFlightWatchdogMs: watchdogMs,
      unconsumedExpiresAtWallMs: baseWallMs + Math.max(watchdogMs, DEFAULT_UNCONSUMED_PERMIT_WALL_MS),
      inFlightExpiresAtCampaignStep: previewCampaignStep + watchdogSteps,
      inFlightExpiresAtWallMs: baseWallMs + watchdogMs,
      reservedCostMicros: params.decision.reservedCostMicros,
      allowVisualEvidence: validPolicy.allowVisualEvidence,
      state: 'pending_query',
      slotHeld: true,
    }

    return {
      candidateTicketSeq,
      ticketId,
      issuedWallMs,
      validPolicy,
      frozenIncident,
      frozenPriorEscalation,
      slotEntry,
    }
  }

  const verifyPreparedTicketPreCommitInvariants = (prepared: PreparedEscalationTicket, commitWallMs: number): void => {
    // `P0-01-A` & `P0-01-B` R12: Immediately before final commit, re-verify ticket sequence, policy mode/capability/visual flag,
    // concurrency slots, budget, and worldline!
    if (
      ticketSeq + 1 !== prepared.candidateTicketSeq
      || managedSlotsByTicket.has(prepared.ticketId)
      || prepared.frozenIncident.timelineId !== currentTimelineId
      || prepared.frozenIncident.timelineEpoch !== currentTimelineEpoch
      || !isValidStepInteger(prepared.frozenIncident.detectedAtStep)
      || prepared.frozenIncident.detectedAtStep < worldlineStep
    ) {
      throw new Error('Pre-commit ticket sequence or worldline invariant violated due to concurrent/re-entrant mutation.')
    }

    if (
      prepared.validPolicy.mode === 'off'
      || !prepared.validPolicy.capabilities.includes(prepared.slotEntry.capability)
      || prepared.slotEntry.allowVisualEvidence !== prepared.validPolicy.allowVisualEvidence
    ) {
      throw new Error('Pre-commit policy mode or capability authorization invariant violated.')
    }

    const commitPreview = previewActiveEscalationState(prepared.frozenIncident.detectedAtStep, commitWallMs)
    const maxCostMicros = prepared.validPolicy.maxCampaignCost !== undefined
      ? toExactCostMicros(prepared.validPolicy.maxCampaignCost)
      : undefined
    if (
      commitPreview.activeConcurrencyCount >= prepared.validPolicy.maxConcurrentRequests
      || commitPreview.inFlightFingerprints.has(prepared.frozenIncident.semanticFingerprint)
      || monotonicCampaignRequestsUsed >= prepared.validPolicy.maxRequestsPerCampaign
      || (maxCostMicros !== undefined && monotonicCampaignCostMicros + prepared.slotEntry.reservedCostMicros > maxCostMicros)
    ) {
      throw new Error('Pre-commit concurrency or campaign budget invariant violated.')
    }
  }

  const commitPreparedEscalationTicket: InternalSandboxControlHooks['commitPreparedEscalationTicket'] = (prepared) => {
    const commitWallMs = prepared.issuedWallMs ?? readValidatedWallClockMs()
    prepared.issuedWallMs = commitWallMs
    prepared.slotEntry.unconsumedExpiresAtWallMs = commitWallMs + Math.max(prepared.slotEntry.inFlightWatchdogMs, DEFAULT_UNCONSUMED_PERMIT_WALL_MS)
    prepared.slotEntry.inFlightExpiresAtWallMs = commitWallMs + prepared.slotEntry.inFlightWatchdogMs
    verifyPreparedTicketPreCommitInvariants(prepared, commitWallMs)
    advanceTrustedStepWithPreReadClock(prepared.frozenIncident.detectedAtStep, commitWallMs)
    ticketSeq = prepared.candidateTicketSeq
    monotonicCampaignRequestsUsed += 1
    monotonicCampaignCostMicros += prepared.slotEntry.reservedCostMicros
    incidents.set(prepared.frozenIncident.incidentId, prepared.frozenIncident)
    priorEscalations.push(prepared.frozenPriorEscalation)
    managedSlotsByTicket.set(prepared.ticketId, prepared.slotEntry)
    return prepared.ticketId
  }

  const reserveAuthorizedEscalationTicket: InternalSandboxControlHooks['reserveAuthorizedEscalationTicket'] = (params) => {
    const prepared = prepareAuthorizedEscalationTicket(params)
    if (!prepared)
      return undefined
    return commitPreparedEscalationTicket(prepared)
  }

  const prepareAndCommitAtomicPermitIssuance: InternalSandboxControlHooks['prepareAndCommitAtomicPermitIssuance'] = (params) => {
    // `P2-A` R10 (`S4380-4386, S7005-7023`): Stage escalation ticket AND build, privacy-check, and freeze BOTH
    // `boundRequest` and `frozenPermit` BEFORE committing ANY budget charge, ticket/permit counter, history, or clock!
    const { preparedTicket } = params
    const entry = preparedTicket.slotEntry

    let verifiedVisualCropDigest: string | undefined
    if (params.requestedVisualObservationId !== undefined || params.callerVisualCropDigest !== undefined) {
      const candidateObsIds = params.requestedVisualObservationId
        ? [params.requestedVisualObservationId.trim()]
        : [...entry.authorizedEvidenceIds]

      let matchedCapture: AuthoritativeVisualCaptureRecord | undefined
      for (const obsId of candidateObsIds) {
        if (!entry.authorizedEvidenceIds.has(obsId))
          continue
        const cap = getTrustedVisualCapture(obsId)
        if (!cap)
          continue
        if (params.callerVisualCropDigest !== undefined && cap.visualCropDigest !== params.callerVisualCropDigest.trim())
          continue
        matchedCapture = cap
        break
      }

      if (!matchedCapture || !entry.allowVisualEvidence) {
        const failedVisualQuery: BuildGroundedEpistemicQueryResult = deepFreeze({
          ok: false,
          failureReason: 'unverified_visual_capture_provenance',
          searchQuery: '',
          acceptedTerms: [],
          rejectedTerms: [],
        })
        const rejectedDec = deepFreeze({
          ...params.rawDecision,
          authorized: false,
          level: 'E1_local_mrs' as const,
          incident: undefined,
          rejectionReason: 'missing_trusted_observations' as const,
        })
        return deepFreeze({
          escalationDecision: rejectedDec,
          queryResult: failedVisualQuery,
        })
      }
      verifiedVisualCropDigest = matchedCapture.visualCropDigest
    }

    const builtResult = params.buildWithFrozenSnapshot({
      incident: entry.authorizedIncident,
      authorizedEvidenceIds: entry.authorizedEvidenceIds,
      observedEvidenceById: entry.frozenObservationsById,
      registeredAffordances: entry.frozenRegisteredAffordances,
      capability: entry.capability,
      verifiedVisualCropDigest,
    })

    if (!builtResult.ok || !builtResult.request) {
      const frozenFailedQuery = deepFreeze({ ...builtResult })
      const rejectedDec = deepFreeze({
        ...params.rawDecision,
        authorized: false,
        level: 'E1_local_mrs' as const,
        incident: undefined,
        rejectionReason: 'missing_concrete_knowledge_gap' as const,
      })
      return deepFreeze({
        escalationDecision: rejectedDec,
        queryResult: frozenFailedQuery,
      })
    }

    const rawReq = builtResult.request
    if (ticketIdByRequestId.has(rawReq.requestId)) {
      const dupQuery: BuildGroundedEpistemicQueryResult = deepFreeze({
        ok: false,
        failureReason: 'missing_or_consumed_authorization',
        searchQuery: '',
        acceptedTerms: [],
        rejectedTerms: [],
      })
      const rejectedDec = deepFreeze({
        ...params.rawDecision,
        authorized: false,
        level: 'E1_local_mrs' as const,
        incident: undefined,
        rejectionReason: 'duplicate_inflight_incident' as const,
      })
      return deepFreeze({
        escalationDecision: rejectedDec,
        queryResult: dupQuery,
      })
    }

    const candidatePermitSeq = permitSeq + 1
    const permitId = `perm-${candidatePermitSeq}-${currentTimelineId}-e${currentTimelineEpoch}`
    const boundDigest = computeEpistemicRequestDigest({
      ...rawReq,
      capability: entry.capability,
    })
    const boundRequest: EpistemicRequest = deepFreeze({
      ...rawReq,
      permitId,
      capability: entry.capability,
      queryDigest: boundDigest,
    })

    const permitCandidate: EpistemicEscalationPermit = {
      permitId,
      requestId: boundRequest.requestId,
      incidentId: boundRequest.incidentId,
      impasseFingerprint: boundRequest.impasseFingerprint,
      timelineId: boundRequest.timelineId,
      timelineEpoch: boundRequest.timelineEpoch,
      capability: entry.capability,
      queryDigest: boundRequest.queryDigest,
      issuedAtStep: entry.issuedAtStep,
      expiresAtStep: entry.expiresAtStep,
      issuedAtCampaignStep: entry.issuedAtCampaignStep,
      expiresAtCampaignStep: entry.expiresAtCampaignStep,
      reservedCostMicros: entry.reservedCostMicros,
      allowVisualEvidence: entry.allowVisualEvidence,
    }

    const frozenPermit = deepFreeze(v.parse(EpistemicEscalationPermitSchema, permitCandidate))
    const authorizedDecision = deepFreeze({
      ...params.rawDecision,
      authorizationTicketId: preparedTicket.ticketId,
    })
    const finalQueryResult: BuildGroundedEpistemicQueryResult = deepFreeze({
      ...builtResult,
      request: boundRequest,
      permit: frozenPermit,
    })
    const finalCompositeOutcome = deepFreeze({
      escalationDecision: authorizedDecision,
      queryResult: finalQueryResult,
    })

    // `P0-01` & `P2-R13-01`: Sample commit wall-clock AFTER query build & privacy checks complete (when deferred),
    // anchor the new permit's unconsumed TTL to `commitWallMs`, and re-verify invariants immediately before commit!
    const commitWallMs = preparedTicket.issuedWallMs ?? readValidatedWallClockMs()
    preparedTicket.issuedWallMs = commitWallMs
    if (
      permitSeq + 1 !== candidatePermitSeq
      || ticketIdByPermitId.has(frozenPermit.permitId)
      || ticketIdByRequestId.has(boundRequest.requestId)
      || entry.state !== 'pending_query'
      || !entry.slotHeld
    ) {
      throw new Error('Pre-commit permit issuance invariant violated due to concurrent/re-entrant mutation.')
    }
    verifyPreparedTicketPreCommitInvariants(preparedTicket, commitWallMs)

    // Single atomic commit block after ALL validation, privacy checks, pre-commit re-verification, and `deepFreeze` calls succeeded!
    entry.frozenPermit = frozenPermit
    entry.frozenRequest = boundRequest
    entry.state = 'permit_issued'
    commitPreparedEscalationTicket(preparedTicket)
    permitSeq = candidatePermitSeq
    ticketIdByPermitId.set(frozenPermit.permitId, entry.ticketId)
    ticketIdByRequestId.set(boundRequest.requestId, entry.ticketId)

    return finalCompositeOutcome
  }

  const cancelAuthorizationTicket = (ticketId: string): boolean => {
    if (inSupervisorMutation || inReadOnlyQueryDepth > 0) {
      recordBlockedReentrancyAttempt()
      return false
    }
    return withSupervisorMutationLock('cancelAuthorization', () => {
      const entry = managedSlotsByTicket.get(ticketId)
      if (!entry || (entry.state !== 'pending_query' && entry.state !== 'permit_issued'))
        return false
      const cancelWallMs = readValidatedWallClockMs()
      if (!isSlotActiveAtPreview(entry, worldlineStep, monotonicCampaignStep, cancelWallMs)) {
        const onActiveWorldline = entry.authorizedIncident.timelineId === currentTimelineId
          && entry.authorizedIncident.timelineEpoch === currentTimelineEpoch
        if (entry.slotHeld)
          terminateSlotEntry(entry, onActiveWorldline ? 'expired' : 'revoked')
        return false
      }
      terminateSlotEntry(entry, 'revoked')
      return true
    })
  }

  const bindQueryToAuthorizationTicket: InternalSandboxControlHooks['bindQueryToAuthorizationTicket'] = (params) => {
    // `P0-01-A` & `P2-A` R13 (`S5712-5919`):
    // 1) ZERO `reclaimExpiredAuthorizations` before caller getters and `buildWithFrozenSnapshot` (`hostLeakGuard`) finish,
    //    so a throwing getter/hook leaves expired sibling slots completely untouched in memory!
    // 2) Sample the authoritative commit wall-clock (`commitWallMs`) ONCE AFTER `buildWithFrozenSnapshot` returns,
    //    rejecting ticket binding if the current ticket crossed `unconsumedExpiresAtWallMs` during the callback!
    const entry = managedSlotsByTicket.get(params.ticketId)
    if (!entry || entry.state !== 'pending_query') {
      return {
        ok: false,
        failureReason: 'missing_or_consumed_authorization',
        searchQuery: '',
        acceptedTerms: [],
        rejectedTerms: [],
      }
    }

    const stepExpiredUpFront = monotonicCampaignStep > entry.expiresAtCampaignStep
      || worldlineStep > entry.expiresAtStep

    if (
      entry.authorizedIncident.timelineId !== currentTimelineId
      || entry.authorizedIncident.timelineEpoch !== currentTimelineEpoch
      || stepExpiredUpFront
    ) {
      terminateSlotEntry(entry, stepExpiredUpFront ? 'expired' : 'revoked')
      return {
        ok: false,
        failureReason: 'missing_or_consumed_authorization',
        searchQuery: '',
        acceptedTerms: [],
        rejectedTerms: [],
      }
    }

    if (params.callerIncident) {
      const inc = params.callerIncident
      const incId = inc.incidentId
      const incFp = inc.semanticFingerprint
      const incGoal = inc.blockedGoalId
      const incQuestion = inc.unresolvedQuestion
      const incStep = inc.detectedAtStep
      const incTl = inc.timelineId
      const incEpoch = inc.timelineEpoch
      const rawIncRefs = inc.evidenceRefs
      const copiedIncRefs = Array.isArray(rawIncRefs) ? [...rawIncRefs] : null
      if (
        incId !== entry.authorizedIncident.incidentId
        || incFp !== entry.authorizedIncident.semanticFingerprint
        || incGoal !== entry.authorizedIncident.blockedGoalId
        || incQuestion !== entry.authorizedIncident.unresolvedQuestion
        || incStep !== entry.authorizedIncident.detectedAtStep
        || incTl !== entry.authorizedIncident.timelineId
        || incEpoch !== entry.authorizedIncident.timelineEpoch
        || !copiedIncRefs
        || JSON.stringify(copiedIncRefs) !== JSON.stringify(entry.authorizedIncident.evidenceRefs)
      ) {
        terminateSlotEntry(entry, 'revoked')
        return {
          ok: false,
          failureReason: 'authorized_snapshot_tampered',
          searchQuery: '',
          acceptedTerms: [],
          rejectedTerms: [],
        }
      }
    }

    // `P1-02` R10/R12/R13 (`S5771-5809`): Capture a single-read collision-checked null-prototype snapshot
    // of `callerObservedEvidenceById`, and verify `(timelineId, timelineEpoch, stepIndex)` + lossless `computeObservationIntegrityDigest`!
    if (params.callerObservedEvidenceById !== undefined) {
      const digestOwnKeys = Object.getOwnPropertyNames(entry.frozenObservationDigests)
      const callerObsSnap = captureSingleReadObservationSnapshotWithCollisionCheck(
        params.callerObservedEvidenceById,
        digestOwnKeys,
      )
      if (callerObsSnap.keyCollisionDetected || !callerObsSnap.snapshot) {
        terminateSlotEntry(entry, 'revoked')
        return {
          ok: false,
          failureReason: 'authorized_snapshot_tampered',
          searchQuery: '',
          acceptedTerms: [],
          rejectedTerms: [],
        }
      }
      for (const ref of digestOwnKeys) {
        if (!Object.hasOwn(entry.frozenObservationDigests, ref))
          continue
        const frozenDigest = entry.frozenObservationDigests[ref]
        const frozenRec = Object.hasOwn(entry.frozenObservationsById, ref) ? entry.frozenObservationsById[ref] : undefined
        const callerRec = Object.hasOwn(callerObsSnap.snapshot, ref) ? callerObsSnap.snapshot[ref] : undefined
        if (
          !callerRec
          || !frozenRec
          || callerRec.evidenceId.trim() !== ref
          || callerRec.timelineId !== frozenRec.timelineId
          || callerRec.timelineEpoch !== frozenRec.timelineEpoch
          || callerRec.stepIndex !== frozenRec.stepIndex
          || computeObservationIntegrityDigest(callerRec) !== frozenDigest
        ) {
          terminateSlotEntry(entry, 'revoked')
          return {
            ok: false,
            failureReason: 'authorized_snapshot_tampered',
            searchQuery: '',
            acceptedTerms: [],
            rejectedTerms: [],
          }
        }
      }
    }

    // `P1-03`: Derive & verify `visualCropDigest` strictly from an authoritative `trustedVisualCaptureLedger` record!
    let verifiedVisualCropDigest: string | undefined
    if (params.requestedVisualObservationId !== undefined || params.callerVisualCropDigest !== undefined) {
      const candidateObsIds = params.requestedVisualObservationId
        ? [params.requestedVisualObservationId.trim()]
        : [...entry.authorizedEvidenceIds]

      let matchedCapture: AuthoritativeVisualCaptureRecord | undefined
      for (const obsId of candidateObsIds) {
        if (!entry.authorizedEvidenceIds.has(obsId))
          continue
        const cap = getTrustedVisualCapture(obsId)
        if (!cap)
          continue
        if (params.callerVisualCropDigest !== undefined && cap.visualCropDigest !== params.callerVisualCropDigest.trim())
          continue
        matchedCapture = cap
        break
      }

      if (!matchedCapture || !entry.allowVisualEvidence) {
        terminateSlotEntry(entry, 'revoked')
        return {
          ok: false,
          failureReason: 'unverified_visual_capture_provenance',
          searchQuery: '',
          acceptedTerms: [],
          rejectedTerms: [],
        }
      }
      verifiedVisualCropDigest = matchedCapture.visualCropDigest
    }

    const builtResult = params.buildWithFrozenSnapshot({
      incident: entry.authorizedIncident,
      authorizedEvidenceIds: entry.authorizedEvidenceIds,
      observedEvidenceById: entry.frozenObservationsById,
      registeredAffordances: entry.frozenRegisteredAffordances,
      capability: entry.capability,
      verifiedVisualCropDigest,
    })

    // Authoritative commit wall-clock sampled AFTER all caller getters & `hostLeakGuard` callbacks return (`P0-01-A` R13)!
    const commitWallMs = params.preReadWallMs ?? readValidatedWallClockMs()
    const worldlineChangedPostCallback = entry.authorizedIncident.timelineId !== currentTimelineId
      || entry.authorizedIncident.timelineEpoch !== currentTimelineEpoch
    const expiredAtCommit = monotonicCampaignStep > entry.expiresAtCampaignStep
      || worldlineStep > entry.expiresAtStep
      || commitWallMs > entry.unconsumedExpiresAtWallMs

    if (
      managedSlotsByTicket.get(entry.ticketId) !== entry
      || entry.state !== 'pending_query'
      || !entry.slotHeld
      || worldlineChangedPostCallback
      || expiredAtCommit
    ) {
      if (entry.slotHeld && (worldlineChangedPostCallback || expiredAtCommit))
        terminateSlotEntry(entry, expiredAtCommit ? 'expired' : 'revoked')
      return {
        ok: false,
        failureReason: 'missing_or_consumed_authorization',
        searchQuery: '',
        acceptedTerms: [],
        rejectedTerms: [],
      }
    }

    if (!builtResult.ok || !builtResult.request) {
      terminateSlotEntry(entry, 'settled_aborted')
      return builtResult
    }

    const rawReq = builtResult.request
    if (ticketIdByRequestId.has(rawReq.requestId)) {
      terminateSlotEntry(entry, 'revoked')
      return {
        ok: false,
        failureReason: 'missing_or_consumed_authorization',
        searchQuery: '',
        acceptedTerms: [],
        rejectedTerms: [],
      }
    }

    // `P2-A` R7 (`S3722-3757`): Compute local `candidatePermitSeq`, construct, parse, and `deepFreeze`
    // BOTH `boundRequest` and `frozenPermit` BEFORE incrementing `permitSeq` or mutating ticket maps!
    const candidatePermitSeq = permitSeq + 1
    const permitId = `perm-${candidatePermitSeq}-${currentTimelineId}-e${currentTimelineEpoch}`
    const boundDigest = computeEpistemicRequestDigest({
      ...rawReq,
      capability: entry.capability,
    })
    const boundRequest: EpistemicRequest = deepFreeze({
      ...rawReq,
      permitId,
      capability: entry.capability,
      queryDigest: boundDigest,
    })

    const permitCandidate: EpistemicEscalationPermit = {
      permitId,
      requestId: boundRequest.requestId,
      incidentId: boundRequest.incidentId,
      impasseFingerprint: boundRequest.impasseFingerprint,
      timelineId: boundRequest.timelineId,
      timelineEpoch: boundRequest.timelineEpoch,
      capability: entry.capability,
      queryDigest: boundRequest.queryDigest,
      issuedAtStep: entry.issuedAtStep,
      expiresAtStep: entry.expiresAtStep,
      issuedAtCampaignStep: entry.issuedAtCampaignStep,
      expiresAtCampaignStep: entry.expiresAtCampaignStep,
      reservedCostMicros: entry.reservedCostMicros,
      allowVisualEvidence: entry.allowVisualEvidence,
    }

    const frozenPermit = deepFreeze(v.parse(EpistemicEscalationPermitSchema, permitCandidate))

    if (
      managedSlotsByTicket.get(entry.ticketId) !== entry
      || entry.state !== 'pending_query'
      || !entry.slotHeld
      || entry.authorizedIncident.timelineId !== currentTimelineId
      || entry.authorizedIncident.timelineEpoch !== currentTimelineEpoch
      || monotonicCampaignStep > entry.expiresAtCampaignStep
      || worldlineStep > entry.expiresAtStep
      || commitWallMs > entry.unconsumedExpiresAtWallMs
      || permitSeq + 1 !== candidatePermitSeq
      || ticketIdByPermitId.has(frozenPermit.permitId)
      || ticketIdByRequestId.has(boundRequest.requestId)
    ) {
      return {
        ok: false,
        failureReason: 'missing_or_consumed_authorization',
        searchQuery: '',
        acceptedTerms: [],
        rejectedTerms: [],
      }
    }

    reclaimExpiredAuthorizations(commitWallMs)
    permitSeq = candidatePermitSeq
    entry.frozenPermit = frozenPermit
    entry.frozenRequest = boundRequest
    entry.state = 'permit_issued'
    ticketIdByPermitId.set(frozenPermit.permitId, entry.ticketId)
    ticketIdByRequestId.set(boundRequest.requestId, entry.ticketId)

    return {
      ...builtResult,
      request: boundRequest,
      permit: frozenPermit,
    }
  }

  /**
   * Unified authoritative unconsumed-slot ownership resolver (`P1-06` R9 `S4245-4361`):
   * - Never splices `outerPermit.permitId` with `request.requestId` on tool payloads!
   * - For tool-payload / `consumeOutboundPermit` cleanup (`fromToolPayload: true`):
   *   1. Priority 1 (Self-Contained Request Dual-Index Proof): exact untrimmed `(requestPermitId, requestId)`
   *      both present on `request` and resolving to the SAME unconsumed ticket B (`permit_issued` or `pending_query`).
   *   2. Priority 2 (Pre-Trim Raw 14-Field Permit Proof): single-read raw `outerPermit` (`snapshotRawPermitExact`)
   *      matching `entryOuter.frozenPermit` character-for-character across ALL 14 fields (zero `.trim()` forgiveness!).
   * - Direct 2-ID programmatic abandonment (`abandonUnconsumedPermit({ permitId, requestId, reason })` with
   *   `!fromToolPayload && outerPermit === undefined && requestPermitId === undefined`) requires exact untrimmed
   *   `(permitId, requestId)` matching the same unconsumed ticket.
   * Never resolves `in_flight_outbound` slots (which strictly require `executionToken`).
   */
  const resolveVerifiedUnconsumedOwnerSlot = (params: {
    permitSnapshot: RawPermitSnapshotOutcome
    directProgrammaticPermitId?: string
    requestPermitId?: string
    requestId?: string
    fromToolPayload?: boolean
  }): ManagedEscalationSlotEntry | undefined => {
    const exactReqPermitId = typeof params.requestPermitId === 'string' && isExactUntrimmedNonEmptyId(params.requestPermitId)
      ? params.requestPermitId
      : undefined
    const exactRequestId = typeof params.requestId === 'string' && isExactUntrimmedNonEmptyId(params.requestId)
      ? params.requestId
      : undefined

    const tFromReqPerm = exactReqPermitId ? ticketIdByPermitId.get(exactReqPermitId) : undefined
    const tFromReq = exactRequestId ? ticketIdByRequestId.get(exactRequestId) : undefined

    // Priority 1: Self-contained exact untrimmed dual-index `(request.permitId, request.requestId)` on `request` itself!
    if (tFromReqPerm && tFromReq && tFromReqPerm === tFromReq) {
      const entryB = managedSlotsByTicket.get(tFromReqPerm)
      if (
        entryB
        && entryB.frozenPermit?.permitId === exactReqPermitId
        && entryB.frozenRequest?.requestId === exactRequestId
        && (entryB.state === 'permit_issued' || entryB.state === 'pending_query')
      ) {
        return entryB
      }
      return undefined
    }

    // Direct 2-ID programmatic abandonment ONLY when NOT from a tool/wrapper payload (`!fromToolPayload`)
    // and neither `outerPermit` (`permitSnapshot.kind === 'absent'`) nor `requestPermitId` was supplied!
    if (
      !params.fromToolPayload
      && params.permitSnapshot.kind === 'absent'
      && params.requestPermitId === undefined
      && typeof params.directProgrammaticPermitId === 'string'
      && isExactUntrimmedNonEmptyId(params.directProgrammaticPermitId)
      && exactRequestId !== undefined
    ) {
      const tFromDirectPerm = ticketIdByPermitId.get(params.directProgrammaticPermitId)
      if (tFromDirectPerm && tFromReq && tFromDirectPerm === tFromReq) {
        const entryDirect = managedSlotsByTicket.get(tFromDirectPerm)
        if (
          entryDirect
          && entryDirect.frozenPermit?.permitId === params.directProgrammaticPermitId
          && entryDirect.frozenRequest?.requestId === exactRequestId
          && (entryDirect.state === 'permit_issued' || entryDirect.state === 'pending_query')
        ) {
          return entryDirect
        }
      }
      return undefined
    }

    // Priority 2 (`P1-06` R10 `S4651-4653`): Tri-state `permitSnapshot` — NEVER re-read `outerPermit` after `'invalid'`!
    if (params.permitSnapshot.kind !== 'valid')
      return undefined

    const exactOuterPermit = params.permitSnapshot.permit
    const tFromOuter = ticketIdByPermitId.get(exactOuterPermit.permitId)
    if (!tFromOuter)
      return undefined

    if (
      (tFromReqPerm !== undefined && tFromReqPerm !== tFromOuter)
      || (tFromReq !== undefined && tFromReq !== tFromOuter)
    ) {
      return undefined
    }

    const entryOuter = managedSlotsByTicket.get(tFromOuter)
    if (
      !entryOuter
      || !entryOuter.frozenPermit
      || (entryOuter.state !== 'permit_issued' && entryOuter.state !== 'pending_query')
    ) {
      return undefined
    }

    if (!arePermitsByteIdentical(exactOuterPermit, entryOuter.frozenPermit))
      return undefined

    return entryOuter
  }

  const cleanupUnconsumedSlotAuthoritatively = (params: {
    permitSnapshot: RawPermitSnapshotOutcome
    directProgrammaticPermitId?: string
    requestPermitId?: string
    requestId?: string
    fromToolPayload?: boolean
    terminalState?: 'settled_aborted' | 'revoked'
  }): boolean => {
    const verifiedOwner = resolveVerifiedUnconsumedOwnerSlot(params)
    if (!verifiedOwner)
      return false
    terminateSlotEntry(verifiedOwner, params.terminalState ?? 'settled_aborted')
    return true
  }

  const permitGate: EpistemicOutboundPermitGate = {
    getTrustedStep: () => worldlineStep,
    getCampaignStep: () => monotonicCampaignStep,

    consumeOutboundPermit(params): OutboundPermitConsumptionResult {
      // `P0-01` & `P1-06` R11 (`S5194-5196, S5264-5400`):
      // 1) Synchronous re-entrancy lock across the entire permit consumption lifecycle!
      // 2) Single-read ALL caller inputs (`params.permit`, `params.request`, `params.expectedCapability`,
      //    `params.currentStep`, `params.attachingVisualEvidence`) in independent `try/catch` blocks BEFORE state checks!
      // 3) Re-verify `entry.state === 'permit_issued'`, `activeExecutionToken === undefined`, clocks, and worldline immediately before commit!
      if (inSupervisorMutation || inReadOnlyQueryDepth > 0) {
        recordBlockedReentrancyAttempt()
        return { ok: false, reason: 'permit_already_consumed_or_revoked' }
      }

      inSupervisorMutation = true
      try {
        const isParamsObj = Boolean(params && typeof params === 'object')
        let permitSnapshot: RawPermitSnapshotOutcome = { kind: 'absent' }
        if (isParamsObj) {
          let hasPermitProp = false
          let rawOuterPermit: unknown
          let outerPermitThrew = false
          try {
            hasPermitProp = 'permit' in params
            rawOuterPermit = hasPermitProp ? params.permit : undefined
          }
          catch {
            hasPermitProp = true
            outerPermitThrew = true
          }
          if (outerPermitThrew)
            permitSnapshot = { kind: 'invalid', rawPermitIdValue: undefined }
          else
            permitSnapshot = captureRawPermitSnapshotOnce(rawOuterPermit, hasPermitProp && rawOuterPermit !== undefined && rawOuterPermit !== null)
        }

        let requestCapture: ReturnType<typeof captureSingleReadRequestForPermitGate> = {
          reqPermitId: undefined,
          reqRequestId: undefined,
          reqIncidentId: undefined,
          outcome: { kind: 'non_object' },
        }
        if (isParamsObj) {
          let rawReqProp: unknown
          let outerReqThrew = false
          try {
            rawReqProp = 'request' in params ? params.request : undefined
          }
          catch {
            outerReqThrew = true
          }
          requestCapture = outerReqThrew
            ? { reqPermitId: undefined, reqRequestId: undefined, reqIncidentId: undefined, outcome: { kind: 'threw' } }
            : captureSingleReadRequestForPermitGate(rawReqProp)
        }

        let rawExpectedCapability: unknown
        let expectedCapabilityGetterThrew = false
        let rawCurrentStep: unknown
        let currentStepGetterThrew = false
        let attachingVisualCapture:
          | { readonly ok: true, readonly value: boolean }
          | { readonly ok: false } = { ok: true, value: false }
        if (isParamsObj) {
          try {
            rawExpectedCapability = params.expectedCapability
          }
          catch {
            expectedCapabilityGetterThrew = true
            rawExpectedCapability = undefined
          }
          try {
            rawCurrentStep = 'currentStep' in params ? params.currentStep : undefined
          }
          catch {
            currentStepGetterThrew = true
          }
          try {
            const hasVis = 'attachingVisualEvidence' in params
            attachingVisualCapture = {
              ok: true,
              value: hasVis ? Boolean(params.attachingVisualEvidence) : false,
            }
          }
          catch {
            attachingVisualCapture = { ok: false }
          }
        }

        // `P0-01-A` & `P2-A` R13 (`S6139-6140`): ZERO `reclaimExpiredAuthorizations()` before validation & `hostLeakGuard` finish!
        const { reqPermitId, reqRequestId } = requestCapture

        const revokeVerifiedOwnerOnRejection = (): void => {
          cleanupUnconsumedSlotAuthoritatively({
            permitSnapshot,
            requestPermitId: reqPermitId,
            requestId: reqRequestId,
            fromToolPayload: true,
            terminalState: 'revoked',
          })
        }

        if (permitSnapshot.kind === 'absent') {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'missing_permit' }
        }

        if (permitSnapshot.kind === 'invalid') {
          const trimmedRawId = typeof permitSnapshot.rawPermitIdValue === 'string'
            ? permitSnapshot.rawPermitIdValue.trim()
            : ''
          if (trimmedRawId && ticketIdByPermitId.has(trimmedRawId)) {
            revokeVerifiedOwnerOnRejection()
            return { ok: false, reason: 'permit_field_tampered' }
          }
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'unknown_permit' }
        }

        const exactPermit = permitSnapshot.permit
        const parsedPermit = v.safeParse(EpistemicEscalationPermitSchema, exactPermit)
        if (!parsedPermit.success) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_field_tampered' }
        }

        const ticketIdFromOuter = ticketIdByPermitId.get(exactPermit.permitId)
        const ticketIdFromReqPerm = (reqPermitId && isExactUntrimmedNonEmptyId(reqPermitId))
          ? ticketIdByPermitId.get(reqPermitId)
          : undefined
        const ticketIdFromReqId = (reqRequestId && isExactUntrimmedNonEmptyId(reqRequestId))
          ? ticketIdByRequestId.get(reqRequestId)
          : undefined

        if (!ticketIdFromOuter) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'unknown_permit' }
        }

        if (
          (ticketIdFromReqPerm && ticketIdFromReqPerm !== ticketIdFromOuter)
          || (ticketIdFromReqId && ticketIdFromReqId !== ticketIdFromOuter)
        ) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_request_binding_mismatch' }
        }

        const entry = managedSlotsByTicket.get(ticketIdFromOuter)
        if (!entry || !entry.frozenPermit || !entry.frozenRequest) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'unknown_permit' }
        }

        if (entry.state === 'expired')
          return { ok: false, reason: 'permit_expired' }

        if (entry.state !== 'permit_issued')
          return { ok: false, reason: 'permit_already_consumed_or_revoked' }

        if (
          monotonicCampaignStep < entry.issuedAtCampaignStep
          || monotonicCampaignStep > entry.expiresAtCampaignStep
          || worldlineStep < entry.issuedAtStep
          || worldlineStep > entry.expiresAtStep
        ) {
          terminateSlotEntry(entry, 'expired')
          return { ok: false, reason: 'permit_expired' }
        }

        if (expectedCapabilityGetterThrew) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_capability_mismatch' }
        }

        if (!arePermitsByteIdentical(exactPermit, entry.frozenPermit)) {
          if (entry.capability !== rawExpectedCapability || exactPermit.capability !== rawExpectedCapability) {
            revokeVerifiedOwnerOnRejection()
            return { ok: false, reason: 'permit_capability_mismatch' }
          }
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_field_tampered' }
        }

        if (currentStepGetterThrew) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'invalid_step_clock' }
        }

        if (rawCurrentStep !== undefined) {
          if (
            !isValidStepInteger(rawCurrentStep)
            || rawCurrentStep < entry.issuedAtStep
            || rawCurrentStep > worldlineStep
          ) {
            revokeVerifiedOwnerOnRejection()
            return { ok: false, reason: 'invalid_step_clock' }
          }
        }

        if (!attachingVisualCapture.ok) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'visual_evidence_not_permitted' }
        }

        if (requestCapture.outcome.kind === 'threw') {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_query_digest_mismatch' }
        }

        if (requestCapture.outcome.kind === 'non_object') {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_timeline_mismatch' }
        }

        const snappedReqObj = requestCapture.outcome.rawSnapshot

        if (
          entry.authorizedIncident.timelineId !== currentTimelineId
          || entry.authorizedIncident.timelineEpoch !== currentTimelineEpoch
          || snappedReqObj.timelineId !== currentTimelineId
          || snappedReqObj.timelineEpoch !== currentTimelineEpoch
        ) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_timeline_mismatch' }
        }

        if (entry.capability !== rawExpectedCapability || exactPermit.capability !== rawExpectedCapability) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_capability_mismatch' }
        }

        if (
          reqPermitId !== entry.frozenPermit.permitId
          || reqRequestId !== entry.frozenPermit.requestId
          || snappedReqObj.incidentId !== entry.frozenPermit.incidentId
          || snappedReqObj.impasseFingerprint !== entry.frozenPermit.impasseFingerprint
        ) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_request_binding_mismatch' }
        }

        if (!requestCapture.outcome.groundedTermsIsArray) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_query_digest_mismatch' }
        }

        let parsedRequestCheck: v.SafeParseResult<typeof EpistemicRequestSchema>
        try {
          parsedRequestCheck = v.safeParse(EpistemicRequestSchema, snappedReqObj)
        }
        catch {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_query_digest_mismatch' }
        }
        if (!parsedRequestCheck.success) {
          if (
            typeof requestCapture.outcome.rawCanonicalSearchQuery === 'string'
            && requestCapture.outcome.rawGroundedTermsArray.every(
              t => Boolean(t && typeof t === 'object' && typeof (t as { text?: unknown }).text === 'string'),
            )
          ) {
            revokeVerifiedOwnerOnRejection()
            return { ok: false, reason: 'unverified_search_query_override' }
          }
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_query_digest_mismatch' }
        }

        const validatedRequest = parsedRequestCheck.output
        const recomputedCanonicalQuery = computeCanonicalSearchQueryFromTerms(validatedRequest.groundedTerms)
        if (validatedRequest.canonicalSearchQuery !== recomputedCanonicalQuery) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'unverified_search_query_override' }
        }

        const recomputedDigest = computeEpistemicRequestDigest(validatedRequest)
        if (
          recomputedDigest !== entry.frozenPermit.queryDigest
          || JSON.stringify(validatedRequest) !== JSON.stringify(entry.frozenRequest)
        ) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'permit_query_digest_mismatch' }
        }

        if (attachingVisualCapture.value) {
          const hasLiveTrustedCapture = Boolean(
            entry.frozenRequest.visualCropDigest
            && entry.frozenRequest.currentObservationRefs.some((obsId) => {
              const cap = getTrustedVisualCapture(obsId)
              return Boolean(cap && cap.visualCropDigest === entry.frozenRequest!.visualCropDigest)
            }),
          )
          if (
            !entry.frozenPermit.allowVisualEvidence
            || !entry.frozenRequest.visualCropDigest
            || !/^vcrop-sha256:[0-9a-f]{64}$/.test(entry.frozenRequest.visualCropDigest)
            || !hasLiveTrustedCapture
          ) {
            revokeVerifiedOwnerOnRejection()
            return { ok: false, reason: 'visual_evidence_not_permitted' }
          }
        }

        // `P1-06-A` R13 (`S6344`): Catch any exception thrown by custom `hostLeakGuard` and route through `revokeVerifiedOwnerOnRejection()`!
        let privacyViolation: EgressPrivacyViolation | undefined
        try {
          privacyViolation = inspectEpistemicRequestEgressPrivacy(entry.frozenRequest, options.hostLeakGuard)
        }
        catch {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'egress_privacy_violation' }
        }
        if (privacyViolation) {
          revokeVerifiedOwnerOnRejection()
          return { ok: false, reason: 'egress_privacy_violation' }
        }

        // `P0-01-A` R13 (`S6351-6369`): Sample authoritative commit wall-clock AFTER `hostLeakGuard` returns,
        // re-verify current wall-clock TTL, slot identity, `slotHeld`, state, worldline, token, and step clocks,
        // and anchor `inFlightExpiresAtWallMs` to this fresh post-callback `commitWallMs`!
        const commitWallMs = readValidatedWallClockMs()
        if (
          monotonicCampaignStep < entry.issuedAtCampaignStep
          || monotonicCampaignStep > entry.expiresAtCampaignStep
          || worldlineStep < entry.issuedAtStep
          || worldlineStep > entry.expiresAtStep
          || commitWallMs > entry.unconsumedExpiresAtWallMs
        ) {
          if (entry.slotHeld)
            terminateSlotEntry(entry, 'expired')
          return { ok: false, reason: 'permit_expired' }
        }

        if (
          managedSlotsByTicket.get(ticketIdFromOuter) !== entry
          || entry.state !== 'permit_issued'
          || !entry.slotHeld
          || entry.activeExecutionToken !== undefined
          || entry.authorizedIncident.timelineId !== currentTimelineId
          || entry.authorizedIncident.timelineEpoch !== currentTimelineEpoch
        ) {
          return { ok: false, reason: 'permit_already_consumed_or_revoked' }
        }

        const executionToken = mintCryptographicExecutionToken()
        const executionAbortController = new AbortController()
        reclaimExpiredAuthorizations(commitWallMs)
        entry.activeExecutionToken = executionToken
        entry.executionAbortController = executionAbortController
        entry.inFlightExpiresAtCampaignStep = monotonicCampaignStep + entry.inFlightWatchdogSteps
        entry.inFlightExpiresAtWallMs = commitWallMs + entry.inFlightWatchdogMs
        entry.state = 'in_flight_outbound'
        ticketIdByExecutionToken.set(executionToken, entry.ticketId)

        return {
          ok: true,
          permit: entry.frozenPermit,
          canonicalRequest: entry.frozenRequest,
          effectiveStep: worldlineStep,
          effectiveCampaignStep: monotonicCampaignStep,
          executionToken,
        }
      }
      finally {
        inSupervisorMutation = false
      }
    },

    abandonUnconsumedPermit(params): boolean {
      if (inSupervisorMutation || inReadOnlyQueryDepth > 0) {
        recordBlockedReentrancyAttempt()
        return false
      }
      inSupervisorMutation = true
      try {
        const isObj = Boolean(params && typeof params === 'object')
        let hasOuterPermitKey = false
        let permitSnapshot: RawPermitSnapshotOutcome = { kind: 'absent' }
        if (isObj) {
          let rawOuterPermit: unknown
          let outerPermitThrew = false
          try {
            hasOuterPermitKey = 'permit' in params
            rawOuterPermit = hasOuterPermitKey ? params.permit : undefined
          }
          catch {
            hasOuterPermitKey = true
            outerPermitThrew = true
          }
          permitSnapshot = outerPermitThrew
            ? { kind: 'invalid', rawPermitIdValue: undefined }
            : captureRawPermitSnapshotOnce(rawOuterPermit, hasOuterPermitKey)
        }

        let hasRequestPermitKey = false
        let singleReadReqPermId: string | undefined
        let singleReadReqId: string | undefined
        let fromToolFlag = false
        if (isObj) {
          try {
            hasRequestPermitKey = 'requestPermitId' in params
            const vReqPerm = hasRequestPermitKey ? params.requestPermitId : undefined
            singleReadReqPermId = typeof vReqPerm === 'string' ? vReqPerm : undefined
          }
          catch {
            hasRequestPermitKey = true
            singleReadReqPermId = undefined
          }
          try {
            const vReqId = 'requestId' in params ? params.requestId : undefined
            singleReadReqId = typeof vReqId === 'string' ? vReqId : undefined
          }
          catch {
            singleReadReqId = undefined
          }
          try {
            fromToolFlag = params.fromToolPayload === true
          }
          catch {
            fromToolFlag = true
          }
        }

        const isFromToolPayload = fromToolFlag || hasOuterPermitKey || hasRequestPermitKey
        let singleReadDirectPermId: string | undefined
        if (isObj && !isFromToolPayload) {
          try {
            const vDirect = 'permitId' in params ? params.permitId : undefined
            singleReadDirectPermId = typeof vDirect === 'string' ? vDirect : undefined
          }
          catch {
            singleReadDirectPermId = undefined
          }
        }

        const verifiedOwner = resolveVerifiedUnconsumedOwnerSlot({
          permitSnapshot,
          directProgrammaticPermitId: singleReadDirectPermId,
          requestPermitId: singleReadReqPermId,
          requestId: singleReadReqId,
          fromToolPayload: isFromToolPayload,
        })
        if (!verifiedOwner)
          return false
        const abandonWallMs = readValidatedWallClockMs()
        reclaimExpiredAuthorizations(abandonWallMs)
        if (verifiedOwner.slotHeld)
          terminateSlotEntry(verifiedOwner, 'settled_aborted')
        return true
      }
      finally {
        inSupervisorMutation = false
      }
    },

    releaseAbortedOutboundPermit(params): boolean {
      if (inSupervisorMutation || inReadOnlyQueryDepth > 0) {
        recordBlockedReentrancyAttempt()
        return false
      }
      inSupervisorMutation = true
      try {
        // `P1-06` R11/R13 (`S5435-5440`): Single-read `permitId`, `requestId`, and `executionToken` ONCE and
        // authenticate ownership BEFORE running `reclaimExpiredAuthorizations()`!
        const isObj = Boolean(params && typeof params === 'object')
        let rawPermitId: unknown
        let rawRequestId: unknown
        let rawExecutionToken: unknown
        if (isObj) {
          try {
            rawPermitId = params.permitId
            rawRequestId = params.requestId
            rawExecutionToken = params.executionToken
          }
          catch {
            return false
          }
        }

        const exactPermitId = typeof rawPermitId === 'string' && isExactUntrimmedNonEmptyId(rawPermitId)
          ? rawPermitId
          : undefined
        const exactRequestId = typeof rawRequestId === 'string' && isExactUntrimmedNonEmptyId(rawRequestId)
          ? rawRequestId
          : undefined
        if (!exactPermitId || !exactRequestId)
          return false

        const ticketFromPermit = ticketIdByPermitId.get(exactPermitId)
        const ticketFromRequest = ticketIdByRequestId.get(exactRequestId)
        if (!ticketFromPermit || ticketFromPermit !== ticketFromRequest)
          return false

        const entry = managedSlotsByTicket.get(ticketFromPermit)
        if (
          !entry
          || entry.frozenPermit?.permitId !== exactPermitId
          || entry.frozenRequest?.requestId !== exactRequestId
        ) {
          return false
        }

        if (entry.state === 'in_flight_outbound') {
          if (typeof rawExecutionToken !== 'string' || !rawExecutionToken || rawExecutionToken !== entry.activeExecutionToken)
            return false
          reclaimExpiredAuthorizations()
          if (entry.slotHeld)
            terminateSlotEntry(entry, 'settled_aborted')
          return true
        }

        if (entry.state === 'permit_issued' || entry.state === 'pending_query') {
          reclaimExpiredAuthorizations()
          if (entry.slotHeld)
            terminateSlotEntry(entry, 'settled_aborted')
          return true
        }

        return !entry.slotHeld
      }
      finally {
        inSupervisorMutation = false
      }
    },

    isExecutionTokenActive(executionToken: string): boolean {
      if (typeof executionToken !== 'string' || !executionToken)
        return false
      inReadOnlyQueryDepth += 1
      try {
        const ticketId = ticketIdByExecutionToken.get(executionToken)
        if (!ticketId)
          return false
        const entry = managedSlotsByTicket.get(ticketId)
        if (
          !entry
          || entry.state !== 'in_flight_outbound'
          || !entry.slotHeld
          || entry.activeExecutionToken !== executionToken
        ) {
          return false
        }
        const previewWallMs = readValidatedWallClockMs()
        return isSlotActiveAtPreview(entry, worldlineStep, monotonicCampaignStep, previewWallMs)
      }
      finally {
        inReadOnlyQueryDepth -= 1
      }
    },

    getExecutionAbortSignal(executionToken: string): AbortSignal | undefined {
      if (typeof executionToken !== 'string' || !executionToken)
        return undefined
      const ticketId = ticketIdByExecutionToken.get(executionToken)
      if (!ticketId)
        return undefined
      const entry = managedSlotsByTicket.get(ticketId)
      if (
        !entry
        || entry.state !== 'in_flight_outbound'
        || !entry.slotHeld
        || entry.activeExecutionToken !== executionToken
      ) {
        return undefined
      }
      return entry.executionAbortController?.signal
    },
  }

  // `P1-07` R7 (`S4541-4557, 5000-5036`): Separate non-evidential session lifecycle retirement (`ttl_exhausted` / `probe_budget_exhausted`)
  // from evidential cross-episode Layer B permanent falsification (`observed_falsification_signal` on a verified, untainted window)!
  const retireHypothesisOnLifecycleLimit = (
    entry: InternalHypothesisRuntimeEntry,
    reason: 'ttl_exhausted' | 'probe_budget_exhausted',
  ): EpistemicHypothesis => {
    entry.verifiedProbeWindow = undefined
    const retiredHyp = deepFreeze({
      ...entry.hypothesis,
      status: 'falsified' as const,
      falsificationReason: reason,
    })
    entry.hypothesis = retiredHyp
    return retiredHyp
  }

  const recordEvidentialPermanentFalsification = (
    entry: InternalHypothesisRuntimeEntry,
    falsifiedAtStep: number,
    matchedSignals: readonly ObservableSignal[],
    evidenceRefs: readonly string[],
  ): EpistemicHypothesis => {
    entry.verifiedProbeWindow = undefined
    const falsifiedHyp = deepFreeze({
      ...entry.hypothesis,
      status: 'falsified' as const,
      falsificationReason: 'observed_falsification_signal' as const,
    })
    entry.hypothesis = falsifiedHyp

    layerBFalsifiedLedger.push(deepFreeze({
      hypothesisId: falsifiedHyp.hypothesisId,
      requestId: falsifiedHyp.requestId,
      incidentId: falsifiedHyp.incidentId,
      semanticFingerprint: falsifiedHyp.impasseFingerprint,
      originTimelineId: falsifiedHyp.timelineId,
      originTimelineEpoch: falsifiedHyp.timelineEpoch,
      claim: falsifiedHyp.claim,
      proposedProbe: falsifiedHyp.proposedProbe,
      falsifiedAtStep,
      falsificationReason: 'observed_falsification_signal',
      matchedFalsificationSignals: [...matchedSignals],
      evidenceRefs: evidenceRefs.map(r => r.trim()).filter(Boolean),
    }))

    return falsifiedHyp
  }

  const prepareQuarantinedHypothesisCandidate = (params: {
    requestId: string
    incidentId: string
    blockedGoalId: string
    semanticFingerprint: string
    createdAtStep: number
    draft: ExternalHypothesisCandidateDraft
    frozenRegisteredAffordances: readonly RegisteredObstacleAffordance[]
    defaultSourceEvidenceRefs: readonly string[]
    candidateHypSeq: number
    candidateLedgerSeq: number
    alreadyAdmittedForRequest: number
    seenBatchHypIds: ReadonlySet<string>
  }): { readonly frozenHyp: EpistemicHypothesis, readonly admittedAtSequence: number, readonly cleanRequestId: string } | undefined => {
    // Non-recursive raw AST bound check MUST run before any schema or spoiler inspection (`P2-04`)!
    if (!hasBoundedRawCandidateDraftAst(params.draft))
      return undefined

    const cleanRequestId = params.requestId.trim()
    if (params.alreadyAdmittedForRequest >= MAX_EPISTEMIC_HYPOTHESES)
      return undefined

    const cleanClaim = typeof params.draft.claim === 'string' ? params.draft.claim.replace(/\s+/g, ' ').trim() : ''
    const cleanProbe = typeof params.draft.proposedProbe === 'string' ? params.draft.proposedProbe.replace(/\s+/g, ' ').trim() : ''
    if (!cleanClaim || !cleanProbe)
      return undefined

    const parsedContract = v.safeParse(EpistemicProbeContractSchema, params.draft.probeContract)
    if (!parsedContract.success)
      return undefined

    const preconditions: SemanticPredicate[] = []
    for (const rawPred of params.draft.preconditions ?? []) {
      const parsedPred = v.safeParse(SafeSemanticPredicateSchema, rawPred)
      if (!parsedPred.success)
        return undefined
      preconditions.push(parsedPred.output)
    }

    const expectedSignals: ObservableSignal[] = []
    for (const rawSig of params.draft.expectedObservableSignal) {
      const parsedSig = v.safeParse(ObservableSignalSchema, rawSig)
      if (!parsedSig.success || !isStrongObservableSignal(parsedSig.output))
        return undefined
      expectedSignals.push(parsedSig.output)
    }

    const falsificationSignals: ObservableSignal[] = []
    for (const rawSig of params.draft.falsificationSignals) {
      const parsedSig = v.safeParse(ObservableSignalSchema, rawSig)
      if (!parsedSig.success || !isStrongObservableSignal(parsedSig.output))
        return undefined
      falsificationSignals.push(parsedSig.output)
    }

    if (expectedSignals.length === 0 || falsificationSignals.length === 0)
      return undefined

    const normalizedDraft: ExternalHypothesisCandidateDraft = {
      ...params.draft,
      claim: cleanClaim,
      proposedProbe: cleanProbe,
      probeContract: parsedContract.output,
      preconditions,
      expectedObservableSignal: expectedSignals,
      falsificationSignals,
    }

    const matchedAffordance = params.frozenRegisteredAffordances.find(aff =>
      doesDraftMatchRegisteredAffordance(normalizedDraft, aff),
    )
    if (!matchedAffordance)
      return undefined

    const treeCheck = doesCandidateTreeContainInjectionOrSpoiler(normalizedDraft)
    if (treeCheck.hasInjection || treeCheck.hasSpoiler)
      return undefined

    const expectedSerialized = new Set(expectedSignals.map(s => canonicalizeJsonValue(s)))
    if (falsificationSignals.some(f => expectedSerialized.has(canonicalizeJsonValue(f))))
      return undefined

    const affordanceMaxProbes = matchedAffordance.maximumProbes ?? 16
    const maximumProbes = Math.max(1, Math.min(affordanceMaxProbes, Math.trunc(params.draft.maximumProbes ?? matchedAffordance.maximumProbes ?? 2)))
    const expiresAtStep = computeDistanceAwareExpiresAtStep({
      createdAtStep: params.createdAtStep,
      estimatedStepsToVerificationPoint: params.draft.estimatedStepsToVerificationPoint ?? matchedAffordance.estimatedStepsToVerificationPoint,
      maximumProbes,
    })

    // `P2-A-1` R12 (`S6122-6127`): Read `params.draft.sourceEvidenceRefs` AT MOST ONCE into a local variable!
    const rawDraftSourceRefs = params.draft.sourceEvidenceRefs
    const effectiveSourceRefsInput = (Array.isArray(rawDraftSourceRefs) && rawDraftSourceRefs.length > 0)
      ? rawDraftSourceRefs
      : params.defaultSourceEvidenceRefs
    const sourceRefs = [...new Set(
      effectiveSourceRefsInput.map(r => (typeof r === 'string' ? r.trim() : '')).filter(Boolean),
    )]
    if (sourceRefs.length === 0)
      return undefined

    const nextHypId = `hyp-${params.candidateHypSeq}-${currentTimelineId}-e${currentTimelineEpoch}`
    // Bidirectional provenance collision guard (`P1-08`): never admit an external hypothesis ID that collides with a native source!
    if (
      params.seenBatchHypIds.has(nextHypId)
      || worldlineObservationSources.has(nextHypId)
      || crossTimelineVerifiedRuleSources.has(nextHypId)
    ) {
      return undefined
    }

    const candidateHyp: EpistemicHypothesis = {
      hypothesisId: nextHypId,
      requestId: cleanRequestId,
      incidentId: params.incidentId,
      impasseFingerprint: params.semanticFingerprint,
      blockedGoalId: params.blockedGoalId,
      timelineId: currentTimelineId,
      timelineEpoch: currentTimelineEpoch,
      claim: cleanClaim.slice(0, 320),
      sourceEvidenceRefs: sourceRefs,
      preconditions,
      proposedProbe: cleanProbe.slice(0, 240),
      probeContract: parsedContract.output,
      expectedObservableSignal: expectedSignals,
      falsificationSignals,
      createdAtStep: params.createdAtStep,
      expiresAtStep,
      maximumProbes,
      status: 'quarantined',
    }

    const validated = v.safeParse(EpistemicHypothesisSchema, candidateHyp)
    if (!validated.success)
      return undefined

    return {
      frozenHyp: deepFreeze(validated.output),
      admittedAtSequence: params.candidateLedgerSeq,
      cleanRequestId,
    }
  }

  const getFrozenAffordancesForRequest: InternalSandboxControlHooks['getFrozenAffordancesForRequest'] = (req) => {
    const tktFromReq = ticketIdByRequestId.get(req.requestId)
    const tktFromPerm = ticketIdByPermitId.get(req.permitId)
    if (!tktFromReq || tktFromReq !== tktFromPerm)
      return undefined
    return managedSlotsByTicket.get(tktFromReq)?.frozenRegisteredAffordances
  }

  const consumeMailboxAndAdmitQuarantinedInLock: InternalSandboxControlHooks['consumeMailboxAndAdmitQuarantinedInLock'] = (params) => {
    // `P0-01-A`, `P1-Mailbox`, & `P2-A` R12/R13 (`S6748-6975`):
    // 1) Derive BOTH `settlement` (`permitTerminated`, `slotReleased`) AND actual slot state mutations from ONE
    //    unified `executeSkippedMailboxPlan` (unauthenticated `unregistered_mailbox_request` and `execution_token_mismatch`
    //    NEVER run `reclaimExpiredAuthorizations` or terminate an expired slot behind `{ slotReleased: false }`!).
    // 2) Sample authoritative `commitWallMs` ONCE AFTER `mailboxBatchCandidateHook` finishes, rejecting admission
    //    if `commitWallMs > entry.inFlightExpiresAtWallMs`!
    const rawReq = params.request
    const rawExecToken = params.executionToken
    const rawRespTlId = params.responseTimelineId
    const rawRespEpoch = params.responseTimelineEpoch
    const rawCurrentStep = params.currentStep
    const boundedDraftSlice = Array.isArray(params.validDrafts)
      ? params.validDrafts.slice(0, MAX_EPISTEMIC_HYPOTHESES)
      : []
    const defaultRefsSnapshot = Array.isArray(params.defaultSourceEvidenceRefs)
      ? [...params.defaultSourceEvidenceRefs]
      : []

    const lookupReqId = rawReq ? rawReq.requestId : (params.fallbackRequestId ?? '')
    const lookupPermitId = rawReq ? rawReq.permitId : ''
    const tktFromReq = lookupReqId ? ticketIdByRequestId.get(lookupReqId) : undefined
    const tktFromPerm = lookupPermitId ? ticketIdByPermitId.get(lookupPermitId) : undefined
    const entry = (tktFromReq && tktFromReq === tktFromPerm) ? managedSlotsByTicket.get(tktFromReq) : undefined

    const stableFallbackRequestId = entry?.frozenRequest?.requestId
      ?? (rawReq?.requestId?.trim() || params.fallbackRequestId?.trim() || 'unverified-request')
    const stableFallbackIncidentId = entry?.authorizedIncident.incidentId
      ?? (rawReq?.incidentId?.trim() || params.fallbackIncidentId?.trim() || 'unverified-incident')

    const executeSkippedMailboxPlan = (plan: {
      readonly skippedReason: string
      readonly targetEntryState: 'expired' | 'revoked' | undefined
      readonly authenticatedOwnerEntry: boolean
    }) => {
      const plannedPostTerminated = plan.targetEntryState !== undefined
        ? true
        : Boolean(plan.authenticatedOwnerEntry && entry && !entry.slotHeld)
      const settlement: MailboxSettlementReceipt = {
        permitTerminated: plannedPostTerminated,
        slotReleased: plannedPostTerminated,
      }
      const payload = params.prepareSkippedBeforeCommit?.({
        skippedReason: plan.skippedReason,
        settlement,
        authoritativeRequestId: stableFallbackRequestId,
        authoritativeIncidentId: stableFallbackIncidentId,
        activeTimelineId: currentTimelineId,
        activeTimelineEpoch: currentTimelineEpoch,
      })
      const frozenOutcome = deepFreeze({
        ok: false as const,
        skippedReason: plan.skippedReason,
        settlement,
        ...(payload !== undefined ? { payload } : {}),
      })

      if (plan.targetEntryState !== undefined && entry && entry.slotHeld)
        terminateSlotEntry(entry, plan.targetEntryState)

      return frozenOutcome
    }

    if (
      !rawReq
      || !entry
      || !entry.frozenRequest
      || !entry.frozenPermit
      || entry.frozenRequest.requestId !== rawReq.requestId
      || entry.frozenPermit.permitId !== rawReq.permitId
      || entry.authorizedIncident.incidentId !== rawReq.incidentId
      || entry.authorizedIncident.semanticFingerprint !== rawReq.impasseFingerprint
      || JSON.stringify(rawReq) !== JSON.stringify(entry.frozenRequest)
    ) {
      return executeSkippedMailboxPlan({
        skippedReason: 'unregistered_mailbox_request',
        targetEntryState: undefined,
        authenticatedOwnerEntry: false,
      })
    }

    const authoritativeReq = entry.frozenRequest
    const authoritativeInc = entry.authorizedIncident

    const onActiveWorldline = authoritativeInc.timelineId === currentTimelineId
      && authoritativeInc.timelineEpoch === currentTimelineEpoch

    if (entry.state === 'expired') {
      return executeSkippedMailboxPlan({
        skippedReason: 'permit_expired',
        targetEntryState: undefined,
        authenticatedOwnerEntry: true,
      })
    }

    if (entry.state === 'revoked') {
      return executeSkippedMailboxPlan({
        skippedReason: 'stale_timeline_epoch',
        targetEntryState: undefined,
        authenticatedOwnerEntry: true,
      })
    }

    if (entry.state !== 'in_flight_outbound') {
      return executeSkippedMailboxPlan({
        skippedReason: 'duplicate_or_unconsumed_mailbox_delivery',
        targetEntryState: undefined,
        authenticatedOwnerEntry: true,
      })
    }

    // Authenticate `executionToken` BEFORE any state mutation or expiration reclamation (`P1-06` & `P1-Mailbox` R13)!
    if (entry.activeExecutionToken && (!rawExecToken || rawExecToken !== entry.activeExecutionToken)) {
      return executeSkippedMailboxPlan({
        skippedReason: 'execution_token_mismatch',
        targetEntryState: undefined,
        authenticatedOwnerEntry: false,
      })
    }

    if (
      !onActiveWorldline
      || rawRespTlId !== currentTimelineId
      || rawRespEpoch !== currentTimelineEpoch
      || authoritativeReq.timelineId !== currentTimelineId
      || authoritativeReq.timelineEpoch !== currentTimelineEpoch
    ) {
      return executeSkippedMailboxPlan({
        skippedReason: 'stale_timeline_epoch',
        targetEntryState: 'revoked',
        authenticatedOwnerEntry: true,
      })
    }

    if (rawCurrentStep !== undefined) {
      if (
        !isValidStepInteger(rawCurrentStep)
        || rawCurrentStep < entry.issuedAtStep
        || rawCurrentStep > worldlineStep
      ) {
        return executeSkippedMailboxPlan({
          skippedReason: 'invalid_step_clock',
          targetEntryState: 'revoked',
          authenticatedOwnerEntry: true,
        })
      }
    }

    if (monotonicCampaignStep > entry.inFlightExpiresAtCampaignStep) {
      return executeSkippedMailboxPlan({
        skippedReason: 'permit_expired',
        targetEntryState: 'expired',
        authenticatedOwnerEntry: true,
      })
    }

    const cleanRequestId = authoritativeReq.requestId.trim()
    let runningHypSeq = hypothesisSeq
    let runningLedgerSeq = ledgerSequenceCounter
    let runningAdmittedForReq = admittedCountByRequestId.get(cleanRequestId) ?? 0
    const seenBatchHypIds = new Set<string>()
    const preparedBatch: Array<{
      readonly frozenHyp: EpistemicHypothesis
      readonly admittedAtSequence: number
    }> = []

    for (let batchIdx = 0; batchIdx < boundedDraftSlice.length; batchIdx++) {
      const draft = boundedDraftSlice[batchIdx]!
      const prepared = prepareQuarantinedHypothesisCandidate({
        requestId: cleanRequestId,
        incidentId: authoritativeInc.incidentId,
        blockedGoalId: authoritativeInc.blockedGoalId,
        semanticFingerprint: authoritativeInc.semanticFingerprint,
        createdAtStep: worldlineStep,
        draft,
        frozenRegisteredAffordances: entry.frozenRegisteredAffordances,
        defaultSourceEvidenceRefs: defaultRefsSnapshot,
        candidateHypSeq: runningHypSeq + 1,
        candidateLedgerSeq: runningLedgerSeq + 1,
        alreadyAdmittedForRequest: runningAdmittedForReq,
        seenBatchHypIds,
      })
      if (prepared) {
        options.mailboxBatchCandidateHook?.(prepared.frozenHyp, batchIdx)
        runningHypSeq += 1
        runningLedgerSeq += 1
        runningAdmittedForReq += 1
        seenBatchHypIds.add(prepared.frozenHyp.hypothesisId)
        preparedBatch.push({
          frozenHyp: prepared.frozenHyp,
          admittedAtSequence: prepared.admittedAtSequence,
        })
      }
    }

    // `P0-01-A` R13 (`S6748, S6970`): Sample authoritative commit wall-clock AFTER all `mailboxBatchCandidateHook` callbacks finish!
    const commitWallMs = readValidatedWallClockMs()
    if (
      monotonicCampaignStep > entry.inFlightExpiresAtCampaignStep
      || commitWallMs > entry.inFlightExpiresAtWallMs
    ) {
      return executeSkippedMailboxPlan({
        skippedReason: 'permit_expired',
        targetEntryState: 'expired',
        authenticatedOwnerEntry: true,
      })
    }

    const admittedIds = preparedBatch.map(item => item.frozenHyp.hypothesisId)
    const settlement: MailboxSettlementReceipt = { permitTerminated: true, slotReleased: true }
    const payload = params.prepareBeforeCommit?.({
      admittedHypothesisIds: admittedIds,
      settlement,
      authoritativeRequest: authoritativeReq,
      authoritativeIncident: authoritativeInc,
      activeTimelineId: currentTimelineId,
      activeTimelineEpoch: currentTimelineEpoch,
    })
    const frozenMailboxResult = deepFreeze({
      ok: true as const,
      admittedHypothesisIds: admittedIds,
      settlement,
      ...(payload !== undefined ? { payload } : {}),
    })

    if (
      managedSlotsByTicket.get(entry.ticketId) !== entry
      || entry.state !== 'in_flight_outbound'
      || !entry.slotHeld
      || !entry.activeExecutionToken
      || rawExecToken !== entry.activeExecutionToken
      || authoritativeInc.timelineId !== currentTimelineId
      || authoritativeInc.timelineEpoch !== currentTimelineEpoch
      || monotonicCampaignStep > entry.inFlightExpiresAtCampaignStep
      || commitWallMs > entry.inFlightExpiresAtWallMs
      || hypothesisSeq + preparedBatch.length !== runningHypSeq
      || ledgerSequenceCounter + preparedBatch.length !== runningLedgerSeq
    ) {
      throw new Error('Pre-commit mailbox slot or sequence invariant violated due to mid-transaction state mutation.')
    }

    reclaimExpiredAuthorizations(commitWallMs)
    terminateSlotEntry(entry, 'settled_delivered')
    if (preparedBatch.length > 0) {
      hypothesisSeq = runningHypSeq
      ledgerSequenceCounter = runningLedgerSeq
      admittedCountByRequestId.set(cleanRequestId, runningAdmittedForReq)
      for (const item of preparedBatch) {
        knownExternalHypothesisIds.add(item.frozenHyp.hypothesisId)
        worldlineHypotheses.set(item.frozenHyp.hypothesisId, {
          hypothesis: item.frozenHyp,
          admittedAtSequence: item.admittedAtSequence,
          probesUsed: 0,
        })
      }
    }

    return frozenMailboxResult
  }

  const consumeMailboxAndAdmitQuarantined: InternalSandboxControlHooks['consumeMailboxAndAdmitQuarantined'] = params =>
    withSupervisorMutationLock('consumeMailboxAndAdmitQuarantined', () => consumeMailboxAndAdmitQuarantinedInLock(params))

  const onCheckpointRestore: EpistemicHypothesisSandbox['onCheckpointRestore'] = (
    newTimelineEpoch,
    newTimelineId,
    restoredStepIndex,
  ) =>
    withSupervisorMutationLock('onCheckpointRestore', () => {
      const nextTimelineId = (newTimelineId ?? currentTimelineId).trim() || currentTimelineId
      const nextEpoch = nextTimelineId !== currentTimelineId
        ? Math.max(1, Math.trunc(newTimelineEpoch))
        : Math.max(currentTimelineEpoch + 1, Math.trunc(newTimelineEpoch))

      currentTimelineId = nextTimelineId
      currentTimelineEpoch = nextEpoch

      if (isValidStepInteger(restoredStepIndex)) {
        worldlineStep = restoredStepIndex
        if (restoredStepIndex > monotonicCampaignStep)
          monotonicCampaignStep = restoredStepIndex
      }

      let discardedInFlightCount = 0
      let revokedPermitsCount = 0

      for (const entry of managedSlotsByTicket.values()) {
        if (
          entry.authorizedIncident.timelineId !== currentTimelineId
          || entry.authorizedIncident.timelineEpoch !== currentTimelineEpoch
        ) {
          if (entry.state === 'in_flight_outbound')
            discardedInFlightCount += 1
          if (entry.state === 'pending_query' || entry.state === 'permit_issued' || entry.state === 'in_flight_outbound')
            revokedPermitsCount += 1
          terminateSlotEntry(entry, 'revoked')
        }
      }

      let rolledBackWorldlineHypothesesCount = 0
      for (const [hypId, entry] of worldlineHypotheses.entries()) {
        if (
          entry.hypothesis.timelineId !== currentTimelineId
          || entry.hypothesis.timelineEpoch !== currentTimelineEpoch
        ) {
          worldlineHypotheses.delete(hypId)
          rolledBackWorldlineHypothesesCount += 1
        }
      }

      trustedLocalProbeLedger.length = 0
      localProbeById.clear()
      localProbeDigestById.clear()
      trustedObservationLedger.clear()
      observationDigestById.clear()
      evidenceRefOwnerObservationId.clear()
      worldlineObservationSources.clear()
      pendingTwoPhaseDispatches.clear()
      afterObsIdByPendingReceiptId.clear()
      trustedDispatchLedger.clear()
      dispatchReceiptIdByAfterObsId.clear()
      consumedDispatchReceiptIds.clear()
      taintedDispatchReceiptIds.clear()
      taintedObservationIds.clear()
      ambiguousOpenDispatchObservationIds.clear()
      trustedRecoveryLedger.clear()
      recoveryDigestById.clear()
      trustedMilestoneLedger.clear()
      milestoneDigestById.clear()
      trustedVisualCaptureLedger.clear()
      visualCaptureDigestByObsId.clear()
      consecutiveBlankCaptureSteps = 0
      lastBlankCaptureStep = undefined

      for (const proofEntry of verifiedProofs.values()) {
        if (
          proofEntry.proof.timelineId !== currentTimelineId
          || proofEntry.proof.timelineEpoch !== currentTimelineEpoch
        ) {
          proofEntry.worldlineRolledBack = true
        }
      }

      return {
        discardedInFlightCount,
        revokedPermitsCount,
        rolledBackWorldlineHypothesesCount,
        preservedLayerBFalsifiedCount: layerBFalsifiedLedger.length,
      }
    })

  const activateHypothesisForTesting: EpistemicHypothesisSandbox['activateHypothesisForTesting'] = (
    hypothesisId,
    activateOpts,
  ) =>
    withSupervisorMutationLock('activateHypothesisForTesting', () => {
      const rawObsId = activateOpts.observationId
      const entry = worldlineHypotheses.get(hypothesisId)
      if (
        !entry
        || entry.hypothesis.timelineId !== currentTimelineId
        || entry.hypothesis.timelineEpoch !== currentTimelineEpoch
      ) {
        return undefined
      }

      // `P1-R13-04`: Enforce hypothesis TTL independently on activation — reject & archive expired hypotheses!
      if (isHypothesisExpiredAtStep(entry.hypothesis, worldlineStep)) {
        if (entry.hypothesis.status === 'quarantined' || entry.hypothesis.status === 'testing' || entry.hypothesis.status === 'supported')
          retireHypothesisOnLifecycleLimit(entry, 'ttl_exhausted')
        return undefined
      }

      if (entry.hypothesis.status !== 'quarantined')
        return entry.hypothesis

      const snap = trustedObservationLedger.get(rawObsId.trim())
      if (!snap || snap.timelineId !== currentTimelineId || snap.timelineEpoch !== currentTimelineEpoch)
        return undefined

      if (isHypothesisExpiredAtStep(entry.hypothesis, snap.stepIndex)) {
        retireHypothesisOnLifecycleLimit(entry, 'ttl_exhausted')
        return undefined
      }

      const ctx = toPredicateContext(snap)
      const allSatisfied = entry.hypothesis.preconditions.every(
        pred => evaluateSemanticPredicate(pred, ctx).satisfied,
      )
      if (!allSatisfied)
        return undefined

      const updated = deepFreeze({
        ...entry.hypothesis,
        status: 'testing' as const,
      })
      entry.hypothesis = updated
      return updated
    })

  const wipeTaintedWindowAndDowngradeSupported = (entry: InternalHypothesisRuntimeEntry): void => {
    if (entry.verifiedProbeWindow) {
      markReceiptAndAssociatedAfterObsTainted(entry.verifiedProbeWindow.dispatchReceiptId)
      taintedObservationIds.add(entry.verifiedProbeWindow.afterObservationId)
    }
    entry.verifiedProbeWindow = undefined
    if (entry.hypothesis.status === 'supported') {
      entry.hypothesis = deepFreeze({
        ...entry.hypothesis,
        status: 'testing' as const,
      })
    }
  }

  const evaluateHypothesisStep: EpistemicHypothesisSandbox['evaluateHypothesisStep'] = params =>
    withSupervisorMutationLock('evaluateHypothesisStep', (): HypothesisStepEvaluationResult => {
      // `P0-01` & `P2-A` R11 (`S6024-6048`):
      // 1) Capture ALL caller fields of `params` (and `params.confounders`) ONCE up front BEFORE reading `clockMs()`,
      //    reclaiming authorizations, advancing clocks, or mutating any taint/falsification ledger!
      // 2) Pre-construct and `deepFreeze` the return object on EVERY branch (including confounded steps!) BEFORE committing!
      const rawHypothesisId = params.hypothesisId
      const rawCurrentStep = params.currentStep
      const rawTimelineId = params.timelineId
      const rawTimelineEpoch = params.timelineEpoch
      const rawDispatchReceiptId = params.dispatchReceiptId
      const rawCurrentObservationId = params.currentObservationId
      const rawBeforeEvidenceRefs = params.beforeEvidenceRefs
      const snappedBeforeRefs = rawBeforeEvidenceRefs !== undefined
        ? [...rawBeforeEvidenceRefs]
        : undefined
      const rawAfterEvidenceRefs = params.afterEvidenceRefs
      const snappedAfterRefs = rawAfterEvidenceRefs !== undefined
        ? [...rawAfterEvidenceRefs]
        : undefined
      const rawBlockedObstacleResolved = params.blockedObstacleResolved
      const rawResolvedGoalIds = params.resolvedGoalIds
      const snappedResolvedGoalIds = rawResolvedGoalIds !== undefined
        ? [...rawResolvedGoalIds]
        : undefined
      const rawResolvedFingerprints = params.resolvedImpasseFingerprints
      const snappedResolvedFingerprints = rawResolvedFingerprints !== undefined
        ? [...rawResolvedFingerprints]
        : undefined
      const rawRecoveryEventId = params.recoveryEventId
      const rawVerifiedMilestoneId = params.verifiedMilestoneId
      const rawCanonicalProgressRef = params.canonicalProgressRef
      const rawMaxLag = params.maxAttributionLagSteps
      const rawConfounders = params.confounders
      const confWipeout = Boolean(rawConfounders?.wipeoutOrRespawnAfterDefeat)
      const confTown = Boolean(rawConfounders?.returnedToTownOrHubEscape)
      const confCheckpoint = Boolean(rawConfounders?.checkpointRestored)
      const confFled = Boolean(rawConfounders?.fledOrRetreatedToUnrelatedScene)
      const confUnrelatedRoom = Boolean(rawConfounders?.enteredUnrelatedRoom)
      const confSideObj = Boolean(rawConfounders?.unrelatedSideObjectiveOnly)

      const evalWallMs = readValidatedWallClockMs()
      const entry = worldlineHypotheses.get(rawHypothesisId)
      if (!entry)
        throw new Error(`Unknown or rolled-back hypothesisId: ${rawHypothesisId}`)

      const prevStatus = entry.hypothesis.status
      if (prevStatus === 'falsified' || prevStatus === 'expired' || prevStatus === 'verified') {
        const terminalRes = deepFreeze({
          hypothesis: entry.hypothesis,
          previousStatus: prevStatus,
          nextStatus: prevStatus,
          matchedExpectedSignals: [],
          matchedFalsificationSignals: [],
          attributionAccepted: prevStatus === 'verified',
        })
        reclaimExpiredAuthorizations(evalWallMs)
        return terminalRes
      }

      let confounderReason: string | undefined
      if (confWipeout)
        confounderReason = 'wipeout_or_respawn_confounder'
      else if (confTown)
        confounderReason = 'returned_to_town_or_escape_confounder'
      else if (confCheckpoint)
        confounderReason = 'checkpoint_restore_confounder'
      else if (confFled || confUnrelatedRoom)
        confounderReason = 'unrelated_room_or_retreat_confounder'
      else if (confSideObj)
        confounderReason = 'unrelated_side_objective_confounder'

      const stepTimelineId = (rawTimelineId ?? currentTimelineId).trim() || currentTimelineId
      const hasTimelineMismatch = stepTimelineId !== currentTimelineId
        || stepTimelineId !== entry.hypothesis.timelineId
        || rawTimelineEpoch !== currentTimelineEpoch
        || rawTimelineEpoch !== entry.hypothesis.timelineEpoch

      if (confounderReason || hasTimelineMismatch) {
        const cleanConfReceiptId = rawDispatchReceiptId !== undefined ? rawDispatchReceiptId.trim() : ''
        const cleanConfObsId = rawCurrentObservationId !== undefined ? rawCurrentObservationId.trim() : ''
        const candidateConfoundedHyp = entry.hypothesis.status === 'supported'
          ? deepFreeze({ ...entry.hypothesis, status: 'testing' as const })
          : entry.hypothesis
        const confoundedRes = deepFreeze({
          hypothesis: candidateConfoundedHyp,
          previousStatus: prevStatus,
          nextStatus: candidateConfoundedHyp.status,
          matchedExpectedSignals: [],
          matchedFalsificationSignals: [],
          attributionAccepted: false,
          rejectionReason: confounderReason ?? 'checkpoint_restore_confounder',
        })

        if (!hasTimelineMismatch && isValidStepInteger(rawCurrentStep) && rawCurrentStep >= worldlineStep)
          advanceTrustedStepWithPreReadClock(rawCurrentStep, evalWallMs)
        else
          reclaimExpiredAuthorizations(evalWallMs)

        if (cleanConfReceiptId.length > 0)
          markReceiptAndAssociatedAfterObsTainted(cleanConfReceiptId)
        if (cleanConfObsId.length > 0)
          taintedObservationIds.add(cleanConfObsId)
        for (const openPendingReceiptId of pendingTwoPhaseDispatches.keys())
          taintedDispatchReceiptIds.add(openPendingReceiptId)
        entry.taintedThroughSequence = ledgerSequenceCounter
        wipeTaintedWindowAndDowngradeSupported(entry)
        return confoundedRes
      }

      if (!isValidStepInteger(rawCurrentStep) || rawCurrentStep < worldlineStep || rawCurrentStep < entry.hypothesis.createdAtStep) {
        const invalidClockRes = deepFreeze({
          hypothesis: entry.hypothesis,
          previousStatus: prevStatus,
          nextStatus: entry.hypothesis.status,
          matchedExpectedSignals: [],
          matchedFalsificationSignals: [],
          attributionAccepted: false,
          rejectionReason: 'invalid_step_clock',
        })
        reclaimExpiredAuthorizations(evalWallMs)
        return invalidClockRes
      }

      const targetWorldlineStep = rawCurrentStep
      const maxLag = Math.max(0, Math.min(16, Math.trunc(rawMaxLag ?? DEFAULT_MAX_ATTRIBUTION_LAG_STEPS)))

      const cleanCurrentObsId = rawCurrentObservationId?.trim()
      if (cleanCurrentObsId && taintedObservationIds.has(cleanCurrentObsId)) {
        const rejectedObsRes = deepFreeze({
          hypothesis: entry.hypothesis,
          previousStatus: prevStatus,
          nextStatus: entry.hypothesis.status,
          matchedExpectedSignals: [],
          matchedFalsificationSignals: [],
          attributionAccepted: false,
          rejectionReason: 'confound_tainted_observation',
        })
        advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
        return rejectedObsRes
      }

      if (rawDispatchReceiptId !== undefined) {
        const preCheckReceiptId = rawDispatchReceiptId.trim()
        const preCheckDispatch = trustedDispatchLedger.get(preCheckReceiptId)
        const preBeforeSnap = preCheckDispatch ? trustedObservationLedger.get(preCheckDispatch.beforeObservationId) : undefined
        const preAfterSnap = preCheckDispatch ? trustedObservationLedger.get(preCheckDispatch.afterObservationId) : undefined
        const receiptCrossesConfound = (
          entry.taintedThroughSequence !== undefined
          && preCheckDispatch !== undefined
          && (
            (preCheckDispatch.dispatchSequence ?? 0) <= entry.taintedThroughSequence
            || (preCheckDispatch.ledgerSequence ?? 0) <= entry.taintedThroughSequence
            || (preBeforeSnap !== undefined && (preBeforeSnap.ledgerSequence ?? 0) <= entry.taintedThroughSequence)
            || (preAfterSnap !== undefined && (preAfterSnap.ledgerSequence ?? 0) <= entry.taintedThroughSequence)
          )
        )
        const hasTaintedAssociatedObs = (preBeforeSnap !== undefined && taintedObservationIds.has(preBeforeSnap.observationId))
          || (preAfterSnap !== undefined && taintedObservationIds.has(preAfterSnap.observationId))

        if (taintedDispatchReceiptIds.has(preCheckReceiptId) || receiptCrossesConfound || hasTaintedAssociatedObs) {
          const rejectedReceiptRes = deepFreeze({
            hypothesis: entry.hypothesis,
            previousStatus: prevStatus,
            nextStatus: entry.hypothesis.status,
            matchedExpectedSignals: [],
            matchedFalsificationSignals: [],
            attributionAccepted: false,
            rejectionReason: 'confound_tainted_dispatch_receipt',
          })
          advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
          markReceiptAndAssociatedAfterObsTainted(preCheckReceiptId)
          return rejectedReceiptRes
        }
      }

      const shouldWipeLagWindow = Boolean(
        entry.verifiedProbeWindow && targetWorldlineStep - entry.verifiedProbeWindow.dispatchedAtStep > maxLag,
      )
      const applyStagedLagWindowWipe = (): void => {
        if (shouldWipeLagWindow)
          wipeTaintedWindowAndDowngradeSupported(entry)
      }

      const explicitCurrentObs = cleanCurrentObsId
        ? trustedObservationLedger.get(cleanCurrentObsId)
        : undefined
      const validAmbientObs = (
        explicitCurrentObs
        && !taintedObservationIds.has(explicitCurrentObs.observationId)
        && explicitCurrentObs.timelineId === currentTimelineId
        && explicitCurrentObs.timelineEpoch === currentTimelineEpoch
        && explicitCurrentObs.stepIndex >= entry.hypothesis.createdAtStep
        && explicitCurrentObs.stepIndex <= targetWorldlineStep
        && (entry.taintedThroughSequence === undefined || (explicitCurrentObs.ledgerSequence ?? 0) > entry.taintedThroughSequence)
      )
        ? explicitCurrentObs
        : undefined

      if (isHypothesisExpiredAtStep(entry.hypothesis, targetWorldlineStep)) {
        const candidateRetired = deepFreeze({
          ...entry.hypothesis,
          status: 'falsified' as const,
          falsificationReason: 'ttl_exhausted' as const,
        })
        const ttlRes = deepFreeze({
          hypothesis: candidateRetired,
          previousStatus: prevStatus,
          nextStatus: 'falsified' as const,
          matchedExpectedSignals: [],
          matchedFalsificationSignals: [],
          attributionAccepted: false,
          rejectionReason: 'ttl_exhausted',
        })
        advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
        applyStagedLagWindowWipe()
        retireHypothesisOnLifecycleLimit(entry, 'ttl_exhausted')
        return ttlRes
      }

      let probeRejectionReason: string | undefined
      let matchedExpectedThisStep: ObservableSignal[] = []
      let stagedConsumedReceiptId: string | undefined
      let stagedProbesUsed = entry.probesUsed
      let stagedWindow: InternalHypothesisRuntimeEntry['verifiedProbeWindow'] = shouldWipeLagWindow
        ? undefined
        : entry.verifiedProbeWindow
      let stagedPromotedToTesting = false
      let stagedTaintReceiptOnReject: string | undefined

      if (rawDispatchReceiptId !== undefined) {
        const cleanReceiptId = rawDispatchReceiptId.trim()
        const dispatch = trustedDispatchLedger.get(cleanReceiptId)
        const beforeSnap = dispatch ? trustedObservationLedger.get(dispatch.beforeObservationId) : undefined
        const afterSnap = dispatch ? trustedObservationLedger.get(dispatch.afterObservationId) : undefined

        if (
          taintedDispatchReceiptIds.has(cleanReceiptId)
          || (beforeSnap !== undefined && taintedObservationIds.has(beforeSnap.observationId))
          || (afterSnap !== undefined && taintedObservationIds.has(afterSnap.observationId))
        ) {
          stagedTaintReceiptOnReject = cleanReceiptId
          probeRejectionReason = 'confound_tainted_dispatch_receipt'
        }
        else if (!dispatch) {
          probeRejectionReason = 'unregistered_dispatch_receipt'
        }
        else if (
          entry.taintedThroughSequence !== undefined
          && (
            (dispatch.dispatchSequence ?? 0) <= entry.taintedThroughSequence
            || (dispatch.ledgerSequence ?? 0) <= entry.taintedThroughSequence
            || (beforeSnap !== undefined && (beforeSnap.ledgerSequence ?? 0) <= entry.taintedThroughSequence)
            || (afterSnap !== undefined && (afterSnap.ledgerSequence ?? 0) <= entry.taintedThroughSequence)
          )
        ) {
          stagedTaintReceiptOnReject = cleanReceiptId
          probeRejectionReason = 'confound_tainted_dispatch_receipt'
        }
        else if (consumedDispatchReceiptIds.has(cleanReceiptId)) {
          probeRejectionReason = 'dispatch_receipt_already_consumed'
        }
        else {
          const actualDispatchStep = dispatch.dispatchedAtStep ?? dispatch.stepIndex
          const actualDispatchSeq = dispatch.dispatchSequence ?? 0

          if (
            dispatch.timelineId !== entry.hypothesis.timelineId
            || dispatch.timelineEpoch !== entry.hypothesis.timelineEpoch
            || actualDispatchStep < entry.hypothesis.createdAtStep
            || actualDispatchStep > targetWorldlineStep
            || !doesDispatchedActionMatchProbeContract(entry.hypothesis.probeContract, dispatch)
          ) {
            probeRejectionReason = 'probe_action_contract_mismatch'
          }
          else if (
            !beforeSnap
            || !afterSnap
            || beforeSnap.observationId === afterSnap.observationId
            || beforeSnap.stepIndex < entry.hypothesis.createdAtStep
            || beforeSnap.stepIndex > actualDispatchStep
            || actualDispatchStep > afterSnap.stepIndex
            || afterSnap.stepIndex > targetWorldlineStep
            || (beforeSnap.ledgerSequence ?? 0) <= 0
            || actualDispatchSeq <= entry.admittedAtSequence
            || actualDispatchSeq <= (beforeSnap.ledgerSequence ?? 0)
            || (afterSnap.ledgerSequence ?? 0) <= actualDispatchSeq
          ) {
            probeRejectionReason = 'invalid_probe_temporal_clamping'
          }
          else if (
            // `P1-07` R11 (`S6218-6238`): Reject ambiguous observations as EITHER `beforeSnap` OR `afterSnap` BEFORE falsification or window admission!
            ambiguousOpenDispatchObservationIds.has(beforeSnap.observationId)
            || ambiguousOpenDispatchObservationIds.has(afterSnap.observationId)
            || afterSnap.originDispatchReceiptId !== cleanReceiptId
            || dispatchReceiptIdByAfterObsId.get(afterSnap.observationId) !== cleanReceiptId
          ) {
            probeRejectionReason = 'unconfirmed_observation_provenance'
          }
          else if (entry.probesUsed >= entry.hypothesis.maximumProbes) {
            const candidateBudgetRetired = deepFreeze({
              ...entry.hypothesis,
              status: 'falsified' as const,
              falsificationReason: 'probe_budget_exhausted' as const,
            })
            const budgetRes = deepFreeze({
              hypothesis: candidateBudgetRetired,
              previousStatus: prevStatus,
              nextStatus: 'falsified' as const,
              matchedExpectedSignals: [],
              matchedFalsificationSignals: [],
              attributionAccepted: false,
              rejectionReason: 'probe_budget_exhausted',
            })
            advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
            applyStagedLagWindowWipe()
            retireHypothesisOnLifecycleLimit(entry, 'probe_budget_exhausted')
            return budgetRes
          }
          else {
            const callerBeforeRefs = snappedBeforeRefs
              ? [...new Set(snappedBeforeRefs.map(r => r.trim()).filter(Boolean))]
              : [...beforeSnap.evidenceRefs]
            const callerAfterRefs = snappedAfterRefs
              ? [...new Set(snappedAfterRefs.map(r => r.trim()).filter(Boolean))]
              : [...afterSnap.evidenceRefs]

            const beforeRefsAuthentic = callerBeforeRefs.length > 0
              && callerBeforeRefs.every(ref => beforeSnap.evidenceRefs.includes(ref))
            const afterRefsAuthentic = callerAfterRefs.length > 0
              && callerAfterRefs.every(ref => afterSnap.evidenceRefs.includes(ref))
            const refsAreDisjoint = !callerAfterRefs.some(ref => beforeSnap.evidenceRefs.includes(ref) || callerBeforeRefs.includes(ref))

            if (!beforeRefsAuthentic || !afterRefsAuthentic || !refsAreDisjoint) {
              probeRejectionReason = 'unverified_or_overlapping_evidence_refs'
            }
            else {
              const beforeCtx = toPredicateContext(beforeSnap)
              const preconditionsVerifiedNow = entry.hypothesis.preconditions.every(
                pred => evaluateSemanticPredicate(pred, beforeCtx).satisfied,
              )

              if (!preconditionsVerifiedNow) {
                probeRejectionReason = 'preconditions_not_satisfied_on_before_observation'
              }
              else {
                const matchedFalsificationSignals = entry.hypothesis.falsificationSignals.filter(
                  sig => evaluateSignalAcrossAuthoritativeWindow(sig, beforeSnap, afterSnap, false),
                )
                if (matchedFalsificationSignals.length > 0) {
                  const candidateFalsifiedHyp = deepFreeze({
                    ...entry.hypothesis,
                    status: 'falsified' as const,
                    falsificationReason: 'observed_falsification_signal' as const,
                  })
                  const falsifiedRes = deepFreeze({
                    hypothesis: candidateFalsifiedHyp,
                    previousStatus: prevStatus,
                    nextStatus: 'falsified' as const,
                    matchedExpectedSignals: [],
                    matchedFalsificationSignals,
                    attributionAccepted: false,
                    rejectionReason: 'observed_falsification_signal',
                  })
                  advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
                  applyStagedLagWindowWipe()
                  consumedDispatchReceiptIds.add(cleanReceiptId)
                  entry.probesUsed = entry.probesUsed + 1
                  recordEvidentialPermanentFalsification(
                    entry,
                    targetWorldlineStep,
                    matchedFalsificationSignals,
                    afterSnap.evidenceRefs,
                  )
                  return falsifiedRes
                }

                stagedConsumedReceiptId = cleanReceiptId
                stagedProbesUsed = entry.probesUsed + 1
                stagedPromotedToTesting = entry.hypothesis.status === 'quarantined'

                matchedExpectedThisStep = entry.hypothesis.expectedObservableSignal.filter(
                  sig => isStrongObservableSignal(sig) && evaluateSignalAcrossAuthoritativeWindow(sig, beforeSnap, afterSnap, true),
                )

                if (matchedExpectedThisStep.length === entry.hypothesis.expectedObservableSignal.length) {
                  stagedWindow = deepFreeze({
                    dispatchReceiptId: cleanReceiptId,
                    dispatchedAtStep: actualDispatchStep,
                    dispatchSequence: actualDispatchSeq,
                    beforeObservationId: beforeSnap.observationId,
                    afterObservationId: afterSnap.observationId,
                    beforeSnapshot: beforeSnap,
                    afterSnapshot: afterSnap,
                    beforeSnapshotDigest: observationDigestById.get(beforeSnap.observationId) ?? computeAuthoritativeSnapshotDigest(beforeSnap),
                    afterSnapshotDigest: observationDigestById.get(afterSnap.observationId) ?? computeAuthoritativeSnapshotDigest(afterSnap),
                    beforeEvidenceRefs: callerBeforeRefs,
                    afterEvidenceRefs: callerAfterRefs,
                    matchedExpectedSignals: [...entry.hypothesis.expectedObservableSignal],
                  })
                }
              }
            }
          }
        }

        if (probeRejectionReason !== undefined) {
          const postWipeHyp = (shouldWipeLagWindow && entry.hypothesis.status === 'supported')
            ? deepFreeze({ ...entry.hypothesis, status: 'testing' as const })
            : entry.hypothesis
          const rejectedProbeRes = deepFreeze({
            hypothesis: postWipeHyp,
            previousStatus: prevStatus,
            nextStatus: postWipeHyp.status,
            matchedExpectedSignals: [],
            matchedFalsificationSignals: [],
            attributionAccepted: false,
            rejectionReason: probeRejectionReason,
          })
          advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
          if (stagedTaintReceiptOnReject)
            markReceiptAndAssociatedAfterObsTainted(stagedTaintReceiptOnReject)
          applyStagedLagWindowWipe()
          return rejectedProbeRes
        }
      }
      else if (validAmbientObs && stagedWindow) {
        const win = stagedWindow
        const ambientOwnerReceiptId = dispatchReceiptIdByAfterObsId.get(validAmbientObs.observationId)
        if (hasOpenPendingDispatchOnActiveWorldline()) {
          if (!rawBlockedObstacleResolved) {
            const pendingLockRes = deepFreeze({
              hypothesis: entry.hypothesis,
              previousStatus: prevStatus,
              nextStatus: entry.hypothesis.status,
              matchedExpectedSignals: [],
              matchedFalsificationSignals: [],
              attributionAccepted: false,
              rejectionReason: 'pending_dispatch_in_flight',
            })
            advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
            applyStagedLagWindowWipe()
            return pendingLockRes
          }
        }
        else if (
          ambiguousOpenDispatchObservationIds.has(win.beforeObservationId)
          || ambiguousOpenDispatchObservationIds.has(win.afterObservationId)
          || ambiguousOpenDispatchObservationIds.has(validAmbientObs.observationId)
          || validAmbientObs.originDispatchReceiptId !== win.dispatchReceiptId
          || ambientOwnerReceiptId === undefined
          || !trustedDispatchLedger.has(ambientOwnerReceiptId)
        ) {
          if (!rawBlockedObstacleResolved) {
            const unconfRes = deepFreeze({
              hypothesis: entry.hypothesis,
              previousStatus: prevStatus,
              nextStatus: entry.hypothesis.status,
              matchedExpectedSignals: [],
              matchedFalsificationSignals: [],
              attributionAccepted: false,
              rejectionReason: 'unconfirmed_observation_provenance',
            })
            advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
            applyStagedLagWindowWipe()
            return unconfRes
          }
        }
        else if (ambientOwnerReceiptId !== win.dispatchReceiptId || validAmbientObs.observationId !== win.afterObservationId) {
          if (!rawBlockedObstacleResolved) {
            const foreignRes = deepFreeze({
              hypothesis: entry.hypothesis,
              previousStatus: prevStatus,
              nextStatus: entry.hypothesis.status,
              matchedExpectedSignals: [],
              matchedFalsificationSignals: [],
              attributionAccepted: false,
              rejectionReason: 'foreign_dispatch_observation',
            })
            advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
            applyStagedLagWindowWipe()
            return foreignRes
          }
        }
        else {
          const winBeforeSeq = win.beforeSnapshot.ledgerSequence ?? 0
          const winAfterSeq = win.afterSnapshot.ledgerSequence ?? 0
          const ambientSeq = validAmbientObs.ledgerSequence ?? 0
          const windowCleanAndOrdered = !taintedDispatchReceiptIds.has(win.dispatchReceiptId)
            && !taintedObservationIds.has(win.beforeObservationId)
            && !taintedObservationIds.has(win.afterObservationId)
            && !taintedObservationIds.has(validAmbientObs.observationId)
            && !ambiguousOpenDispatchObservationIds.has(win.beforeObservationId)
            && !ambiguousOpenDispatchObservationIds.has(win.afterObservationId)
            && !ambiguousOpenDispatchObservationIds.has(validAmbientObs.observationId)
            && winBeforeSeq > 0
            && win.dispatchSequence > entry.admittedAtSequence
            && winBeforeSeq < win.dispatchSequence
            && win.dispatchSequence < winAfterSeq
            && ambientSeq >= winAfterSeq
            && validAmbientObs.stepIndex >= win.dispatchedAtStep
            && validAmbientObs.stepIndex <= win.dispatchedAtStep + maxLag
            && (
              entry.taintedThroughSequence === undefined
              || (
                winBeforeSeq > entry.taintedThroughSequence
                && win.dispatchSequence > entry.taintedThroughSequence
                && winAfterSeq > entry.taintedThroughSequence
                && ambientSeq > entry.taintedThroughSequence
              )
            )

          if (windowCleanAndOrdered) {
            const matchedFalsificationSignals = entry.hypothesis.falsificationSignals.filter(
              sig => evaluateSignalAcrossAuthoritativeWindow(sig, win.beforeSnapshot, validAmbientObs, false),
            )
            if (matchedFalsificationSignals.length > 0) {
              const candidateAmbientFalsified = deepFreeze({
                ...entry.hypothesis,
                status: 'falsified' as const,
                falsificationReason: 'observed_falsification_signal' as const,
              })
              const ambientFalsifiedRes = deepFreeze({
                hypothesis: candidateAmbientFalsified,
                previousStatus: prevStatus,
                nextStatus: 'falsified' as const,
                matchedExpectedSignals: [],
                matchedFalsificationSignals,
                attributionAccepted: false,
                rejectionReason: 'observed_falsification_signal',
              })
              advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
              applyStagedLagWindowWipe()
              recordEvidentialPermanentFalsification(
                entry,
                targetWorldlineStep,
                matchedFalsificationSignals,
                validAmbientObs.evidenceRefs,
              )
              return ambientFalsifiedRes
            }
          }
        }
      }

      const activeWindow = stagedWindow

      const tryMintNineConditionProof = (): {
        ok: true
        proof: KnowledgeVerificationProof
      } | {
        ok: false
        reason: string
      } => {
        if (
          stepTimelineId !== entry.hypothesis.timelineId
          || rawTimelineEpoch !== entry.hypothesis.timelineEpoch
          || targetWorldlineStep < entry.hypothesis.createdAtStep
          || targetWorldlineStep > entry.hypothesis.expiresAtStep
        ) {
          return { ok: false, reason: 'timeline_or_ttl_violation' }
        }

        if (stagedProbesUsed > entry.hypothesis.maximumProbes)
          return { ok: false, reason: 'probe_budget_exhausted' }

        if (probeRejectionReason)
          return { ok: false, reason: probeRejectionReason }

        if (
          !activeWindow
          || taintedDispatchReceiptIds.has(activeWindow.dispatchReceiptId)
          || taintedObservationIds.has(activeWindow.beforeObservationId)
          || taintedObservationIds.has(activeWindow.afterObservationId)
          || ambiguousOpenDispatchObservationIds.has(activeWindow.beforeObservationId)
          || ambiguousOpenDispatchObservationIds.has(activeWindow.afterObservationId)
          || activeWindow.afterSnapshot.originDispatchReceiptId !== activeWindow.dispatchReceiptId
        ) {
          return { ok: false, reason: 'missing_verified_probe_execution' }
        }

        if (hasOpenPendingDispatchOnActiveWorldline())
          return { ok: false, reason: 'pending_dispatch_in_flight' }

        if (targetWorldlineStep < activeWindow.dispatchedAtStep || targetWorldlineStep - activeWindow.dispatchedAtStep > maxLag)
          return { ok: false, reason: 'attribution_lag_exceeded' }

        const windowBeforeSnap = activeWindow.beforeSnapshot
        const windowAfterSnap = activeWindow.afterSnapshot
        if (
          (windowBeforeSnap.ledgerSequence ?? 0) <= 0
          || activeWindow.dispatchSequence <= entry.admittedAtSequence
          || activeWindow.dispatchSequence <= (windowBeforeSnap.ledgerSequence ?? 0)
          || (windowAfterSnap.ledgerSequence ?? 0) <= activeWindow.dispatchSequence
        ) {
          return { ok: false, reason: 'invalid_probe_temporal_clamping' }
        }
        if (
          entry.taintedThroughSequence !== undefined
          && (
            (windowBeforeSnap.ledgerSequence ?? 0) <= entry.taintedThroughSequence
            || activeWindow.dispatchSequence <= entry.taintedThroughSequence
            || (windowAfterSnap.ledgerSequence ?? 0) <= entry.taintedThroughSequence
          )
        ) {
          return { ok: false, reason: 'confound_tainted_dispatch_receipt' }
        }
        if (
          observationDigestById.get(windowBeforeSnap.observationId) !== activeWindow.beforeSnapshotDigest
          || observationDigestById.get(windowAfterSnap.observationId) !== activeWindow.afterSnapshotDigest
        ) {
          return { ok: false, reason: 'observation_ledger_integrity_mismatch' }
        }

        let currentAfterSnap: AuthoritativeObservationSnapshot = windowAfterSnap
        if (rawCurrentObservationId !== undefined) {
          const supplementaryOwnerReceipt = explicitCurrentObs
            ? dispatchReceiptIdByAfterObsId.get(explicitCurrentObs.observationId)
            : undefined
          if (
            !explicitCurrentObs
            || taintedObservationIds.has(explicitCurrentObs.observationId)
            || ambiguousOpenDispatchObservationIds.has(explicitCurrentObs.observationId)
            || explicitCurrentObs.originDispatchReceiptId !== activeWindow.dispatchReceiptId
            || explicitCurrentObs.observationId !== activeWindow.afterObservationId
            || supplementaryOwnerReceipt === undefined
            || supplementaryOwnerReceipt !== activeWindow.dispatchReceiptId
            || !trustedDispatchLedger.has(supplementaryOwnerReceipt)
            || explicitCurrentObs.timelineId !== currentTimelineId
            || explicitCurrentObs.timelineEpoch !== currentTimelineEpoch
            || explicitCurrentObs.stepIndex < activeWindow.dispatchedAtStep
            || explicitCurrentObs.stepIndex > activeWindow.dispatchedAtStep + maxLag
            || explicitCurrentObs.stepIndex > targetWorldlineStep
            || (explicitCurrentObs.ledgerSequence ?? 0) < (windowAfterSnap.ledgerSequence ?? 0)
          ) {
            return { ok: false, reason: 'invalid_post_probe_observation' }
          }
          currentAfterSnap = explicitCurrentObs
        }

        if (
          activeWindow.matchedExpectedSignals.length !== entry.hypothesis.expectedObservableSignal.length
          || !activeWindow.matchedExpectedSignals.every(isStrongObservableSignal)
        ) {
          return { ok: false, reason: 'weak_or_incomplete_expected_signals' }
        }

        const originalGoalId = normalizeExactMachineId(entry.hypothesis.blockedGoalId)
        const originalFp = normalizeCanonicalImpasseFingerprintToken(entry.hypothesis.impasseFingerprint)
        if (!originalGoalId || !originalFp)
          return { ok: false, reason: 'missing_original_blocked_goal' }

        if (
          !rawBlockedObstacleResolved
          || !snappedResolvedGoalIds
          || !snappedResolvedGoalIds.some(g => normalizeExactMachineId(g) === originalGoalId)
        ) {
          return { ok: false, reason: 'blocked_obstacle_not_yet_resolved' }
        }

        if (
          !snappedResolvedFingerprints
          || !snappedResolvedFingerprints.some(fp => normalizeCanonicalImpasseFingerprintToken(fp) === originalFp)
        ) {
          return { ok: false, reason: 'resolved_fingerprint_missing_or_mismatch' }
        }

        let verifiedRecoveryId: string | undefined
        let verifiedMilestoneId: string | undefined

        if (rawRecoveryEventId) {
          const rec = trustedRecoveryLedger.get(rawRecoveryEventId.trim())
          if (
            rec
            && rec.grade === 'R3'
            && rec.timelineId === currentTimelineId
            && rec.timelineEpoch === currentTimelineEpoch
            && rec.incidentId === entry.hypothesis.incidentId
            && normalizeExactMachineId(rec.blockedGoalId) === originalGoalId
            && normalizeCanonicalImpasseFingerprintToken(rec.impasseFingerprint) === originalFp
            && rec.stepIndex >= activeWindow.dispatchedAtStep
            && rec.stepIndex <= activeWindow.dispatchedAtStep + maxLag
            && rec.stepIndex <= targetWorldlineStep
            && (rec.ledgerSequence ?? 0) > activeWindow.dispatchSequence
          ) {
            verifiedRecoveryId = rec.eventId
          }
        }

        if (rawVerifiedMilestoneId) {
          const ms = trustedMilestoneLedger.get(rawVerifiedMilestoneId.trim())
          if (
            ms
            && ms.timelineId === currentTimelineId
            && ms.timelineEpoch === currentTimelineEpoch
            && normalizeExactMachineId(ms.blockedGoalId) === originalGoalId
            && normalizeCanonicalImpasseFingerprintToken(ms.impasseFingerprint) === originalFp
            && ms.stepIndex >= activeWindow.dispatchedAtStep
            && ms.stepIndex <= activeWindow.dispatchedAtStep + maxLag
            && ms.stepIndex <= targetWorldlineStep
            && (ms.ledgerSequence ?? 0) > activeWindow.dispatchSequence
            && currentAfterSnap.stepIndex >= ms.stepIndex
            && didStrongPredicateNewlyBecomeTrue(
              ms.predicate,
              toPredicateContext(windowBeforeSnap),
              toPredicateContext(currentAfterSnap),
            )
          ) {
            verifiedMilestoneId = ms.milestoneId
          }
        }

        if (!verifiedRecoveryId && !verifiedMilestoneId)
          return { ok: false, reason: 'missing_incident_bound_r3_or_strong_milestone' }

        const authenticCurrentAfterRefs = currentAfterSnap.evidenceRefs.filter(
          ref => !windowBeforeSnap.evidenceRefs.includes(ref),
        )
        const mergedAfterRefs = [...new Set([...activeWindow.afterEvidenceRefs, ...authenticCurrentAfterRefs])]
        if (activeWindow.beforeEvidenceRefs.length === 0 || mergedAfterRefs.length === 0)
          return { ok: false, reason: 'missing_before_or_after_evidence_refs' }

        const nextProofId = `proof-${proofSeq + 1}-${currentTimelineId}-e${currentTimelineEpoch}`
        const candidateProof: KnowledgeVerificationProof = {
          proofId: nextProofId,
          hypothesisId: entry.hypothesis.hypothesisId,
          requestId: entry.hypothesis.requestId,
          incidentId: entry.hypothesis.incidentId,
          impasseFingerprint: originalFp,
          blockedGoalId: originalGoalId,
          timelineId: currentTimelineId,
          timelineEpoch: currentTimelineEpoch,
          verifiedAtStep: targetWorldlineStep,
          dispatchReceiptRefs: [activeWindow.dispatchReceiptId],
          beforeEvidenceRefs: [...activeWindow.beforeEvidenceRefs],
          afterEvidenceRefs: mergedAfterRefs,
          matchedSignals: [...activeWindow.matchedExpectedSignals],
          blockedObstacleResolved: true,
          attributionAccepted: true,
          ...(rawCanonicalProgressRef ? { canonicalProgressRef: rawCanonicalProgressRef.trim() } : {}),
          ...(verifiedRecoveryId ? { recoveryEventId: verifiedRecoveryId } : {}),
          ...(verifiedMilestoneId ? { verifiedMilestoneId } : {}),
        }

        const parsedProof = v.safeParse(KnowledgeVerificationProofSchema, candidateProof)
        if (!parsedProof.success)
          return { ok: false, reason: 'proof_schema_validation_failed' }

        const frozenProof = deepFreeze(parsedProof.output)
        if (options.proofValidationHook && !options.proofValidationHook(frozenProof))
          return { ok: false, reason: 'proof_schema_validation_failed' }

        return { ok: true, proof: frozenProof }
      }

      const proofAttempt = tryMintNineConditionProof()
      if (proofAttempt.ok) {
        const verifiedHyp = deepFreeze({
          ...entry.hypothesis,
          status: 'verified' as const,
        })
        const verifiedEvalRes = deepFreeze({
          hypothesis: verifiedHyp,
          previousStatus: prevStatus,
          nextStatus: 'verified' as const,
          matchedExpectedSignals: [...proofAttempt.proof.matchedSignals],
          matchedFalsificationSignals: [],
          proof: proofAttempt.proof,
          attributionAccepted: true,
        })

        advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
        applyStagedLagWindowWipe()
        if (stagedConsumedReceiptId)
          consumedDispatchReceiptIds.add(stagedConsumedReceiptId)
        entry.probesUsed = stagedProbesUsed
        entry.verifiedProbeWindow = stagedWindow
        proofSeq += 1
        verifiedProofs.set(proofAttempt.proof.proofId, {
          proof: proofAttempt.proof,
          worldlineRolledBack: false,
        })
        entry.hypothesis = verifiedHyp
        return verifiedEvalRes
      }

      if (targetWorldlineStep >= entry.hypothesis.expiresAtStep) {
        const retiredHypCandidate = deepFreeze({
          ...entry.hypothesis,
          status: 'falsified' as const,
          falsificationReason: 'ttl_exhausted' as const,
        })
        const ttlEndRes = deepFreeze({
          hypothesis: retiredHypCandidate,
          previousStatus: prevStatus,
          nextStatus: 'falsified' as const,
          matchedExpectedSignals: matchedExpectedThisStep,
          matchedFalsificationSignals: [],
          attributionAccepted: false,
          rejectionReason: 'ttl_exhausted',
        })
        advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
        applyStagedLagWindowWipe()
        if (stagedConsumedReceiptId)
          consumedDispatchReceiptIds.add(stagedConsumedReceiptId)
        entry.probesUsed = stagedProbesUsed
        retireHypothesisOnLifecycleLimit(entry, 'ttl_exhausted')
        return ttlEndRes
      }

      if (stagedProbesUsed >= entry.hypothesis.maximumProbes && !stagedWindow) {
        const budgetEndCandidate = deepFreeze({
          ...entry.hypothesis,
          status: 'falsified' as const,
          falsificationReason: 'probe_budget_exhausted' as const,
        })
        const budgetEndRes = deepFreeze({
          hypothesis: budgetEndCandidate,
          previousStatus: prevStatus,
          nextStatus: 'falsified' as const,
          matchedExpectedSignals: matchedExpectedThisStep,
          matchedFalsificationSignals: [],
          attributionAccepted: false,
          rejectionReason: 'probe_budget_exhausted',
        })
        advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
        applyStagedLagWindowWipe()
        if (stagedConsumedReceiptId)
          consumedDispatchReceiptIds.add(stagedConsumedReceiptId)
        entry.probesUsed = stagedProbesUsed
        retireHypothesisOnLifecycleLimit(entry, 'probe_budget_exhausted')
        return budgetEndRes
      }

      if (stagedWindow) {
        const supportedHyp = deepFreeze({
          ...entry.hypothesis,
          status: 'supported' as const,
        })
        const supportedEvalRes = deepFreeze({
          hypothesis: supportedHyp,
          previousStatus: prevStatus,
          nextStatus: 'supported' as const,
          matchedExpectedSignals: [...stagedWindow.matchedExpectedSignals],
          matchedFalsificationSignals: [],
          attributionAccepted: false,
          rejectionReason: probeRejectionReason ?? proofAttempt.reason,
        })
        advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
        applyStagedLagWindowWipe()
        if (stagedConsumedReceiptId)
          consumedDispatchReceiptIds.add(stagedConsumedReceiptId)
        entry.probesUsed = stagedProbesUsed
        entry.verifiedProbeWindow = stagedWindow
        entry.hypothesis = supportedHyp
        return supportedEvalRes
      }

      let fallbackHyp = entry.hypothesis
      if (stagedPromotedToTesting || (shouldWipeLagWindow && entry.hypothesis.status === 'supported')) {
        fallbackHyp = deepFreeze({
          ...entry.hypothesis,
          status: 'testing' as const,
        })
      }
      const fallbackEvalRes = deepFreeze({
        hypothesis: fallbackHyp,
        previousStatus: prevStatus,
        nextStatus: fallbackHyp.status,
        matchedExpectedSignals: matchedExpectedThisStep,
        matchedFalsificationSignals: [],
        attributionAccepted: false,
        rejectionReason: probeRejectionReason ?? proofAttempt.reason,
      })

      advanceTrustedStepWithPreReadClock(targetWorldlineStep, evalWallMs)
      applyStagedLagWindowWipe()
      if (stagedConsumedReceiptId)
        consumedDispatchReceiptIds.add(stagedConsumedReceiptId)
      entry.probesUsed = stagedProbesUsed
      entry.verifiedProbeWindow = undefined
      entry.hypothesis = fallbackHyp
      return fallbackEvalRes
    })

  /**
   * Authoritative `KnowledgeProvenance` promotion guard (`P1-08`):
   * Validates schema and verifies EVERY ancestor against the authoritative source registry.
   * Any unrecognized / unregistered ancestor ID fails closed (`false`) instead of relying on
   * brittle string-prefix heuristics.
   */
  const canPromoteToPersistentMemory: EpistemicHypothesisSandbox['canPromoteToPersistentMemory'] = (
    rawProvenance,
    rawOptions,
  ) => {
    // `P1-08` R12/R13 (`S8027-8127`): Unified re-entrancy accounting across ALL direct & lock entrypoints,
    // baseline recorded IMMEDIATELY upon acquiring lock (before reading caller proofs/options), strict `=== true`
    // callback check, and post-callback re-verification of all proofs, rollback flags, and worldline version!
    if (inSupervisorMutation || inReadOnlyQueryDepth > 0) {
      recordBlockedReentrancyAttempt()
      return false
    }

    return withSupervisorMutationLock('canPromoteToPersistentMemory', () => {
      const fixedTimelineId = currentTimelineId
      const fixedTimelineEpoch = currentTimelineEpoch
      const blockedReentrancyBaseline = blockedReentrancyAttemptsCount

      try {
        const plainProvRes = materializeBoundedPlainData(rawProvenance, {
          maxDepth: 6,
          maxArrayLength: 64,
          maxObjectKeys: 16,
          maxTotalNodes: 512,
        })
        if (!plainProvRes.ok)
          return false

        const parsedProv = v.safeParse(KnowledgeProvenanceSchema, plainProvRes.value)
        if (!parsedProv.success)
          return false

        const provenance = parsedProv.output
        let persistVerifiedFlag: boolean | undefined
        let crossTimelineVerifier: ((proof: KnowledgeVerificationProof) => boolean) | undefined
        if (rawOptions && typeof rawOptions === 'object') {
          const explicitPersist = 'persistVerifiedKnowledge' in rawOptions
            ? rawOptions.persistVerifiedKnowledge
            : undefined
          if (explicitPersist !== undefined) {
            persistVerifiedFlag = explicitPersist
          }
          else if ('policy' in rawOptions) {
            const optPolicy = (rawOptions as PersistentMemoryPromotionCheckOptions).policy
            persistVerifiedFlag = optPolicy?.persistVerifiedKnowledge
          }
          if ('crossTimelineApplicabilityVerified' in rawOptions) {
            const candidateFn = rawOptions.crossTimelineApplicabilityVerified
            crossTimelineVerifier = typeof candidateFn === 'function' ? candidateFn : undefined
          }
        }

        if (
          persistVerifiedFlag === false
          || blockedReentrancyAttemptsCount !== blockedReentrancyBaseline
        ) {
          return false
        }

        if (provenance.origin === 'external_hypothesis' || provenance.hasConflictingAncestors === true)
          return false

        // Phase 1: Resolve every listed `verificationProofId` and invoke `crossTimelineVerifier` where required.
        const validResolvedProofs: KnowledgeVerificationProof[] = []
        const crossVerifiedProofIds = new Set<string>()
        for (const proofId of provenance.verificationProofIds) {
          const stored = verifiedProofs.get(proofId)
          if (!stored)
            return false
          const { proof, worldlineRolledBack } = stored
          if (
            proof.attributionAccepted !== true
            || proof.blockedObstacleResolved !== true
            || !proof.blockedGoalId
            || !proof.impasseFingerprint
            || (!proof.verifiedMilestoneId && !proof.recoveryEventId)
          ) {
            return false
          }

          const sameActiveTimeline = proof.timelineId === fixedTimelineId && proof.timelineEpoch === fixedTimelineEpoch
          if (worldlineRolledBack || !sameActiveTimeline) {
            if (!crossTimelineVerifier || crossTimelineVerifier(proof) !== true)
              return false
            crossVerifiedProofIds.add(proofId)
          }

          validResolvedProofs.push(proof)
        }

        // Phase 2 (`P1-08` R12): Post-callback consistency re-verification!
        // Fail closed if ANY callback attempted a synchronous worldline restore/mutation (even if caught by callback!)
        // or if any resolved proof's rollback/timeline applicability drifted!
        if (
          blockedReentrancyAttemptsCount !== blockedReentrancyBaseline
          || currentTimelineId !== fixedTimelineId
          || currentTimelineEpoch !== fixedTimelineEpoch
        ) {
          return false
        }

        for (let idx = 0; idx < provenance.verificationProofIds.length; idx++) {
          const proofId = provenance.verificationProofIds[idx]!
          const postStored = verifiedProofs.get(proofId)
          if (!postStored || postStored.proof !== validResolvedProofs[idx])
            return false
          const stillSameActiveTimeline = postStored.proof.timelineId === currentTimelineId
            && postStored.proof.timelineEpoch === currentTimelineEpoch
          if ((postStored.worldlineRolledBack || !stillSameActiveTimeline) && !crossVerifiedProofIds.has(proofId))
            return false
        }

        // Collect unified ancestor records; reject conflicting duplicate kind declarations and require strict kind equality (`P1-08`)
        const allAncestorIds = new Set<string>(provenance.derivedFrom)
        const declaredKindById = new Map<string, KnowledgeAncestorSourceKind>()
        for (const anc of provenance.ancestors ?? []) {
          const prevDeclared = declaredKindById.get(anc.id)
          if (prevDeclared && prevDeclared !== anc.kind)
            return false
          declaredKindById.set(anc.id, anc.kind)
          allAncestorIds.add(anc.id)
        }

        let externalAncestorCount = 0
        let nativeObservationAncestorCount = 0

        for (const ancestorId of allAncestorIds) {
          const declaredKind = declaredKindById.get(ancestorId)
          const inExternal = knownExternalHypothesisIds.has(ancestorId)
          const inWorldlineObs = worldlineObservationSources.has(ancestorId)
          const inCrossTimelineRules = crossTimelineVerifiedRuleSources.has(ancestorId)
          const registryMembershipCount = Number(inExternal) + Number(inWorldlineObs) + Number(inCrossTimelineRules)
          if (registryMembershipCount !== 1)
            return false

          let authoritativeKind: KnowledgeAncestorSourceKind | undefined
          if (inExternal)
            authoritativeKind = 'external_hypothesis'
          else if (inWorldlineObs)
            authoritativeKind = 'native_observation'
          else if (inCrossTimelineRules)
            authoritativeKind = crossTimelineVerifiedRuleSources.get(ancestorId)

          if (!authoritativeKind)
            return false

          if (declaredKind !== undefined && declaredKind !== authoritativeKind)
            return false

          if (authoritativeKind === 'external_hypothesis') {
            externalAncestorCount += 1
            const hasMatchingProof = validResolvedProofs.some(p => p.hypothesisId === ancestorId)
            if (!hasMatchingProof)
              return false
          }
          else if (authoritativeKind === 'native_observation') {
            nativeObservationAncestorCount += 1
          }
        }

        if (provenance.origin === 'verified_external_learning')
          return externalAncestorCount > 0 && validResolvedProofs.length > 0

        if (provenance.origin === 'game_observation')
          return allAncestorIds.size > 0 && nativeObservationAncestorCount === allAncestorIds.size && externalAncestorCount === 0

        if (provenance.origin === 'local_inference')
          return allAncestorIds.size > 0

        return false
      }
      catch {
        return false
      }
    })
  }

  const sandbox: EpistemicHypothesisSandbox = {
    getTimelineId: () => currentTimelineId,
    getTimelineEpoch: () => currentTimelineEpoch,
    getTrustedStep: () => worldlineStep,
    getWorldlineStep: () => worldlineStep,
    getCampaignStep: () => monotonicCampaignStep,
    advanceTrustedStep,
    onCheckpointRestore,
    recordTrustedLocalProbeAttempt,
    listTrustedLocalProbeAttempts: () => [...trustedLocalProbeLedger],
    recordTrustedObservation,
    beginTrustedProbeDispatch,
    abortTrustedProbeDispatch,
    recordTrustedProbeDispatch,
    recordTrustedProbeOutcomeAndDispatch,
    recordTrustedRecoveryEvent,
    listTrustedRecoveryEvents: () => [...trustedRecoveryLedger.values()],
    recordTrustedMilestone,
    recordTrustedVisualCapture,
    getTrustedVisualCapture,
    registerTrustedNativeSource,
    getIncident: id => incidents.get(id),
    getActiveConcurrencyCount,
    hasInFlightForFingerprint: fp => getInFlightFingerprints().has(fp),
    getInFlightFingerprints,
    getCampaignRequestsUsed: () => monotonicCampaignRequestsUsed,
    getCampaignCostMicros: () => monotonicCampaignCostMicros,
    getCampaignCostUsed: () => fromCostMicrosToUnits(monotonicCampaignCostMicros),
    getConsecutiveBlankCaptureSteps: () => consecutiveBlankCaptureSteps,
    getBlankCaptureCircuitThreshold: () => defaultBlankCaptureCircuitThreshold,
    isBlankCaptureCircuitOpen: (thresholdOverride?: number) => {
      const threshold = thresholdOverride ?? defaultBlankCaptureCircuitThreshold
      return Number.isSafeInteger(threshold) && threshold > 0 && consecutiveBlankCaptureSteps >= threshold
    },
    getPriorEscalations: () => [...priorEscalations],
    getHypothesisFingerprintMap: () => {
      const out: Record<string, string> = {}
      for (const [hypId, entry] of worldlineHypotheses.entries())
        out[hypId] = entry.hypothesis.impasseFingerprint
      return out
    },
    activateHypothesisForTesting,
    evaluateHypothesisStep,
    getHypothesis: id => worldlineHypotheses.get(id)?.hypothesis,
    listWorldlineHypotheses: () => [...worldlineHypotheses.values()].map(e => e.hypothesis),
    listLayerBFalsifiedHypotheses: () => [...layerBFalsifiedLedger],
    getVerificationProof: id => verifiedProofs.get(id)?.proof,
    isProofWorldlineRolledBack: id => Boolean(verifiedProofs.get(id)?.worldlineRolledBack),
    listVerificationProofs: () => [...verifiedProofs.values()].map(e => e.proof),
    canPromoteToPersistentMemory,
  }

  const hooks: InternalSandboxControlHooks = {
    sandbox,
    permitGate,
    withSupervisorMutationLock,
    readValidatedWallClockMs,
    commitStepAdvanceWithPreReadClock: advanceTrustedStepWithPreReadClock,
    previewActiveEscalationState,
    prepareAuthorizedEscalationTicket,
    commitPreparedEscalationTicket,
    reserveAuthorizedEscalationTicket: params =>
      withSupervisorMutationLock('reserveAuthorizedEscalationTicket', () => reserveAuthorizedEscalationTicket(params)),
    prepareAndCommitAtomicPermitIssuance,
    bindQueryToAuthorizationTicket,
    cancelAuthorizationTicket,
    getFrozenAffordancesForRequest,
    consumeMailboxAndAdmitQuarantined,
    consumeMailboxAndAdmitQuarantinedInLock,
  }

  // Register EVERY sandbox instance in `SANDBOX_INTERNAL_CONTROLS` (`P1-06`)
  SANDBOX_INTERNAL_CONTROLS.set(sandbox, hooks)
  return hooks
}

export function createEpistemicHypothesisSandbox(options: {
  initialTimelineId?: string
  initialTimelineEpoch?: number
  initialStep?: number
  initialCampaignRequestsUsed?: number
  initialCampaignCostMicros?: number
  clockMs?: () => number
  defaultInFlightWatchdogSteps?: number
  defaultInFlightWatchdogMs?: number
  blankCaptureCircuitThreshold?: number
} = {}): EpistemicHypothesisSandbox {
  return createInternalEpistemicSandbox(options).sandbox
}

export function deriveKnowledgeProvenance(params: {
  parents: readonly KnowledgeProvenance[]
  requestedOrigin: KnowledgeProvenanceOrigin
  sourceAncestors?: readonly KnowledgeProvenanceAncestor[]
  sourceIds?: readonly string[]
}): KnowledgeProvenance {
  const derivedFrom = new Set<string>(params.sourceIds ?? [])
  const ancestorKindsById = new Map<string, Set<KnowledgeAncestorSourceKind>>()
  const orderedAncestors: KnowledgeProvenanceAncestor[] = []
  const seenPairs = new Set<string>()
  const proofIds = new Set<string>()
  let hasUnverifiedExternalTaint = false
  let hasConflictingAncestors = false

  const recordAncestorPair = (id: string, kind: KnowledgeAncestorSourceKind): void => {
    derivedFrom.add(id)
    let kinds = ancestorKindsById.get(id)
    if (!kinds) {
      kinds = new Set<KnowledgeAncestorSourceKind>()
      ancestorKindsById.set(id, kinds)
    }
    kinds.add(kind)
    if (kinds.size > 1)
      hasConflictingAncestors = true

    const pairKey = `${id}§${kind}`
    if (!seenPairs.has(pairKey)) {
      seenPairs.add(pairKey)
      orderedAncestors.push({ id, kind })
    }
  }

  for (const anc of params.sourceAncestors ?? [])
    recordAncestorPair(anc.id, anc.kind)

  for (const parent of params.parents) {
    if (parent.hasConflictingAncestors === true)
      hasConflictingAncestors = true

    for (const d of parent.derivedFrom)
      derivedFrom.add(d)
    for (const anc of parent.ancestors ?? [])
      recordAncestorPair(anc.id, anc.kind)
    for (const p of parent.verificationProofIds)
      proofIds.add(p)

    const parentHasDeclaredExternal = (parent.ancestors ?? []).some(a => a.kind === 'external_hypothesis')
      || parent.derivedFrom.some(id => id.startsWith('hyp-') || id.startsWith('quar-') || id.startsWith('ext-'))

    if (parent.origin === 'external_hypothesis')
      hasUnverifiedExternalTaint = true
    else if (parent.origin === 'verified_external_learning' && (parent.verificationProofIds.length === 0 || parent.derivedFrom.length === 0))
      hasUnverifiedExternalTaint = true
    else if (parentHasDeclaredExternal && parent.verificationProofIds.length === 0)
      hasUnverifiedExternalTaint = true
  }

  const taintedOrConflicted = hasUnverifiedExternalTaint || hasConflictingAncestors
  const effectiveOrigin: KnowledgeProvenanceOrigin = taintedOrConflicted
    ? 'external_hypothesis'
    : params.requestedOrigin

  return deepFreeze({
    origin: effectiveOrigin,
    derivedFrom: [...derivedFrom],
    ...(orderedAncestors.length > 0 ? { ancestors: orderedAncestors } : {}),
    ...(hasConflictingAncestors ? { hasConflictingAncestors: true } : {}),
    verificationProofIds: taintedOrConflicted ? [] : [...proofIds],
  })
}

export interface ExternalEvidenceQuarantine {
  ingestExternalEvidence: (params: IngestExternalEvidenceParams) => OpaqueEpistemicToolReceipt
  ingestExternalEvidenceWithSettlement: (params: IngestExternalEvidenceParams) => {
    readonly receipt: OpaqueEpistemicToolReceipt
    readonly settlement: MailboxSettlementReceipt
  }
}

export interface ExternalEvidenceQuarantineAuditor {
  inspectQuarantineAuditRecord: (quarantineEntryId: string) => QuarantinedExternalAuditRecord | undefined
  listQuarantineAuditRecords: () => readonly QuarantinedExternalAuditRecord[]
}

function doesCandidateBindToCurrentObstacle(
  draft: ExternalHypothesisCandidateDraft,
  request: EpistemicRequest,
): boolean {
  const anchors = extractGroundedObstacleAnchorKeywords(request)
  if (anchors.length === 0)
    return false

  const combined = [
    draft.claim,
    draft.proposedProbe,
    draft.probeContract.targetNameIncludes ?? '',
    draft.probeContract.targetRef ?? '',
    draft.probeContract.key ?? '',
  ].join(' ').toLowerCase()

  return anchors.some(anchor => combined.includes(anchor))
}

export function createExternalEvidenceQuarantineWithAuditor(
  sandbox: EpistemicHypothesisSandbox,
): {
  readonly quarantine: ExternalEvidenceQuarantine
  readonly auditor: ExternalEvidenceQuarantineAuditor
} {
  const internalControls = SANDBOX_INTERNAL_CONTROLS.get(sandbox)
  if (!internalControls)
    throw new Error('ExternalEvidenceQuarantine requires an authentic EpistemicHypothesisSandbox with mandatory mailbox controls.')

  let quarantineSeq = 0
  const quarantineRecords = new Map<string, QuarantinedExternalAuditRecord>()

  const ingestExternalEvidenceWithSettlement: ExternalEvidenceQuarantine['ingestExternalEvidenceWithSettlement'] = (
    params: IngestExternalEvidenceParams,
  ) =>
    internalControls.withSupervisorMutationLock('ingestExternalEvidenceWithSettlement', () => {
      // `P0-01-A`, `P1-Mailbox`, `P2-A`, & `P2-A-1` R12 (`S7767-7998`):
      // 1) Materialize & validate `params.request` ONCE up front into a 100% plain getter-free `EpistemicRequest` snapshot!
      // 2) Materialize every `candidateDraft` (including `sourceEvidenceRefs`) ONCE into plain arrays (ZERO getter descriptor preservation!).
      // 3) Construct `QuarantinedExternalAuditRecord` and `OpaqueEpistemicToolReceipt` strictly from `authoritativeRequest`
      //    and `authoritativeIncident` (or single-read pre-captured fallback IDs on rejection) — ZERO re-reads of caller `requestId`/`incidentId`!
      const rawRequestInput = params.request
      const rawExecutionToken = params.executionToken
      const rawResponseTl = params.responseTimelineId
      const rawResponseEpoch = params.responseTimelineEpoch
      const rawCurrentStep = params.currentStep
      // `P1-Mailbox` R13 (`S8404-8405`): Single-read `params.rawDocuments` & `params.candidateDrafts` ONCE,
      // verifying `Array.isArray` and bounded `.length` BEFORE copying elements!
      const singleReadDocsProp = params.rawDocuments
      const rawDocsInput: ExternalRawDocumentInput[] = []
      if (singleReadDocsProp !== undefined) {
        if (!Array.isArray(singleReadDocsProp))
          throw new TypeError('ExternalEvidenceQuarantine rawDocuments must be an array when provided.')
        const docsLen = singleReadDocsProp.length
        if (docsLen > 16)
          throw new RangeError('ExternalEvidenceQuarantine rawDocuments exceeds maximum bounded length (16).')
        for (let i = 0; i < docsLen; i++) {
          const item = singleReadDocsProp[i]
          if (!item || typeof item !== 'object')
            throw new TypeError('ExternalEvidenceQuarantine rawDocuments entries must be objects.')
          const sourceId = item.sourceId
          const title = item.title
          const snippet = item.snippet
          const bodyText = item.bodyText
          if (
            typeof sourceId !== 'string'
            || (title !== undefined && typeof title !== 'string')
            || (snippet !== undefined && typeof snippet !== 'string')
            || (bodyText !== undefined && typeof bodyText !== 'string')
          ) {
            throw new TypeError('ExternalEvidenceQuarantine rawDocuments fields must be strings when provided.')
          }
          rawDocsInput.push({
            sourceId,
            ...(title !== undefined ? { title } : {}),
            ...(snippet !== undefined ? { snippet } : {}),
            ...(bodyText !== undefined ? { bodyText } : {}),
          })
        }
      }

      const singleReadDraftsProp = params.candidateDrafts
      const rawDraftsInput: unknown[] = []
      if (singleReadDraftsProp !== undefined) {
        if (!Array.isArray(singleReadDraftsProp))
          throw new TypeError('ExternalEvidenceQuarantine candidateDrafts must be an array when provided.')
        const draftsLen = singleReadDraftsProp.length
        if (draftsLen > 32)
          throw new RangeError('ExternalEvidenceQuarantine candidateDrafts exceeds maximum bounded length (32).')
        for (let i = 0; i < draftsLen; i++)
          rawDraftsInput.push(singleReadDraftsProp[i])
      }
      const rawMaxHypotheses = params.maxHypotheses

      const activeTimelineId = sandbox.getTimelineId()
      const activeEpoch = sandbox.getTimelineEpoch()

      const reqCapture = captureSingleReadRequestForPermitGate(rawRequestInput)
      const fallbackReqId = reqCapture.reqRequestId?.trim() || 'unverified-request'
      const fallbackIncId = reqCapture.reqIncidentId?.trim() || 'unverified-incident'

      let materializedRequest: EpistemicRequest | undefined
      if (reqCapture.outcome.kind === 'captured' && reqCapture.outcome.groundedTermsIsArray) {
        const parsedReq = v.safeParse(EpistemicRequestSchema, reqCapture.outcome.rawSnapshot)
        if (parsedReq.success)
          materializedRequest = deepFreeze(parsedReq.output)
      }

      const responseTimelineId = (rawResponseTl ?? materializedRequest?.timelineId ?? activeTimelineId).trim()
      const responseEpoch = rawResponseEpoch ?? materializedRequest?.timelineEpoch ?? activeEpoch

      let totalStrippedInjections = 0
      let totalTruncatedSpoilers = 0
      const sanitizedDocChunks: string[] = []
      const docEvidenceRefs: string[] = []

      if (materializedRequest) {
        for (const doc of rawDocsInput) {
          const dSource = doc.sourceId
          const dTitle = doc.title
          const dSnippet = doc.snippet
          const dBody = doc.bodyText
          const combinedDoc = [dTitle ?? '', dSnippet ?? '', dBody ?? '']
            .map(s => s.trim())
            .filter(Boolean)
            .join('\n\n')
          if (!combinedDoc)
            continue

          const cleanDoc = sanitizeExternalTextForQuarantine(combinedDoc, materializedRequest)
          totalStrippedInjections += cleanDoc.strippedInjectionCount
          totalTruncatedSpoilers += cleanDoc.truncatedSpoilerSegments
          if (cleanDoc.sanitizedText) {
            sanitizedDocChunks.push(cleanDoc.sanitizedText)
            docEvidenceRefs.push(`quar-src:${dSource.trim().slice(0, 80)}`)
          }
        }
      }

      const maxHypotheses = Math.max(
        1,
        Math.min(MAX_EPISTEMIC_HYPOTHESES, Math.trunc(rawMaxHypotheses ?? MAX_EPISTEMIC_HYPOTHESES)),
      )
      const authoritativeAffordances = materializedRequest
        ? (internalControls.getFrozenAffordancesForRequest(materializedRequest) ?? [])
        : []
      const validatedDrafts: ExternalHypothesisCandidateDraft[] = []
      let rejectedDraftCount = 0

      if (materializedRequest) {
        for (const draft of rawDraftsInput) {
          if (validatedDrafts.length >= maxHypotheses) {
            rejectedDraftCount += 1
            continue
          }

          const draftMat = materializeBoundedRawCandidateDraftAst(draft)
          if (!draftMat.ok) {
            if (draftMat.didThrow)
              throw (draftMat.thrownValue !== undefined ? draftMat.thrownValue : new Error('Candidate draft property getter threw undefined.'))
            rejectedDraftCount += 1
            continue
          }

          if (draftMat.value.hasInvalidSourceEvidenceRefs) {
            rejectedDraftCount += 1
            continue
          }

          const dClaim = draftMat.value.claim
          const dProbe = draftMat.value.proposedProbe
          const dContract = draftMat.value.probeContract
          const dPre = draftMat.value.preconditions
          const dExp = draftMat.value.expectedObservableSignal
          const dFal = draftMat.value.falsificationSignals
          const dEstSteps = draftMat.value.estimatedStepsToVerificationPoint
          const dMaxProbes = draftMat.value.maximumProbes
          const dSourceRefs = draftMat.value.sourceEvidenceRefs

          if (typeof dClaim !== 'string' || typeof dProbe !== 'string') {
            rejectedDraftCount += 1
            continue
          }

          let plainSourceRefs: string[] | undefined
          if (dSourceRefs !== undefined) {
            if (!dSourceRefs.every(item => typeof item === 'string')) {
              rejectedDraftCount += 1
              continue
            }
            plainSourceRefs = dSourceRefs.map(item => (item as string).trim()).filter(Boolean)
          }

          const parsedContract = v.safeParse(EpistemicProbeContractSchema, dContract)
          const parsedPreconditions: SemanticPredicate[] = []
          let preconditionsValid = true
          for (const rawPred of dPre) {
            const pp = v.safeParse(SafeSemanticPredicateSchema, rawPred)
            if (!pp.success) {
              preconditionsValid = false
              break
            }
            parsedPreconditions.push(pp.output)
          }

          const parsedExpected: ObservableSignal[] = []
          let expectedValid = dExp.length > 0
          if (expectedValid) {
            for (const sig of dExp) {
              const p = v.safeParse(ObservableSignalSchema, sig)
              if (!p.success || !isStrongObservableSignal(p.output)) {
                expectedValid = false
                break
              }
              parsedExpected.push(p.output)
            }
          }

          const parsedFalsify: ObservableSignal[] = []
          let falsifyValid = dFal.length > 0
          if (falsifyValid) {
            for (const sig of dFal) {
              const p = v.safeParse(ObservableSignalSchema, sig)
              if (!p.success || !isStrongObservableSignal(p.output)) {
                falsifyValid = false
                break
              }
              parsedFalsify.push(p.output)
            }
          }

          if (!parsedContract.success || !preconditionsValid || !expectedValid || !falsifyValid) {
            rejectedDraftCount += 1
            continue
          }

          const normalizedDraft: ExternalHypothesisCandidateDraft = {
            claim: dClaim,
            proposedProbe: dProbe,
            probeContract: parsedContract.output,
            preconditions: parsedPreconditions,
            expectedObservableSignal: parsedExpected,
            falsificationSignals: parsedFalsify,
            ...(typeof dEstSteps === 'number' ? { estimatedStepsToVerificationPoint: dEstSteps } : {}),
            ...(typeof dMaxProbes === 'number' ? { maximumProbes: dMaxProbes } : {}),
            ...(plainSourceRefs !== undefined ? { sourceEvidenceRefs: plainSourceRefs } : {}),
          }

          const treeScan = doesCandidateTreeContainInjectionOrSpoiler({
            claim: normalizedDraft.claim,
            proposedProbe: normalizedDraft.proposedProbe,
            probeContract: normalizedDraft.probeContract,
            preconditions: normalizedDraft.preconditions,
            expectedObservableSignal: normalizedDraft.expectedObservableSignal,
            falsificationSignals: normalizedDraft.falsificationSignals,
          })
          if (treeScan.hasInjection) {
            totalStrippedInjections += 1
            rejectedDraftCount += 1
            continue
          }
          if (treeScan.hasSpoiler) {
            totalTruncatedSpoilers += 1
            rejectedDraftCount += 1
            continue
          }

          if (!doesCandidateBindToCurrentObstacle(normalizedDraft, materializedRequest)) {
            rejectedDraftCount += 1
            continue
          }

          if (!authoritativeAffordances.some(aff => doesDraftMatchRegisteredAffordance(normalizedDraft, aff))) {
            rejectedDraftCount += 1
            continue
          }

          validatedDrafts.push(deepFreeze(normalizedDraft))
        }
      }

      const candidateQuarantineSeq = quarantineSeq + 1
      const quarantineEntryId = `quar-${candidateQuarantineSeq}-${activeTimelineId}-e${activeEpoch}`
      const defaultRefs = docEvidenceRefs.length > 0 ? docEvidenceRefs : [`quar-ref:${quarantineEntryId}`]

      interface StagedQuarantinePayload {
        readonly auditRecord?: QuarantinedExternalAuditRecord
        readonly finalOutcome: {
          readonly receipt: OpaqueEpistemicToolReceipt
          readonly settlement: MailboxSettlementReceipt
        }
      }

      const mailboxOutcome = internalControls.consumeMailboxAndAdmitQuarantinedInLock<StagedQuarantinePayload>({
        request: materializedRequest,
        fallbackRequestId: fallbackReqId,
        fallbackIncidentId: fallbackIncId,
        executionToken: rawExecutionToken,
        responseTimelineId,
        responseTimelineEpoch: responseEpoch,
        currentStep: rawCurrentStep,
        validDrafts: validatedDrafts,
        defaultSourceEvidenceRefs: defaultRefs,
        prepareSkippedBeforeCommit: ({
          skippedReason,
          settlement,
          authoritativeRequestId,
          authoritativeIncidentId,
          activeTimelineId: tl,
          activeTimelineEpoch: ep,
        }) => {
          const skippedReceipt = deepFreeze(createValidatedOpaqueEpistemicReceipt({
            requestId: authoritativeRequestId,
            incidentId: authoritativeIncidentId,
            timelineId: tl,
            timelineEpoch: ep,
            status: 'skipped',
            hypothesisIds: [],
            skippedReason,
          }))
          return {
            finalOutcome: deepFreeze({
              receipt: skippedReceipt,
              settlement,
            }),
          }
        },
        prepareBeforeCommit: ({
          admittedHypothesisIds,
          settlement,
          authoritativeRequest,
          authoritativeIncident,
          activeTimelineId: tl,
          activeTimelineEpoch: ep,
        }) => {
          const admittedCount = admittedHypothesisIds.length
          const finalRejectedCount = rejectedDraftCount + Math.max(0, validatedDrafts.length - admittedCount)
          const record: QuarantinedExternalAuditRecord = deepFreeze({
            quarantineEntryId,
            requestId: authoritativeRequest.requestId,
            incidentId: authoritativeIncident.incidentId,
            timelineId: tl,
            timelineEpoch: ep,
            sanitizedSummary: sanitizedDocChunks.join('\n').slice(0, 1_600),
            strippedInjectionCount: totalStrippedInjections,
            truncatedSpoilerSegments: totalTruncatedSpoilers,
            compiledHypothesisIds: admittedHypothesisIds,
            rejectedDraftCount: finalRejectedCount,
          })
          const finalReceipt = deepFreeze(createValidatedOpaqueEpistemicReceipt({
            requestId: authoritativeRequest.requestId,
            incidentId: authoritativeIncident.incidentId,
            timelineId: tl,
            timelineEpoch: ep,
            status: admittedCount > 0 ? 'hypothesis_available' : 'no_actionable_hypothesis',
            hypothesisIds: admittedHypothesisIds,
          }))
          return {
            auditRecord: record,
            finalOutcome: deepFreeze({
              receipt: finalReceipt,
              settlement,
            }),
          }
        },
      })

      if (!mailboxOutcome.ok)
        return mailboxOutcome.payload!.finalOutcome

      quarantineSeq = candidateQuarantineSeq
      quarantineRecords.set(quarantineEntryId, mailboxOutcome.payload!.auditRecord!)
      return mailboxOutcome.payload!.finalOutcome
    })

  return {
    quarantine: {
      ingestExternalEvidence: params => ingestExternalEvidenceWithSettlement(params).receipt,
      ingestExternalEvidenceWithSettlement,
    },
    auditor: {
      inspectQuarantineAuditRecord: id => quarantineRecords.get(id),
      listQuarantineAuditRecords: () => [...quarantineRecords.values()],
    },
  }
}

export function createExternalEvidenceQuarantine(
  sandbox: EpistemicHypothesisSandbox,
): ExternalEvidenceQuarantine {
  return createExternalEvidenceQuarantineWithAuditor(sandbox).quarantine
}

export type SupervisorEscalationInput = Omit<
  EpistemicEscalationInput,
  | 'timelineId'
  | 'timelineEpoch'
  | 'campaignRequestsUsed'
  | 'campaignCostMicrosUsed'
  | 'inFlightSemanticFingerprints'
  | 'inFlightRequestCount'
  | 'existingHypotheses'
  | 'hypothesisFingerprints'
  | 'priorEscalations'
>

export interface EpistemicSupervisor {
  readonly sandbox: EpistemicHypothesisSandbox
  readonly quarantine: ExternalEvidenceQuarantine
  readonly permitGate: EpistemicOutboundPermitGate
  detectAndAuthorize: (input: SupervisorEscalationInput) => EpistemicEscalationDecision
  cancelAuthorization: (authorizationTicketId: string) => boolean
  buildGroundedQuery: (
    params: Omit<
      BuildGroundedEpistemicQueryParams,
      'hostLeakGuard' | 'incident' | 'observedEvidenceById' | 'registeredAffordances'
    > & {
      authorizationTicketId: string
      incident?: EpistemicImpasse
      observedEvidenceById?: Readonly<Record<string, TrustedObservedEvidenceRecord>>
      requestedVisualObservationId?: string
    },
  ) => BuildGroundedEpistemicQueryResult
  authorizeAndIssuePermit: (params: {
    escalation: SupervisorEscalationInput
    requestId: string
    candidateTerms: readonly CandidateGroundedQueryTerm[]
    failedProbes?: readonly EpistemicFailedProbeSummary[]
    knownConstraints?: readonly string[]
    currentObservationRefs?: readonly string[]
    filmstripRefs?: readonly string[]
    requestedVisualObservationId?: string
    visualCropDigest?: string
  }) => {
    readonly escalationDecision: EpistemicEscalationDecision
    readonly queryResult?: BuildGroundedEpistemicQueryResult
  }
}

export function createEpistemicSupervisorWithAuditor(options: {
  initialTimelineId?: string
  initialTimelineEpoch?: number
  initialStep?: number
  initialCampaignRequestsUsed?: number
  initialCampaignCostMicros?: number
  forbiddenConfigTokens?: readonly string[] | ForbiddenQueryLeakContext
  hostLeakGuard?: HostLeakGuard
  proofValidationHook?: (candidate: KnowledgeVerificationProof) => boolean
  mailboxBatchCandidateHook?: (candidate: EpistemicHypothesis, batchIndex: number) => void
  clockMs?: () => number
  defaultInFlightWatchdogSteps?: number
  defaultInFlightWatchdogMs?: number
  blankCaptureCircuitThreshold?: number
} = {}): {
  readonly supervisor: EpistemicSupervisor
  readonly quarantineAuditor: ExternalEvidenceQuarantineAuditor
} {
  const hostLeakGuard = options.hostLeakGuard ?? createHostLeakGuard(options.forbiddenConfigTokens ?? [])
  const internal = createInternalEpistemicSandbox({
    initialTimelineId: options.initialTimelineId,
    initialTimelineEpoch: options.initialTimelineEpoch,
    initialStep: options.initialStep,
    initialCampaignRequestsUsed: options.initialCampaignRequestsUsed,
    initialCampaignCostMicros: options.initialCampaignCostMicros,
    hostLeakGuard,
    proofValidationHook: options.proofValidationHook,
    mailboxBatchCandidateHook: options.mailboxBatchCandidateHook,
    clockMs: options.clockMs,
    defaultInFlightWatchdogSteps: options.defaultInFlightWatchdogSteps,
    defaultInFlightWatchdogMs: options.defaultInFlightWatchdogMs,
    blankCaptureCircuitThreshold: options.blankCaptureCircuitThreshold,
  })
  const { quarantine, auditor } = createExternalEvidenceQuarantineWithAuditor(internal.sandbox)

  const prepareEscalationDecisionAndTicket = (
    rawEscalationInput: SupervisorEscalationInput,
    txWallMs: number | undefined,
    preCapturedPolicyCheck?: ReturnType<typeof snapshotAndValidateEpistemicPolicy>,
    deferWallClockToCommit = false,
  ):
    | { readonly kind: 'early_invalid', readonly decision: EpistemicEscalationDecision }
    | { readonly kind: 'rejected_at_valid_step', readonly stepIndex: number, readonly wallClockMs: number | undefined, readonly decision: EpistemicEscalationDecision }
    | { readonly kind: 'prepared', readonly rawDecision: EpistemicEscalationDecision, readonly preparedTicket: PreparedEscalationTicket } => {
    const prePolicy = preCapturedPolicyCheck ?? snapshotAndValidateEpistemicPolicy(rawEscalationInput.policy)
    const authoritativeProbes = internal.sandbox.listTrustedLocalProbeAttempts()
    const activeTl = internal.sandbox.getTimelineId()
    const activeEpoch = internal.sandbox.getTimelineEpoch()

    // `P0-01-B`, `P1-01`, & `P1-04` R12/R13 (`S8121-8257`):
    // `prePolicy` was ALREADY materialized immediately on entry BEFORE any sibling/wrapper getters or `clockMs()`!
    const captured = captureSingleReadEscalationFields(
      rawEscalationInput,
      authoritativeProbes.map(p => p.evidenceRef ?? ''),
      prePolicy,
    )
    const inputRest = captured.inputWithoutPolicyAndObs
    const callerProbesSnapshot = captured.callerProbesSnapshot
    const callerAffordancesSnapshot = captured.callerAffordancesSnapshot

    const computeRejectedDecision = (reason: EpistemicEscalationRejectionReason): EpistemicEscalationDecision => {
      const fp = computeCanonicalImpasseFingerprint({
        blockedGoalId: inputRest.blockedGoalId,
        category: inputRest.category,
        blockedFrontierFingerprint: inputRest.blockedFrontierFingerprint,
        decisionHubId: inputRest.decisionHubId,
        dependencyIds: inputRest.dependencyIds,
        verifiedMechanismVersion: inputRest.verifiedMechanismVersion,
      })
      const cQuery = Math.max(0, Number.isFinite(inputRest.estimatedQueryCost) ? (inputRest.estimatedQueryCost ?? 2) : 2)
      return deepFreeze({
        authorized: false,
        level: reason === 'invalid_step_clock' ? 'E0_local_micro' : 'E1_local_mrs',
        voiScore: 0,
        estimatedQueryCost: cQuery,
        reservedCostMicros: toExactCostMicros(cQuery),
        semanticFingerprint: fp,
        rejectionReason: reason,
      })
    }

    if (!isValidStepInteger(inputRest.stepIndex) || inputRest.stepIndex < internal.sandbox.getTrustedStep())
      return { kind: 'early_invalid', decision: computeRejectedDecision('invalid_step_clock') }

    if (!captured.policyCheck.ok)
      return { kind: 'early_invalid', decision: computeRejectedDecision('invalid_epistemic_policy') }

    const frozenPolicy = captured.policyCheck.policy
    const frozenObservedMap = captured.obsSnapshotOutcome.keyCollisionDetected
      ? undefined
      : captured.obsSnapshotOutcome.snapshot

    if (captured.obsSnapshotOutcome.keyCollisionDetected) {
      return {
        kind: 'rejected_at_valid_step',
        stepIndex: inputRest.stepIndex,
        wallClockMs: txWallMs,
        decision: computeRejectedDecision('missing_trusted_observations'),
      }
    }

    if (callerProbesSnapshot && callerProbesSnapshot.length > 0) {
      const authDigestById = new Map<string, string>()
      for (const ap of authoritativeProbes) {
        const id = (ap.attemptId ?? '').trim()
        if (id)
          authDigestById.set(id, computeLocalProbeAttemptDigest(ap, activeTl, activeEpoch))
      }
      for (const callerProbe of callerProbesSnapshot) {
        const callerId = (callerProbe.attemptId ?? '').trim()
        if (!callerId || authDigestById.get(callerId) !== computeLocalProbeAttemptDigest(callerProbe, activeTl, activeEpoch)) {
          return {
            kind: 'rejected_at_valid_step',
            stepIndex: inputRest.stepIndex,
            wallClockMs: txWallMs,
            decision: computeRejectedDecision('local_mrs_not_exhausted'),
          }
        }
      }
    }

    const candidateFingerprint = computeCanonicalImpasseFingerprint({
      blockedGoalId: inputRest.blockedGoalId,
      category: inputRest.category,
      blockedFrontierFingerprint: inputRest.blockedFrontierFingerprint,
      decisionHubId: inputRest.decisionHubId,
      dependencyIds: inputRest.dependencyIds,
      verifiedMechanismVersion: inputRest.verifiedMechanismVersion,
    })
    const preview = internal.previewActiveEscalationState(
      inputRest.stepIndex,
      txWallMs,
      deferWallClockToCommit
        ? {
            deferWallClockIfStepUnblocked: true,
            maxConcurrentRequests: frozenPolicy.maxConcurrentRequests,
            candidateFingerprint,
          }
        : undefined,
    )
    const sandboxBlankCaptureSteps = internal.sandbox.getConsecutiveBlankCaptureSteps()
    const effectiveBlankCircuitThreshold = inputRest.blankCaptureCircuitThreshold
      ?? frozenPolicy.blankCaptureCircuitThreshold
      ?? internal.sandbox.getBlankCaptureCircuitThreshold()
    const effectiveBlankCaptureSteps = inputRest.consecutiveBlankCaptureSteps !== undefined
      ? Math.max(inputRest.consecutiveBlankCaptureSteps, sandboxBlankCaptureSteps)
      : sandboxBlankCaptureSteps

    const rawDecision = detectAndAuthorizeEpistemicEscalation({
      ...inputRest,
      policy: frozenPolicy,
      observedEvidenceById: frozenObservedMap,
      registeredAffordances: callerAffordancesSnapshot,
      attemptedLocalProbes: authoritativeProbes,
      authoritativeRecoveryEvents: internal.sandbox.listTrustedRecoveryEvents(),
      timelineId: activeTl,
      timelineEpoch: activeEpoch,
      consecutiveBlankCaptureSteps: effectiveBlankCaptureSteps,
      blankCaptureCircuitThreshold: effectiveBlankCircuitThreshold,
      campaignRequestsUsed: preview.campaignRequestsUsed,
      campaignCostMicrosUsed: preview.campaignCostMicrosUsed,
      inFlightSemanticFingerprints: preview.inFlightFingerprints,
      inFlightRequestCount: preview.activeConcurrencyCount,
      existingHypotheses: preview.existingHypotheses,
      hypothesisFingerprints: preview.hypothesisFingerprints,
      priorEscalations: preview.priorEscalations,
    })

    if (!rawDecision.authorized || !rawDecision.incident || !frozenObservedMap) {
      return {
        kind: 'rejected_at_valid_step',
        stepIndex: inputRest.stepIndex,
        wallClockMs: preview.wallClockMs,
        decision: deepFreeze({ ...rawDecision }),
      }
    }

    const preparedTicket = internal.prepareAuthorizedEscalationTicket({
      decision: rawDecision,
      policy: frozenPolicy,
      observedEvidenceById: frozenObservedMap,
      authorizedFilmstripRefs: inputRest.authorizedFilmstripRefs,
      registeredAffordances: callerAffordancesSnapshot,
      preReadWallMs: preview.wallClockMs,
      deferWallClockToCommit,
    })

    if (!preparedTicket) {
      return {
        kind: 'rejected_at_valid_step',
        stepIndex: inputRest.stepIndex,
        wallClockMs: preview.wallClockMs,
        decision: deepFreeze({
          ...rawDecision,
          authorized: false,
          level: 'E1_local_mrs',
          incident: undefined,
          rejectionReason: 'epistemic_budget_exhausted',
        }),
      }
    }

    return {
      kind: 'prepared',
      rawDecision,
      preparedTicket,
    }
  }

  const detectAndAuthorize: EpistemicSupervisor['detectAndAuthorize'] = rawEscalationInput =>
    internal.withSupervisorMutationLock('detectAndAuthorize', () => {
      // `P0-01-B` R13 (`S927-1000`): Materialize `policy` IMMEDIATELY upon access before `clockMs()` or any other field!
      const prePolicyCheck = snapshotAndValidateEpistemicPolicy(rawEscalationInput?.policy)
      const txWallMs = internal.readValidatedWallClockMs()
      const staged = prepareEscalationDecisionAndTicket(rawEscalationInput, txWallMs, prePolicyCheck)
      if (staged.kind === 'early_invalid')
        return staged.decision
      if (staged.kind === 'rejected_at_valid_step') {
        const frozenRej = deepFreeze(staged.decision)
        internal.commitStepAdvanceWithPreReadClock(staged.stepIndex, txWallMs)
        return frozenRej
      }
      const frozenAuthorizedDecision = deepFreeze({
        ...staged.rawDecision,
        authorizationTicketId: staged.preparedTicket.ticketId,
      })
      internal.commitPreparedEscalationTicket(staged.preparedTicket)
      return frozenAuthorizedDecision
    })

  const buildGroundedQueryInternal = (
    rawParams: Parameters<EpistemicSupervisor['buildGroundedQuery']>[0],
    preReadWallMs?: number,
  ): BuildGroundedEpistemicQueryResult => {
    // `P1-02` R11 (`S7637-7653`): Single-read ALL caller properties (including optional query wrapper arrays) into locals ONCE!
    const authorizationTicketId = rawParams.authorizationTicketId
    const requestId = rawParams.requestId
    const callerIncident = rawParams.incident
    const callerObservedMap = rawParams.observedEvidenceById
    const requestedVisualObservationId = rawParams.requestedVisualObservationId
    const visualCropDigest = rawParams.visualCropDigest
    const rawForbiddenTokens = rawParams.forbiddenConfigTokens
    const rawCandidateTerms = rawParams.candidateTerms
    const rawFailedProbes = rawParams.failedProbes
    const rawKnownConstraints = rawParams.knownConstraints
    const rawCurrentObsRefs = rawParams.currentObservationRefs
    const rawFilmstripRefs = rawParams.filmstripRefs

    const candidateTermsSnapshot = rawCandidateTerms.map((t) => {
      const rawRefs = t.evidenceRefs
      return {
        text: t.text,
        origin: t.origin,
        evidenceRefs: Array.isArray(rawRefs) ? [...rawRefs] : rawRefs,
        confidence: t.confidence,
      }
    })
    const failedProbesSnapshot = rawFailedProbes !== undefined
      ? rawFailedProbes.map((p) => {
          const pRefs = p.evidenceRefs
          return {
            actionSummary: p.actionSummary,
            expectedEffect: p.expectedEffect,
            observedEffect: p.observedEffect,
            evidenceRefs: [...pRefs],
          }
        })
      : undefined
    const knownConstraintsSnapshot = rawKnownConstraints !== undefined
      ? [...rawKnownConstraints]
      : undefined
    const currentObsRefsSnapshot = rawCurrentObsRefs !== undefined
      ? [...rawCurrentObsRefs]
      : undefined
    const filmstripRefsSnapshot = rawFilmstripRefs !== undefined
      ? [...rawFilmstripRefs]
      : undefined

    const activeGuard = rawForbiddenTokens
      ? createHostLeakGuard(rawForbiddenTokens)
      : hostLeakGuard

    return internal.bindQueryToAuthorizationTicket({
      ticketId: authorizationTicketId,
      callerIncident,
      callerObservedEvidenceById: callerObservedMap,
      requestedVisualObservationId,
      callerVisualCropDigest: visualCropDigest,
      preReadWallMs,
      buildWithFrozenSnapshot: frozen =>
        buildGroundedEpistemicQuery({
          requestId,
          authorizationTicketId,
          incident: frozen.incident,
          authorizedEvidenceIds: frozen.authorizedEvidenceIds,
          observedEvidenceById: frozen.observedEvidenceById,
          candidateTerms: candidateTermsSnapshot,
          hostLeakGuard: activeGuard,
          failedProbes: failedProbesSnapshot,
          knownConstraints: knownConstraintsSnapshot,
          currentObservationRefs: currentObsRefsSnapshot,
          filmstripRefs: filmstripRefsSnapshot,
          registeredAffordances: frozen.registeredAffordances,
          visualCropDigest: frozen.verifiedVisualCropDigest,
          capability: frozen.capability,
        }),
    })
  }

  const buildGroundedQueryForSupervisor: EpistemicSupervisor['buildGroundedQuery'] = params =>
    internal.withSupervisorMutationLock('buildGroundedQuery', () => buildGroundedQueryInternal(params))

  const authorizeAndIssuePermit: EpistemicSupervisor['authorizeAndIssuePermit'] = params =>
    internal.withSupervisorMutationLock('authorizeAndIssuePermit', () => {
      // `P0-01-B`, `P0-01`, `P1-02`, & `P2-A` R11/R13 (`S9027-9068`):
      // 1) Read `params.escalation` and IMMEDIATELY materialize `escalation.policy` FIRST — BEFORE reading
      //    `requestId`, `candidateTerms`, `knownConstraints`, `clockMs()`, or ANY other caller getter!
      // 2) Single-read all remaining caller parameters ONCE up front!
      // 3) Freeze rejection return objects BEFORE advancing clocks, and re-verify sequences/slots/budget/worldline right before commit!
      const rawEscalation = params.escalation
      const prePolicyCheck = snapshotAndValidateEpistemicPolicy(rawEscalation?.policy)
      const requestId = params.requestId
      const rawCandidateTerms = params.candidateTerms
      const rawFailedProbes = params.failedProbes
      const rawKnownConstraints = params.knownConstraints
      const rawCurrentObsRefs = params.currentObservationRefs
      const rawFilmstripRefs = params.filmstripRefs
      const requestedVisualObsId = params.requestedVisualObservationId
      const visualCropDigest = params.visualCropDigest

      const candidateTermsSnapshot = rawCandidateTerms.map((t) => {
        const rawRefs = t.evidenceRefs
        return {
          text: t.text,
          origin: t.origin,
          evidenceRefs: Array.isArray(rawRefs) ? [...rawRefs] : rawRefs,
          confidence: t.confidence,
        }
      })
      const failedProbesSnapshot = rawFailedProbes !== undefined
        ? rawFailedProbes.map((p) => {
            const pRefs = p.evidenceRefs
            return {
              actionSummary: p.actionSummary,
              expectedEffect: p.expectedEffect,
              observedEffect: p.observedEffect,
              evidenceRefs: [...pRefs],
            }
          })
        : undefined
      const knownConstraintsSnapshot = rawKnownConstraints !== undefined
        ? [...rawKnownConstraints]
        : undefined
      const currentObsRefsSnapshot = rawCurrentObsRefs !== undefined
        ? [...rawCurrentObsRefs]
        : undefined
      const filmstripRefsSnapshot = rawFilmstripRefs !== undefined
        ? [...rawFilmstripRefs]
        : undefined

      // `P2-R13-01`: Defer wall-clock sampling until commit (after query build & privacy checks) whenever
      // step-only preview is unblocked, preserving the single `clockMs()` read contract!
      const staged = prepareEscalationDecisionAndTicket(rawEscalation, undefined, prePolicyCheck, true)
      if (staged.kind === 'early_invalid')
        return deepFreeze({ escalationDecision: staged.decision })
      if (staged.kind === 'rejected_at_valid_step') {
        const frozenRejectedOutcome = deepFreeze({ escalationDecision: staged.decision })
        const rejectWallMs = staged.wallClockMs ?? internal.readValidatedWallClockMs()
        internal.commitStepAdvanceWithPreReadClock(staged.stepIndex, rejectWallMs)
        return frozenRejectedOutcome
      }

      return internal.prepareAndCommitAtomicPermitIssuance({
        preparedTicket: staged.preparedTicket,
        rawDecision: staged.rawDecision,
        requestedVisualObservationId: requestedVisualObsId,
        callerVisualCropDigest: visualCropDigest,
        buildWithFrozenSnapshot: frozen =>
          buildGroundedEpistemicQuery({
            requestId,
            authorizationTicketId: staged.preparedTicket.ticketId,
            incident: frozen.incident,
            authorizedEvidenceIds: frozen.authorizedEvidenceIds,
            observedEvidenceById: frozen.observedEvidenceById,
            candidateTerms: candidateTermsSnapshot,
            hostLeakGuard,
            failedProbes: failedProbesSnapshot,
            knownConstraints: knownConstraintsSnapshot,
            currentObservationRefs: currentObsRefsSnapshot,
            filmstripRefs: filmstripRefsSnapshot,
            registeredAffordances: frozen.registeredAffordances,
            visualCropDigest: frozen.verifiedVisualCropDigest,
            capability: frozen.capability,
          }),
      })
    })

  return {
    supervisor: {
      sandbox: internal.sandbox,
      quarantine,
      permitGate: internal.permitGate,
      detectAndAuthorize,
      cancelAuthorization: internal.cancelAuthorizationTicket,
      buildGroundedQuery: buildGroundedQueryForSupervisor,
      authorizeAndIssuePermit,
    },
    quarantineAuditor: auditor,
  }
}

export function createEpistemicSupervisor(options: {
  initialTimelineId?: string
  initialTimelineEpoch?: number
  initialStep?: number
  initialCampaignRequestsUsed?: number
  initialCampaignCostMicros?: number
  forbiddenConfigTokens?: readonly string[] | ForbiddenQueryLeakContext
  hostLeakGuard?: HostLeakGuard
  clockMs?: () => number
  defaultInFlightWatchdogSteps?: number
  defaultInFlightWatchdogMs?: number
  blankCaptureCircuitThreshold?: number
} = {}): EpistemicSupervisor {
  return createEpistemicSupervisorWithAuditor(options).supervisor
}
