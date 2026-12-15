import type { RunPolicy } from '../contracts/knowledge-pack'
import type { ObjectiveNodeSpec } from '../objectives/objective-tree'
import type { SemanticPredicate } from '../objectives/predicates'
import type {
  PersistentMemoryDiskAttestation,
  TrustedPersistentStoreVerifier,
} from './proof-seal'

import * as v from 'valibot'

import { ObjectiveNodeSpecSchema } from '../objectives/objective-tree'
import { isStrongMilestonePredicate, SemanticPredicateSchema } from '../objectives/predicates'
import {
  isKernelIssuedProofDigest,
  isProofDigestAttestedBySealedCredential,
} from './proof-seal'

const SHA256_K = new Uint32Array([
  0x428A2F98,
  0x71374491,
  0xB5C0FBCF,
  0xE9B5DBA5,
  0x3956C25B,
  0x59F111F1,
  0x923F82A4,
  0xAB1C5ED5,
  0xD807AA98,
  0x12835B01,
  0x243185BE,
  0x550C7DC3,
  0x72BE5D74,
  0x80DEB1FE,
  0x9BDC06A7,
  0xC19BF174,
  0xE49B69C1,
  0xEFBE4786,
  0x0FC19DC6,
  0x240CA1CC,
  0x2DE92C6F,
  0x4A7484AA,
  0x5CB0A9DC,
  0x76F988DA,
  0x983E5152,
  0xA831C66D,
  0xB00327C8,
  0xBF597FC7,
  0xC6E00BF3,
  0xD5A79147,
  0x06CA6351,
  0x14292967,
  0x27B70A85,
  0x2E1B2138,
  0x4D2C6DFC,
  0x53380D13,
  0x650A7354,
  0x766A0ABB,
  0x81C2C92E,
  0x92722C85,
  0xA2BFE8A1,
  0xA81A664B,
  0xC24B8B70,
  0xC76C51A3,
  0xD192E819,
  0xD6990624,
  0xF40E3585,
  0x106AA070,
  0x19A4C116,
  0x1E376C08,
  0x2748774C,
  0x34B0BCB5,
  0x391C0CB3,
  0x4ED8AA4A,
  0x5B9CCA4F,
  0x682E6FF3,
  0x748F82EE,
  0x78A5636F,
  0x84C87814,
  0x8CC70208,
  0x90BEFFFA,
  0xA4506CEB,
  0xBEF9A3F7,
  0xC67178F2,
])

export function computeSha256Bytes(bytes: Uint8Array): Uint8Array {
  const bitLen = bytes.length * 8
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64
  const buf = new Uint8Array(paddedLen)
  buf.set(bytes)
  buf[bytes.length] = 0x80
  const view = new DataView(buf.buffer)
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x1_0000_0000), false)
  view.setUint32(paddedLen - 4, bitLen >>> 0, false)

  let h0 = 0x6A09E667
  let h1 = 0xBB67AE85
  let h2 = 0x3C6EF372
  let h3 = 0xA54FF53A
  let h4 = 0x510E527F
  let h5 = 0x9B05688C
  let h6 = 0x1F83D9AB
  let h7 = 0x5BE0CD19
  const w = new Uint32Array(64)

  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++)
      w[i] = view.getUint32(offset + i * 4, false)
    for (let i = 16; i < 64; i++) {
      const w15 = w[i - 15]!
      const w2 = w[i - 2]!
      const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3)
      const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10)
      w[i] = (w[i - 16]! + s0 + w[i - 7]! + s1) >>> 0
    }
    let a = h0
    let b = h1
    let c = h2
    let d = h3
    let e = h4
    let f = h5
    let g = h6
    let h = h7
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7))
      const ch = (e & f) ^ (~e & g)
      const temp1 = (h + S1 + ch + SHA256_K[i]! + w[i]!) >>> 0
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10))
      const maj = (a & b) ^ (a & c) ^ (b & c)
      const temp2 = (S0 + maj) >>> 0
      h = g
      g = f
      f = e
      e = (d + temp1) >>> 0
      d = c
      c = b
      b = a
      a = (temp1 + temp2) >>> 0
    }
    h0 = (h0 + a) >>> 0
    h1 = (h1 + b) >>> 0
    h2 = (h2 + c) >>> 0
    h3 = (h3 + d) >>> 0
    h4 = (h4 + e) >>> 0
    h5 = (h5 + f) >>> 0
    h6 = (h6 + g) >>> 0
    h7 = (h7 + h) >>> 0
  }

  const out = new Uint8Array(32)
  const outView = new DataView(out.buffer)
  outView.setUint32(0, h0, false)
  outView.setUint32(4, h1, false)
  outView.setUint32(8, h2, false)
  outView.setUint32(12, h3, false)
  outView.setUint32(16, h4, false)
  outView.setUint32(20, h5, false)
  outView.setUint32(24, h6, false)
  outView.setUint32(28, h7, false)
  return out
}

export function bytesToHex(bytes: Uint8Array): string {
  let out = ''
  for (let i = 0; i < bytes.length; i++)
    out += bytes[i]!.toString(16).padStart(2, '0')
  return out
}

export function hexToBytes(hex: string): Uint8Array | undefined {
  const trimmed = hex.trim().toLowerCase()
  if (trimmed.length === 0 || trimmed.length % 2 !== 0 || !/^[0-9a-f]+$/.test(trimmed))
    return undefined
  const out = new Uint8Array(trimmed.length / 2)
  for (let i = 0; i < out.length; i++)
    out[i] = Number.parseInt(trimmed.slice(i * 2, i * 2 + 2), 16)
  return out
}

export function computeSha256HexUtf8(text: string): string {
  return bytesToHex(computeSha256Bytes(new TextEncoder().encode(text)))
}

export function computeHmacSha256HexUtf8(keyBytes: Uint8Array, message: string): string {
  const blockKey = new Uint8Array(64)
  if (keyBytes.length > 64)
    blockKey.set(computeSha256Bytes(keyBytes))
  else
    blockKey.set(keyBytes)

  const oKeyPad = new Uint8Array(64)
  const iKeyPad = new Uint8Array(64)
  for (let i = 0; i < 64; i++) {
    const k = blockKey[i]!
    oKeyPad[i] = k ^ 0x5C
    iKeyPad[i] = k ^ 0x36
  }
  const msgBytes = new TextEncoder().encode(message)
  const innerInput = new Uint8Array(64 + msgBytes.length)
  innerInput.set(iKeyPad, 0)
  innerInput.set(msgBytes, 64)
  const innerHash = computeSha256Bytes(innerInput)

  const outerInput = new Uint8Array(64 + 32)
  outerInput.set(oKeyPad, 0)
  outerInput.set(innerHash, 64)
  return bytesToHex(computeSha256Bytes(outerInput))
}

export function timingSafeEqualHex(a: string, b: string): boolean {
  if (typeof a !== 'string' || typeof b !== 'string')
    return false
  const na = a.trim().toLowerCase()
  const nb = b.trim().toLowerCase()
  if (na.length === 0 || na.length !== nb.length)
    return false
  let diff = 0
  for (let i = 0; i < na.length; i++)
    diff |= na.charCodeAt(i) ^ nb.charCodeAt(i)
  return diff === 0
}

export type CertifiedKnowledgeKind = 'fact' | 'rule' | 'macro' | 'skill'

export interface CertifiedKnowledgeBinding {
  readonly knowledgeKind: CertifiedKnowledgeKind
  readonly stableKey: string
  readonly contentSemanticDigest: string
  readonly contentVersion: number
}

export const CertifiedKnowledgeBindingSchema = v.object({
  knowledgeKind: v.picklist(['fact', 'rule', 'macro', 'skill']),
  stableKey: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  contentSemanticDigest: v.pipe(v.string(), v.minLength(16), v.maxLength(96)),
  contentVersion: v.pipe(v.number(), v.integer(), v.minValue(1)),
})

export function canonicalizeJsonValue(val: unknown): unknown {
  if (val === null || val === undefined || typeof val !== 'object')
    return val
  if (Array.isArray(val))
    return val.map(item => (item === undefined ? null : canonicalizeJsonValue(item)))
  const obj = val as Record<string, unknown>
  const out: Record<string, unknown> = {}
  for (const key of Object.keys(obj).sort()) {
    const v = obj[key]
    if (v !== undefined)
      out[key] = canonicalizeJsonValue(v)
  }
  return out
}

export function canonicalJsonStringify(val: unknown): string {
  return JSON.stringify(canonicalizeJsonValue(val))
}

export function computeCanonicalFactSemanticDigest(scope: string, factText: string): string {
  return `sha256:${computeSha256HexUtf8(canonicalJsonStringify({
    kind: 'fact',
    scope: scope.trim(),
    fact: factText.trim(),
  }))}`
}

export function computeCanonicalRuleSemanticDigest(title: string, summary: string): string {
  return `sha256:${computeSha256HexUtf8(canonicalJsonStringify({
    kind: 'rule',
    title: title.trim(),
    summary: summary.trim(),
  }))}`
}

export function computeCanonicalMacroSemanticDigest(
  name: string,
  description: string,
  steps: readonly unknown[],
): string {
  return `sha256:${computeSha256HexUtf8(canonicalJsonStringify({
    kind: 'macro',
    name: name.trim(),
    description: description.trim(),
    steps,
  }))}`
}

export function computeCanonicalSkillSemanticDigest(spec: {
  name: string
  description: string
  precondition: unknown
  steps: readonly unknown[]
  termination: unknown
  interruptOn?: unknown
  interruptPredicate?: unknown
  autoTrigger?: boolean
  maxMicroSteps?: number
}): string {
  return `sha256:${computeSha256HexUtf8(canonicalJsonStringify({
    kind: 'skill',
    name: spec.name.trim(),
    description: spec.description.trim(),
    precondition: spec.precondition,
    steps: spec.steps,
    termination: spec.termination,
    interruptOn: spec.interruptOn ?? null,
    interruptPredicate: spec.interruptPredicate ?? null,
    autoTrigger: Boolean(spec.autoTrigger),
    maxMicroSteps: spec.maxMicroSteps ?? null,
  }))}`
}

export interface ImmutableKernelRequestRecord {
  readonly requestId: string
  readonly incidentId: string
  readonly blockedGoalId: string
  readonly blockedGoalInstanceId: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly authorizedCapability: string
  readonly requestedAtStep: number
}

export type CampaignGoalLevel = 'campaign' | 'milestone' | 'mission' | 'tactical'

export type CampaignGoalStatus
  = | 'hypothesized'
    | 'ready'
    | 'active'
    | 'suspended'
    | 'blocked'
    | 'verified'
    | 'invalidated'

export type CampaignOutcome
  = | 'in_progress'
    | 'recoverable_defeat'
    | 'branch_bad_end'
    | 'run_failed'
    | 'clear_candidate'
    | 'clear_verified'
    | 'budget_exhausted'
    | 'unrecoverable'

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

export const ObservableSignalSchema: v.GenericSchema<ObservableSignal> = v.variant('kind', [
  v.object({
    kind: v.literal('predicate_became_true'),
    predicate: SemanticPredicateSchema,
  }),
  v.object({
    kind: v.literal('resource_delta'),
    channelId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
    minimumDelta: v.number(),
  }),
  v.object({
    kind: v.literal('capability_unlocked'),
    capabilityKey: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  }),
  v.object({
    kind: v.literal('verified_transition'),
    targetFingerprint: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  }),
])

export function isStrongObservableSignal(signal: ObservableSignal): boolean {
  switch (signal.kind) {
    case 'predicate_became_true':
      return isStrongMilestonePredicate(signal.predicate)
    case 'resource_delta':
      return signal.channelId.trim().length > 0 && Number.isFinite(signal.minimumDelta) && signal.minimumDelta !== 0
    case 'capability_unlocked':
      return signal.capabilityKey.trim().length >= 2
    case 'verified_transition':
      return signal.targetFingerprint.trim().length >= 2
  }
}

export type KnowledgeOrigin
  = | 'game_observation'
    | 'local_inference'
    | 'external_hypothesis'
    | 'verified_external_learning'

export interface KnowledgeProvenance {
  readonly origin: KnowledgeOrigin
  readonly derivedFrom: readonly string[]
  readonly verificationProofIds: readonly string[]
  /**
   * Prefix-free structured registry of external hypothesis ancestor IDs (`M13-1-R3 P0-02B`):
   * preserves external identity for ANY opaque handle (e.g. `hyp.B`, `ext_7`, `opaque-hyp-1`)
   * without relying on `hyp-` string prefix heuristics.
   */
  readonly externalAncestorIds?: readonly string[]
  /**
   * Fail-closed flag set whenever ancestor / proof lineage exceeds schema array bounds (`M13-1-R4 P0-02 ③`):
   * prevents silent `.slice(0, 32)` truncation from dropping an unverified external ancestor and allowing promotion.
   */
  readonly ancestorOverflow?: boolean
  /**
   * Content semantic digest & monotonic step floor stamped on semantic updates (`M13-1-R6 P0-03`):
   * prevents historical proofs minted before a semantic modification (`verifiedAtStep < requiresFreshVerificationFromStep`)
   * from re-attaching or re-upgrading modified skills, macros, rules, or facts via shared external ancestor IDs.
   */
  readonly contentSemanticDigest?: string
  readonly contentVersion?: number
  readonly requiresFreshVerificationFromStep?: number
  readonly verificationReceiptIds?: readonly string[]
  readonly usageReceiptIds?: readonly string[]
  readonly writeSeq?: number
}

const TrimmedNonEmptyRefSchema = v.pipe(
  v.string(),
  v.check(s => s.trim().length >= 1, 'Reference string must be non-empty after trimming.'),
  v.maxLength(160),
)

export const KnowledgeProvenanceSchema = v.object({
  origin: v.picklist([
    'game_observation',
    'local_inference',
    'external_hypothesis',
    'verified_external_learning',
  ]),
  derivedFrom: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(128))), v.maxLength(32)),
  verificationProofIds: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(128))), v.maxLength(32)),
  externalAncestorIds: v.optional(v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(128))), v.maxLength(32))),
  ancestorOverflow: v.optional(v.boolean()),
  contentSemanticDigest: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(96))),
  contentVersion: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))),
  requiresFreshVerificationFromStep: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  verificationReceiptIds: v.optional(v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(160))), v.maxLength(256))),
  usageReceiptIds: v.optional(v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(160))), v.maxLength(256))),
  writeSeq: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
})

export interface KnowledgeVerificationProof {
  readonly proofId: string
  readonly hypothesisId: string
  readonly domainId?: string
  readonly requestId: string
  readonly incidentId: string
  readonly impasseFingerprint?: string
  readonly blockedGoalId: string
  readonly blockedGoalInstanceId?: string
  readonly timelineId: string
  readonly timelineEpoch: number
  readonly verifiedAtStep?: number
  readonly dispatchReceiptRefs: readonly string[]
  readonly beforeEvidenceRefs: readonly string[]
  readonly afterEvidenceRefs: readonly string[]
  readonly matchedSignals: readonly ObservableSignal[]
  readonly blockedObstacleResolved: boolean
  readonly canonicalProgressRef?: string
  readonly recoveryEventId?: string
  readonly verifiedMilestoneId?: string
  readonly certifiedKnowledge?: CertifiedKnowledgeBinding
  readonly rejectionReason?: string
  readonly confounderDetected?: boolean
  readonly crossWorldlineVerified?: boolean
  readonly attributionAccepted: boolean
}

export const KnowledgeVerificationProofSchema = v.pipe(
  v.object({
    proofId: TrimmedNonEmptyRefSchema,
    hypothesisId: TrimmedNonEmptyRefSchema,
    domainId: v.optional(TrimmedNonEmptyRefSchema),
    requestId: TrimmedNonEmptyRefSchema,
    incidentId: TrimmedNonEmptyRefSchema,
    impasseFingerprint: v.optional(TrimmedNonEmptyRefSchema),
    blockedGoalId: TrimmedNonEmptyRefSchema,
    blockedGoalInstanceId: v.optional(TrimmedNonEmptyRefSchema),
    timelineId: TrimmedNonEmptyRefSchema,
    timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
    verifiedAtStep: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
    dispatchReceiptRefs: v.pipe(v.array(TrimmedNonEmptyRefSchema), v.minLength(1), v.maxLength(32)),
    beforeEvidenceRefs: v.pipe(v.array(TrimmedNonEmptyRefSchema), v.minLength(1), v.maxLength(32)),
    afterEvidenceRefs: v.pipe(v.array(TrimmedNonEmptyRefSchema), v.minLength(1), v.maxLength(32)),
    matchedSignals: v.pipe(
      v.array(ObservableSignalSchema),
      v.minLength(1),
      v.maxLength(16),
      v.check(
        signals => signals.every(isStrongObservableSignal),
        'KnowledgeVerificationProof matchedSignals must all be strong verification signals.',
      ),
    ),
    blockedObstacleResolved: v.literal(true),
    canonicalProgressRef: v.optional(TrimmedNonEmptyRefSchema),
    recoveryEventId: v.optional(TrimmedNonEmptyRefSchema),
    verifiedMilestoneId: v.optional(TrimmedNonEmptyRefSchema),
    certifiedKnowledge: v.optional(CertifiedKnowledgeBindingSchema),
    rejectionReason: v.optional(TrimmedNonEmptyRefSchema),
    confounderDetected: v.optional(v.boolean()),
    crossWorldlineVerified: v.optional(v.boolean()),
    attributionAccepted: v.literal(true),
  }),
  v.check(
    proof => Boolean(proof.recoveryEventId?.trim() || proof.verifiedMilestoneId?.trim()),
    'KnowledgeVerificationProof requires an incident-bound R3+ recoveryEventId or verifiedMilestoneId.',
  ),
  v.check(
    (proof) => {
      const beforeSet = new Set(proof.beforeEvidenceRefs.map(r => r.trim()))
      const afterTrimmed = proof.afterEvidenceRefs.map(r => r.trim())
      return afterTrimmed.some(r => !beforeSet.has(r)) || beforeSet.size !== new Set(afterTrimmed).size
    },
    'KnowledgeVerificationProof beforeEvidenceRefs and afterEvidenceRefs must represent distinct pre/post states.',
  ),
)

const EXTERNAL_ANCESTOR_PREFIX_RE = /^(?:epistemic:|external_hypothesis:|unverified:|quarantined:)/i
const EXTERNAL_ANCESTOR_TOKEN_RE = /^(?:epistemic:|external_hypothesis:|unverified:|quarantined:|opaque-hyp-|hyp[-_.:])/i
// `M13-1-R6 P0-02 D`: Remove unconditional `test:in_game` / `in_game:*` production allowlist tokens!
const KNOWN_LOCAL_ANCESTOR_TOKEN_RE = /^(?:step[:_-]\d+|tool:memory\.(?:write|record_rule|register_macro)(?::step-\d+)?|curator:[\w.:-]+|meta-reflection:s\d+|legacy_disk_v1:(?:rule|macro|fact|skill):[\w.:-]+|local:diagnostic_resolution|local_parent:[\w.:-]+)$/i

export function isKnownLocalAncestorToken(
  token: string,
  registeredLocalProvenanceIds?: ReadonlySet<string>,
): boolean {
  const trimmed = token.trim()
  if (!KNOWN_LOCAL_ANCESTOR_TOKEN_RE.test(trimmed))
    return false
  if (registeredLocalProvenanceIds)
    return registeredLocalProvenanceIds.has(trimmed)
  return true
}

export function computeKnowledgeVerificationProofCanonicalDigest(
  proof: KnowledgeVerificationProof,
): string {
  const canonicalPayload = canonicalJsonStringify({
    proofId: proof.proofId.trim(),
    hypothesisId: proof.hypothesisId.trim(),
    domainId: proof.domainId?.trim() ?? null,
    requestId: proof.requestId?.trim() ?? null,
    incidentId: proof.incidentId.trim(),
    impasseFingerprint: proof.impasseFingerprint?.trim() ?? null,
    blockedGoalId: proof.blockedGoalId.trim(),
    blockedGoalInstanceId: proof.blockedGoalInstanceId?.trim() ?? null,
    timelineId: proof.timelineId?.trim() ?? null,
    timelineEpoch: proof.timelineEpoch,
    verifiedAtStep: proof.verifiedAtStep ?? null,
    dispatchReceiptRefs: [...proof.dispatchReceiptRefs].map(r => r.trim()),
    beforeEvidenceRefs: [...proof.beforeEvidenceRefs].map(r => r.trim()),
    afterEvidenceRefs: [...proof.afterEvidenceRefs].map(r => r.trim()),
    matchedSignals: proof.matchedSignals,
    blockedObstacleResolved: proof.blockedObstacleResolved,
    canonicalProgressRef: proof.canonicalProgressRef?.trim() ?? null,
    recoveryEventId: proof.recoveryEventId?.trim() ?? null,
    verifiedMilestoneId: proof.verifiedMilestoneId?.trim() ?? null,
    certifiedKnowledge: proof.certifiedKnowledge
      ? {
          knowledgeKind: proof.certifiedKnowledge.knowledgeKind,
          stableKey: proof.certifiedKnowledge.stableKey.trim(),
          contentSemanticDigest: proof.certifiedKnowledge.contentSemanticDigest.trim(),
          contentVersion: proof.certifiedKnowledge.contentVersion,
        }
      : null,
    crossWorldlineVerified: proof.crossWorldlineVerified ?? false,
    attributionAccepted: proof.attributionAccepted,
  })
  return `kproof:sha256:${computeSha256HexUtf8(canonicalPayload)}`
}

export function isKernelIssuedVerificationProof(
  proof: KnowledgeVerificationProof | undefined,
): boolean {
  if (!proof)
    return false
  return isKernelIssuedProofDigest(computeKnowledgeVerificationProofCanonicalDigest(proof))
}

export interface ProvenanceValidationOptions {
  verificationProofs?: Readonly<Record<string, KnowledgeVerificationProof>>
  unverifiedHypothesisIds?: ReadonlySet<string>
  knownExternalHypothesisIds?: ReadonlySet<string>
  registeredLocalProvenanceIds?: ReadonlySet<string>
  requireStrictLocalRegistry?: boolean
  revokedProofIds?: ReadonlySet<string>
  revokedTimelineEpochs?: ReadonlySet<number>
  trustedDispatchReceiptRefs?: ReadonlySet<string>
  trustedEvidenceRefs?: ReadonlySet<string>
  trustedRequestIds?: ReadonlySet<string>
  kernelRequestRegistry?: ReadonlyMap<string, ImmutableKernelRequestRecord>
  resolvedGoalIds?: ReadonlySet<string>
  requireTrustedVerificationSets?: boolean
  requireKernelIssuedProof?: boolean
  requireSealedDiskAttestation?: boolean
  diskAttestation?: PersistentMemoryDiskAttestation
  persistentMemoryVerifier?: TrustedPersistentStoreVerifier
  expectedKnowledgeBinding?: {
    knowledgeKind: CertifiedKnowledgeKind
    stableKey: string
    contentSemanticDigest: string
    contentVersion?: number
  }
  expectedDomainId?: string
  expectedTimelineId?: string
  runPolicy?: RunPolicy
  /**
   * Defaults to `false` (`M13-1-R3 P0-03`): missing `provenance` is rejected on all live
   * session writes, merges, saves, and hydrations. Only explicit pre-M13 disk migration sets this.
   */
  allowLegacyMissingProvenance?: boolean
}

function normalizeExternalHypothesisId(raw: string): string {
  return raw.trim().replace(EXTERNAL_ANCESTOR_PREFIX_RE, '').trim()
}

export function isValidKnowledgeVerificationProof(
  proof: KnowledgeVerificationProof | undefined,
  options?: Pick<
    ProvenanceValidationOptions,
    | 'revokedProofIds'
    | 'revokedTimelineEpochs'
    | 'trustedDispatchReceiptRefs'
    | 'trustedEvidenceRefs'
    | 'trustedRequestIds'
    | 'kernelRequestRegistry'
    | 'resolvedGoalIds'
    | 'requireTrustedVerificationSets'
    | 'requireKernelIssuedProof'
    | 'requireSealedDiskAttestation'
    | 'diskAttestation'
    | 'persistentMemoryVerifier'
    | 'expectedDomainId'
    | 'expectedTimelineId'
    | 'runPolicy'
  >,
): proof is KnowledgeVerificationProof {
  if (!proof)
    return false
  if (options?.runPolicy?.epistemic?.persistVerifiedKnowledge === false)
    return false
  if (proof.attributionAccepted !== true || proof.blockedObstacleResolved !== true)
    return false
  if (proof.rejectionReason || proof.confounderDetected === true)
    return false
  if (
    !proof.proofId?.trim()
    || !proof.hypothesisId?.trim()
    || !proof.requestId?.trim()
    || !proof.incidentId?.trim()
    || !proof.blockedGoalId?.trim()
    || !proof.timelineId?.trim()
  ) {
    return false
  }
  if (
    options?.expectedDomainId
    && proof.domainId !== undefined
    && proof.domainId.trim() !== options.expectedDomainId.trim()
  ) {
    return false
  }
  if (
    options?.expectedTimelineId
    && proof.timelineId.trim() !== options.expectedTimelineId.trim()
  ) {
    return false
  }
  if (
    options?.requireTrustedVerificationSets
    && (!options.trustedDispatchReceiptRefs || !options.trustedEvidenceRefs || !options.resolvedGoalIds)
  ) {
    return false
  }
  if (options?.trustedRequestIds && !options.trustedRequestIds.has(proof.requestId.trim()))
    return false
  if (options?.kernelRequestRegistry) {
    const reqRecord = options.kernelRequestRegistry.get(proof.requestId.trim())
    if (
      !reqRecord
      || reqRecord.incidentId !== proof.incidentId.trim()
      || reqRecord.blockedGoalId !== proof.blockedGoalId.trim()
      || !proof.blockedGoalInstanceId?.trim()
      || reqRecord.blockedGoalInstanceId !== proof.blockedGoalInstanceId.trim()
      || reqRecord.timelineId !== proof.timelineId.trim()
      || reqRecord.timelineEpoch !== proof.timelineEpoch
    ) {
      return false
    }
  }
  if (options?.requireSealedDiskAttestation) {
    const digest = computeKnowledgeVerificationProofCanonicalDigest(proof)
    if (!isProofDigestAttestedBySealedCredential(digest, options.diskAttestation, options.expectedDomainId ?? proof.domainId, options.persistentMemoryVerifier))
      return false
  }
  if (options?.requireKernelIssuedProof) {
    const digest = computeKnowledgeVerificationProofCanonicalDigest(proof)
    const attestedBySealedStore = isProofDigestAttestedBySealedCredential(
      digest,
      options.diskAttestation,
      options.expectedDomainId ?? proof.domainId,
      options.persistentMemoryVerifier,
    )
    if (!isKernelIssuedProofDigest(digest) && !attestedBySealedStore)
      return false
  }
  const cleanDispatchRefs = proof.dispatchReceiptRefs.map(r => r.trim()).filter(Boolean)
  const cleanBeforeRefs = proof.beforeEvidenceRefs.map(r => r.trim()).filter(Boolean)
  const cleanAfterRefs = proof.afterEvidenceRefs.map(r => r.trim()).filter(Boolean)
  if (
    cleanDispatchRefs.length === 0
    || cleanDispatchRefs.length !== proof.dispatchReceiptRefs.length
    || cleanBeforeRefs.length === 0
    || cleanBeforeRefs.length !== proof.beforeEvidenceRefs.length
    || cleanAfterRefs.length === 0
    || cleanAfterRefs.length !== proof.afterEvidenceRefs.length
    || proof.matchedSignals.length === 0
  ) {
    return false
  }
  const beforeSet = new Set(cleanBeforeRefs)
  const afterSet = new Set(cleanAfterRefs)
  const hasDistinctPostEvidence = cleanAfterRefs.some(r => !beforeSet.has(r)) || beforeSet.size !== afterSet.size
  if (!hasDistinctPostEvidence)
    return false

  if (options?.trustedDispatchReceiptRefs && !cleanDispatchRefs.every(r => options.trustedDispatchReceiptRefs!.has(r)))
    return false
  if (options?.trustedEvidenceRefs) {
    if (!cleanBeforeRefs.every(r => options.trustedEvidenceRefs!.has(r)))
      return false
    if (!cleanAfterRefs.every(r => options.trustedEvidenceRefs!.has(r)))
      return false
  }
  if (options?.resolvedGoalIds && !options.resolvedGoalIds.has(proof.blockedGoalId.trim()))
    return false

  if (!proof.matchedSignals.every(isStrongObservableSignal))
    return false
  if (!proof.recoveryEventId?.trim() && !proof.verifiedMilestoneId?.trim())
    return false
  if (options?.revokedProofIds?.has(proof.proofId.trim()))
    return false
  if (
    options?.revokedTimelineEpochs?.has(proof.timelineEpoch)
    && proof.crossWorldlineVerified !== true
  ) {
    return false
  }
  return true
}

/**
 * Validates EVERY entry in a `verificationProofs` registry (`M13-1-R5 P0-02 C`),
 * including unreferenced proofs, so forged/unattested proofs mixed into the registry
 * are unconditionally rejected across `save()`, `load()`, `merge`, and `hydration`.
 */
export function areAllVerificationProofsInRegistryValid(
  proofs: Readonly<Record<string, KnowledgeVerificationProof>> | undefined,
  options?: Parameters<typeof isValidKnowledgeVerificationProof>[1],
): boolean {
  if (!proofs)
    return true
  for (const [pid, proof] of Object.entries(proofs)) {
    if (!proof || proof.proofId.trim() !== pid.trim())
      return false
    if (!isValidKnowledgeVerificationProof(proof, options))
      return false
  }
  return true
}

/**
 * Fail-closed Layer C persistence lineage guard (`M13-1-R2 P0-02` & `P0-03`):
 * - Missing `provenance` defaults to `false` unless `allowLegacyMissingProvenance === true`.
 * - `origin === 'external_hypothesis'` or any unknown origin is unconditionally blocked.
 * - Any external ancestor in `derivedFrom` OR `origin === 'verified_external_learning'` requires:
 *   1. A present `verificationProofs` registry;
 *   2. Non-empty `verificationProofIds` and non-empty external `derivedFrom` ancestors;
 *   3. Every referenced `proofId` passing strict 9-condition `isValidKnowledgeVerificationProof`
 *      (including worldline revocation checks);
 *   4. Per-ancestor binding: EVERY external ancestor ID in `derivedFrom` MUST NOT be in
 *      `unverifiedHypothesisIds` and MUST match `proof.hypothesisId` on at least one valid
 *      referenced proof (blocking `hyp-unverified-B` from borrowing `proof-verified-A`!).
 */
export function isProvenanceEligibleForPersistence(
  provenance: KnowledgeProvenance | undefined,
  options?: ProvenanceValidationOptions,
): boolean {
  if (!provenance)
    return options?.allowLegacyMissingProvenance === true
  if (provenance.ancestorOverflow === true)
    return false

  if (
    provenance.origin !== 'game_observation'
    && provenance.origin !== 'local_inference'
    && provenance.origin !== 'verified_external_learning'
  ) {
    return false
  }

  const cleanDerived = provenance.derivedFrom.map(a => a.trim()).filter(Boolean)
  if (cleanDerived.length === 0)
    return false

  const cleanProofIds = provenance.verificationProofIds
    .map(id => id.trim())
    .filter(id => id.length > 0)

  const externalAncestorIds: string[] = []
  for (const rawExt of provenance.externalAncestorIds ?? []) {
    const canonExt = normalizeExternalHypothesisId(rawExt)
    if (canonExt && !externalAncestorIds.includes(canonExt))
      externalAncestorIds.push(canonExt)
  }
  for (const rawAnc of provenance.derivedFrom) {
    const trimmed = rawAnc.trim()
    if (!trimmed)
      continue
    const canonHypId = normalizeExternalHypothesisId(trimmed)
    const isExternal = EXTERNAL_ANCESTOR_TOKEN_RE.test(trimmed)
      || Boolean(options?.unverifiedHypothesisIds?.has(trimmed))
      || Boolean(options?.unverifiedHypothesisIds?.has(canonHypId))
      || Boolean(options?.knownExternalHypothesisIds?.has(trimmed))
      || Boolean(options?.knownExternalHypothesisIds?.has(canonHypId))
    if (isExternal && canonHypId && !externalAncestorIds.includes(canonHypId)) {
      externalAncestorIds.push(canonHypId)
    }
    else if (
      !isKnownLocalAncestorToken(
        trimmed,
        options?.requireStrictLocalRegistry
          ? (options.registeredLocalProvenanceIds ?? new Set<string>())
          : options?.registeredLocalProvenanceIds,
      )
      && canonHypId
      && !externalAncestorIds.includes(canonHypId)
    ) {
      // `M13-1-R3 P0-02B`: Default-deny unknown-origin ancestors across ALL origins (`game_observation`,
      // `local_inference`, and `verified_external_learning`): any non-local ancestor token (e.g. `hyp.B`
      // or `ext_candidate_7`) is treated as an external ancestor requiring its own valid proof!
      externalAncestorIds.push(canonHypId)
    }
  }

  const expectedBinding = options?.expectedKnowledgeBinding
  if (
    expectedBinding
    && provenance.contentSemanticDigest !== undefined
    && provenance.contentSemanticDigest.trim() !== expectedBinding.contentSemanticDigest.trim()
  ) {
    return false
  }

  const requiresVerifiedProof = provenance.origin === 'verified_external_learning' || externalAncestorIds.length > 0
  if (!requiresVerifiedProof)
    return true

  if (cleanProofIds.length === 0 || externalAncestorIds.length === 0)
    return false

  const proofRegistry = options?.verificationProofs
  if (!proofRegistry)
    return false

  const validatedProofs: KnowledgeVerificationProof[] = []
  for (const pid of cleanProofIds) {
    const proof = proofRegistry[pid]
    if (!isValidKnowledgeVerificationProof(proof, options))
      return false
    if (
      provenance.requiresFreshVerificationFromStep !== undefined
      && (proof.verifiedAtStep ?? -1) < provenance.requiresFreshVerificationFromStep
    ) {
      return false
    }
    if (expectedBinding) {
      const ck = proof.certifiedKnowledge
      if (
        !ck
        || ck.knowledgeKind !== expectedBinding.knowledgeKind
        || ck.stableKey.trim() !== expectedBinding.stableKey.trim()
        || ck.contentSemanticDigest.trim() !== expectedBinding.contentSemanticDigest.trim()
        || (expectedBinding.contentVersion !== undefined && ck.contentVersion !== expectedBinding.contentVersion)
      ) {
        return false
      }
    }
    validatedProofs.push(proof)
  }

  const provenHypothesisIds = new Set(validatedProofs.map(p => normalizeExternalHypothesisId(p.hypothesisId)))
  const ancestorSet = new Set(externalAncestorIds)

  // Every external ancestor MUST be proven by its own matching `proof.hypothesisId` and not remain unverified
  for (const extAnc of externalAncestorIds) {
    if (options?.unverifiedHypothesisIds?.has(extAnc))
      return false
    if (!provenHypothesisIds.has(extAnc))
      return false
  }

  // Every attached proof MUST correspond to an actual declared external ancestor
  for (const proof of validatedProofs) {
    const proofHyp = normalizeExternalHypothesisId(proof.hypothesisId)
    if (!ancestorSet.has(proofHyp))
      return false
  }

  return true
}

/**
 * Propagates `KnowledgeProvenance` when deriving child rules/facts/skills from parent items (`M13-1-R2 P0-03`),
 * preserving external ancestor IDs and proof bindings without washing out unverified external lineage.
 */
export function deriveChildKnowledgeProvenance(
  parents: ReadonlyArray<{ id: string, provenance?: KnowledgeProvenance }>,
  defaultOrigin: 'game_observation' | 'local_inference' = 'local_inference',
  options?: Pick<ProvenanceValidationOptions, 'verificationProofs' | 'unverifiedHypothesisIds' | 'knownExternalHypothesisIds' | 'revokedProofIds' | 'revokedTimelineEpochs'>,
): KnowledgeProvenance {
  const derivedFrom: string[] = []
  const proofIds: string[] = []
  const externalAncestorIds: string[] = []
  let hasUnverifiedExternal = false
  let hasVerifiedExternal = false
  let ancestorOverflow = false

  for (const parent of parents) {
    const cleanId = parent.id.trim()
    const p = parent.provenance
    if (p?.ancestorOverflow)
      ancestorOverflow = true
    const parentIsPureLocal = Boolean(
      p
      && !p.ancestorOverflow
      && (p.origin === 'game_observation' || p.origin === 'local_inference')
      && (p.externalAncestorIds?.length ?? 0) === 0
      && p.derivedFrom.length > 0
      && p.derivedFrom.every(anc =>
        KNOWN_LOCAL_ANCESTOR_TOKEN_RE.test(anc.trim())
        && !options?.knownExternalHypothesisIds?.has(anc.trim())
        && !options?.unverifiedHypothesisIds?.has(anc.trim()),
      ),
    )
    if (cleanId) {
      const normalizedParentRef = parentIsPureLocal
        ? (KNOWN_LOCAL_ANCESTOR_TOKEN_RE.test(cleanId) ? cleanId : `local_parent:${cleanId}`)
        : cleanId
      if (!derivedFrom.includes(normalizedParentRef))
        derivedFrom.push(normalizedParentRef)
    }
    if (!p) {
      // `M13-1-R3 P0-02` & `P0-03`: Fail-closed when deriving from a parent lacking provenance!
      hasUnverifiedExternal = true
      if (cleanId && !KNOWN_LOCAL_ANCESTOR_TOKEN_RE.test(cleanId)) {
        const normClean = normalizeExternalHypothesisId(cleanId)
        if (normClean && !externalAncestorIds.includes(normClean))
          externalAncestorIds.push(normClean)
      }
      continue
    }
    for (const extId of p.externalAncestorIds ?? []) {
      const normExt = normalizeExternalHypothesisId(extId)
      if (normExt && !externalAncestorIds.includes(normExt))
        externalAncestorIds.push(normExt)
    }
    for (const anc of p.derivedFrom) {
      if (anc && !derivedFrom.includes(anc))
        derivedFrom.push(anc)
      const trimmedAnc = anc.trim()
      const normAnc = normalizeExternalHypothesisId(trimmedAnc)
      if (
        normAnc
        && (EXTERNAL_ANCESTOR_TOKEN_RE.test(trimmedAnc)
          || options?.knownExternalHypothesisIds?.has(trimmedAnc)
          || options?.knownExternalHypothesisIds?.has(normAnc)
          || options?.unverifiedHypothesisIds?.has(trimmedAnc)
          || options?.unverifiedHypothesisIds?.has(normAnc))
        && !externalAncestorIds.includes(normAnc)
      ) {
        externalAncestorIds.push(normAnc)
      }
    }
    for (const pid of p.verificationProofIds) {
      if (pid && !proofIds.includes(pid))
        proofIds.push(pid)
    }
    if (p.origin === 'external_hypothesis') {
      hasUnverifiedExternal = true
    }
    else if (p.origin === 'verified_external_learning') {
      if (options?.verificationProofs && !isProvenanceEligibleForPersistence(p, options))
        hasUnverifiedExternal = true
      else
        hasVerifiedExternal = true
    }
    else if ((p.externalAncestorIds?.length ?? 0) > 0 || p.derivedFrom.some(anc => !KNOWN_LOCAL_ANCESTOR_TOKEN_RE.test(anc.trim()))) {
      if (!options?.verificationProofs || !isProvenanceEligibleForPersistence(p, options))
        hasUnverifiedExternal = true
      else
        hasVerifiedExternal = true
    }
  }

  const overflowed = ancestorOverflow
    || derivedFrom.length > 32
    || externalAncestorIds.length > 32
    || proofIds.length > 32
  if (overflowed || hasUnverifiedExternal) {
    return {
      origin: 'external_hypothesis',
      derivedFrom: derivedFrom.slice(0, 32),
      verificationProofIds: [],
      ...(externalAncestorIds.length > 0 ? { externalAncestorIds: externalAncestorIds.slice(0, 32) } : {}),
      ...(overflowed ? { ancestorOverflow: true } : {}),
    }
  }
  if (hasVerifiedExternal) {
    return {
      origin: 'verified_external_learning',
      derivedFrom,
      verificationProofIds: proofIds,
      ...(externalAncestorIds.length > 0 ? { externalAncestorIds } : {}),
    }
  }
  return {
    origin: defaultOrigin,
    derivedFrom,
    verificationProofIds: proofIds,
  }
}

export function provenanceHasExternalLineage(
  provenance?: KnowledgeProvenance,
  knownExternalHypothesisIds?: ReadonlySet<string>,
  unverifiedHypothesisIds?: ReadonlySet<string>,
): boolean {
  if (!provenance)
    return false
  if (provenance.ancestorOverflow === true)
    return true
  if (provenance.origin === 'external_hypothesis' || provenance.origin === 'verified_external_learning')
    return true
  if ((provenance.externalAncestorIds?.length ?? 0) > 0)
    return true
  return provenance.derivedFrom.some((raw) => {
    const trimmed = raw.trim()
    if (!trimmed)
      return false
    const canon = normalizeExternalHypothesisId(trimmed)
    return EXTERNAL_ANCESTOR_TOKEN_RE.test(trimmed)
      || Boolean(knownExternalHypothesisIds?.has(trimmed) || knownExternalHypothesisIds?.has(canon))
      || Boolean(unverifiedHypothesisIds?.has(trimmed) || unverifiedHypothesisIds?.has(canon))
      || !KNOWN_LOCAL_ANCESTOR_TOKEN_RE.test(trimmed)
  })
}

/**
 * Sticky lineage merger for same-key / deduplicated memory updates (`M13-1-R4 P0-02 ③` & `P0-03`):
 * - When `options?.semanticChanged === true` and `incoming` provenance is missing:
 *   - Never inherits `existing`'s trusted provenance onto overwritten semantic content (`undefined` if local;
 *     unverified `external_hypothesis` with stripped proofs if `existing` carried external lineage!).
 * - When `derivedFrom`, `verificationProofIds`, or `externalAncestorIds` exceeds 32 entries, marks
 *   `ancestorOverflow: true` (`external_hypothesis`) so persistence fails closed instead of truncating ancestors!
 */
export function mergeKnowledgeProvenance(
  incoming?: KnowledgeProvenance,
  existing?: KnowledgeProvenance,
  options?: {
    semanticChanged?: boolean
    contentSemanticDigest?: string
    updatedAtStep?: number
    verificationReceiptId?: string
    usageReceiptId?: string
    writeSeq?: number
  },
): KnowledgeProvenance | undefined {
  const freshFloor = options?.semanticChanged
    ? Math.max(
        options.updatedAtStep ?? 1,
        existing?.requiresFreshVerificationFromStep ?? 0,
        incoming?.requiresFreshVerificationFromStep ?? 0,
      )
    : (incoming?.requiresFreshVerificationFromStep ?? existing?.requiresFreshVerificationFromStep)
  const resolvedDigest = options?.contentSemanticDigest ?? incoming?.contentSemanticDigest ?? (options?.semanticChanged ? undefined : existing?.contentSemanticDigest)
  const resolvedVersion = options?.semanticChanged
    ? Math.max(existing?.contentVersion ?? 1, incoming?.contentVersion ?? 1) + 1
    : (incoming?.contentVersion ?? existing?.contentVersion ?? (resolvedDigest ? 1 : undefined))
  const resolvedWriteSeq = options?.writeSeq ?? incoming?.writeSeq ?? existing?.writeSeq
  const mergedReceipts = options?.semanticChanged
    ? [...new Set([
        ...(incoming?.verificationReceiptIds ?? []),
        ...(options?.verificationReceiptId ? [options.verificationReceiptId] : []),
      ].map(s => s.trim()).filter(Boolean))].slice(0, 256)
    : [...new Set([
        ...(existing?.verificationReceiptIds ?? []),
        ...(incoming?.verificationReceiptIds ?? []),
        ...(options?.verificationReceiptId ? [options.verificationReceiptId] : []),
      ].map(s => s.trim()).filter(Boolean))].slice(0, 256)
  const mergedUsageReceipts = options?.semanticChanged
    ? [...new Set([
        ...(incoming?.usageReceiptIds ?? []),
        ...(options?.usageReceiptId ? [options.usageReceiptId] : []),
      ].map(s => s.trim()).filter(Boolean))].slice(0, 256)
    : [...new Set([
        ...(existing?.usageReceiptIds ?? []),
        ...(incoming?.usageReceiptIds ?? []),
        ...(options?.usageReceiptId ? [options.usageReceiptId] : []),
      ].map(s => s.trim()).filter(Boolean))].slice(0, 256)

  if (!incoming) {
    if (options?.semanticChanged) {
      if (provenanceHasExternalLineage(existing)) {
        const existingOverflow = Boolean(
          existing!.ancestorOverflow
          || existing!.derivedFrom.length > 32
          || existing!.verificationProofIds.length > 32
          || (existing!.externalAncestorIds?.length ?? 0) > 32,
        )
        return {
          origin: 'external_hypothesis',
          derivedFrom: existing!.derivedFrom.slice(0, 32),
          verificationProofIds: [],
          ...(existing!.externalAncestorIds?.length ? { externalAncestorIds: existing!.externalAncestorIds.slice(0, 32) } : {}),
          ...(existingOverflow ? { ancestorOverflow: true } : {}),
          ...(resolvedDigest ? { contentSemanticDigest: resolvedDigest } : {}),
          ...(resolvedVersion !== undefined ? { contentVersion: resolvedVersion } : {}),
          ...(freshFloor !== undefined ? { requiresFreshVerificationFromStep: freshFloor } : {}),
        }
      }
      return undefined
    }
    return existing
  }
  if (!existing) {
    if (
      incoming.ancestorOverflow
      || incoming.derivedFrom.length > 32
      || incoming.verificationProofIds.length > 32
      || (incoming.externalAncestorIds?.length ?? 0) > 32
    ) {
      return {
        origin: 'external_hypothesis',
        derivedFrom: incoming.derivedFrom.slice(0, 32),
        verificationProofIds: [],
        ...(incoming.externalAncestorIds?.length ? { externalAncestorIds: incoming.externalAncestorIds.slice(0, 32) } : {}),
        ancestorOverflow: true,
        ...(resolvedDigest ? { contentSemanticDigest: resolvedDigest } : {}),
        ...(resolvedVersion !== undefined ? { contentVersion: resolvedVersion } : {}),
        ...(freshFloor !== undefined ? { requiresFreshVerificationFromStep: freshFloor } : {}),
      }
    }
    if (
      (resolvedDigest && incoming.contentSemanticDigest !== resolvedDigest)
      || (resolvedVersion !== undefined && incoming.contentVersion !== resolvedVersion)
      || (resolvedWriteSeq !== undefined && incoming.writeSeq !== resolvedWriteSeq)
      || mergedReceipts.length > 0
      || mergedUsageReceipts.length > 0
    ) {
      return {
        ...incoming,
        ...(resolvedDigest ? { contentSemanticDigest: resolvedDigest } : {}),
        ...(resolvedVersion !== undefined ? { contentVersion: resolvedVersion } : {}),
        ...(resolvedWriteSeq !== undefined ? { writeSeq: resolvedWriteSeq } : {}),
        ...(mergedReceipts.length > 0 ? { verificationReceiptIds: mergedReceipts } : {}),
        ...(mergedUsageReceipts.length > 0 ? { usageReceiptIds: mergedUsageReceipts } : {}),
      }
    }
    return incoming
  }

  const rawDerived = [...new Set([...existing.derivedFrom, ...incoming.derivedFrom])]
  // `M13-1-R6/R7 P0-03`: When `semanticChanged === true`, UNCONDITIONALLY strip ALL historical/incoming proofs (`[]`)
  // and increment `contentVersion`!
  const rawProofs = options?.semanticChanged
    ? []
    : [...new Set([...existing.verificationProofIds, ...incoming.verificationProofIds])]
  const rawExtAncestors = [...new Set([...(existing.externalAncestorIds ?? []), ...(incoming.externalAncestorIds ?? [])])]
  const overflowed = Boolean(
    existing.ancestorOverflow
    || incoming.ancestorOverflow
    || rawDerived.length > 32
    || rawProofs.length > 32
    || rawExtAncestors.length > 32,
  )
  const mergedDerived = rawDerived.slice(0, 32)
  const mergedProofs = overflowed ? [] : rawProofs.slice(0, 32)
  const mergedExtAncestors = rawExtAncestors.slice(0, 32)
  const hasAnyExternalLineage = Boolean(
    mergedExtAncestors.length > 0
    || provenanceHasExternalLineage(existing)
    || provenanceHasExternalLineage(incoming),
  )
  const isUnverifiedExternalResult = Boolean(
    overflowed || incoming.origin === 'external_hypothesis' || (options?.semanticChanged && hasAnyExternalLineage),
  )
  const versionFields = {
    ...(resolvedDigest ? { contentSemanticDigest: resolvedDigest } : {}),
    ...(resolvedVersion !== undefined ? { contentVersion: resolvedVersion } : {}),
    ...(freshFloor !== undefined && hasAnyExternalLineage ? { requiresFreshVerificationFromStep: freshFloor } : {}),
    ...(resolvedWriteSeq !== undefined ? { writeSeq: resolvedWriteSeq } : {}),
    ...(mergedReceipts.length > 0 && !isUnverifiedExternalResult ? { verificationReceiptIds: mergedReceipts } : {}),
    ...(mergedUsageReceipts.length > 0 ? { usageReceiptIds: mergedUsageReceipts } : {}),
  }

  if (isUnverifiedExternalResult) {
    return {
      origin: 'external_hypothesis',
      derivedFrom: mergedDerived,
      verificationProofIds: [],
      ...(mergedExtAncestors.length > 0 ? { externalAncestorIds: mergedExtAncestors } : {}),
      ...(overflowed ? { ancestorOverflow: true } : {}),
      ...versionFields,
    }
  }
  if (existing.origin === 'external_hypothesis') {
    const upgraded = incoming.origin === 'verified_external_learning' && mergedProofs.length > 0
    return {
      origin: upgraded ? 'verified_external_learning' : 'external_hypothesis',
      derivedFrom: mergedDerived,
      verificationProofIds: mergedProofs,
      ...(mergedExtAncestors.length > 0 ? { externalAncestorIds: mergedExtAncestors } : {}),
      ...versionFields,
    }
  }
  const effectiveOrigin = (
    incoming.origin === 'verified_external_learning'
    || existing.origin === 'verified_external_learning'
    || hasAnyExternalLineage
  )
    ? (mergedProofs.length > 0 ? 'verified_external_learning' : 'external_hypothesis')
    : incoming.origin
  return {
    origin: effectiveOrigin,
    derivedFrom: mergedDerived,
    verificationProofIds: mergedProofs,
    ...(mergedExtAncestors.length > 0 ? { externalAncestorIds: mergedExtAncestors } : {}),
    ...versionFields,
  }
}

export interface CampaignGoalNode {
  goalId: string
  parentId?: string
  preemptionInstanceId?: string
  level: CampaignGoalLevel
  title: string
  status: CampaignGoalStatus
  objectiveSpec?: ObjectiveNodeSpec
  linkedLeadIds?: string[]
  originalPriority?: number
  frontierFingerprint?: string
  requireReturnToFrontier?: boolean
  resumePredicates?: SemanticPredicate[]
  prerequisiteGoalIds: string[]
  successSignals: ObservableSignal[]
  falsificationSignals: ObservableSignal[]
  evidenceRefs: string[]
  activeStepsSpent: number
  maxActiveStepsBudget?: number
  lastVerifiedProgressStep: number
}

export const CampaignGoalNodeSchema = v.object({
  goalId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  parentId: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(96))),
  preemptionInstanceId: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(96))),
  level: v.picklist(['campaign', 'milestone', 'mission', 'tactical']),
  title: v.pipe(v.string(), v.minLength(1), v.maxLength(220)),
  status: v.picklist([
    'hypothesized',
    'ready',
    'active',
    'suspended',
    'blocked',
    'verified',
    'invalidated',
  ]),
  objectiveSpec: v.optional(ObjectiveNodeSpecSchema),
  linkedLeadIds: v.optional(v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(96))), v.maxLength(32))),
  originalPriority: v.optional(v.number()),
  frontierFingerprint: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(160))),
  requireReturnToFrontier: v.optional(v.boolean()),
  resumePredicates: v.optional(v.pipe(v.array(SemanticPredicateSchema), v.maxLength(16))),
  prerequisiteGoalIds: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(96))), v.maxLength(32)),
  successSignals: v.pipe(v.array(ObservableSignalSchema), v.maxLength(16)),
  falsificationSignals: v.pipe(v.array(ObservableSignalSchema), v.maxLength(16)),
  evidenceRefs: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(160))), v.maxLength(64)),
  activeStepsSpent: v.pipe(v.number(), v.integer(), v.minValue(0)),
  maxActiveStepsBudget: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(10_000))),
  lastVerifiedProgressStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
})

/**
 * Clock 1 (`CampaignBudgetState`): Cumulative campaign-wide action, LLM, tool, and external
 * epistemic expenditure. Monotonic across save/load restores — restoring an earlier checkpoint
 * NEVER refunds spent campaign budget.
 */
export interface CampaignBudgetState {
  maxActions: number
  actionsSpent: number
  llmCallsSpent: number
  toolCallsSpent: number
  externalRequestsSpent: number
  wallTimeMsSpent: number
}

export const CampaignBudgetStateSchema = v.object({
  maxActions: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(1_000_000)),
  actionsSpent: v.pipe(v.number(), v.integer(), v.minValue(0)),
  llmCallsSpent: v.pipe(v.number(), v.integer(), v.minValue(0)),
  toolCallsSpent: v.pipe(v.number(), v.integer(), v.minValue(0)),
  externalRequestsSpent: v.pipe(v.number(), v.integer(), v.minValue(0)),
  wallTimeMsSpent: v.pipe(v.number(), v.minValue(0)),
})

/**
 * Clock 2 (`ActiveObjectiveBudgetState`): Counts ONLY steps where the objective is `'active'`.
 * Frozen at zero consumption while `'suspended'`, and rolled back with worldline checkpoints.
 */
export interface ActiveObjectiveBudgetState {
  objectiveId: string
  baseMaxActiveSteps: number
  effectiveMaxActiveSteps: number
  activeStepsSpent: number
  leaseExtensionsCount: number
}

export const ActiveObjectiveBudgetStateSchema = v.object({
  objectiveId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  baseMaxActiveSteps: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(10_000)),
  effectiveMaxActiveSteps: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(10_000)),
  activeStepsSpent: v.pipe(v.number(), v.integer(), v.minValue(0)),
  leaseExtensionsCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
})

/**
 * Clock 3 (`ProgressLeaseState`): Tracks verified forward progress toward a target (e.g.
 * strictly decreasing directed remaining route cost `d_t < d_best` across verified waypoints).
 */
export interface ProgressLeaseState {
  objectiveId: string
  targetFingerprint: string
  leaseScopeKey?: string
  leaseHorizonSteps: number
  leaseExtensionSteps: number
  stepsSinceLastRenewal: number
  bestRemainingDistance?: number
  verifiedWaypointKeys: string[]
  lastRenewedAtStep: number
  stalled: boolean
}

export const ProgressLeaseStateSchema = v.object({
  objectiveId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  targetFingerprint: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  leaseScopeKey: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(160))),
  leaseHorizonSteps: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(200)),
  leaseExtensionSteps: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(200)),
  stepsSinceLastRenewal: v.pipe(v.number(), v.integer(), v.minValue(0)),
  bestRemainingDistance: v.optional(v.pipe(v.number(), v.minValue(0))),
  verifiedWaypointKeys: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(160))), v.maxLength(256)),
  lastRenewedAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
  stalled: v.boolean(),
})

export interface SuspendedFrontierBookmark {
  bookmarkId: string
  campaignId: string
  timelineId?: string
  timelineEpoch: number
  parentGoalId: string
  suspendedObjectiveId: string
  suspendedLayer?: 'terminal_recovery' | 'emergency_survival' | 'locked_logistics' | 'hypothesis_verification' | 'resume_bookmark' | 'standard_p0_p1_p2'
  preemptingObjectiveId: string
  preemptingInstanceId: string
  linkedLeadIds: string[]
  originalPriority?: number
  frontierFingerprint: string
  requireReturnToFrontier?: boolean
  requiresRelocalization?: boolean
  invalidated?: boolean
  resumePredicates: SemanticPredicate[]
  remainingActiveBudget: number
  savedLease?: ProgressLeaseState
  progressEvidenceRefs: string[]
  suspendedAtStep: number
  reason: string
}

export const SuspendedFrontierBookmarkSchema = v.object({
  bookmarkId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  campaignId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  timelineId: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(160))),
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  parentGoalId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  suspendedObjectiveId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  suspendedLayer: v.optional(v.picklist([
    'terminal_recovery',
    'emergency_survival',
    'locked_logistics',
    'hypothesis_verification',
    'resume_bookmark',
    'standard_p0_p1_p2',
  ])),
  preemptingObjectiveId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  preemptingInstanceId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  linkedLeadIds: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(96))), v.maxLength(32)),
  originalPriority: v.optional(v.number()),
  frontierFingerprint: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  requireReturnToFrontier: v.optional(v.boolean()),
  requiresRelocalization: v.optional(v.boolean()),
  invalidated: v.optional(v.boolean()),
  resumePredicates: v.pipe(v.array(SemanticPredicateSchema), v.maxLength(16)),
  remainingActiveBudget: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(10_000)),
  savedLease: v.optional(ProgressLeaseStateSchema),
  progressEvidenceRefs: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(160))), v.maxLength(64)),
  suspendedAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
  reason: v.pipe(v.string(), v.minLength(1), v.maxLength(240)),
})

export interface MilestoneTombstone {
  semanticKey: string
  milestoneId: string
  scope: 'timeline' | 'campaign'
  timelineEpoch: number
  subjectFingerprint: string
  effectFingerprint: string
  subjectSceneKey?: string
  subjectEntityId?: string
  prereqStateVersion: string
  baselineOptionSignatures: string[]
  baselineOptionsKnown?: boolean
  associatedActionSignatures?: string[]
  verifiedAtStep: number
  evidenceRefs: string[]
  reactivationConditions: ObservableSignal[]
}

export const MilestoneTombstoneSchema = v.object({
  semanticKey: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  milestoneId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  scope: v.picklist(['timeline', 'campaign']),
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  subjectFingerprint: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  effectFingerprint: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  subjectSceneKey: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(160))),
  subjectEntityId: v.optional(v.pipe(v.string(), v.minLength(1), v.maxLength(160))),
  prereqStateVersion: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  baselineOptionSignatures: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(120))), v.maxLength(48)),
  baselineOptionsKnown: v.optional(v.boolean()),
  associatedActionSignatures: v.optional(v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(160))), v.maxLength(32))),
  verifiedAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
  evidenceRefs: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(160))), v.maxLength(64)),
  reactivationConditions: v.pipe(v.array(ObservableSignalSchema), v.maxLength(16)),
})

export interface CampaignResourceChannelSnapshot {
  channelId: string
  ownerKey: string
  role: 'survival' | 'action' | 'stock'
  unitKey: string
  estimate?: {
    lower: number
    upper: number
    capacity?: number
    confidence: number
  }
  refreshScope: 'turn' | 'encounter' | 'location' | 'campaign' | 'unknown'
  depletionEffect: 'terminal_risk' | 'action_disabled' | 'reduced_options' | 'unknown'
  evidenceRefs: string[]
  lastObservedAt: number
}

export const CampaignResourceChannelSnapshotSchema = v.object({
  channelId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  ownerKey: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  role: v.picklist(['survival', 'action', 'stock']),
  unitKey: v.pipe(v.string(), v.minLength(1), v.maxLength(48)),
  estimate: v.optional(v.object({
    lower: v.number(),
    upper: v.number(),
    capacity: v.optional(v.number()),
    confidence: v.pipe(v.number(), v.minValue(0), v.maxValue(1)),
  })),
  refreshScope: v.picklist(['turn', 'encounter', 'location', 'campaign', 'unknown']),
  depletionEffect: v.picklist(['terminal_risk', 'action_disabled', 'reduced_options', 'unknown']),
  evidenceRefs: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(160))), v.maxLength(32)),
  lastObservedAt: v.pipe(v.number(), v.integer(), v.minValue(0)),
})

export interface VerifiedProgressMilestone {
  milestoneKey: string
  kind: 'capability' | 'passage_unlocked' | 'obstacle_cleared' | 'chapter_milestone'
  summary: string
  verifiedAtStep: number
  timelineEpoch: number
  evidenceRefs: string[]
}

export const VerifiedProgressMilestoneSchema = v.object({
  milestoneKey: v.pipe(v.string(), v.minLength(1), v.maxLength(120)),
  kind: v.picklist(['capability', 'passage_unlocked', 'obstacle_cleared', 'chapter_milestone']),
  summary: v.pipe(v.string(), v.minLength(1), v.maxLength(240)),
  verifiedAtStep: v.pipe(v.number(), v.integer(), v.minValue(0)),
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  evidenceRefs: v.pipe(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(160))), v.maxLength(32)),
})

export interface CampaignCheckpointBundle {
  schemaVersion: 'campaign-checkpoint.v1'
  campaignId: string
  checkpointId: string
  timelineEpoch: number
  driverStateRef: string
  recommendedCheckpointMode: 'recovery' | 'exploration'
  observationFingerprint: string
  campaignBudget: CampaignBudgetState
  activeObjectiveBudgets: Record<string, ActiveObjectiveBudgetState>
  progressLeases: Record<string, ProgressLeaseState>
  campaignGoals: CampaignGoalNode[]
  tombstones: MilestoneTombstone[]
  bookmarks: SuspendedFrontierBookmark[]
  worldlineProgress: Record<string, VerifiedProgressMilestone>
  historicalProgress: Record<string, VerifiedProgressMilestone>
  resources: CampaignResourceChannelSnapshot[]
  createdAt: string
}

export const CampaignCheckpointBundleSchema = v.object({
  schemaVersion: v.literal('campaign-checkpoint.v1'),
  campaignId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  checkpointId: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  timelineEpoch: v.pipe(v.number(), v.integer(), v.minValue(0)),
  driverStateRef: v.pipe(v.string(), v.minLength(1), v.maxLength(240)),
  recommendedCheckpointMode: v.picklist(['recovery', 'exploration']),
  observationFingerprint: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  campaignBudget: CampaignBudgetStateSchema,
  activeObjectiveBudgets: v.record(v.string(), ActiveObjectiveBudgetStateSchema),
  progressLeases: v.record(v.string(), ProgressLeaseStateSchema),
  campaignGoals: v.pipe(v.array(CampaignGoalNodeSchema), v.maxLength(256)),
  tombstones: v.pipe(v.array(MilestoneTombstoneSchema), v.maxLength(512)),
  bookmarks: v.pipe(v.array(SuspendedFrontierBookmarkSchema), v.maxLength(64)),
  worldlineProgress: v.record(v.string(), VerifiedProgressMilestoneSchema),
  historicalProgress: v.record(v.string(), VerifiedProgressMilestoneSchema),
  resources: v.pipe(v.array(CampaignResourceChannelSnapshotSchema), v.maxLength(128)),
  createdAt: v.pipe(v.string(), v.minLength(1), v.maxLength(64)),
})

export function createCampaignBudgetState(maxActions = 10_000): CampaignBudgetState {
  return {
    maxActions: Math.max(1, Math.trunc(maxActions)),
    actionsSpent: 0,
    llmCallsSpent: 0,
    toolCallsSpent: 0,
    externalRequestsSpent: 0,
    wallTimeMsSpent: 0,
  }
}

export function recordCampaignBudgetExpenditure(
  budget: CampaignBudgetState,
  delta: {
    actions?: number
    llmCalls?: number
    toolCalls?: number
    externalRequests?: number
    wallTimeMs?: number
  },
): CampaignBudgetState {
  return {
    maxActions: budget.maxActions,
    actionsSpent: budget.actionsSpent + Math.max(0, Math.trunc(delta.actions ?? 0)),
    llmCallsSpent: budget.llmCallsSpent + Math.max(0, Math.trunc(delta.llmCalls ?? 0)),
    toolCallsSpent: budget.toolCallsSpent + Math.max(0, Math.trunc(delta.toolCalls ?? 0)),
    externalRequestsSpent: budget.externalRequestsSpent + Math.max(0, Math.trunc(delta.externalRequests ?? 0)),
    wallTimeMsSpent: budget.wallTimeMsSpent + Math.max(0, delta.wallTimeMs ?? 0),
  }
}

/**
 * Merges a restored `CampaignCheckpointBundle` against the live monotonic `CampaignBudgetState`
 * and current `historicalProgress`:
 * - `campaignBudget` NEVER rolls backward on checkpoint restore (no free budget refund!).
 * - `historicalProgress` preserves the monotonic union across all explored branches.
 * - `worldlineProgress`, `activeObjectiveBudgets`, `bookmarks`, and timeline-scoped `tombstones`
 *   roll back cleanly to the checkpoint's worldline state.
 */
export function reconcileRestoredCampaignCheckpointBundle(params: {
  bundle: CampaignCheckpointBundle
  liveCampaignBudget?: CampaignBudgetState
  liveHistoricalProgress?: Readonly<Record<string, VerifiedProgressMilestone>>
  liveTimelineEpoch?: number
  observedFingerprintAfterRestore?: string
}): {
  bundle: CampaignCheckpointBundle
  nextTimelineEpoch: number
  requiresRelocalization: boolean
} {
  const parsed = v.parse(CampaignCheckpointBundleSchema, params.bundle)
  const liveBudget = params.liveCampaignBudget
  const mergedBudget: CampaignBudgetState = liveBudget
    ? {
        maxActions: liveBudget.maxActions,
        actionsSpent: Math.max(parsed.campaignBudget.actionsSpent, liveBudget.actionsSpent),
        llmCallsSpent: Math.max(parsed.campaignBudget.llmCallsSpent, liveBudget.llmCallsSpent),
        toolCallsSpent: Math.max(parsed.campaignBudget.toolCallsSpent, liveBudget.toolCallsSpent),
        externalRequestsSpent: Math.max(parsed.campaignBudget.externalRequestsSpent, liveBudget.externalRequestsSpent),
        wallTimeMsSpent: Math.max(parsed.campaignBudget.wallTimeMsSpent, liveBudget.wallTimeMsSpent),
      }
    : structuredClone(parsed.campaignBudget)

  const mergedHistory: Record<string, VerifiedProgressMilestone> = {
    ...structuredClone(parsed.historicalProgress),
    ...(params.liveHistoricalProgress ? structuredClone(params.liveHistoricalProgress) : {}),
  }
  const nextTimelineEpoch = Math.max(parsed.timelineEpoch, params.liveTimelineEpoch ?? 0) + 1
  const requiresRelocalization = Boolean(
    params.observedFingerprintAfterRestore
    && params.observedFingerprintAfterRestore.trim().length > 0
    && params.observedFingerprintAfterRestore.trim() !== parsed.observationFingerprint.trim(),
  )

  return {
    bundle: {
      ...structuredClone(parsed),
      timelineEpoch: nextTimelineEpoch,
      campaignBudget: mergedBudget,
      historicalProgress: mergedHistory,
    },
    nextTimelineEpoch,
    requiresRelocalization,
  }
}
