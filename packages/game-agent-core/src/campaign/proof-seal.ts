import type { RunPolicy } from '../contracts/knowledge-pack'
import type {
  AtomicAgentSessionResult,
  CampaignContinuationSnapshot,
} from '../contracts/trace'
import type { PersistentGameMemoryPayload } from '../memory/memory-scopes'
import type {
  ImmutableKernelRequestRecord,
  KnowledgeVerificationProof,
} from './campaign-contracts'

import {
  canonicalJsonStringify,
  computeHmacSha256HexUtf8,
  computeKnowledgeVerificationProofCanonicalDigest,
  computeSha256HexUtf8,
  hexToBytes,
  isValidKnowledgeVerificationProof,
  timingSafeEqualHex,
} from './campaign-contracts'

const KERNEL_ISSUED_PROOF_DIGESTS = new Set<string>()
const VALID_SESSION_PROOF_AUTHORITIES = new WeakSet<SessionKernelProofAuthority>()

interface SealedContinuationRecord {
  authoritativeClone: CampaignContinuationSnapshot
  domainId: string
  sha256Digest: string
  consumed: boolean
}

const SEALED_CONTINUATION_SNAPSHOTS = new WeakMap<CampaignContinuationSnapshot, SealedContinuationRecord>()

declare const DISK_ATTESTATION_BRAND: unique symbol
export interface PersistentMemoryDiskAttestation {
  readonly [DISK_ATTESTATION_BRAND]?: true
}

declare const STORE_VERIFIER_BRAND: unique symbol
export interface TrustedPersistentStoreVerifier {
  readonly [STORE_VERIFIER_BRAND]?: true
}

interface SealedDiskAttestationRecord {
  contextSymbol: symbol
  domainId: string
  provenanceSchemaVersion: number
  payloadIntegritySha256: string
  verifiedProofDigests: ReadonlySet<string>
  attestedLocalProvenanceIds: ReadonlySet<string>
}

export interface KernelSessionProvenanceSealRecord {
  domainId: string
  timelineId: string
  registeredLocalProvenanceIds: ReadonlySet<string>
  sessionVerificationProofs: Readonly<Record<string, KnowledgeVerificationProof>>
  historicalVerificationProofs: Readonly<Record<string, KnowledgeVerificationProof>>
  unverifiedHypothesisIds: ReadonlySet<string>
  knownExternalHypothesisIds: ReadonlySet<string>
  revokedHypothesisIds: ReadonlySet<string>
  revokedProofIds: ReadonlySet<string>
  revokedTimelineEpochs: ReadonlySet<number>
  trustedDispatchReceiptRefs: ReadonlySet<string>
  trustedEvidenceRefs: ReadonlySet<string>
  trustedRequestIds: ReadonlySet<string>
  kernelRequestRegistry: ReadonlyMap<string, ImmutableKernelRequestRecord>
  resolvedObjectiveIds: ReadonlySet<string>
}

const VALID_STORE_VERIFIERS = new WeakMap<TrustedPersistentStoreVerifier, symbol>()
const VALID_DISK_ATTESTATION_CREDENTIALS = new WeakMap<PersistentMemoryDiskAttestation, SealedDiskAttestationRecord>()
const SEALED_DISK_PAYLOAD_CREDENTIALS = new WeakMap<object, PersistentMemoryDiskAttestation>()
const SEALED_SESSION_PROVENANCE_RESULTS = new WeakMap<object, KernelSessionProvenanceSealRecord>()

export const KERNEL_MINTED_OPAQUE_METADATA_SYMBOL: unique symbol = Symbol('KERNEL_MINTED_OPAQUE_METADATA')
export const EPISTEMIC_PERMIT_ACQUIRED_SYMBOL: unique symbol = Symbol('EPISTEMIC_PERMIT_ACQUIRED')

export interface SessionKernelProofAuthority {
  issueProof: (candidate: KnowledgeVerificationProof) => KnowledgeVerificationProof | undefined
}

export function isKernelIssuedProofDigest(digest: string): boolean {
  return KERNEL_ISSUED_PROOF_DIGESTS.has(digest)
}

export function isProofDigestAttestedBySealedCredential(
  digest: string,
  credential: PersistentMemoryDiskAttestation | undefined,
  expectedDomainId?: string,
  verifier?: TrustedPersistentStoreVerifier,
): boolean {
  if (!credential || typeof credential !== 'object')
    return false
  const rec = VALID_DISK_ATTESTATION_CREDENTIALS.get(credential)
  if (!rec)
    return false
  if (verifier !== undefined) {
    const verifierCtx = VALID_STORE_VERIFIERS.get(verifier)
    if (!verifierCtx || verifierCtx !== rec.contextSymbol)
      return false
  }
  if (expectedDomainId !== undefined && rec.domainId !== expectedDomainId.trim())
    return false
  return rec.verifiedProofDigests.has(digest)
}

export function computePersistentPayloadIntegritySha256(
  payload: Pick<
    PersistentGameMemoryPayload,
    | 'gameId'
    | 'updatedAt'
    | 'episodeCount'
    | 'provenanceSchemaVersion'
    | 'verificationProofs'
    | 'registeredLocalProvenanceIds'
    | 'knownExternalHypothesisIds'
    | 'crossEpisodePriorsJson'
    | 'rules'
    | 'macros'
    | 'staticFacts'
    | 'skills'
  >,
): string {
  return computeSha256HexUtf8(canonicalJsonStringify({
    gameId: payload.gameId.trim(),
    updatedAt: payload.updatedAt,
    episodeCount: payload.episodeCount,
    provenanceSchemaVersion: payload.provenanceSchemaVersion ?? 2,
    verificationProofs: payload.verificationProofs ?? {},
    registeredLocalProvenanceIds: [...(payload.registeredLocalProvenanceIds ?? [])].map(s => s.trim()).sort(),
    knownExternalHypothesisIds: [...(payload.knownExternalHypothesisIds ?? [])].map(s => s.trim()).sort(),
    crossEpisodePriorsJson: payload.crossEpisodePriorsJson ?? null,
    rules: payload.rules ?? {},
    macros: payload.macros ?? {},
    staticFacts: payload.staticFacts ?? {},
    skills: payload.skills ?? {},
  }))
}

/**
 * Resolves a store-sealed `PersistentMemoryDiskAttestation` ONLY when:
 * 1. `verifier` is an authentic host-owned `TrustedPersistentStoreVerifier`;
 * 2. `payload` was sealed by the exact same `PersistentStoreTrustContext` as `verifier` (`contextSymbol` match);
 * 3. `expectedDomainId` matches AND fresh 256-bit SHA-256 over the full payload still matches (`M13-1-R8 P0-02 ① & ②`).
 */
export function resolveVerifiedDiskPayloadAttestation(
  payload: PersistentGameMemoryPayload | undefined,
  expectedDomainId?: string,
  verifier?: TrustedPersistentStoreVerifier,
): {
  credential: PersistentMemoryDiskAttestation
  verifiedProofDigests: ReadonlySet<string>
  attestedLocalProvenanceIds: ReadonlySet<string>
} | undefined {
  if (!payload || typeof payload !== 'object' || !verifier || typeof verifier !== 'object')
    return undefined
  const expectedContextSymbol = VALID_STORE_VERIFIERS.get(verifier)
  if (!expectedContextSymbol)
    return undefined
  const token = SEALED_DISK_PAYLOAD_CREDENTIALS.get(payload)
  if (!token)
    return undefined
  const rec = VALID_DISK_ATTESTATION_CREDENTIALS.get(token)
  if (!rec || rec.contextSymbol !== expectedContextSymbol)
    return undefined
  if (expectedDomainId !== undefined && rec.domainId !== expectedDomainId.trim())
    return undefined
  if ((payload.provenanceSchemaVersion ?? 2) !== rec.provenanceSchemaVersion)
    return undefined
  if (computePersistentPayloadIntegritySha256(payload) !== rec.payloadIntegritySha256)
    return undefined
  return {
    credential: token,
    verifiedProofDigests: rec.verifiedProofDigests,
    attestedLocalProvenanceIds: rec.attestedLocalProvenanceIds,
  }
}

export interface PersistentStoreTrustContext {
  readonly verifier: TrustedPersistentStoreVerifier
  readonly attestLoadedPayload: (params: {
    payload: PersistentGameMemoryPayload
    proofAttestations?: Readonly<Record<string, string>>
    envelopeAttestation?: string
  }) => PersistentMemoryDiskAttestation
}

/**
 * Host-owned store trust context (`M13-1-R8 P0-02 ① & ②`):
 * - Eliminates global first-caller-wins `claim...` authority and public `./internal-store-bridge` subpath;
 * - Binds HMAC key ownership privately inside the host store closure (`resolveDomainKeyHex`);
 * - Enforces MANDATORY v2 `envelopeAttestation` HMAC-SHA256 (missing/invalid envelope HMAC or missing key throws);
 * - Binds issued credentials exclusively to this store instance's `verifier` (`TrustedPersistentStoreVerifier`).
 */
export function createPersistentStoreTrustContext(options: {
  resolveDomainKeyHex: (domainId: string) => string | undefined
}): PersistentStoreTrustContext {
  const contextSymbol = Symbol('persistent-store-trust-context')
  const verifier: TrustedPersistentStoreVerifier = Object.freeze(Object.create(null))
  VALID_STORE_VERIFIERS.set(verifier, contextSymbol)

  const attestLoadedPayload: PersistentStoreTrustContext['attestLoadedPayload'] = ({
    payload,
    proofAttestations,
    envelopeAttestation,
  }) => {
    const domainId = payload.gameId.trim()
    const hmacKeyHex = options.resolveDomainKeyHex(domainId)
    const keyBytes = hmacKeyHex ? hexToBytes(hmacKeyHex) : undefined
    if (!keyBytes || keyBytes.length < 32) {
      throw new Error(`Missing or invalid persistent store HMAC key for domain "${domainId}".`)
    }
    const verifiedProofDigests = new Set<string>()
    for (const [pid, proof] of Object.entries(payload.verificationProofs ?? {})) {
      if (!proof || proof.proofId.trim() !== pid.trim()) {
        throw new Error(`Persistent verificationProof key mismatch for "${pid}".`)
      }
      const digest = computeKnowledgeVerificationProofCanonicalDigest(proof)
      const actualMac = proofAttestations?.[digest]
      const expectedMac = computeHmacSha256HexUtf8(
        keyBytes,
        `${domainId}|${digest}`,
      )
      if (!actualMac || !timingSafeEqualHex(actualMac, expectedMac)) {
        throw new Error(`Missing or invalid disk HMAC attestation for verificationProof "${pid}".`)
      }
      verifiedProofDigests.add(digest)
    }

    const schemaVer = payload.provenanceSchemaVersion ?? 2
    const payloadIntegritySha256 = computePersistentPayloadIntegritySha256(payload)
    // `M13-1-R8 P0-02 ②`: Mandatory v2 `envelopeAttestation` HMAC — missing or tampered envelope HMAC unconditionally throws!
    if (schemaVer >= 2) {
      if (typeof envelopeAttestation !== 'string' || envelopeAttestation.trim().length === 0) {
        throw new Error('Missing mandatory v2 disk HMAC envelope attestation for persistent memory payload.')
      }
      const expectedEnvelopeMac = computeHmacSha256HexUtf8(
        keyBytes,
        `airi-persistent-envelope-v2|${domainId}|${payloadIntegritySha256}`,
      )
      if (!timingSafeEqualHex(envelopeAttestation, expectedEnvelopeMac)) {
        throw new Error('Invalid disk HMAC envelope attestation for persistent memory payload.')
      }
    }

    const attestedLocalProvenanceIds = schemaVer >= 2
      ? new Set<string>((payload.registeredLocalProvenanceIds ?? []).map(s => s.trim()).filter(Boolean))
      : new Set<string>()
    const token: PersistentMemoryDiskAttestation = Object.freeze(Object.create(null))
    VALID_DISK_ATTESTATION_CREDENTIALS.set(token, {
      contextSymbol,
      domainId,
      provenanceSchemaVersion: schemaVer,
      payloadIntegritySha256,
      verifiedProofDigests,
      attestedLocalProvenanceIds,
    })
    SEALED_DISK_PAYLOAD_CREDENTIALS.set(payload, token)
    return token
  }

  return Object.freeze({
    verifier,
    attestLoadedPayload,
  })
}

/**
 * Package-internal kernel session provenance seal (`M13-1-R8 P0-02 ③ & ⑤`).
 * Minted exclusively at the end of `runAtomicGameAgentSession` (NEVER exported from `src/index.ts`),
 * guaranteeing `PersistentGameMemoryStore.persistSessionForPolicy` accepts ONLY genuine kernel-issued
 * `registeredLocalProvenanceIds` and partitioned current-timeline vs historical proofs!
 */
export function sealKernelSessionProvenanceResult(
  result: AtomicAgentSessionResult,
  record: KernelSessionProvenanceSealRecord,
): AtomicAgentSessionResult {
  SEALED_SESSION_PROVENANCE_RESULTS.set(result, {
    domainId: record.domainId.trim(),
    timelineId: record.timelineId.trim(),
    registeredLocalProvenanceIds: new Set(record.registeredLocalProvenanceIds),
    sessionVerificationProofs: structuredClone(record.sessionVerificationProofs),
    historicalVerificationProofs: structuredClone(record.historicalVerificationProofs),
    unverifiedHypothesisIds: new Set(record.unverifiedHypothesisIds),
    knownExternalHypothesisIds: new Set(record.knownExternalHypothesisIds),
    revokedHypothesisIds: new Set(record.revokedHypothesisIds),
    revokedProofIds: new Set(record.revokedProofIds),
    revokedTimelineEpochs: new Set(record.revokedTimelineEpochs),
    trustedDispatchReceiptRefs: new Set(record.trustedDispatchReceiptRefs),
    trustedEvidenceRefs: new Set(record.trustedEvidenceRefs),
    trustedRequestIds: new Set(record.trustedRequestIds),
    kernelRequestRegistry: new Map(
      [...record.kernelRequestRegistry.entries()].map(([k, v]) => [k, Object.freeze(structuredClone(v))]),
    ),
    resolvedObjectiveIds: new Set(record.resolvedObjectiveIds),
  })
  return result
}

export function readKernelSessionProvenanceSeal(
  result: AtomicAgentSessionResult | undefined,
  expectedDomainId?: string,
): KernelSessionProvenanceSealRecord | undefined {
  if (!result || typeof result !== 'object')
    return undefined
  const rec = SEALED_SESSION_PROVENANCE_RESULTS.get(result)
  if (!rec)
    return undefined
  if (expectedDomainId !== undefined && rec.domainId !== expectedDomainId.trim())
    return undefined
  return rec
}

/**
 * Fail-closed Web Crypto CSPRNG hex generator (`M13-1-R6/R7 P1-09`).
 * Refuses deterministic digest/timestamp fallbacks when Web Crypto CSPRNG is unavailable.
 */
export function mintSecureRandomHex(byteLen = 12): string {
  const cryptoObj = (globalThis as { crypto?: { getRandomValues?: (arr: Uint8Array) => Uint8Array } }).crypto
  if (!cryptoObj || typeof cryptoObj.getRandomValues !== 'function') {
    throw new Error('Secure Web Crypto CSPRNG (crypto.getRandomValues) is required for kernel opaque handle and proof issuance.')
  }
  const bytes = new Uint8Array(Math.max(4, Math.trunc(byteLen)))
  cryptoObj.getRandomValues(bytes)
  return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')
}

function computeContinuationSecuritySha256(snapshot: CampaignContinuationSnapshot): string {
  return `kcont:sha256:${computeSha256HexUtf8(canonicalJsonStringify(snapshot))}`
}

export function sealKernelContinuationSnapshot(
  snapshot: CampaignContinuationSnapshot,
  domainId: string,
): CampaignContinuationSnapshot {
  const authoritativeClone = structuredClone(snapshot)
  const sha256Digest = computeContinuationSecuritySha256(snapshot)
  SEALED_CONTINUATION_SNAPSHOTS.set(snapshot, {
    authoritativeClone,
    domainId: domainId.trim(),
    sha256Digest,
    consumed: false,
  })
  return snapshot
}

export function consumeKernelSealedContinuationSnapshot(
  snapshot: CampaignContinuationSnapshot | undefined,
  expectedDomainId: string,
): CampaignContinuationSnapshot | undefined {
  if (!snapshot || typeof snapshot !== 'object')
    return undefined
  const record = SEALED_CONTINUATION_SNAPSHOTS.get(snapshot)
  if (!record || record.consumed)
    return undefined
  if (record.domainId !== expectedDomainId.trim())
    return undefined
  if (computeContinuationSecuritySha256(snapshot) !== record.sha256Digest)
    return undefined
  record.consumed = true
  return structuredClone(record.authoritativeClone)
}

/**
 * Explicitly forks an unconsumed kernel-sealed continuation snapshot into an independent
 * single-consumption branch with its own fresh CSPRNG `opaqueNamespace` (`M13-1-R8 P0-02 ⑤` fork note),
 * preventing handle collisions across sibling branches while keeping each branch single-use and tamper-sealed.
 */
export function forkKernelContinuationSnapshot(
  snapshot: CampaignContinuationSnapshot,
  expectedDomainId?: string,
): CampaignContinuationSnapshot {
  if (!snapshot || typeof snapshot !== 'object') {
    throw new Error('Cannot fork unauthenticated or missing continuationState.')
  }
  const record = SEALED_CONTINUATION_SNAPSHOTS.get(snapshot)
  if (!record || record.consumed) {
    throw new Error('Cannot fork unauthenticated or already-consumed continuationState.')
  }
  if (expectedDomainId !== undefined && record.domainId !== expectedDomainId.trim()) {
    throw new Error(`Continuation fork domain mismatch (expected "${expectedDomainId.trim()}", received "${record.domainId}").`)
  }
  if (computeContinuationSecuritySha256(snapshot) !== record.sha256Digest) {
    throw new Error('Cannot fork tampered continuationState.')
  }
  const forkedClone = structuredClone(record.authoritativeClone)
  forkedClone.opaqueNamespace = mintSecureRandomHex(6)
  return sealKernelContinuationSnapshot(forkedClone, record.domainId)
}

export function createSessionKernelProofAuthority(bindings: {
  getTrustedDispatchReceiptRefs: () => ReadonlySet<string>
  getTrustedEvidenceRefs: () => ReadonlySet<string>
  getTrustedRequestIds: () => ReadonlySet<string>
  getKernelRequestRegistry: () => ReadonlyMap<string, ImmutableKernelRequestRecord>
  getResolvedGoalIds: () => ReadonlySet<string>
  getRevokedProofIds: () => ReadonlySet<string>
  getRevokedTimelineEpochs: () => ReadonlySet<number>
  expectedDomainId: string
  expectedTimelineId: string
  getRunPolicy: () => RunPolicy
}): SessionKernelProofAuthority {
  const authority: SessionKernelProofAuthority = {
    issueProof: (candidate: KnowledgeVerificationProof): KnowledgeVerificationProof | undefined => {
      if (!VALID_SESSION_PROOF_AUTHORITIES.has(authority))
        return undefined
      const ok = isValidKnowledgeVerificationProof(candidate, {
        trustedDispatchReceiptRefs: bindings.getTrustedDispatchReceiptRefs(),
        trustedEvidenceRefs: bindings.getTrustedEvidenceRefs(),
        trustedRequestIds: bindings.getTrustedRequestIds(),
        kernelRequestRegistry: bindings.getKernelRequestRegistry(),
        resolvedGoalIds: bindings.getResolvedGoalIds(),
        revokedProofIds: bindings.getRevokedProofIds(),
        revokedTimelineEpochs: bindings.getRevokedTimelineEpochs(),
        expectedDomainId: bindings.expectedDomainId,
        expectedTimelineId: bindings.expectedTimelineId,
        runPolicy: bindings.getRunPolicy(),
        requireTrustedVerificationSets: true,
      })
      if (!ok)
        return undefined
      const cloned = structuredClone(candidate)
      KERNEL_ISSUED_PROOF_DIGESTS.add(computeKnowledgeVerificationProofCanonicalDigest(cloned))
      return cloned
    },
  }
  VALID_SESSION_PROOF_AUTHORITIES.add(authority)
  return Object.freeze(authority)
}
