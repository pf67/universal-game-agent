import type {
  AtomicAgentSessionResult,
  PersistentGameMemoryPayload,
  PersistentMemoryDiskAttestation,
  RunPolicy,
  TrustedPersistentStoreVerifier,
} from '@proj-airi/game-agent-core'

import process from 'node:process'

import { Buffer } from 'node:buffer'
import { createHash, createHmac, randomBytes, timingSafeEqual } from 'node:crypto'
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { copyFile, mkdir, open, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, parse, resolve } from 'node:path'

import {
  assertPersistentMemoryProvenanceEligibility,
  computeKnowledgeVerificationProofCanonicalDigest,
  computePersistentPayloadIntegritySha256,
  createPersistentStoreTrustContext,
  isKernelIssuedVerificationProof,
  mergeSessionIntoPersistentMemory,
  migrateLegacyLocalPersistentMemoryPayload,
  PersistentGameMemoryPayloadSchema,
} from '@proj-airi/game-agent-core'
import { parse as parseValibot } from 'valibot'

export const DEFAULT_PERSISTENT_MEMORY_STORE_DIR = 'tmp/game-agent-memory'

const globalPersistentFileLocks = new Map<string, Promise<unknown>>()
let fileLeaseSeq = 0

function normalizeLockKeyPath(filePath: string): string {
  const resolved = resolve(filePath)
  const parsed = parse(resolved)
  const trimmed = resolved.length > parsed.root.length ? resolved.replace(/[\\/]+$/, '') : resolved
  return process.platform === 'win32' ? trimmed.toLowerCase() : trimmed
}

async function withExclusiveFileLease<T>(
  filePath: string,
  fn: () => Promise<T>,
  options: { timeoutMs?: number } = {},
): Promise<T> {
  const normKey = normalizeLockKeyPath(filePath)
  const prevInProcess = globalPersistentFileLocks.get(normKey) ?? Promise.resolve()
  let releaseInProcess!: () => void
  const gate = new Promise<void>((res) => {
    releaseInProcess = res
  })
  const chained = prevInProcess.then(() => gate, () => gate)
  globalPersistentFileLocks.set(normKey, chained)
  await prevInProcess.catch(() => undefined)

  const lockPath = `${resolve(filePath)}.lock`
  const token = `${process.pid}-${Date.now()}-${++fileLeaseSeq}`
  const timeoutMs = options.timeoutMs ?? 8000
  const deadline = Date.now() + timeoutMs
  let acquiredOnDisk = false

  try {
    await mkdir(dirname(lockPath), { recursive: true })
    while (!acquiredOnDisk) {
      try {
        const fh = await open(lockPath, 'wx')
        try {
          await fh.writeFile(JSON.stringify({
            pid: process.pid,
            token,
            acquiredAtMs: Date.now(),
          }), 'utf8')
        }
        finally {
          await fh.close()
        }
        acquiredOnDisk = true
        break
      }
      catch (err) {
        const code = (err as NodeJS.ErrnoException | undefined)?.code
        if (code !== 'EEXIST')
          throw err

        if (Date.now() >= deadline) {
          throw new Error(`Memory lease unavailable: ${lockPath}`)
        }
        await new Promise<void>(r => setTimeout(r, 20))
      }
    }

    return await fn()
  }
  finally {
    if (acquiredOnDisk) {
      try {
        const current = JSON.parse(await readFile(lockPath, 'utf8')) as { token?: unknown }
        if (current && typeof current === 'object' && current.token === token)
          await rm(lockPath, { force: true })
      }
      catch {
        // Ignore cleanup errors if lockfile is already absent or unreadable
      }
    }
    releaseInProcess()
    if (globalPersistentFileLocks.get(normKey) === chained)
      globalPersistentFileLocks.delete(normKey)
  }
}

export class PersistentMemoryCorruptionError extends Error {
  readonly filePath: string
  readonly gameId: string
  readonly backupPath?: string

  constructor(params: { message: string, filePath: string, gameId: string, backupPath?: string }) {
    super(params.message)
    this.name = 'PersistentMemoryCorruptionError'
    this.filePath = params.filePath
    this.gameId = params.gameId
    this.backupPath = params.backupPath
  }
}

function legacyAsciiGameIdSegment(gameId: string): string {
  const cleaned = gameId
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_.-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 80)
  if (!cleaned || cleaned === '.' || cleaned === '..')
    return 'default-game'
  return cleaned
}

/**
 * Produces a collision-free, filesystem-safe directory segment for any `gameId`
 * (including pure non-ASCII/CJK identifiers, case-distinct IDs,
 * and IDs longer than 80 chars) by appending an 8-hex SHA-256 suffix of the exact `gameId`.
 */
export function sanitizeGameIdSegment(gameId: string): string {
  const exact = gameId.trim()
  if (!exact)
    throw new Error('PersistentGameMemoryStore requires a non-empty gameId.')
  const hash8 = createHash('sha256').update(exact, 'utf8').digest('hex').slice(0, 8)
  const slug = exact
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 56)
  const prefix = (!slug || slug === '.' || slug === '..') ? 'game' : slug
  return `${prefix}-${hash8}`
}

export interface PersistentGameMemoryStore {
  readonly storeDir: string
  readonly verifier: TrustedPersistentStoreVerifier
  resolveFilePath: (gameId: string) => string
  loadSync: (gameId: string, runPolicy?: RunPolicy) => PersistentGameMemoryPayload | undefined
  load: (gameId: string, runPolicy?: RunPolicy) => Promise<PersistentGameMemoryPayload | undefined>
  save: (payload: PersistentGameMemoryPayload) => Promise<string>
  loadForPolicySync: (gameId: string, runPolicy: RunPolicy) => PersistentGameMemoryPayload | undefined
  loadForPolicy: (gameId: string, runPolicy: RunPolicy) => Promise<PersistentGameMemoryPayload | undefined>
  persistSessionForPolicy: (params: {
    gameId: string
    runPolicy: RunPolicy
    result: AtomicAgentSessionResult
  }) => Promise<PersistentGameMemoryPayload | undefined>
}

export function createPersistentGameMemoryStore(options?: {
  storeDir?: string
  lockTimeoutMs?: number
  knownExternalHypothesisIds?: ReadonlySet<string>
  unverifiedHypothesisIds?: ReadonlySet<string>
  fsOverrides?: {
    writeFile?: typeof writeFile
    rename?: typeof rename
  }
}): PersistentGameMemoryStore {
  const storeDir = resolve(options?.storeDir ?? DEFAULT_PERSISTENT_MEMORY_STORE_DIR)
  const leaseOptions = options?.lockTimeoutMs !== undefined ? { timeoutMs: options.lockTimeoutMs } : undefined
  const writeTempFile = options?.fsOverrides?.writeFile ?? writeFile
  const atomicRenameFile = options?.fsOverrides?.rename ?? rename
  const proofAuthorityKeyPath = resolve(storeDir, '.proof-authority.key')
  const externalIdentityRegistryPath = resolve(storeDir, '.external-identity-registry.json')
  const storeTrust = createPersistentStoreTrustContext({
    resolveDomainKeyHex: () => {
      if (!existsSync(proofAuthorityKeyPath))
        return undefined
      const buf = readFileSync(proofAuthorityKeyPath)
      return buf.length >= 32 ? buf.toString('hex') : undefined
    },
  })

  const getOrCreateProofAuthoritySecretSync = (): Buffer => {
    if (existsSync(proofAuthorityKeyPath)) {
      const buf = readFileSync(proofAuthorityKeyPath)
      if (buf.length >= 32)
        return buf
    }
    mkdirSync(storeDir, { recursive: true })
    const generated = randomBytes(32)
    try {
      writeFileSync(proofAuthorityKeyPath, generated, { flag: 'wx', mode: 0o600 })
      return generated
    }
    catch {
      const existing = readFileSync(proofAuthorityKeyPath)
      if (existing.length >= 32)
        return existing
      writeFileSync(proofAuthorityKeyPath, generated, { mode: 0o600 })
      return generated
    }
  }

  const computeStoreProofHmacHex = (gameId: string, canonicalProofDigest: string): string => {
    const secret = getOrCreateProofAuthoritySecretSync()
    return createHmac('sha256', secret)
      .update(`${gameId.trim()}|${canonicalProofDigest}`, 'utf8')
      .digest('hex')
  }

  const computeStoreEnvelopeHmacHex = (gameId: string, payloadIntegritySha256: string): string => {
    const secret = getOrCreateProofAuthoritySecretSync()
    return createHmac('sha256', secret)
      .update(`airi-persistent-envelope-v2|${gameId.trim()}|${payloadIntegritySha256}`, 'utf8')
      .digest('hex')
  }

  const verifyStoreProofHmacHex = (gameId: string, canonicalProofDigest: string, candidateHex: unknown): boolean => {
    if (typeof candidateHex !== 'string' || !/^[0-9a-f]{64}$/i.test(candidateHex))
      return false
    if (!existsSync(proofAuthorityKeyPath))
      return false
    const expectedHex = computeStoreProofHmacHex(gameId, canonicalProofDigest)
    const a = Buffer.from(expectedHex, 'hex')
    const b = Buffer.from(candidateHex, 'hex')
    return a.length === b.length && timingSafeEqual(a, b)
  }

  const resolveProofAttestationPath = (memoryFilePath: string): string =>
    `${memoryFilePath}.proof-hmac.json`

  const readPersistedExternalIdentitySetSync = (gameId: string): Set<string> => {
    const out = new Set<string>([
      ...(options?.knownExternalHypothesisIds ?? []),
      ...(options?.unverifiedHypothesisIds ?? []),
    ])
    if (!existsSync(externalIdentityRegistryPath))
      return out
    try {
      const parsed = JSON.parse(readFileSync(externalIdentityRegistryPath, 'utf8')) as Record<string, unknown>
      const perGame = parsed?.[gameId.trim()]
      if (Array.isArray(perGame)) {
        for (const item of perGame) {
          if (typeof item === 'string' && item.trim())
            out.add(item.trim())
        }
      }
    }
    catch {
      // Ignore malformed registry cache; caller-supplied sets still apply
    }
    return out
  }

  const persistExternalIdentitySetAsync = async (gameId: string, ids: Iterable<string>): Promise<void> => {
    const cleanGame = gameId.trim()
    const merged = new Set<string>(readPersistedExternalIdentitySetSync(cleanGame))
    let added = false
    for (const id of ids) {
      const clean = id.trim()
      if (clean && !merged.has(clean)) {
        merged.add(clean)
        added = true
      }
    }
    if (!added || merged.size === 0)
      return
    let currentAll: Record<string, string[]> = {}
    if (existsSync(externalIdentityRegistryPath)) {
      try {
        const raw = JSON.parse(readFileSync(externalIdentityRegistryPath, 'utf8'))
        if (raw && typeof raw === 'object' && !Array.isArray(raw))
          currentAll = raw as Record<string, string[]>
      }
      catch {
        currentAll = {}
      }
    }
    currentAll[cleanGame] = [...merged].slice(0, 4096)
    const regTmp = `${externalIdentityRegistryPath}.${Date.now()}-${Math.random().toString(36).slice(2, 8)}.tmp`
    await mkdir(storeDir, { recursive: true })
    await writeFile(regTmp, `${JSON.stringify(currentAll, null, 2)}\n`, 'utf8')
    await rename(regTmp, externalIdentityRegistryPath)
  }

  /**
   * Reads verified HMAC proof digests strictly from the atomic in-file `payload.proofAttestations`
   * envelope FIRST (`M13-1-R5 P1-R4-NEW-01`), falling back to legacy `.proof-hmac.json` sidecar ONLY
   * for pre-R5 files where `payload.proofAttestations === undefined`.
   */
  const extractVerifiedProofDigestsSync = (
    gameId: string,
    memoryFilePath: string,
    inFileAttestations?: Readonly<Record<string, string>>,
  ): Set<string> => {
    const verified = new Set<string>()
    if (inFileAttestations !== undefined) {
      for (const [digest, sig] of Object.entries(inFileAttestations)) {
        if (verifyStoreProofHmacHex(gameId, digest, sig))
          verified.add(digest)
      }
      return verified
    }
    const sidecarPath = resolveProofAttestationPath(memoryFilePath)
    if (!existsSync(sidecarPath))
      return verified
    try {
      const parsed = JSON.parse(readFileSync(sidecarPath, 'utf8')) as {
        gameId?: unknown
        attestations?: Record<string, unknown>
      }
      if (!parsed || parsed.gameId !== gameId.trim() || !parsed.attestations || typeof parsed.attestations !== 'object')
        return verified
      for (const [digest, sig] of Object.entries(parsed.attestations)) {
        if (verifyStoreProofHmacHex(gameId, digest, sig))
          verified.add(digest)
      }
    }
    catch {
      // Corrupt or unreadable attestation sidecar yields zero verified digests (fail-closed)
    }
    return verified
  }

  const resolveFilePath = (gameId: string): string =>
    resolve(storeDir, sanitizeGameIdSegment(gameId), 'persistent-memory.json')

  const resolveLegacyFilePath = (gameId: string): string =>
    resolve(storeDir, legacyAsciiGameIdSegment(gameId), 'persistent-memory.json')

  const validateLoadedPayload = (
    rawText: string,
    expectedGameId: string,
    filePath: string,
    backupPath?: string,
    runPolicy?: RunPolicy,
  ): PersistentGameMemoryPayload => {
    let parsed: unknown
    try {
      parsed = JSON.parse(rawText)
    }
    catch (err) {
      throw new PersistentMemoryCorruptionError({
        message: `Corrupt JSON in persistent memory file "${filePath}" for gameId "${expectedGameId}": ${err instanceof Error ? err.message : String(err)}`,
        filePath,
        gameId: expectedGameId,
        backupPath,
      })
    }

    let validated: PersistentGameMemoryPayload
    try {
      validated = parseValibot(PersistentGameMemoryPayloadSchema, parsed) as PersistentGameMemoryPayload
    }
    catch (err) {
      throw new PersistentMemoryCorruptionError({
        message: `Schema validation failed for persistent memory file "${filePath}" (gameId "${expectedGameId}"): ${err instanceof Error ? err.message : String(err)}`,
        filePath,
        gameId: expectedGameId,
        backupPath,
      })
    }

    if (validated.gameId !== expectedGameId) {
      throw new PersistentMemoryCorruptionError({
        message: `Persistent memory gameId mismatch in "${filePath}": expected "${expectedGameId}", found "${validated.gameId}".`,
        filePath,
        gameId: expectedGameId,
        backupPath,
      })
    }

    // `M13-1-R8 P0-02 ① & ②`: Strict separation between genuine pre-M13 legacy v1 migration and
    // authenticated v2 disk envelopes:
    // - Legacy v1 (`provenanceSchemaVersion === undefined` AND zero v2 proofs/attestations/external registry):
    //   strips any attacker-supplied `registeredLocalProvenanceIds`, upgrades ONLY clean local records
    //   using migration-generated `legacy_disk_v1:*` tokens, NEVER creates a signing key on load, and
    //   NEVER grants v2 disk attestation credit!
    // - v2 (or ANY file carrying `provenanceSchemaVersion`, `verificationProofs`, `proofAttestations`,
    //   `envelopeAttestation`, or `knownExternalHypothesisIds`): requires an existing `.proof-authority.key`
    //   and MANDATORY full-payload `envelopeAttestation` HMAC-SHA256 verified by THIS store's `storeTrust`!
    const registeredExternalIds = readPersistedExternalIdentitySetSync(expectedGameId)
    for (const id of validated.knownExternalHypothesisIds ?? [])
      registeredExternalIds.add(id.trim())
    const isGenuineLegacyV1 = validated.provenanceSchemaVersion === undefined
      && validated.verificationProofs === undefined
      && validated.proofAttestations === undefined
      && validated.envelopeAttestation === undefined
      && (validated.knownExternalHypothesisIds?.length ?? 0) === 0

    if (isGenuineLegacyV1) {
      const sanitizedLegacyInput = structuredClone(validated)
      delete sanitizedLegacyInput.registeredLocalProvenanceIds
      const migrated = migrateLegacyLocalPersistentMemoryPayload(sanitizedLegacyInput, {
        knownExternalHypothesisIds: registeredExternalIds,
        unverifiedHypothesisIds: options?.unverifiedHypothesisIds,
      })
      const migrationGeneratedLocalTokens = new Set<string>()
      const collectLegacyTokens = (prov?: { derivedFrom?: readonly string[] }) => {
        for (const tok of prov?.derivedFrom ?? []) {
          const clean = tok.trim()
          if (clean.startsWith('legacy_disk_v1:'))
            migrationGeneratedLocalTokens.add(clean)
        }
      }
      for (const r of Object.values(migrated.rules))
        collectLegacyTokens(r.provenance)
      for (const m of Object.values(migrated.macros))
        collectLegacyTokens(m.provenance)
      for (const f of Object.values(migrated.staticFacts))
        collectLegacyTokens(f.provenance)
      for (const s of Object.values(migrated.skills))
        collectLegacyTokens(s.provenance)
      try {
        const eligibleLegacy = assertPersistentMemoryProvenanceEligibility(migrated, {
          expectedDomainId: expectedGameId,
          knownExternalHypothesisIds: registeredExternalIds.size > 0 ? registeredExternalIds : undefined,
          unverifiedHypothesisIds: options?.unverifiedHypothesisIds,
          registeredLocalProvenanceIds: migrationGeneratedLocalTokens,
          requireStrictLocalRegistry: true,
          runPolicy,
          requireKernelIssuedProof: true,
          requireSealedDiskAttestation: true,
          persistentMemoryVerifier: storeTrust.verifier,
        })
        delete eligibleLegacy.registeredLocalProvenanceIds
        return eligibleLegacy
      }
      catch (err) {
        throw new PersistentMemoryCorruptionError({
          message: `Legacy v1 provenance migration failed for persistent memory file "${filePath}" (gameId "${expectedGameId}"): ${err instanceof Error ? err.message : String(err)}`,
          filePath,
          gameId: expectedGameId,
          backupPath,
        })
      }
    }

    if (!existsSync(proofAuthorityKeyPath)) {
      throw new PersistentMemoryCorruptionError({
        message: `Missing persistent store HMAC key for v2 file "${filePath}" (gameId "${expectedGameId}").`,
        filePath,
        gameId: expectedGameId,
        backupPath,
      })
    }
    const rawProofAttestations = validated.proofAttestations ? { ...validated.proofAttestations } : {}
    try {
      const preDiskCredential = storeTrust.attestLoadedPayload({
        payload: validated,
        proofAttestations: rawProofAttestations,
        envelopeAttestation: validated.envelopeAttestation,
      })
      const eligible = assertPersistentMemoryProvenanceEligibility(validated, {
        expectedDomainId: expectedGameId,
        knownExternalHypothesisIds: registeredExternalIds.size > 0 ? registeredExternalIds : undefined,
        unverifiedHypothesisIds: options?.unverifiedHypothesisIds,
        requireStrictLocalRegistry: true,
        runPolicy,
        requireKernelIssuedProof: true,
        requireSealedDiskAttestation: true,
        diskAttestation: preDiskCredential,
        persistentMemoryVerifier: storeTrust.verifier,
      })
      storeTrust.attestLoadedPayload({
        payload: eligible,
        proofAttestations: rawProofAttestations,
        envelopeAttestation: eligible.envelopeAttestation,
      })
      return eligible
    }
    catch (err) {
      throw new PersistentMemoryCorruptionError({
        message: `Provenance eligibility failed for persistent memory file "${filePath}" (gameId "${expectedGameId}"): ${err instanceof Error ? err.message : String(err)}`,
        filePath,
        gameId: expectedGameId,
        backupPath,
      })
    }
  }

  const loadSync = (gameId: string, runPolicy?: RunPolicy): PersistentGameMemoryPayload | undefined => {
    const exactId = gameId.trim()
    const filePath = resolveFilePath(exactId)
    if (existsSync(filePath)) {
      const rawText = readFileSync(filePath, 'utf8')
      try {
        return validateLoadedPayload(rawText, exactId, filePath, undefined, runPolicy)
      }
      catch (err) {
        const backupPath = `${filePath}.corrupt-${Date.now()}.json`
        try {
          copyFileSync(filePath, backupPath)
        }
        catch {
          // Best-effort backup copy while leaving original corrupt file intact
        }
        if (err instanceof PersistentMemoryCorruptionError) {
          throw new PersistentMemoryCorruptionError({
            message: err.message,
            filePath,
            gameId: exactId,
            backupPath,
          })
        }
        throw err
      }
    }

    // Legacy read-only fallback for pre-hash pure-ASCII directories (strictly requiring `validated.gameId === exactId`)
    const legacyPath = resolveLegacyFilePath(exactId)
    if (legacyPath !== filePath && existsSync(legacyPath)) {
      try {
        const legacyRaw = readFileSync(legacyPath, 'utf8')
        const candidate = JSON.parse(legacyRaw) as { gameId?: unknown }
        if (candidate && candidate.gameId === exactId) {
          return validateLoadedPayload(legacyRaw, exactId, legacyPath, undefined, runPolicy)
        }
      }
      catch {
        // Ignore non-matching or unreadable legacy shared directory
      }
    }
    return undefined
  }

  const load = async (gameId: string, runPolicy?: RunPolicy): Promise<PersistentGameMemoryPayload | undefined> => {
    const exactId = gameId.trim()
    const filePath = resolveFilePath(exactId)
    try {
      const rawText = await readFile(filePath, 'utf8')
      try {
        return validateLoadedPayload(rawText, exactId, filePath, undefined, runPolicy)
      }
      catch (err) {
        const backupPath = `${filePath}.corrupt-${Date.now()}.json`
        await copyFile(filePath, backupPath).catch(() => undefined)
        if (err instanceof PersistentMemoryCorruptionError) {
          throw new PersistentMemoryCorruptionError({
            message: err.message,
            filePath,
            gameId: exactId,
            backupPath,
          })
        }
        throw err
      }
    }
    catch (err) {
      if ((err as NodeJS.ErrnoException | undefined)?.code !== 'ENOENT')
        throw err
    }

    const legacyPath = resolveLegacyFilePath(exactId)
    if (legacyPath !== filePath && existsSync(legacyPath)) {
      try {
        const legacyRaw = await readFile(legacyPath, 'utf8')
        const candidate = JSON.parse(legacyRaw) as { gameId?: unknown }
        if (candidate && candidate.gameId === exactId) {
          return validateLoadedPayload(legacyRaw, exactId, legacyPath, undefined, runPolicy)
        }
      }
      catch {
        // Ignore non-matching legacy shared directory
      }
    }
    return undefined
  }

  const saveUnlocked = async (
    payload: PersistentGameMemoryPayload,
    provenanceOptions?: {
      unverifiedHypothesisIds?: ReadonlySet<string>
      knownExternalHypothesisIds?: ReadonlySet<string>
      registeredLocalProvenanceIds?: ReadonlySet<string>
      revokedProofIds?: ReadonlySet<string>
      revokedTimelineEpochs?: ReadonlySet<number>
      expectedDomainId?: string
      runPolicy?: RunPolicy
      existingDiskCredential?: PersistentMemoryDiskAttestation
    },
  ): Promise<string> => {
    const schemaParsed = parseValibot(PersistentGameMemoryPayloadSchema, payload) as PersistentGameMemoryPayload
    const filePath = resolveFilePath(schemaParsed.gameId)
    let diskCredential = provenanceOptions?.existingDiskCredential
    let existingAttestedDigests = new Set<string>()
    let existingDiskLocalIds: string[] = []
    if (existsSync(filePath)) {
      try {
        const rawTextExisting = readFileSync(filePath, 'utf8')
        const loadedExisting = validateLoadedPayload(rawTextExisting, schemaParsed.gameId, filePath)
        existingDiskLocalIds = loadedExisting.registeredLocalProvenanceIds ?? []
        existingAttestedDigests = extractVerifiedProofDigestsSync(
          schemaParsed.gameId,
          filePath,
          loadedExisting.proofAttestations,
        )
        if (!diskCredential && existsSync(proofAuthorityKeyPath) && loadedExisting.envelopeAttestation) {
          diskCredential = storeTrust.attestLoadedPayload({
            payload: loadedExisting,
            proofAttestations: loadedExisting.proofAttestations,
            envelopeAttestation: loadedExisting.envelopeAttestation,
          })
        }
      }
      catch {
        existingAttestedDigests = new Set<string>()
      }
    }

    // `M13-1-R5..R8 P0-02 C`: Reject ANY forged self-constructed proof in `verificationProofs` (including unreferenced proofs!).
    for (const proof of Object.values(schemaParsed.verificationProofs ?? {})) {
      const digest = computeKnowledgeVerificationProofCanonicalDigest(proof)
      if (!isKernelIssuedVerificationProof(proof) && !existingAttestedDigests.has(digest)) {
        throw new Error(
          `Persistent verificationProof "${proof.proofId}" rejected by fail-closed KnowledgeProvenance gate: unattested non-kernel proof.`,
        )
      }
    }

    const persistedExternalForSave = readPersistedExternalIdentitySetSync(schemaParsed.gameId)
    const combinedKnownExternalForSave = new Set<string>([
      ...persistedExternalForSave,
      ...(schemaParsed.knownExternalHypothesisIds ?? []),
      ...(provenanceOptions?.knownExternalHypothesisIds ?? []),
    ])
    // `M13-1-R8 P0-02 ③`: Strictly fail-closed local provenance registry — NEVER fall back to
    // regex self-certification on `store.save()` and NEVER silently truncate with `.slice(0, 4096)`!
    const allowedLocalRegistryForSave = new Set<string>([
      ...existingDiskLocalIds,
      ...(provenanceOptions?.registeredLocalProvenanceIds ?? []),
    ])

    const validated = assertPersistentMemoryProvenanceEligibility(
      payload,
      {
        ...provenanceOptions,
        knownExternalHypothesisIds: combinedKnownExternalForSave.size > 0 ? combinedKnownExternalForSave : undefined,
        registeredLocalProvenanceIds: allowedLocalRegistryForSave,
        requireStrictLocalRegistry: true,
        requireKernelIssuedProof: true,
        diskAttestation: diskCredential,
        persistentMemoryVerifier: storeTrust.verifier,
      },
    )
    const envelopeLocalIds = new Set<string>(validated.registeredLocalProvenanceIds ?? [])
    if (envelopeLocalIds.size > 4096) {
      throw new Error(
        `Persistent registeredLocalProvenanceIds exceeded maximum capacity (4096; received ${envelopeLocalIds.size}); refusing silent truncation.`,
      )
    }

    await mkdir(dirname(filePath), { recursive: true })

    // `M13-1-R5..FINAL P1-R4-NEW-01 & P0-02 ①②③`: Commit payload, reference-pruned `registeredLocalProvenanceIds`,
    // per-proof HMACs, AND full-payload `envelopeAttestation` in ONE single atomic `writeFile(tmpPath) -> rename(tmpPath, filePath)` envelope,
    // and ONLY persist `.external-identity-registry.json` AFTER primary atomic rename succeeds so ENOSPC/EACCES
    // write failures can NEVER poison cold-start reload of the intact previous primary file!
    const attestations: Record<string, string> = {}
    for (const proof of Object.values(validated.verificationProofs ?? {})) {
      const digest = computeKnowledgeVerificationProofCanonicalDigest(proof)
      attestations[digest] = computeStoreProofHmacHex(validated.gameId, digest)
    }
    const baseEnvelopePayload: PersistentGameMemoryPayload = {
      ...validated,
      proofAttestations: attestations,
    }
    if (envelopeLocalIds.size > 0)
      baseEnvelopePayload.registeredLocalProvenanceIds = [...envelopeLocalIds]
    else
      delete baseEnvelopePayload.registeredLocalProvenanceIds
    delete baseEnvelopePayload.envelopeAttestation
    const payloadSha256 = computePersistentPayloadIntegritySha256(baseEnvelopePayload)
    const envelopeAttestation = computeStoreEnvelopeHmacHex(validated.gameId, payloadSha256)
    const atomicEnvelope: PersistentGameMemoryPayload = {
      ...baseEnvelopePayload,
      envelopeAttestation,
    }
    const tmpPath = `${filePath}.${Date.now()}-${Math.random().toString(36).slice(2, 8)}.tmp`
    await writeTempFile(tmpPath, `${JSON.stringify(atomicEnvelope, null, 2)}\n`, 'utf8')
    await atomicRenameFile(tmpPath, filePath)

    if (combinedKnownExternalForSave.size > 0) {
      await persistExternalIdentitySetAsync(validated.gameId, [...combinedKnownExternalForSave])
    }

    const legacySidecarPath = resolveProofAttestationPath(filePath)
    if (existsSync(legacySidecarPath)) {
      await rm(legacySidecarPath, { force: true }).catch(() => undefined)
    }
    return filePath
  }

  const save = async (payload: PersistentGameMemoryPayload): Promise<string> => {
    const targetFile = resolveFilePath(payload.gameId)
    return withExclusiveFileLease(targetFile, () => saveUnlocked(payload), leaseOptions)
  }

  const loadForPolicySync = (
    gameId: string,
    runPolicy: RunPolicy,
  ): PersistentGameMemoryPayload | undefined => {
    if (runPolicy.crossEpisodeMemory === 'off')
      return undefined
    return loadSync(gameId, runPolicy)
  }

  const loadForPolicy = async (
    gameId: string,
    runPolicy: RunPolicy,
  ): Promise<PersistentGameMemoryPayload | undefined> => {
    if (runPolicy.crossEpisodeMemory === 'off')
      return undefined
    return load(gameId, runPolicy)
  }

  const persistSessionForPolicy = async (params: {
    gameId: string
    runPolicy: RunPolicy
    result: AtomicAgentSessionResult
  }): Promise<PersistentGameMemoryPayload | undefined> => {
    if (params.runPolicy.crossEpisodeMemory !== 'read_write')
      return undefined
    const exactId = params.gameId.trim()
    const targetFile = resolveFilePath(exactId)
    return withExclusiveFileLease(targetFile, async () => {
      // `load` throws `PersistentMemoryCorruptionError` on corrupt existing file instead of returning `undefined`,
      // preventing silent overwrite of damaged user persistent memory, AND returns an HMAC-sealed payload (`P0-02 C.1`)!
      const existing = await load(exactId)
      // `M13-1-R8 P0-02 ①③⑤`: Read kernel-sealed session provenance inside `mergeSessionIntoPersistentMemory`
      // (`requireKernelSealedSession: true`, `requireStrictLocalRegistry: true`, `persistentMemoryVerifier: storeTrust.verifier`),
      // strictly partitioning historical disk proofs vs current-timeline proofs and accepting ONLY kernel-sealed local IDs!
      const merged = mergeSessionIntoPersistentMemory(existing, {
        gameId: exactId,
        sessionResult: params.result,
        requireKernelSealedSession: true,
        requireStrictLocalRegistry: true,
        persistentMemoryVerifier: storeTrust.verifier,
        memoryLedger: params.result.memoryLedgerSnapshot,
        skillRegistry: params.result.skillRegistrySnapshot,
        persistentRuleCandidates: params.result.persistentRuleCandidates,
        runPolicy: params.runPolicy,
        crossEpisodePriors: params.result.crossEpisodePriorsSnapshot,
      })
      const unverifiedSet = new Set([
        ...(params.result.unverifiedHypothesisIds ?? []),
        ...(params.result.revokedHypothesisIds ?? []),
      ])
      const knownExternalSet = new Set([
        ...(merged.knownExternalHypothesisIds ?? []),
        ...(params.result.knownExternalHypothesisIds ?? []),
      ])
      const verifiedSurvivingLocalSet = new Set<string>(merged.registeredLocalProvenanceIds ?? [])
      const revokedProofSet = new Set(params.result.revokedProofIds ?? [])
      await saveUnlocked(merged, {
        unverifiedHypothesisIds: unverifiedSet,
        knownExternalHypothesisIds: knownExternalSet,
        registeredLocalProvenanceIds: verifiedSurvivingLocalSet,
        revokedProofIds: revokedProofSet,
        expectedDomainId: exactId,
        runPolicy: params.runPolicy,
      })
      const savedRaw = JSON.parse(await readFile(targetFile, 'utf8')) as PersistentGameMemoryPayload
      storeTrust.attestLoadedPayload({
        payload: savedRaw,
        proofAttestations: savedRaw.proofAttestations,
        envelopeAttestation: savedRaw.envelopeAttestation,
      })
      return savedRaw
    }, leaseOptions)
  }

  return {
    storeDir,
    verifier: storeTrust.verifier,
    resolveFilePath,
    loadSync,
    load,
    save,
    loadForPolicySync,
    loadForPolicy,
    persistSessionForPolicy,
  }
}
