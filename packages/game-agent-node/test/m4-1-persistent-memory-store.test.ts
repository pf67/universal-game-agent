import type {
  AtomicAgentSessionResult,
  AtomicSurfaceObservation,
  KnowledgeVerificationProof,
  RunPolicy,
} from '@proj-airi/game-agent-core'

import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

import {
  createAutonomousCampaignRunPolicy,
  createGenericMemoryLedger,
  mergeSessionIntoPersistentMemory,
  runAtomicGameAgentSession,
  upsertLearnedRule,
  upsertMemoryFact,
} from '@proj-airi/game-agent-core'
import { afterEach, describe, expect, it } from 'vitest'

import * as coreExports from '@proj-airi/game-agent-core'

import {
  createPersistentGameMemoryStore,
  PersistentMemoryCorruptionError,
  resolveEffectiveCliTuningAndGoalMode,
} from '../src/index'

const createdDirs: string[] = []

afterEach(async () => {
  while (createdDirs.length > 0) {
    const dir = createdDirs.pop()!
    await rm(dir, { recursive: true, force: true })
  }
})

function buildMockResult(gameId: string): AtomicAgentSessionResult {
  let ledger = createGenericMemoryLedger()
  ledger = upsertLearnedRule(ledger, {
    ruleId: 'economy_ramp_3',
    title: 'Three-generator ramp',
    summary: 'Construct three resource generators before deploying tier-3 units.',
    sourceRef: 'step:1',
    lifetime: 'persistent',
    provenance: {
      origin: 'local_inference',
      derivedFrom: ['step:1'],
      verificationProofIds: [],
    },
  })
  ledger = upsertLearnedRule(ledger, {
    ruleId: 'unstamped_rule_dropped',
    title: 'Missing provenance rule',
    summary: 'Must be filtered out fail-closed when provenance is omitted.',
    sourceRef: 'test:unstamped',
    lifetime: 'persistent',
  })
  ledger = upsertMemoryFact(ledger, {
    key: 'static_deck_limit',
    scope: 'lore',
    fact: 'Deck size is fixed at 50 cards.',
    lifetime: 'persistent',
    stepIndex: 1,
    provenance: {
      origin: 'game_observation',
      derivedFrom: ['step:1'],
      verificationProofIds: [],
    },
  })
  ledger = upsertMemoryFact(ledger, {
    key: 'transient_turn_note',
    scope: 'turn',
    fact: 'Current turn draw.',
    lifetime: 'turn',
    stepIndex: 2,
    provenance: {
      origin: 'game_observation',
      derivedFrom: ['step:2'],
      verificationProofIds: [],
    },
  })
  return {
    sessionId: `${gameId}-s1`,
    armId: 'airi-tiered-full',
    gameId,
    outcome: 'win',
    steps: 4,
    llmCalls: 4,
    dynamicToolCalls: 0,
    shortCircuitCount: 0,
    tier1Count: 3,
    tier2Count: 1,
    thinkingCalls: 1,
    parseFailures: 0,
    auditRejections: 0,
    illegalActionLoops: 0,
    stateDesyncs: 0,
    receiptClosureRate: 1,
    meanStepLatencyMs: 100,
    totalLatencyMs: 400,
    diagnosticTriggers: [],
    memoryDigest: '',
    macroCount: 0,
    memoryLedgerSnapshot: ledger,
    persistentRuleCandidates: [
      {
        ruleId: 'curator_promoted_rule',
        title: 'Curator world law',
        summary: 'Silverlocks always require matchingastral keys.',
        provenance: {
          origin: 'local_inference',
          derivedFrom: ['curator:0-4'],
          verificationProofIds: [],
        },
      },
    ],
    trace: [],
  }
}

async function runKernelSealedSessionResult(params: {
  gameId: string
  ruleId: string
  ruleTitle: string
  ruleSummary: string
  persistentFact?: { key: string, scope: string, fact: string }
  transientFact?: { key: string, scope: string, fact: string }
}): Promise<AtomicAgentSessionResult> {
  const obs: AtomicSurfaceObservation = {
    observationId: `obs-${params.gameId}-0`,
    surfaceHash: `rev-${params.gameId}-0`,
    viewport: { width: 800, height: 600 },
    hasCanvas: false,
    hasActiveDialog: false,
    visibleTextBlocks: [{ region: 'main', text: 'Ready to record strategy.' }],
    elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Advance', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 32 } }],
    capturedAt: '2026-12-14T00:00:00.000Z',
    evidenceRefs: ['ev-seal-0'],
  }
  let turn = 0
  return await runAtomicGameAgentSession({
    profile: {
      profileId: `prof-${params.gameId}`,
      gameId: params.gameId,
      displayName: params.gameId,
      entryUrl: `https://mock.local/${encodeURIComponent(params.gameId)}`,
      goal: 'Record local rule.',
      safetyPolicy: { forbiddenTextPatterns: [] },
    },
    driver: {
      capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
      observe: async () => obs,
      executeAction: async () => ({ dispatched: true, actionSummary: 'click Advance', afterObservation: obs, evidenceRefs: ['ev-seal-1'] }),
    },
    modelAdapter: {
      invoke: async (inv) => {
        turn += 1
        if (turn === 1) {
          return {
            requestId: inv.requestId,
            adapterId: 'seal-m',
            model: 'mock',
            output: JSON.stringify({
              mode: 'tool_call',
              capability: 'memory.record_rule',
              input: {
                ruleId: params.ruleId,
                title: params.ruleTitle,
                summary: params.ruleSummary,
                lifetime: 'persistent',
              },
              rationale: 'Record local verified rule.',
            }),
            latencyMs: 1,
          }
        }
        const notes = [
          ...(params.persistentFact ? [{ ...params.persistentFact, lifetime: 'persistent' as const }] : []),
          ...(params.transientFact ? [{ ...params.transientFact, lifetime: 'turn' as const }] : []),
        ]
        return {
          requestId: inv.requestId,
          adapterId: 'seal-m',
          model: 'mock',
          output: JSON.stringify({
            mode: 'act',
            action: { op: 'click', ref: 'e1' },
            goalStatus: 'in_progress',
            rationale: 'Advance.',
            ...(notes.length > 0 ? { memoryNotes: notes } : {}),
          }),
          latencyMs: 1,
        }
      },
    },
    arm: 'airi-tiered-full',
    maxSteps: 1,
    runPolicy: {
      knowledge: 'none',
      checkpoint: 'forbidden',
      crossEpisodeMemory: 'read_write',
      humanEscalation: 'off',
    },
    tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 4 } },
  })
}

describe('m4-1 persistent game memory store disk isolation and RunPolicy enforcement', () => {
  it('persists <storeDir>/<gameId>/persistent-memory.json only under read_write and blocks load under off', async () => {
    const tempRoot = await mkdtemp(join(tmpdir(), 'airi-m4-1-mem-'))
    createdDirs.push(tempRoot)
    const store = createPersistentGameMemoryStore({ storeDir: tempRoot })
    const gameId = 'clocktower_mystery'

    const offPolicy: RunPolicy = {
      knowledge: 'none',
      checkpoint: 'forbidden',
      crossEpisodeMemory: 'off',
      humanEscalation: 'off',
    }
    const readOnlyPolicy: RunPolicy = {
      ...offPolicy,
      crossEpisodeMemory: 'read',
    }
    const readWritePolicy: RunPolicy = {
      ...offPolicy,
      crossEpisodeMemory: 'read_write',
    }

    // `M13-1-R8 P0-02 ⑤`: Unsealed synthetic `AtomicAgentSessionResult` gets ZERO local provenance credit!
    const unsealedSynthetic = buildMockResult('unsealed_synthetic_rejected')
    const unsealedSaved = await store.persistSessionForPolicy({
      gameId: 'unsealed_synthetic_rejected',
      runPolicy: readWritePolicy,
      result: unsealedSynthetic,
    })
    expect(Object.keys(unsealedSaved?.rules ?? {})).toEqual([])
    expect(Object.keys(unsealedSaved?.staticFacts ?? {})).toEqual([])

    const sealedResult = await runKernelSealedSessionResult({
      gameId,
      ruleId: 'economy_ramp_3',
      ruleTitle: 'Three-generator ramp',
      ruleSummary: 'Construct three resource generators before deploying tier-3 units.',
      persistentFact: {
        key: 'static_deck_limit',
        scope: 'lore',
        fact: 'Deck size is fixed at 50 cards.',
      },
      transientFact: {
        key: 'transient_turn_note',
        scope: 'turn',
        fact: 'Current turn draw.',
      },
    })
    // Inject an unstamped rule onto a shallow copy to confirm unstamped rules remain dropped alongside real sealed rules
    sealedResult.memoryLedgerSnapshot = upsertLearnedRule(sealedResult.memoryLedgerSnapshot!, {
      ruleId: 'unstamped_rule_dropped',
      title: 'Missing provenance rule',
      summary: 'Must be filtered out fail-closed when provenance is omitted.',
      sourceRef: 'test:unstamped',
      lifetime: 'persistent',
    })

    // `off` and `read` must never write to disk
    const skippedOff = await store.persistSessionForPolicy({
      gameId,
      runPolicy: offPolicy,
      result: sealedResult,
    })
    expect(skippedOff).toBeUndefined()
    expect(existsSync(store.resolveFilePath(gameId))).toBe(false)

    const skippedRead = await store.persistSessionForPolicy({
      gameId,
      runPolicy: readOnlyPolicy,
      result: sealedResult,
    })
    expect(skippedRead).toBeUndefined()
    expect(existsSync(store.resolveFilePath(gameId))).toBe(false)

    // `read_write` writes `<storeDir>/<gameId>/persistent-memory.json`
    const saved = await store.persistSessionForPolicy({
      gameId,
      runPolicy: readWritePolicy,
      result: sealedResult,
    })
    expect(saved).toBeDefined()
    expect(existsSync(store.resolveFilePath(gameId))).toBe(true)
    expect(saved?.episodeCount).toBe(1)
    expect(saved?.rules.economy_ramp_3).toBeDefined()
    expect(saved?.rules.unstamped_rule_dropped).toBeUndefined()
    expect(saved?.staticFacts.static_deck_limit?.fact).toContain('50 cards')
    expect(saved?.staticFacts.transient_turn_note).toBeUndefined()

    // Cold-start `off` still loads `undefined` even when disk file exists (both async and sync)
    expect(await store.loadForPolicy(gameId, offPolicy)).toBeUndefined()
    expect(store.loadForPolicySync(gameId, offPolicy)).toBeUndefined()

    // `read` and `read_write` load persisted payload for matching `gameId` only (both async and sync `P1-NEW-01`)
    const loadedForRead = await store.loadForPolicy(gameId, readOnlyPolicy)
    expect(loadedForRead?.rules.economy_ramp_3?.summary).toContain('three resource generators')
    const loadedSync = store.loadSync(gameId, readOnlyPolicy)
    expect(loadedSync?.rules.economy_ramp_3?.summary).toContain('three resource generators')
    expect(await store.loadForPolicy('other_unrelated_game', readOnlyPolicy)).toBeUndefined()
    expect(store.loadSync('other_unrelated_game', readOnlyPolicy)).toBeUndefined()

    // Same-key semantic overwrite without provenance drops old trusted provenance (`M13-1-R4 P0-03`)
    let overwrittenLedger = createGenericMemoryLedger()
    overwrittenLedger = upsertLearnedRule(overwrittenLedger, {
      ruleId: 'economy_ramp_3',
      title: 'Three-generator ramp',
      summary: 'Construct three resource generators before deploying tier-3 units.',
      sourceRef: 'step:1',
      lifetime: 'persistent',
      provenance: {
        origin: 'local_inference',
        derivedFrom: ['step:1'],
        verificationProofIds: [],
      },
    })
    overwrittenLedger = upsertLearnedRule(overwrittenLedger, {
      ruleId: 'economy_ramp_3',
      title: 'Overwritten unverified rumor',
      summary: 'Poisoned overwrite without provenance MUST NOT inherit old trusted provenance!',
      sourceRef: 'test:unverified_overwrite',
      lifetime: 'persistent',
    })
    expect(overwrittenLedger.rules.economy_ramp_3?.provenance).toBeUndefined()
    const overwriteSaved = await store.persistSessionForPolicy({
      gameId: 'semantic_overwrite_guard',
      runPolicy: readWritePolicy,
      result: {
        ...sealedResult,
        gameId: 'semantic_overwrite_guard',
        memoryLedgerSnapshot: overwrittenLedger,
        persistentRuleCandidates: [],
      },
    })
    expect(overwriteSaved?.rules.economy_ramp_3).toBeUndefined()
  })

  it('enforces Guardrail G3-B in CLI tuning/goalMode resolver (auto-selects v3.2 when promptMode omitted, preserves explicit v3.1, fail-fast on explicit legacy promptMode)', () => {
    const autoDefault = resolveEffectiveCliTuningAndGoalMode({
      cliGoalMode: 'autonomous',
    })
    expect(autoDefault.goalMode).toBe('autonomous')
    expect(autoDefault.runtimeTuning.promptMode).toBe('v3.2')

    const explicitV31 = resolveEffectiveCliTuningAndGoalMode({
      cliGoalMode: 'autonomous',
      tuningArg: '{"promptMode":"v3.1"}',
    })
    expect(explicitV31.runtimeTuning.promptMode).toBe('v3.1')

    expect(() => resolveEffectiveCliTuningAndGoalMode({
      cliGoalMode: 'autonomous',
      tuningArg: '{"promptMode":"v3.0"}',
    })).toThrow(/G3-B/)

    expect(() => resolveEffectiveCliTuningAndGoalMode({
      cliGoalMode: 'autonomous',
      tuningArg: '{"promptMode":"v1-sft-compat"}',
    })).toThrow(/G3-B/)
  })

  it('rejects direct store.save() bypasses carrying unverified external_hypothesis, borrowed proofs, or missing provenance (M13-1-R2 P0-03 / R08)', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'airi-m13-1-r2-prov-'))
    createdDirs.push(dir)
    const store = createPersistentGameMemoryStore({ storeDir: dir })

    // 1. Direct `external_hypothesis` in `store.save()` -> REJECTED!
    await expect(store.save({
      schemaVersion: 'persistent-game-memory.v1',
      provenanceSchemaVersion: 2,
      gameId: 'direct_save_guard',
      updatedAt: '2026-12-14T00:00:00.000Z',
      episodeCount: 1,
      rules: {
        poisoned_rule: {
          ruleId: 'poisoned_rule',
          title: 'Forum Rumor',
          summary: 'Unverified external rumor',
          sourceRef: 'epistemic:inc-1',
          lifetime: 'persistent',
          verifiedCount: 1,
          learnedAt: '2026-12-14T00:00:00.000Z',
          provenance: {
            origin: 'external_hypothesis',
            derivedFrom: ['hyp-unverified-1'],
            verificationProofIds: [],
          },
        },
      },
      macros: {},
      staticFacts: {},
      skills: {},
    })).rejects.toThrow(/fail-closed KnowledgeProvenance gate/)

    // 2. Missing `provenance` on `store.save()` -> REJECTED!
    await expect(store.save({
      schemaVersion: 'persistent-game-memory.v1',
      provenanceSchemaVersion: 2,
      gameId: 'direct_save_guard',
      updatedAt: '2026-12-14T00:00:00.000Z',
      episodeCount: 1,
      rules: {
        missing_prov_rule: {
          ruleId: 'missing_prov_rule',
          title: 'Missing Provenance',
          summary: 'Attempted direct save without provenance',
          sourceRef: 'local:test',
          lifetime: 'persistent',
          verifiedCount: 1,
          learnedAt: '2026-12-14T00:00:00.000Z',
        },
      },
      macros: {},
      staticFacts: {},
      skills: {},
    })).rejects.toThrow(/fail-closed KnowledgeProvenance gate/)

    // 3. Cross-borrowing `proof-A` (`hyp-A`) for a rule derived from `hyp-B` -> REJECTED!
    await expect(store.save({
      schemaVersion: 'persistent-game-memory.v1',
      provenanceSchemaVersion: 2,
      gameId: 'direct_save_guard',
      updatedAt: '2026-12-14T00:00:00.000Z',
      episodeCount: 1,
      verificationProofs: {
        'proof-A': {
          proofId: 'proof-A',
          hypothesisId: 'hyp-A',
          requestId: 'req-A',
          incidentId: 'inc-A',
          blockedGoalId: 'goal-A',
          timelineId: 'tl-A',
          timelineEpoch: 0,
          dispatchReceiptRefs: ['tx-1'],
          beforeEvidenceRefs: ['ev-before'],
          afterEvidenceRefs: ['ev-after'],
          matchedSignals: [{
            kind: 'predicate_became_true',
            predicate: { kind: 'text_matches', pattern: 'Door A Opened' },
          }],
          blockedObstacleResolved: true,
          verifiedMilestoneId: 'ms-door-a',
          attributionAccepted: true,
        },
      },
      rules: {
        borrowed_proof_rule: {
          ruleId: 'borrowed_proof_rule',
          title: 'Borrowed Proof',
          summary: 'Tries to persist hyp-B using proof-A',
          sourceRef: 'epistemic:inc-B',
          lifetime: 'persistent',
          verifiedCount: 1,
          learnedAt: '2026-12-14T00:00:00.000Z',
          provenance: {
            origin: 'verified_external_learning',
            derivedFrom: ['hyp-B'],
            verificationProofIds: ['proof-A'],
          },
        },
      },
      macros: {},
      staticFacts: {},
      skills: {},
    })).rejects.toThrow(/fail-closed KnowledgeProvenance gate/)

    // 4. Forged self-constructed `KnowledgeVerificationProof` (matching `hyp-forged-1` == `derivedFrom: ['hyp-forged-1']`
    //    and satisfying every structural field, WITHOUT kernel issuance or store HMAC attestation) -> REJECTED (`M13-1-R4 P0-02`)!
    await expect(store.save({
      schemaVersion: 'persistent-game-memory.v1',
      provenanceSchemaVersion: 2,
      gameId: 'direct_save_guard',
      updatedAt: '2026-12-14T00:00:00.000Z',
      episodeCount: 1,
      verificationProofs: {
        'proof-forged-1': {
          proofId: 'proof-forged-1',
          hypothesisId: 'hyp-forged-1',
          requestId: 'req-forged-1',
          incidentId: 'inc-forged-1',
          blockedGoalId: 'goal-forged-1',
          timelineId: 'tl-forged-1',
          timelineEpoch: 0,
          verifiedAtStep: 5,
          dispatchReceiptRefs: ['tx-forged-5'],
          beforeEvidenceRefs: ['ev-forged-before'],
          afterEvidenceRefs: ['ev-forged-after'],
          matchedSignals: [{
            kind: 'predicate_became_true',
            predicate: { kind: 'text_matches', pattern: 'Forged Gate Opened' },
          }],
          blockedObstacleResolved: true,
          verifiedMilestoneId: 'ms-forged-1',
          attributionAccepted: true,
        },
      },
      rules: {
        forged_proof_rule: {
          ruleId: 'forged_proof_rule',
          title: 'Self-Attested Forged Proof Rule',
          summary: 'Attempted to bypass kernel proof issuer by constructing proof in-caller',
          sourceRef: 'epistemic:inc-forged-1',
          lifetime: 'persistent',
          verifiedCount: 1,
          learnedAt: '2026-12-14T00:00:00.000Z',
          provenance: {
            origin: 'verified_external_learning',
            derivedFrom: ['hyp-forged-1'],
            verificationProofIds: ['proof-forged-1'],
          },
        },
      },
      macros: {},
      staticFacts: {},
      skills: {},
    })).rejects.toThrow(/unattested non-kernel KnowledgeVerificationProof|fail-closed KnowledgeProvenance gate/)

    // 5. Legacy unversioned local file (`provenanceSchemaVersion` absent) loads via `store.loadSync`,
    //    while smuggled external `sourceRef: 'epistemic:...'` inside a legacy unversioned file is rejected fail-closed (`P1-NEW-01` & `P0-03`)!
    const legacyCleanDir = join(dir, 'legacy_clean_game')
    await mkdir(legacyCleanDir, { recursive: true })
    await writeFile(join(legacyCleanDir, 'persistent-memory.json'), JSON.stringify({
      schemaVersion: 'persistent-game-memory.v1',
      gameId: 'legacy_clean_game',
      updatedAt: '2026-12-10T00:00:00.000Z',
      episodeCount: 2,
      rules: {
        legacy_local_rule: {
          ruleId: 'legacy_local_rule',
          title: 'Legacy Local Rule',
          summary: 'Observed purely locally in v1 store',
          sourceRef: 'step:4',
          lifetime: 'persistent',
          verifiedCount: 2,
          learnedAt: '2026-12-10T00:00:00.000Z',
        },
      },
      macros: {},
      staticFacts: {},
      skills: {},
    }), 'utf8')
    const migratedLegacy = store.loadSync('legacy_clean_game')
    expect(migratedLegacy?.provenanceSchemaVersion).toBe(2)
    expect(migratedLegacy?.rules.legacy_local_rule?.provenance?.origin).toBe('game_observation')

    const legacyPoisonedDir = join(dir, 'legacy_poisoned_game')
    await mkdir(legacyPoisonedDir, { recursive: true })
    await writeFile(join(legacyPoisonedDir, 'persistent-memory.json'), JSON.stringify({
      schemaVersion: 'persistent-game-memory.v1',
      gameId: 'legacy_poisoned_game',
      updatedAt: '2026-12-10T00:00:00.000Z',
      episodeCount: 1,
      rules: {
        smuggled_ext_rule: {
          ruleId: 'smuggled_ext_rule',
          title: 'Smuggled External Rule',
          summary: 'Downgraded provenanceSchemaVersion to smuggle external rule',
          sourceRef: 'epistemic:inc-smuggled',
          lifetime: 'persistent',
          verifiedCount: 1,
          learnedAt: '2026-12-10T00:00:00.000Z',
        },
      },
      macros: {},
      staticFacts: {},
      skills: {},
    }), 'utf8')
    expect(store.loadSync('legacy_poisoned_game')).toBeUndefined()
    expect(await store.load('legacy_poisoned_game')).toBeUndefined()
  })

  it('closes M13-1-R5 P0-02 C, P0-03 D, P1-R4-NEW-01, and P2-02: blocks caller-fabricated trusted sets, reloads real session-minted proofs across a fresh child Node process, rejects unreferenced forged proofs, migrates legacy v1 against persisted external-identity-registry, and commits payload + proofAttestations atomically in one file', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'airi-m13-1-r5-store-'))
    createdDirs.push(dir)
    const store = createPersistentGameMemoryStore({ storeDir: dir })

    // 1. Public `@proj-airi/game-agent-core` exposes ZERO public proof-minting / authority factory,
    //    and caller-constructed `trustedDispatchReceiptRefs` cannot mint an eligible payload for `store.save()`!
    expect('issueKernelVerificationProof' in coreExports).toBe(false)
    expect('createSessionKernelProofAuthority' in coreExports).toBe(false)

    const forgedProof: KnowledgeVerificationProof = {
      proofId: 'proof-caller-forged',
      domainId: 'r5_atomic_store_game',
      hypothesisId: 'hyp-caller-forged',
      requestId: 'req-caller-forged',
      incidentId: 'inc-caller-forged',
      blockedGoalId: 'goal-caller-forged',
      timelineId: 'tl-caller-forged',
      timelineEpoch: 0,
      verifiedAtStep: 3,
      dispatchReceiptRefs: ['tx-caller-3'],
      beforeEvidenceRefs: ['obs-caller-before'],
      afterEvidenceRefs: ['obs-caller-after'],
      matchedSignals: [{
        kind: 'predicate_became_true',
        predicate: { kind: 'text_matches', pattern: 'Caller Forged Gate' },
      }],
      blockedObstacleResolved: true,
      verifiedMilestoneId: 'ms-caller-forged',
      attributionAccepted: true,
    }
    const callerLedger = createGenericMemoryLedger()
    callerLedger.rules.caller_forged_rule = {
      ruleId: 'caller_forged_rule',
      title: 'Caller Forged Rule',
      summary: 'Constructed with caller-supplied trusted sets',
      sourceRef: 'epistemic:inc-caller-forged',
      lifetime: 'persistent',
      verifiedCount: 2,
      learnedAt: '2026-12-14T00:00:00.000Z',
      provenance: {
        origin: 'verified_external_learning',
        derivedFrom: ['hyp-caller-forged'],
        verificationProofIds: ['proof-caller-forged'],
        externalAncestorIds: ['hyp-caller-forged'],
      },
    }
    const mergedWithCallerSets = mergeSessionIntoPersistentMemory(undefined, {
      gameId: 'r5_atomic_store_game',
      memoryLedger: callerLedger,
      verificationProofs: { 'proof-caller-forged': forgedProof },
      trustedDispatchReceiptRefs: new Set(['tx-caller-3']),
      trustedEvidenceRefs: new Set(['obs-caller-before', 'obs-caller-after']),
      resolvedGoalIds: new Set(['goal-caller-forged']),
    })
    expect(Object.keys(mergedWithCallerSets.rules)).toEqual([])

    // 2. Real session-minted proof persisted via `store.persistSessionForPolicy()` writes single-file `proofAttestations`
    //    AND reloads cleanly in a BRAND-NEW child Node process (where in-memory `KERNEL_ISSUED_PROOF_DIGESTS` is empty)!
    let turn = 0
    const makeObs = (opened: boolean): AtomicSurfaceObservation => ({
      observationId: opened ? 'obs-r5-1' : 'obs-r5-0',
      surfaceHash: opened ? 'rev-r5-open' : 'rev-r5-closed',
      url: 'https://mock.local/r5-store',
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: opened ? 'R5_PORTCULLIS_RAISED' : 'R5_PORTCULLIS_SEALED' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Pull Winch', disabled: false, bbox: { x: 20, y: 20, width: 120, height: 36 } }],
      diffFromPrevious: {
        changed: opened,
        addedElements: [],
        removedElements: [],
        changedElements: [],
        addedTextSnippets: opened ? ['R5_PORTCULLIS_RAISED'] : [],
        removedTextSnippets: [],
      },
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [opened ? 'ev-r5-1' : 'ev-r5-0'],
    })
    let curObs = makeObs(false)
    const rwPolicy: RunPolicy = createAutonomousCampaignRunPolicy({
      crossEpisodeMemory: 'read_write',
      epistemic: {
        mode: 'proactive',
        capabilities: ['epistemic.search'],
        persistVerifiedKnowledge: true,
      },
    })
    const liveRes = await runAtomicGameAgentSession({
      profile: {
        profileId: 'r5-store-prof',
        gameId: 'r5_atomic_store_game',
        displayName: 'R5 Store Session Mint',
        entryUrl: 'https://mock.local/r5-store',
        goal: 'Raise portcullis.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{
          objectiveId: 'goal-r5-portcullis',
          title: 'Raise Portcullis',
          advanceWhen: { kind: 'text_matches', pattern: 'R5_PORTCULLIS_RAISED' },
          maxStepsBudget: 4,
        }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curObs,
        executeAction: async () => {
          curObs = makeObs(true)
          return { dispatched: true, actionSummary: 'click Pull Winch', afterObservation: curObs, evidenceRefs: ['ev-r5-act'] }
        },
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [{
          // Deliberately uses `'curator:ext_laundered_77'`, which MATCHES `KNOWN_LEGACY_LOCAL_SOURCEREF_RE`
          // (`^curator:[\w.:-]+$`) so only `.external-identity-registry.json` can distinguish it from a local curator token!
          hypothesisId: 'curator:ext_laundered_77',
          blockedGoalId: 'goal-r5-portcullis',
          targetPredicate: { kind: 'text_matches', pattern: 'R5_PORTCULLIS_RAISED' },
        }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          turn += 1
          if (turn === 1 || turn === 2) {
            return {
              requestId: inv.requestId,
              adapterId: 'r5-store-m',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.record_rule',
                input: {
                  ruleId: 'historical_local_rule',
                  title: 'Historical Local Rule',
                  summary: 'In-game observed lever timing from episode 1',
                  sourceRef: 'step:1',
                  lifetime: 'persistent',
                },
                rationale: 'Record local rule twice to reach persistent verifiedCount=2.',
              }),
              latencyMs: 1,
            }
          }
          if (turn === 3) {
            return {
              requestId: inv.requestId,
              adapterId: 'r5-store-m',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: {}, rationale: 'Research.' }),
              latencyMs: 1,
            }
          }
          if (turn === 4) {
            return {
              requestId: inv.requestId,
              adapterId: 'r5-store-m',
              model: 'mock',
              output: JSON.stringify({
                mode: 'tool_call',
                capability: 'memory.record_rule',
                input: {
                  ruleId: 'verified_winch_rule',
                  title: 'Verified Winch Rule',
                  summary: 'Pulling winch raises R5 portcullis',
                  sourceRef: 'curator:ext_laundered_77',
                  lifetime: 'persistent',
                },
                rationale: 'Record rule.',
              }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'r5-store-m',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'Pull winch.' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      runPolicy: rwPolicy,
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 5 } },
    })

    const persisted = await store.persistSessionForPolicy({
      gameId: 'r5_atomic_store_game',
      runPolicy: rwPolicy,
      result: liveRes,
    })
    expect(Object.keys(persisted?.rules ?? {}).sort()).toEqual(['historical_local_rule', 'verified_winch_rule'])
    const savedFilePath = store.resolveFilePath('r5_atomic_store_game')
    const rawSavedEnvelopeText = await readFile(savedFilePath, 'utf8')
    const rawSavedEnvelope = JSON.parse(rawSavedEnvelopeText) as {
      proofAttestations?: Record<string, string>
      envelopeAttestation?: string
    }
    expect(Object.keys(rawSavedEnvelope.proofAttestations ?? {}).length).toBe(1)
    expect(typeof rawSavedEnvelope.envelopeAttestation).toBe('string')
    expect(existsSync(`${savedFilePath}.proof-hmac.json`)).toBe(false)

    // Spawn a fresh child Node process to prove cross-process cold-start reload AND real `runAtomicGameAgentSession`
    // cold-start hydration + re-persistence succeed via unforgeable Store <-> Core attestation (`P0-02 C.1 & D`)!
    const hereDir = dirname(fileURLToPath(import.meta.url))
    const distNodePath = resolve(hereDir, '../dist/index.mjs')
    const distCorePath = resolve(hereDir, '../../game-agent-core/dist/index.mjs')
    expect(existsSync(distNodePath)).toBe(true)
    expect(existsSync(distCorePath)).toBe(true)
    const distModuleUrl = pathToFileURL(distNodePath).href
    const distCoreUrl = pathToFileURL(distCorePath).href
    const childOut = execFileSync(
      process.execPath,
      [
        '--input-type=module',
        '-e',
        `import { createPersistentGameMemoryStore } from ${JSON.stringify(distModuleUrl)};`
        + `import { runAtomicGameAgentSession, createAutonomousCampaignRunPolicy } from ${JSON.stringify(distCoreUrl)};`
        + `const s = createPersistentGameMemoryStore({ storeDir: ${JSON.stringify(dir)} });`
        + `const loaded = await s.load('r5_atomic_store_game');`
        + `const pol = createAutonomousCampaignRunPolicy({ crossEpisodeMemory: 'read_write', epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true } });`
        + `const obs = { observationId: 'c0', surfaceHash: 'rev-c0', viewport: { width: 800, height: 600 }, hasCanvas: false, hasActiveDialog: false, visibleTextBlocks: [{ region: 'main', text: 'Ready' }], elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Go', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }], capturedAt: '2026-12-14T00:00:00.000Z', evidenceRefs: [] };`
        + `const unsealedClone = structuredClone(loaded);`
        + `const unsealedSession = await runAtomicGameAgentSession({ profile: { profileId: 'p', gameId: 'r5_atomic_store_game', displayName: 'P', entryUrl: 'https://mock.local', goal: 'G', safetyPolicy: { forbiddenTextPatterns: [] } }, driver: { capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] }, observe: async () => obs, executeAction: async () => ({ dispatched: true, actionSummary: 'click Go', afterObservation: obs, evidenceRefs: [] }) }, modelAdapter: { invoke: async inv => ({ requestId: inv.requestId, adapterId: 'm', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'go' }), latencyMs: 1 }) }, persistentMemory: unsealedClone, persistentMemoryVerifier: s.verifier, arm: 'airi-tiered-full', maxSteps: 1, runPolicy: pol, tuning: { promptMode: 'v3.2' } });`
        + `const noVerifierSession = await runAtomicGameAgentSession({ profile: { profileId: 'p', gameId: 'r5_atomic_store_game', displayName: 'P', entryUrl: 'https://mock.local', goal: 'G', safetyPolicy: { forbiddenTextPatterns: [] } }, driver: { capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] }, observe: async () => obs, executeAction: async () => ({ dispatched: true, actionSummary: 'click Go', afterObservation: obs, evidenceRefs: [] }) }, modelAdapter: { invoke: async inv => ({ requestId: inv.requestId, adapterId: 'm', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'go' }), latencyMs: 1 }) }, persistentMemory: loaded, arm: 'airi-tiered-full', maxSteps: 1, runPolicy: pol, tuning: { promptMode: 'v3.2' } });`
        + `const coldSession = await runAtomicGameAgentSession({ profile: { profileId: 'p', gameId: 'r5_atomic_store_game', displayName: 'P', entryUrl: 'https://mock.local', goal: 'G', safetyPolicy: { forbiddenTextPatterns: [] } }, driver: { capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] }, observe: async () => obs, executeAction: async () => ({ dispatched: true, actionSummary: 'click Go', afterObservation: obs, evidenceRefs: [] }) }, modelAdapter: { invoke: async inv => ({ requestId: inv.requestId, adapterId: 'm', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'go' }), latencyMs: 1 }) }, persistentMemory: loaded, persistentMemoryVerifier: s.verifier, arm: 'airi-tiered-full', maxSteps: 1, runPolicy: pol, tuning: { promptMode: 'v3.2' } });`
        + `const reSaved = await s.persistSessionForPolicy({ gameId: 'r5_atomic_store_game', runPolicy: pol, result: coldSession });`
        + `await s.save(loaded);`
        + `console.log(JSON.stringify({ loadedRules: Object.keys(loaded?.rules ?? {}).sort(), unsealedRules: Object.keys(unsealedSession.memoryLedgerSnapshot.rules).sort(), noVerifierRules: Object.keys(noVerifierSession.memoryLedgerSnapshot.rules).sort(), coldSessionRules: Object.keys(coldSession.memoryLedgerSnapshot.rules).sort(), reSavedRules: Object.keys(reSaved?.rules ?? {}).sort(), proofs: Object.keys(reSaved?.verificationProofs ?? {}).length }));`,
      ],
      { encoding: 'utf8' },
    ).trim()
    expect(JSON.parse(childOut)).toEqual({
      loadedRules: ['historical_local_rule', 'verified_winch_rule'],
      unsealedRules: [],
      noVerifierRules: [],
      coldSessionRules: ['historical_local_rule', 'verified_winch_rule'],
      reSavedRules: ['historical_local_rule', 'verified_winch_rule'],
      proofs: 1,
    })

    // 3. Unreferenced forged proof mixed into `verificationProofs` alongside purely local rules -> REJECTED by `save()` AND `load()`!
    const localOnlyPayload = {
      schemaVersion: 'persistent-game-memory.v1' as const,
      provenanceSchemaVersion: 2 as const,
      gameId: 'r5_unreferenced_forged_game',
      updatedAt: '2026-12-14T00:00:00.000Z',
      episodeCount: 1,
      verificationProofs: {
        'proof-unreferenced-forged': {
          ...forgedProof,
          proofId: 'proof-unreferenced-forged',
          domainId: 'r5_unreferenced_forged_game',
        },
      },
      rules: {
        pure_local_rule: {
          ruleId: 'pure_local_rule',
          title: 'Pure Local Rule',
          summary: 'Local rule accompanied by unreferenced forged proof in registry',
          sourceRef: 'step:2',
          lifetime: 'persistent' as const,
          verifiedCount: 2,
          learnedAt: '2026-12-14T00:00:00.000Z',
          provenance: {
            origin: 'local_inference' as const,
            derivedFrom: ['step:2'],
            verificationProofIds: [],
          },
        },
      },
      macros: {},
      staticFacts: {},
      skills: {},
    }
    await expect(store.save(localOnlyPayload)).rejects.toThrow(/unattested non-kernel|verificationProofs registry rejected/)
    const unrefFile = store.resolveFilePath('r5_unreferenced_forged_game')
    await mkdir(dirname(unrefFile), { recursive: true })
    await writeFile(unrefFile, JSON.stringify({ ...localOnlyPayload, proofAttestations: {} }), 'utf8')
    expect(() => store.loadSync('r5_unreferenced_forged_game')).toThrow(PersistentMemoryCorruptionError)
    await expect(store.load('r5_unreferenced_forged_game')).rejects.toThrow(PersistentMemoryCorruptionError)

    // 4. Positive + Negative Control for legacy v1 migration against `.external-identity-registry.json` (`P0-03 D` & `P2-02`):
    //    - Positive control: `'curator:ext_laundered_77'` matches `KNOWN_LEGACY_LOCAL_SOURCEREF_RE`, so on an UNREGISTERED
    //      gameId `'v1_unregistered_control_game'`, v1 migration SUCCEEDS (`rules` contains `'downgraded_smuggled_rule'`).
    //    - Negative control: on `'r5_atomic_store_game'` (where `'curator:ext_laundered_77'` WAS registered in
    //      `.external-identity-registry.json`), the EXACT SAME v1 payload is REJECTED fail-closed by `loadSync()` and `load()`!
    const makeLegacyV1Payload = (targetGameId: string) => ({
      schemaVersion: 'persistent-game-memory.v1',
      gameId: targetGameId,
      updatedAt: '2026-12-14T00:10:00.000Z',
      episodeCount: 2,
      rules: {
        downgraded_smuggled_rule: {
          ruleId: 'downgraded_smuggled_rule',
          title: 'Downgraded Local-Regex-Matching External Token',
          summary: 'Attempted to launder registered external token matching curator:* regex via v1 migration',
          sourceRef: 'curator:ext_laundered_77',
          lifetime: 'persistent',
          verifiedCount: 2,
          learnedAt: '2026-12-14T00:10:00.000Z',
        },
      },
      macros: {},
      staticFacts: {},
      skills: {},
    })
    const controlV1Path = store.resolveFilePath('v1_unregistered_control_game')
    await mkdir(dirname(controlV1Path), { recursive: true })
    await writeFile(controlV1Path, JSON.stringify(makeLegacyV1Payload('v1_unregistered_control_game')), 'utf8')
    expect(Object.keys(store.loadSync('v1_unregistered_control_game')?.rules ?? {})).toEqual(['downgraded_smuggled_rule'])

    await writeFile(savedFilePath, JSON.stringify(makeLegacyV1Payload('r5_atomic_store_game')), 'utf8')
    expect(() => store.loadSync('r5_atomic_store_game')).toThrow(PersistentMemoryCorruptionError)
    await expect(store.load('r5_atomic_store_game')).rejects.toThrow(PersistentMemoryCorruptionError)

    // 4b. Warm-process vs cold-process parity when disk `proofAttestations` is missing/corrupted (`M13-1-R6 P0-02 C`):
    //     Even in THIS warm process (where `liveRes` just minted the proof into `KERNEL_ISSUED_PROOF_DIGESTS`),
    //     corrupting `proofAttestations` on disk MUST throw `PersistentMemoryCorruptionError` identically to cold-start!
    await writeFile(savedFilePath, `${JSON.stringify({ ...persisted!, proofAttestations: {} }, null, 2)}\n`, 'utf8')
    expect(() => store.loadSync('r5_atomic_store_game')).toThrow(PersistentMemoryCorruptionError)
    await expect(store.load('r5_atomic_store_game')).rejects.toThrow(PersistentMemoryCorruptionError)

    // 5. Real mid-write (`writeFile` ENOSPC) & pre-replace (`rename` EACCES) fault injection on a REAL kernel-sealed
    //    session with SEPARATE isolated-baseline post-fault child-Node FULL cold-start loops (`M13-1-R8 P0-02/P0-03/P2-02`)!
    //    Each post-fault child executes: `load -> runAtomicGameAgentSession(persistentMemoryVerifier: s.verifier)` ->
    //    mint new local + newly verified external rule -> `persistSessionForPolicy` -> 2nd cold `load`,
    //    proving historical + current-timeline proofs BOTH survive AND `verifiedCount` NEVER inflates on re-merge!
    await writeFile(savedFilePath, rawSavedEnvelopeText, 'utf8')

    // First prove direct `store.save()` with an unattested `step:999` rule is rejected fail-closed (`M13-1-R8 P0-02 ③`),
    // AND prove missing `envelopeAttestation` / missing `.proof-authority.key` / cross-store verifier are rejected fail-closed!
    const forgedLocalStepPayload = {
      ...structuredClone(persisted!),
      registeredLocalProvenanceIds: [...new Set([...(persisted!.registeredLocalProvenanceIds ?? []), 'step:999'])],
      rules: {
        ...structuredClone(persisted!.rules),
        forged_unattested_step_rule: {
          ruleId: 'forged_unattested_step_rule',
          title: 'Forged Step 999 Rule',
          summary: 'Caller-injected local provenance not attested by kernel or disk store.',
          sourceRef: 'step:999',
          lifetime: 'persistent' as const,
          verifiedCount: 2,
          learnedAt: '2026-12-14T00:15:00.000Z',
          provenance: {
            origin: 'local_inference' as const,
            derivedFrom: ['step:999'],
            verificationProofIds: [],
          },
        },
      },
    }
    await expect(store.save(forgedLocalStepPayload)).rejects.toThrow(/rejected by fail-closed KnowledgeProvenance gate/)

    // `M13-1-R8 P0-02 ①`: Confirm `./internal-store-bridge` public subpath & file are completely deleted!
    const corePkgJson = JSON.parse(await readFile(resolve(hereDir, '../../game-agent-core/package.json'), 'utf8')) as {
      exports?: Record<string, unknown>
    }
    expect(corePkgJson.exports?.['./internal-store-bridge']).toBeUndefined()
    expect(existsSync(resolve(hereDir, '../../game-agent-core/src/internal-store-bridge.ts'))).toBe(false)

    // `M13-1-R8 P0-02 ①②`: Cross-store verifier MUST NOT hydrate payloads loaded from another store!
    const foreignStoreDir = await mkdtemp(join(tmpdir(), 'airi-m13-1-r8-foreign-store-'))
    createdDirs.push(foreignStoreDir)
    const foreignStore = createPersistentGameMemoryStore({ storeDir: foreignStoreDir })
    const loadedFromPrimary = await store.load('r5_atomic_store_game')
    expect(loadedFromPrimary).toBeDefined()
    const obsBasic: AtomicSurfaceObservation = {
      observationId: 'r8-foreign-obs-0',
      surfaceHash: 'rev-r8-foreign-0',
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: 'Ready' }],
      elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Go', disabled: false, bbox: { x: 10, y: 10, width: 80, height: 30 } }],
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: ['ev-foreign-0'],
    }
    const foreignVerifierSession = await runAtomicGameAgentSession({
      profile: {
        profileId: 'p-foreign',
        gameId: 'r5_atomic_store_game',
        displayName: 'P Foreign',
        entryUrl: 'https://mock.local/foreign',
        goal: 'Test foreign verifier rejection.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => obsBasic,
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Go', afterObservation: obsBasic, evidenceRefs: ['ev-foreign-1'] }),
      },
      modelAdapter: {
        invoke: async inv => ({
          requestId: inv.requestId,
          adapterId: 'foreign-m',
          model: 'mock',
          output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'go' }),
          latencyMs: 1,
        }),
      },
      persistentMemory: loadedFromPrimary,
      persistentMemoryVerifier: foreignStore.verifier,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      runPolicy: rwPolicy,
      tuning: { promptMode: 'v3.2' },
    })
    expect(Object.keys(foreignVerifierSession.memoryLedgerSnapshot?.rules ?? {})).toEqual([])

    // `M13-1-R8 P0-02 ①②`: Stripping `envelopeAttestation` OR removing `.proof-authority.key` on v2 file throws
    // `PersistentMemoryCorruptionError`, AND `load()`/`loadSync()` NEVER auto-creates `.proof-authority.key`!
    const noAttestDir = await mkdtemp(join(tmpdir(), 'airi-m13-1-r8-no-attest-'))
    createdDirs.push(noAttestDir)
    const noAttestStore = createPersistentGameMemoryStore({ storeDir: noAttestDir })
    const noAttestFile = noAttestStore.resolveFilePath('r5_atomic_store_game')
    await mkdir(dirname(noAttestFile), { recursive: true })
    const strippedEnvelope = JSON.parse(rawSavedEnvelopeText) as Record<string, unknown>
    delete strippedEnvelope.envelopeAttestation
    await writeFile(noAttestFile, JSON.stringify(strippedEnvelope, null, 2), 'utf8')
    expect(() => noAttestStore.loadSync('r5_atomic_store_game')).toThrow(PersistentMemoryCorruptionError)
    await expect(noAttestStore.load('r5_atomic_store_game')).rejects.toThrow(PersistentMemoryCorruptionError)
    expect(existsSync(join(noAttestDir, '.proof-authority.key'))).toBe(false)

    // Missing `.proof-authority.key` even with intact `envelopeAttestation` MUST throw and MUST NOT create a key!
    await writeFile(noAttestFile, rawSavedEnvelopeText, 'utf8')
    expect(() => noAttestStore.loadSync('r5_atomic_store_game')).toThrow(PersistentMemoryCorruptionError)
    await expect(noAttestStore.load('r5_atomic_store_game')).rejects.toThrow(PersistentMemoryCorruptionError)
    expect(existsSync(join(noAttestDir, '.proof-authority.key'))).toBe(false)

    // Legacy v1 file with attacker-planted `registeredLocalProvenanceIds` gets ZERO v2 registry credit and NEVER creates key!
    const v1SmuggleDir = await mkdtemp(join(tmpdir(), 'airi-m13-1-r8-v1-smuggle-'))
    createdDirs.push(v1SmuggleDir)
    const v1SmuggleStore = createPersistentGameMemoryStore({ storeDir: v1SmuggleDir })
    const v1SmuggleFile = v1SmuggleStore.resolveFilePath('v1_smuggle_game')
    await mkdir(dirname(v1SmuggleFile), { recursive: true })
    await writeFile(v1SmuggleFile, JSON.stringify({
      schemaVersion: 'persistent-game-memory.v1',
      gameId: 'v1_smuggle_game',
      updatedAt: '2026-12-14T00:00:00.000Z',
      episodeCount: 1,
      registeredLocalProvenanceIds: ['step:999', 'attacker:token'],
      rules: {},
      macros: {},
      staticFacts: {},
      skills: {},
    }), 'utf8')
    const loadedV1Smuggle = await v1SmuggleStore.load('v1_smuggle_game')
    expect(loadedV1Smuggle?.registeredLocalProvenanceIds ?? []).toEqual([])
    expect(existsSync(join(v1SmuggleDir, '.proof-authority.key'))).toBe(false)

    const secondSealedSession = await runKernelSealedSessionResult({
      gameId: 'r5_atomic_store_game',
      ruleId: 'second_valid_local_rule',
      ruleTitle: 'Second Valid Local Rule',
      ruleSummary: 'Real kernel-sealed session reaching writeFile and rename stages inside saveUnlocked',
    })

    const runPostFaultChildColdLoop = (targetStoreDir: string, tag: string) => JSON.parse(execFileSync(
      process.execPath,
      [
        '--input-type=module',
        '-e',
        `import { createPersistentGameMemoryStore } from ${JSON.stringify(distModuleUrl)};`
        + `import { runAtomicGameAgentSession, createAutonomousCampaignRunPolicy } from ${JSON.stringify(distCoreUrl)};`
        + `const s = createPersistentGameMemoryStore({ storeDir: ${JSON.stringify(targetStoreDir)} });`
        + `const loadedBefore = await s.load('r5_atomic_store_game');`
        + `const prevHistCount = loadedBefore?.rules.historical_local_rule?.verifiedCount ?? 0;`
        + `const prevWinchCount = loadedBefore?.rules.verified_winch_rule?.verifiedCount ?? 0;`
        + `const pol = createAutonomousCampaignRunPolicy({ crossEpisodeMemory: 'read_write', epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true } });`
        + `let raised = false; let seq = 0;`
        + `const mkObs = () => ({ observationId: 'cf-' + (++seq), surfaceHash: 'rev-cf-' + (raised ? 'open' : 'shut') + '-' + seq, url: 'https://mock.local/cf', viewport: { width: 800, height: 600 }, hasCanvas: false, hasActiveDialog: false, visibleTextBlocks: [{ region: 'main', text: raised ? 'Bridge lowered' : 'Bridge raised' }], elements: [{ ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Lower Bridge', disabled: false, bbox: { x: 10, y: 10, width: 120, height: 32 } }, { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Inspect Bridge', disabled: false, bbox: { x: 150, y: 10, width: 120, height: 32 } }], layerV2: { semantic: { 'entity:drawbridge.lowered': raised } }, diffFromPrevious: { changed: true, addedElements: [], removedElements: [], changedElements: [], addedTextSnippets: [], removedTextSnippets: [] }, capturedAt: '2026-12-14T00:00:00.000Z', evidenceRefs: ['ev-cf-' + seq] });`
        + `let cur = mkObs(); let turn = 0;`
        + `const coldRes = await runAtomicGameAgentSession({`
        + `  profile: { profileId: 'p-cf', gameId: 'r5_atomic_store_game', displayName: 'CF', entryUrl: 'https://mock.local/cf', goal: 'Lower bridge.', safetyPolicy: { forbiddenTextPatterns: [] }, initialSubgoals: [{ objectiveId: 'lower-drawbridge', title: 'Lower Drawbridge', advanceWhen: { kind: 'entity_attr_equals', entityKey: 'drawbridge', attr: 'lowered', expected: true }, maxStepsBudget: 4 }] },`
        + `  driver: { capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] }, observe: async () => cur, executeAction: async () => { raised = true; cur = mkObs(); return { dispatched: true, actionSummary: 'click Lower Bridge', afterObservation: cur, evidenceRefs: ['ev-cf-act'] } } },`
        + `  externalHypothesisProvider: async () => ({ status: 'hypotheses_staged', hypotheses: [{ hypothesisId: 'hyp-cf-bridge-' + ${JSON.stringify(tag)}, blockedGoalId: 'lower-drawbridge', targetPredicate: { kind: 'entity_attr_equals', entityKey: 'drawbridge', attr: 'lowered', expected: true } }] }),`
        + `  modelAdapter: { invoke: async (inv) => { turn += 1; if (turn === 1) return { requestId: inv.requestId, adapterId: 'cf-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'memory.record_rule', input: { ruleId: ${JSON.stringify(`post_${tag}_local_rule`)}, title: 'Post-fault Local', summary: 'Local rule recorded after fault recovery', lifetime: 'persistent' }, rationale: 'local' }), latencyMs: 1 }; if (turn === 2) return { requestId: inv.requestId, adapterId: 'cf-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: { query: 'drawbridge' }, rationale: 'search' }), latencyMs: 1 }; if (turn === 3) return { requestId: inv.requestId, adapterId: 'cf-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'memory.record_rule', input: { ruleId: ${JSON.stringify(`post_${tag}_ext_rule`)}, title: 'Post-fault Verified Ext', summary: 'Verified drawbridge hypothesis after fault recovery', lifetime: 'persistent' }, rationale: 'ext' }), latencyMs: 1 }; return { requestId: inv.requestId, adapterId: 'cf-m', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'act' }), latencyMs: 1 }; } },`
        + `  persistentMemory: loadedBefore, persistentMemoryVerifier: s.verifier, arm: 'airi-tiered-full', maxSteps: 1, campaignMode: true, runPolicy: pol, tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 6 } }`
        + `});`
        + `await s.persistSessionForPolicy({ gameId: 'r5_atomic_store_game', runPolicy: pol, result: coldRes });`
        + `const s2 = createPersistentGameMemoryStore({ storeDir: ${JSON.stringify(targetStoreDir)} });`
        + `const reloaded = await s2.load('r5_atomic_store_game');`
        + `console.log(JSON.stringify({`
        + `  beforeEpisodeCount: loadedBefore?.episodeCount,`
        + `  afterEpisodeCount: reloaded?.episodeCount,`
        + `  rules: Object.keys(reloaded?.rules ?? {}).sort(),`
        + `  proofs: Object.keys(reloaded?.verificationProofs ?? {}).length,`
        + `  histCountDelta: (reloaded?.rules.historical_local_rule?.verifiedCount ?? 0) - prevHistCount,`
        + `  winchCountDelta: (reloaded?.rules.verified_winch_rule?.verifiedCount ?? 0) - prevWinchCount`
        + `}));`,
      ],
      { encoding: 'utf8' },
    ).trim())

    // (a) Mid-write interruption (`writeFile` ENOSPC) on isolated copy of clean baseline ->
    //     post-fault child Node runs full cold-start hydrate + mint new local & verified external rules + persist + 2nd cold load!
    const enospcDir = await mkdtemp(join(tmpdir(), 'airi-m13-1-r8-enospc-'))
    createdDirs.push(enospcDir)
    await writeFile(join(enospcDir, '.proof-authority.key'), await readFile(join(dir, '.proof-authority.key')))
    const enospcStoreBase = createPersistentGameMemoryStore({ storeDir: enospcDir })
    const enospcFilePath = enospcStoreBase.resolveFilePath('r5_atomic_store_game')
    await mkdir(dirname(enospcFilePath), { recursive: true })
    await writeFile(enospcFilePath, rawSavedEnvelopeText, 'utf8')

    let midWriteEntered = false
    const midWriteFaultStore = createPersistentGameMemoryStore({
      storeDir: enospcDir,
      fsOverrides: {
        writeFile: async (targetPath, data, enc) => {
          const pathStr = String(targetPath)
          if (pathStr.endsWith('.tmp') && pathStr.includes('persistent-memory.json.')) {
            midWriteEntered = true
            await writeFile(pathStr, String(data).slice(0, 40), enc)
            throw Object.assign(new Error('ENOSPC: simulated mid-write disk exhaustion'), { code: 'ENOSPC' })
          }
          return writeFile(targetPath, data, enc)
        },
      },
    })
    await expect(midWriteFaultStore.persistSessionForPolicy({
      gameId: 'r5_atomic_store_game',
      runPolicy: rwPolicy,
      result: secondSealedSession,
    })).rejects.toThrow(/ENOSPC/)
    expect(midWriteEntered).toBe(true)
    const gameDirEntriesAfterMidWrite = await readdir(dirname(enospcFilePath))
    expect(gameDirEntriesAfterMidWrite.some(name => name.endsWith('.tmp'))).toBe(true)
    expect(enospcStoreBase.loadSync('r5_atomic_store_game')?.episodeCount).toBe(1)
    expect(runPostFaultChildColdLoop(enospcDir, 'enospc')).toEqual({
      beforeEpisodeCount: 1,
      afterEpisodeCount: 2,
      rules: ['historical_local_rule', 'post_enospc_ext_rule', 'post_enospc_local_rule', 'verified_winch_rule'],
      proofs: 2,
      histCountDelta: 0,
      winchCountDelta: 0,
    })

    // (b) Separate isolated directory for atomic `rename` failure (`EACCES`) ->
    //     independent post-fault child Node runs full cold-start hydrate + mint new local & verified external rules + persist + 2nd cold load!
    const eaccesDir = await mkdtemp(join(tmpdir(), 'airi-m13-1-r8-eacces-'))
    createdDirs.push(eaccesDir)
    await writeFile(join(eaccesDir, '.proof-authority.key'), await readFile(join(dir, '.proof-authority.key')))
    const eaccesStoreBase = createPersistentGameMemoryStore({ storeDir: eaccesDir })
    const eaccesFilePath = eaccesStoreBase.resolveFilePath('r5_atomic_store_game')
    await mkdir(dirname(eaccesFilePath), { recursive: true })
    await writeFile(eaccesFilePath, rawSavedEnvelopeText, 'utf8')

    let renameEntered = false
    const renameFaultStore = createPersistentGameMemoryStore({
      storeDir: eaccesDir,
      fsOverrides: {
        rename: async (_oldPath, newPath) => {
          if (String(newPath) === eaccesFilePath) {
            renameEntered = true
            throw Object.assign(new Error('EACCES: simulated atomic rename failure'), { code: 'EACCES' })
          }
          return Promise.resolve()
        },
      },
    })
    await expect(renameFaultStore.persistSessionForPolicy({
      gameId: 'r5_atomic_store_game',
      runPolicy: rwPolicy,
      result: secondSealedSession,
    })).rejects.toThrow(/EACCES/)
    expect(renameEntered).toBe(true)
    const intactAfterRenameFault = eaccesStoreBase.loadSync('r5_atomic_store_game')
    expect(intactAfterRenameFault?.episodeCount).toBe(1)
    expect(Object.keys(intactAfterRenameFault?.rules ?? {}).sort()).toEqual(['historical_local_rule', 'verified_winch_rule'])
    expect(runPostFaultChildColdLoop(eaccesDir, 'eacces')).toEqual({
      beforeEpisodeCount: 1,
      afterEpisodeCount: 2,
      rules: ['historical_local_rule', 'post_eacces_ext_rule', 'post_eacces_local_rule', 'verified_winch_rule'],
      proofs: 2,
      histCountDelta: 0,
      winchCountDelta: 0,
    })

    // Deleting the last verified external rule & proof atomically commits `proofAttestations: {}` in the same file
    await store.save({
      schemaVersion: 'persistent-game-memory.v1',
      provenanceSchemaVersion: 2,
      gameId: 'r5_atomic_store_game',
      updatedAt: '2026-12-14T00:20:00.000Z',
      episodeCount: 3,
      rules: {},
      macros: {},
      staticFacts: {},
      skills: {},
    })
    const rawAfterDeleteLastProof = JSON.parse(await readFile(savedFilePath, 'utf8')) as {
      proofAttestations?: Record<string, string>
      verificationProofs?: Record<string, unknown>
    }
    expect(rawAfterDeleteLastProof.proofAttestations).toEqual({})
    expect(rawAfterDeleteLastProof.verificationProofs).toBeUndefined()
    expect(store.loadSync('r5_atomic_store_game')?.rules).toEqual({})
  })

  it('closes M13-1-FINAL P0-02 ① & P1-R4-NEW-01: rejects tampered crossEpisodePriorsJson/episodeCount/updatedAt and never writes .external-identity-registry.json before atomic primary rename succeeds', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'airi-m13-1-final-store-'))
    createdDirs.push(dir)
    const store = createPersistentGameMemoryStore({ storeDir: dir })
    const rwPolicy = createAutonomousCampaignRunPolicy({
      crossEpisodeMemory: 'read_write',
      epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
    })
    const initialRes = await runKernelSealedSessionResult({
      gameId: 'final_store_guard',
      ruleId: 'baseline_local_rule',
      ruleTitle: 'Baseline Local Rule',
      ruleSummary: 'Keep safe baseline intact across faults.',
    })
    const saved = await store.persistSessionForPolicy({
      gameId: 'final_store_guard',
      runPolicy: rwPolicy,
      result: initialRes,
    })
    expect(saved?.rules.baseline_local_rule).toBeDefined()
    const filePath = store.resolveFilePath('final_store_guard')
    const intactRaw = await readFile(filePath, 'utf8')

    // `P0-02 ①`: Tampering `crossEpisodePriorsJson`, `episodeCount`, or `updatedAt` with existing valid `.proof-authority.key` MUST throw!
    for (const patch of [
      { crossEpisodePriorsJson: '{"tampered":true}' },
      { episodeCount: 99 },
      { updatedAt: '2099-01-01T00:00:00.000Z' },
    ]) {
      const tampered = { ...JSON.parse(intactRaw) as Record<string, unknown>, ...patch }
      await writeFile(filePath, JSON.stringify(tampered, null, 2), 'utf8')
      expect(() => store.loadSync('final_store_guard')).toThrow(PersistentMemoryCorruptionError)
      await expect(store.load('final_store_guard')).rejects.toThrow(PersistentMemoryCorruptionError)
    }
    await writeFile(filePath, intactRaw, 'utf8')

    // `P1-R4-NEW-01`: Failing `rename` (`EACCES`) on a subsequent save that introduces a colliding external ID
    // (`step:1`) MUST NOT write `.external-identity-registry.json` early, so the intact old primary file still reloads cleanly!
    const collidingLocalToken = saved!.registeredLocalProvenanceIds?.[0] ?? 'step:1'
    let failRenameHit = false
    const failingStore = createPersistentGameMemoryStore({
      storeDir: dir,
      fsOverrides: {
        rename: async (_oldPath, newPath) => {
          if (String(newPath) === filePath) {
            failRenameHit = true
            throw Object.assign(new Error('EACCES: rename aborted before commit'), { code: 'EACCES' })
          }
          return Promise.resolve()
        },
      },
    })
    const collidingExtSession = await runAtomicGameAgentSession({
      profile: {
        profileId: 'f-collide',
        gameId: 'final_store_guard',
        displayName: 'Final Collide',
        entryUrl: 'https://mock.local/collide',
        goal: 'Test fault order.',
        safetyPolicy: { forbiddenTextPatterns: [] },
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => ({
          observationId: 'c-0',
          surfaceHash: 'rev-c-0',
          viewport: { width: 800, height: 600 },
          hasCanvas: false,
          hasActiveDialog: false,
          visibleTextBlocks: [{ region: 'main', text: 'Ready' }],
          elements: [
            { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Act', disabled: false, bbox: { x: 10, y: 10, width: 90, height: 30 } },
            { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Wait', disabled: false, bbox: { x: 120, y: 10, width: 90, height: 30 } },
          ],
          capturedAt: '2026-12-14T00:00:00.000Z',
          evidenceRefs: ['ev-c-0'],
        }),
        executeAction: async () => ({
          dispatched: true,
          actionSummary: 'click Act',
          afterObservation: {
            observationId: 'c-1',
            surfaceHash: 'rev-c-1',
            viewport: { width: 800, height: 600 },
            hasCanvas: false,
            hasActiveDialog: false,
            visibleTextBlocks: [{ region: 'main', text: 'Done' }],
            elements: [
              { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Act', disabled: false, bbox: { x: 10, y: 10, width: 90, height: 30 } },
              { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Wait', disabled: false, bbox: { x: 120, y: 10, width: 90, height: 30 } },
            ],
            capturedAt: '2026-12-14T00:00:00.000Z',
            evidenceRefs: ['ev-c-1'],
          },
          evidenceRefs: ['ev-c-1'],
        }),
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [{ hypothesisId: collidingLocalToken }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          if (inv.requestId.endsWith(':turn-0')) {
            return {
              requestId: inv.requestId,
              adapterId: 'col-m',
              model: 'mock',
              output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: { query: 'x' }, rationale: 'x' }),
              latencyMs: 1,
            }
          }
          return {
            requestId: inv.requestId,
            adapterId: 'col-m',
            model: 'mock',
            output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'act' }),
            latencyMs: 1,
          }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 1,
      runPolicy: rwPolicy,
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 4 } },
    })
    await expect(failingStore.persistSessionForPolicy({
      gameId: 'final_store_guard',
      runPolicy: rwPolicy,
      result: collidingExtSession,
    })).rejects.toThrow(/EACCES/)
    expect(failRenameHit).toBe(true)
    // Intact old primary file STILL loads cleanly because `.external-identity-registry.json` was NOT updated before rename!
    const recovered = await store.load('final_store_guard')
    expect(recovered?.rules.baseline_local_rule?.summary).toContain('Keep safe baseline intact')

    // `P0-02 ③`: Episode 1 verifies an external proof at Step 3 (`verifiedAtStep = 3`), persists it to disk, then
    // Episode 2 cold-loads it with `store.verifier` and restores a Step-1 checkpoint (`3 > 1`) — the prior-episode
    // historical proof MUST NOT be revoked and MUST survive re-persistence!
    const histDir = await mkdtemp(join(tmpdir(), 'airi-m13-1-final-hist-restore-'))
    createdDirs.push(histDir)
    const histStore = createPersistentGameMemoryStore({ storeDir: histDir })
    const histPolicy = createAutonomousCampaignRunPolicy({
      checkpoint: 'exploration',
      crossEpisodeMemory: 'read_write',
      epistemic: { mode: 'proactive', capabilities: ['epistemic.search'], persistVerifiedKnowledge: true },
    })
    let ep1Step = 0
    let ep1Opened = false
    const mkEp1Obs = (): AtomicSurfaceObservation => ({
      observationId: `ep1-${++ep1Step}`,
      surfaceHash: `rev-ep1-${ep1Opened ? 'open' : 'shut'}-${ep1Step}`,
      url: 'https://mock.local/hist-ep',
      viewport: { width: 800, height: 600 },
      hasCanvas: false,
      hasActiveDialog: false,
      visibleTextBlocks: [{ region: 'main', text: ep1Opened ? 'EP1_VAULT_OPEN' : 'EP1_VAULT_SHUT' }],
      elements: [
        { ref: 'e1', source: 'dom', role: 'button', tag: 'button', name: 'Turn Dial', disabled: false, bbox: { x: 10, y: 10, width: 100, height: 30 } },
        { ref: 'e2', source: 'dom', role: 'button', tag: 'button', name: 'Wait', disabled: false, bbox: { x: 130, y: 10, width: 80, height: 30 } },
      ],
      layerV2: { semantic: { 'entity:ep1_vault.open': ep1Opened } },
      diffFromPrevious: { changed: true, addedElements: [], removedElements: [], changedElements: [], addedTextSnippets: [], removedTextSnippets: [] },
      capturedAt: '2026-12-14T00:00:00.000Z',
      evidenceRefs: [`ev-ep1-${ep1Step}`],
    })
    let curEp1 = mkEp1Obs()
    let ep1ActCount = 0
    const ep1Res = await runAtomicGameAgentSession({
      profile: {
        profileId: 'p-ep1',
        gameId: 'final_hist_restore_game',
        displayName: 'Ep1',
        entryUrl: 'https://mock.local/hist-ep',
        goal: 'Open vault on step 3.',
        safetyPolicy: { forbiddenTextPatterns: [] },
        initialSubgoals: [{ objectiveId: 'g-ep1', title: 'Open Ep1 Vault', advanceWhen: { kind: 'entity_attr_equals', entityKey: 'ep1_vault', attr: 'open', expected: true }, maxStepsBudget: 6 }],
      },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'] },
        observe: async () => curEp1,
        executeAction: async () => {
          ep1ActCount += 1
          if (ep1ActCount === 3)
            ep1Opened = true
          curEp1 = mkEp1Obs()
          return { dispatched: true, actionSummary: 'click Turn Dial', afterObservation: curEp1, evidenceRefs: [`ev-ep1-act-${ep1ActCount}`] }
        },
      },
      externalHypothesisProvider: async () => ({
        status: 'hypotheses_staged',
        hypotheses: [{ hypothesisId: 'hyp-ep1-step3', blockedGoalId: 'g-ep1', targetPredicate: { kind: 'entity_attr_equals', entityKey: 'ep1_vault', attr: 'open', expected: true } }],
      }),
      modelAdapter: {
        invoke: async (inv) => {
          if (inv.role !== 'strategist')
            return { requestId: inv.requestId, adapterId: 'ep1-m', model: 'mock', output: '{}', latencyMs: 1 }
          if (inv.requestId.includes(':step-3:turn-0'))
            return { requestId: inv.requestId, adapterId: 'ep1-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'epistemic.request_research', input: { query: 'dial' }, rationale: 'search' }), latencyMs: 1 }
          if (inv.requestId.includes(':step-3:turn-1'))
            return { requestId: inv.requestId, adapterId: 'ep1-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'memory.record_rule', input: { ruleId: 'ep1_step3_verified_rule', title: 'Dial Rule', summary: 'Turn dial 3 times', lifetime: 'persistent' }, rationale: 'record' }), latencyMs: 1 }
          return { requestId: inv.requestId, adapterId: 'ep1-m', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e1' }, goalStatus: 'in_progress', rationale: 'turn' }), latencyMs: 1 }
        },
      },
      arm: 'airi-tiered-full',
      maxSteps: 3,
      campaignMode: true,
      runPolicy: histPolicy,
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 5 } },
    })
    const persistedEp1 = await histStore.persistSessionForPolicy({ gameId: 'final_hist_restore_game', runPolicy: histPolicy, result: ep1Res })
    expect(persistedEp1?.rules.ep1_step3_verified_rule).toBeDefined()
    expect(Object.values(persistedEp1?.verificationProofs ?? {})[0]?.verifiedAtStep).toBe(3)

    const loadedForEp2 = await histStore.load('final_hist_restore_game')
    const ep2Obs = mkEp1Obs()
    const ep2Res = await runAtomicGameAgentSession({
      profile: { profileId: 'p-ep2', gameId: 'final_hist_restore_game', displayName: 'Ep2', entryUrl: 'https://mock.local/hist-ep', goal: 'Restore at step 1.', safetyPolicy: { forbiddenTextPatterns: [] } },
      driver: {
        capabilities: { driverId: 'web-playwright', clockModel: 'turn_based_dom', inputModes: ['dom_ref'], nativeLayers: ['text', 'elements'], checkpoint: { slots: 'unbounded' } },
        observe: async () => ep2Obs,
        checkpoint: async () => ({ slotId: 'cp-ep2-s1' }),
        restore: async () => ({ observation: ep2Obs }),
        executeAction: async () => ({ dispatched: true, actionSummary: 'click Wait', afterObservation: ep2Obs, evidenceRefs: ['ev-ep2-1'] }),
      },
      modelAdapter: {
        invoke: async (inv) => {
          if (inv.role !== 'strategist')
            return { requestId: inv.requestId, adapterId: 'ep2-m', model: 'mock', output: '{}', latencyMs: 1 }
          if (inv.requestId.endsWith(':turn-0'))
            return { requestId: inv.requestId, adapterId: 'ep2-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'session.checkpoint', input: { slotId: 'cp-ep2-s1', label: 's1' }, rationale: 'cp' }), latencyMs: 1 }
          if (inv.requestId.endsWith(':turn-1'))
            return { requestId: inv.requestId, adapterId: 'ep2-m', model: 'mock', output: JSON.stringify({ mode: 'tool_call', capability: 'session.restore', input: { slotId: 'cp-ep2-s1', reason: 'test_hist_preserve' }, rationale: 'restore' }), latencyMs: 1 }
          return { requestId: inv.requestId, adapterId: 'ep2-m', model: 'mock', output: JSON.stringify({ mode: 'act', action: { op: 'click', ref: 'e2' }, goalStatus: 'in_progress', rationale: 'wait' }), latencyMs: 1 }
        },
      },
      persistentMemory: loadedForEp2,
      persistentMemoryVerifier: histStore.verifier,
      arm: 'airi-tiered-full',
      maxSteps: 1,
      campaignMode: true,
      runPolicy: histPolicy,
      tuning: { promptMode: 'v3.2', budgets: { maxToolCallsPerTurn: 5 } },
    })
    expect(ep2Res.revokedProofIds ?? []).toEqual([])
    const persistedAfterEp2 = await histStore.persistSessionForPolicy({ gameId: 'final_hist_restore_game', runPolicy: histPolicy, result: ep2Res })
    expect(persistedAfterEp2?.rules.ep1_step3_verified_rule).toBeDefined()
    expect(Object.keys(persistedAfterEp2?.verificationProofs ?? {}).length).toBe(1)
  })
})
