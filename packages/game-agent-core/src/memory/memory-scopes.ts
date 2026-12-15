import type {
  ActiveObjectiveBudgetState,
  CampaignGoalNode,
  CertifiedKnowledgeKind,
  ImmutableKernelRequestRecord,
  KnowledgeProvenance,
  KnowledgeVerificationProof,
  MilestoneTombstone,
  ProgressLeaseState,
  ProvenanceValidationOptions,
  SuspendedFrontierBookmark,
} from '../campaign/campaign-contracts'
import type {
  CampaignCoordinatorState,
  ObjectiveArbitrationLayer,
  ScopedProgressLeaseRecord,
} from '../campaign/campaign-coordinator'
import type { WorldlineProgressSnapshot } from '../campaign/progress-ratchet'
import type { AgentDiagnosticAssessment } from '../contracts/diagnostics'
import type { RunPolicy } from '../contracts/knowledge-pack'
import type {
  AtomicAgentSessionResult,
  ContinuationStagedExternalHypothesis,
  NarrativeEvidenceEntry,
} from '../contracts/trace'
import type { CanonicalProgressState } from '../diagnostics/canonical-progress'
import type { AgentProgressObservation } from '../diagnostics/progress-diagnostics'
import type { ReflectionWorldlineHeartbeatSnapshot } from '../diagnostics/reflection/reflection-supervisor'
import type { ObjectiveTreeState } from '../objectives/objective-tree'
import type { SkillRegistryState, SkillSpec } from '../skills/skill-runner'
import type { CrossEpisodePriorLedger } from './cross-episode-priors'
import type { GenericEntityTableState } from './entity-table'
import type { CuratorRuntimeState } from './memory-curator'
import type {
  GenericLearnedMacro,
  GenericLearnedRule,
  GenericMemoryFact,
  GenericMemoryLedgerState,
  GenericRecordedAction,
} from './memory-ledger-tool'
import type { UnifiedStateGraph } from './state-graph'
import type {
  GenericVisualPlaceMemory,
  VisualPlaceLocationResult,
} from './visual-place-memory'

import * as v from 'valibot'

import {
  areAllVerificationProofsInRegistryValid,
  computeCanonicalFactSemanticDigest,
  computeCanonicalMacroSemanticDigest,
  computeCanonicalRuleSemanticDigest,
  computeCanonicalSkillSemanticDigest,
  isKnownLocalAncestorToken,
  isProvenanceEligibleForPersistence,
  isValidKnowledgeVerificationProof,
  KnowledgeProvenanceSchema,
  KnowledgeVerificationProofSchema,
  provenanceHasExternalLineage,
} from '../campaign/campaign-contracts'
import {
  readKernelSessionProvenanceSeal,
  resolveVerifiedDiskPayloadAttestation,
} from '../campaign/proof-seal'
import { AtomicMacroStepSchema, SkillSpecSchema, upsertSkillSpec } from '../skills/skill-runner'
import {
  deserializeCrossEpisodePriorLedger,
  serializeCrossEpisodePriorLedger,
} from './cross-episode-priors'
import { createGenericEntityTable } from './entity-table'

export {
  computePersistentPayloadIntegritySha256,
  createPersistentStoreTrustContext,
  forkKernelContinuationSnapshot,
} from '../campaign/proof-seal'
export type {
  PersistentMemoryDiskAttestation,
  PersistentStoreTrustContext,
  TrustedPersistentStoreVerifier,
} from '../campaign/proof-seal'

export type NarrativeLineSource = 'dom' | 'ocr' | 'micro_step' | 'tool'

export interface NarrativeArchiveLine {
  index: number
  stepIndex: number
  sceneKey?: string
  speaker?: string
  text: string
  source: NarrativeLineSource
  originGoalRole?: 'progression' | 'maintenance'
}

export interface EpisodicBeatRecord {
  beatId: string
  stepIndex: number
  sceneKey?: string
  summary: string
  lineRange: [number, number]
  kind: 'curated' | 'raw_fallback_beat'
  originGoalRole?: 'progression' | 'maintenance'
  entitiesMentioned?: string[]
}

export type LeadKind = 'npc_quest' | 'locked_obstacle' | 'item_clue' | 'narrative_mystery' | 'frontier_exit'

export type LeadStatus = 'actionable' | 'blocked' | 'active' | 'resolved' | 'dead_end'

export interface LeadRecord {
  leadId: string
  kind: LeadKind
  title: string
  /**
   * Immutable canonical subject identity fixed when the lead is first created (`M13-1-R4 P1-01`),
   * preventing subsequent Curator title/kind edits from redirecting resolution credit.
   */
  subjectId?: string
  evidenceQuote: string
  sourceSceneKey?: string
  targetSceneHint?: string
  requiredPrerequisite?: string
  status: LeadStatus
  priority: number
  attempts: number
  objectiveId?: string
  createdAtStep: number
  updatedAtStep: number
}

export interface LeadLedgerState {
  revision: number
  leads: Record<string, LeadRecord>
}

export function createLeadLedgerState(): LeadLedgerState {
  return {
    revision: 0,
    leads: {},
  }
}

/**
 * Layer A (`TimelineMemoryState`): Strict save-branch timeline state (`I9` + `G1-B`).
 * Snapshotted in full on `session.checkpoint` and rolled back atomically alongside
 * `ObjectiveTreeState` on `session.restore`.
 */
export interface TimelineMemoryState {
  entityTable: GenericEntityTableState
  leadLedger: LeadLedgerState
  episodeFacts: Record<string, GenericMemoryFact>
  narrativeArchive: NarrativeArchiveLine[]
  episodicBeats: EpisodicBeatRecord[]
  lastCuratedIndex: number
  lastDecisionArchiveIndex: number
  nextArchiveLineIndex?: number
  lastNarrativeSearchStep?: number
  lastNarrativeSearchSceneKey?: string
  lastNarrativeSearchSurfaceHash?: string
}

export function createTimelineMemoryState(params?: {
  entityTable?: GenericEntityTableState
  leadLedger?: LeadLedgerState
  episodeFacts?: Record<string, GenericMemoryFact>
  narrativeArchive?: NarrativeArchiveLine[]
  episodicBeats?: EpisodicBeatRecord[]
  lastCuratedIndex?: number
  lastDecisionArchiveIndex?: number
  nextArchiveLineIndex?: number
}): TimelineMemoryState {
  const initialArchive = params?.narrativeArchive ? structuredClone(params.narrativeArchive) : []
  const inferredNextIndex = initialArchive.length > 0
    ? Math.max(...initialArchive.map(l => l.index)) + 1
    : 0
  return {
    entityTable: params?.entityTable ? structuredClone(params.entityTable) : createGenericEntityTable(),
    leadLedger: params?.leadLedger ? structuredClone(params.leadLedger) : createLeadLedgerState(),
    episodeFacts: params?.episodeFacts ? structuredClone(params.episodeFacts) : {},
    narrativeArchive: initialArchive,
    episodicBeats: params?.episodicBeats ? structuredClone(params.episodicBeats) : [],
    lastCuratedIndex: params?.lastCuratedIndex ?? 0,
    lastDecisionArchiveIndex: params?.lastDecisionArchiveIndex ?? 0,
    nextArchiveLineIndex: params?.nextArchiveLineIndex ?? inferredNextIndex,
  }
}

export function sliceArchiveFromLineIndex(
  archive: readonly NarrativeArchiveLine[],
  minLineIndex: number,
): NarrativeArchiveLine[] {
  if (archive.length === 0)
    return []
  if (minLineIndex <= archive[0]!.index)
    return [...archive]
  const last = archive.at(-1)!
  if (minLineIndex > last.index)
    return []
  // Fast binary search on monotonically increasing `line.index`
  let lo = 0
  let hi = archive.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (archive[mid]!.index < minLineIndex)
      lo = mid + 1
    else
      hi = mid
  }
  return archive.slice(lo)
}

export interface TimelineCampaignCheckpointSnapshot {
  timelineEpoch: number
  observationFingerprint: string
  activeGoalId?: string
  activeLayer?: ObjectiveArbitrationLayer
  goals: Record<string, CampaignGoalNode>
  activeObjectiveBudgets: Record<string, ActiveObjectiveBudgetState>
  progressLeases: Record<string, ProgressLeaseState>
  leaseLedgerByScopeKey?: Record<string, ScopedProgressLeaseRecord>
  tombstones: MilestoneTombstone[]
  bookmarks: SuspendedFrontierBookmark[]
  resources?: CampaignCoordinatorState['resources']
  knownSafeAnchorKeys?: string[]
  worldlineProgressSnapshot: WorldlineProgressSnapshot
  verifiedProofIdsAtSave?: string[]
  trustedDispatchReceiptRefsAtSave?: string[]
  trustedObservationEvidenceRefsAtSave?: string[]
  trustedRequestIdsAtSave?: string[]
  kernelRequestRegistryAtSave?: ImmutableKernelRequestRecord[]
  resolvedObjectiveIdsAtSave?: string[]
  verifiedPreemptorGoalIdsAtSave?: string[]
  verifiedPreemptorInstanceIdsAtSave?: string[]
  registeredLocalProvenanceIdsAtSave?: string[]
  activeExternalHypothesisIdsAtSave?: string[]
  stagedExternalHypothesesAtSave?: ContinuationStagedExternalHypothesis[]
  savedMutationSeq?: number
  pendingClearCandidate?: boolean
  logisticsCheckpointId?: string
  epistemicSavedStep?: number
}

export interface TimelineCheckpointSnapshot {
  slotId: string
  label: string
  savedAtStep: number
  savedSceneKey?: string
  timelineMemory: TimelineMemoryState
  objectiveTree: ObjectiveTreeState
  memoryLedgerRecentActions: GenericRecordedAction[]
  memoryLedgerActiveSceneKey?: string
  narrativeLog: NarrativeEvidenceEntry[]
  canonicalProgress?: CanonicalProgressState
  placeMemory?: GenericVisualPlaceMemory
  currentPlaceResult?: VisualPlaceLocationResult
  stateGraph?: UnifiedStateGraph
  curatorState?: CuratorRuntimeState
  prevCuratorSceneKey?: string
  prevCuratorHadDialog?: boolean
  proactiveCheckedScenes?: string[]
  lastDialogCloseCheckedNarrativeLen?: number
  lastSpatialMilestoneCheckedNarrativeLen?: number
  consecutiveNoChange?: number
  consecutiveStableFrames?: number
  activeDiagnosis?: AgentDiagnosticAssessment
  diagnosticHistory?: AgentProgressObservation[]
  reflectionHeartbeatSnapshot?: ReflectionWorldlineHeartbeatSnapshot
  campaignSnapshot?: TimelineCampaignCheckpointSnapshot
}

/**
 * Layer B (`MetaBranchMemoryState`): Cross-restore meta-memory for the current episode.
 * Never rolled back on `session.restore`; automatically records dead-end / failed branch
 * outcomes so the agent does not repeat doomed branch choices after restoring a checkpoint.
 */
export interface BranchOutcomeRecord {
  outcomeId: string
  fromSceneKey?: string
  restoredToSceneKey?: string
  restoredSlotId: string
  lastActionSummary?: string
  reason: string
  terminalSnippet?: string
  recordedAtStep: number
}

export interface MetaBranchMemoryState {
  branchOutcomes: BranchOutcomeRecord[]
  deadEndSignatures: string[]
}

export function createMetaBranchMemoryState(): MetaBranchMemoryState {
  return {
    branchOutcomes: [],
    deadEndSignatures: [],
  }
}

/**
 * Layer C (`PersistentGameMemoryPayload`): Cross-episode `gameId`-scoped knowledge payload.
 * Disk read/write lives in the outer host persistence adapter, strictly gated by `RunPolicy.crossEpisodeMemory`.
 */
export interface PersistentStaticFact {
  key: string
  scope: string
  fact: string
  verifiedCount: number
  updatedAt: string
  provenance?: KnowledgeProvenance
}

export interface PersistentGameMemoryPayload {
  schemaVersion: 'persistent-game-memory.v1'
  provenanceSchemaVersion?: 2
  gameId: string
  updatedAt: string
  episodeCount: number
  rules: Record<string, GenericLearnedRule>
  skills: Record<string, SkillSpec>
  macros: Record<string, GenericLearnedMacro>
  staticFacts: Record<string, PersistentStaticFact>
  verificationProofs?: Record<string, KnowledgeVerificationProof>
  proofAttestations?: Record<string, string>
  envelopeAttestation?: string
  registeredLocalProvenanceIds?: string[]
  knownExternalHypothesisIds?: string[]
  crossEpisodePriorsJson?: string
}

export const PersistentStaticFactSchema = v.object({
  key: v.pipe(v.string(), v.minLength(1), v.maxLength(96)),
  scope: v.pipe(v.string(), v.minLength(1), v.maxLength(48)),
  fact: v.pipe(v.string(), v.minLength(1), v.maxLength(500)),
  verifiedCount: v.pipe(v.number(), v.integer(), v.minValue(1)),
  updatedAt: v.string(),
  provenance: v.optional(KnowledgeProvenanceSchema),
})

export const GenericLearnedRuleSchema = v.object({
  ruleId: v.pipe(v.string(), v.minLength(1), v.maxLength(120)),
  title: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  summary: v.pipe(v.string(), v.minLength(1), v.maxLength(600)),
  sourceRef: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  lifetime: v.optional(v.picklist(['turn', 'scene', 'episode', 'persistent'])),
  verifiedCount: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  learnedAt: v.string(),
  provenance: v.optional(KnowledgeProvenanceSchema),
})

export const GenericLearnedMacroSchema = v.object({
  macroId: v.pipe(v.string(), v.minLength(1), v.maxLength(120)),
  name: v.pipe(v.string(), v.minLength(1), v.maxLength(160)),
  description: v.string(),
  steps: v.pipe(v.array(AtomicMacroStepSchema), v.minLength(1), v.maxLength(32)),
  learnedAt: v.string(),
  usageCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
  verifiedCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
  provenance: v.optional(KnowledgeProvenanceSchema),
})

export const PersistentGameMemoryPayloadSchema = v.pipe(
  v.object({
    schemaVersion: v.literal('persistent-game-memory.v1'),
    provenanceSchemaVersion: v.optional(v.literal(2)),
    gameId: v.pipe(v.string(), v.minLength(1), v.maxLength(120)),
    updatedAt: v.string(),
    episodeCount: v.pipe(v.number(), v.integer(), v.minValue(0)),
    rules: v.record(v.string(), GenericLearnedRuleSchema),
    skills: v.record(v.string(), SkillSpecSchema),
    macros: v.record(v.string(), GenericLearnedMacroSchema),
    staticFacts: v.record(v.string(), PersistentStaticFactSchema),
    verificationProofs: v.optional(v.record(v.string(), KnowledgeVerificationProofSchema)),
    proofAttestations: v.optional(v.record(v.string(), v.pipe(v.string(), v.maxLength(128)))),
    envelopeAttestation: v.optional(v.pipe(v.string(), v.maxLength(128))),
    registeredLocalProvenanceIds: v.optional(
      v.pipe(
        v.array(v.pipe(v.string(), v.check(s => s.trim().length >= 1, 'registeredLocalProvenanceIds entries must be non-blank.'), v.maxLength(160))),
        v.maxLength(4096),
      ),
    ),
    knownExternalHypothesisIds: v.optional(
      v.pipe(
        v.array(v.pipe(v.string(), v.check(s => s.trim().length >= 1, 'knownExternalHypothesisIds entries must be non-blank.'), v.maxLength(128))),
        v.maxLength(4096),
      ),
    ),
    crossEpisodePriorsJson: v.optional(v.pipe(v.string(), v.maxLength(262_144))),
  }),
  v.check(
    payload =>
      Object.entries(payload.rules).every(([k, r]) => r.ruleId === k)
      && Object.entries(payload.skills).every(([k, s]) => s.skillId === k)
      && Object.entries(payload.macros).every(([k, m]) => m.macroId === k)
      && Object.entries(payload.staticFacts).every(([k, f]) => f.key === k)
      && Object.entries(payload.verificationProofs ?? {}).every(([k, p]) => p.proofId === k && (p.domainId === undefined || p.domainId.trim() === payload.gameId))
      && (payload.crossEpisodePriorsJson === undefined || deserializeCrossEpisodePriorLedger(payload.crossEpisodePriorsJson, payload.gameId).ok),
    'Persistent memory map keys must match nested entry identifiers (ruleId / skillId / macroId / key / proofId) and proof domainId must match gameId.',
  ),
)

export function createEmptyPersistentGameMemory(gameId: string): PersistentGameMemoryPayload {
  return {
    schemaVersion: 'persistent-game-memory.v1',
    gameId,
    updatedAt: new Date().toISOString(),
    episodeCount: 0,
    rules: {},
    skills: {},
    macros: {},
    staticFacts: {},
  }
}

const EPHEMERAL_PERSISTENT_BAN_RE = /(?:^|[^a-z0-9])(?:e\d+|place-\d{3,}|(?:domscope-)?rev-[0-9a-f]{8})(?=$|[^a-z0-9])/i

export function containsEphemeralSessionToken(text: string): boolean {
  return EPHEMERAL_PERSISTENT_BAN_RE.test(text)
}

/**
 * Extracts speaker + utterance cleanly from common RPG / AVG dialogue lines
 * (`【Speaker】Text`, `Speaker：Text`, `Speaker: Text`) without misparsing URLs or clock timestamps.
 */
export function parseSpeakerAndDialogue(rawText: string): { speaker?: string, text: string } {
  const trimmed = rawText.replace(/\s+/g, ' ').trim()
  if (!trimmed)
    return { text: '' }

  const bracketMatch = /^【([^【】]{1,18})】\s*(\S.*)$/u.exec(trimmed)
  if (bracketMatch) {
    return {
      speaker: bracketMatch[1]!.trim(),
      text: bracketMatch[2]!.trim(),
    }
  }

  const colonMatch = /^([^:：[\]()<>0-9]{1,16})\s*[：:]\s*(\S.*)$/u.exec(trimmed)
  if (colonMatch) {
    const candidateSpeaker = colonMatch[1]!.trim()
    const lower = candidateSpeaker.toLowerCase()
    if (
      lower !== 'http'
      && lower !== 'https'
      && lower !== 'file'
      && lower !== 'score'
      && lower !== 'target'
      && lower !== 'inventory'
      && lower !== 'moves'
      && !candidateSpeaker.includes('/')
    ) {
      return {
        speaker: candidateSpeaker,
        text: colonMatch[2]!.trim(),
      }
    }
  }

  return { text: trimmed }
}

function normalizeArchiveDedupKey(speaker: string | undefined, text: string): string {
  const s = (speaker ?? '').trim().toLowerCase()
  const t = text
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/([\u3000-\u9FFF\uFF00-\uFFEF])\s+(?=[\u3000-\u9FFF\uFF00-\uFFEF])/g, '$1')
    .toLowerCase()
  return `${s}|${t}`
}

/**
 * Appends deduplicated dialogue/narrative lines into Layer A `narrativeArchive` (L0).
 * Consecutive or recent (`last 8` lines in the same `sceneKey`) duplicates are skipped.
 */
export function appendNarrativeLinesToTimeline(
  timeline: TimelineMemoryState,
  entries: ReadonlyArray<{
    stepIndex: number
    sceneKey?: string
    speaker?: string
    text: string
    source: NarrativeLineSource
  }>,
  maxArchiveLines = 20000,
): { timeline: TimelineMemoryState, addedLines: NarrativeArchiveLine[] } {
  if (entries.length === 0)
    return { timeline, addedLines: [] }

  const nextArchive = [...timeline.narrativeArchive]
  const addedLines: NarrativeArchiveLine[] = []
  let nextLineIndex = timeline.nextArchiveLineIndex
    ?? (nextArchive.length > 0 ? nextArchive.at(-1)!.index + 1 : 0)

  for (const entry of entries) {
    const parsed = entry.speaker
      ? { speaker: entry.speaker.trim(), text: entry.text.replace(/\s+/g, ' ').trim() }
      : parseSpeakerAndDialogue(entry.text)
    if (!parsed.text || parsed.text.length < 2)
      continue

    const dedupKey = normalizeArchiveDedupKey(parsed.speaker, parsed.text)
    const recentWindow = nextArchive.slice(-8)
    const sameSceneWindow = entry.sceneKey
      ? nextArchive.filter(prev => prev.sceneKey === entry.sceneKey).slice(-16)
      : []
    const isDup = recentWindow.some((prev) => {
      const sameScene = !entry.sceneKey || !prev.sceneKey || prev.sceneKey === entry.sceneKey
      return sameScene && normalizeArchiveDedupKey(prev.speaker, prev.text) === dedupKey
    }) || sameSceneWindow.some(prev => normalizeArchiveDedupKey(prev.speaker, prev.text) === dedupKey)
    if (isDup)
      continue

    const record: NarrativeArchiveLine = {
      index: nextLineIndex++,
      stepIndex: entry.stepIndex,
      ...(entry.sceneKey ? { sceneKey: entry.sceneKey } : {}),
      ...(parsed.speaker ? { speaker: parsed.speaker } : {}),
      text: parsed.text.slice(0, 420),
      source: entry.source,
    }
    nextArchive.push(record)
    addedLines.push(record)
  }

  if (addedLines.length === 0)
    return { timeline, addedLines: [] }

  let trimmedArchive = nextArchive
  let nextCuratedIdx = timeline.lastCuratedIndex
  let nextDecisionIdx = timeline.lastDecisionArchiveIndex
  if (trimmedArchive.length > maxArchiveLines) {
    const dropCount = trimmedArchive.length - maxArchiveLines
    // Preserve permanently monotonic `line.index` across sliding-window trims (`A37`)
    trimmedArchive = trimmedArchive.slice(dropCount)
    const firstRetainedIndex = trimmedArchive[0]?.index ?? nextLineIndex
    if (nextCuratedIdx < firstRetainedIndex)
      nextCuratedIdx = firstRetainedIndex
    if (nextDecisionIdx < firstRetainedIndex)
      nextDecisionIdx = firstRetainedIndex
  }

  return {
    timeline: {
      ...timeline,
      narrativeArchive: trimmedArchive,
      lastCuratedIndex: nextCuratedIdx,
      lastDecisionArchiveIndex: nextDecisionIdx,
      nextArchiveLineIndex: nextLineIndex,
    },
    addedLines,
  }
}

/**
 * Synchronizes non-persistent (`turn | scene | episode`) ledger facts and `entityTable`
 * into Layer A `TimelineMemoryState`.
 */
export function syncTimelineMemoryFromSession(
  timeline: TimelineMemoryState,
  params: {
    entityTable: GenericEntityTableState
    memoryLedger: GenericMemoryLedgerState
  },
): TimelineMemoryState {
  const episodeFacts: Record<string, GenericMemoryFact> = {}
  for (const [key, fact] of Object.entries(params.memoryLedger.facts)) {
    if (fact.lifetime !== 'persistent')
      episodeFacts[key] = structuredClone(fact)
  }
  return {
    ...timeline,
    entityTable: structuredClone(params.entityTable),
    episodeFacts,
  }
}

export function createTimelineCheckpointSnapshot(params: {
  slotId: string
  label: string
  savedAtStep: number
  savedSceneKey?: string
  timelineMemory: TimelineMemoryState
  entityTable: GenericEntityTableState
  memoryLedger: GenericMemoryLedgerState
  objectiveTree: ObjectiveTreeState
  narrativeLog: readonly NarrativeEvidenceEntry[]
  canonicalProgress?: CanonicalProgressState
  placeMemory?: GenericVisualPlaceMemory
  currentPlaceResult?: VisualPlaceLocationResult
  stateGraph?: UnifiedStateGraph
  curatorState?: CuratorRuntimeState
  prevCuratorSceneKey?: string
  prevCuratorHadDialog?: boolean
  proactiveCheckedScenes?: ReadonlySet<string> | readonly string[]
  lastDialogCloseCheckedNarrativeLen?: number
  lastSpatialMilestoneCheckedNarrativeLen?: number
  consecutiveNoChange?: number
  consecutiveStableFrames?: number
  activeDiagnosis?: AgentDiagnosticAssessment
  diagnosticHistory?: readonly AgentProgressObservation[]
  reflectionHeartbeatSnapshot?: ReflectionWorldlineHeartbeatSnapshot
  campaignSnapshot?: TimelineCampaignCheckpointSnapshot
}): TimelineCheckpointSnapshot {
  const syncedTimeline = syncTimelineMemoryFromSession(params.timelineMemory, {
    entityTable: params.entityTable,
    memoryLedger: params.memoryLedger,
  })
  return {
    slotId: params.slotId,
    label: params.label,
    savedAtStep: params.savedAtStep,
    ...(params.savedSceneKey ? { savedSceneKey: params.savedSceneKey } : {}),
    timelineMemory: structuredClone(syncedTimeline),
    objectiveTree: structuredClone(params.objectiveTree),
    memoryLedgerRecentActions: structuredClone(params.memoryLedger.recentActions),
    memoryLedgerActiveSceneKey: params.memoryLedger.activeSceneKey,
    narrativeLog: structuredClone([...params.narrativeLog]),
    ...(params.canonicalProgress ? { canonicalProgress: structuredClone(params.canonicalProgress) } : {}),
    ...(params.placeMemory ? { placeMemory: structuredClone(params.placeMemory) } : {}),
    ...(params.currentPlaceResult ? { currentPlaceResult: structuredClone(params.currentPlaceResult) } : {}),
    ...(params.stateGraph ? { stateGraph: structuredClone(params.stateGraph) } : {}),
    ...(params.curatorState ? { curatorState: structuredClone(params.curatorState) } : {}),
    ...(params.prevCuratorSceneKey !== undefined ? { prevCuratorSceneKey: params.prevCuratorSceneKey } : {}),
    ...(params.prevCuratorHadDialog !== undefined ? { prevCuratorHadDialog: params.prevCuratorHadDialog } : {}),
    ...(params.proactiveCheckedScenes ? { proactiveCheckedScenes: [...params.proactiveCheckedScenes] } : {}),
    ...(params.lastDialogCloseCheckedNarrativeLen !== undefined
      ? { lastDialogCloseCheckedNarrativeLen: params.lastDialogCloseCheckedNarrativeLen }
      : {}),
    ...(params.lastSpatialMilestoneCheckedNarrativeLen !== undefined
      ? { lastSpatialMilestoneCheckedNarrativeLen: params.lastSpatialMilestoneCheckedNarrativeLen }
      : {}),
    ...(params.consecutiveNoChange !== undefined ? { consecutiveNoChange: params.consecutiveNoChange } : {}),
    ...(params.consecutiveStableFrames !== undefined ? { consecutiveStableFrames: params.consecutiveStableFrames } : {}),
    ...(params.activeDiagnosis ? { activeDiagnosis: structuredClone(params.activeDiagnosis) } : {}),
    ...(params.diagnosticHistory ? { diagnosticHistory: structuredClone([...params.diagnosticHistory]) } : {}),
    ...(params.reflectionHeartbeatSnapshot ? { reflectionHeartbeatSnapshot: structuredClone(params.reflectionHeartbeatSnapshot) } : {}),
    ...(params.campaignSnapshot ? { campaignSnapshot: structuredClone(params.campaignSnapshot) } : {}),
  }
}

/**
 * Atomically restores Layer A (`TimelineMemoryState` — including `entityTable`, `leadLedger`,
 * `episodeFacts`, `narrativeArchive`, `episodicBeats`, `lastCuratedIndex`, `lastDecisionArchiveIndex`),
 * `ObjectiveTreeState`, and timeline-scoped `memoryLedger` facts while preserving `lifetime === 'persistent'`
 * facts/rules/macros (`I9` + `G1-B`).
 */
export function restoreTimelineFromSnapshot(params: {
  snapshot: TimelineCheckpointSnapshot
  currentMemoryLedger: GenericMemoryLedgerState
}): {
  timelineMemory: TimelineMemoryState
  entityTable: GenericEntityTableState
  objectiveTree: ObjectiveTreeState
  memoryLedger: GenericMemoryLedgerState
  narrativeLog: NarrativeEvidenceEntry[]
} {
  const restoredTimeline = structuredClone(params.snapshot.timelineMemory)
  const restoredEntityTable = structuredClone(restoredTimeline.entityTable)
  const restoredObjectiveTree = structuredClone(params.snapshot.objectiveTree)

  const mergedFacts: Record<string, GenericMemoryFact> = {}
  for (const [key, fact] of Object.entries(params.currentMemoryLedger.facts)) {
    if (fact.lifetime === 'persistent')
      mergedFacts[key] = structuredClone(fact)
  }
  for (const [key, fact] of Object.entries(restoredTimeline.episodeFacts)) {
    mergedFacts[key] = structuredClone(fact)
  }

  const restoredLedger: GenericMemoryLedgerState = {
    ...params.currentMemoryLedger,
    revision: params.currentMemoryLedger.revision + 1,
    activeSceneKey: params.snapshot.memoryLedgerActiveSceneKey,
    facts: mergedFacts,
    recentActions: structuredClone(params.snapshot.memoryLedgerRecentActions),
  }

  return {
    timelineMemory: restoredTimeline,
    entityTable: restoredEntityTable,
    objectiveTree: restoredObjectiveTree,
    memoryLedger: restoredLedger,
    narrativeLog: structuredClone(params.snapshot.narrativeLog),
  }
}

/**
 * Records an abandoned/failed branch outcome into Layer B (`MetaBranchMemoryState`)
 * right before `session.restore` rolls back Layer A.
 */
export function recordBranchOutcomeOnRestore(
  meta: MetaBranchMemoryState,
  params: {
    restoredSlotId: string
    fromSceneKey?: string
    restoredToSceneKey?: string
    lastActionSummary?: string
    reason?: string
    abandonedTimeline: TimelineMemoryState
    stepIndex: number
  },
): MetaBranchMemoryState {
  const lastLine = params.abandonedTimeline.narrativeArchive.at(-1)
  const terminalSnippet = lastLine
    ? (lastLine.speaker ? `${lastLine.speaker}: ${lastLine.text}` : lastLine.text).slice(0, 160)
    : undefined
  const deadEndSig = `${params.restoredToSceneKey ?? params.fromSceneKey ?? 'branch'}::${params.lastActionSummary ?? 'abandoned_choice'}`
  const outcome: BranchOutcomeRecord = {
    outcomeId: `branch-${meta.branchOutcomes.length + 1}-s${params.stepIndex}`,
    ...(params.fromSceneKey ? { fromSceneKey: params.fromSceneKey } : {}),
    ...(params.restoredToSceneKey ? { restoredToSceneKey: params.restoredToSceneKey } : {}),
    restoredSlotId: params.restoredSlotId,
    ...(params.lastActionSummary ? { lastActionSummary: params.lastActionSummary } : {}),
    reason: params.reason?.trim() || 'Restored checkpoint to abandon dead-end or undesirable branch.',
    ...(terminalSnippet ? { terminalSnippet } : {}),
    recordedAtStep: params.stepIndex,
  }

  const nextSigs = meta.deadEndSignatures.includes(deadEndSig)
    ? [...meta.deadEndSignatures]
    : [...meta.deadEndSignatures, deadEndSig]

  return {
    branchOutcomes: [...meta.branchOutcomes, outcome].slice(-16),
    deadEndSignatures: nextSigs.slice(-32),
  }
}

export function formatMetaBranchMemoryInSlot(
  meta: MetaBranchMemoryState,
  maxItems = 4,
): string {
  if (meta.branchOutcomes.length === 0)
    return ''
  const items = meta.branchOutcomes.slice(-maxItems).map((b) => {
    const loc = b.fromSceneKey ? `@${b.fromSceneKey}` : ''
    const act = b.lastActionSummary ? ` after "${b.lastActionSummary}"` : ''
    const snip = b.terminalSnippet ? ` ("${b.terminalSnippet.slice(0, 80)}")` : ''
    return `${b.outcomeId}${loc}${act}: ${b.reason}${snip}`
  })
  return `[Cross-Branch Meta-Memory]: ${items.join(' | ')}`
}

const EXTERNAL_PROVENANCE_MARKER_RE = /\b(?:epistemic|external_hypothesis|walkthrough|mentor|hyp[-_.:]|opaque-hyp-)/i
const KNOWN_LEGACY_LOCAL_SOURCEREF_RE = /^(?:tool:memory\.[\w.:-]+|curator:[\w.:-]+|diagnostic:[\w.:-]+|meta-reflection:[\w.:-]+|step[:_-]\d+|local:[\w.:-]+)$/i

/**
 * Explicit versioned local-disk loader migration helper (`M13-1-R4 P0-03`):
 * Upgrades ONLY genuine pre-M13 disk records (`provenanceSchemaVersion === undefined`,
 * `verificationProofs === undefined`, and `knownExternalHypothesisIds` empty/absent) whose fields
 * carry zero external/epistemic markers AND zero matches in the structured external identity registry.
 * Never used on live session writes, merges, or `PersistentGameMemoryStore.save()`.
 */
export function migrateLegacyLocalPersistentMemoryPayload(
  payload: PersistentGameMemoryPayload,
  options?: {
    knownExternalHypothesisIds?: ReadonlySet<string>
    unverifiedHypothesisIds?: ReadonlySet<string>
  },
): PersistentGameMemoryPayload {
  if (
    payload.provenanceSchemaVersion === 2
    || payload.verificationProofs !== undefined
    || payload.proofAttestations !== undefined
    || payload.envelopeAttestation !== undefined
    || (payload.knownExternalHypothesisIds?.length ?? 0) > 0
  ) {
    return structuredClone(payload)
  }

  const externalRegistry = new Set<string>([
    ...(options?.knownExternalHypothesisIds ?? []),
    ...(options?.unverifiedHypothesisIds ?? []),
  ].map(s => s.trim().toLowerCase()).filter(Boolean))

  const hasRegisteredExternalToken = (haystack: string, rawTokens: readonly string[] = []): boolean => {
    if (EXTERNAL_PROVENANCE_MARKER_RE.test(haystack))
      return true
    if (externalRegistry.size === 0)
      return false
    for (const tok of rawTokens) {
      const clean = tok.trim().toLowerCase().replace(/^(?:epistemic:|external_hypothesis:|unverified:|quarantined:)/i, '').trim()
      if (clean && externalRegistry.has(clean))
        return true
    }
    const lowerHay = haystack.toLowerCase()
    for (const extId of externalRegistry) {
      if (extId.length >= 2 && lowerHay.includes(extId))
        return true
    }
    return false
  }

  const migrated = structuredClone(payload)
  // `M13-1-R8 P0-02 ②`: Strip any unauthenticated `registeredLocalProvenanceIds` on legacy v1 files;
  // legacy migration NEVER grants unauthenticated v2 provenance registry credit!
  delete migrated.registeredLocalProvenanceIds
  const makeLegacyProvenance = (tag: string, contentSemanticDigest: string): KnowledgeProvenance => {
    const localTok = `legacy_disk_v1:${tag}`
    return {
      origin: 'game_observation',
      derivedFrom: [localTok],
      verificationProofIds: [],
      contentSemanticDigest,
      contentVersion: 1,
      verificationReceiptIds: [`legacy:${tag}:${contentSemanticDigest.slice(0, 16)}`],
    }
  }

  for (const [ruleId, rule] of Object.entries(migrated.rules)) {
    const cleanSourceRef = rule.sourceRef.trim()
    const validLegacyLocalSource = KNOWN_LEGACY_LOCAL_SOURCEREF_RE.test(cleanSourceRef)
    if (
      !rule.provenance
      && validLegacyLocalSource
      && !hasRegisteredExternalToken(`${ruleId} ${rule.title} ${rule.summary} ${rule.sourceRef}`, [ruleId, cleanSourceRef])
    ) {
      migrated.rules[ruleId] = {
        ...rule,
        provenance: makeLegacyProvenance(`rule:${ruleId}`, computeCanonicalRuleSemanticDigest(rule.title, rule.summary)),
      }
    }
  }
  for (const [macroId, macro] of Object.entries(migrated.macros)) {
    if (
      !macro.provenance
      && !hasRegisteredExternalToken(`${macroId} ${macro.name} ${macro.description}`, [macroId])
    ) {
      migrated.macros[macroId] = {
        ...macro,
        provenance: makeLegacyProvenance(`macro:${macroId}`, computeCanonicalMacroSemanticDigest(macro.name, macro.description, macro.steps)),
      }
    }
  }
  for (const [factKey, fact] of Object.entries(migrated.staticFacts)) {
    if (
      !fact.provenance
      && !hasRegisteredExternalToken(`${factKey} ${fact.scope} ${fact.fact}`, [factKey])
    ) {
      migrated.staticFacts[factKey] = {
        ...fact,
        provenance: makeLegacyProvenance(`fact:${factKey}`, computeCanonicalFactSemanticDigest(fact.scope, fact.fact)),
      }
    }
  }
  for (const [skillId, skill] of Object.entries(migrated.skills)) {
    if (
      !skill.provenance
      && !hasRegisteredExternalToken(`${skillId} ${skill.name} ${skill.description}`, [skillId])
    ) {
      migrated.skills[skillId] = {
        ...skill,
        provenance: makeLegacyProvenance(`skill:${skillId}`, computeCanonicalSkillSemanticDigest(skill)),
      }
    }
  }
  migrated.provenanceSchemaVersion = 2
  return migrated
}

/**
 * Shared fail-closed provenance eligibility gate (`M13-1-R2..R8 P0-02` & `P0-03`) executed identically across
 * `PersistentGameMemoryStore.save()`, `load()`, `mergeSessionIntoPersistentMemory()`, and `hydrateSessionFromPersistentMemory()`.
 */
export function assertPersistentMemoryProvenanceEligibility(
  payload: PersistentGameMemoryPayload,
  options?: Omit<ProvenanceValidationOptions, 'verificationProofs' | 'allowLegacyMissingProvenance' | 'expectedKnowledgeBinding'>,
): PersistentGameMemoryPayload {
  const validated = v.parse(PersistentGameMemoryPayloadSchema, payload) as PersistentGameMemoryPayload
  const expectedDomain = options?.expectedDomainId ?? validated.gameId
  const sealedDisk = resolveVerifiedDiskPayloadAttestation(
    payload,
    expectedDomain,
    options?.persistentMemoryVerifier,
  )
  const effectiveDiskAttestation = options?.diskAttestation ?? sealedDisk?.credential
  const combinedKnownExternal = new Set<string>([
    ...(validated.knownExternalHypothesisIds ?? []),
    ...(options?.knownExternalHypothesisIds ?? []),
  ])
  const effectiveRegisteredLocalIds = (() => {
    if (!options?.registeredLocalProvenanceIds && !sealedDisk && !options?.requireStrictLocalRegistry)
      return undefined
    const out = new Set<string>()
    for (const id of sealedDisk?.attestedLocalProvenanceIds ?? [])
      out.add(id)
    for (const id of options?.registeredLocalProvenanceIds ?? [])
      out.add(id.trim())
    return out
  })()

  const baseProvOpts: ProvenanceValidationOptions = {
    verificationProofs: validated.verificationProofs ?? {},
    unverifiedHypothesisIds: options?.unverifiedHypothesisIds,
    knownExternalHypothesisIds: combinedKnownExternal.size > 0 ? combinedKnownExternal : undefined,
    registeredLocalProvenanceIds: effectiveRegisteredLocalIds,
    requireStrictLocalRegistry: options?.requireStrictLocalRegistry,
    revokedProofIds: options?.revokedProofIds,
    revokedTimelineEpochs: options?.revokedTimelineEpochs,
    trustedDispatchReceiptRefs: options?.trustedDispatchReceiptRefs,
    trustedEvidenceRefs: options?.trustedEvidenceRefs,
    trustedRequestIds: options?.trustedRequestIds,
    kernelRequestRegistry: options?.kernelRequestRegistry,
    resolvedGoalIds: options?.resolvedGoalIds,
    requireTrustedVerificationSets: options?.requireTrustedVerificationSets,
    requireKernelIssuedProof: options?.requireKernelIssuedProof,
    requireSealedDiskAttestation: options?.requireSealedDiskAttestation,
    diskAttestation: effectiveDiskAttestation,
    persistentMemoryVerifier: options?.persistentMemoryVerifier,
    expectedDomainId: expectedDomain,
    expectedTimelineId: options?.expectedTimelineId,
    runPolicy: options?.runPolicy,
    allowLegacyMissingProvenance: false,
  }

  // `M13-1-R5..R8 P0-02 C`: Validate EVERY proof entry in `validated.verificationProofs` (including unreferenced proofs!)
  if (!areAllVerificationProofsInRegistryValid(validated.verificationProofs, {
    revokedProofIds: options?.revokedProofIds,
    revokedTimelineEpochs: options?.revokedTimelineEpochs,
    trustedDispatchReceiptRefs: options?.trustedDispatchReceiptRefs,
    trustedEvidenceRefs: options?.trustedEvidenceRefs,
    trustedRequestIds: options?.trustedRequestIds,
    kernelRequestRegistry: options?.kernelRequestRegistry,
    resolvedGoalIds: options?.resolvedGoalIds,
    requireTrustedVerificationSets: options?.requireTrustedVerificationSets,
    requireKernelIssuedProof: options?.requireKernelIssuedProof,
    requireSealedDiskAttestation: options?.requireSealedDiskAttestation,
    diskAttestation: effectiveDiskAttestation,
    persistentMemoryVerifier: options?.persistentMemoryVerifier,
    expectedDomainId: expectedDomain,
    expectedTimelineId: options?.expectedTimelineId,
    runPolicy: options?.runPolicy,
  })) {
    throw new Error('Persistent verificationProofs registry rejected: contains invalid or unattested KnowledgeVerificationProof.')
  }

  for (const [ruleId, rule] of Object.entries(validated.rules)) {
    if (containsEphemeralSessionToken(`${ruleId} ${rule.title} ${rule.summary}`))
      throw new Error(`Persistent rule "${ruleId}" rejected: contains ephemeral session token.`)
    const digest = computeCanonicalRuleSemanticDigest(rule.title, rule.summary)
    if (!isProvenanceEligibleForPersistence(rule.provenance, {
      ...baseProvOpts,
      expectedKnowledgeBinding: {
        knowledgeKind: 'rule',
        stableKey: ruleId,
        contentSemanticDigest: digest,
        contentVersion: rule.provenance?.contentVersion,
      },
    })) {
      throw new Error(`Persistent rule "${ruleId}" rejected by fail-closed KnowledgeProvenance gate.`)
    }
  }
  for (const [macroId, macro] of Object.entries(validated.macros)) {
    if (containsEphemeralSessionToken(`${macroId} ${macro.name} ${macro.description}`))
      throw new Error(`Persistent macro "${macroId}" rejected: contains ephemeral session token.`)
    const digest = computeCanonicalMacroSemanticDigest(macro.name, macro.description, macro.steps)
    if (!isProvenanceEligibleForPersistence(macro.provenance, {
      ...baseProvOpts,
      expectedKnowledgeBinding: {
        knowledgeKind: 'macro',
        stableKey: macroId,
        contentSemanticDigest: digest,
        contentVersion: macro.provenance?.contentVersion,
      },
    })) {
      throw new Error(`Persistent macro "${macroId}" rejected by fail-closed KnowledgeProvenance gate.`)
    }
  }
  for (const [factKey, fact] of Object.entries(validated.staticFacts)) {
    if (containsEphemeralSessionToken(`${factKey} ${fact.fact}`))
      throw new Error(`Persistent staticFact "${factKey}" rejected: contains ephemeral session token.`)
    const digest = computeCanonicalFactSemanticDigest(fact.scope, fact.fact)
    if (!isProvenanceEligibleForPersistence(fact.provenance, {
      ...baseProvOpts,
      expectedKnowledgeBinding: {
        knowledgeKind: 'fact',
        stableKey: factKey,
        contentSemanticDigest: digest,
        contentVersion: fact.provenance?.contentVersion,
      },
    })) {
      throw new Error(`Persistent staticFact "${factKey}" rejected by fail-closed KnowledgeProvenance gate.`)
    }
  }
  for (const [skillId, skill] of Object.entries(validated.skills)) {
    if (containsEphemeralSessionToken(`${skillId} ${skill.name} ${skill.description}`))
      throw new Error(`Persistent skill "${skillId}" rejected: contains ephemeral session token.`)
    const digest = computeCanonicalSkillSemanticDigest(skill)
    if (!isProvenanceEligibleForPersistence(skill.provenance, {
      ...baseProvOpts,
      expectedKnowledgeBinding: {
        knowledgeKind: 'skill',
        stableKey: skillId,
        contentSemanticDigest: digest,
        contentVersion: skill.provenance?.contentVersion,
      },
    })) {
      throw new Error(`Persistent skill "${skillId}" rejected by fail-closed KnowledgeProvenance gate.`)
    }
  }

  if (options?.requireStrictLocalRegistry && !sealedDisk) {
    // When returning an unsealed validated payload for save(), normalize `registeredLocalProvenanceIds` strictly
    // to referenced attested tokens from `effectiveRegisteredLocalIds` (preserving intact sealed payloads verbatim for HMAC checks).
    const referencedLocalIds = new Set<string>()
    const collectVerifiedLocal = (prov?: KnowledgeProvenance) => {
      for (const raw of prov?.derivedFrom ?? []) {
        const trimmed = raw.trim()
        if (
          trimmed
          && effectiveRegisteredLocalIds?.has(trimmed)
          && !combinedKnownExternal.has(trimmed)
          && !options?.unverifiedHypothesisIds?.has(trimmed)
        ) {
          referencedLocalIds.add(trimmed)
        }
      }
    }
    for (const r of Object.values(validated.rules))
      collectVerifiedLocal(r.provenance)
    for (const m of Object.values(validated.macros))
      collectVerifiedLocal(m.provenance)
    for (const f of Object.values(validated.staticFacts))
      collectVerifiedLocal(f.provenance)
    for (const s of Object.values(validated.skills))
      collectVerifiedLocal(s.provenance)
    if (referencedLocalIds.size > 4096) {
      throw new Error(
        `Persistent registeredLocalProvenanceIds registry exceeded maximum capacity (4096; received ${referencedLocalIds.size}); refusing silent truncation.`,
      )
    }
    const out: PersistentGameMemoryPayload = {
      ...validated,
      provenanceSchemaVersion: 2,
    }
    if (referencedLocalIds.size > 0)
      out.registeredLocalProvenanceIds = [...referencedLocalIds]
    else
      delete out.registeredLocalProvenanceIds
    return out
  }

  return {
    ...validated,
    provenanceSchemaVersion: 2,
  }
}

/**
 * Hydrates initial session `memoryLedger` and `skillRegistry` from Layer C
 * `PersistentGameMemoryPayload` ONLY when `runPolicy.crossEpisodeMemory` is `'read'` or `'read_write'`.
 * Never accepts caller-fabricated plain `attestedProofDigests` sets (`M13-1-R7 P0-02 C.1`);
 * cold-start disk proofs are accepted exclusively when `params.persistentMemory` carries a
 * store-sealed `PersistentMemoryDiskAttestation` matching its full cryptographic SHA-256!
 */
export function hydrateSessionFromPersistentMemory(params: {
  runPolicy: RunPolicy
  expectedGameId?: string
  persistentMemory?: PersistentGameMemoryPayload
  persistentMemoryVerifier?: import('../campaign/proof-seal').TrustedPersistentStoreVerifier
  requireStrictLocalRegistry?: boolean
  memoryLedger: GenericMemoryLedgerState
  skillRegistry: SkillRegistryState
  unverifiedHypothesisIds?: ReadonlySet<string>
  knownExternalHypothesisIds?: ReadonlySet<string>
  registeredLocalProvenanceIds?: ReadonlySet<string>
  revokedProofIds?: ReadonlySet<string>
  revokedTimelineEpochs?: ReadonlySet<number>
}): {
  memoryLedger: GenericMemoryLedgerState
  skillRegistry: SkillRegistryState
  hydratedRulesCount: number
  hydratedSkillsCount: number
  hydratedFactsCount: number
  attestedLocalProvenanceIds: string[]
  verifiedHistoricalProofs: Record<string, KnowledgeVerificationProof>
} {
  if (
    params.runPolicy.crossEpisodeMemory === 'off'
    || !params.persistentMemory
    || (params.expectedGameId !== undefined && params.persistentMemory.gameId !== params.expectedGameId)
  ) {
    return {
      memoryLedger: params.memoryLedger,
      skillRegistry: params.skillRegistry,
      hydratedRulesCount: 0,
      hydratedSkillsCount: 0,
      hydratedFactsCount: 0,
      attestedLocalProvenanceIds: [],
      verifiedHistoricalProofs: {},
    }
  }

  const expectedDomain = params.expectedGameId ?? params.persistentMemory.gameId
  const sealedDisk = resolveVerifiedDiskPayloadAttestation(
    params.persistentMemory,
    expectedDomain,
    params.persistentMemoryVerifier,
  )

  if (!areAllVerificationProofsInRegistryValid(params.persistentMemory.verificationProofs, {
    expectedDomainId: expectedDomain,
    requireKernelIssuedProof: true,
    diskAttestation: sealedDisk?.credential,
    persistentMemoryVerifier: params.persistentMemoryVerifier,
  })) {
    return {
      memoryLedger: params.memoryLedger,
      skillRegistry: params.skillRegistry,
      hydratedRulesCount: 0,
      hydratedSkillsCount: 0,
      hydratedFactsCount: 0,
      attestedLocalProvenanceIds: [],
      verifiedHistoricalProofs: {},
    }
  }

  const nextLedger: GenericMemoryLedgerState = structuredClone(params.memoryLedger)
  let nextSkills: SkillRegistryState = structuredClone(params.skillRegistry)
  let hydratedRulesCount = 0
  let hydratedSkillsCount = 0
  let hydratedFactsCount = 0

  const combinedKnownExternal = new Set<string>([
    ...(params.persistentMemory.knownExternalHypothesisIds ?? []),
    ...(params.knownExternalHypothesisIds ?? []),
  ])
  const effectiveRegisteredLocalIds = (() => {
    if (!params.registeredLocalProvenanceIds && !sealedDisk && !params.requireStrictLocalRegistry)
      return undefined
    const out = new Set<string>()
    for (const id of sealedDisk?.attestedLocalProvenanceIds ?? [])
      out.add(id)
    for (const id of params.registeredLocalProvenanceIds ?? [])
      out.add(id.trim())
    return out
  })()
  const verifiedHydrationProofs: Record<string, KnowledgeVerificationProof> = {}
  for (const [pid, proof] of Object.entries(params.persistentMemory.verificationProofs ?? {})) {
    if (
      proof
      && proof.proofId.trim() === pid.trim()
      && isValidKnowledgeVerificationProof(proof, {
        revokedProofIds: params.revokedProofIds,
        expectedDomainId: expectedDomain,
        runPolicy: params.runPolicy,
        requireKernelIssuedProof: true,
        diskAttestation: sealedDisk?.credential,
        persistentMemoryVerifier: params.persistentMemoryVerifier,
      })
    ) {
      verifiedHydrationProofs[pid] = structuredClone(proof)
    }
  }
  const hydrateProvenanceBase: ProvenanceValidationOptions = {
    verificationProofs: verifiedHydrationProofs,
    unverifiedHypothesisIds: params.unverifiedHypothesisIds,
    knownExternalHypothesisIds: combinedKnownExternal.size > 0 ? combinedKnownExternal : undefined,
    registeredLocalProvenanceIds: effectiveRegisteredLocalIds,
    requireStrictLocalRegistry: params.requireStrictLocalRegistry,
    revokedProofIds: params.revokedProofIds,
    expectedDomainId: expectedDomain,
    runPolicy: params.runPolicy,
    requireKernelIssuedProof: true,
    diskAttestation: sealedDisk?.credential,
    persistentMemoryVerifier: params.persistentMemoryVerifier,
    allowLegacyMissingProvenance: false,
  }
  const hydratedLocalAncestorTokens = new Set<string>(sealedDisk?.attestedLocalProvenanceIds ?? [])
  const collectVerifiedLocalTokens = (prov?: KnowledgeProvenance) => {
    if (!prov)
      return
    for (const raw of prov.derivedFrom) {
      const trimmed = raw.trim()
      if (
        trimmed
        && isKnownLocalAncestorToken(
          trimmed,
          params.requireStrictLocalRegistry
            ? (effectiveRegisteredLocalIds ?? new Set<string>())
            : effectiveRegisteredLocalIds,
        )
        && !combinedKnownExternal.has(trimmed)
        && !params.unverifiedHypothesisIds?.has(trimmed)
      ) {
        hydratedLocalAncestorTokens.add(trimmed)
      }
    }
  }

  for (const [ruleId, rule] of Object.entries(params.persistentMemory.rules ?? {})) {
    if (!rule?.summary || containsEphemeralSessionToken(`${ruleId} ${rule.title ?? ''} ${rule.summary}`))
      continue
    const digest = computeCanonicalRuleSemanticDigest(rule.title, rule.summary)
    if (!isProvenanceEligibleForPersistence(rule.provenance, {
      ...hydrateProvenanceBase,
      expectedKnowledgeBinding: {
        knowledgeKind: 'rule',
        stableKey: ruleId,
        contentSemanticDigest: digest,
        contentVersion: rule.provenance?.contentVersion,
      },
    })) {
      continue
    }
    collectVerifiedLocalTokens(rule.provenance)
    if (!nextLedger.rules[ruleId]) {
      nextLedger.rules[ruleId] = {
        ...structuredClone(rule),
        lifetime: 'persistent',
      }
      nextLedger.revision += 1
      hydratedRulesCount += 1
    }
  }

  for (const [macroId, macro] of Object.entries(params.persistentMemory.macros ?? {})) {
    if (!macro?.name || !Array.isArray(macro.steps))
      continue
    const digest = computeCanonicalMacroSemanticDigest(macro.name, macro.description, macro.steps)
    if (!isProvenanceEligibleForPersistence(macro.provenance, {
      ...hydrateProvenanceBase,
      expectedKnowledgeBinding: {
        knowledgeKind: 'macro',
        stableKey: macroId,
        contentSemanticDigest: digest,
        contentVersion: macro.provenance?.contentVersion,
      },
    })) {
      continue
    }
    collectVerifiedLocalTokens(macro.provenance)
    if (!nextLedger.macros[macroId]) {
      nextLedger.macros[macroId] = structuredClone(macro)
      nextLedger.revision += 1
    }
  }

  for (const [factKey, staticFact] of Object.entries(params.persistentMemory.staticFacts ?? {})) {
    if (!staticFact?.fact || containsEphemeralSessionToken(`${factKey} ${staticFact.fact}`))
      continue
    const digest = computeCanonicalFactSemanticDigest(staticFact.scope, staticFact.fact)
    if (!isProvenanceEligibleForPersistence(staticFact.provenance, {
      ...hydrateProvenanceBase,
      expectedKnowledgeBinding: {
        knowledgeKind: 'fact',
        stableKey: factKey,
        contentSemanticDigest: digest,
        contentVersion: staticFact.provenance?.contentVersion,
      },
    })) {
      continue
    }
    collectVerifiedLocalTokens(staticFact.provenance)
    if (!nextLedger.facts[factKey]) {
      nextLedger.facts[factKey] = {
        key: staticFact.key,
        scope: staticFact.scope,
        fact: staticFact.fact,
        lifetime: 'persistent',
        stepIndex: 0,
        updatedAt: staticFact.updatedAt,
        ...(staticFact.provenance ? { provenance: structuredClone(staticFact.provenance) } : {}),
      }
      nextLedger.revision += 1
      hydratedFactsCount += 1
    }
  }

  for (const skillSpec of Object.values(params.persistentMemory.skills ?? {})) {
    if (!skillSpec?.skillId || !Array.isArray(skillSpec.steps))
      continue
    const digest = computeCanonicalSkillSemanticDigest(skillSpec)
    if (!isProvenanceEligibleForPersistence(skillSpec.provenance, {
      ...hydrateProvenanceBase,
      expectedKnowledgeBinding: {
        knowledgeKind: 'skill',
        stableKey: skillSpec.skillId,
        contentSemanticDigest: digest,
        contentVersion: skillSpec.provenance?.contentVersion,
      },
    })) {
      continue
    }
    collectVerifiedLocalTokens(skillSpec.provenance)
    if (!nextSkills.skills[skillSpec.skillId]) {
      nextSkills = upsertSkillSpec(nextSkills, structuredClone(skillSpec), 0)
      hydratedSkillsCount += 1
    }
  }

  return {
    memoryLedger: nextLedger,
    skillRegistry: nextSkills,
    hydratedRulesCount,
    hydratedSkillsCount,
    hydratedFactsCount,
    attestedLocalProvenanceIds: [...hydratedLocalAncestorTokens],
    verifiedHistoricalProofs: verifiedHydrationProofs,
  }
}

function resolveDeduplicatedVerificationReceipts(params: {
  kind: CertifiedKnowledgeKind
  stableKey: string
  digest: string
  contentVersion: number
  sameSemanticContent: boolean
  prevProv?: KnowledgeProvenance
  incomingProv?: KnowledgeProvenance
  minFallbackCount?: number
}): { verificationReceiptIds: string[], verifiedCount: number } {
  const buildDeterministicBaseReceipt = (prov?: KnowledgeProvenance): string[] => {
    const out: string[] = []
    for (const r of prov?.verificationReceiptIds ?? []) {
      const clean = r.trim()
      if (clean && !out.includes(clean))
        out.push(clean)
    }
    for (const pid of prov?.verificationProofIds ?? []) {
      const tok = `proof:${pid.trim()}`
      if (pid.trim() && !out.includes(tok))
        out.push(tok)
    }
    if (out.length === 0) {
      out.push(`verif:${params.kind}:${params.stableKey}:v${params.contentVersion}:${params.digest.slice(0, 16)}`)
    }
    return out
  }
  const combined: string[] = []
  if (params.sameSemanticContent && params.prevProv) {
    for (const r of buildDeterministicBaseReceipt(params.prevProv)) {
      if (!combined.includes(r))
        combined.push(r)
    }
  }
  for (const r of buildDeterministicBaseReceipt(params.incomingProv)) {
    if (!combined.includes(r))
      combined.push(r)
  }
  const capped = combined.slice(0, 256)
  const floor = params.minFallbackCount ?? 1
  return {
    verificationReceiptIds: capped,
    verifiedCount: Math.max(floor, capped.length),
  }
}

function resolveDeduplicatedUsageReceipts(params: {
  stableKey: string
  digest: string
  contentVersion: number
  sameSemanticContent: boolean
  prevProv?: KnowledgeProvenance
  prevUsageCount?: number
  incomingProv?: KnowledgeProvenance
  incomingUsageCount?: number
}): { usageReceiptIds: string[], usageCount: number } {
  const collect = (prov?: KnowledgeProvenance, fallbackCount = 0): string[] => {
    const out: string[] = []
    for (const r of prov?.usageReceiptIds ?? []) {
      const clean = r.trim()
      if (clean && !out.includes(clean))
        out.push(clean)
    }
    if (out.length === 0 && fallbackCount > 0) {
      const capped = Math.min(8, Math.max(1, fallbackCount))
      for (let i = 1; i <= capped; i += 1) {
        out.push(`usage:${params.stableKey}:v${params.contentVersion}:${params.digest.slice(0, 16)}#${i}`)
      }
    }
    return out
  }
  const combined: string[] = []
  if (params.sameSemanticContent) {
    for (const r of collect(params.prevProv, params.prevUsageCount ?? 0)) {
      if (!combined.includes(r))
        combined.push(r)
    }
  }
  for (const r of collect(params.incomingProv, params.incomingUsageCount ?? 0)) {
    if (!combined.includes(r))
      combined.push(r)
  }
  const capped = combined.slice(0, 256)
  return {
    usageReceiptIds: capped,
    usageCount: Math.max(1, capped.length),
  }
}

/**
 * Extracts verified cross-episode rules (`lifetime === 'persistent'` or `verifiedCount >= 2`),
 * verified skills/macros, and explicit `lifetime === 'persistent'` static facts into Layer C
 * `PersistentGameMemoryPayload`, rejecting any item containing ephemeral session IDs or
 * content-mismatched / unattested proofs (`M13-1-R8 P0-02 ①②③⑤` & `P0-03 ②`).
 */
export function mergeSessionIntoPersistentMemory(
  existing: PersistentGameMemoryPayload | undefined,
  params: {
    gameId: string
    sessionResult?: AtomicAgentSessionResult
    requireKernelSealedSession?: boolean
    requireStrictLocalRegistry?: boolean
    persistentMemoryVerifier?: import('../campaign/proof-seal').TrustedPersistentStoreVerifier
    memoryLedger?: GenericMemoryLedgerState
    skillRegistry?: SkillRegistryState
    persistentRuleCandidates?: ReadonlyArray<{
      ruleId: string
      title?: string
      summary: string
      provenance?: KnowledgeProvenance
    }>
    verificationProofs?: Readonly<Record<string, KnowledgeVerificationProof>>
    sessionVerificationProofs?: Readonly<Record<string, KnowledgeVerificationProof>>
    historicalVerificationProofs?: Readonly<Record<string, KnowledgeVerificationProof>>
    unverifiedHypothesisIds?: ReadonlySet<string>
    knownExternalHypothesisIds?: ReadonlySet<string>
    registeredLocalProvenanceIds?: ReadonlySet<string>
    revokedProofIds?: ReadonlySet<string>
    revokedTimelineEpochs?: ReadonlySet<number>
    trustedDispatchReceiptRefs?: ReadonlySet<string>
    trustedEvidenceRefs?: ReadonlySet<string>
    trustedRequestIds?: ReadonlySet<string>
    kernelRequestRegistry?: ReadonlyMap<string, ImmutableKernelRequestRecord>
    resolvedGoalIds?: ReadonlySet<string>
    expectedTimelineId?: string
    runPolicy?: RunPolicy
    crossEpisodePriors?: CrossEpisodePriorLedger
    nowIso?: string
  },
): PersistentGameMemoryPayload {
  if (existing && existing.gameId !== params.gameId) {
    throw new Error(
      `Refusing to merge persistent memory for gameId "${params.gameId}" onto mismatched payload "${existing.gameId}".`,
    )
  }
  const existingSealed = existing
    ? resolveVerifiedDiskPayloadAttestation(existing, params.gameId, params.persistentMemoryVerifier)
    : undefined
  const sessionSeal = params.sessionResult
    ? readKernelSessionProvenanceSeal(params.sessionResult, params.gameId)
    : undefined
  const strictSessionMode = params.requireKernelSealedSession === true
  const effectiveUnverifiedIds: ReadonlySet<string> | undefined = sessionSeal
    ? new Set([...sessionSeal.unverifiedHypothesisIds, ...sessionSeal.revokedHypothesisIds])
    : (strictSessionMode
        ? new Set([
            ...(params.unverifiedHypothesisIds ?? []),
            ...(params.sessionResult?.unverifiedHypothesisIds ?? []),
            ...(params.sessionResult?.revokedHypothesisIds ?? []),
          ])
        : params.unverifiedHypothesisIds)
  const effectiveKnownExternalIds: ReadonlySet<string> | undefined = sessionSeal
    ? new Set([
        ...sessionSeal.knownExternalHypothesisIds,
        ...sessionSeal.unverifiedHypothesisIds,
        ...sessionSeal.revokedHypothesisIds,
      ])
    : (strictSessionMode
        ? new Set([
            ...(params.knownExternalHypothesisIds ?? []),
            ...(params.sessionResult?.knownExternalHypothesisIds ?? []),
            ...(params.sessionResult?.unverifiedHypothesisIds ?? []),
            ...(params.sessionResult?.revokedHypothesisIds ?? []),
          ])
        : params.knownExternalHypothesisIds)
  const effectiveRevokedProofIds = sessionSeal ? sessionSeal.revokedProofIds : params.revokedProofIds
  const effectiveRevokedEpochs = sessionSeal ? sessionSeal.revokedTimelineEpochs : params.revokedTimelineEpochs
  const effectiveTrustedDispatch = sessionSeal
    ? sessionSeal.trustedDispatchReceiptRefs
    : (strictSessionMode ? new Set<string>() : params.trustedDispatchReceiptRefs)
  const effectiveTrustedEvidence = sessionSeal
    ? sessionSeal.trustedEvidenceRefs
    : (strictSessionMode ? new Set<string>() : params.trustedEvidenceRefs)
  const effectiveTrustedRequests = sessionSeal
    ? sessionSeal.trustedRequestIds
    : (strictSessionMode ? new Set<string>() : params.trustedRequestIds)
  const effectiveKernelRequestRegistry = sessionSeal
    ? sessionSeal.kernelRequestRegistry
    : (strictSessionMode ? new Map<string, ImmutableKernelRequestRecord>() : params.kernelRequestRegistry)
  const effectiveResolvedGoals = sessionSeal
    ? sessionSeal.resolvedObjectiveIds
    : (strictSessionMode ? new Set<string>() : params.resolvedGoalIds)
  const effectiveExpectedTimelineId = sessionSeal ? sessionSeal.timelineId : params.expectedTimelineId

  const nowIso = params.nowIso ?? new Date().toISOString()
  const base = existing ? structuredClone(existing) : createEmptyPersistentGameMemory(params.gameId)
  base.gameId = params.gameId
  base.updatedAt = nowIso
  base.episodeCount += 1
  base.provenanceSchemaVersion = 2
  delete base.proofAttestations
  delete base.envelopeAttestation

  const mergedKnownExternal = new Set<string>([
    ...(base.knownExternalHypothesisIds ?? []),
    ...(effectiveKnownExternalIds ?? []),
    ...(effectiveUnverifiedIds ?? []),
  ])
  const historicalLocalIds: ReadonlySet<string> | undefined = existingSealed
    ? existingSealed.attestedLocalProvenanceIds
    : (params.requireStrictLocalRegistry
        ? new Set<string>()
        : (base.registeredLocalProvenanceIds ? new Set(base.registeredLocalProvenanceIds) : undefined))
  const sessionMintedLocalIds: ReadonlySet<string> | undefined = sessionSeal
    ? sessionSeal.registeredLocalProvenanceIds
    : (strictSessionMode ? new Set<string>() : params.registeredLocalProvenanceIds)
  const incomingLocalIds: ReadonlySet<string> | undefined = (
    sessionMintedLocalIds !== undefined
    || params.requireStrictLocalRegistry
  )
    ? new Set([
        ...(historicalLocalIds ?? []),
        ...(sessionMintedLocalIds ?? []),
      ])
    : undefined

  // `M13-1-R8 P0-02 ⑤`: Partition historical disk proofs vs incoming current-timeline proofs so
  // cold-start proofs from an earlier timeline NEVER invalidate valid new proofs from the current session!
  const existingProofValidityOpts = {
    revokedProofIds: effectiveRevokedProofIds,
    expectedDomainId: params.gameId,
    runPolicy: params.runPolicy,
    requireKernelIssuedProof: true,
    diskAttestation: existingSealed?.credential,
    persistentMemoryVerifier: params.persistentMemoryVerifier,
  }
  const incomingProofValidityOpts = {
    revokedProofIds: effectiveRevokedProofIds,
    revokedTimelineEpochs: effectiveRevokedEpochs,
    expectedDomainId: params.gameId,
    runPolicy: params.runPolicy,
    trustedDispatchReceiptRefs: effectiveTrustedDispatch,
    trustedEvidenceRefs: effectiveTrustedEvidence,
    trustedRequestIds: effectiveTrustedRequests,
    kernelRequestRegistry: effectiveKernelRequestRegistry,
    resolvedGoalIds: effectiveResolvedGoals,
    expectedTimelineId: effectiveExpectedTimelineId,
    requireTrustedVerificationSets: true,
    requireKernelIssuedProof: true,
    diskAttestation: existingSealed?.credential,
    persistentMemoryVerifier: params.persistentMemoryVerifier,
  }

  const isRevokedCurrentProof = (pid: string, proof: KnowledgeVerificationProof | undefined): boolean => Boolean(
    effectiveRevokedProofIds?.has(pid)
    || (proof && effectiveRevokedEpochs?.has(proof.timelineEpoch)),
  )
  const partitionedHistoricalIncoming: Record<string, KnowledgeVerificationProof> = {}
  const partitionedCurrentIncoming: Record<string, KnowledgeVerificationProof> = {}
  if (sessionSeal) {
    for (const [pid, proof] of Object.entries(sessionSeal.historicalVerificationProofs))
      partitionedHistoricalIncoming[pid] = proof
    for (const [pid, proof] of Object.entries(sessionSeal.sessionVerificationProofs)) {
      if (isRevokedCurrentProof(pid, proof))
        continue
      partitionedCurrentIncoming[pid] = proof
    }
  }
  else if (!strictSessionMode) {
    for (const [pid, proof] of Object.entries(params.historicalVerificationProofs ?? {}))
      partitionedHistoricalIncoming[pid] = proof
    for (const [pid, proof] of Object.entries(params.sessionVerificationProofs ?? {})) {
      if (isRevokedCurrentProof(pid, proof))
        continue
      partitionedCurrentIncoming[pid] = proof
    }
    for (const [pid, proof] of Object.entries(params.verificationProofs ?? {})) {
      if (pid in partitionedHistoricalIncoming || pid in partitionedCurrentIncoming)
        continue
      const matchesHistoricalDisk = Boolean(
        effectiveExpectedTimelineId
        && proof?.timelineId?.trim() !== effectiveExpectedTimelineId.trim()
        && existingSealed
        && base.verificationProofs?.[pid],
      )
      if (matchesHistoricalDisk) {
        partitionedHistoricalIncoming[pid] = proof
      }
      else {
        if (isRevokedCurrentProof(pid, proof))
          continue
        partitionedCurrentIncoming[pid] = proof
      }
    }
  }

  const combinedProofs: Record<string, KnowledgeVerificationProof> = {}
  if (areAllVerificationProofsInRegistryValid(base.verificationProofs, existingProofValidityOpts)) {
    for (const [pid, proof] of Object.entries(base.verificationProofs ?? {})) {
      if (proof.proofId === pid && isValidKnowledgeVerificationProof(proof, existingProofValidityOpts))
        combinedProofs[pid] = structuredClone(proof)
    }
  }
  for (const [pid, proof] of Object.entries(partitionedHistoricalIncoming)) {
    if (proof?.proofId === pid && isValidKnowledgeVerificationProof(proof, existingProofValidityOpts))
      combinedProofs[pid] = structuredClone(proof)
  }
  if (
    Object.keys(partitionedCurrentIncoming).length > 0
    && areAllVerificationProofsInRegistryValid(partitionedCurrentIncoming, incomingProofValidityOpts)
  ) {
    for (const [pid, proof] of Object.entries(partitionedCurrentIncoming)) {
      if (proof.proofId === pid && isValidKnowledgeVerificationProof(proof, incomingProofValidityOpts))
        combinedProofs[pid] = structuredClone(proof)
    }
  }

  const retainedProofIds = new Set<string>()
  const checkProvenance = (
    provenance: KnowledgeProvenance | undefined,
    expectedBinding: {
      knowledgeKind: CertifiedKnowledgeKind
      stableKey: string
      contentSemanticDigest: string
      contentVersion?: number
    },
    isIncomingSessionItem = false,
  ): boolean => {
    const activeLocalSet = isIncomingSessionItem ? incomingLocalIds : historicalLocalIds
    const isHistoricalOnly = !isIncomingSessionItem
    const ok = isProvenanceEligibleForPersistence(provenance, {
      verificationProofs: combinedProofs,
      unverifiedHypothesisIds: effectiveUnverifiedIds,
      knownExternalHypothesisIds: mergedKnownExternal.size > 0 ? mergedKnownExternal : undefined,
      ...(activeLocalSet ? { registeredLocalProvenanceIds: activeLocalSet } : {}),
      requireStrictLocalRegistry: params.requireStrictLocalRegistry,
      revokedProofIds: effectiveRevokedProofIds,
      ...(isHistoricalOnly ? {} : { revokedTimelineEpochs: effectiveRevokedEpochs }),
      expectedDomainId: params.gameId,
      runPolicy: params.runPolicy,
      requireKernelIssuedProof: true,
      diskAttestation: existingSealed?.credential,
      persistentMemoryVerifier: params.persistentMemoryVerifier,
      expectedKnowledgeBinding: expectedBinding,
      allowLegacyMissingProvenance: false,
    })
    if (ok && provenance) {
      for (const pid of provenance.verificationProofIds) {
        if (combinedProofs[pid])
          retainedProofIds.add(pid)
      }
    }
    return ok
  }

  for (const [ruleId, rule] of Object.entries(base.rules)) {
    const digest = computeCanonicalRuleSemanticDigest(rule.title, rule.summary)
    if (
      containsEphemeralSessionToken(`${ruleId} ${rule.title} ${rule.summary}`)
      || !checkProvenance(rule.provenance, {
        knowledgeKind: 'rule',
        stableKey: ruleId,
        contentSemanticDigest: digest,
        contentVersion: rule.provenance?.contentVersion,
      }, false)
    ) {
      delete base.rules[ruleId]
    }
  }
  for (const [macroId, macro] of Object.entries(base.macros)) {
    const digest = computeCanonicalMacroSemanticDigest(macro.name, macro.description, macro.steps)
    if (
      containsEphemeralSessionToken(`${macroId} ${macro.name} ${macro.description}`)
      || !checkProvenance(macro.provenance, {
        knowledgeKind: 'macro',
        stableKey: macroId,
        contentSemanticDigest: digest,
        contentVersion: macro.provenance?.contentVersion,
      }, false)
    ) {
      delete base.macros[macroId]
    }
  }
  for (const [factKey, fact] of Object.entries(base.staticFacts)) {
    const digest = computeCanonicalFactSemanticDigest(fact.scope, fact.fact)
    if (
      containsEphemeralSessionToken(`${factKey} ${fact.fact}`)
      || !checkProvenance(fact.provenance, {
        knowledgeKind: 'fact',
        stableKey: factKey,
        contentSemanticDigest: digest,
        contentVersion: fact.provenance?.contentVersion,
      }, false)
    ) {
      delete base.staticFacts[factKey]
    }
  }
  for (const [skillId, skill] of Object.entries(base.skills)) {
    const digest = computeCanonicalSkillSemanticDigest(skill)
    if (
      containsEphemeralSessionToken(`${skillId} ${skill.name} ${skill.description}`)
      || !checkProvenance(skill.provenance, {
        knowledgeKind: 'skill',
        stableKey: skillId,
        contentSemanticDigest: digest,
        contentVersion: skill.provenance?.contentVersion,
      }, false)
    ) {
      delete base.skills[skillId]
    }
  }

  const stampCanonicalProvenance = (
    prov: KnowledgeProvenance | undefined,
    digest: string,
    extra?: {
      verificationReceiptIds?: readonly string[]
      usageReceiptIds?: readonly string[]
    },
  ): KnowledgeProvenance | undefined => {
    if (!prov)
      return undefined
    return {
      ...structuredClone(prov),
      contentSemanticDigest: digest,
      contentVersion: prov.contentVersion ?? 1,
      ...(extra?.verificationReceiptIds?.length ? { verificationReceiptIds: [...extra.verificationReceiptIds] } : {}),
      ...(extra?.usageReceiptIds?.length ? { usageReceiptIds: [...extra.usageReceiptIds] } : {}),
    }
  }

  if (params.memoryLedger) {
    for (const [ruleId, rule] of Object.entries(params.memoryLedger.rules)) {
      const ruleDigest = computeCanonicalRuleSemanticDigest(rule.title, rule.summary)
      const prev = base.rules[ruleId]
      const prevDigest = prev ? computeCanonicalRuleSemanticDigest(prev.title, prev.summary) : undefined
      // `M13-1-FINAL P0-03`: Require BOTH semantic digest AND `contentVersion` equality so `v1(A) -> v2(B) -> v3(A)`
      // never inherits `v1`'s verification receipts!
      const semanticUnchanged = Boolean(
        prev
        && prevDigest === ruleDigest
        && (prev.provenance?.contentVersion ?? 1) === (rule.provenance?.contentVersion ?? 1),
      )
      const isExternalRule = provenanceHasExternalLineage(rule.provenance, mergedKnownExternal, effectiveUnverifiedIds)
      const wasSemanticallyEditedInSession = (rule.provenance?.contentVersion ?? 1) > 1
      const eligible = isExternalRule
        ? rule.provenance?.origin === 'verified_external_learning'
        : (
            rule.lifetime === 'persistent'
            || (!wasSemanticallyEditedInSession && (rule.verifiedCount ?? 0) >= 2)
          )
      if (!eligible)
        continue
      if (containsEphemeralSessionToken(`${ruleId} ${rule.title} ${rule.summary}`))
        continue
      if (!checkProvenance(rule.provenance, {
        knowledgeKind: 'rule',
        stableKey: ruleId,
        contentSemanticDigest: ruleDigest,
        contentVersion: rule.provenance?.contentVersion,
      }, true)) {
        continue
      }
      // `M13-1-R8 P0-03 ②`: Compute `verifiedCount` strictly by deduplicating independent
      // `verificationReceiptIds` for `(kind, stableKey, contentVersion, digest)` — re-merges & re-saves are idempotent!
      const dedupVerif = resolveDeduplicatedVerificationReceipts({
        kind: 'rule',
        stableKey: ruleId,
        digest: ruleDigest,
        contentVersion: rule.provenance?.contentVersion ?? 1,
        sameSemanticContent: semanticUnchanged,
        prevProv: prev?.provenance,
        incomingProv: rule.provenance,
        minFallbackCount: !isExternalRule && !wasSemanticallyEditedInSession && prev === undefined && (rule.verifiedCount ?? 0) >= 2 && !(rule.provenance?.verificationReceiptIds?.length)
          ? 2
          : 1,
      })
      const stampedProv = stampCanonicalProvenance(rule.provenance, ruleDigest, {
        verificationReceiptIds: dedupVerif.verificationReceiptIds,
      })
      base.rules[ruleId] = {
        ...structuredClone(rule),
        lifetime: 'persistent',
        verifiedCount: dedupVerif.verifiedCount,
        ...(stampedProv ? { provenance: stampedProv } : {}),
      }
    }

    for (const [macroId, macro] of Object.entries(params.memoryLedger.macros)) {
      if ((macro.verifiedCount ?? 0) < 1)
        continue
      if (containsEphemeralSessionToken(`${macroId} ${macro.name} ${macro.description}`))
        continue
      const macroDigest = computeCanonicalMacroSemanticDigest(macro.name, macro.description, macro.steps)
      if (!checkProvenance(macro.provenance, {
        knowledgeKind: 'macro',
        stableKey: macroId,
        contentSemanticDigest: macroDigest,
        contentVersion: macro.provenance?.contentVersion,
      }, true)) {
        continue
      }
      const prevMacro = base.macros[macroId]
      const prevMacroDigest = prevMacro
        ? computeCanonicalMacroSemanticDigest(prevMacro.name, prevMacro.description, prevMacro.steps)
        : undefined
      const macroSemanticUnchanged = Boolean(
        prevMacro
        && prevMacroDigest === macroDigest
        && (prevMacro.provenance?.contentVersion ?? 1) === (macro.provenance?.contentVersion ?? 1),
      )
      const dedupVerif = resolveDeduplicatedVerificationReceipts({
        kind: 'macro',
        stableKey: macroId,
        digest: macroDigest,
        contentVersion: macro.provenance?.contentVersion ?? 1,
        sameSemanticContent: macroSemanticUnchanged,
        prevProv: prevMacro?.provenance,
        incomingProv: macro.provenance,
      })
      const dedupUsage = resolveDeduplicatedUsageReceipts({
        stableKey: macroId,
        digest: macroDigest,
        contentVersion: macro.provenance?.contentVersion ?? 1,
        sameSemanticContent: macroSemanticUnchanged,
        prevProv: prevMacro?.provenance,
        prevUsageCount: prevMacro?.usageCount,
        incomingProv: macro.provenance,
        incomingUsageCount: macro.usageCount,
      })
      const stampedMacroProv = stampCanonicalProvenance(macro.provenance, macroDigest, {
        verificationReceiptIds: dedupVerif.verificationReceiptIds,
        usageReceiptIds: dedupUsage.usageReceiptIds,
      })
      base.macros[macroId] = {
        ...structuredClone(macro),
        verifiedCount: dedupVerif.verifiedCount,
        usageCount: dedupUsage.usageCount,
        ...(stampedMacroProv ? { provenance: stampedMacroProv } : {}),
      }
    }

    for (const [factKey, fact] of Object.entries(params.memoryLedger.facts)) {
      if (fact.lifetime !== 'persistent')
        continue
      if (containsEphemeralSessionToken(`${factKey} ${fact.fact}`))
        continue
      const factDigest = computeCanonicalFactSemanticDigest(fact.scope, fact.fact)
      if (!checkProvenance(fact.provenance, {
        knowledgeKind: 'fact',
        stableKey: factKey,
        contentSemanticDigest: factDigest,
        contentVersion: fact.provenance?.contentVersion,
      }, true)) {
        continue
      }
      const prev = base.staticFacts[factKey]
      const prevFactDigest = prev ? computeCanonicalFactSemanticDigest(prev.scope, prev.fact) : undefined
      const factSemanticUnchanged = Boolean(
        prev
        && prevFactDigest === factDigest
        && (prev.provenance?.contentVersion ?? 1) === (fact.provenance?.contentVersion ?? 1),
      )
      const dedupVerif = resolveDeduplicatedVerificationReceipts({
        kind: 'fact',
        stableKey: factKey,
        digest: factDigest,
        contentVersion: fact.provenance?.contentVersion ?? 1,
        sameSemanticContent: factSemanticUnchanged,
        prevProv: prev?.provenance,
        incomingProv: fact.provenance,
      })
      const stampedFactProv = stampCanonicalProvenance(fact.provenance, factDigest, {
        verificationReceiptIds: dedupVerif.verificationReceiptIds,
      })
      base.staticFacts[factKey] = {
        key: fact.key,
        scope: fact.scope,
        fact: fact.fact,
        verifiedCount: dedupVerif.verifiedCount,
        updatedAt: nowIso,
        ...(stampedFactProv ? { provenance: stampedFactProv } : {}),
      }
    }
  }

  if (params.skillRegistry) {
    for (const [skillId, entry] of Object.entries(params.skillRegistry.skills)) {
      if (entry.stats.demoted || entry.stats.successes < 1)
        continue
      if (containsEphemeralSessionToken(`${skillId} ${entry.spec.name} ${entry.spec.description}`))
        continue
      const skillDigest = computeCanonicalSkillSemanticDigest(entry.spec)
      if (!checkProvenance(entry.spec.provenance, {
        knowledgeKind: 'skill',
        stableKey: skillId,
        contentSemanticDigest: skillDigest,
        contentVersion: entry.spec.provenance?.contentVersion,
      }, true)) {
        continue
      }
      const stampedSkillProv = stampCanonicalProvenance(entry.spec.provenance, skillDigest)
      base.skills[skillId] = {
        ...structuredClone(entry.spec),
        ...(stampedSkillProv ? { provenance: stampedSkillProv } : {}),
      }
    }
  }

  for (const cand of params.persistentRuleCandidates ?? []) {
    const cleanId = cand.ruleId.trim()
    const cleanSummary = cand.summary.trim()
    if (!cleanId || !cleanSummary)
      continue
    if (containsEphemeralSessionToken(`${cleanId} ${cand.title ?? ''} ${cleanSummary}`))
      continue
    const candTitle = cand.title?.trim() || cleanId
    const candDigest = computeCanonicalRuleSemanticDigest(candTitle, cleanSummary)
    if (!checkProvenance(cand.provenance, {
      knowledgeKind: 'rule',
      stableKey: cleanId,
      contentSemanticDigest: candDigest,
      contentVersion: cand.provenance?.contentVersion,
    }, true)) {
      continue
    }
    const prev = base.rules[cleanId]
    const prevCandDigest = prev ? computeCanonicalRuleSemanticDigest(prev.title, prev.summary) : undefined
    const candSemanticUnchanged = Boolean(
      prev
      && prevCandDigest === candDigest
      && (prev.provenance?.contentVersion ?? 1) === (cand.provenance?.contentVersion ?? 1),
    )
    const dedupVerif = resolveDeduplicatedVerificationReceipts({
      kind: 'rule',
      stableKey: cleanId,
      digest: candDigest,
      contentVersion: cand.provenance?.contentVersion ?? 1,
      sameSemanticContent: candSemanticUnchanged,
      prevProv: prev?.provenance,
      incomingProv: cand.provenance,
    })
    const stampedCandProv = stampCanonicalProvenance(cand.provenance, candDigest, {
      verificationReceiptIds: dedupVerif.verificationReceiptIds,
    })
    base.rules[cleanId] = {
      ruleId: cleanId,
      title: candTitle,
      summary: cleanSummary,
      sourceRef: 'curator:persistent_candidate',
      lifetime: 'persistent',
      verifiedCount: dedupVerif.verifiedCount,
      learnedAt: nowIso,
      ...(stampedCandProv ? { provenance: stampedCandProv } : {}),
    }
  }

  // `M13-1-R8 P0-02 ③`: Prune `registeredLocalProvenanceIds` strictly to referenced surviving items
  // intersected with allowed local registry IDs, and throw explicitly if capacity exceeds 4096!
  const allowedLocalPool: ReadonlySet<string> | undefined = (
    incomingLocalIds !== undefined || historicalLocalIds !== undefined
  )
    ? new Set<string>([...(historicalLocalIds ?? []), ...(incomingLocalIds ?? [])])
    : undefined
  const survivingLocalProvenanceIds = new Set<string>()
  const collectSurvivingReferencedLocalIds = (prov?: KnowledgeProvenance) => {
    if (!prov)
      return
    for (const raw of prov.derivedFrom) {
      const trimmed = raw.trim()
      if (
        trimmed
        && isKnownLocalAncestorToken(
          trimmed,
          params.requireStrictLocalRegistry ? (allowedLocalPool ?? new Set<string>()) : allowedLocalPool,
        )
        && !mergedKnownExternal.has(trimmed)
        && !effectiveUnverifiedIds?.has(trimmed)
      ) {
        survivingLocalProvenanceIds.add(trimmed)
      }
    }
  }
  for (const r of Object.values(base.rules))
    collectSurvivingReferencedLocalIds(r.provenance)
  for (const m of Object.values(base.macros))
    collectSurvivingReferencedLocalIds(m.provenance)
  for (const f of Object.values(base.staticFacts))
    collectSurvivingReferencedLocalIds(f.provenance)
  for (const s of Object.values(base.skills))
    collectSurvivingReferencedLocalIds(s.provenance)

  if (survivingLocalProvenanceIds.size > 4096) {
    throw new Error(
      `Persistent registeredLocalProvenanceIds registry exceeded maximum capacity (4096; received ${survivingLocalProvenanceIds.size}); refusing silent truncation.`,
    )
  }
  if (survivingLocalProvenanceIds.size > 0)
    base.registeredLocalProvenanceIds = [...survivingLocalProvenanceIds]
  else
    delete base.registeredLocalProvenanceIds

  const survivingProofIds = new Set<string>()
  const collectSurvivingProofIds = (prov?: KnowledgeProvenance) => {
    for (const pid of prov?.verificationProofIds ?? []) {
      if (combinedProofs[pid])
        survivingProofIds.add(pid)
    }
  }
  for (const r of Object.values(base.rules))
    collectSurvivingProofIds(r.provenance)
  for (const m of Object.values(base.macros))
    collectSurvivingProofIds(m.provenance)
  for (const f of Object.values(base.staticFacts))
    collectSurvivingProofIds(f.provenance)
  for (const s of Object.values(base.skills))
    collectSurvivingProofIds(s.provenance)
  for (const pid of retainedProofIds) {
    if (combinedProofs[pid] && survivingProofIds.has(pid))
      survivingProofIds.add(pid)
  }

  if (survivingProofIds.size > 0) {
    const nextProofs: Record<string, KnowledgeVerificationProof> = {}
    for (const pid of survivingProofIds) {
      if (combinedProofs[pid])
        nextProofs[pid] = structuredClone(combinedProofs[pid]!)
    }
    if (Object.keys(nextProofs).length > 0)
      base.verificationProofs = nextProofs
    else
      delete base.verificationProofs
  }
  else {
    delete base.verificationProofs
  }

  if (mergedKnownExternal.size > 4096) {
    throw new Error(
      `Persistent knownExternalHypothesisIds registry exceeded maximum capacity (4096; received ${mergedKnownExternal.size}); refusing silent truncation.`,
    )
  }
  if (mergedKnownExternal.size > 0) {
    base.knownExternalHypothesisIds = [...mergedKnownExternal]
  }
  else {
    delete base.knownExternalHypothesisIds
  }

  if (params.crossEpisodePriors) {
    const rawSerialized = serializeCrossEpisodePriorLedger(params.crossEpisodePriors)
    const verified = deserializeCrossEpisodePriorLedger(rawSerialized, params.gameId)
    if (verified.ok)
      base.crossEpisodePriorsJson = serializeCrossEpisodePriorLedger(verified.ledger)
  }

  return base
}
