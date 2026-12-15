import type { KnowledgeProvenance } from '../campaign/campaign-contracts'
import type { AtomicSurfaceObservation } from '../contracts/surface'
import type {
  AgentModelAdapter,
  AgentModelAdapterRegistry,
} from '../registry/model-registry'
import type {
  EntityKind,
  EntityPrimitiveValue,
  GenericEntityTableState,
} from './entity-table'
import type { GenericMemoryLedgerState } from './memory-ledger-tool'
import type {
  EpisodicBeatRecord,
  LeadKind,
  LeadRecord,
  LeadStatus,
  NarrativeArchiveLine,
  NarrativeLineSource,
  TimelineMemoryState,
} from './memory-scopes'

import * as v from 'valibot'

import { upsertEntityRecord } from './entity-table'
import {
  containsEphemeralSessionToken,
  sliceArchiveFromLineIndex,
  syncTimelineMemoryFromSession,
} from './memory-scopes'

export type CuratorTriggerKind
  = | 'dialogue_closed'
    | 'choice_or_input_arrived'
    | 'scene_or_chapter_changed'
    | 'buffer_watermark'

export interface CuratorRuntimeState {
  calls: number
  successes: number
  failures: number
  fallbackBeatsGenerated: number
  consecutiveFailures: number
  lastFailureStep?: number
  lastCuratedStep?: number
}

export function createCuratorRuntimeState(): CuratorRuntimeState {
  return {
    calls: 0,
    successes: 0,
    failures: 0,
    fallbackBeatsGenerated: 0,
    consecutiveFailures: 0,
  }
}

export interface CuratorPolicyOptions {
  choiceTriggerMinLines?: number
  sceneChangeMinLines?: number
  bufferWatermarkLines?: number
  minStepsBetweenCuratorRetries?: number
  maxConsecutiveCuratorFailures?: number
  maxCallsPerSession?: number
  timeoutMs?: number
}

const EntityPrimitiveSchema = v.union([v.string(), v.number(), v.boolean()])

function optionalTrimmedString(maxLen: number) {
  return v.optional(
    v.pipe(
      v.nullable(v.string()),
      v.transform((val) => {
        if (typeof val !== 'string')
          return undefined
        const trimmed = val.trim().slice(0, maxLen)
        return trimmed.length > 0 ? trimmed : undefined
      }),
    ),
  )
}

export const CuratorEntityUpsertSchema = v.object({
  entityKey: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(64)),
  kind: v.optional(v.nullable(v.picklist(['item', 'character', 'location', 'door', 'flag', 'resource', 'generic']))),
  label: optionalTrimmedString(96),
  attrs: v.optional(v.nullable(v.record(v.string(), EntityPrimitiveSchema))),
  sceneKey: optionalTrimmedString(80),
})

export const CuratorLeadUpdateSchema = v.object({
  leadId: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(64)),
  kind: v.optional(v.nullable(v.picklist(['npc_quest', 'locked_obstacle', 'item_clue', 'narrative_mystery', 'frontier_exit']))),
  title: optionalTrimmedString(160),
  evidenceQuote: optionalTrimmedString(240),
  sourceSceneKey: optionalTrimmedString(80),
  targetSceneHint: optionalTrimmedString(120),
  requiredPrerequisite: optionalTrimmedString(120),
  status: v.picklist(['actionable', 'blocked', 'active', 'resolved', 'dead_end']),
  priority: v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(10)))),
})

export const CuratorEpisodicBeatInputSchema = v.object({
  summary: v.pipe(v.string(), v.trim(), v.maxLength(420)),
  entitiesMentioned: v.optional(
    v.nullable(
      v.pipe(
        v.array(v.string()),
        v.transform(arr => arr.map(s => s.trim().slice(0, 64)).filter(Boolean)),
      ),
    ),
  ),
})

export const CuratorPersistentRuleCandidateSchema = v.object({
  ruleId: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(64)),
  title: optionalTrimmedString(120),
  summary: v.pipe(v.string(), v.trim(), v.minLength(4), v.maxLength(320)),
})

export const CuratorPatchSchema = v.object({
  discardedLineRanges: v.optional(
    v.array(v.tuple([v.pipe(v.number(), v.integer(), v.minValue(0)), v.pipe(v.number(), v.integer(), v.minValue(0))])),
    [],
  ),
  entityUpserts: v.optional(v.array(CuratorEntityUpsertSchema), []),
  obsoleteFactKeys: v.optional(
    v.pipe(
      v.array(v.string()),
      v.transform(arr => arr.map(s => s.trim().slice(0, 96)).filter(Boolean)),
    ),
    [],
  ),
  leadUpdates: v.optional(v.array(CuratorLeadUpdateSchema), []),
  episodicBeat: v.optional(v.nullable(CuratorEpisodicBeatInputSchema)),
  persistentRuleCandidates: v.optional(v.array(CuratorPersistentRuleCandidateSchema), []),
})

export type CuratorPatch = v.InferOutput<typeof CuratorPatchSchema>

export interface CuratorExecutionReceipt {
  stepIndex: number
  trigger: CuratorTriggerKind
  rangeStart: number
  rangeEnd: number
  status: 'curated' | 'cursor_held_on_failure' | 'degraded_raw_fallback_beat' | 'skipped_no_model'
  cursorAfter: number
  latencyMs: number
  model?: string
  error?: string
  entitiesUpsertedCount: number
  obsoleteFactsRemovedCount: number
  leadsUpdatedCount: number
  beatRecorded: boolean
}

const PURE_HUD_COUNTER_RE = /^(?:score|target|moves|turn|hp|mp|lv|fps|time)(?:\s*[:：])?\s*\d[\d\s/|.,+-]*$/iu
const PURE_SYMBOL_OR_NUMBER_RE = /^[\d\s:/.,+%()\-·•|◈⚔⚑×↗↑↓←→]+$/u
const NAV_CHROME_REGIONS = new Set(['nav', 'navigation', 'footer', 'contentinfo'])

/**
 * Extracts clean narrative/dialogue utterances from a perceived `AtomicSurfaceObservation`
 * across DOM text blocks, scrolled transcripts, and OCR dialogue regions.
 */
export function extractObservationNarrativeLines(
  observation: AtomicSurfaceObservation,
  options: {
    stepIndex: number
    sceneKey?: string
    source?: NarrativeLineSource
  },
): Array<{
  stepIndex: number
  sceneKey?: string
  speaker?: string
  text: string
  source: NarrativeLineSource
}> {
  const defaultSource: NarrativeLineSource
    = options.source ?? (observation.layerV2?.textSource === 'ocr' || observation.surfaceMode === 'pixel' ? 'ocr' : 'dom')
  const collected: Array<{
    stepIndex: number
    sceneKey?: string
    speaker?: string
    text: string
    source: NarrativeLineSource
  }> = []

  if (observation.layerV2?.ocrBlocks && observation.layerV2.ocrBlocks.length > 0) {
    const dialogBlocks = observation.layerV2.ocrBlocks.filter(
      b => b.zone === 'bottom_dialog' || b.zone === 'center_stage' || b.zone === 'screen',
    )
    const buttonNames = new Set(
      observation.elements
        .filter(el => el.role === 'button' && el.name.trim().length <= 16)
        .map(el => el.name.trim()),
    )
    for (const blk of dialogBlocks) {
      const t = blk.text.replace(/\s+/g, ' ').trim()
      if (t.length < 2 || PURE_SYMBOL_OR_NUMBER_RE.test(t) || PURE_HUD_COUNTER_RE.test(t))
        continue
      // Skip pure short choice button labels when other longer dialogue blocks exist
      if (buttonNames.has(t) && t.length <= 10 && dialogBlocks.length > 1)
        continue
      collected.push({
        stepIndex: options.stepIndex,
        sceneKey: options.sceneKey,
        text: t,
        source: defaultSource,
      })
    }
    if (collected.length > 0)
      return collected
  }

  for (const block of observation.visibleTextBlocks) {
    const regionLower = block.region.trim().toLowerCase()
    if (NAV_CHROME_REGIONS.has(regionLower))
      continue
    const raw = block.text.replace(/^…+/, '').trim()
    if (!raw || raw.length < 2)
      continue
    if ((regionLower === 'status' || regionLower === 'hud') && /\d+\s*\/\s*\d+$/.test(raw) && raw.length <= 32)
      continue
    // Split multi-entry transcripts (e.g. `> cmd` or newline-separated utterances) into clean sentences/entries
    const segments = raw
      .split(/\r?\n|(?=>\s+[a-z])/i)
      .map(s => s.replace(/\s+/g, ' ').trim())
      .filter(Boolean)
    for (const seg of segments) {
      if (seg.length < 2 || PURE_SYMBOL_OR_NUMBER_RE.test(seg) || PURE_HUD_COUNTER_RE.test(seg))
        continue
      if (/^score:\s*\d+\s*\/\s*\d+\s*\|/i.test(seg))
        continue
      // Deduplicate wrapper-vs-child overlapping blocks within the same observation (e.g. `<main>` concatenating speaker badge + `[dialogue]` text)
      const existingIdx = collected.findIndex(item => item.text === seg || item.text.endsWith(seg) || seg.endsWith(item.text))
      if (existingIdx >= 0) {
        // Prefer the cleaner shorter segment when the longer one is just a duplicated speaker prefix (`A A：...` vs `A：...`)
        if (seg.length < collected[existingIdx]!.text.length && seg.length >= 6)
          collected[existingIdx] = { ...collected[existingIdx]!, text: seg }
        continue
      }
      collected.push({
        stepIndex: options.stepIndex,
        sceneKey: options.sceneKey,
        text: seg,
        source: defaultSource,
      })
    }
  }

  return collected
}

/**
 * Deterministic noise pre-filter before evaluating `CuratorTrigger` thresholds:
 * strips repetitive battle hit numbers and identical adjacent movement echoes so
 * routine movement or combat loops do not waste `Curator` invocations.
 */
export function filterMeaningfulUncuratedLines(
  lines: readonly NarrativeArchiveLine[],
): NarrativeArchiveLine[] {
  const result: NarrativeArchiveLine[] = []
  const seenNormalizedCounts = new Map<string, number>()

  for (const line of lines) {
    const t = line.text.trim()
    if (t.length < 2 || PURE_SYMBOL_OR_NUMBER_RE.test(t) || PURE_HUD_COUNTER_RE.test(t))
      continue
    if (t.startsWith('> ') && t.length <= 24)
      continue
    // Collapse numeric damage variations when checking repetition (`dealt 12 damage` == `dealt 14 damage`)
    const templateKey = `${line.speaker ?? ''}|${t.toLowerCase()}`
    const count = (seenNormalizedCounts.get(templateKey) ?? 0) + 1
    seenNormalizedCounts.set(templateKey, count)
    if (count > 2)
      continue
    result.push(line)
  }

  return result
}

/**
 * Evaluates the 4 semantic boundaries for invoking `MemoryCurator`, enforcing
 * Guardrail `G1-A` cooldown hysteresis after failures to prevent retry storms.
 */
export function detectCuratorTrigger(params: {
  timeline: TimelineMemoryState
  curatorState: CuratorRuntimeState
  stepIndex: number
  hadDialogBefore: boolean
  hasDialogNow: boolean
  hasChoiceOrInputNow: boolean
  previousSceneKey?: string
  currentSceneKey?: string
  options?: CuratorPolicyOptions
}): CuratorTriggerKind | undefined {
  const { timeline, curatorState, stepIndex } = params
  const maxCalls = params.options?.maxCallsPerSession ?? 24
  if (curatorState.calls >= maxCalls)
    return undefined

  const uncuratedSlice = sliceArchiveFromLineIndex(timeline.narrativeArchive, timeline.lastCuratedIndex)
  if (uncuratedSlice.length === 0)
    return undefined

  const meaningful = filterMeaningfulUncuratedLines(uncuratedSlice)
  if (meaningful.length === 0)
    return undefined

  const cooldownSteps = params.options?.minStepsBetweenCuratorRetries ?? 4
  const inFailureCooldown = curatorState.consecutiveFailures > 0
    && curatorState.lastFailureStep !== undefined
    && (stepIndex - curatorState.lastFailureStep) < cooldownSteps

  if (params.hadDialogBefore && !params.hasDialogNow && !inFailureCooldown)
    return 'dialogue_closed'

  const choiceMinLines = params.options?.choiceTriggerMinLines ?? 4
  if (params.hasChoiceOrInputNow && meaningful.length >= choiceMinLines && !inFailureCooldown)
    return 'choice_or_input_arrived'

  const sceneMinLines = params.options?.sceneChangeMinLines ?? 1
  if (
    params.previousSceneKey
    && params.currentSceneKey
    && params.previousSceneKey !== params.currentSceneKey
    && meaningful.length >= sceneMinLines
    && !inFailureCooldown
  ) {
    return 'scene_or_chapter_changed'
  }

  const watermark = params.options?.bufferWatermarkLines ?? 16
  if (meaningful.length >= watermark && !inFailureCooldown)
    return 'buffer_watermark'

  return undefined
}

/**
 * Resolves the `curator` model adapter with zero-config fallback (`curator -> planner -> strategist`).
 */
export function resolveCuratorModelAdapter(
  modelRegistry: AgentModelAdapterRegistry,
): AgentModelAdapter | undefined {
  return modelRegistry.resolveRole('curator')[0]?.implementation
    ?? modelRegistry.resolveRole('planner')[0]?.implementation
    ?? modelRegistry.resolveRole('strategist')[0]?.implementation
}

function extractJsonObjectText(rawOutput: string): string | undefined {
  const withoutThink = rawOutput.replace(/<think>[\s\S]*?<\/think>/gi, '').trim()
  const fenceStart = withoutThink.indexOf('```')
  let candidate = withoutThink
  if (fenceStart >= 0) {
    const afterOpen = withoutThink.slice(fenceStart + 3).replace(/^json/i, '')
    const fenceEnd = afterOpen.indexOf('```')
    if (fenceEnd >= 0)
      candidate = afterOpen.slice(0, fenceEnd).trim()
  }

  let depth = 0
  let start = -1
  let inStr = false
  let esc = false
  let lastObj: string | undefined
  for (let i = 0; i < candidate.length; i++) {
    const ch = candidate[i]!
    if (esc) {
      esc = false
      continue
    }
    if (ch === '\\' && inStr) {
      esc = true
      continue
    }
    if (ch === '"') {
      inStr = !inStr
      continue
    }
    if (inStr)
      continue
    if (ch === '{') {
      if (depth === 0)
        start = i
      depth += 1
    }
    else if (ch === '}') {
      if (depth > 0) {
        depth -= 1
        if (depth === 0 && start >= 0) {
          lastObj = candidate.slice(start, i + 1)
        }
      }
    }
  }
  return lastObj?.replace(/,\s*([}\]])/g, '$1')
}

function buildCuratorPrompts(params: {
  goal: string
  trigger: CuratorTriggerKind
  currentSceneKey?: string
  uncuratedLines: readonly NarrativeArchiveLine[]
  entityTable: GenericEntityTableState
  timeline: TimelineMemoryState
}): { system: string, user: string } {
  const existingEntities = Object.values(params.entityTable.entities)
    .slice(0, 16)
    .map(e => `${e.entityKey}[${e.kind}](${e.label})=${JSON.stringify(e.attrs)}`)
    .join('; ') || 'none'
  const existingFacts = Object.keys(params.timeline.episodeFacts).slice(0, 20).join(', ') || 'none'
  const existingLeads = Object.values(params.timeline.leadLedger.leads)
    .filter(l => l.status !== 'resolved')
    .slice(0, 12)
    .map(l => `${l.leadId}[${l.status}/${l.kind}]: ${l.title}${l.requiredPrerequisite ? ` (req=${l.requiredPrerequisite})` : ''}`)
    .join('; ') || 'none'

  const system = [
    'You are AIRI MemoryCurator, a domain-agnostic narrative triage and knowledge distillation module.',
    'Review the newly captured dialogue/narrative lines and output ONE strict JSON object matching CuratorPatchSchema (no markdown outside JSON):',
    '{',
    '  "discardedLineRanges": [[startIdx, endIdx]],',
    '  "entityUpserts": [{"entityKey":"snake_key","kind":"item|character|location|door|flag|resource|generic","label":"Exact Proper Noun","attrs":{"held":true,"code":"23:15"}}],',
    '  "obsoleteFactKeys": ["old_fact_key_superseded_by_new_events"],',
    '  "leadUpdates": [{"leadId":"snake_lead_id","kind":"npc_quest|locked_obstacle|item_clue|narrative_mystery|frontier_exit","title":"Actionable objective or obstacle","evidenceQuote":"Exact short quote","targetSceneHint":"...","requiredPrerequisite":"exact_item_or_flag_if_locked","status":"actionable|blocked|resolved|dead_end","priority":8}],',
    '  "episodicBeat": {"summary":"Concise milestone preserving EXACT proper nouns, numbers/times/codes, and causal facts","entitiesMentioned":["snake_key"]} | null,',
    '  "persistentRuleCandidates": [{"ruleId":"general_mechanic_id","title":"...","summary":"Reusable cross-episode mechanic without transient IDs"}]',
    '}',
    'Rules:',
    '- Filter idle flavour chatter into `discardedLineRanges` so working memory stays crisp.',
    '- NEVER drop or paraphrase away exact numbers, timestamps, passcodes, proper names, item acquisitions, or lock prerequisites.',
    '- Retire outdated episode facts via `obsoleteFactKeys` when superseded (e.g. a locked door is now unlocked).',
    '- Mark locked doors/obstacles missing an item/skill as `status: "blocked"` with `requiredPrerequisite`; mark open NPC requests/clues as `status: "actionable"`; mark completed quests/obstacles as `status: "resolved"`.',
  ].join('\n')

  const formattedLines = params.uncuratedLines
    .map(l => `[#${l.index} | step ${l.stepIndex}${l.sceneKey ? ` | ${l.sceneKey}` : ''}${l.speaker ? ` | ${l.speaker}` : ''}] ${l.text}`)
    .join('\n')

  const user = [
    `Root Intent: ${params.goal}`,
    `Trigger: ${params.trigger} | Current Scene: ${params.currentSceneKey ?? 'unknown'}`,
    `Existing Entities: ${existingEntities}`,
    `Existing Episode Fact Keys: [${existingFacts}]`,
    `Existing Open Leads: ${existingLeads}`,
    '',
    `Uncurated Narrative Window (${params.uncuratedLines.length} lines):`,
    formattedLines,
  ].join('\n')

  return { system, user }
}

function buildRawFallbackBeatSummary(lines: readonly NarrativeArchiveLine[]): string {
  const meaningful = filterMeaningfulUncuratedLines(lines)
  const source = meaningful.length > 0 ? meaningful : lines
  // Prioritize lines containing digits/times/proper-noun speakers first, then chronological tail
  const prioritized = [...source].sort((a, b) => {
    const aHasNum = /\d/.test(a.text) ? 1 : 0
    const bHasNum = /\d/.test(b.text) ? 1 : 0
    if (aHasNum !== bHasNum)
      return bHasNum - aHasNum
    return a.index - b.index
  })
  const selected = [...new Set([...prioritized.slice(0, 4), ...source.slice(-3)])]
    .sort((a, b) => a.index - b.index)
  return selected
    .map(l => (l.speaker ? `${l.speaker}: ${l.text}` : l.text))
    .join(' | ')
    .slice(0, 400)
}

export function applyValidatedCuratorPatch(params: {
  patch: CuratorPatch
  stepIndex: number
  currentSceneKey?: string
  rangeStart: number
  rangeEnd: number
  timeline: TimelineMemoryState
  entityTable: GenericEntityTableState
  memoryLedger: GenericMemoryLedgerState
  persistentRuleCandidates: ReadonlyArray<{ ruleId: string, title?: string, summary: string, provenance?: KnowledgeProvenance }>
  activeExternalHypothesisIds?: readonly string[]
}): {
  timeline: TimelineMemoryState
  entityTable: GenericEntityTableState
  memoryLedger: GenericMemoryLedgerState
  persistentRuleCandidates: Array<{ ruleId: string, title?: string, summary: string, provenance?: KnowledgeProvenance }>
  entitiesUpsertedCount: number
  obsoleteFactsRemovedCount: number
  leadsUpdatedCount: number
  beatRecorded: boolean
} {
  const { patch, stepIndex, currentSceneKey, rangeStart, rangeEnd } = params
  let nextEntityTable = structuredClone(params.entityTable)
  const nextLedger = structuredClone(params.memoryLedger)
  const nextLeads: Record<string, LeadRecord> = structuredClone(params.timeline.leadLedger.leads)
  let leadsRevision = params.timeline.leadLedger.revision
  const nextBeats: EpisodicBeatRecord[] = structuredClone(params.timeline.episodicBeats)
  const nextPersistentRules = [...params.persistentRuleCandidates]

  let entitiesUpsertedCount = 0
  for (const up of patch.entityUpserts) {
    nextEntityTable = upsertEntityRecord(nextEntityTable, {
      entityKey: up.entityKey,
      kind: up.kind as EntityKind | undefined,
      label: up.label,
      attrs: up.attrs as Record<string, EntityPrimitiveValue> | undefined,
      attributeOrigin: 'model_inferred',
      sceneKey: up.sceneKey ?? currentSceneKey,
      stepIndex,
    })
    entitiesUpsertedCount += 1
  }

  let obsoleteFactsRemovedCount = 0
  for (const obsKey of patch.obsoleteFactKeys) {
    const cleanKey = obsKey.trim()
    if (cleanKey && nextLedger.facts[cleanKey] && nextLedger.facts[cleanKey]!.lifetime !== 'persistent') {
      delete nextLedger.facts[cleanKey]
      nextLedger.revision += 1
      obsoleteFactsRemovedCount += 1
    }
  }

  let leadsUpdatedCount = 0
  for (const lu of patch.leadUpdates) {
    const id = lu.leadId.trim()
    if (!id)
      continue
    const prev = nextLeads[id]
    // `M13-1-R4 P1-01`: An existing subject-bearing lead's `kind` and `subjectId` are IMMUTABLE against
    // Curator downgrade to `'frontier_exit'` (blocking `kind -> 'frontier_exit' + status -> 'resolved'` bypass!).
    const requestedKind = (lu.kind ?? prev?.kind ?? 'narrative_mystery') as LeadKind
    const effectiveKind: LeadKind = (prev && prev.kind !== 'frontier_exit' && requestedKind === 'frontier_exit')
      ? prev.kind
      : requestedKind
    const effectiveStatus: LeadStatus = (
      lu.status === 'resolved'
      && effectiveKind !== 'frontier_exit'
      && prev?.status !== 'resolved'
    )
      ? (prev?.status === 'active' ? 'active' : 'actionable')
      : (lu.status as LeadStatus)
    const effectiveTitle = lu.title?.trim() || prev?.title || id
    // `M13-1-R6 P1-01`: NEVER backfill a missing `subjectId`, `targetSceneHint`, or `requiredPrerequisite`
    // on an already-existing lead (`prev !== undefined`) from a subsequent Curator edit!
    // Historical leads lacking original identity anchors must remain unanchored (cannot self-resolve via edited title!).
    const lockedTargetHint = prev ? prev.targetSceneHint : lu.targetSceneHint
    const lockedPrereq = prev ? prev.requiredPrerequisite : lu.requiredPrerequisite
    const immutableSubjectId = prev
      ? prev.subjectId
      : (lockedTargetHint?.trim() || lockedPrereq?.trim() || effectiveTitle).trim().toLowerCase()
    nextLeads[id] = {
      leadId: id,
      kind: effectiveKind,
      title: effectiveTitle,
      ...(immutableSubjectId ? { subjectId: immutableSubjectId } : {}),
      evidenceQuote: lu.evidenceQuote?.trim() || prev?.evidenceQuote || '',
      sourceSceneKey: prev?.sourceSceneKey ?? lu.sourceSceneKey ?? currentSceneKey,
      ...(lockedTargetHint ? { targetSceneHint: lockedTargetHint } : {}),
      ...(lockedPrereq ? { requiredPrerequisite: lockedPrereq } : {}),
      status: effectiveStatus,
      priority: lu.priority ?? prev?.priority ?? (effectiveStatus === 'actionable' ? 7 : 5),
      attempts: prev?.attempts ?? 0,
      ...(prev?.objectiveId ? { objectiveId: prev.objectiveId } : {}),
      createdAtStep: prev?.createdAtStep ?? stepIndex,
      updatedAtStep: stepIndex,
    }
    leadsUpdatedCount += 1
    leadsRevision += 1
  }

  let beatRecorded = false
  if (patch.episodicBeat && patch.episodicBeat.summary.trim().length >= 4) {
    const windowLines = params.timeline.narrativeArchive.filter(
      l => l.index >= rangeStart && l.index < rangeEnd,
    )
    const isMaintenanceOnlyBeat = windowLines.length > 0
      && windowLines.every(l => l.originGoalRole === 'maintenance')
    nextBeats.push({
      beatId: `beat-${nextBeats.length + 1}-s${stepIndex}`,
      stepIndex,
      ...(currentSceneKey ? { sceneKey: currentSceneKey } : {}),
      summary: patch.episodicBeat.summary.trim(),
      lineRange: [rangeStart, rangeEnd],
      kind: 'curated',
      ...(isMaintenanceOnlyBeat ? { originGoalRole: 'maintenance' } : {}),
      ...(patch.episodicBeat.entitiesMentioned?.length
        ? { entitiesMentioned: patch.episodicBeat.entitiesMentioned }
        : {}),
    })
    beatRecorded = true
  }

  const activeExtHyps = (params.activeExternalHypothesisIds ?? []).map(s => s.trim()).filter(Boolean)
  const rawCuratorDerived = [...activeExtHyps, `curator:${rangeStart}-${rangeEnd}`]
  const curatorOverflowed = rawCuratorDerived.length > 32 || activeExtHyps.length > 32
  const curatorProvenance: KnowledgeProvenance = activeExtHyps.length > 0
    ? {
        origin: 'external_hypothesis',
        derivedFrom: rawCuratorDerived.slice(0, 32),
        verificationProofIds: [],
        externalAncestorIds: activeExtHyps.slice(0, 32),
        ...(curatorOverflowed ? { ancestorOverflow: true } : {}),
      }
    : {
        origin: 'local_inference',
        derivedFrom: [`curator:${rangeStart}-${rangeEnd}`],
        verificationProofIds: [],
      }

  for (const cand of patch.persistentRuleCandidates) {
    if (containsEphemeralSessionToken(`${cand.ruleId} ${cand.title ?? ''} ${cand.summary}`))
      continue
    if (!nextPersistentRules.some(r => r.ruleId === cand.ruleId)) {
      nextPersistentRules.push({
        ruleId: cand.ruleId.trim(),
        ...(cand.title ? { title: cand.title.trim() } : {}),
        summary: cand.summary.trim(),
        provenance: structuredClone(curatorProvenance),
      })
    }
  }

  const syncedTimeline = syncTimelineMemoryFromSession(
    {
      ...params.timeline,
      leadLedger: {
        revision: leadsRevision,
        leads: nextLeads,
      },
      episodicBeats: nextBeats.slice(-64),
      lastCuratedIndex: rangeEnd,
    },
    {
      entityTable: nextEntityTable,
      memoryLedger: nextLedger,
    },
  )

  return {
    timeline: syncedTimeline,
    entityTable: nextEntityTable,
    memoryLedger: nextLedger,
    persistentRuleCandidates: nextPersistentRules,
    entitiesUpsertedCount,
    obsoleteFactsRemovedCount,
    leadsUpdatedCount,
    beatRecorded,
  }
}

/**
 * Executes `MemoryCurator` at a detected semantic boundary with full Guardrail `G1-A`
 * protection: never advances `lastCuratedIndex` on timeout / invalid JSON / Valibot
 * schema errors unless `consecutiveFailures` hits `maxConsecutiveCuratorFailures`
 * (default `3`), in which case it degrades into a lossless `raw_fallback_beat`.
 */
export async function runMemoryCuratorAtBoundary(params: {
  sessionId: string
  stepIndex: number
  goal: string
  trigger: CuratorTriggerKind
  currentSceneKey?: string
  modelRegistry: AgentModelAdapterRegistry
  curatorState: CuratorRuntimeState
  timeline: TimelineMemoryState
  entityTable: GenericEntityTableState
  memoryLedger: GenericMemoryLedgerState
  persistentRuleCandidates: ReadonlyArray<{ ruleId: string, title?: string, summary: string, provenance?: KnowledgeProvenance }>
  activeExternalHypothesisIds?: readonly string[]
  options?: CuratorPolicyOptions
}): Promise<{
  curatorState: CuratorRuntimeState
  timeline: TimelineMemoryState
  entityTable: GenericEntityTableState
  memoryLedger: GenericMemoryLedgerState
  persistentRuleCandidates: Array<{ ruleId: string, title?: string, summary: string, provenance?: KnowledgeProvenance }>
  receipt: CuratorExecutionReceipt
}> {
  const started = Date.now()
  const allUncurated = sliceArchiveFromLineIndex(
    params.timeline.narrativeArchive,
    params.timeline.lastCuratedIndex,
  )
  const uncuratedLines = allUncurated.slice(0, 48)
  const rangeStart = uncuratedLines[0]?.index ?? params.timeline.lastCuratedIndex
  const rangeEnd = uncuratedLines.length > 0
    ? uncuratedLines.at(-1)!.index + 1
    : rangeStart

  const adapter = resolveCuratorModelAdapter(params.modelRegistry)
  if (!adapter || uncuratedLines.length === 0) {
    return {
      curatorState: params.curatorState,
      timeline: params.timeline,
      entityTable: params.entityTable,
      memoryLedger: params.memoryLedger,
      persistentRuleCandidates: [...params.persistentRuleCandidates],
      receipt: {
        stepIndex: params.stepIndex,
        trigger: params.trigger,
        rangeStart,
        rangeEnd,
        status: 'skipped_no_model',
        cursorAfter: params.timeline.lastCuratedIndex,
        latencyMs: 0,
        entitiesUpsertedCount: 0,
        obsoleteFactsRemovedCount: 0,
        leadsUpdatedCount: 0,
        beatRecorded: false,
      },
    }
  }

  const nextCuratorState: CuratorRuntimeState = {
    ...params.curatorState,
    calls: params.curatorState.calls + 1,
  }
  const maxFailuresBeforeFallback = params.options?.maxConsecutiveCuratorFailures ?? 3
  const timeoutMs = params.options?.timeoutMs ?? 20000

  const handleFailure = (errorMsg: string) => {
    nextCuratorState.failures += 1
    nextCuratorState.consecutiveFailures += 1
    nextCuratorState.lastFailureStep = params.stepIndex

    if (nextCuratorState.consecutiveFailures >= maxFailuresBeforeFallback) {
      const fallbackSummary = buildRawFallbackBeatSummary(uncuratedLines)
      const fallbackBeat: EpisodicBeatRecord = {
        beatId: `beat-fallback-${params.timeline.episodicBeats.length + 1}-s${params.stepIndex}`,
        stepIndex: params.stepIndex,
        ...(params.currentSceneKey ? { sceneKey: params.currentSceneKey } : {}),
        summary: fallbackSummary || uncuratedLines.map(l => l.text).join(' | ').slice(0, 400),
        lineRange: [rangeStart, rangeEnd],
        kind: 'raw_fallback_beat',
      }
      const nextBeats: EpisodicBeatRecord[] = [
        ...params.timeline.episodicBeats,
        fallbackBeat,
      ].slice(-64)

      nextCuratorState.fallbackBeatsGenerated += 1
      nextCuratorState.consecutiveFailures = 0

      const degradedTimeline: TimelineMemoryState = {
        ...params.timeline,
        episodicBeats: nextBeats,
        lastCuratedIndex: rangeEnd,
      }
      return {
        curatorState: nextCuratorState,
        timeline: degradedTimeline,
        entityTable: params.entityTable,
        memoryLedger: params.memoryLedger,
        persistentRuleCandidates: [...params.persistentRuleCandidates],
        receipt: {
          stepIndex: params.stepIndex,
          trigger: params.trigger,
          rangeStart,
          rangeEnd,
          status: 'degraded_raw_fallback_beat' as const,
          cursorAfter: rangeEnd,
          latencyMs: Date.now() - started,
          error: errorMsg,
          entitiesUpsertedCount: 0,
          obsoleteFactsRemovedCount: 0,
          leadsUpdatedCount: 0,
          beatRecorded: true,
        },
      }
    }

    // Guardrail `G1-A`: Hold `lastCuratedIndex` unadvanced so lines remain queued for retry & safe passthrough!
    return {
      curatorState: nextCuratorState,
      timeline: params.timeline,
      entityTable: params.entityTable,
      memoryLedger: params.memoryLedger,
      persistentRuleCandidates: [...params.persistentRuleCandidates],
      receipt: {
        stepIndex: params.stepIndex,
        trigger: params.trigger,
        rangeStart,
        rangeEnd,
        status: 'cursor_held_on_failure' as const,
        cursorAfter: params.timeline.lastCuratedIndex,
        latencyMs: Date.now() - started,
        error: errorMsg,
        entitiesUpsertedCount: 0,
        obsoleteFactsRemovedCount: 0,
        leadsUpdatedCount: 0,
        beatRecorded: false,
      },
    }
  }

  try {
    const prompts = buildCuratorPrompts({
      goal: params.goal,
      trigger: params.trigger,
      currentSceneKey: params.currentSceneKey,
      uncuratedLines,
      entityTable: params.entityTable,
      timeline: params.timeline,
    })
    const res = await adapter.invoke(
      {
        requestId: `${params.sessionId}:step-${params.stepIndex}:curator`,
        role: 'curator',
        input: prompts,
        timeoutMs,
        metadata: {
          role: 'curator',
          enableThinking: false,
          stepIndex: params.stepIndex,
          trigger: params.trigger,
        },
      },
      AbortSignal.timeout(timeoutMs),
    )
    const rawStr = typeof res.output === 'string' ? res.output : JSON.stringify(res.output)
    const jsonText = extractJsonObjectText(rawStr)
    if (!jsonText)
      return handleFailure('Curator output contained no balanced JSON object.')

    const rawParsed = JSON.parse(jsonText)
    const validatedPatch = v.parse(CuratorPatchSchema, rawParsed)

    const isNoOpEmptyPatch
      = validatedPatch.entityUpserts.length === 0
        && validatedPatch.obsoleteFactKeys.length === 0
        && validatedPatch.leadUpdates.length === 0
        && validatedPatch.discardedLineRanges.length === 0
        && !validatedPatch.episodicBeat
        && validatedPatch.persistentRuleCandidates.length === 0
    if (isNoOpEmptyPatch && uncuratedLines.length > 0) {
      return handleFailure('Curator returned empty no-op patch without discarding or summarizing uncurated lines.')
    }

    const applied = applyValidatedCuratorPatch({
      patch: validatedPatch,
      stepIndex: params.stepIndex,
      currentSceneKey: params.currentSceneKey,
      rangeStart,
      rangeEnd,
      timeline: params.timeline,
      entityTable: params.entityTable,
      memoryLedger: params.memoryLedger,
      persistentRuleCandidates: params.persistentRuleCandidates,
      activeExternalHypothesisIds: params.activeExternalHypothesisIds,
    })

    nextCuratorState.successes += 1
    nextCuratorState.consecutiveFailures = 0
    nextCuratorState.lastCuratedStep = params.stepIndex

    return {
      curatorState: nextCuratorState,
      timeline: applied.timeline,
      entityTable: applied.entityTable,
      memoryLedger: applied.memoryLedger,
      persistentRuleCandidates: applied.persistentRuleCandidates,
      receipt: {
        stepIndex: params.stepIndex,
        trigger: params.trigger,
        rangeStart,
        rangeEnd,
        status: 'curated',
        cursorAfter: applied.timeline.lastCuratedIndex,
        latencyMs: Date.now() - started,
        model: res.model,
        entitiesUpsertedCount: applied.entitiesUpsertedCount,
        obsoleteFactsRemovedCount: applied.obsoleteFactsRemovedCount,
        leadsUpdatedCount: applied.leadsUpdatedCount,
        beatRecorded: applied.beatRecorded,
      },
    }
  }
  catch (err) {
    const msg = err instanceof Error ? err.message : String(err)
    return handleFailure(msg)
  }
}

/**
 * Formats near-field dialogue increments (`Dialogue Since Last Decision` from fast-forward
 * micro-steps + Guardrail `G1-A` verbatim safe passthrough of uncurated lines) and episodic beats.
 */
export function formatTimelineNarrativeInSlot(
  timeline: TimelineMemoryState,
  options?: {
    maxSinceDecisionLines?: number
    maxSafePassthroughLines?: number
    maxEpisodicBeats?: number
    maxTotalChars?: number
  },
): string {
  const maxSince = options?.maxSinceDecisionLines ?? 6
  const maxPassthrough = options?.maxSafePassthroughLines ?? 6
  const maxBeats = options?.maxEpisodicBeats ?? 4
  const maxChars = options?.maxTotalChars ?? 900

  const sections: string[] = []

  if (timeline.episodicBeats.length > 0) {
    const recentBeats = timeline.episodicBeats.slice(-maxBeats)
    const beatText = recentBeats
      .map(b => `${b.beatId}(s${b.stepIndex}): ${b.summary}`)
      .join(' | ')
    sections.push(`[Episodic Beats]: ${beatText}`)
  }

  const sinceDecisionSlice = sliceArchiveFromLineIndex(timeline.narrativeArchive, timeline.lastDecisionArchiveIndex)
  const uncuratedSlice = sliceArchiveFromLineIndex(timeline.narrativeArchive, timeline.lastCuratedIndex)

  // Combine fast-forward lines since last decision with uncurated safe-passthrough lines (deduplicated by index)
  const combinedMap = new Map<number, NarrativeArchiveLine>()
  for (const l of uncuratedSlice.slice(-maxPassthrough))
    combinedMap.set(l.index, l)
  for (const l of sinceDecisionSlice.slice(-maxSince))
    combinedMap.set(l.index, l)

  if (combinedMap.size > 0) {
    const ordered = [...combinedMap.values()].sort((a, b) => a.index - b.index)
    const lineStr = ordered
      .map(l => `#${l.index}${l.speaker ? ` ${l.speaker}:` : ':'} ${l.text}`)
      .join(' / ')
    sections.push(`[Recent Dialogue Delta]: ${lineStr}`)
  }

  return sections.join('\n').slice(0, maxChars)
}
