import type {
  AgentPreparedToolCall,
  AgentToolAdapterRegistration,
  AgentToolDispatchReceipt,
  AgentToolInspectResult,
  AgentToolVerificationReceipt,
} from '../registry/tool-contract'
import type { GenericEntityTableState } from './entity-table'
import type {
  EpisodicBeatRecord,
  NarrativeArchiveLine,
  TimelineMemoryState,
} from './memory-scopes'

import {
  agentToolInspectCapability,
  verifyToolTransactionWithMutationGuard,
} from '../registry/tool-contract'

export interface NarrativeSearchQuery {
  query: string
  speaker?: string
  sceneKey?: string
  limit?: number
  contextRadius?: number
}

export interface NarrativeSearchWindowHit {
  kind: 'archive_window' | 'episodic_beat'
  score: number
  sceneKey?: string
  matchedLineIndices: number[]
  beatId?: string
  lines: Array<{
    index: number
    stepIndex: number
    sceneKey?: string
    speaker?: string
    text: string
    isFocalMatch: boolean
  }>
  formattedBlock: string
}

export interface NarrativeSearchResult {
  query: string
  totalArchiveLines: number
  totalBeats: number
  hits: NarrativeSearchWindowHit[]
  formattedSummary: string
}

interface WeightedToken {
  term: string
  weight: number
}

const NUMERIC_OR_TIME_RE = /\d+(?:[:./-]\d+)+|\b\d{2,}\b/g
const HAN_RUN_RE = /[\u3400-\u9FFF]{2,}/g
const LATIN_OR_DIGIT_WORD_RE = /[a-z0-9]+(?:[_'-][a-z0-9]+)*/gi

const cachedSegmenter: Intl.Segmenter | undefined = (() => {
  try {
    if (typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function')
      return new Intl.Segmenter('zh', { granularity: 'word' })
  }
  catch {
    // Fallback to regex + CJK bigram tokenizer when Intl.Segmenter is unavailable
  }
  return undefined
})()

function extractDynamicEntityPhrases(entityTable?: GenericEntityTableState): string[] {
  if (!entityTable)
    return []
  const seen = new Set<string>()
  const phrases: string[] = []
  for (const rec of Object.values(entityTable.entities)) {
    for (const raw of [rec.label, rec.entityKey.replace(/_/g, ' '), rec.entityKey]) {
      const cleaned = raw.trim().toLowerCase()
      if (cleaned.length >= 2 && !seen.has(cleaned)) {
        seen.add(cleaned)
        phrases.push(cleaned)
      }
    }
  }
  return phrases.sort((a, b) => b.length - a.length)
}

/**
 * Guardrail `G2-A`: Pure TypeScript 3-way hybrid tokenizer:
 * 1. `EntityTable` dynamic proper-noun dictionary priority matching (`2.5x` weight);
 * 2. Exact numeric / timestamp preservation (`23:15`, `0451` at `2.2x` weight) + `Intl.Segmenter` natural word segmentation (`1.0x`);
 * 3. CJK character Bigram sliding window (`0.85x`) for out-of-vocabulary proper nouns and 1-char OCR noise resilience.
 */
export function tokenizeHybridNarrativeText(
  rawText: string,
  entityPhrases: readonly string[] = [],
): Map<string, number> {
  const weights = new Map<string, number>()
  const normalized = rawText.replace(/\s+/g, ' ').trim().toLowerCase()
  if (!normalized)
    return weights

  const addTerm = (term: string, weight: number) => {
    const clean = term.trim()
    if (!clean)
      return
    weights.set(clean, (weights.get(clean) ?? 0) + weight)
  }

  // Pass 1: EntityTable dynamic proper-noun dictionary priority matching (2.5x boost)
  for (const phrase of entityPhrases) {
    let pos = 0
    while (pos < normalized.length) {
      const idx = normalized.indexOf(phrase, pos)
      if (idx < 0)
        break
      addTerm(`ent:${phrase}`, 2.5)
      addTerm(phrase, 1.5)
      pos = idx + phrase.length
    }
  }

  // Pass 2a: Exact numeric / clock / cipher tokens (e.g. `23:15`, `0451`)
  for (const match of normalized.matchAll(NUMERIC_OR_TIME_RE)) {
    addTerm(`num:${match[0]!}`, 2.2)
    addTerm(match[0]!, 1.2)
  }

  // Pass 2b: Intl.Segmenter word segmentation (with Latin/digit fallback)
  if (cachedSegmenter) {
    for (const seg of cachedSegmenter.segment(normalized)) {
      if (!seg.isWordLike)
        continue
      const w = seg.segment.trim()
      if (w.length >= 2 || /\d/.test(w))
        addTerm(w, 1.0)
    }
  }
  else {
    for (const match of normalized.matchAll(LATIN_OR_DIGIT_WORD_RE)) {
      if (match[0]!.length >= 2 || /\d/.test(match[0]!))
        addTerm(match[0]!, 1.0)
    }
  }

  // Pass 3: CJK character Bigram sliding window
  const collapsedCjk = normalized.replace(/([\u3400-\u9FFF])\s+(?=[\u3400-\u9FFF])/g, '$1')
  for (const match of collapsedCjk.matchAll(HAN_RUN_RE)) {
    const run = match[0]!
    for (let i = 0; i + 2 <= run.length; i++) {
      addTerm(`bg:${run.slice(i, i + 2)}`, 0.85)
    }
  }

  return weights
}

function computeBm25Score(params: {
  queryTokens: readonly WeightedToken[]
  docTokens: ReadonlyMap<string, number>
  docLen: number
  avgDocLen: number
  docFreq: ReadonlyMap<string, number>
  totalDocs: number
}): number {
  const k1 = 1.5
  const b = 0.75
  const safeAvgLen = Math.max(1, params.avgDocLen)
  let score = 0

  for (const q of params.queryTokens) {
    const tf = params.docTokens.get(q.term) ?? 0
    if (tf <= 0)
      continue
    const df = params.docFreq.get(q.term) ?? 1
    const idf = Math.log(1 + (params.totalDocs - df + 0.5) / (df + 0.5))
    const denom = tf + k1 * (1 - b + b * (params.docLen / safeAvgLen))
    const termScore = idf * ((tf * (k1 + 1)) / Math.max(1e-6, denom))
    score += termScore * q.weight
  }
  return score
}

function formatArchiveLineHeader(line: {
  index: number
  stepIndex: number
  sceneKey?: string
  speaker?: string
  text: string
  isFocalMatch: boolean
}): string {
  const marker = line.isFocalMatch ? '★' : ' '
  const scenePart = line.sceneKey ? ` | ${line.sceneKey}` : ''
  const speakerPart = line.speaker ? ` | ${line.speaker}` : ''
  const maxTextChars = line.isFocalMatch ? 420 : 180
  const clippedText = line.text.length > maxTextChars
    ? `${line.text.slice(0, maxTextChars - 1)}…`
    : line.text
  return `${marker} [#${line.index} | step ${line.stepIndex}${scenePart}${speakerPart}] ${clippedText}`
}

/**
 * Guardrails `G2-A` + `G2-B` + `G2-C`:
 * - Searches STRICTLY inside the passed active `TimelineMemoryState` (`narrativeArchive` + `episodicBeats`),
 *   so rolled-back branches are physically unreachable after `session.restore` (`G2-B`);
 * - Uses 3-way hybrid CJK/Latin/EntityTable BM25 ranking (`G2-A`);
 * - Expands Top-K archive hits with `±2` adjacent lines in the SAME `sceneKey` and merges overlapping windows (`G2-C`).
 */
export function searchTimelineNarrative(
  timeline: TimelineMemoryState,
  input: NarrativeSearchQuery,
): NarrativeSearchResult {
  const rawQuery = (input.query ?? '').trim()
  const speakerFilter = input.speaker?.trim().toLowerCase()
  const sceneFilter = input.sceneKey?.trim().toLowerCase()
  const limit = Math.min(8, Math.max(1, Math.floor(input.limit ?? 5)))
  const radius = Math.min(4, Math.max(0, Math.floor(input.contextRadius ?? 2)))

  const archive = timeline.narrativeArchive
  const beats = timeline.episodicBeats

  if (!rawQuery || (archive.length === 0 && beats.length === 0)) {
    return {
      query: rawQuery,
      totalArchiveLines: archive.length,
      totalBeats: beats.length,
      hits: [],
      formattedSummary: `No narrative matches for "${rawQuery}" (archive=${archive.length} lines, beats=${beats.length}).`,
    }
  }

  const entityPhrases = extractDynamicEntityPhrases(timeline.entityTable)
  const queryMap = tokenizeHybridNarrativeText(rawQuery, entityPhrases)
  const queryTokens: WeightedToken[] = [...queryMap.entries()].map(([term, weight]) => ({ term, weight }))

  if (queryTokens.length === 0) {
    return {
      query: rawQuery,
      totalArchiveLines: archive.length,
      totalBeats: beats.length,
      hits: [],
      formattedSummary: `Query "${rawQuery}" produced no searchable tokens.`,
    }
  }

  interface IndexedDoc {
    kind: 'line' | 'beat'
    line?: NarrativeArchiveLine
    beat?: EpisodicBeatRecord
    tokens: Map<string, number>
    docLen: number
  }

  const docs: IndexedDoc[] = []
  const docFreq = new Map<string, number>()

  for (const line of archive) {
    if (speakerFilter && !(line.speaker ?? '').toLowerCase().includes(speakerFilter))
      continue
    if (sceneFilter && !(line.sceneKey ?? '').toLowerCase().includes(sceneFilter))
      continue
    const fullText = line.speaker ? `${line.speaker} ${line.text}` : line.text
    const tokens = tokenizeHybridNarrativeText(fullText, entityPhrases)
    let docLen = 0
    for (const [term, w] of tokens.entries()) {
      docLen += w
      docFreq.set(term, (docFreq.get(term) ?? 0) + 1)
    }
    docs.push({ kind: 'line', line, tokens, docLen })
  }

  for (const beat of beats) {
    if (speakerFilter && !beat.summary.toLowerCase().includes(speakerFilter))
      continue
    if (sceneFilter && !(beat.sceneKey ?? '').toLowerCase().includes(sceneFilter))
      continue
    const tokens = tokenizeHybridNarrativeText(beat.summary, entityPhrases)
    let docLen = 0
    for (const [term, w] of tokens.entries()) {
      docLen += w
      docFreq.set(term, (docFreq.get(term) ?? 0) + 1)
    }
    docs.push({ kind: 'beat', beat, tokens, docLen })
  }

  if (docs.length === 0) {
    return {
      query: rawQuery,
      totalArchiveLines: archive.length,
      totalBeats: beats.length,
      hits: [],
      formattedSummary: `No narrative lines matched filters (speaker=${speakerFilter ?? 'any'}, sceneKey=${sceneFilter ?? 'any'}).`,
    }
  }

  const totalDocs = docs.length
  const avgDocLen = docs.reduce((sum, d) => sum + d.docLen, 0) / totalDocs

  const scoredLines: Array<{ line: NarrativeArchiveLine, score: number }> = []
  const scoredBeats: Array<{ beat: EpisodicBeatRecord, score: number }> = []

  for (const doc of docs) {
    const score = computeBm25Score({
      queryTokens,
      docTokens: doc.tokens,
      docLen: doc.docLen,
      avgDocLen,
      docFreq,
      totalDocs,
    })
    if (score <= 0)
      continue
    if (doc.kind === 'line' && doc.line)
      scoredLines.push({ line: doc.line, score })
    else if (doc.kind === 'beat' && doc.beat)
      scoredBeats.push({ beat: doc.beat, score: score * 1.05 })
  }

  scoredLines.sort((a, b) => b.score - a.score || b.line.index - a.line.index)
  scoredBeats.sort((a, b) => b.score - a.score || b.beat.stepIndex - a.beat.stepIndex)

  // Expand Top-K archive line hits into same-sceneKey ±radius windows and merge overlapping intervals (`G2-C`)
  interface RawWindow {
    startPos: number
    endPos: number
    sceneKey?: string
    maxScore: number
    focalIndices: Set<number>
  }

  const indexToArrayPos = new Map<number, number>()
  archive.forEach((item, pos) => indexToArrayPos.set(item.index, pos))

  const rawWindows: RawWindow[] = []
  for (const item of scoredLines.slice(0, limit * 2)) {
    const centerPos = indexToArrayPos.get(item.line.index)
    if (centerPos === undefined)
      continue
    const centerScene = item.line.sceneKey
    let startPos = centerPos
    let endPos = centerPos

    for (let offset = 1; offset <= radius; offset++) {
      const prevPos = centerPos - offset
      if (prevPos >= 0 && archive[prevPos]!.sceneKey === centerScene)
        startPos = prevPos
      else
        break
    }
    for (let offset = 1; offset <= radius; offset++) {
      const nextPos = centerPos + offset
      if (nextPos < archive.length && archive[nextPos]!.sceneKey === centerScene)
        endPos = nextPos
      else
        break
    }

    rawWindows.push({
      startPos,
      endPos,
      sceneKey: centerScene,
      maxScore: item.score,
      focalIndices: new Set([item.line.index]),
    })
  }

  // Merge overlapping or directly adjacent windows within the same `sceneKey`
  const mergedWindows: RawWindow[] = []
  const sortedByPos = [...rawWindows].sort((a, b) => a.startPos - b.startPos)
  for (const win of sortedByPos) {
    const prev = mergedWindows.at(-1)
    if (
      prev
      && prev.sceneKey === win.sceneKey
      && win.startPos <= prev.endPos + 1
    ) {
      prev.endPos = Math.max(prev.endPos, win.endPos)
      prev.maxScore = Math.max(prev.maxScore, win.maxScore)
      for (const idx of win.focalIndices)
        prev.focalIndices.add(idx)
    }
    else {
      mergedWindows.push({
        ...win,
        focalIndices: new Set(win.focalIndices),
      })
    }
  }

  const candidateHits: NarrativeSearchWindowHit[] = []

  for (const win of mergedWindows) {
    const windowLines = archive.slice(win.startPos, win.endPos + 1).map(l => ({
      index: l.index,
      stepIndex: l.stepIndex,
      ...(l.sceneKey ? { sceneKey: l.sceneKey } : {}),
      ...(l.speaker ? { speaker: l.speaker } : {}),
      text: l.text,
      isFocalMatch: win.focalIndices.has(l.index),
    }))
    const formattedBlock = windowLines.map(formatArchiveLineHeader).join('\n')
    candidateHits.push({
      kind: 'archive_window',
      score: Number(win.maxScore.toFixed(4)),
      ...(win.sceneKey ? { sceneKey: win.sceneKey } : {}),
      matchedLineIndices: [...win.focalIndices].sort((a, b) => a - b),
      lines: windowLines,
      formattedBlock,
    })
  }

  for (const beatHit of scoredBeats.slice(0, 2)) {
    const b = beatHit.beat
    const header = `★ [Beat ${b.beatId} | step ${b.stepIndex}${b.sceneKey ? ` | ${b.sceneKey}` : ''} | lines ${b.lineRange[0]}..${b.lineRange[1]}] ${b.summary}`
    candidateHits.push({
      kind: 'episodic_beat',
      score: Number(beatHit.score.toFixed(4)),
      ...(b.sceneKey ? { sceneKey: b.sceneKey } : {}),
      beatId: b.beatId,
      matchedLineIndices: [b.lineRange[0]],
      lines: [
        {
          index: b.lineRange[0],
          stepIndex: b.stepIndex,
          ...(b.sceneKey ? { sceneKey: b.sceneKey } : {}),
          text: b.summary,
          isFocalMatch: true,
        },
      ],
      formattedBlock: header,
    })
  }

  candidateHits.sort((a, b) => b.score - a.score)
  const finalHits = candidateHits.slice(0, limit)

  const formattedSummary = finalHits.length === 0
    ? `No narrative matches for "${rawQuery}" in active timeline (archive=${archive.length} lines).`
    : [
        `Narrative Search Hits for "${rawQuery}" (${finalHits.length} window(s) from active timeline):`,
        ...finalHits.map((h, i) => `--- Hit ${i + 1} (score=${h.score}) ---\n${h.formattedBlock}`),
      ].join('\n')

  return {
    query: rawQuery,
    totalArchiveLines: archive.length,
    totalBeats: beats.length,
    hits: finalHits,
    formattedSummary,
  }
}

/**
 * Read-only tool adapter `tool.memory-search-narrative` (`capability: 'memory.search_narrative'`).
 * Strictly reads from `getTimelineMemory()` (`G2-B`) and verifies 0 state mutation (`I3`).
 */
export function createNarrativeSearchToolAdapter(params: {
  getTimelineMemory: () => TimelineMemoryState
  getLatestSurfaceHash?: () => string | undefined
}): AgentToolAdapterRegistration {
  let lastSearchHash: string | undefined

  return {
    manifest: {
      componentId: 'tool.memory-search-narrative',
      kind: 'executor',
      capabilities: [agentToolInspectCapability('memory.search_narrative')],
      inputSchemaVersion: 'memory-search-narrative-request/v1',
      outputSchemaVersion: 'memory-search-narrative-result/v1',
      priority: 92,
      sideEffects: [],
      preconditions: [],
      interruptEvents: ['unexpected_state_mutation'],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.memory-search-narrative',
        capability,
        mutationMode: 'read_only',
        stateRevisionBefore: params.getLatestSurfaceHash?.(),
        input,
        expectedEffects: ['narrative_archive_searched'],
        forbiddenEffects: ['read_only_inspect_mutated_state'],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        lastSearchHash = params.getLatestSurfaceHash?.()
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.memory-search-narrative',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: ['memory.search_narrative'],
          evidenceRefs: prepared.evidenceRefs,
        }
      },
      verify: ({ prepared, dispatch, evidenceRefs }): AgentToolVerificationReceipt => {
        const afterHash = lastSearchHash ?? prepared.stateRevisionBefore
        const mutated = prepared.stateRevisionBefore !== undefined
          && afterHash !== undefined
          && prepared.stateRevisionBefore !== afterHash
        const raw: AgentToolVerificationReceipt = {
          transactionId: prepared.transactionId,
          toolId: 'tool.memory-search-narrative',
          status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
          observedAt: new Date().toISOString(),
          observedEffects: dispatch.status === 'dispatched' ? ['narrative_archive_searched'] : [],
          unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['narrative_archive_searched'],
          unexpectedEffects: [],
          stateRevisionAfter: afterHash,
          stateMutated: mutated,
          evidenceRefs,
        }
        return verifyToolTransactionWithMutationGuard({
          prepared,
          dispatch,
          verification: raw,
        })
      },
      inspect: async ({ requestId, capability, input, evidenceRefs }): Promise<AgentToolInspectResult<NarrativeSearchResult>> => {
        const payload = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>
        const query = typeof payload.query === 'string' ? payload.query : ''
        const speaker = typeof payload.speaker === 'string' ? payload.speaker : undefined
        const sceneKey = typeof payload.sceneKey === 'string' ? payload.sceneKey : undefined
        const limit = typeof payload.limit === 'number' && Number.isFinite(payload.limit) ? payload.limit : undefined
        const beforeHash = params.getLatestSurfaceHash?.()
        const res = searchTimelineNarrative(params.getTimelineMemory(), {
          query,
          speaker,
          sceneKey,
          limit,
        })
        const afterHash = params.getLatestSurfaceHash?.()
        return {
          requestId,
          toolId: 'tool.memory-search-narrative',
          capability,
          inspectedAt: new Date().toISOString(),
          data: res,
          stateRevisionBefore: beforeHash,
          stateRevisionAfter: afterHash,
          stateMutated: beforeHash !== undefined && afterHash !== undefined && beforeHash !== afterHash,
          evidenceRefs: [...evidenceRefs, `narrative_hits:${res.hits.length}`],
        }
      },
    },
  }
}
