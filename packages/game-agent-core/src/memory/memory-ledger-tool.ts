import type { KnowledgeProvenance } from '../campaign/campaign-contracts'
import type { AtomicMacroStep, AtomicUiElement } from '../contracts/surface'
import type {
  AgentPreparedToolCall,
  AgentToolAdapterRegistration,
  AgentToolDispatchReceipt,
  AgentToolInspectResult,
  AgentToolVerificationReceipt,
} from '../registry/tool-contract'

import {
  computeCanonicalFactSemanticDigest,
  computeCanonicalMacroSemanticDigest,
  computeCanonicalRuleSemanticDigest,
  mergeKnowledgeProvenance,
  provenanceHasExternalLineage,
} from '../campaign/campaign-contracts'
import {
  agentToolCapability,
  agentToolInspectCapability,
} from '../registry/tool-contract'

export type MemoryLifetime = 'turn' | 'scene' | 'episode' | 'persistent'

export interface GenericMemoryFact {
  key: string
  scope: string
  fact: string
  hidden?: boolean
  lifetime?: MemoryLifetime
  sceneKey?: string
  stepIndex: number
  updatedAt: string
  provenance?: KnowledgeProvenance
}

export interface GenericLearnedRule {
  ruleId: string
  title: string
  summary: string
  sourceRef: string
  lifetime?: MemoryLifetime
  verifiedCount?: number
  learnedAt: string
  provenance?: KnowledgeProvenance
}

export interface GenericLearnedMacro {
  macroId: string
  name: string
  description: string
  steps: AtomicMacroStep[]
  learnedAt: string
  usageCount: number
  verifiedCount: number
  provenance?: KnowledgeProvenance
}

export interface GenericRecordedAction {
  stepIndex: number
  category: string
  label: string
  targetKey?: string
  outcome: string
}

export interface GenericMemoryLedgerState {
  revision: number
  activeSceneKey?: string
  facts: Record<string, GenericMemoryFact>
  rules: Record<string, GenericLearnedRule>
  macros: Record<string, GenericLearnedMacro>
  recentActions: GenericRecordedAction[]
}

export interface MemoryWriteSanitizeContext {
  elements?: readonly Pick<AtomicUiElement, 'ref' | 'name' | 'description'>[]
  knownPlaces?: ReadonlyMap<string, string>
  currentSurfaceHashes?: ReadonlySet<string>
  semanticSceneLabel?: string
}

export type SanitizedMemoryTextResult
  = | { accepted: true, text: string, replacedTokens: string[] }
    | { accepted: false, reason: string, unmappedToken: string }

const VALID_LIFETIMES = new Set<MemoryLifetime>(['turn', 'scene', 'episode', 'persistent'])
const LOCAL_SESSION_ID_RE = /\b(?:place-\d{3,}|rev-[0-9a-f]{8}|domscope-rev-[0-9a-f]{8})\b/i
const EPHEMERAL_MEMORY_TOKEN_RE = /(?:^|(?<=[^a-z0-9]))(e\d+|place-\d{3,}|(?:domscope-)?rev-[0-9a-f]{8})(?=$|[^a-z0-9])/gi

function escapeRegExpLiteral(raw: string): string {
  return raw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function slugifyLabelForKey(label: string): string {
  const cleaned = label.replace(/[\s/\\:;|()[\]{}"'<>「」]+/g, '_').replace(/^_+|_+$/g, '')
  return cleaned.slice(0, 28) || 'control'
}

/**
 * Resolves and strips ephemeral observation references (`e\d+`,
 * `rev-[0-9a-f]{8}`, `domscope-rev-[0-9a-f]{8}`) from a memory string using
 * `context`, while preserving recognized session-stable `place-\d{3,}` IDs
 * inside `'turn' | 'scene' | 'episode'` memory so distinct places never collide.
 * For `'persistent'` writes, `place-\d{3,}` requires a non-empty semantic
 * landmark label or is rejected so transient place IDs never cross episodes.
 */
export function sanitizeMemoryTextWithContext(
  rawText: string,
  context: MemoryWriteSanitizeContext | undefined,
  options: { isKeyField?: boolean, targetLifetime?: MemoryLifetime } = {},
): SanitizedMemoryTextResult {
  if (!context)
    return { accepted: true, text: rawText, replacedTokens: [] }

  EPHEMERAL_MEMORY_TOKEN_RE.lastIndex = 0
  const matches = [...rawText.matchAll(EPHEMERAL_MEMORY_TOKEN_RE)]
  if (matches.length === 0)
    return { accepted: true, text: rawText, replacedTokens: [] }

  const targetLifetime = options.targetLifetime ?? 'episode'
  const elementByRef = new Map<string, string>()
  for (const el of context.elements ?? []) {
    const label = (el.name || el.description || '').trim()
    if (el.ref && label)
      elementByRef.set(el.ref.trim().toLowerCase(), label)
  }

  let out = rawText
  const replacedTokens: string[] = []
  const uniqueTokens = [...new Set(matches.map(m => m[1]!))]

  for (const token of uniqueTokens) {
    const lower = token.toLowerCase()
    let replacementLabel: string | undefined

    if (/^e\d+$/i.test(token)) {
      const elLabel = elementByRef.get(lower)
      if (!elLabel) {
        return {
          accepted: false,
          unmappedToken: token,
          reason: `Ephemeral element ref "${token}" does not match any named element in the current observation; record stable control names instead of transient e-refs.`,
        }
      }
      replacementLabel = elLabel
    }
    else if (lower.startsWith('place-')) {
      const hasKnownPlace = context.knownPlaces ? context.knownPlaces.has(lower) : false
      if (!hasKnownPlace) {
        return {
          accepted: false,
          unmappedToken: token,
          reason: `Session-local place ID "${token}" is not a recognized place anchor; record observed landmarks or valid current place IDs.`,
        }
      }
      if (targetLifetime !== 'persistent') {
        // Preserve recognized `place-xxx` verbatim within turn/scene/episode memory so
        // `place-001` and `place-005` never collide and stay aligned with advisoryPlace/topology.
        continue
      }
      const placeLabel = context.knownPlaces?.get(lower)?.trim()
      if (!placeLabel) {
        return {
          accepted: false,
          unmappedToken: token,
          reason: `Session-local place ID "${token}" has no cross-episode semantic landmark label and cannot be stored in persistent memory; use lifetime="episode" or record a semantic landmark.`,
        }
      }
      replacementLabel = placeLabel
    }
    else {
      if (!context.currentSurfaceHashes?.has(lower)) {
        return {
          accepted: false,
          unmappedToken: token,
          reason: `Session-local surface hash "${token}" is not active; do not persist transient surface hashes in memory.`,
        }
      }
      replacementLabel = context.semanticSceneLabel || 'active_scene'
    }

    replacedTokens.push(token)
    const tokEsc = escapeRegExpLiteral(token)
    const tokBoundaryRe = new RegExp(`(?:^|(?<=[^a-z0-9]))${tokEsc}(?=$|[^a-z0-9])`, 'gi')
    if (options.isKeyField) {
      const slug = slugifyLabelForKey(replacementLabel)
      out = out.replace(tokBoundaryRe, slug)
      continue
    }

    if (/^e\d+$/i.test(token)) {
      const lblEsc = escapeRegExpLiteral(replacementLabel)
      // Collapse patterns like `「开始陪练」(e18)`, `跳过无关(e29, 初始disabled)`, `e33 跳过无关`, `e36[盯着点]` cleanly
      out = out
        .replace(new RegExp(`(「${lblEsc}」|"${lblEsc}"|${lblEsc})\\s*\\(\\s*${tokEsc}\\s*\\)`, 'gi'), '$1')
        .replace(new RegExp(`(${lblEsc}[^()\\n]{0,12})\\(\\s*${tokEsc}\\s*,\\s*`, 'gi'), '$1(')
        .replace(new RegExp(`(?:^|(?<=[^a-z0-9]))${tokEsc}\\s*\\[\\s*${lblEsc}\\s*\\]`, 'gi'), `「${replacementLabel}」`)
        .replace(new RegExp(`(?:^|(?<=[^a-z0-9]))${tokEsc}\\s+(?:「${lblEsc}」|${lblEsc})`, 'gi'), `「${replacementLabel}」`)
        .replace(tokBoundaryRe, `「${replacementLabel}」`)
    }
    else {
      out = out.replace(tokBoundaryRe, replacementLabel)
    }
  }

  return {
    accepted: true,
    text: out,
    replacedTokens,
  }
}

export function sanitizeMemoryNoteForObservation(
  note: { key: string, fact: string, lifetime?: MemoryLifetime },
  context: MemoryWriteSanitizeContext | undefined,
): { accepted: true, key: string, fact: string, replacedTokens: string[] } | { accepted: false, reason: string } {
  const targetLifetime = note.lifetime ?? 'episode'
  const keyRes = sanitizeMemoryTextWithContext(note.key, context, { isKeyField: true, targetLifetime })
  if (!keyRes.accepted)
    return { accepted: false, reason: `memory.write key "${note.key}" rejected: ${keyRes.reason}` }
  const factRes = sanitizeMemoryTextWithContext(note.fact, context, { targetLifetime })
  if (!factRes.accepted)
    return { accepted: false, reason: `memory.write "${note.key}" rejected: ${factRes.reason}` }

  return {
    accepted: true,
    key: keyRes.text,
    fact: factRes.text,
    replacedTokens: [...new Set([...keyRes.replacedTokens, ...factRes.replacedTokens])],
  }
}

function normalizeMemoryLifetime(raw: unknown, fallback: MemoryLifetime = 'episode'): MemoryLifetime {
  return typeof raw === 'string' && VALID_LIFETIMES.has(raw as MemoryLifetime)
    ? raw as MemoryLifetime
    : fallback
}

export function createGenericMemoryLedger(): GenericMemoryLedgerState {
  return {
    revision: 0,
    facts: {},
    rules: {},
    macros: {},
    recentActions: [],
  }
}

export function upsertMemoryFact(
  state: GenericMemoryLedgerState,
  fact: Omit<GenericMemoryFact, 'updatedAt'> & {
    updatedAt?: string
    verificationReceiptId?: string
    writeSeq?: number
  },
): GenericMemoryLedgerState {
  const lifetime = fact.lifetime ?? 'episode'
  const prev = state.facts[fact.key]
  const contentSemanticDigest = computeCanonicalFactSemanticDigest(fact.scope, fact.fact)
  const prevDigest = prev ? computeCanonicalFactSemanticDigest(prev.scope, prev.fact) : undefined
  const semanticChanged = Boolean(prev && prevDigest !== contentSemanticDigest)
  const nextStep = Math.max(1, fact.stepIndex || 1)
  const defaultLocalReceipt = fact.provenance && !provenanceHasExternalLineage(fact.provenance) && !fact.provenance.verificationReceiptIds?.length
    ? (fact.verificationReceiptId?.trim() || `local:fact:${fact.key}:s${nextStep}:rev${state.revision + 1}`)
    : fact.verificationReceiptId?.trim()
  const provenance = mergeKnowledgeProvenance(fact.provenance, prev?.provenance, {
    semanticChanged,
    contentSemanticDigest,
    updatedAtStep: nextStep,
    ...(defaultLocalReceipt ? { verificationReceiptId: defaultLocalReceipt } : {}),
    ...(fact.writeSeq !== undefined ? { writeSeq: fact.writeSeq } : {}),
  })
  const { verificationReceiptId: _receipt, writeSeq: _wseq, ...cleanFact } = fact
  return {
    ...state,
    revision: state.revision + 1,
    facts: {
      ...state.facts,
      [fact.key]: {
        ...cleanFact,
        lifetime,
        sceneKey: fact.sceneKey ?? (lifetime === 'scene' ? state.activeSceneKey : undefined),
        updatedAt: fact.updatedAt ?? new Date().toISOString(),
        ...(provenance ? { provenance } : {}),
      },
    },
  }
}

export function upsertLearnedRule(
  state: GenericMemoryLedgerState,
  rule: Omit<GenericLearnedRule, 'learnedAt'> & {
    learnedAt?: string
    stepIndex?: number
    verificationReceiptId?: string
    writeSeq?: number
  },
): GenericMemoryLedgerState {
  const prev = state.rules[rule.ruleId]
  const contentSemanticDigest = computeCanonicalRuleSemanticDigest(rule.title, rule.summary)
  const prevDigest = prev ? computeCanonicalRuleSemanticDigest(prev.title, prev.summary) : undefined
  const semanticChanged = Boolean(prev && prevDigest !== contentSemanticDigest)
  const nextStep = Math.max(1, rule.stepIndex ?? 1)
  const incomingIsUnverifiedExternal = Boolean(
    rule.provenance
    && provenanceHasExternalLineage(rule.provenance)
    && rule.provenance.origin !== 'verified_external_learning',
  )
  const defaultReceipt = rule.provenance && !incomingIsUnverifiedExternal
    ? (
        rule.verificationReceiptId?.trim()
        || (rule.provenance.verificationReceiptIds?.length
          ? undefined
          : (rule.provenance.verificationProofIds.length > 0
              ? `proof:${rule.provenance.verificationProofIds[0]!.trim()}`
              : `local:rule:${rule.ruleId}:s${nextStep}:rev${state.revision + 1}`))
      )
    : undefined
  const provenance = mergeKnowledgeProvenance(rule.provenance, prev?.provenance, {
    semanticChanged,
    contentSemanticDigest,
    updatedAtStep: nextStep,
    ...(defaultReceipt ? { verificationReceiptId: defaultReceipt } : {}),
    ...(rule.writeSeq !== undefined ? { writeSeq: rule.writeSeq } : {}),
  })
  const hasUnverifiedExternal = provenanceHasExternalLineage(provenance) && provenance?.origin !== 'verified_external_learning'
  const receiptCount = provenance?.verificationReceiptIds?.length ?? 0
  const nextVerifiedCount = hasUnverifiedExternal
    ? 0
    : receiptCount > 0
      ? receiptCount
      : (semanticChanged
          ? 1
          : (rule.verifiedCount ?? ((prev?.verifiedCount ?? 0) + 1)))
  const { verificationReceiptId: _receipt, writeSeq: _wseq, stepIndex: _stepIdx, ...cleanRule } = rule
  return {
    ...state,
    revision: state.revision + 1,
    rules: {
      ...state.rules,
      [rule.ruleId]: {
        ...cleanRule,
        lifetime: rule.lifetime ?? prev?.lifetime ?? 'persistent',
        verifiedCount: nextVerifiedCount,
        learnedAt: rule.learnedAt ?? (semanticChanged ? new Date().toISOString() : (prev?.learnedAt ?? new Date().toISOString())),
        ...(provenance ? { provenance } : {}),
      },
    },
  }
}

export function upsertLearnedMacro(
  state: GenericMemoryLedgerState,
  macro: Omit<GenericLearnedMacro, 'learnedAt' | 'usageCount' | 'verifiedCount'> & {
    learnedAt?: string
    usageCount?: number
    verifiedCount?: number
    stepIndex?: number
    verificationReceiptId?: string
    usageReceiptId?: string
    writeSeq?: number
  },
): GenericMemoryLedgerState {
  const prev = state.macros[macro.macroId]
  const contentSemanticDigest = computeCanonicalMacroSemanticDigest(macro.name, macro.description, macro.steps)
  const prevDigest = prev ? computeCanonicalMacroSemanticDigest(prev.name, prev.description, prev.steps) : undefined
  const semanticChanged = Boolean(prev && prevDigest !== contentSemanticDigest)
  const provenance = mergeKnowledgeProvenance(macro.provenance, prev?.provenance, {
    semanticChanged,
    contentSemanticDigest,
    updatedAtStep: Math.max(1, macro.stepIndex ?? 1),
    ...(macro.verificationReceiptId?.trim() ? { verificationReceiptId: macro.verificationReceiptId.trim() } : {}),
    ...(macro.usageReceiptId?.trim() ? { usageReceiptId: macro.usageReceiptId.trim() } : {}),
    ...(macro.writeSeq !== undefined ? { writeSeq: macro.writeSeq } : {}),
  })
  const receiptUsageCount = provenance?.usageReceiptIds?.length ?? 0
  const receiptVerifiedCount = provenance?.verificationReceiptIds?.length ?? 0
  return {
    ...state,
    revision: state.revision + 1,
    macros: {
      ...state.macros,
      [macro.macroId]: {
        macroId: macro.macroId,
        name: macro.name,
        description: macro.description,
        steps: [...macro.steps],
        learnedAt: macro.learnedAt ?? (semanticChanged ? new Date().toISOString() : (prev?.learnedAt ?? new Date().toISOString())),
        usageCount: semanticChanged
          ? receiptUsageCount
          : (receiptUsageCount > 0 ? receiptUsageCount : (macro.usageCount ?? (prev?.usageCount ?? 0))),
        verifiedCount: semanticChanged
          ? receiptVerifiedCount
          : (receiptVerifiedCount > 0 ? receiptVerifiedCount : (macro.verifiedCount ?? (prev?.verifiedCount ?? 0))),
        ...(provenance ? { provenance } : {}),
      },
    },
  }
}

export function recordMacroOutcome(
  state: GenericMemoryLedgerState,
  macroId: string,
  succeeded: boolean,
  options?: {
    stepIndex?: number
    receiptId?: string
  },
): GenericMemoryLedgerState {
  const existing = state.macros[macroId]
  if (!existing)
    return state
  const receiptId = options?.receiptId?.trim() || `macro-use:${macroId}:s${Math.max(0, options?.stepIndex ?? 0)}:rev${state.revision + 1}`
  const prevUsageReceipts = existing.provenance?.usageReceiptIds ?? []
  const prevVerifReceipts = existing.provenance?.verificationReceiptIds ?? []
  const alreadyRecordedUsage = prevUsageReceipts.includes(receiptId)
  const alreadyRecordedVerif = prevVerifReceipts.includes(receiptId)
  const nextUsageReceipts = alreadyRecordedUsage
    ? [...prevUsageReceipts]
    : [...prevUsageReceipts, receiptId].slice(0, 256)
  const nextVerifReceipts = succeeded
    ? (alreadyRecordedVerif ? [...prevVerifReceipts] : [...prevVerifReceipts, receiptId].slice(0, 256))
    : [...prevVerifReceipts]
  const nextProvenance = existing.provenance
    ? {
        ...existing.provenance,
        usageReceiptIds: nextUsageReceipts,
        ...(nextVerifReceipts.length > 0 ? { verificationReceiptIds: nextVerifReceipts } : {}),
      }
    : undefined
  return {
    ...state,
    revision: state.revision + 1,
    macros: {
      ...state.macros,
      [macroId]: {
        ...existing,
        usageCount: alreadyRecordedUsage
          ? existing.usageCount
          : (nextProvenance && prevUsageReceipts.length > 0 ? nextUsageReceipts.length : existing.usageCount + 1),
        verifiedCount: succeeded
          ? (alreadyRecordedVerif
              ? existing.verifiedCount
              : (nextProvenance && prevVerifReceipts.length > 0 ? nextVerifReceipts.length : existing.verifiedCount + 1))
          : existing.verifiedCount,
        ...(nextProvenance ? { provenance: nextProvenance } : {}),
      },
    },
  }
}

export function recordMemoryAction(
  state: GenericMemoryLedgerState,
  entry: GenericRecordedAction,
  maxRecent = 12,
): GenericMemoryLedgerState {
  return {
    ...state,
    revision: state.revision + 1,
    recentActions: [...state.recentActions, entry].slice(-maxRecent),
  }
}

/**
 * Folds/evicts transient `'turn'` facts (from earlier steps) and `'scene'`-scoped
 * facts belonging to a previous scene when the agent transitions to `nextSceneKey`.
 */
export function foldSceneFactsOnTransition(
  state: GenericMemoryLedgerState,
  nextSceneKey: string | undefined,
  currentStepIndex?: number,
): GenericMemoryLedgerState {
  let mutated = false
  const nextFacts: Record<string, GenericMemoryFact> = {}

  for (const [key, fact] of Object.entries(state.facts)) {
    const lifetime = fact.lifetime ?? 'episode'
    if (lifetime === 'turn' && currentStepIndex !== undefined && fact.stepIndex < currentStepIndex) {
      mutated = true
      continue
    }
    if (
      lifetime === 'scene'
      && nextSceneKey
      && fact.sceneKey
      && fact.sceneKey !== nextSceneKey
    ) {
      mutated = true
      continue
    }
    nextFacts[key] = fact
  }

  const sceneChanged = nextSceneKey !== undefined && nextSceneKey !== state.activeSceneKey
  if (!mutated && !sceneChanged)
    return state

  return {
    ...state,
    revision: state.revision + 1,
    activeSceneKey: nextSceneKey ?? state.activeSceneKey,
    facts: nextFacts,
  }
}

/**
 * Extracts `'persistent'` facts, durable rules, and verified macros for explicit
 * cross-episode carry-over. Episode-scoped diagnostic rules are only promoted to
 * persistent state if they contain zero session-local IDs (`place-xxx` / `rev-xxxx`)
 * and have been verified at least twice (`verifiedCount >= 2`).
 */
export function extractPersistentMemoryState(
  state: GenericMemoryLedgerState,
): GenericMemoryLedgerState {
  const persistentFacts: Record<string, GenericMemoryFact> = {}
  for (const [key, fact] of Object.entries(state.facts)) {
    if (fact.lifetime !== 'persistent')
      continue
    if (LOCAL_SESSION_ID_RE.test(`${key} ${fact.fact}`) || /\be\d+\b/i.test(`${key} ${fact.fact}`))
      continue
    persistentFacts[key] = structuredClone(fact)
  }

  const persistentRules: Record<string, GenericLearnedRule> = {}
  for (const [ruleId, rule] of Object.entries(state.rules)) {
    const hasSessionId = LOCAL_SESSION_ID_RE.test(`${rule.ruleId} ${rule.title} ${rule.summary}`)
    if (hasSessionId)
      continue
    const lifetime = rule.lifetime ?? 'persistent'
    if (lifetime === 'persistent') {
      persistentRules[ruleId] = structuredClone(rule)
    }
    else if (lifetime === 'episode' && (rule.verifiedCount ?? 1) >= 2) {
      persistentRules[ruleId] = {
        ...structuredClone(rule),
        lifetime: 'persistent',
      }
    }
  }

  const verifiedMacros: Record<string, GenericLearnedMacro> = {}
  for (const [macroId, macro] of Object.entries(state.macros)) {
    if (macro.verifiedCount > 0)
      verifiedMacros[macroId] = structuredClone(macro)
  }

  return {
    revision: 0,
    facts: persistentFacts,
    rules: persistentRules,
    macros: verifiedMacros,
    recentActions: [],
  }
}

/**
 * Extracts lightweight search keywords from goal text, visible UI text blocks,
 * active elements, and visual place labels for relevance-ranked working memory recall.
 */
export function buildActiveMemoryKeywords(params: {
  goal?: string
  elementNames?: readonly string[]
  visibleTexts?: readonly string[]
  placeId?: string
}): string[] {
  const tokens = new Set<string>()
  const pushText = (raw: string | undefined, maxParts = 8) => {
    if (!raw)
      return
    const cleaned = raw.trim()
    if (!cleaned)
      return
    if (cleaned.length <= 32)
      tokens.add(cleaned.toLowerCase())
    const split = cleaned
      .split(/[\s,.;:|/()[\]{}"'<>!?+-]+/)
      .map(part => part.trim().toLowerCase())
      .filter(part => part.length >= 2 && part.length <= 28)
    for (const item of split.slice(0, maxParts))
      tokens.add(item)
  }

  if (params.placeId)
    tokens.add(params.placeId.toLowerCase())
  for (const name of (params.elementNames ?? []).slice(0, 12))
    pushText(name, 4)
  for (const text of (params.visibleTexts ?? []).slice(0, 6))
    pushText(text, 6)
  pushText(params.goal, 10)

  return [...tokens].slice(0, 28)
}

export function queryMemoryDigest(
  state: GenericMemoryLedgerState,
  options: {
    activeKeywords?: readonly string[]
    scope?: string
    maxChars?: number
    preserveInsertionOrderWhenNoKeywords?: boolean
  } = {},
): string {
  const lines: string[] = []
  const rules = Object.values(state.rules)
  if (rules.length > 0) {
    lines.push('Learned Rules:')
    for (const rule of rules.slice(-6))
      lines.push(`- [${rule.ruleId}] ${rule.title}: ${rule.summary}`)
  }

  const macros = Object.values(state.macros)
  if (macros.length > 0) {
    lines.push('Learned Workflow Macros (invoke via {"mode":"run_macro","macroId":"..."}):')
    for (const macro of macros.slice(-8)) {
      const stepDesc = macro.steps.map(s => `${s.op}${s.nameIncludes ? `(${s.nameIncludes})` : (s.key ? `(${s.key})` : '')}`).join(' -> ')
      lines.push(`- [${macro.macroId}] ${macro.name}: ${macro.description} | steps: ${stepDesc} (ok=${macro.verifiedCount}/${macro.usageCount})`)
    }
  }

  let facts = Object.values(state.facts)
  if (options.scope)
    facts = facts.filter(item => item.scope === options.scope)

  const keywords = (options.activeKeywords ?? []).map(k => k.toLowerCase().trim()).filter(Boolean)
  if (keywords.length > 0 || !options.preserveInsertionOrderWhenNoKeywords) {
    // NOTICE: By default (and in v2-structured), rank by `(keywordHits desc, stepIndex desc)`
    // even when `activeKeywords` is empty so cold pixel queries never freeze on the oldest 12 facts.
    // `preserveInsertionOrderWhenNoKeywords` is enabled only by `v1-sft-compat` prompt parity mode.
    const scored = facts.map((item) => {
      const text = `${item.key} ${item.scope} ${item.sceneKey ?? ''} ${item.fact}`.toLowerCase()
      const hits = keywords.length > 0
        ? keywords.reduce((acc, kw) => acc + (text.includes(kw) ? 1 : 0), 0)
        : 0
      return { item, hits }
    })
    scored.sort((a, b) => b.hits - a.hits || b.item.stepIndex - a.item.stepIndex)
    facts = scored.map(entry => entry.item)
  }

  if (facts.length > 0) {
    lines.push('Tracked Memory Facts:')
    for (const fact of facts.slice(0, 12)) {
      const hiddenTag = fact.hidden ? '[hidden/private] ' : ''
      lines.push(`- (${fact.scope}) ${fact.key}: ${hiddenTag}${fact.fact}`)
    }
  }

  if (state.recentActions.length > 0) {
    lines.push('Recent Trajectory:')
    for (const action of state.recentActions.slice(-5)) {
      const targetPart = action.targetKey ? ` @${action.targetKey}` : ''
      lines.push(`- step ${action.stepIndex} [${action.category}] ${action.label}${targetPart} -> ${action.outcome}`)
    }
  }

  if (lines.length === 0)
    return 'Memory ledger is currently empty.'

  const digest = lines.join('\n')
  const maxChars = options.maxChars ?? 2600
  return digest.length > maxChars ? `${digest.slice(0, maxChars - 3)}...` : digest
}

export function createGenericMemoryToolAdapters(params: {
  getState: () => GenericMemoryLedgerState
  getReadableState?: () => GenericMemoryLedgerState
  setState: (next: GenericMemoryLedgerState) => void
  getSanitizeContext?: () => MemoryWriteSanitizeContext | undefined
  getCurrentStepIndex?: () => number
  customFactWriteHandler?: (factInput: {
    key: string
    scope: string
    fact: string
    hidden: boolean
    lifetime: MemoryLifetime
    sceneKey?: string
    stepIndex: number
    provenance?: KnowledgeProvenance
  }) => {
    accepted: boolean
    nextState: GenericMemoryLedgerState
    effectiveKey?: string
    blockedReason?: string
  }
  customRuleWriteHandler?: (ruleInput: {
    ruleId: string
    title: string
    summary: string
    sourceRef: string
    lifetime: MemoryLifetime
    stepIndex: number
    provenance?: KnowledgeProvenance
  }) => {
    accepted: boolean
    nextState: GenericMemoryLedgerState
    blockedReason?: string
  }
  onEntityNote?: (note: { key: string, scope: string, fact: string, sceneKey?: string }, stepIndex: number) => void
  onRegisterSkill?: (
    rawPayload: Record<string, unknown>,
    macro: GenericLearnedMacro,
    rawWriteProvenance?: KnowledgeProvenance,
    stepIndex?: number,
  ) => void
  /**
   * Kernel-trusted provenance resolver (`M13-1-R3/R6 P0-03`): stamps every tool-written fact, rule,
   * and macro with kernel lineage (incorporating `sourceRef`, `existingProvenance`, `semanticChanged`,
   * and active external hypotheses, and never trusting raw tool input `provenance` fields).
   */
  resolveKernelWriteProvenance?: (info: {
    kind: 'fact' | 'rule' | 'macro'
    key?: string
    stepIndex: number
    sourceRef?: string
    existingProvenance?: KnowledgeProvenance
    semanticChanged?: boolean
    contentSemanticDigest?: string
  }) => KnowledgeProvenance
}): AgentToolAdapterRegistration[] {
  const queryAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.generic-memory-query',
      kind: 'executor',
      capabilities: [agentToolInspectCapability('memory.query')],
      inputSchemaVersion: 'generic-memory-query/v1',
      outputSchemaVersion: 'generic-memory-digest/v1',
      priority: 100,
      sideEffects: [],
      preconditions: [],
      interruptEvents: [],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.generic-memory-query',
        capability,
        mutationMode: 'read_only',
        stateRevisionBefore: params.getState().revision,
        input,
        expectedEffects: ['memory_digest_returned'],
        forbiddenEffects: ['memory_mutated'],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => ({
        transactionId: prepared.transactionId,
        toolId: 'tool.generic-memory-query',
        status: 'dispatched',
        dispatchedAt: new Date().toISOString(),
        deliveredActions: ['memory.query'],
        evidenceRefs: prepared.evidenceRefs,
      }),
      verify: ({ prepared, dispatch, evidenceRefs }): AgentToolVerificationReceipt => ({
        transactionId: prepared.transactionId,
        toolId: 'tool.generic-memory-query',
        status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
        observedAt: new Date().toISOString(),
        observedEffects: ['memory_digest_returned'],
        unmetExpectedEffects: [],
        unexpectedEffects: [],
        stateRevisionAfter: params.getState().revision,
        stateMutated: prepared.stateRevisionBefore !== params.getState().revision,
        evidenceRefs,
      }),
      inspect: async ({ requestId, capability, input, evidenceRefs }): Promise<AgentToolInspectResult<string>> => {
        const before = params.getState()
        const readable = params.getReadableState ? params.getReadableState() : before
        const queryInput = (input && typeof input === 'object' ? input : {}) as {
          activeKeywords?: string[]
          scope?: string
          maxChars?: number
        }
        const digest = queryMemoryDigest(readable, queryInput)
        const after = params.getState()
        return {
          requestId,
          toolId: 'tool.generic-memory-query',
          capability,
          inspectedAt: new Date().toISOString(),
          data: digest,
          stateRevisionBefore: before.revision,
          stateRevisionAfter: after.revision,
          stateMutated: before.revision !== after.revision,
          evidenceRefs,
        }
      },
    },
  }

  const writeFactAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.generic-memory-write',
      kind: 'executor',
      capabilities: [agentToolCapability('memory.write')],
      inputSchemaVersion: 'generic-memory-write/v1',
      outputSchemaVersion: 'generic-memory-receipt/v1',
      priority: 100,
      sideEffects: ['memory_ledger.write'],
      preconditions: [],
      interruptEvents: [],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.generic-memory-write',
        capability,
        mutationMode: 'commit',
        stateRevisionBefore: params.getState().revision,
        input,
        expectedEffects: ['memory_fact_recorded'],
        forbiddenEffects: [],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const payload = (prepared.input && typeof prepared.input === 'object'
          ? prepared.input
          : {}) as Partial<GenericMemoryFact>
        if (!payload.key || !payload.fact) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.generic-memory-write',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: 'memory.write requires key and fact.',
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const targetLifetime = normalizeMemoryLifetime(payload.lifetime, 'episode')
        const sanitized = sanitizeMemoryNoteForObservation(
          { key: String(payload.key), fact: String(payload.fact), lifetime: targetLifetime },
          params.getSanitizeContext?.(),
        )
        if (!sanitized.accepted) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.generic-memory-write',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: sanitized.reason,
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const resolvedScope = String(payload.scope ?? 'general')
        const resolvedSceneKey = typeof payload.sceneKey === 'string' && payload.sceneKey.trim()
          ? payload.sceneKey.trim()
          : undefined
        const resolvedStepIndex = params.getCurrentStepIndex
          ? params.getCurrentStepIndex()
          : Number(payload.stepIndex ?? 0)
        const currentLedger = params.getState()
        const prevFact = currentLedger.facts[sanitized.key]
        const factSemanticChanged = Boolean(
          prevFact && (prevFact.fact.trim() !== sanitized.fact.trim() || prevFact.scope.trim() !== resolvedScope.trim()),
        )
        const existingFactProv = prevFact?.provenance
        const kernelProvenance: KnowledgeProvenance | undefined = params.resolveKernelWriteProvenance
          ? params.resolveKernelWriteProvenance({
              kind: 'fact',
              key: sanitized.key,
              stepIndex: resolvedStepIndex,
              existingProvenance: existingFactProv,
              semanticChanged: factSemanticChanged,
            })
          : undefined
        let effectiveKey = sanitized.key
        let next: GenericMemoryLedgerState
        if (params.customFactWriteHandler) {
          const gated = params.customFactWriteHandler({
            key: sanitized.key,
            scope: resolvedScope,
            fact: sanitized.fact,
            hidden: Boolean(payload.hidden),
            lifetime: targetLifetime,
            sceneKey: resolvedSceneKey,
            stepIndex: resolvedStepIndex,
            provenance: kernelProvenance,
          })
          if (!gated.accepted) {
            return {
              transactionId: prepared.transactionId,
              toolId: 'tool.generic-memory-write',
              status: 'failed',
              dispatchedAt: new Date().toISOString(),
              deliveredActions: [],
              message: gated.blockedReason ?? 'memory.write blocked by belief quarantine.',
              evidenceRefs: prepared.evidenceRefs,
            }
          }
          next = gated.nextState
          effectiveKey = gated.effectiveKey ?? sanitized.key
        }
        else {
          next = upsertMemoryFact(currentLedger, {
            key: sanitized.key,
            scope: resolvedScope,
            fact: sanitized.fact,
            hidden: Boolean(payload.hidden),
            lifetime: targetLifetime,
            sceneKey: resolvedSceneKey,
            stepIndex: resolvedStepIndex,
            provenance: kernelProvenance,
          })
        }
        params.setState(next)
        params.onEntityNote?.({
          key: effectiveKey,
          scope: resolvedScope,
          fact: sanitized.fact,
          sceneKey: resolvedSceneKey,
        }, resolvedStepIndex)
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.generic-memory-write',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: [`memory.write:${effectiveKey}`],
          evidenceRefs: prepared.evidenceRefs,
        }
      },
      verify: ({ prepared, dispatch, evidenceRefs }): AgentToolVerificationReceipt => ({
        transactionId: prepared.transactionId,
        toolId: 'tool.generic-memory-write',
        status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
        observedAt: new Date().toISOString(),
        observedEffects: dispatch.status === 'dispatched' ? ['memory_fact_recorded'] : [],
        unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['memory_fact_recorded'],
        unexpectedEffects: [],
        stateRevisionAfter: params.getState().revision,
        stateMutated: prepared.stateRevisionBefore !== params.getState().revision,
        evidenceRefs,
      }),
    },
  }

  const recordRuleAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.generic-memory-rule',
      kind: 'executor',
      capabilities: [agentToolCapability('memory.record_rule')],
      inputSchemaVersion: 'generic-memory-rule/v1',
      outputSchemaVersion: 'generic-memory-receipt/v1',
      priority: 100,
      sideEffects: ['memory_ledger.write'],
      preconditions: [],
      interruptEvents: [],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.generic-memory-rule',
        capability,
        mutationMode: 'commit',
        stateRevisionBefore: params.getState().revision,
        input,
        expectedEffects: ['learned_rule_recorded'],
        forbiddenEffects: [],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const payload = (prepared.input && typeof prepared.input === 'object'
          ? prepared.input
          : {}) as Partial<GenericLearnedRule>
        if (!payload.ruleId || !payload.summary) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.generic-memory-rule',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: 'memory.record_rule requires ruleId and summary.',
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const targetLifetime = normalizeMemoryLifetime(payload.lifetime, 'persistent')
        const ctx = params.getSanitizeContext?.()
        const idRes = sanitizeMemoryTextWithContext(String(payload.ruleId), ctx, { isKeyField: true, targetLifetime })
        if (!idRes.accepted) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.generic-memory-rule',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: `memory.record_rule ruleId rejected: ${idRes.reason}`,
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const titleRes = sanitizeMemoryTextWithContext(String(payload.title ?? payload.ruleId), ctx, { targetLifetime })
        if (!titleRes.accepted) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.generic-memory-rule',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: `memory.record_rule title rejected: ${titleRes.reason}`,
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const summaryRes = sanitizeMemoryTextWithContext(String(payload.summary), ctx, { targetLifetime })
        if (!summaryRes.accepted) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.generic-memory-rule',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: `memory.record_rule summary rejected: ${summaryRes.reason}`,
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const resolvedStepIndex = params.getCurrentStepIndex ? params.getCurrentStepIndex() : 0
        const resolvedSourceRef = payload.sourceRef !== undefined && String(payload.sourceRef).trim().length > 0
          ? String(payload.sourceRef).trim()
          : `tool:memory.record_rule:step-${resolvedStepIndex}`
        const currentLedgerForRule = params.getState()
        const prevRule = currentLedgerForRule.rules[idRes.text]
        const ruleSemanticChanged = Boolean(
          prevRule && (prevRule.summary.trim() !== summaryRes.text.trim() || prevRule.title.trim() !== titleRes.text.trim()),
        )
        const existingRuleProv = prevRule?.provenance
        const kernelRuleProvenance: KnowledgeProvenance | undefined = params.resolveKernelWriteProvenance
          ? params.resolveKernelWriteProvenance({
              kind: 'rule',
              key: idRes.text,
              stepIndex: resolvedStepIndex,
              sourceRef: resolvedSourceRef,
              existingProvenance: existingRuleProv,
              semanticChanged: ruleSemanticChanged,
            })
          : undefined
        let next: GenericMemoryLedgerState
        if (params.customRuleWriteHandler) {
          const gatedRule = params.customRuleWriteHandler({
            ruleId: idRes.text,
            title: titleRes.text,
            summary: summaryRes.text,
            sourceRef: resolvedSourceRef,
            lifetime: targetLifetime,
            stepIndex: resolvedStepIndex,
            provenance: kernelRuleProvenance,
          })
          if (!gatedRule.accepted) {
            return {
              transactionId: prepared.transactionId,
              toolId: 'tool.generic-memory-rule',
              status: 'failed',
              dispatchedAt: new Date().toISOString(),
              deliveredActions: [],
              message: gatedRule.blockedReason ?? 'memory.record_rule blocked by belief quarantine.',
              evidenceRefs: prepared.evidenceRefs,
            }
          }
          next = gatedRule.nextState
        }
        else {
          next = upsertLearnedRule(currentLedgerForRule, {
            ruleId: idRes.text,
            title: titleRes.text,
            summary: summaryRes.text,
            sourceRef: resolvedSourceRef,
            lifetime: targetLifetime,
            stepIndex: resolvedStepIndex,
            provenance: kernelRuleProvenance,
          })
        }
        params.setState(next)
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.generic-memory-rule',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: [`memory.record_rule:${idRes.text}`],
          evidenceRefs: prepared.evidenceRefs,
        }
      },
      verify: ({ prepared, dispatch, evidenceRefs }): AgentToolVerificationReceipt => ({
        transactionId: prepared.transactionId,
        toolId: 'tool.generic-memory-rule',
        status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
        observedAt: new Date().toISOString(),
        observedEffects: dispatch.status === 'dispatched' ? ['learned_rule_recorded'] : [],
        unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['learned_rule_recorded'],
        unexpectedEffects: [],
        stateRevisionAfter: params.getState().revision,
        stateMutated: prepared.stateRevisionBefore !== params.getState().revision,
        evidenceRefs,
      }),
    },
  }

  const registerMacroAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.generic-memory-register-macro',
      kind: 'executor',
      capabilities: [agentToolCapability('memory.register_macro')],
      inputSchemaVersion: 'generic-memory-macro/v1',
      outputSchemaVersion: 'generic-memory-receipt/v1',
      priority: 100,
      sideEffects: ['memory_ledger.write'],
      preconditions: [],
      interruptEvents: [],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.generic-memory-register-macro',
        capability,
        mutationMode: 'commit',
        stateRevisionBefore: params.getState().revision,
        input,
        expectedEffects: ['learned_macro_registered'],
        forbiddenEffects: [],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const payload = (prepared.input && typeof prepared.input === 'object'
          ? prepared.input
          : {}) as Partial<GenericLearnedMacro>
        const macroId = String(payload.macroId ?? '').trim()
        const rawSteps = Array.isArray(payload.steps) ? payload.steps : []
        if (!macroId || rawSteps.length === 0) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.generic-memory-register-macro',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: 'memory.register_macro requires non-empty macroId and steps[].',
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const steps: AtomicMacroStep[] = rawSteps
          .filter((item): item is AtomicMacroStep => Boolean(item && typeof item === 'object' && typeof (item as AtomicMacroStep).op === 'string'))
          .map(item => ({
            op: item.op,
            nameIncludes: item.nameIncludes ? String(item.nameIncludes) : undefined,
            role: item.role ? String(item.role) : undefined,
            value: item.value !== undefined ? String(item.value) : undefined,
            text: item.text !== undefined ? String(item.text) : undefined,
            key: item.key !== undefined ? String(item.key) : undefined,
            repeat: typeof item.repeat === 'number' ? item.repeat : undefined,
            holdMs: typeof item.holdMs === 'number' ? item.holdMs : undefined,
            x: typeof item.x === 'number' ? item.x : undefined,
            y: typeof item.y === 'number' ? item.y : undefined,
            deltaX: typeof item.deltaX === 'number' ? item.deltaX : undefined,
            deltaY: typeof item.deltaY === 'number' ? item.deltaY : undefined,
            ms: typeof item.ms === 'number' ? item.ms : undefined,
            optional: item.optional === true ? true : undefined,
            stopOnNoVisualChange: item.stopOnNoVisualChange === true ? true : undefined,
            stopOnLargeVisualJump: item.stopOnLargeVisualJump === true ? true : undefined,
          }))
        if (steps.length === 0) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.generic-memory-register-macro',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: 'memory.register_macro found no valid steps.',
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const resolvedMacroStep = params.getCurrentStepIndex ? params.getCurrentStepIndex() : 0
        const currentLedgerForMacro = params.getState()
        const prevMacro = currentLedgerForMacro.macros[macroId]
        const resolvedMacroName = String(payload.name ?? macroId)
        const resolvedMacroDesc = String(payload.description ?? 'Learned UI workflow macro')
        const macroSemanticChanged = Boolean(
          prevMacro
          && (
            JSON.stringify(prevMacro.steps) !== JSON.stringify(steps)
            || prevMacro.name.trim() !== resolvedMacroName.trim()
            || prevMacro.description.trim() !== resolvedMacroDesc.trim()
          ),
        )
        const existingMacroProv = prevMacro?.provenance
        const kernelMacroProvenance: KnowledgeProvenance | undefined = params.resolveKernelWriteProvenance
          ? params.resolveKernelWriteProvenance({
              kind: 'macro',
              key: macroId,
              stepIndex: resolvedMacroStep,
              existingProvenance: existingMacroProv,
              semanticChanged: macroSemanticChanged,
            })
          : undefined
        const next = upsertLearnedMacro(currentLedgerForMacro, {
          macroId,
          name: resolvedMacroName,
          description: resolvedMacroDesc,
          steps,
          stepIndex: resolvedMacroStep,
          provenance: kernelMacroProvenance,
        })
        params.setState(next)
        const savedMacro = next.macros[macroId]
        if (savedMacro) {
          params.onRegisterSkill?.(
            (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as Record<string, unknown>,
            savedMacro,
            kernelMacroProvenance,
            resolvedMacroStep,
          )
        }
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.generic-memory-register-macro',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: [`memory.register_macro:${macroId}(${steps.length} steps)`],
          evidenceRefs: prepared.evidenceRefs,
        }
      },
      verify: ({ prepared, dispatch, evidenceRefs }): AgentToolVerificationReceipt => ({
        transactionId: prepared.transactionId,
        toolId: 'tool.generic-memory-register-macro',
        status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
        observedAt: new Date().toISOString(),
        observedEffects: dispatch.status === 'dispatched' ? ['learned_macro_registered'] : [],
        unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['learned_macro_registered'],
        unexpectedEffects: [],
        stateRevisionAfter: params.getState().revision,
        stateMutated: prepared.stateRevisionBefore !== params.getState().revision,
        evidenceRefs,
      }),
    },
  }

  return [queryAdapter, writeFactAdapter, recordRuleAdapter, registerMacroAdapter]
}
