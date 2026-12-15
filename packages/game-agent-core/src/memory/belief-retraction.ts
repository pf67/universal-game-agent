import type { KnowledgeProvenance } from '../campaign/campaign-contracts'
import type {
  BeliefPolarity,
  MetaReflectionVerdict,
  QuarantinedMemory,
  ReflectionPolicy,
  StrategyBeliefIndexEntry,
  StrategyWriteAttemptRecord,
} from '../diagnostics/reflection/reflection-contracts'
import type {
  GenericLearnedRule,
  GenericMemoryFact,
  GenericMemoryLedgerState,
  MemoryLifetime,
} from './memory-ledger-tool'

import { deriveChildKnowledgeProvenance, mergeKnowledgeProvenance } from '../campaign/campaign-contracts'
import { computeTextNgramSimilarity } from '../diagnostics/reflection/information-gain'
import { upsertLearnedRule, upsertMemoryFact } from './memory-ledger-tool'

const NEGATIVE_POLARITY_RE
  = /\b(?:cannot|can't|must\s+not|never|forbidden|blocked|invalid|unable|fails?\s+to|do\s+not|don't|prohibited|disallowed)\b|不能|不可|无法|无效|禁止|切勿|不要|不得|行不通|失败/iu

const POSITIVE_POLARITY_RE
  = /\b(?:should|must|always|prioritize|choose|select|use|press|click|prefer|recommend|strategy)\b|优先|应该|应当|必须|选择|点击|按下|推荐|策略|尝试/iu

/**
 * Infers structural linguistic polarity (`positive` prescriptive vs `negative` prohibitive vs `neutral`)
 * so opposite-polarity beliefs (e.g. "prioritize X" vs "cannot use X here") are NEVER merged or co-quarantined.
 */
export function inferBeliefPolarity(text: string): BeliefPolarity {
  if (NEGATIVE_POLARITY_RE.test(text))
    return 'negative'
  if (POSITIVE_POLARITY_RE.test(text))
    return 'positive'
  return 'neutral'
}

export function isStrategyLikeMemoryEntry(key: string, scope: string, fact: string): boolean {
  const k = key.toLowerCase()
  const s = scope.toLowerCase()
  if (k.startsWith('strategy') || k.startsWith('tactic') || k.startsWith('plan') || k.startsWith('action_plan'))
    return true
  if (s === 'strategy' || s === 'tactic' || s === 'combat' || s === 'decision')
    return true
  return inferBeliefPolarity(fact) === 'positive'
}

export interface BeliefWriteGateResult {
  status: 'inserted' | 'deduplicated' | 'blocked_quarantine'
  ledger: GenericMemoryLedgerState
  beliefIndex: StrategyBeliefIndexEntry[]
  quarantined: QuarantinedMemory[]
  nextClusterSeq: number
  writeAttempt?: StrategyWriteAttemptRecord
  effectiveKey?: string
  blockedReason?: string
}

/**
 * Gates and deduplicates incoming memory fact writes (`memory.write` and `stepMemoryNotes`):
 * 1. Blocks re-insertion of active `QuarantinedMemory` toxic beliefs (matching polarity + high n-gram similarity)
 *    within the current `timelineEpoch`;
 * 2. Merges near-duplicate strategy clones (`strategy_179702...`) sharing `(scope, polarity)` and
 *    n-gram similarity `>= policy.beliefDedupSimilarityThreshold` into the existing canonical key
 *    while incrementing `writeAttempts` so Simpson belief concentration `B_W` measures the full echo chamber;
 * 3. `R1-14`: Same-key updates ALWAYS overwrite previous text (updating `representativeText`), and
 *    `shadowMode` records analytics without altering formal `ledger` writes relative to `mode='off'`.
 */
export function evaluateAndApplyBeliefWrite(params: {
  ledger: GenericMemoryLedgerState
  beliefIndex: readonly StrategyBeliefIndexEntry[]
  quarantined: readonly QuarantinedMemory[]
  policy: ReflectionPolicy
  timelineEpoch: number
  stepIndex: number
  shadowMode?: boolean
  nextClusterSeq?: number
  factInput: {
    key: string
    scope: string
    fact: string
    hidden?: boolean
    lifetime?: MemoryLifetime
    sceneKey?: string
    provenance?: KnowledgeProvenance
  }
}): BeliefWriteGateResult {
  const polarity = inferBeliefPolarity(params.factInput.fact)
  const strategyLike = isStrategyLikeMemoryEntry(
    params.factInput.key,
    params.factInput.scope,
    params.factInput.fact,
  )

  const maxExistingClusterSeq = params.beliefIndex.reduce((maxSeq, entry) => {
    const m = /^bclust-(\d+)-/.exec(entry.clusterId)
    return m ? Math.max(maxSeq, Number(m[1])) : maxSeq
  }, 0)
  const baseNextClusterSeq = Math.max(params.nextClusterSeq ?? 1, maxExistingClusterSeq + 1)

  const nextQuarantined = params.quarantined.map(q => ({ ...q }))
  // 1. Check active quarantine in current worldline epoch (`active` mode only)
  if (!params.shadowMode) {
    for (const q of nextQuarantined) {
      if (q.timelineEpoch !== params.timelineEpoch || params.stepIndex > q.expiresAtStep)
        continue
      const polarityConflicts = (q.polarity === 'positive' && polarity === 'negative')
        || (q.polarity === 'negative' && polarity === 'positive')
      if (polarityConflicts)
        continue

      const sameFactKey = q.entryKind !== 'rule'
        && q.originalKey === params.factInput.key
        && q.scope === params.factInput.scope
      const sceneCompatible = !q.sceneKey || !params.factInput.sceneKey || q.sceneKey === params.factInput.sceneKey
      const sim = computeTextNgramSimilarity(params.factInput.fact, q.factText)
      const simThreshold = Math.max(0.55, params.policy.beliefDedupSimilarityThreshold - 0.04)
      if (sameFactKey || (sceneCompatible && (strategyLike || q.scope === params.factInput.scope) && sim >= simThreshold)) {
        q.blockedReinsertCount += 1
        const attempt: StrategyWriteAttemptRecord = {
          stepIndex: params.stepIndex,
          timelineEpoch: params.timelineEpoch,
          key: params.factInput.key,
          scope: params.factInput.scope,
          polarity,
          clusterId: q.clusterId,
          factPreview: params.factInput.fact.slice(0, 120),
          blockedByQuarantineId: q.quarantineId,
        }
        return {
          status: 'blocked_quarantine',
          ledger: params.ledger,
          beliefIndex: [...params.beliefIndex],
          quarantined: nextQuarantined,
          nextClusterSeq: baseNextClusterSeq,
          writeAttempt: attempt,
          blockedReason: `Memory write "${params.factInput.key}" blocked by active meta-reflection quarantine (${q.quarantineId}).`,
        }
      }
    }
  }

  // `V1-04`: Establish same-key update priority BEFORE semantic near-dedup so updating an existing key
  // (even across polarity changes, e.g. `plan_x: Always click Alpha -> Never click Alpha`) never merges into
  // another cluster `plan_y` leaving stale `plan_x` behind, and purge stale index entries for `key`!
  const targetKey = params.factInput.key
  const updatingExisting = Object.hasOwn(params.ledger.facts, targetKey)
  const nextIndex = params.beliefIndex
    .filter(e => e.canonicalKey !== targetKey || (
      strategyLike
      && e.scope === params.factInput.scope
      && e.polarity === polarity
    ))
    .map(e => ({ ...e }))

  // 2. Semantic near-dedup for strategy/prescriptive notes
  if (strategyLike) {
    let bestMatch: StrategyBeliefIndexEntry | undefined
    let bestSim = 0
    for (const entry of nextIndex) {
      if (updatingExisting && entry.canonicalKey !== targetKey)
        continue
      if (entry.scope !== params.factInput.scope || entry.polarity !== polarity)
        continue
      if (!params.shadowMode && !params.ledger.facts[entry.canonicalKey])
        continue
      if (entry.canonicalKey === params.factInput.key) {
        bestMatch = entry
        bestSim = 1
        break
      }
      const sim = computeTextNgramSimilarity(params.factInput.fact, entry.representativeText)
      if (sim >= params.policy.beliefDedupSimilarityThreshold && sim > bestSim) {
        bestSim = sim
        bestMatch = entry
      }
    }

    if (bestMatch) {
      const sameKey = bestMatch.canonicalKey === params.factInput.key
      bestMatch.lastSeenStep = params.stepIndex
      bestMatch.writeAttempts += 1

      if (params.shadowMode) {
        if (sameKey)
          bestMatch.representativeText = params.factInput.fact
        const shadowUnmodifiedWrite = upsertMemoryFact(params.ledger, {
          key: params.factInput.key,
          scope: params.factInput.scope,
          fact: params.factInput.fact,
          hidden: params.factInput.hidden,
          lifetime: params.factInput.lifetime ?? 'episode',
          sceneKey: params.factInput.sceneKey,
          stepIndex: params.stepIndex,
          ...(params.factInput.provenance ? { provenance: params.factInput.provenance } : {}),
        })
        return {
          status: 'inserted',
          ledger: shadowUnmodifiedWrite,
          beliefIndex: nextIndex,
          quarantined: nextQuarantined,
          nextClusterSeq: baseNextClusterSeq,
          effectiveKey: params.factInput.key,
          writeAttempt: {
            stepIndex: params.stepIndex,
            timelineEpoch: params.timelineEpoch,
            key: params.factInput.key,
            scope: params.factInput.scope,
            polarity,
            clusterId: bestMatch.clusterId,
            factPreview: params.factInput.fact.slice(0, 120),
            ...(!sameKey ? { deduplicatedIntoKey: bestMatch.canonicalKey } : {}),
          },
        }
      }

      const existingFact = params.ledger.facts[bestMatch.canonicalKey]
      const chosenFactText = sameKey
        ? params.factInput.fact
        : (params.factInput.fact.length >= (existingFact?.fact.length ?? 0)
            ? params.factInput.fact
            : existingFact!.fact)
      bestMatch.representativeText = chosenFactText
      // `M13-1-R5 P0-03 A`: NEVER pre-merge `provenance` on `sameKey` updates before `upsertMemoryFact`
      // computes `semanticChanged`! For cross-key near-duplicate consolidation (`!sameKey`), if `factInput.provenance`
      // is missing while `chosenFactText` alters `existingFact?.fact`, pass `undefined` so `upsertMemoryFact`
      // drops unverified provenance on semantic mutation.
      const dedupProvenance = sameKey
        ? params.factInput.provenance
        : (params.factInput.provenance
            ? mergeKnowledgeProvenance(params.factInput.provenance, existingFact?.provenance, {
                semanticChanged: existingFact?.fact !== chosenFactText,
              })
            : (existingFact?.fact === chosenFactText ? existingFact?.provenance : undefined))
      const updatedLedger = upsertMemoryFact(params.ledger, {
        key: bestMatch.canonicalKey,
        scope: params.factInput.scope,
        fact: chosenFactText,
        hidden: params.factInput.hidden ?? existingFact?.hidden,
        lifetime: params.factInput.lifetime ?? existingFact?.lifetime ?? 'episode',
        sceneKey: params.factInput.sceneKey ?? existingFact?.sceneKey,
        stepIndex: params.stepIndex,
        ...(dedupProvenance ? { provenance: dedupProvenance } : {}),
      })
      return {
        status: sameKey ? 'inserted' : 'deduplicated',
        ledger: updatedLedger,
        beliefIndex: nextIndex,
        quarantined: nextQuarantined,
        nextClusterSeq: baseNextClusterSeq,
        effectiveKey: bestMatch.canonicalKey,
        writeAttempt: {
          stepIndex: params.stepIndex,
          timelineEpoch: params.timelineEpoch,
          key: params.factInput.key,
          scope: params.factInput.scope,
          polarity,
          clusterId: bestMatch.clusterId,
          factPreview: params.factInput.fact.slice(0, 120),
          ...(!sameKey ? { deduplicatedIntoKey: bestMatch.canonicalKey } : {}),
        },
      }
    }

    const allocatedSeq = baseNextClusterSeq
    const clusterId = `bclust-${allocatedSeq}-s${params.stepIndex}`
    nextIndex.push({
      clusterId,
      canonicalKey: params.factInput.key,
      scope: params.factInput.scope,
      polarity,
      representativeText: params.factInput.fact,
      firstSeenStep: params.stepIndex,
      lastSeenStep: params.stepIndex,
      writeAttempts: 1,
    })

    const updatedLedger = upsertMemoryFact(params.ledger, {
      key: params.factInput.key,
      scope: params.factInput.scope,
      fact: params.factInput.fact,
      hidden: params.factInput.hidden,
      lifetime: params.factInput.lifetime ?? 'episode',
      sceneKey: params.factInput.sceneKey,
      stepIndex: params.stepIndex,
      ...(params.factInput.provenance ? { provenance: params.factInput.provenance } : {}),
    })

    return {
      status: 'inserted',
      ledger: updatedLedger,
      beliefIndex: nextIndex.slice(-64),
      quarantined: nextQuarantined,
      nextClusterSeq: allocatedSeq + 1,
      effectiveKey: params.factInput.key,
      writeAttempt: {
        stepIndex: params.stepIndex,
        timelineEpoch: params.timelineEpoch,
        key: params.factInput.key,
        scope: params.factInput.scope,
        polarity,
        clusterId,
        factPreview: params.factInput.fact.slice(0, 120),
      },
    }
  }

  // Non-strategy factual note (e.g. narrative clue, coordinate, entity observation)
  const updatedLedger = upsertMemoryFact(params.ledger, {
    key: params.factInput.key,
    scope: params.factInput.scope,
    fact: params.factInput.fact,
    hidden: params.factInput.hidden,
    lifetime: params.factInput.lifetime ?? 'episode',
    sceneKey: params.factInput.sceneKey,
    stepIndex: params.stepIndex,
    ...(params.factInput.provenance ? { provenance: params.factInput.provenance } : {}),
  })
  return {
    status: 'inserted',
    ledger: updatedLedger,
    beliefIndex: nextIndex,
    quarantined: nextQuarantined,
    nextClusterSeq: baseNextClusterSeq,
    effectiveKey: params.factInput.key,
  }
}

/**
 * `R1-12`: Gates `memory.record_rule` writes against active `QuarantinedMemory` so a retracted rule
 * or quarantined toxic belief cannot flow back into `ledger.rules` under persistent lifetime.
 */
export function evaluateAndApplyRuleWrite(params: {
  ledger: GenericMemoryLedgerState
  quarantined: readonly QuarantinedMemory[]
  policy: ReflectionPolicy
  timelineEpoch: number
  stepIndex: number
  shadowMode?: boolean
  ruleInput: {
    ruleId: string
    title: string
    summary: string
    sourceRef: string
    lifetime: MemoryLifetime
    provenance?: KnowledgeProvenance
  }
}): {
  accepted: boolean
  ledger: GenericMemoryLedgerState
  quarantined: QuarantinedMemory[]
  blockedReason?: string
} {
  const nextQuarantined = params.quarantined.map(q => ({ ...q }))
  if (!params.shadowMode) {
    const combinedText = `${params.ruleInput.title}: ${params.ruleInput.summary}`
    const polarity = inferBeliefPolarity(params.ruleInput.summary)
    const simThreshold = Math.max(0.55, params.policy.beliefDedupSimilarityThreshold - 0.04)

    for (const q of nextQuarantined) {
      if (q.timelineEpoch !== params.timelineEpoch || params.stepIndex > q.expiresAtStep)
        continue
      const polarityConflicts = (q.polarity === 'positive' && polarity === 'negative')
        || (q.polarity === 'negative' && polarity === 'positive')
      if (polarityConflicts)
        continue

      const sameRuleId = q.entryKind === 'rule' && q.originalKey === params.ruleInput.ruleId
      const simCombined = computeTextNgramSimilarity(combinedText, q.factText)
      const simSummary = computeTextNgramSimilarity(params.ruleInput.summary, q.ruleSummary ?? q.factText)
      if (sameRuleId || Math.max(simCombined, simSummary) >= simThreshold) {
        q.blockedReinsertCount += 1
        return {
          accepted: false,
          ledger: params.ledger,
          quarantined: nextQuarantined,
          blockedReason: `Rule write "${params.ruleInput.ruleId}" blocked by active meta-reflection quarantine (${q.quarantineId}).`,
        }
      }
    }
  }

  // `M13-1-R5 P0-03 A`: Pass raw `params.ruleInput.provenance` directly to `upsertLearnedRule`
  // so `semanticChanged` is evaluated BEFORE merging provenance!
  const nextLedger = upsertLearnedRule(params.ledger, {
    ...params.ruleInput,
  })
  return {
    accepted: true,
    ledger: nextLedger,
    quarantined: nextQuarantined,
  }
}

export interface AllowedMemoryRetractionTarget {
  kind: 'fact' | 'rule'
  key: string
}

/**
 * Evicts falsified beliefs identified by `MetaReflectionVerdict` (plus direct near-duplicate strategy clones
 * sharing the exact same scope, sceneKey, polarity, and high n-gram similarity against the FROZEN initial seeds —
 * never transitive `A -> B -> C` chain propagation `R1-11`), places them into `QuarantinedMemory`,
 * and optionally injects a verified `counterBeliefRule`.
 */
export function retractAndQuarantineMemories(params: {
  ledger: GenericMemoryLedgerState
  beliefIndex: readonly StrategyBeliefIndexEntry[]
  quarantined: readonly QuarantinedMemory[]
  verdict: MetaReflectionVerdict
  policy: ReflectionPolicy
  stepIndex: number
  timelineEpoch: number
  allowedTargets?: readonly AllowedMemoryRetractionTarget[]
  sweepableFacts?: ReadonlySet<string>
}): {
  ledger: GenericMemoryLedgerState
  quarantined: QuarantinedMemory[]
  retractedKeys: string[]
  counterRuleId?: string
} {
  const nextFacts: Record<string, GenericMemoryFact> = { ...params.ledger.facts }
  const nextRules: Record<string, GenericLearnedRule> = { ...params.ledger.rules }
  const nextQuarantined = [...params.quarantined]
  const retractedKeys: string[] = []

  interface RetractionSeedItem {
    entryKind: 'fact' | 'rule'
    key: string
    text: string
    ruleSummary?: string
    scope: string
    sceneKey?: string
    polarity: BeliefPolarity
    provenance?: KnowledgeProvenance
  }

  const explicitSeeds: RetractionSeedItem[] = []

  if (params.allowedTargets) {
    for (const target of params.allowedTargets) {
      if (target.kind === 'fact') {
        const fact = nextFacts[target.key]
        if (fact) {
          explicitSeeds.push({
            entryKind: 'fact',
            key: target.key,
            text: fact.fact,
            scope: fact.scope,
            sceneKey: fact.sceneKey,
            polarity: inferBeliefPolarity(fact.fact),
            provenance: fact.provenance,
          })
          delete nextFacts[target.key]
          if (!retractedKeys.includes(target.key))
            retractedKeys.push(target.key)
        }
      }
      else {
        const rule = nextRules[target.key]
        if (rule) {
          explicitSeeds.push({
            entryKind: 'rule',
            key: target.key,
            text: `${rule.title}: ${rule.summary}`,
            ruleSummary: rule.summary,
            scope: 'rule',
            polarity: inferBeliefPolarity(rule.summary),
            provenance: rule.provenance,
          })
          delete nextRules[target.key]
          if (!retractedKeys.includes(target.key))
            retractedKeys.push(target.key)
        }
      }
    }
  }
  else {
    const explicitKeys = new Set(params.verdict.retractMemoryKeys ?? [])
    for (const key of explicitKeys) {
      const fact = nextFacts[key]
      if (fact) {
        explicitSeeds.push({
          entryKind: 'fact',
          key,
          text: fact.fact,
          scope: fact.scope,
          sceneKey: fact.sceneKey,
          polarity: inferBeliefPolarity(fact.fact),
          provenance: fact.provenance,
        })
        delete nextFacts[key]
        retractedKeys.push(key)
      }
      const rule = nextRules[key]
      if (rule) {
        explicitSeeds.push({
          entryKind: 'rule',
          key,
          text: `${rule.title}: ${rule.summary}`,
          ruleSummary: rule.summary,
          scope: 'rule',
          polarity: inferBeliefPolarity(rule.summary),
          provenance: rule.provenance,
        })
        delete nextRules[key]
        if (!retractedKeys.includes(key))
          retractedKeys.push(key)
      }
    }
  }

  const allQuarantineItems: RetractionSeedItem[] = [...explicitSeeds]

  // `R1-11` + `V1-02`: Sweep ONLY direct near-duplicate strategy clones matching one of the FROZEN `explicitSeeds`
  // AND authorized by `sweepableFacts` (presented in prompt window & unchanged in version)!
  if (explicitSeeds.length > 0) {
    for (const [key, fact] of Object.entries(nextFacts)) {
      if (params.sweepableFacts && !params.sweepableFacts.has(key))
        continue
      if (!isStrategyLikeMemoryEntry(key, fact.scope, fact.fact))
        continue
      const pol = inferBeliefPolarity(fact.fact)
      const matchedSeed = explicitSeeds.find(seed =>
        seed.entryKind === 'fact'
        && seed.scope === fact.scope
        && seed.sceneKey === fact.sceneKey
        && seed.polarity === pol
        && computeTextNgramSimilarity(fact.fact, seed.text) >= params.policy.beliefDedupSimilarityThreshold,
      )
      if (matchedSeed) {
        delete nextFacts[key]
        if (!retractedKeys.includes(key))
          retractedKeys.push(key)
        allQuarantineItems.push({
          entryKind: 'fact',
          key,
          text: fact.fact,
          scope: fact.scope,
          sceneKey: fact.sceneKey,
          polarity: pol,
          provenance: fact.provenance,
        })
      }
    }
  }

  for (const item of allQuarantineItems) {
    const matchedCluster = params.beliefIndex.find(e => e.canonicalKey === item.key)
    nextQuarantined.push({
      quarantineId: `quar-s${params.stepIndex}-${nextQuarantined.length + 1}`,
      entryKind: item.entryKind,
      originalKey: item.key,
      scope: item.scope,
      sceneKey: item.sceneKey,
      polarity: item.polarity,
      factText: item.text,
      ...(item.ruleSummary ? { ruleSummary: item.ruleSummary } : {}),
      clusterId: matchedCluster?.clusterId ?? `qclust-s${params.stepIndex}-${item.key}`,
      quarantinedAtStep: params.stepIndex,
      expiresAtStep: params.stepIndex + params.policy.quarantineDefaultTtlSteps,
      timelineEpoch: params.timelineEpoch,
      reason: params.verdict.falsifiedBeliefSummary ?? params.verdict.diagnosisSummary,
      blockedReinsertCount: 0,
    })
  }

  let nextLedger: GenericMemoryLedgerState = retractedKeys.length > 0
    ? {
        ...params.ledger,
        revision: params.ledger.revision + 1,
        facts: nextFacts,
        rules: nextRules,
      }
    : params.ledger

  let counterRuleId: string | undefined
  if (params.verdict.counterBeliefRule) {
    counterRuleId = `mrs_constraint_s${params.stepIndex}`
    // `M13-1-R5 P0-03 C`: Inherit lineage directly from `allQuarantineItems` keyed by `(entryKind, key)`
    // so retracting an external-tainted `fact` that shares its key string with a local `rule` NEVER drops
    // the retracted `fact`'s external ancestors!
    const retractedParentLineage = allQuarantineItems.map(item => ({
      id: `${item.entryKind}:${item.key}`,
      provenance: item.provenance,
    }))
    const counterProvenance: KnowledgeProvenance = retractedParentLineage.length > 0
      ? deriveChildKnowledgeProvenance([
          ...retractedParentLineage,
          {
            id: `meta-reflection:s${params.stepIndex}`,
            provenance: {
              origin: 'local_inference',
              derivedFrom: [`meta-reflection:s${params.stepIndex}`],
              verificationProofIds: [],
            },
          },
        ], 'local_inference')
      : {
          origin: 'local_inference',
          derivedFrom: [`meta-reflection:s${params.stepIndex}`],
          verificationProofIds: [],
        }
    nextLedger = upsertLearnedRule(nextLedger, {
      ruleId: counterRuleId,
      title: params.verdict.counterBeliefRule.title,
      summary: params.verdict.counterBeliefRule.summary,
      sourceRef: `meta-reflection:s${params.stepIndex}`,
      lifetime: 'episode',
      verifiedCount: 1,
      provenance: counterProvenance,
    })
  }

  return {
    ledger: nextLedger,
    quarantined: nextQuarantined.slice(-48),
    retractedKeys,
    counterRuleId,
  }
}

/**
 * Read-boundary filter ensuring active quarantined toxic memories (both facts and rules)
 * cannot leak into `queryMemoryDigest` without mutating the underlying persisted ledger (`R1-11` + `R1-12`).
 */
export function filterLedgerForActiveQuarantine(params: {
  ledger: GenericMemoryLedgerState
  quarantined: readonly QuarantinedMemory[]
  stepIndex: number
  timelineEpoch: number
  similarityThreshold: number
}): GenericMemoryLedgerState {
  const active = params.quarantined.filter(q =>
    q.timelineEpoch === params.timelineEpoch && params.stepIndex <= q.expiresAtStep,
  )
  if (active.length === 0)
    return params.ledger

  let filteredAny = false
  const cleanFacts: Record<string, GenericMemoryFact> = {}
  for (const [key, fact] of Object.entries(params.ledger.facts)) {
    const pol = inferBeliefPolarity(fact.fact)
    const strategyLike = isStrategyLikeMemoryEntry(key, fact.scope, fact.fact)
    const isQuarantined = active.some((q) => {
      const polConflict = (q.polarity === 'positive' && pol === 'negative')
        || (q.polarity === 'negative' && pol === 'positive')
      if (polConflict)
        return false
      if (q.entryKind !== 'rule' && q.originalKey === key && q.scope === fact.scope)
        return true
      const sceneCompat = !q.sceneKey || !fact.sceneKey || q.sceneKey === fact.sceneKey
      return sceneCompat
        && (strategyLike || q.scope === fact.scope)
        && computeTextNgramSimilarity(fact.fact, q.factText) >= params.similarityThreshold
    })
    if (isQuarantined)
      filteredAny = true
    else
      cleanFacts[key] = fact
  }

  const cleanRules: Record<string, GenericLearnedRule> = {}
  for (const [ruleId, rule] of Object.entries(params.ledger.rules)) {
    const pol = inferBeliefPolarity(rule.summary)
    const combined = `${rule.title}: ${rule.summary}`
    const isQuarantined = active.some((q) => {
      const polConflict = (q.polarity === 'positive' && pol === 'negative')
        || (q.polarity === 'negative' && pol === 'positive')
      if (polConflict)
        return false
      if (q.entryKind === 'rule' && q.originalKey === ruleId)
        return true
      return Math.max(
        computeTextNgramSimilarity(combined, q.factText),
        computeTextNgramSimilarity(rule.summary, q.ruleSummary ?? q.factText),
      ) >= params.similarityThreshold
    })
    if (isQuarantined)
      filteredAny = true
    else
      cleanRules[ruleId] = rule
  }

  if (!filteredAny)
    return params.ledger
  return {
    ...params.ledger,
    facts: cleanFacts,
    rules: cleanRules,
  }
}
