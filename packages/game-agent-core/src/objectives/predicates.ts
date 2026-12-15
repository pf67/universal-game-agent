import type { AtomicSurfaceObservation, OfflineEvaluatedState } from '../contracts/surface'
import type { GenericEntityTableState } from '../memory/entity-table'
import type { UnifiedStateGraph } from '../memory/state-graph'

import * as v from 'valibot'

import { normalizeEntityKey } from '../memory/entity-table'

export type SemanticPredicate
  = | { kind: 'text_matches', pattern: string }
    | { kind: 'element_present', nameIncludes: string, role?: string, enabledOnly?: boolean, highlightedOnly?: boolean }
    | { kind: 'element_absent', nameIncludes: string }
    | { kind: 'scene_changed_from', sceneKey: string }
    | { kind: 'scene_matches', prefixOrExact: string }
    | { kind: 'no_active_dialog', minStableFrames?: number }
    | { kind: 'score_at_least', minScore: number }
    | { kind: 'score_increased', baselineScore?: number }
    | { kind: 'surface_changed', baselineHash?: string }
    | { kind: 'canonical_progress' }
    | { kind: 'entity_attr_equals', entityKey: string, attr: string, expected: string | number | boolean }
    | { kind: 'entity_attr_increased', entityKey: string, attr: string, baselineValue: number, minDelta?: number }
    | { kind: 'all', predicates: SemanticPredicate[] }
    | { kind: 'any', predicates: SemanticPredicate[] }

export const SemanticPredicateSchema: v.GenericSchema<SemanticPredicate> = v.lazy(() =>
  v.variant('kind', [
    v.object({
      kind: v.literal('text_matches'),
      pattern: v.pipe(v.string(), v.minLength(1)),
    }),
    v.object({
      kind: v.literal('element_present'),
      nameIncludes: v.pipe(v.string(), v.minLength(1)),
      role: v.optional(v.string()),
      enabledOnly: v.optional(v.boolean()),
      highlightedOnly: v.optional(v.boolean()),
    }),
    v.object({
      kind: v.literal('element_absent'),
      nameIncludes: v.pipe(v.string(), v.minLength(1)),
    }),
    v.object({
      kind: v.literal('scene_changed_from'),
      sceneKey: v.pipe(v.string(), v.minLength(1)),
    }),
    v.object({
      kind: v.literal('scene_matches'),
      prefixOrExact: v.pipe(v.string(), v.minLength(1)),
    }),
    v.object({
      kind: v.literal('no_active_dialog'),
      minStableFrames: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(10))),
    }),
    v.object({
      kind: v.literal('score_at_least'),
      minScore: v.number(),
    }),
    v.object({
      kind: v.literal('score_increased'),
      baselineScore: v.optional(v.number()),
    }),
    v.object({
      kind: v.literal('surface_changed'),
      baselineHash: v.optional(v.string()),
    }),
    v.object({
      kind: v.literal('canonical_progress'),
    }),
    v.object({
      kind: v.literal('entity_attr_equals'),
      entityKey: v.pipe(v.string(), v.minLength(1)),
      attr: v.pipe(v.string(), v.minLength(1)),
      expected: v.union([v.string(), v.number(), v.boolean()]),
    }),
    v.object({
      kind: v.literal('entity_attr_increased'),
      entityKey: v.pipe(v.string(), v.minLength(1)),
      attr: v.pipe(v.string(), v.minLength(1)),
      baselineValue: v.number(),
      minDelta: v.optional(v.pipe(v.number(), v.minValue(0))),
    }),
    v.object({
      kind: v.literal('all'),
      predicates: v.pipe(v.array(SemanticPredicateSchema), v.minLength(1), v.maxLength(8)),
    }),
    v.object({
      kind: v.literal('any'),
      predicates: v.pipe(v.array(SemanticPredicateSchema), v.minLength(1), v.maxLength(8)),
    }),
  ]),
)

export interface SemanticPredicateContext {
  observation: AtomicSurfaceObservation
  currentSceneKey?: string
  /**
   * Canonical dialog-stripped spatial location key (`resolveCanonicalSpatialLocationIdentity`)
   * used to verify scene-bound entity identity (`M13-1-R8 P0-01 ①`) so opening an in-room
   * dialogue overlay does not break same-room entity matching while cross-room transitions
   * (`Scene A -> Scene B`) remain strictly rejected.
   */
  entitySceneKey?: string
  baselineSurfaceHash?: string
  evalState?: OfflineEvaluatedState
  baselineScore?: number
  consecutiveStableFrames?: number
  hasBottomDialogText?: boolean
  canonicalProgress?: boolean
  entityTable?: GenericEntityTableState
  stateGraph?: UnifiedStateGraph
  currentStepIndex?: number
  /**
   * When true (`M13-1-R4 P0-01.1`), `entity_attr_equals` / `entity_attr_increased` require
   * `worldObservedAttrs` (rejecting model `memory.write` / `stepMemoryNotes` & Curator `inferredAttrs`).
   */
  requireWorldObservedEntities?: boolean
}

export interface PredicateProofNode {
  readonly kind: SemanticPredicate['kind']
  readonly satisfied: boolean
  /**
   * True when this predicate node newly transitioned `false -> true` across the step's
   * `beforeContext -> afterContext` boundary (`M13-1-R3 P0-01`). Pre-existing state that
   * was already true before the action sets `newlySatisfied: false` and `strongProof: false`.
   */
  readonly newlySatisfied?: boolean
  /**
   * True ONLY when this evaluated AST node carries authoritative macro-level proof (`M13-1-R3 P0-01`):
   * - Weak escape/churn leaves (`surface_changed`, `canonical_progress`, `scene_changed_from`, `no_active_dialog`) -> `false`
   * - Strong leaves -> `satisfied && newlySatisfied` (and world-observed for entity predicates!)
   * - `strong(any) = children.every(isStrongMilestonePredicate) && matchedChildren.some(c => c.strongProof)`
   * - `strong(all) = children.some(isStrongMilestonePredicate) && matchedChildren.some(c => c.strongProof)`
   */
  readonly strongProof: boolean
  /**
   * True when every required observation in this predicate AST carried valid current-step
   * post-action observation metadata (`M13-1-R8 P0-01 ②`), preventing stale cached equalities
   * inside `all(...)` from combining with another fresh leaf into `strongProof: true`.
   */
  readonly afterObservationValid?: boolean
  readonly subjectKey?: string
  readonly subjectValue?: string
  readonly evidence?: string
  readonly matchedChildren: readonly PredicateProofNode[]
}

export interface SemanticPredicateResult {
  satisfied: boolean
  evidence?: string
  proof?: PredicateProofNode
}

/**
 * Recursive static strength check for macro milestone & R3 certification (`M13-1-R2 P0-01`):
 * - `strong(any) = children.every(isStrongMilestonePredicate)`
 * - `strong(all) = children.some(isStrongMilestonePredicate)`
 */
export function isStrongMilestonePredicate(predicate: SemanticPredicate): boolean {
  switch (predicate.kind) {
    case 'surface_changed':
    case 'canonical_progress':
    case 'scene_changed_from':
    case 'no_active_dialog':
      return false
    case 'all':
      return predicate.predicates.length > 0 && predicate.predicates.some(isStrongMilestonePredicate)
    case 'any':
      return predicate.predicates.length > 0 && predicate.predicates.every(isStrongMilestonePredicate)
    default:
      return true
  }
}

type PredicateBeforeTriState = 'satisfied' | 'unsatisfied' | 'unknown'

function makeLeafPredicateResult(
  kind: SemanticPredicate['kind'],
  satisfied: boolean,
  isStrongLeaf: boolean,
  evidence?: string,
  beforeState: PredicateBeforeTriState = 'unknown',
  subject?: { subjectKey?: string, subjectValue?: string },
  afterObservationValid = true,
): SemanticPredicateResult {
  if (!satisfied)
    return { satisfied: false }
  // `M13-1-R6/R7/R8 P0-01`: 3-valued pre-state (`'satisfied' | 'unsatisfied' | 'unknown'`).
  // Unknown -> Satisfied (missing `beforeContext`, missing pre-attribute, stale `observedAtStep`,
  // mismatched scene, or missing metadata) NEVER produces `newlySatisfied: true` or `strongProof: true`!
  const newlySatisfied = beforeState === 'unsatisfied'
  return {
    satisfied: true,
    ...(evidence ? { evidence } : {}),
    proof: {
      kind,
      satisfied: true,
      newlySatisfied,
      strongProof: isStrongLeaf && newlySatisfied && afterObservationValid,
      afterObservationValid,
      ...(subject?.subjectKey ? { subjectKey: subject.subjectKey } : {}),
      ...(subject?.subjectValue ? { subjectValue: subject.subjectValue } : {}),
      ...(evidence ? { evidence } : {}),
      matchedChildren: [],
    },
  }
}

interface VerifiedWorldAttrRead {
  status: PredicateBeforeTriState
  val?: unknown
  meta?: NonNullable<GenericEntityTableState['entities'][string]['worldObservedMeta']>[string]
  isSceneBound: boolean
}

function readVerifiedWorldEntityAttr(params: {
  table: GenericEntityTableState | undefined
  entityKey: string
  attr: string
  evalSceneKey: string | undefined
  expectedStep: number | undefined
  phaseConstraint: 'before' | 'after' | 'any'
  checkValue: (val: unknown) => PredicateBeforeTriState
}): VerifiedWorldAttrRead {
  const key = normalizeEntityKey(params.entityKey)
  const normAttr = params.attr.normalize('NFC').trim().toLowerCase()
  const rec = params.table?.entities[key]
  if (!rec || !rec.worldObservedAttrs)
    return { status: 'unknown', isSceneBound: true }
  const meta = rec.worldObservedMeta?.[normAttr]
  if (!meta || meta.origin !== 'world_observed' || typeof meta.observedAtStep !== 'number')
    return { status: 'unknown', isSceneBound: rec.kind !== 'resource' && rec.kind !== 'item' }
  // `M13-1-R8 P0-01 ①`: Scene-bound entity attributes strictly require explicit, matching `meta.observedSceneKey`
  // and `evalSceneKey` (zero fallback to `rec.sceneKey`!). Non-scene global resources declare `sceneScoped: false`
  // or `kind: 'resource' | 'item'` (unless `meta.sceneScoped === true`).
  const isSceneBound = meta.sceneScoped === true
    || (meta.sceneScoped !== false && rec.kind !== 'resource' && rec.kind !== 'item')
  if (isSceneBound) {
    const obsScene = meta.observedSceneKey?.trim()
    const targetScene = params.evalSceneKey?.trim()
    if (!obsScene || !targetScene || obsScene !== targetScene)
      return { status: 'unknown', isSceneBound }
  }
  if (params.expectedStep !== undefined && meta.observedAtStep !== params.expectedStep)
    return { status: 'unknown', isSceneBound }
  if (params.phaseConstraint === 'before' && params.expectedStep !== undefined && meta.observedPhase !== 'before')
    return { status: 'unknown', isSceneBound }
  if (params.phaseConstraint === 'after' && params.expectedStep !== undefined && meta.observedPhase !== 'after')
    return { status: 'unknown', isSceneBound }
  const val = rec.worldObservedAttrs[normAttr] ?? rec.worldObservedAttrs[params.attr]
  if (val === undefined)
    return { status: 'unknown', isSceneBound }
  return {
    status: params.checkValue(val),
    val,
    meta,
    isSceneBound,
  }
}

/**
 * Full Kleene 3-valued (`'satisfied' | 'unsatisfied' | 'unknown'`) pre-action evaluator (`M13-1-R8 P0-01 ②`):
 * - `any(unknown, false)` => `'unknown'` (NEVER demotes `unknown` to `false`!)
 * - `all(false, ...)` => `'unsatisfied'`, `all(true, true)` => `'satisfied'`, else `'unknown'`
 */
function evaluateBeforePredicateTriState(
  predicate: SemanticPredicate,
  beforeCtx: SemanticPredicateContext | undefined,
  afterCtx?: SemanticPredicateContext,
): PredicateBeforeTriState {
  if (!beforeCtx)
    return 'unknown'
  const beforeSceneKey = beforeCtx.entitySceneKey ?? beforeCtx.currentSceneKey ?? beforeCtx.observation.layerV2?.sceneKey
  const expectedBeforeStep = beforeCtx.currentStepIndex ?? afterCtx?.currentStepIndex

  switch (predicate.kind) {
    case 'score_at_least': {
      const s = beforeCtx.evalState?.objectiveScore
      if (s === undefined || !Number.isFinite(s))
        return 'unknown'
      return s >= predicate.minScore ? 'satisfied' : 'unsatisfied'
    }
    case 'score_increased': {
      const s = beforeCtx.evalState?.objectiveScore
      const base = predicate.baselineScore ?? afterCtx?.baselineScore ?? beforeCtx.baselineScore ?? s
      if (s === undefined || !Number.isFinite(s) || base === undefined || !Number.isFinite(base))
        return 'unknown'
      return s > base ? 'satisfied' : 'unsatisfied'
    }
    case 'entity_attr_equals': {
      const worldBefore = readVerifiedWorldEntityAttr({
        table: beforeCtx.entityTable,
        entityKey: predicate.entityKey,
        attr: predicate.attr,
        evalSceneKey: beforeSceneKey,
        expectedStep: expectedBeforeStep,
        phaseConstraint: expectedBeforeStep !== undefined ? 'before' : 'any',
        checkValue: v => (v === predicate.expected ? 'satisfied' : 'unsatisfied'),
      })
      if (worldBefore.status !== 'unknown')
        return worldBefore.status
      if (!beforeCtx.requireWorldObservedEntities) {
        const key = normalizeEntityKey(predicate.entityKey)
        const normAttr = predicate.attr.normalize('NFC').trim().toLowerCase()
        const rec = beforeCtx.entityTable?.entities[key]
        const attrMeta = rec?.attributeMeta?.[normAttr]
        if (attrMeta?.origin === 'model_inferred') {
          const v = rec?.attrs[normAttr] ?? rec?.attrs[predicate.attr]
          if (v !== undefined)
            return v === predicate.expected ? 'satisfied' : 'unsatisfied'
        }
      }
      return 'unknown'
    }
    case 'entity_attr_increased': {
      const minDelta = predicate.minDelta ?? 1e-6
      const threshold = predicate.baselineValue + minDelta
      const worldBefore = readVerifiedWorldEntityAttr({
        table: beforeCtx.entityTable,
        entityKey: predicate.entityKey,
        attr: predicate.attr,
        evalSceneKey: beforeSceneKey,
        expectedStep: expectedBeforeStep,
        phaseConstraint: expectedBeforeStep !== undefined ? 'before' : 'any',
        checkValue: v => (typeof v === 'number' && Number.isFinite(v)
          ? (v >= threshold ? 'satisfied' : 'unsatisfied')
          : 'unknown'),
      })
      return worldBefore.status
    }
    case 'all': {
      let hasUnknown = false
      for (const child of predicate.predicates) {
        const s = evaluateBeforePredicateTriState(child, beforeCtx, afterCtx)
        if (s === 'unsatisfied')
          return 'unsatisfied'
        if (s === 'unknown')
          hasUnknown = true
      }
      return hasUnknown ? 'unknown' : 'satisfied'
    }
    case 'any': {
      let hasUnknown = false
      for (const child of predicate.predicates) {
        const s = evaluateBeforePredicateTriState(child, beforeCtx, afterCtx)
        if (s === 'satisfied')
          return 'satisfied'
        if (s === 'unknown')
          hasUnknown = true
      }
      return hasUnknown ? 'unknown' : 'unsatisfied'
    }
    default:
      return evaluateSemanticPredicate(predicate, beforeCtx).satisfied ? 'satisfied' : 'unsatisfied'
  }
}

function matchPatternText(haystack: string, pattern: string): boolean {
  const regexMatch = /^\/(.+)\/([gimsuy]*)$/.exec(pattern.trim())
  if (regexMatch) {
    try {
      const flags = regexMatch[2]?.replace(/g/g, '') ?? ''
      const re = new RegExp(regexMatch[1]!, flags)
      return re.test(haystack)
    }
    catch {
      return haystack.toLowerCase().includes(pattern.toLowerCase())
    }
  }
  return haystack.toLowerCase().includes(pattern.trim().toLowerCase())
}

/**
 * Deterministically evaluates a declarative `SemanticPredicate` against live
 * `Observation v2`, evaluator scores, `EntityTable`, and `sceneKey` state —
 * returning both a human-readable `evidence` summary and a structured `PredicateProofNode`
 * AST proof tree (`M13-1-R2 P0-01`, zero string-split reverse parsing).
 */
export function evaluateSemanticPredicate(
  predicate: SemanticPredicate,
  ctx: SemanticPredicateContext,
  beforeContext?: SemanticPredicateContext,
): SemanticPredicateResult {
  const { observation } = ctx
  const activeSceneKey = ctx.currentSceneKey ?? observation.layerV2?.sceneKey
  const activeEntitySceneKey = ctx.entitySceneKey ?? activeSceneKey
  const evalLeafBeforeState = (): PredicateBeforeTriState =>
    beforeContext ? (evaluateSemanticPredicate(predicate, beforeContext).satisfied ? 'satisfied' : 'unsatisfied') : 'unknown'

  switch (predicate.kind) {
    case 'text_matches': {
      const haystack = [
        observation.title ?? '',
        observation.layerV2?.narrativeDelta ?? '',
        ...observation.visibleTextBlocks.map(b => b.text),
        ...observation.elements.map(e => `${e.name} ${(e.containerBadgeDelta ?? []).join(' ')}`),
      ].join('\n')
      const ok = matchPatternText(haystack, predicate.pattern)
      return makeLeafPredicateResult(
        'text_matches',
        ok,
        true,
        `text_matches("${predicate.pattern}")`,
        ok ? evalLeafBeforeState() : 'unknown',
        { subjectKey: 'text', subjectValue: predicate.pattern },
      )
    }

    case 'element_present': {
      const needle = predicate.nameIncludes.trim().toLowerCase()
      const matched = observation.elements.find((el) => {
        if (predicate.enabledOnly !== false && el.disabled)
          return false
        if (predicate.highlightedOnly && !el.highlighted)
          return false
        if (predicate.role && el.role.toLowerCase() !== predicate.role.toLowerCase())
          return false
        const hay = `${el.name} ${el.description ?? ''} ${(el.containerBadgeDelta ?? []).join(' ')}`.toLowerCase()
        return hay.includes(needle)
      })
      const ok = Boolean(matched)
      return makeLeafPredicateResult(
        'element_present',
        ok,
        true,
        matched ? `element_present(${matched.ref} "${matched.name}")` : undefined,
        ok ? evalLeafBeforeState() : 'unknown',
        { subjectKey: 'element', subjectValue: predicate.nameIncludes },
      )
    }

    case 'element_absent': {
      const needle = predicate.nameIncludes.trim().toLowerCase()
      const present = observation.elements.some((el) => {
        if (el.disabled)
          return false
        return `${el.name} ${el.description ?? ''}`.toLowerCase().includes(needle)
      })
      const ok = !present
      return makeLeafPredicateResult(
        'element_absent',
        ok,
        true,
        `element_absent("${predicate.nameIncludes}")`,
        ok ? evalLeafBeforeState() : 'unknown',
        { subjectKey: 'element', subjectValue: predicate.nameIncludes },
      )
    }

    case 'scene_changed_from': {
      const ok = Boolean(activeSceneKey && activeSceneKey !== predicate.sceneKey)
      return makeLeafPredicateResult(
        'scene_changed_from',
        ok,
        false,
        `scene_changed(${predicate.sceneKey} -> ${activeSceneKey})`,
        ok ? evalLeafBeforeState() : 'unknown',
        { subjectKey: 'scene_from', subjectValue: predicate.sceneKey },
      )
    }

    case 'scene_matches': {
      const target = predicate.prefixOrExact.trim().toLowerCase()
      const curr = (activeSceneKey ?? '').toLowerCase()
      const ok = Boolean(curr && (curr === target || curr.startsWith(target)))
      return makeLeafPredicateResult(
        'scene_matches',
        ok,
        true,
        `scene_matches(${activeSceneKey})`,
        ok ? evalLeafBeforeState() : 'unknown',
        // `M13-1-R5 P1-01`: Record the ACTUAL observed world `activeSceneKey` (never the requested prefix `predicate.prefixOrExact`)
        // so prefix-matched side rooms (`vault_annex` matching `'vault'`) NEVER spoof exact subject identity `'vault'`!
        { subjectKey: 'scene', subjectValue: activeSceneKey ?? predicate.prefixOrExact },
      )
    }

    case 'no_active_dialog': {
      const minStable = predicate.minStableFrames ?? 1
      const stableOk = (ctx.consecutiveStableFrames ?? 1) >= minStable
      const ok = !observation.hasActiveDialog && !ctx.hasBottomDialogText && stableOk
      return makeLeafPredicateResult('no_active_dialog', ok, false, 'no_active_dialog', ok ? evalLeafBeforeState() : 'unknown')
    }

    case 'score_at_least': {
      const score = ctx.evalState?.objectiveScore
      const ok = score !== undefined && Number.isFinite(score) && score >= predicate.minScore
      const beforeScore = beforeContext?.evalState?.objectiveScore
      const beforeScoreState: PredicateBeforeTriState = (ok && beforeContext && beforeScore !== undefined && Number.isFinite(beforeScore))
        ? (beforeScore >= predicate.minScore ? 'satisfied' : 'unsatisfied')
        : 'unknown'
      return makeLeafPredicateResult(
        'score_at_least',
        ok,
        true,
        `score(${score} >= ${predicate.minScore})`,
        beforeScoreState,
        { subjectKey: 'objective_score', subjectValue: String(predicate.minScore) },
      )
    }

    case 'score_increased': {
      const score = ctx.evalState?.objectiveScore
      const explicitBase = predicate.baselineScore ?? ctx.baselineScore ?? beforeContext?.evalState?.objectiveScore
      const ok = score !== undefined
        && Number.isFinite(score)
        && explicitBase !== undefined
        && Number.isFinite(explicitBase)
        && score > explicitBase
      const beforeScore = beforeContext?.evalState?.objectiveScore
      const beforeScoreState: PredicateBeforeTriState = (
        ok
        && beforeContext
        && beforeScore !== undefined
        && Number.isFinite(beforeScore)
      )
        ? (beforeScore > explicitBase! ? 'satisfied' : (score! > beforeScore ? 'unsatisfied' : 'unknown'))
        : 'unknown'
      return makeLeafPredicateResult(
        'score_increased',
        ok,
        true,
        `score_increased(${String(explicitBase)} -> ${String(score)})`,
        beforeScoreState,
        { subjectKey: 'objective_score', subjectValue: String(score ?? '') },
      )
    }

    case 'surface_changed': {
      const baseHash = predicate.baselineHash ?? ctx.baselineSurfaceHash
      const ok = baseHash ? observation.surfaceHash !== baseHash : Boolean(observation.diffFromPrevious?.changed)
      const surfaceBeforeState: PredicateBeforeTriState = ok && beforeContext
        ? ((baseHash ? beforeContext.observation.surfaceHash !== baseHash : beforeContext.observation.surfaceHash === observation.surfaceHash)
            ? 'satisfied'
            : 'unsatisfied')
        : 'unknown'
      return makeLeafPredicateResult(
        'surface_changed',
        ok,
        false,
        `surface_changed(${baseHash ?? 'prev'} -> ${observation.surfaceHash})`,
        surfaceBeforeState,
      )
    }

    case 'canonical_progress': {
      const ok = Boolean(ctx.canonicalProgress)
      const cpBeforeState: PredicateBeforeTriState = ok && beforeContext
        ? (beforeContext.canonicalProgress ? 'satisfied' : 'unsatisfied')
        : 'unknown'
      return makeLeafPredicateResult(
        'canonical_progress',
        ok,
        false,
        'canonical_progress',
        cpBeforeState,
      )
    }

    case 'entity_attr_equals': {
      const key = normalizeEntityKey(predicate.entityKey)
      const normAttr = predicate.attr.normalize('NFC').trim().toLowerCase()
      const entity = ctx.entityTable?.entities[key]
      const staticWorldRead = readVerifiedWorldEntityAttr({
        table: ctx.entityTable,
        entityKey: predicate.entityKey,
        attr: predicate.attr,
        evalSceneKey: activeEntitySceneKey,
        expectedStep: undefined,
        phaseConstraint: 'any',
        checkValue: v => (v === predicate.expected ? 'satisfied' : 'unsatisfied'),
      })
      const staticWorldOk = staticWorldRead.status === 'satisfied'
      const combinedActual = entity?.attrs[normAttr] ?? entity?.attrs[predicate.attr]
      const ok = ctx.requireWorldObservedEntities ? staticWorldOk : (staticWorldOk || combinedActual === predicate.expected)
      if (!ok)
        return { satisfied: false }

      if (!beforeContext) {
        return makeLeafPredicateResult(
          'entity_attr_equals',
          true,
          false,
          `entity(${key}.${predicate.attr} === ${String(staticWorldOk ? staticWorldRead.val : combinedActual)})`,
          'unknown',
          { subjectKey: key, subjectValue: `${key}:${predicate.attr}` },
          staticWorldOk,
        )
      }

      const beforeEntitySceneKey = beforeContext.entitySceneKey ?? beforeContext.currentSceneKey ?? beforeContext.observation.layerV2?.sceneKey
      const expectedAfterStep = ctx.currentStepIndex
      const expectedBeforeStep = beforeContext.currentStepIndex ?? ctx.currentStepIndex
      const afterWorld = readVerifiedWorldEntityAttr({
        table: ctx.entityTable,
        entityKey: predicate.entityKey,
        attr: predicate.attr,
        evalSceneKey: activeEntitySceneKey,
        expectedStep: expectedAfterStep,
        phaseConstraint: expectedAfterStep !== undefined ? 'after' : 'any',
        checkValue: v => (v === predicate.expected ? 'satisfied' : 'unsatisfied'),
      })
      const beforeWorld = readVerifiedWorldEntityAttr({
        table: beforeContext.entityTable,
        entityKey: predicate.entityKey,
        attr: predicate.attr,
        evalSceneKey: beforeEntitySceneKey,
        expectedStep: expectedBeforeStep,
        phaseConstraint: expectedBeforeStep !== undefined ? 'before' : 'any',
        checkValue: v => (v === predicate.expected ? 'satisfied' : 'unsatisfied'),
      })
      const sameSceneEntity = (!beforeWorld.isSceneBound && !afterWorld.isSceneBound)
        || Boolean(
          beforeWorld.meta?.observedSceneKey?.trim()
          && afterWorld.meta?.observedSceneKey?.trim()
          && beforeWorld.meta.observedSceneKey.trim() === afterWorld.meta.observedSceneKey.trim(),
        )
      const temporalOrderValid = Boolean(
        afterWorld.status === 'satisfied'
        && beforeWorld.status === 'unsatisfied'
        && sameSceneEntity
        && afterWorld.meta
        && beforeWorld.meta
        && (
          (afterWorld.meta.observedAtStep > beforeWorld.meta.observedAtStep
            && (expectedAfterStep === undefined || (afterWorld.meta.observedPhase === 'after' && beforeWorld.meta.observedPhase === 'before')))
          || (
            afterWorld.meta.observedAtStep === beforeWorld.meta.observedAtStep
            && afterWorld.meta.observedPhase === 'after'
            && beforeWorld.meta.observedPhase === 'before'
          )
        ),
      )

      if (temporalOrderValid) {
        return makeLeafPredicateResult(
          'entity_attr_equals',
          true,
          true,
          `entity(${key}.${predicate.attr} === ${String(afterWorld.val)})`,
          'unsatisfied',
          { subjectKey: key, subjectValue: `${key}:${predicate.attr}` },
          true,
        )
      }

      // Legacy non-campaign `model_inferred` (`v3.0` memoryNotes) weak completion (`strongProof: false`, NEVER in campaign/v3.2!):
      const afterAttrMeta = entity?.attributeMeta?.[normAttr]
      if (
        !ctx.requireWorldObservedEntities
        && afterAttrMeta?.origin === 'model_inferred'
        && !staticWorldOk
        && combinedActual === predicate.expected
      ) {
        const prevCombined = beforeContext.entityTable?.entities[key]?.attrs[normAttr]
          ?? beforeContext.entityTable?.entities[key]?.attrs[predicate.attr]
        return makeLeafPredicateResult(
          'entity_attr_equals',
          true,
          false,
          `entity(${key}.${predicate.attr} === ${String(combinedActual)})`,
          prevCombined === predicate.expected ? 'satisfied' : 'unsatisfied',
          { subjectKey: key, subjectValue: `${key}:${predicate.attr}` },
          true,
        )
      }

      const freshAfterObsValid = afterWorld.status === 'satisfied'
        && (expectedAfterStep === undefined || afterWorld.meta?.observedPhase === 'after')
      return makeLeafPredicateResult(
        'entity_attr_equals',
        true,
        false,
        `entity(${key}.${predicate.attr} === ${String(staticWorldOk ? staticWorldRead.val : combinedActual)})`,
        beforeWorld.status === 'satisfied' ? 'satisfied' : 'unknown',
        { subjectKey: key, subjectValue: `${key}:${predicate.attr}` },
        freshAfterObsValid,
      )
    }

    case 'entity_attr_increased': {
      // `M13-1-R6/R7/R8 P0-01 ①`: `entity_attr_increased` strictly requires `beforeContext`, explicit `worldObservedAttrs`,
      // AND complete `worldObservedMeta` (`origin === 'world_observed'`, `observedAtStep`, strict `'before'/'after'` `observedPhase`,
      // and matching `observedSceneKey` across before & after for scene-bound entities!).
      if (!beforeContext)
        return { satisfied: false }
      const key = normalizeEntityKey(predicate.entityKey)
      const minDelta = predicate.minDelta ?? 1e-6
      const threshold = predicate.baselineValue + minDelta
      const beforeEntitySceneKey = beforeContext.entitySceneKey ?? beforeContext.currentSceneKey ?? beforeContext.observation.layerV2?.sceneKey
      const expectedAfterStep = ctx.currentStepIndex
      const expectedBeforeStep = beforeContext.currentStepIndex ?? ctx.currentStepIndex
      const afterRead = readVerifiedWorldEntityAttr({
        table: ctx.entityTable,
        entityKey: predicate.entityKey,
        attr: predicate.attr,
        evalSceneKey: activeEntitySceneKey,
        expectedStep: expectedAfterStep,
        phaseConstraint: 'after',
        checkValue: v => (typeof v === 'number' && Number.isFinite(v) ? (v >= threshold ? 'satisfied' : 'unsatisfied') : 'unknown'),
      })
      const beforeRead = readVerifiedWorldEntityAttr({
        table: beforeContext.entityTable,
        entityKey: predicate.entityKey,
        attr: predicate.attr,
        evalSceneKey: beforeEntitySceneKey,
        expectedStep: expectedBeforeStep,
        phaseConstraint: 'before',
        checkValue: v => (typeof v === 'number' && Number.isFinite(v) ? (v >= threshold ? 'satisfied' : 'unsatisfied') : 'unknown'),
      })
      const afterVal = typeof afterRead.val === 'number' && Number.isFinite(afterRead.val) ? afterRead.val : undefined
      const beforeVal = typeof beforeRead.val === 'number' && Number.isFinite(beforeRead.val) ? beforeRead.val : undefined
      const sameSceneEntity = (!beforeRead.isSceneBound && !afterRead.isSceneBound)
        || Boolean(
          beforeRead.meta?.observedSceneKey?.trim()
          && afterRead.meta?.observedSceneKey?.trim()
          && beforeRead.meta.observedSceneKey.trim() === afterRead.meta.observedSceneKey.trim(),
        )
      const temporalOrderValid = Boolean(
        afterVal !== undefined
        && beforeVal !== undefined
        && sameSceneEntity
        && afterRead.meta
        && beforeRead.meta
        && (
          (afterRead.meta.observedAtStep > beforeRead.meta.observedAtStep
            && (expectedAfterStep === undefined || (afterRead.meta.observedPhase === 'after' && beforeRead.meta.observedPhase === 'before')))
          || (
            afterRead.meta.observedAtStep === beforeRead.meta.observedAtStep
            && afterRead.meta.observedPhase === 'after'
            && beforeRead.meta.observedPhase === 'before'
          )
        ),
      )
      const ok = Boolean(
        afterVal !== undefined
        && beforeVal !== undefined
        && temporalOrderValid
        && afterVal >= threshold
        && afterVal > beforeVal,
      )
      if (!ok || afterVal === undefined || beforeVal === undefined)
        return { satisfied: false }
      const beforeState: PredicateBeforeTriState = beforeVal >= threshold ? 'satisfied' : 'unsatisfied'
      return makeLeafPredicateResult(
        'entity_attr_increased',
        true,
        beforeState === 'unsatisfied',
        `entity_increased(${key}.${predicate.attr}: ${beforeVal} -> ${afterVal})`,
        beforeState,
        { subjectKey: key, subjectValue: `${key}:${predicate.attr}` },
        true,
      )
    }

    case 'all': {
      const evidences: string[] = []
      const childProofs: PredicateProofNode[] = []
      for (const child of predicate.predicates) {
        const res = evaluateSemanticPredicate(child, ctx, beforeContext)
        if (!res.satisfied || !res.proof)
          return { satisfied: false }
        if (res.evidence)
          evidences.push(res.evidence)
        childProofs.push(res.proof)
      }
      const evidence = `all(${evidences.join(' & ')})`
      const overallBeforeState = evaluateBeforePredicateTriState(predicate, beforeContext, ctx)
      const allAfterObsValid = childProofs.every(p => p.afterObservationValid !== false)
      // `M13-1-FINAL P0-01 ①`: `all(...)` MUST require every required post-action observation to be valid
      // before reporting `newlySatisfied: true`, preventing stale cached attributes from completing an active objective!
      const newlySatisfied = Boolean(
        beforeContext
        && overallBeforeState === 'unsatisfied'
        && allAfterObsValid
        && childProofs.some(p => p.newlySatisfied === true),
      )
      const strongProof = isStrongMilestonePredicate(predicate)
        && newlySatisfied
        && allAfterObsValid
        && childProofs.some(p => p.strongProof && p.newlySatisfied === true)
      return {
        satisfied: true,
        evidence,
        proof: {
          kind: 'all',
          satisfied: true,
          newlySatisfied,
          strongProof,
          afterObservationValid: allAfterObsValid,
          evidence,
          matchedChildren: childProofs,
        },
      }
    }

    case 'any': {
      const matchedProofs: PredicateProofNode[] = []
      let primaryEvidence: string | undefined
      for (const child of predicate.predicates) {
        const res = evaluateSemanticPredicate(child, ctx, beforeContext)
        if (res.satisfied && res.proof) {
          if (primaryEvidence === undefined)
            primaryEvidence = res.evidence
          matchedProofs.push(res.proof)
        }
      }
      if (matchedProofs.length === 0)
        return { satisfied: false }
      // `M13-1-R8 P0-01 ②`: Full Kleene 3-valued pre-action evaluation (`any(unknown, false) === 'unknown'`)!
      // Only when EVERY child of `any(...)` is proven `'unsatisfied'` before AND a strong child newly transitions
      // `false -> true` with valid post-action observations can `strongProof: true` be issued!
      const overallBeforeState = evaluateBeforePredicateTriState(predicate, beforeContext, ctx)
      const hasValidAfterChild = matchedProofs.some(p => p.afterObservationValid !== false)
      const newlySatisfied = Boolean(
        beforeContext
        && overallBeforeState === 'unsatisfied'
        && matchedProofs.some(p => p.newlySatisfied === true),
      )
      const strongProof = isStrongMilestonePredicate(predicate)
        && newlySatisfied
        && matchedProofs.some(p => p.strongProof && p.newlySatisfied === true && p.afterObservationValid !== false)
      return {
        satisfied: true,
        ...(primaryEvidence ? { evidence: primaryEvidence } : {}),
        proof: {
          kind: 'any',
          satisfied: true,
          newlySatisfied,
          strongProof,
          afterObservationValid: hasValidAfterChild,
          ...(primaryEvidence ? { evidence: primaryEvidence } : {}),
          matchedChildren: matchedProofs,
        },
      }
    }
  }
}
