import type { KnowledgeProvenance } from '../campaign/campaign-contracts'
import type {
  ConsequenceCommitPolicy,
  ConsequenceLexicon,
} from '../contracts/consequence-policy'
import type {
  AtomicActionExecutionResult,
  AtomicMacroStep,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiAction,
  AtomicUiElement,
  GameSafetyPolicy,
} from '../contracts/surface'
import type { RuntimeTuning } from '../contracts/tuning'
import type { GenericEntityTableState } from '../memory/entity-table'
import type { GenericLearnedMacro } from '../memory/memory-ledger-tool'
import type { UnifiedStateGraph } from '../memory/state-graph'
import type { SemanticPredicate, SemanticPredicateContext } from '../objectives/predicates'

import * as v from 'valibot'

import {
  computeCanonicalSkillSemanticDigest,
  deriveChildKnowledgeProvenance,
  KnowledgeProvenanceSchema,
  mergeKnowledgeProvenance,
} from '../campaign/campaign-contracts'
import {
  checkActionConsequenceViolation,
  checkMacroStepConsequenceViolation,
  DEFAULT_COMMON_UI_LEXICON,
} from '../contracts/consequence-policy'
import {
  actionMatchesForbiddenPattern,
  evaluateOfflineGameState,
  findForbiddenPatternMatch,
} from '../contracts/surface'
import { DEFAULT_RUNTIME_TUNING } from '../contracts/tuning'
import { evaluateSemanticPredicate, SemanticPredicateSchema } from '../objectives/predicates'
import { computeUnifiedSceneKey } from '../perception/scene-key'
import { denormalizePointerPointIfOutOfViewport, resolveImplicitSoleTextboxAction } from '../tools/surface-tools'

export type SkillInterruptCondition
  = | 'no_visual_change'
    | 'large_scene_jump'
    | 'dialog_opened'
    | 'predicate'

export interface SkillSpec {
  skillId: string
  name: string
  description: string
  precondition: SemanticPredicate
  steps: AtomicMacroStep[]
  termination: SemanticPredicate
  interruptOn?: SkillInterruptCondition[]
  interruptPredicate?: SemanticPredicate
  autoTrigger?: boolean
  maxMicroSteps?: number
  provenance?: KnowledgeProvenance
}

export interface SkillStats {
  invocations: number
  successes: number
  consecutiveFailures: number
  demoted: boolean
  lastOutcome?: string
}

export interface RegisteredSkillEntry {
  spec: SkillSpec
  stats: SkillStats
  registeredAtStep: number
}

export interface SkillRegistryState {
  skills: Record<string, RegisteredSkillEntry>
}

export const AtomicMacroStepSchema = v.object({
  op: v.picklist(['click', 'select', 'type', 'press_key', 'drag', 'scroll', 'hover', 'wait']),
  nameIncludes: v.optional(v.string()),
  role: v.optional(v.string()),
  value: v.optional(v.string()),
  text: v.optional(v.string()),
  key: v.optional(v.string()),
  repeat: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(8))),
  holdMs: v.optional(v.pipe(v.number(), v.minValue(1), v.maxValue(5000))),
  x: v.optional(v.number()),
  y: v.optional(v.number()),
  deltaX: v.optional(v.number()),
  deltaY: v.optional(v.number()),
  ms: v.optional(v.pipe(v.number(), v.minValue(1), v.maxValue(15000))),
  optional: v.optional(v.boolean()),
  stopOnNoVisualChange: v.optional(v.boolean()),
  stopOnLargeVisualJump: v.optional(v.boolean()),
})

export const SkillSpecSchema = v.object({
  skillId: v.pipe(v.string(), v.minLength(1), v.maxLength(64)),
  name: v.pipe(v.string(), v.minLength(1), v.maxLength(120)),
  description: v.pipe(v.string(), v.minLength(1), v.maxLength(300)),
  precondition: SemanticPredicateSchema,
  steps: v.pipe(v.array(AtomicMacroStepSchema), v.minLength(1), v.maxLength(16)),
  termination: SemanticPredicateSchema,
  interruptOn: v.optional(v.array(v.picklist(['no_visual_change', 'large_scene_jump', 'dialog_opened', 'predicate']))),
  interruptPredicate: v.optional(SemanticPredicateSchema),
  autoTrigger: v.optional(v.boolean()),
  maxMicroSteps: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(16))),
  provenance: v.optional(KnowledgeProvenanceSchema),
})

export function createSkillRegistry(initialSpecs?: readonly SkillSpec[]): SkillRegistryState {
  let state: SkillRegistryState = { skills: {} }
  for (const spec of initialSpecs ?? [])
    state = upsertSkillSpec(state, spec, 0)
  return state
}

export function computeSkillSemanticDigest(spec: Pick<
  SkillSpec,
  'name' | 'description' | 'steps' | 'precondition' | 'termination' | 'interruptOn' | 'interruptPredicate' | 'autoTrigger' | 'maxMicroSteps'
>): string {
  return computeCanonicalSkillSemanticDigest(spec)
}

export function upsertSkillSpec(
  registry: SkillRegistryState,
  rawSpec: SkillSpec,
  stepIndex = 0,
): SkillRegistryState {
  const validated = v.parse(SkillSpecSchema, rawSpec)
  const existing = registry.skills[validated.skillId]
  const contentSemanticDigest = computeSkillSemanticDigest(validated)
  const semanticChanged = Boolean(
    existing
    && computeSkillSemanticDigest(existing.spec) !== contentSemanticDigest,
  )
  const mergedProvenance = mergeKnowledgeProvenance(validated.provenance, existing?.spec.provenance, {
    semanticChanged,
    contentSemanticDigest,
    updatedAtStep: Math.max(1, stepIndex),
  })
  const nextSpec: SkillSpec = {
    ...structuredClone(validated),
    ...(mergedProvenance ? { provenance: mergedProvenance } : {}),
  }
  if (!mergedProvenance)
    delete nextSpec.provenance
  return {
    skills: {
      ...registry.skills,
      [validated.skillId]: {
        spec: nextSpec,
        stats: (existing?.stats && !semanticChanged)
          ? { ...existing.stats, demoted: false, consecutiveFailures: 0 }
          : { invocations: 0, successes: 0, consecutiveFailures: 0, demoted: false },
        registeredAtStep: semanticChanged ? stepIndex : (existing?.registeredAtStep ?? stepIndex),
      },
    },
  }
}

export function recordSkillOutcome(
  registry: SkillRegistryState,
  skillId: string,
  succeeded: boolean,
  outcomeLabel: string,
  demoteAfterConsecutiveFailures = 2,
): SkillRegistryState {
  const entry = registry.skills[skillId]
  if (!entry)
    return registry
  const consecutiveFailures = succeeded ? 0 : entry.stats.consecutiveFailures + 1
  const demoted = entry.stats.demoted || consecutiveFailures >= demoteAfterConsecutiveFailures
  return {
    skills: {
      ...registry.skills,
      [skillId]: {
        ...entry,
        stats: {
          invocations: entry.stats.invocations + 1,
          successes: entry.stats.successes + (succeeded ? 1 : 0),
          consecutiveFailures,
          demoted,
          lastOutcome: outcomeLabel,
        },
      },
    },
  }
}

/**
 * Upgrades a legacy `GenericLearnedMacro` into a closed-loop `SkillSpec` when
 * explicit `precondition` / `termination` were not supplied at registration time.
 */
export function convertLearnedMacroToSkill(macro: GenericLearnedMacro): SkillSpec {
  const firstNamedStep = macro.steps.find(s => Boolean(s.nameIncludes?.trim()))
  const precondition: SemanticPredicate = firstNamedStep?.nameIncludes
    ? {
        kind: 'element_present',
        nameIncludes: firstNamedStep.nameIncludes.trim(),
        ...(firstNamedStep.role ? { role: firstNamedStep.role } : {}),
      }
    : {
        kind: 'no_active_dialog',
        minStableFrames: 0,
      }

  const interruptOn: SkillInterruptCondition[] = []
  if (macro.steps.some(s => s.stopOnNoVisualChange))
    interruptOn.push('no_visual_change')
  if (macro.steps.some(s => s.stopOnLargeVisualJump))
    interruptOn.push('large_scene_jump')

  // `M13-1-R3 P0-03A`: NEVER upgrade a provenance-less macro into a trusted `game_observation` skill!
  const inheritedProvenance: KnowledgeProvenance | undefined = macro.provenance
    ? deriveChildKnowledgeProvenance(
        [{ id: `macro:${macro.macroId}`, provenance: macro.provenance }],
        'game_observation',
      )
    : undefined

  return {
    skillId: macro.macroId,
    name: macro.name,
    description: macro.description,
    precondition,
    steps: structuredClone(macro.steps),
    termination: { kind: 'surface_changed' },
    ...(interruptOn.length > 0 ? { interruptOn } : {}),
    autoTrigger: false,
    ...(inheritedProvenance ? { provenance: inheritedProvenance } : {}),
  }
}

/**
 * Router Priority #1 (`skill > short_circuit > tier2 > tier1`):
 * Selects the first non-demoted `autoTrigger: true` skill whose `precondition`
 * is satisfied on the current observation (and whose `termination` is NOT already satisfied!).
 */
export function findEligibleAutoSkill(params: {
  registry: SkillRegistryState
  predicateCtx: SemanticPredicateContext
  excludedSkillIds?: ReadonlySet<string>
}): RegisteredSkillEntry | undefined {
  const { registry, predicateCtx, excludedSkillIds } = params
  for (const entry of Object.values(registry.skills)) {
    if (!entry.spec.autoTrigger || entry.stats.demoted)
      continue
    if (excludedSkillIds?.has(entry.spec.skillId))
      continue
    const pre = evaluateSemanticPredicate(entry.spec.precondition, predicateCtx)
    if (!pre.satisfied)
      continue
    // Do not auto-trigger if termination condition is ALREADY satisfied on the pre-action frame
    if (entry.spec.termination.kind !== 'surface_changed') {
      const alreadyDone = evaluateSemanticPredicate(entry.spec.termination, predicateCtx)
      if (alreadyDone.satisfied)
        continue
    }
    return entry
  }
  return undefined
}

function resolveSkillStepToAction(
  step: AtomicMacroStep,
  elements: readonly AtomicUiElement[],
  viewport?: { width: number, height: number },
): AtomicUiAction | undefined {
  if (step.op === 'press_key') {
    return {
      op: 'press_key',
      key: step.key ?? 'Enter',
      repeat: step.repeat,
      holdMs: step.holdMs,
    }
  }
  if (step.op === 'wait')
    return { op: 'wait', ms: step.ms ?? 500 }
  if (step.op === 'click' && step.x !== undefined && step.y !== undefined && !step.nameIncludes) {
    const pt = viewport
      ? denormalizePointerPointIfOutOfViewport({ x: step.x, y: step.y, viewport })
      : { x: step.x, y: step.y }
    return { op: 'click', x: pt.x, y: pt.y }
  }
  if (step.op === 'scroll' && !step.nameIncludes && !step.role) {
    return { op: 'scroll', deltaX: step.deltaX, deltaY: step.deltaY }
  }
  if (step.op === 'type' && !step.nameIncludes && !step.role && step.text !== undefined) {
    const sole = resolveImplicitSoleTextboxAction({ op: 'type', text: step.text }, elements)
    return sole.op === 'type' && sole.ref ? sole : undefined
  }

  const needle = step.nameIncludes?.trim().toLowerCase()
  if (!needle && !step.role)
    return undefined
  const matched = elements.find((el) => {
    if (el.disabled)
      return false
    if (step.role && el.role.toLowerCase() !== step.role.toLowerCase())
      return false
    if (!needle)
      return true
    const hay = `${el.name} ${el.description ?? ''} ${(el.containerBadgeDelta ?? []).join(' ')}`.toLowerCase()
    return hay.includes(needle)
  })
  if (!matched)
    return undefined

  const isSynthesized = matched.source === 'ocr' || matched.source === 'detector'
  const cx = Math.round(matched.bbox.x + matched.bbox.width / 2)
  const cy = Math.round(matched.bbox.y + matched.bbox.height / 2)

  switch (step.op) {
    case 'click':
      return isSynthesized ? { op: 'click', x: cx, y: cy } : { op: 'click', ref: matched.ref }
    case 'hover':
      return isSynthesized ? { op: 'hover', x: cx, y: cy } : { op: 'hover', ref: matched.ref }
    case 'select':
      return step.value !== undefined ? { op: 'select', ref: matched.ref, value: step.value } : undefined
    case 'type':
      return step.text !== undefined ? { op: 'type', ref: matched.ref, text: step.text } : undefined
    case 'scroll':
      return { op: 'scroll', ref: matched.ref, deltaX: step.deltaX, deltaY: step.deltaY }
    case 'drag': {
      const toPt = (viewport && step.x !== undefined && step.y !== undefined)
        ? denormalizePointerPointIfOutOfViewport({ x: step.x, y: step.y, viewport })
        : { x: step.x, y: step.y }
      return isSynthesized
        ? { op: 'drag', fromX: cx, fromY: cy, toX: toPt.x, toY: toPt.y }
        : { op: 'drag', fromRef: matched.ref, toX: toPt.x, toY: toPt.y }
    }
  }
}

export interface ClosedLoopSkillExecutionResult extends AtomicActionExecutionResult {
  stopReason:
    | 'termination_satisfied'
    | 'steps_exhausted'
    | 'precondition_unmet'
    | 'interrupted_no_visual_change'
    | 'interrupted_large_scene_jump'
    | 'interrupted_dialog_opened'
    | 'interrupted_predicate'
    | 'interrupted_homeostatic_survival'
    | 'blocked_by_policy'
    | 'step_target_missing'
    | 'driver_dispatch_failed'
  terminationSatisfied: boolean
  deliveredActions: string[]
}

/**
 * Executes a `SkillSpec` as a closed-loop multi-step controller:
 * 1. Verifies `precondition` before dispatching micro-step 1;
 * 2. Enforces `forbiddenTextPatterns` and `ConsequenceCommitPolicy` on every micro-step;
 * 3. Evaluates `termination` and `interruptOn` predicates after every micro-step.
 */
export async function executeClosedLoopSkill(params: {
  spec: SkillSpec
  driver: AtomicSurfaceDriver
  initialObservation: AtomicSurfaceObservation
  safetyPolicy: GameSafetyPolicy
  tuning?: RuntimeTuning
  consequenceLexicon?: ConsequenceLexicon
  consequencePolicy?: ConsequenceCommitPolicy
  entityTable?: GenericEntityTableState
  stateGraph?: UnifiedStateGraph
  onMicroStepObservation?: (observation: AtomicSurfaceObservation, microStepIndex: number) => Promise<void> | void
  checkMicroStepInterrupt?: (observation: AtomicSurfaceObservation, microStepIndex: number) => Promise<{ interrupt: boolean, reason?: string, effectTag?: string } | undefined> | { interrupt: boolean, reason?: string, effectTag?: string } | undefined
}): Promise<ClosedLoopSkillExecutionResult> {
  const { spec, driver, initialObservation, safetyPolicy } = params
  const tuning = params.tuning ?? DEFAULT_RUNTIME_TUNING
  const lexicon = params.consequenceLexicon ?? DEFAULT_COMMON_UI_LEXICON
  const consequencePolicy = params.consequencePolicy

  const buildPredCtx = (obs: AtomicSurfaceObservation): SemanticPredicateContext => ({
    observation: obs,
    currentSceneKey: obs.layerV2?.sceneKey ?? computeUnifiedSceneKey({ observation: obs }),
    baselineSurfaceHash: initialObservation.surfaceHash,
    evalState: evaluateOfflineGameState(obs),
    entityTable: params.entityTable,
    stateGraph: params.stateGraph,
  })

  const preCheck = evaluateSemanticPredicate(spec.precondition, buildPredCtx(initialObservation))
  if (!preCheck.satisfied) {
    return {
      dispatched: false,
      stopReason: 'precondition_unmet',
      terminationSatisfied: false,
      deliveredActions: [],
      actionSummary: `skill:${spec.skillId}(precondition_unmet)`,
      error: `Skill "${spec.skillId}" precondition was not satisfied.`,
      unexpectedEffects: ['skill_precondition_unmet'],
      afterObservation: initialObservation,
      evidenceRefs: [`skill:${spec.skillId}:precondition_unmet`],
    }
  }

  let currentObs = initialObservation
  const delivered: string[] = []
  const collectedUnexpectedEffects: string[] = []
  const allEvidence: string[] = [`skill:${spec.skillId}:start`]
  const interruptSet = new Set<SkillInterruptCondition>(spec.interruptOn ?? [])
  const maxSteps = Math.min(spec.maxMicroSteps ?? spec.steps.length, spec.steps.length)
  const hadDialogInitially = initialObservation.hasActiveDialog

  for (let idx = 0; idx < maxSteps; idx++) {
    const step = spec.steps[idx]!
    const partialEffects = delivered.length > 0 ? ['skill_partial_execution'] : []
    const forbiddenStep = findForbiddenPatternMatch(
      [step.nameIncludes, step.value, step.text, step.key],
      safetyPolicy.forbiddenTextPatterns,
    )
    if (forbiddenStep) {
      return {
        dispatched: delivered.length > 0,
        stopReason: 'blocked_by_policy',
        terminationSatisfied: false,
        deliveredActions: delivered,
        actionSummary: delivered.join(' -> '),
        blockedByPolicy: forbiddenStep,
        unexpectedEffects: [...collectedUnexpectedEffects, ...partialEffects, 'forbidden_control_blocked'],
        afterObservation: currentObs,
        evidenceRefs: allEvidence,
      }
    }

    const stepConseq = checkMacroStepConsequenceViolation(step, lexicon, consequencePolicy)
    if (stepConseq) {
      const tag = `consequence_blocked:${stepConseq.consequence}`
      return {
        dispatched: delivered.length > 0,
        stopReason: 'blocked_by_policy',
        terminationSatisfied: false,
        deliveredActions: delivered,
        actionSummary: delivered.join(' -> '),
        unexpectedEffects: [...collectedUnexpectedEffects, ...partialEffects, tag],
        afterObservation: currentObs,
        evidenceRefs: allEvidence,
      }
    }

    const resolved = resolveSkillStepToAction(step, currentObs.elements, currentObs.viewport)
    if (!resolved) {
      if (step.optional)
        continue
      return {
        dispatched: delivered.length > 0,
        stopReason: 'step_target_missing',
        terminationSatisfied: false,
        deliveredActions: delivered,
        actionSummary: delivered.join(' -> '),
        error: `Skill "${spec.skillId}" could not locate element for step ${idx + 1}`,
        unexpectedEffects: [...collectedUnexpectedEffects, ...partialEffects],
        afterObservation: currentObs,
        evidenceRefs: allEvidence,
      }
    }

    if (resolved.op === 'press_key') {
      const declaredKeys = (currentObs.availableKeys && currentObs.availableKeys.length > 0)
        ? currentObs.availableKeys
        : driver.capabilities?.declaredKeys
      if (
        declaredKeys
        && declaredKeys.length > 0
        && (currentObs.surfaceMode === 'pixel' || (driver.capabilities?.inputModes && driver.capabilities.inputModes.every(m => m === 'gamepad')))
      ) {
        const keyLower = resolved.key.trim().toLowerCase()
        const allowedSet = new Set(declaredKeys.map(k => k.trim().toLowerCase()))
        if (!allowedSet.has(keyLower)) {
          if (step.optional)
            continue
          return {
            dispatched: delivered.length > 0,
            stopReason: 'driver_dispatch_failed',
            terminationSatisfied: false,
            deliveredActions: delivered,
            actionSummary: delivered.join(' -> '),
            error: `Skill "${spec.skillId}" requested undeclared key "${resolved.key}".`,
            unexpectedEffects: [...collectedUnexpectedEffects, ...partialEffects, 'undeclared_skill_key'],
            afterObservation: currentObs,
            evidenceRefs: allEvidence,
          }
        }
      }
    }

    const blockedAction = actionMatchesForbiddenPattern(resolved, currentObs.elements, safetyPolicy.forbiddenTextPatterns, currentObs.viewport)
    if (blockedAction) {
      return {
        dispatched: delivered.length > 0,
        stopReason: 'blocked_by_policy',
        terminationSatisfied: false,
        deliveredActions: delivered,
        actionSummary: delivered.join(' -> '),
        blockedByPolicy: blockedAction,
        unexpectedEffects: [...collectedUnexpectedEffects, ...partialEffects, 'forbidden_control_blocked'],
        afterObservation: currentObs,
        evidenceRefs: allEvidence,
      }
    }

    const resolvedConseq = checkActionConsequenceViolation(resolved, currentObs.elements, lexicon, consequencePolicy, currentObs.viewport)
    if (resolvedConseq) {
      const tag = `consequence_blocked:${resolvedConseq.consequence}`
      return {
        dispatched: delivered.length > 0,
        stopReason: 'blocked_by_policy',
        terminationSatisfied: false,
        deliveredActions: delivered,
        actionSummary: delivered.join(' -> '),
        unexpectedEffects: [...collectedUnexpectedEffects, ...partialEffects, tag],
        afterObservation: currentObs,
        evidenceRefs: allEvidence,
      }
    }

    const prevStepHash = currentObs.surfaceHash
    const execRes = await driver.executeAction({
      action: resolved,
      forbiddenTextPatterns: safetyPolicy.forbiddenTextPatterns,
    })
    currentObs = execRes.afterObservation
    // `M13-1-R5 P0-04 B` & `M13-Int-FINAL P0-02`: Invoke `onMicroStepObservation` and `checkMicroStepInterrupt`
    // IMMEDIATELY after obtaining `afterObservation`, BEFORE `!execRes.dispatched` / `step.optional` `continue`!
    await params.onMicroStepObservation?.(currentObs, idx + 1)
    allEvidence.push(...execRes.evidenceRefs)
    if (execRes.unexpectedEffects?.length)
      collectedUnexpectedEffects.push(...execRes.unexpectedEffects)
    if (execRes.dispatched)
      delivered.push(execRes.actionSummary)

    const homeostaticAbort = await params.checkMicroStepInterrupt?.(currentObs, idx + 1)
    if (homeostaticAbort?.interrupt) {
      return {
        dispatched: delivered.length > 0,
        stopReason: 'interrupted_homeostatic_survival',
        terminationSatisfied: false,
        deliveredActions: delivered,
        actionSummary: `skill:${spec.skillId}(${delivered.join(' -> ')})`,
        unexpectedEffects: [...new Set([...collectedUnexpectedEffects, homeostaticAbort.effectTag ?? 'skill_interrupted_homeostatic_survival'])],
        afterObservation: currentObs,
        evidenceRefs: [...allEvidence, `skill:${spec.skillId}:interrupted:homeostatic_survival`],
      }
    }

    if (!execRes.dispatched) {
      if (step.optional)
        continue
      return {
        dispatched: delivered.length > 0,
        stopReason: 'driver_dispatch_failed',
        terminationSatisfied: false,
        deliveredActions: delivered,
        actionSummary: delivered.join(' -> ') || execRes.actionSummary,
        error: execRes.error ?? 'Skill micro-step dispatch failed',
        unexpectedEffects: [...new Set([...collectedUnexpectedEffects, ...partialEffects])],
        afterObservation: currentObs,
        evidenceRefs: allEvidence,
      }
    }

    const postCtx = buildPredCtx(currentObs)
    const termRes = evaluateSemanticPredicate(spec.termination, postCtx)
    if (termRes.satisfied) {
      return {
        dispatched: true,
        stopReason: 'termination_satisfied',
        terminationSatisfied: true,
        deliveredActions: delivered,
        actionSummary: `skill:${spec.skillId}(${delivered.join(' -> ')})`,
        unexpectedEffects: [...new Set(collectedUnexpectedEffects)],
        afterObservation: currentObs,
        evidenceRefs: [...allEvidence, `skill:${spec.skillId}:terminated:${termRes.evidence ?? 'ok'}`],
      }
    }

    if (spec.interruptPredicate) {
      const intPred = evaluateSemanticPredicate(spec.interruptPredicate, postCtx)
      if (intPred.satisfied) {
        return {
          dispatched: true,
          stopReason: 'interrupted_predicate',
          terminationSatisfied: false,
          deliveredActions: delivered,
          actionSummary: `skill:${spec.skillId}(${delivered.join(' -> ')})`,
          unexpectedEffects: ['skill_interrupted_predicate'],
          afterObservation: currentObs,
          evidenceRefs: allEvidence,
        }
      }
    }

    if (interruptSet.has('dialog_opened') && !hadDialogInitially && currentObs.hasActiveDialog) {
      return {
        dispatched: true,
        stopReason: 'interrupted_dialog_opened',
        terminationSatisfied: false,
        deliveredActions: delivered,
        actionSummary: `skill:${spec.skillId}(${delivered.join(' -> ')})`,
        unexpectedEffects: ['skill_interrupted_dialog_opened'],
        afterObservation: currentObs,
        evidenceRefs: allEvidence,
      }
    }

    const diffRatio = currentObs.diffFromPrevious?.pixelDiffRatio
    const stepNoChange = (diffRatio !== undefined && diffRatio < tuning.perception.pixelStaticDiff)
      || (diffRatio === undefined && currentObs.surfaceHash === prevStepHash && currentObs.diffFromPrevious?.changed === false)
    if ((step.stopOnNoVisualChange || interruptSet.has('no_visual_change')) && stepNoChange) {
      return {
        dispatched: true,
        stopReason: 'interrupted_no_visual_change',
        terminationSatisfied: false,
        deliveredActions: delivered,
        actionSummary: `skill:${spec.skillId}(${delivered.join(' -> ')})`,
        unexpectedEffects: ['macro_stopped_no_visual_change'],
        afterObservation: currentObs,
        evidenceRefs: allEvidence,
      }
    }

    if (
      (step.stopOnLargeVisualJump || interruptSet.has('large_scene_jump'))
      && diffRatio !== undefined
      && diffRatio > tuning.perception.pixelSceneCutDiff
    ) {
      return {
        dispatched: true,
        stopReason: 'interrupted_large_scene_jump',
        terminationSatisfied: false,
        deliveredActions: delivered,
        actionSummary: `skill:${spec.skillId}(${delivered.join(' -> ')})`,
        unexpectedEffects: ['macro_stopped_scene_jump'],
        afterObservation: currentObs,
        evidenceRefs: allEvidence,
      }
    }
  }

  const finalTerm = evaluateSemanticPredicate(spec.termination, buildPredCtx(currentObs))
  return {
    dispatched: delivered.length > 0,
    stopReason: finalTerm.satisfied ? 'termination_satisfied' : 'steps_exhausted',
    terminationSatisfied: finalTerm.satisfied,
    deliveredActions: delivered,
    actionSummary: `skill:${spec.skillId}(${delivered.join(' -> ')})`,
    unexpectedEffects: [],
    afterObservation: currentObs,
    evidenceRefs: allEvidence,
  }
}
