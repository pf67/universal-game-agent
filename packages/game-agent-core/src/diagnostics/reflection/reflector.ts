import type { RunPolicy } from '../../contracts/knowledge-pack'
import type { AtomicUiElement, GoalMode } from '../../contracts/surface'
import type { GenericMemoryLedgerState } from '../../memory/memory-ledger-tool'
import type { AgentModelAdapter } from '../../registry/model-registry'
import type { GenericModalPanelKind } from '../modal-state'
import type {
  MetaReflectionClassification,
  MetaReflectionVerdict,
  MetaStepEvidence,
  PresentedMemoryEntrySnapshot,
  RecommendedActionHint,
  RecoveryCandidatePlan,
  ReflectionTriggerReason,
  SemanticObservationSketch,
  StagnationPressureSnapshot,
} from './reflection-contracts'

import * as v from 'valibot'

import { resolveActionTargets } from '../../contracts/surface'
import { normalizeTextForNgrams } from './information-gain'
import { MetaReflectionVerdictSchema } from './reflection-contracts'
import {
  isCancelKeyName,
  isConfirmActionSignature,
  matchesCoolingHub,
  normalizeCanonicalKeyName,
  normalizeCoolingSignature,
} from './temporal-evidence'

export class ReflectorParseError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ReflectorParseError'
  }
}

const INTERVENTION_CLASSIFICATION_SET = new Set<MetaReflectionClassification>([
  'belief_trap_loop',
  'affordance_misgrounding',
  'navigation_oscillation',
  'resource_or_rule_deadlock',
])

function resolveExactPhaseBase64(cached: CachedStepFrames | undefined, phase: 'before' | 'after'): string | undefined {
  const b64 = phase === 'before' ? cached?.beforeBase64 : cached?.afterBase64
  return b64 && b64.length > 0 ? b64 : undefined
}

function finalizeAttachedFilmstripFrames(rawSelections: readonly FilmstripFrameSelection[]): FilmstripFrameSelection[] {
  return rawSelections
    .filter(item => Boolean(item.imageBase64 && item.imageBase64.length > 0))
    .slice(0, 4)
    .map((item, idx) => ({
      ...item,
      slotLabel: `F${idx + 1}`,
    }))
}

export interface CachedStepFrames {
  stepIndex: number
  timelineEpoch: number
  beforeBase64?: string
  afterBase64?: string
  beforePath?: string
  afterPath?: string
}

export interface FilmstripFrameSelection {
  slotLabel: string
  stepIndex: number
  phase: 'before' | 'after'
  caption: string
  imageBase64?: string
}

/**
 * Selects up to 4 anti-aliased Temporal Filmstrip frames:
 * - Causal Cycle Mode: when `causalLoopFrames` is available (`hub -> feedback -> return -> current`),
 *   picks `[before(hub), after(feedback), after(return), after(current)]` so periodic 2-step or 3-step
 *   loops expose BOTH phases (hub focus + rejection feedback) rather than aliasing onto one screen!
 * - Coprime Non-Equidistant Mode: otherwise samples `[t - 17, t - 8, t - 1, t]` (gaps `9, 7, 1`,
 *   coprime to all `p in 2..8`), backfilling from `[t - 11, t - 5, t - 3, t - 2]` on shorter prefixes.
 */
export function selectTemporalFilmstripFrames(params: {
  ringBuffer: readonly MetaStepEvidence[]
  frameCache: ReadonlyMap<number, CachedStepFrames>
  timelineEpoch: number
  currentStep: number
  pressure: StagnationPressureSnapshot
}): FilmstripFrameSelection[] {
  const epochEvs = params.ringBuffer.filter(ev => ev.timelineEpoch === params.timelineEpoch)
  if (epochEvs.length === 0)
    return []

  const evByStep = new Map<number, MetaStepEvidence>()
  for (const ev of epochEvs)
    evByStep.set(ev.stepIndex, ev)

  const selections: FilmstripFrameSelection[] = []
  const causal = params.pressure.causalLoopFrames

  if (
    causal
    && evByStep.has(causal.hubStep)
    && evByStep.has(causal.feedbackStep)
    && evByStep.has(causal.returnStep)
  ) {
    const hubEv = evByStep.get(causal.hubStep)!
    const fbEv = evByStep.get(causal.feedbackStep)!
    const retEv = evByStep.get(causal.returnStep)!
    const curEv = evByStep.get(params.currentStep) ?? epochEvs.at(-1)!

    const rawSpecs: Array<{ step: number, phase: 'before' | 'after', desc: string }> = [
      {
        step: hubEv.stepIndex,
        phase: 'before',
        desc: `Decision hub before "${hubEv.expectation.actionSignature}" (focus=${hubEv.before.focusedTarget ?? 'none'})`,
      },
      {
        step: fbEv.stepIndex,
        phase: 'after',
        desc: `Immediate post-action response (${fbEv.outcome.summaryTag})`,
      },
      {
        step: retEv.stepIndex,
        phase: 'after',
        desc: `Post-dismissal state returning to hub (focus=${retEv.after.focusedTarget ?? 'none'})`,
      },
      {
        step: curEv.stepIndex,
        phase: 'after',
        desc: `Latest observed state at step ${curEv.stepIndex}`,
      },
    ]

    const seenKey = new Set<string>()
    for (const spec of rawSpecs) {
      const dedupKey = `${spec.step}:${spec.phase}`
      if (seenKey.has(dedupKey))
        continue
      seenKey.add(dedupKey)
      const cached = params.frameCache.get(spec.step)
      const exactImage = resolveExactPhaseBase64(cached, spec.phase)
      if (!exactImage)
        continue
      selections.push({
        slotLabel: `F${selections.length + 1}`,
        stepIndex: spec.step,
        phase: spec.phase,
        caption: spec.desc,
        imageBase64: exactImage,
      })
    }
    if (selections.length === 3) {
      // `M8.1-3` + `R1-10`: When `returnStep === currentStep` deduplicated Causal Cycle Mode to 3 frames,
      // prepend 1 earlier coprime historical context frame WITH a verified exact-phase image so all 4 attached
      // filmstrip slots align 1:1 with `imagesBase64` and `filmstripSteps`!
      const minCausalStep = Math.min(...selections.map(s => s.stepIndex))
      const earlierEvsWithImage = epochEvs.filter(e =>
        e.stepIndex < minCausalStep && Boolean(resolveExactPhaseBase64(params.frameCache.get(e.stepIndex), 'after')),
      )
      if (earlierEvsWithImage.length > 0) {
        const preferredTargets = [
          params.currentStep - 17,
          params.currentStep - 8,
          params.currentStep - 11,
          params.currentStep - 5,
          earlierEvsWithImage[0]!.stepIndex,
        ]
        let chosenEarlier: MetaStepEvidence | undefined
        for (const targetStep of preferredTargets) {
          let bestCandidate: MetaStepEvidence | undefined
          let bestDist = Number.POSITIVE_INFINITY
          for (const ev of earlierEvsWithImage) {
            const dist = Math.abs(ev.stepIndex - targetStep)
            if (dist < bestDist) {
              bestDist = dist
              bestCandidate = ev
            }
          }
          if (bestCandidate && bestDist <= 3) {
            chosenEarlier = bestCandidate
            break
          }
        }
        chosenEarlier = chosenEarlier ?? earlierEvsWithImage[0]!
        const cached = params.frameCache.get(chosenEarlier.stepIndex)
        const exactEarlierImg = resolveExactPhaseBase64(cached, 'after')
        if (exactEarlierImg) {
          selections.unshift({
            slotLabel: 'F1',
            stepIndex: chosenEarlier.stepIndex,
            phase: 'after',
            caption: `Earlier context at step ${chosenEarlier.stepIndex} after "${chosenEarlier.expectation.actionSignature}" (${chosenEarlier.outcome.summaryTag})`,
            imageBase64: exactEarlierImg,
          })
        }
      }
    }
    const causalAttached = finalizeAttachedFilmstripFrames(selections)
    if (causalAttached.length >= 3)
      return causalAttached
  }

  // Coprime non-equidistant mode: primary offsets `[17, 8, 1, 0]`, backfill `[11, 5, 3, 2]`
  // Only select steps with an actual exact-phase `afterBase64` screenshot (`R1-10`).
  const availableSteps = epochEvs
    .map(e => e.stepIndex)
    .filter(stepIdx => Boolean(resolveExactPhaseBase64(params.frameCache.get(stepIdx), 'after')))
  if (availableSteps.length === 0)
    return []
  const availableStepSet = new Set(availableSteps)
  const minStep = availableSteps[0]!
  const t = params.currentStep
  const candidateOffsets = [17, 8, 1, 0, 11, 5, 3, 2, 14, 6, 4]
  const chosenSteps = new Set<number>()
  if (availableStepSet.has(t))
    chosenSteps.add(t)

  for (const offset of candidateOffsets) {
    if (chosenSteps.size >= 4)
      break
    const target = Math.max(minStep, t - offset)
    let snapped: number | undefined
    if (availableStepSet.has(target)) {
      snapped = target
    }
    else {
      for (const s of availableSteps) {
        if (Math.abs(s - target) <= 1 && !chosenSteps.has(s)) {
          snapped = s
          break
        }
      }
    }
    if (snapped !== undefined)
      chosenSteps.add(snapped)
  }

  // Ensure oldest step in window is included if we still have < 4 and enough distinct steps exist
  for (const s of availableSteps) {
    if (chosenSteps.size >= 4)
      break
    chosenSteps.add(s)
  }

  const ordered = [...chosenSteps].sort((a, b) => a - b).slice(-4)
  return finalizeAttachedFilmstripFrames(ordered.map((stepIdx, idx) => {
    const ev = evByStep.get(stepIdx)
    const cached = params.frameCache.get(stepIdx)
    return {
      slotLabel: `F${idx + 1}`,
      stepIndex: stepIdx,
      phase: 'after' as const,
      caption: ev
        ? `Step ${stepIdx} after "${ev.expectation.actionSignature}" -> ${ev.outcome.summaryTag}`
        : `Step ${stepIdx} snapshot`,
      imageBase64: resolveExactPhaseBase64(cached, 'after'),
    }
  }))
}

export function enumerateSafeRecoveryPlans(params: {
  latestSketch: SemanticObservationSketch
  recentHubSketch?: SemanticObservationSketch
  originActionSignature?: string
  runPolicy: RunPolicy
  hasSavedCheckpoints: boolean
  goalMode: GoalMode
  modalPanelKind?: GenericModalPanelKind
}): RecoveryCandidatePlan[] {
  const plans: RecoveryCandidatePlan[] = []
  const hubRef = params.latestSketch.interactionRole === 'decision_hub'
    ? params.latestSketch
    : (params.recentHubSketch ?? params.latestSketch)
  const keyAliasMap = new Map<string, string>()
  for (const rawK of hubRef.availableKeys) {
    const canon = normalizeCanonicalKeyName(rawK)
    if (!keyAliasMap.has(canon))
      keyAliasMap.set(canon, rawK)
  }
  const dirKeys = ['up', 'down', 'left', 'right']
    .filter(k => keyAliasMap.has(k))
    .map(k => keyAliasMap.get(k)!)
  const hasDomModalOptions = hubRef.hasModalOrPrompt && hubRef.enabledControlCount >= 2

  const pushAlternativeControlPlan = () => {
    if (hubRef.optionLabels.length >= 2 || hubRef.enabledControlCount >= 2) {
      const altOptions = hubRef.optionLabels
        .filter((opt) => {
          if (opt === hubRef.focusedTarget)
            return false
          if (
            params.originActionSignature
            && (
              areCoolingSignaturesEquivalent(`click:${opt}`, params.originActionSignature)
              || areCoolingSignaturesEquivalent(`select:${opt}`, params.originActionSignature)
            )
          ) {
            return false
          }
          return true
        })
        .slice(0, 5)
      plans.push({
        planId: 'plan-select-alternative-control',
        kind: 'select_alternative_control',
        label: 'Select a different enabled menu option or control',
        description: altOptions.length > 0
          ? `Switch to an alternative enabled option (${altOptions.join(', ')}) instead of repeating the blocked choice.`
          : 'Select an alternative enabled UI control in the active container instead of repeating the blocked target.',
        suggestedActions: altOptions.map(opt => `select:${opt}`),
      })
    }
  }

  const pushShiftFocusPlan = () => {
    if (dirKeys.length > 0 && (hubRef.interactionRole === 'decision_hub' || Boolean(hubRef.focusedTarget))) {
      plans.push({
        planId: 'plan-shift-focus-direction',
        kind: 'shift_focus_direction',
        label: 'Move cursor focus away from rejected option',
        description: `Use directional input (${dirKeys.join('/')}) at the decision hub to move focus off "${hubRef.focusedTarget ?? 'current option'}" before confirming an alternative option.`,
        suggestedActions: dirKeys.map(k => `press_key:${k}`),
      })
    }
  }

  if (hasDomModalOptions) {
    pushAlternativeControlPlan()
    pushShiftFocusPlan()
  }
  else {
    pushShiftFocusPlan()
    pushAlternativeControlPlan()
  }

  const cancelRawKey = hubRef.availableKeys.find(k => isCancelKeyName(k))
  if (params.modalPanelKind !== 'forced_submission_modal') {
    plans.push({
      planId: 'plan-inspect-or-backtrack',
      kind: 'inspect_or_backtrack',
      label: 'Back out of sub-menu or probe orthogonal direction/affordance',
      description: 'Exit or cancel out of the current sub-layer, or explore an untried spatial direction / secondary UI tab to gather missing prerequisites.',
      suggestedActions: cancelRawKey ? [`press_key:${cancelRawKey}`, ...dirKeys.map(k => `press_key:${k}`)] : ['backtrack_or_probe'],
    })
  }

  plans.push({
    planId: 'plan-replan-objective',
    kind: 'replan_objective',
    label: 'Revise tactical hypothesis under observed rule constraint',
    description: `Record the observed rule constraint and pursue an alternative tactical subgoal (${params.goalMode} mode).`,
    suggestedActions: ['replan_subgoal'],
  })

  if (params.runPolicy.checkpoint !== 'forbidden' && params.hasSavedCheckpoints) {
    plans.push({
      planId: 'plan-restore-checkpoint',
      kind: 'restore_checkpoint',
      label: 'Restore saved checkpoint to escape irreversible branch',
      description: 'Invoke session.restore on a saved checkpoint if the current state is an unrecoverable deadlock.',
      suggestedActions: ['session.restore'],
    })
  }

  return plans
}

export interface MetaReflectorSnapshotInput {
  requestId: string
  sessionId: string
  gameId: string
  goal: string
  goalMode: GoalMode
  timelineEpoch: number
  memoryRevisionAtRequest: number
  requestedAtStep: number
  triggerReason: ReflectionTriggerReason
  pressure: StagnationPressureSnapshot
  recentEvidences: MetaStepEvidence[]
  memoryLedgerSnapshot: GenericMemoryLedgerState
  presentedEntries?: Record<string, PresentedMemoryEntrySnapshot>
  originHubSketch?: SemanticObservationSketch
  originElements?: readonly AtomicUiElement[]
  originActionSignature?: string
  viewport?: { width: number, height: number }
  modalPanelKind?: GenericModalPanelKind
  candidatePlans: RecoveryCandidatePlan[]
  filmstrip: FilmstripFrameSelection[]
}

const VALID_COOLING_SIG_PREFIXES = [
  'press_key:',
  'click:',
  'select:',
  'type:',
  'scroll:',
  'hover:',
  'drag:',
  'macro:',
] as const

const RECOMMENDED_HINT_KINDS = new Set(['press_key', 'click_element', 'click_pixel', 'click_norm1000'])

export function isCanonicalCoolingSignatureMorphology(normSig: string): boolean {
  if (!normSig)
    return false
  if (normSig === 'wait')
    return true
  for (const prefix of VALID_COOLING_SIG_PREFIXES) {
    if (normSig.startsWith(prefix) && normSig.length > prefix.length)
      return true
  }
  return false
}

function parseCoolingXyCoordinates(normSig: string): { x: number, y: number } | undefined {
  const m = /^click:xy\((-?\d+),(-?\d+)\)$/i.exec(normSig)
  if (!m)
    return undefined
  return { x: Number(m[1]), y: Number(m[2]) }
}

function stripFocusSuffixIfPresent(normSig: string): { base: string, focus?: string } {
  const idx = normSig.indexOf('@focus:')
  if (idx < 0)
    return { base: normSig }
  return {
    base: normSig.slice(0, idx),
    focus: normSig.slice(idx + 7),
  }
}

/**
 * Cooling signature equivalence predicate (`M8.3-1` + `M8.3.1 P1-01/P2-01`):
 * - Normalizes via `normalizeCoolingSignature`;
 * - Matches `click:xy(x1,y1)` vs `click:xy(x2,y2)` within `<= 24px` Euclidean bucket tolerance
 *   (matching `doesActionMatchCooledSignature` in `recovery-arbitration.ts`);
 * - Matches confirm-key aliases (`press_key:a`, `press_key:enter`, `press_key:space`, `press_key:z`)
 *   when neither conflicts on `@focus:...` (`P1-01`);
 * - Matches `press_key:k` vs `press_key:k@focus:...` when one side omits `@focus:`, while keeping
 *   distinct explicit `@focus:a` vs `@focus:b` separate.
 */
export function areCoolingSignaturesEquivalent(rawA: string, rawB: string): boolean {
  const normA = normalizeCoolingSignature(rawA)
  const normB = normalizeCoolingSignature(rawB)
  if (!normA || !normB)
    return false
  if (normA === normB)
    return true

  const xyA = parseCoolingXyCoordinates(normA)
  const xyB = parseCoolingXyCoordinates(normB)
  if (xyA && xyB)
    return Math.hypot(xyA.x - xyB.x, xyA.y - xyB.y) <= 24

  const partsA = stripFocusSuffixIfPresent(normA)
  const partsB = stripFocusSuffixIfPresent(normB)
  if (partsA.base === partsB.base && (!partsA.focus || !partsB.focus))
    return true

  if (
    isConfirmActionSignature(partsA.base)
    && isConfirmActionSignature(partsB.base)
    && (!partsA.focus || !partsB.focus || partsA.focus === partsB.focus)
  ) {
    return true
  }

  return false
}

export function isNonProgressStepEvidence(ev: MetaStepEvidence): boolean {
  if (ev.outcome.netProgress === 'verified')
    return false
  // `P1-02`: Genuine state-changing cursor focus shifts, spatial moves, or accepted transitions
  // (`expectationStatus === 'satisfied'` + `'accepted' | 'advanced'`) are NEVER non-progress traps!
  if (
    ev.outcome.expectationStatus === 'satisfied'
    && (ev.outcome.outcomeTag === 'accepted' || ev.outcome.outcomeTag === 'advanced')
  ) {
    return false
  }
  // Successful dismissal of a modal/dialogue feedback popup is never a failed action to cool
  if (ev.expectation.intent === 'dismiss_feedback' && ev.uiChanged && ev.outcome.expectationStatus === 'satisfied')
    return false
  return (
    !ev.uiChanged
    || ev.outcome.expectationStatus === 'contradicted'
    || ev.outcome.outcomeTag === 'no_effect'
    || ev.outcome.outcomeTag === 'rejected'
    || ev.outcome.outcomeTag === 'returned_to_hub'
    || ev.outcome.outcomeTag === 'pending'
  )
}

function doesEvidenceMatchOriginContext(
  evBefore: SemanticObservationSketch,
  originHubSketch: SemanticObservationSketch,
): boolean {
  return matchesCoolingHub(evBefore, {
    decisionHubId: originHubSketch.decisionHubId,
    hubSceneKey: originHubSketch.sceneKey,
    hubPlaceId: originHubSketch.placeId,
    hubOptionLabels: originHubSketch.optionLabels,
    hubAffordanceSignature: originHubSketch.affordanceSignature,
    hubVisualClusterKey: originHubSketch.visualClusterKey,
    hubPhash: originHubSketch.pHash,
  })
}

/**
 * Validates and deterministically converts `RecommendedActionHint` (`M8.3-2` + `M8.3.1 P2-02/P2-03`):
 * - `click_norm1000` (`[0..1000]`) -> `click_pixel` in raw client viewport coordinates (requires integer `viewport`);
 * - `click_pixel` -> strictly requires a valid integer `viewport` and raw coordinates inside `[0..w-1]x[0..h-1]`
 *   (fail-closed: never implicitly rescales out-of-bounds pixels as `norm1000` or passes unverified coordinates without viewport);
 * - `press_key` -> strictly requires non-empty `availableKeys` and canonical match against declared keys (fail-closed);
 * - `click_element` -> requires non-empty `label`.
 */
export function sanitizeRecommendedActionHint(params: {
  hint?: RecommendedActionHint
  viewport?: { width: number, height: number }
  availableKeys?: readonly string[]
}): RecommendedActionHint | undefined {
  const { hint, viewport, availableKeys } = params
  if (!hint)
    return undefined

  const hasValidViewport = Boolean(
    viewport
    && Number.isInteger(viewport.width)
    && Number.isInteger(viewport.height)
    && viewport.width > 2
    && viewport.height > 2,
  )
  const w = hasValidViewport ? viewport!.width : 0
  const h = hasValidViewport ? viewport!.height : 0
  const cleanLabel = hint.label?.trim() || undefined

  if (hint.kind === 'click_norm1000') {
    if (
      !hasValidViewport
      || typeof hint.x !== 'number'
      || !Number.isFinite(hint.x)
      || typeof hint.y !== 'number'
      || !Number.isFinite(hint.y)
      || hint.x < 0
      || hint.x > 1000
      || hint.y < 0
      || hint.y > 1000
    ) {
      return undefined
    }
    const px = Math.min(w - 2, Math.max(1, Math.round((hint.x / 1000) * w)))
    const py = Math.min(h - 2, Math.max(1, Math.round((hint.y / 1000) * h)))
    return {
      kind: 'click_pixel',
      x: px,
      y: py,
      ...(cleanLabel ? { label: cleanLabel } : {}),
    }
  }

  if (hint.kind === 'click_pixel') {
    if (
      !hasValidViewport
      || typeof hint.x !== 'number'
      || !Number.isFinite(hint.x)
      || typeof hint.y !== 'number'
      || !Number.isFinite(hint.y)
      || hint.x < 0
      || hint.x >= w
      || hint.y < 0
      || hint.y >= h
    ) {
      return undefined
    }
    const rx = Math.round(hint.x)
    const ry = Math.round(hint.y)
    if (rx < 0 || rx >= w || ry < 0 || ry >= h)
      return undefined
    return {
      kind: 'click_pixel',
      x: rx,
      y: ry,
      ...(cleanLabel ? { label: cleanLabel } : {}),
    }
  }

  if (hint.kind === 'press_key') {
    const rawKey = hint.key?.trim()
    if (!rawKey || !availableKeys || availableKeys.length === 0)
      return undefined
    const targetCanon = normalizeCanonicalKeyName(rawKey)
    if (!targetCanon)
      return undefined
    const matchedDeclared = availableKeys.find(k => normalizeCanonicalKeyName(k) === targetCanon)
    if (!matchedDeclared)
      return undefined
    return {
      kind: 'press_key',
      key: matchedDeclared,
    }
  }

  if (hint.kind === 'click_element') {
    if (!cleanLabel)
      return undefined
    return {
      kind: 'click_element',
      label: cleanLabel,
    }
  }

  return undefined
}

const TRAILING_VERIFIED_ANCHOR_RE = /(?:\s*\[Verified (?:Target|Key): [^\]]+\])+\s*$/u

/**
 * Appends `[Verified Target: ...]` or `[Verified Key: ...]` idempotently while respecting Valibot
 * schema length budgets (`320` for `counterBeliefRule.summary`, `400` for `recoveryHypothesis` — `P1-03`).
 */
export function appendAnchorWithinBudget(
  baseText: string,
  anchor: string | undefined,
  maxLen: number,
): string {
  const stripped = baseText.trim().replace(TRAILING_VERIFIED_ANCHOR_RE, '').trimEnd()
  if (!anchor)
    return stripped.slice(0, maxLen)
  const cleanAnchor = anchor.trim()
  if (!cleanAnchor)
    return stripped.slice(0, maxLen)
  if (stripped.includes(cleanAnchor))
    return stripped.slice(0, maxLen)
  if (cleanAnchor.length >= maxLen)
    return cleanAnchor.slice(0, maxLen)
  if (!stripped)
    return cleanAnchor
  const maxHeadLen = maxLen - cleanAnchor.length - 1
  if (maxHeadLen <= 0)
    return cleanAnchor
  const head = stripped.slice(0, maxHeadLen).trimEnd()
  return head ? `${head} ${cleanAnchor}` : cleanAnchor
}

export function formatRecommendedActionAnchor(
  hint?: RecommendedActionHint,
  viewport?: { width: number, height: number },
): string | undefined {
  if (!hint)
    return undefined
  if (hint.kind === 'click_pixel' && typeof hint.x === 'number' && typeof hint.y === 'number') {
    if (viewport && Number.isInteger(viewport.width) && Number.isInteger(viewport.height) && viewport.width > 2 && viewport.height > 2) {
      return `[Verified Target: click (${hint.x}, ${hint.y}) in ${viewport.width}x${viewport.height} px]`
    }
    return `[Verified Target: click (${hint.x}, ${hint.y}) px]`
  }
  if (hint.kind === 'press_key' && hint.key)
    return `[Verified Key: press_key ${hint.key}]`
  return undefined
}

export function deriveSignaturesFromRecommendedActionHint(
  hint?: RecommendedActionHint,
  context?: {
    originElements?: readonly AtomicUiElement[]
    viewport?: { width: number, height: number }
  },
): string[] {
  if (!hint)
    return []
  if (hint.kind === 'press_key' && hint.key)
    return [normalizeCoolingSignature(`press_key:${hint.key}`)].filter(Boolean)
  if (hint.kind === 'click_element' && hint.label) {
    const out = [
      normalizeCoolingSignature(`click:${hint.label}`),
      normalizeCoolingSignature(`select:${hint.label}`),
    ]
    if (context?.originElements?.length) {
      const normLabel = normalizeTextForNgrams(hint.label)
      const lowerLabel = hint.label.trim().toLowerCase()
      for (const el of context.originElements) {
        if (el.disabled || el.tag === 'canvas')
          continue
        const elName = (el.name || '').trim()
        const elRef = (el.ref || '').trim()
        const matchesEl = (normLabel && normalizeTextForNgrams(elName) === normLabel)
          || elName.toLowerCase() === lowerLabel
          || elRef.toLowerCase() === lowerLabel
        if (matchesEl && el.bbox && el.bbox.width > 0 && el.bbox.height > 0) {
          const cx = Math.round(el.bbox.x + el.bbox.width / 2)
          const cy = Math.round(el.bbox.y + el.bbox.height / 2)
          out.push(`click:xy(${cx},${cy})`)
          out.push(`click:xy(${Math.round(cx / 32) * 32},${Math.round(cy / 32) * 32})`)
        }
      }
    }
    return [...new Set(out.filter(Boolean))]
  }
  if (hint.kind === 'click_pixel' && typeof hint.x === 'number' && typeof hint.y === 'number') {
    const bx = Math.round(hint.x / 32) * 32
    const by = Math.round(hint.y / 32) * 32
    const out = [
      `click:xy(${hint.x},${hint.y})`,
      `click:xy(${bx},${by})`,
    ]
    if (hint.label) {
      out.push(normalizeCoolingSignature(`click:${hint.label}`))
      out.push(normalizeCoolingSignature(`select:${hint.label}`))
    }
    // `P1-01`: Resolve DOM / UI elements hit at `(hint.x, hint.y)` so pixel-recommended buttons
    // also exclude their semantic `click:<label>` / `select:<label>` cooling signatures!
    if (context?.originElements?.length) {
      const hitElements = resolveActionTargets(
        { op: 'click', x: hint.x, y: hint.y },
        context.originElements,
        context.viewport,
      )
      for (const el of hitElements) {
        if (el.disabled || el.tag === 'canvas' || el.tag === 'canvas-ocr' || el.source === 'ocr')
          continue
        const label = (el.name || el.ref).trim()
        if (label) {
          out.push(normalizeCoolingSignature(`click:${label}`))
          out.push(normalizeCoolingSignature(`select:${label}`))
        }
      }
    }
    return [...new Set(out.filter(Boolean))]
  }
  return []
}

export function buildExcludedRecommendedSignatures(params: {
  recommendedActionHint?: RecommendedActionHint
  selectedPlan?: RecoveryCandidatePlan
  recentEvidences: readonly MetaStepEvidence[]
  originActionSignature?: string
  originHubSketch?: SemanticObservationSketch
  originElements?: readonly AtomicUiElement[]
  viewport?: { width: number, height: number }
  timelineEpoch?: number
}): string[] {
  const excluded: string[] = [
    ...deriveSignaturesFromRecommendedActionHint(params.recommendedActionHint, {
      originElements: params.originElements,
      viewport: params.viewport,
    }),
  ]

  if (params.selectedPlan?.suggestedActions?.length) {
    const epochEvs = params.timelineEpoch === undefined
      ? params.recentEvidences
      : params.recentEvidences.filter(ev => ev.timelineEpoch === params.timelineEpoch)
    const recentWindow = epochEvs.slice(-16)
    const sameHubWindow = params.originHubSketch
      ? recentWindow.filter(ev => doesEvidenceMatchOriginContext(ev.before, params.originHubSketch!))
      : recentWindow
    const nonProgressEvs = sameHubWindow.filter(isNonProgressStepEvidence)

    for (const rawSuggested of params.selectedPlan.suggestedActions) {
      const candidates = [rawSuggested]
      if (rawSuggested.toLowerCase().startsWith('select:')) {
        const optLabel = rawSuggested.slice('select:'.length).trim()
        if (optLabel)
          candidates.push(`click:${optLabel}`)
      }
      for (const cand of candidates) {
        const norm = normalizeCoolingSignature(cand)
        if (!isCanonicalCoolingSignatureMorphology(norm))
          continue
        if (params.originActionSignature && areCoolingSignaturesEquivalent(norm, params.originActionSignature))
          continue
        // Only treat auto-generated plan actions with ZERO non-progress hits at this hub as untried escape recommendations
        const nonProgHits = nonProgressEvs.filter(ev =>
          areCoolingSignaturesEquivalent(norm, ev.expectation.actionSignature),
        ).length
        if (nonProgHits === 0)
          excluded.push(norm)
      }
    }
  }

  return [...new Set(excluded)]
}

/**
 * Empirically grounds `cooledTargetHint` against the recent 16-step same-hub causal evidence window (`M8.3-1` + `M8.3.1 P1-02/P2-01`):
 * - Scopes `recentEvidences` to matching `timelineEpoch` and `originHubSketch` (when provided) so cross-room/cross-hub
 *   history never inflates cooling counts;
 * - Rejects free-form prose, invalid action morphologies, and any action matching `excludedRecommendedSignatures`;
 * - Requires the individual winning canonical `ev.expectation.actionSignature` ITSELF to reach `bestCount >= minRequired`
 *   (`minRequired = 2` when `sameHubWindow.length >= 2`, `1` when `sameHubWindow.length === 1`, strip when `0`),
 *   preventing two distinct 1-hit coordinate buckets from summing across `totalMatches`;
 * - Retains `focusedTarget` only when it matches at least 1 same-hub non-progress step's `ev.before.focusedTarget`.
 */
export function resolveEmpiricallyGroundedCooledTarget(params: {
  hinted?: { focusedTarget?: string, actionSignature?: string }
  recentEvidences: readonly MetaStepEvidence[]
  excludedRecommendedSignatures?: readonly string[]
  originHubSketch?: SemanticObservationSketch
  timelineEpoch?: number
}): { focusedTarget?: string, actionSignature?: string } {
  const { hinted, recentEvidences, excludedRecommendedSignatures = [] } = params
  if (!hinted || (!hinted.focusedTarget && !hinted.actionSignature))
    return {}

  const epochEvs = params.timelineEpoch === undefined
    ? recentEvidences
    : recentEvidences.filter(ev => ev.timelineEpoch === params.timelineEpoch)
  const recentWindow = epochEvs.slice(-16)
  if (recentWindow.length === 0)
    return {}

  const sameHubWindow = params.originHubSketch
    ? recentWindow.filter(ev => doesEvidenceMatchOriginContext(ev.before, params.originHubSketch!))
    : recentWindow
  if (sameHubWindow.length === 0)
    return {}

  const nonProgressEvs = sameHubWindow.filter(isNonProgressStepEvidence)
  if (nonProgressEvs.length === 0)
    return {}

  const minRequired = sameHubWindow.length >= 2 ? 2 : 1

  let groundedActionSignature: string | undefined
  if (hinted.actionSignature) {
    const normHint = normalizeCoolingSignature(hinted.actionSignature)
    const isExcluded = excludedRecommendedSignatures.some(ex => areCoolingSignaturesEquivalent(normHint, ex))
    if (isCanonicalCoolingSignatureMorphology(normHint) && !isExcluded) {
      const freqByStandardSig = new Map<string, number>()
      for (const ev of nonProgressEvs) {
        const evSig = ev.expectation.actionSignature
        if (areCoolingSignaturesEquivalent(normHint, evSig))
          freqByStandardSig.set(evSig, (freqByStandardSig.get(evSig) ?? 0) + 1)
      }
      if (freqByStandardSig.size > 0) {
        let bestSig = normHint
        let bestCount = -1
        for (const [stdSig, cnt] of freqByStandardSig.entries()) {
          if (cnt > bestCount) {
            bestCount = cnt
            bestSig = stdSig
          }
        }
        if (
          bestCount >= minRequired
          && !excludedRecommendedSignatures.some(ex => areCoolingSignaturesEquivalent(bestSig, ex))
        ) {
          groundedActionSignature = bestSig
        }
      }
    }
  }

  let groundedFocusedTarget: string | undefined
  if (hinted.focusedTarget) {
    const normHintFocus = normalizeTextForNgrams(hinted.focusedTarget)
    if (normHintFocus) {
      const matchedEv = [...nonProgressEvs]
        .reverse()
        .find(ev => ev.before.focusedTarget && normalizeTextForNgrams(ev.before.focusedTarget) === normHintFocus)
      if (matchedEv?.before.focusedTarget)
        groundedFocusedTarget = matchedEv.before.focusedTarget
    }
  }

  return {
    ...(groundedFocusedTarget ? { focusedTarget: groundedFocusedTarget } : {}),
    ...(groundedActionSignature ? { actionSignature: groundedActionSignature } : {}),
  }
}

export function extractPresentedMemoryEntries(
  ledger: GenericMemoryLedgerState,
): Record<string, PresentedMemoryEntrySnapshot> {
  const entries: Record<string, PresentedMemoryEntrySnapshot> = {}
  const factEntries = Object.values(ledger.facts).slice(-16)
  const ruleEntries = Object.values(ledger.rules).slice(-8)
  for (const f of factEntries) {
    entries[`fact:${f.key}`] = {
      kind: 'fact',
      key: f.key,
      scope: f.scope,
      sceneKey: f.sceneKey,
      text: f.fact,
      versionTag: `fact:${f.scope}:${f.sceneKey ?? ''}:s${f.stepIndex}:${f.updatedAt}:${f.fact}`,
    }
  }
  for (const r of ruleEntries) {
    entries[`rule:${r.ruleId}`] = {
      kind: 'rule',
      key: r.ruleId,
      scope: 'rule',
      text: `${r.title} — ${r.summary}`,
      versionTag: `rule:${r.learnedAt}:v${r.verifiedCount ?? 0}:${r.title}:${r.summary}`,
    }
  }
  return entries
}

export function buildMetaReflectorPrompt(input: MetaReflectorSnapshotInput): {
  system: string
  user: string
  imagesBase64: string[]
} {
  const system = [
    'You are the Meta-Reflection Supervisor for a domain-agnostic interactive agent runtime.',
    'Your role is strictly meta-cognitive diagnosis over temporal evidence: audit whether the executor is making genuine progress, progressing slowly through legitimate dialogue/waiting/traversal, or trapped in a falsified belief / repetitive UI loop.',
    'CRITICAL GUARDRAILS:',
    '1. Check FIRST for healthy linear reading/story advancement (high textNovelty across consecutive steps), legitimate asynchronous waiting, or long spatial traversal. Never disrupt genuine reading or genuine slow progress!',
    '2. If the evidence is ambiguous or insufficient, output `"classification": "insufficient_evidence"`.',
    '3. When a specific decision-hub branch or strategy memory fact is repeatedly contradicted by immediate UI feedback or keeps bouncing back to the exact same hub/focus with zero net progress, classify as `"belief_trap_loop"` (or `"affordance_misgrounding"` / `"navigation_oscillation"` / `"resource_or_rule_deadlock"`), list ONLY exact keys from Tracked Memory Facts / Learned Rules in `retractMemoryKeys` that reinforce the falsified strategy, provide a concise factual `counterBeliefRule`, and choose `selectedPlanId` from `Candidate Recovery Plans`.',
    '4. POLARITY & COORDINATE GROUNDING: `cooledTargetHint.actionSignature` MUST ONLY name an ALREADY-EXECUTED repeated non-progress/failing action signature from `Recent 16-Step Causal Evidence` that needs to be temporarily blocked/cooled — NEVER put your recommended new escape action or natural-language prose in `cooledTargetHint`! Put your concrete recommended escape action in `recommendedActionHint` (`press_key` from `Declared Available Keys`, `click_element` by visible control label, `click_pixel` in raw viewport pixels, or `click_norm1000` if estimating in 0..1000 normalized image space). Note that `click:xy(bx,by)` in evidence is a 32px bucket center; check `uiChanged=true/false` on each step to distinguish clicks that actually changed the screen from dead-zone clicks.',
    '5. Respond with a single JSON object matching the schema below (no extra markdown outside JSON):',
    '{"classification":"healthy_progress|genuine_slow_progress|belief_trap_loop|affordance_misgrounding|navigation_oscillation|resource_or_rule_deadlock|insufficient_evidence","confidence":0.0,"diagnosisSummary":"...","falsifiedBeliefSummary":"optional","retractMemoryKeys":["exact_key"],"counterBeliefRule":{"title":"...","summary":"...","scope":"general"},"cooledTargetHint":{"focusedTarget":"optional","actionSignature":"optional_failed_sig_only"},"recommendedActionHint":{"kind":"press_key|click_element|click_pixel|click_norm1000","key":"optional","label":"optional","x":0,"y":0},"selectedPlanId":"plan-...","recoveryHypothesis":"...","evidenceStepIndices":[1,2]}',
  ].join('\n')

  const winLines = input.pressure.windows.map(w =>
    `- W=${w.windowSize} (n=${w.sampleCount}): score=${w.windowScore.toFixed(2)}, edgeRecurrence=${w.edgeRecurrence.toFixed(2)}${w.detectedPeriod ? ` (period=${w.detectedPeriod})` : ''}, textGain=${w.textGain.toFixed(2)}, visualK_eff=${w.effectiveVisualClusters.toFixed(2)}, domAction=${w.dominantActionRatio.toFixed(2)}, beliefConc=${w.beliefConcentration.toFixed(2)}, falsification=${w.falsificationRate.toFixed(2)}`,
  )

  const traceLines = input.recentEvidences.slice(-16).map((ev) => {
    const snippet = ev.after.reliableText.replace(/\s+/g, ' ').slice(0, 110)
    return `- s${ev.stepIndex}: [${ev.before.interactionRole}${ev.before.focusedTarget ? ` focus="${ev.before.focusedTarget}"` : ''}] --(${ev.expectation.actionSignature})--> [${ev.after.interactionRole}${ev.after.focusedTarget ? ` focus="${ev.after.focusedTarget}"` : ''}] | uiChanged=${ev.uiChanged} | outcome=${ev.outcome.summaryTag} | novelty=${ev.textNovelty.toFixed(2)}${snippet ? ` | text="${snippet}"` : ''}`
  })

  const factEntries = Object.values(input.memoryLedgerSnapshot.facts).slice(-16)
  const ruleEntries = Object.values(input.memoryLedgerSnapshot.rules).slice(-8)
  const memLines: string[] = []
  for (const f of factEntries)
    memLines.push(`- fact key="${f.key}" (scope=${f.scope}, s${f.stepIndex}): ${f.fact}`)
  for (const r of ruleEntries)
    memLines.push(`- rule key="${r.ruleId}": ${r.title} — ${r.summary}`)

  const planLines = input.candidatePlans.map(p =>
    `- ${p.planId} (${p.kind}): ${p.label} — ${p.description}`,
  )

  const attachedFrames = finalizeAttachedFilmstripFrames(input.filmstrip)
  const filmstripLines = attachedFrames.map(f =>
    `- ${f.slotLabel} (step ${f.stepIndex}, ${f.phase}): ${f.caption}`,
  )

  const surfaceContextLines: string[] = []
  if (input.viewport && Number.isFinite(input.viewport.width) && Number.isFinite(input.viewport.height) && input.viewport.width > 2 && input.viewport.height > 2) {
    const w = Math.round(input.viewport.width)
    const h = Math.round(input.viewport.height)
    surfaceContextLines.push(
      `Surface Viewport (RAW CLIENT PIXELS): ${w}x${h} (x in [0..${w - 1}], y in [0..${h - 1}]; top-left=(0,0), center=(${Math.round(w / 2)},${Math.round(h / 2)}), top-right=(${w - 1},0), bottom-right=(${w - 1},${h - 1}) — NEVER write 0..1000 normalized X/Y in prose; if estimating from image in 0..1000 space, use recommendedActionHint with kind="click_norm1000" or convert x=round(normX*${w}/1000), y=round(normY*${h}/1000)).`,
    )
  }
  const refSketch = input.originHubSketch ?? input.recentEvidences.at(-1)?.after ?? input.recentEvidences.at(-1)?.before
  if (refSketch && refSketch.availableKeys.length > 0) {
    surfaceContextLines.push(`Declared Available Keys: [${refSketch.availableKeys.join(', ')}]`)
  }
  if (refSketch && refSketch.optionLabels.length > 0) {
    surfaceContextLines.push(`Visible Hub Controls / Options: [${refSketch.optionLabels.slice(0, 16).join(', ')}]`)
  }
  if (input.modalPanelKind === 'forced_submission_modal') {
    surfaceContextLines.push('Modal State: forced_submission_modal (mandatory selection/submission panel with NO close/exit control — NEVER recommend closing/exiting this panel or writing close/exit rules; guide selecting the required slot/option and clicking the primary submit control).')
  }

  const user = [
    `Session Goal (${input.goalMode}): ${input.goal}`,
    `Trigger: ${input.triggerReason} at step ${input.requestedAtStep} (epoch=${input.timelineEpoch})`,
    ...surfaceContextLines,
    `Stagnation Pressure: fast=${input.pressure.fastPressure.toFixed(3)}, slow=${input.pressure.slowPressure.toFixed(3)}, stepScore=${input.pressure.stepScore.toFixed(3)}${input.pressure.dominantPeriod ? `, dominantPeriod=${input.pressure.dominantPeriod}` : ''}${input.pressure.topRepeatedActionSignature ? `, topAction="${input.pressure.topRepeatedActionSignature}"` : ''}`,
    'Multi-Window Telemetry:',
    ...(winLines.length > 0 ? winLines : ['- (none)']),
    'Recent 16-Step Causal Evidence:',
    ...(traceLines.length > 0 ? traceLines : ['- (none)']),
    'Active Memory Facts & Rules (only keys listed here may appear in retractMemoryKeys):',
    ...(memLines.length > 0 ? memLines : ['- (empty)']),
    'Candidate Recovery Plans (select selectedPlanId from this list when intervention is needed):',
    ...planLines,
    'Attached Temporal Filmstrip Frames (chronological):',
    ...(filmstripLines.length > 0 ? filmstripLines : ['- (no screenshots attached; evaluate strictly from textual causal evidence above)']),
  ].join('\n')

  const imagesBase64 = attachedFrames.map(f => f.imageBase64!)

  return {
    system,
    user,
    imagesBase64,
  }
}

function extractFirstJsonObject(raw: string): string {
  // `R1-01` + `V1-01` P0 Trust Boundary: Strip ONLY well-formed innermost closed `<think>...</think>` /
  // `<thought>...</thought>` blocks that contain NO nested `<think`/`</think`/`<thought`/`</thought` tags inside,
  // then hard-reject if ANY open, unclosed, or nested reasoning tag remains!
  const stripped = raw
    .replace(/<(think|thought)>(?:(?!<\/?(?:think|thought)\b)[\s\S])*<\/\1>/gi, '')
    .trim()

  if (/<\/?(?:think|thought)\b/i.test(stripped))
    throw new ReflectorParseError('Malformed reflector reasoning block')

  let candidate = stripped
  const fenceStart = stripped.indexOf('```')
  if (fenceStart >= 0) {
    const afterFirstLine = stripped.indexOf('\n', fenceStart + 3)
    const innerStart = afterFirstLine >= 0 ? afterFirstLine + 1 : fenceStart + 3
    const fenceEnd = stripped.indexOf('```', innerStart)
    if (fenceEnd > innerStart)
      candidate = stripped.slice(innerStart, fenceEnd).trim()
  }
  const firstBrace = candidate.indexOf('{')
  const lastBrace = candidate.lastIndexOf('}')
  if (firstBrace >= 0 && lastBrace > firstBrace)
    return candidate.slice(firstBrace, lastBrace + 1)
  return candidate
}

function cleanOptionalTrimmedString(value: unknown, maxLen: number): string | undefined {
  if (typeof value !== 'string')
    return undefined
  const trimmed = value.trim().slice(0, maxLen)
  return trimmed.length > 0 ? trimmed : undefined
}

/**
 * Normalizes raw JSON output from local or cloud reflector models (`M8.1-4` + `M8.2 R1-01`)
 * before strict Valibot schema verification:
 * - Converts `null` / `""` on optional fields to `undefined`;
 * - `R1-01`: For intervention classifications (`belief_trap_loop | affordance_misgrounding |
 *   navigation_oscillation | resource_or_rule_deadlock`), requires BOTH an explicit valid numeric
 *   `confidence` AND a non-empty `diagnosisSummary`; if either is missing, downgrades to
 *   `insufficient_evidence` with zero side-effect fields!
 */
function normalizeRawMetaReflectionVerdictCandidate(raw: unknown): unknown {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw))
    return raw
  const rec = raw as Record<string, unknown>

  const classification = typeof rec.classification === 'string'
    ? rec.classification.trim().toLowerCase()
    : rec.classification

  const strictUnitNumericConfidence = typeof rec.confidence === 'number'
    && Number.isFinite(rec.confidence)
    && rec.confidence >= 0
    && rec.confidence <= 1

  let parsedConfidence: number | undefined
  if (typeof rec.confidence === 'number' && Number.isFinite(rec.confidence)) {
    parsedConfidence = Math.max(0, Math.min(1, rec.confidence))
  }
  else if (typeof rec.confidence === 'string' && rec.confidence.trim().length > 0) {
    const num = Number(rec.confidence.trim())
    if (Number.isFinite(num))
      parsedConfidence = Math.max(0, Math.min(1, num))
  }

  const explicitDiagnosisSummary = cleanOptionalTrimmedString(rec.diagnosisSummary, 600)
  const falsifiedBeliefSummary = cleanOptionalTrimmedString(rec.falsifiedBeliefSummary, 400)
  const isIntervention = typeof classification === 'string'
    && INTERVENTION_CLASSIFICATION_SET.has(classification as MetaReflectionClassification)

  // `R1-01` + `V1-01`: Intervention verdicts MUST carry a genuine finite numeric confidence in `[0, 1]`
  // (never coerced from string or out-of-range numbers) AND an explicit non-empty `diagnosisSummary`.
  if (isIntervention && (!strictUnitNumericConfidence || !explicitDiagnosisSummary)) {
    return {
      classification: 'insufficient_evidence',
      confidence: parsedConfidence ?? 0,
      diagnosisSummary: explicitDiagnosisSummary
        ?? falsifiedBeliefSummary
        ?? 'Downgraded incomplete intervention draft missing explicit [0,1] numeric confidence or diagnosisSummary.',
      retractMemoryKeys: [],
      evidenceStepIndices: [],
    }
  }

  const confidence = parsedConfidence ?? 0.5
  const diagnosisSummary = explicitDiagnosisSummary
    ?? falsifiedBeliefSummary
    ?? 'Meta-reflection check completed.'

  const retractMemoryKeys = Array.isArray(rec.retractMemoryKeys)
    ? rec.retractMemoryKeys
        .filter((k): k is string => typeof k === 'string' && k.trim().length > 0)
        .map(k => k.trim().slice(0, 120))
    : []

  let counterBeliefRule: Record<string, unknown> | undefined
  if (rec.counterBeliefRule && typeof rec.counterBeliefRule === 'object' && !Array.isArray(rec.counterBeliefRule)) {
    const cbr = rec.counterBeliefRule as Record<string, unknown>
    const summary = cleanOptionalTrimmedString(cbr.summary, 320)
    if (summary) {
      const title = cleanOptionalTrimmedString(cbr.title, 120) ?? summary.slice(0, 48)
      const scope = cleanOptionalTrimmedString(cbr.scope, 64)
      counterBeliefRule = {
        title,
        summary,
        ...(scope ? { scope } : {}),
      }
    }
  }

  let cooledTargetHint: Record<string, unknown> | undefined
  if (isIntervention && rec.cooledTargetHint && typeof rec.cooledTargetHint === 'object' && !Array.isArray(rec.cooledTargetHint)) {
    const cth = rec.cooledTargetHint as Record<string, unknown>
    const focusedTarget = cleanOptionalTrimmedString(cth.focusedTarget, 120)
    const actionSignature = cleanOptionalTrimmedString(cth.actionSignature, 160)
    if (focusedTarget || actionSignature) {
      cooledTargetHint = {
        ...(focusedTarget ? { focusedTarget } : {}),
        ...(actionSignature ? { actionSignature } : {}),
      }
    }
  }

  let recommendedActionHint: Record<string, unknown> | undefined
  if (isIntervention && rec.recommendedActionHint && typeof rec.recommendedActionHint === 'object' && !Array.isArray(rec.recommendedActionHint)) {
    const rah = rec.recommendedActionHint as Record<string, unknown>
    const rawKind = typeof rah.kind === 'string' ? rah.kind.trim().toLowerCase() : ''
    if (RECOMMENDED_HINT_KINDS.has(rawKind)) {
      const key = cleanOptionalTrimmedString(rah.key, 40)
      const label = cleanOptionalTrimmedString(rah.label, 120)
      const parseCoord = (vCoord: unknown): number | undefined => {
        if (typeof vCoord === 'number' && Number.isFinite(vCoord))
          return vCoord
        if (typeof vCoord === 'string' && vCoord.trim().length > 0) {
          const n = Number(vCoord.trim())
          if (Number.isFinite(n))
            return n
        }
        return undefined
      }
      const x = parseCoord(rah.x)
      const y = parseCoord(rah.y)
      recommendedActionHint = {
        kind: rawKind,
        ...(key ? { key } : {}),
        ...(label ? { label } : {}),
        ...(x !== undefined ? { x } : {}),
        ...(y !== undefined ? { y } : {}),
      }
    }
  }

  const selectedPlanId = cleanOptionalTrimmedString(rec.selectedPlanId, 80)
  const recoveryHypothesis = cleanOptionalTrimmedString(rec.recoveryHypothesis, 400)

  const evidenceStepIndices = Array.isArray(rec.evidenceStepIndices)
    ? rec.evidenceStepIndices
        .map(n => (typeof n === 'string' ? Number.parseInt(n, 10) : n))
        .filter((n): n is number => typeof n === 'number' && Number.isFinite(n))
        .map(n => Math.trunc(n))
    : []

  return {
    classification,
    confidence,
    diagnosisSummary,
    ...(falsifiedBeliefSummary ? { falsifiedBeliefSummary } : {}),
    retractMemoryKeys,
    ...(counterBeliefRule ? { counterBeliefRule } : {}),
    ...(cooledTargetHint ? { cooledTargetHint } : {}),
    ...(recommendedActionHint ? { recommendedActionHint } : {}),
    ...(selectedPlanId ? { selectedPlanId } : {}),
    ...(recoveryHypothesis ? { recoveryHypothesis } : {}),
    evidenceStepIndices,
  }
}

export function parseAndSanitizeMetaReflectionVerdict(params: {
  rawOutput: string
  snapshot: MetaReflectorSnapshotInput
}): MetaReflectionVerdict {
  let parsed: MetaReflectionVerdict
  try {
    const jsonText = extractFirstJsonObject(params.rawOutput)
    const rawParsed = JSON.parse(jsonText) as unknown
    const normalizedCandidate = normalizeRawMetaReflectionVerdictCandidate(rawParsed)
    parsed = v.parse(MetaReflectionVerdictSchema, normalizedCandidate)
  }
  catch (err) {
    if (err instanceof ReflectorParseError)
      throw err
    throw new ReflectorParseError(err instanceof Error ? err.message : String(err))
  }

  // `R1-02`: Restrict `retractMemoryKeys` strictly to the exact 16 facts + 8 rules actually
  // presented to the Reflector in `buildMetaReflectorPrompt` (never the entire hidden ledger).
  const presented = params.snapshot.presentedEntries
    ?? extractPresentedMemoryEntries(params.snapshot.memoryLedgerSnapshot)
  const validMemoryKeys = new Set<string>(
    Object.values(presented).map(entry => entry.key),
  )
  const validPlanIds = new Set(params.snapshot.candidatePlans.map(p => p.planId))
  const validSteps = new Set(params.snapshot.recentEvidences.map(e => e.stepIndex))
  const isIntervention = INTERVENTION_CLASSIFICATION_SET.has(parsed.classification)

  const sanitizedRetractKeys = isIntervention
    ? [...new Set((parsed.retractMemoryKeys ?? []).filter(k => validMemoryKeys.has(k)))]
    : []
  const sanitizedPlanId = parsed.selectedPlanId && validPlanIds.has(parsed.selectedPlanId)
    ? parsed.selectedPlanId
    : (
        isIntervention
          ? params.snapshot.candidatePlans[0]?.planId
          : undefined
      )
  const sanitizedEvidenceSteps = (parsed.evidenceStepIndices ?? []).filter(s => validSteps.has(s))

  const refSketch = params.snapshot.originHubSketch
    ?? params.snapshot.recentEvidences.at(-1)?.after
    ?? params.snapshot.recentEvidences.at(-1)?.before
  const sanitizedRecHint = isIntervention
    ? sanitizeRecommendedActionHint({
        hint: parsed.recommendedActionHint,
        viewport: params.snapshot.viewport,
        availableKeys: refSketch?.availableKeys,
      })
    : undefined

  const selectedPlan = sanitizedPlanId
    ? params.snapshot.candidatePlans.find(p => p.planId === sanitizedPlanId)
    : undefined
  const excludedRecommendedSignatures = isIntervention
    ? buildExcludedRecommendedSignatures({
        recommendedActionHint: sanitizedRecHint,
        selectedPlan,
        recentEvidences: params.snapshot.recentEvidences,
        originActionSignature: params.snapshot.originActionSignature,
        originHubSketch: refSketch,
        originElements: params.snapshot.originElements,
        viewport: params.snapshot.viewport,
        timelineEpoch: params.snapshot.timelineEpoch,
      })
    : []

  const groundedCooled = isIntervention
    ? resolveEmpiricallyGroundedCooledTarget({
        hinted: parsed.cooledTargetHint,
        recentEvidences: params.snapshot.recentEvidences,
        excludedRecommendedSignatures,
        originHubSketch: refSketch,
        timelineEpoch: params.snapshot.timelineEpoch,
      })
    : {}
  const sanitizedCooledTargetHint = (groundedCooled.focusedTarget || groundedCooled.actionSignature)
    ? groundedCooled
    : undefined

  const verifiedAnchor = isIntervention
    ? formatRecommendedActionAnchor(sanitizedRecHint, params.snapshot.viewport)
    : undefined
  const nextCounterSummary = parsed.counterBeliefRule
    ? appendAnchorWithinBudget(parsed.counterBeliefRule.summary, verifiedAnchor, 320)
    : ''
  const sanitizedCounterBeliefRule = (parsed.counterBeliefRule && nextCounterSummary.length > 0)
    ? {
        ...parsed.counterBeliefRule,
        summary: nextCounterSummary,
      }
    : undefined
  const nextRecoveryHypothesis = parsed.recoveryHypothesis
    ? appendAnchorWithinBudget(parsed.recoveryHypothesis, verifiedAnchor, 400)
    : ''
  const sanitizedRecoveryHypothesis = nextRecoveryHypothesis.length > 0
    ? nextRecoveryHypothesis
    : undefined

  return {
    ...parsed,
    retractMemoryKeys: sanitizedRetractKeys,
    selectedPlanId: sanitizedPlanId,
    evidenceStepIndices: sanitizedEvidenceSteps,
    cooledTargetHint: sanitizedCooledTargetHint,
    recommendedActionHint: sanitizedRecHint,
    counterBeliefRule: sanitizedCounterBeliefRule,
    recoveryHypothesis: sanitizedRecoveryHypothesis,
  }
}

export async function invokeMetaReflector(params: {
  adapter: AgentModelAdapter
  snapshot: MetaReflectorSnapshotInput
  timeoutMs?: number
  signal?: AbortSignal
}): Promise<{
  verdict: MetaReflectionVerdict
  latencyMs: number
  model?: string
}> {
  const prompt = buildMetaReflectorPrompt(params.snapshot)
  const startedAt = Date.now()
  const res = await params.adapter.invoke(
    {
      requestId: params.snapshot.requestId,
      role: 'reflector',
      input: {
        system: prompt.system,
        user: prompt.user,
        imagesBase64: prompt.imagesBase64,
      },
      timeoutMs: params.timeoutMs,
      metadata: {
        enableThinking: true,
      },
    },
    params.signal,
  )
  const rawText = typeof res.output === 'string' ? res.output : JSON.stringify(res.output ?? {})
  const verdict = parseAndSanitizeMetaReflectionVerdict({
    rawOutput: rawText,
    snapshot: params.snapshot,
  })
  return {
    verdict,
    latencyMs: res.latencyMs ?? (Date.now() - startedAt),
    model: res.model,
  }
}
