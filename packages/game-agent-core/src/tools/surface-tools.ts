import type {
  ConsequenceCommitPolicy,
  ConsequenceLexicon,
} from '../contracts/consequence-policy'
import type { RunPolicy } from '../contracts/knowledge-pack'
import type {
  AtomicActionExecutionResult,
  AtomicMacroStep,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiAction,
  AtomicUiElement,
  AtomicVisibleTextLine,
  GameSafetyPolicy,
} from '../contracts/surface'
import type { RuntimeTuning } from '../contracts/tuning'
import type { GenericEntityTableState } from '../memory/entity-table'
import type { GenericLearnedMacro } from '../memory/memory-ledger-tool'
import type { UnifiedStateGraph } from '../memory/state-graph'
import type {
  GenericVisualPlaceMemory,
  VisualPlaceLocationResult,
  VisualPlaceTopologySummary,
} from '../memory/visual-place-memory'
import type {
  AgentPreparedToolCall,
  AgentToolAdapterRegistration,
  AgentToolDispatchReceipt,
  AgentToolInspectResult,
  AgentToolVerificationReceipt,
} from '../registry/tool-contract'
import type {
  ClosedLoopSkillExecutionResult,
  RegisteredSkillEntry,
} from '../skills/skill-runner'

import {
  checkActionConsequenceViolation,
  checkMacroStepConsequenceViolation,
  DEFAULT_COMMON_UI_LEXICON,
} from '../contracts/consequence-policy'
import {
  actionMatchesForbiddenPattern,
  findForbiddenPatternMatch,
  resolvePointerViewportPoint,
} from '../contracts/surface'
import {
  DEFAULT_RUNTIME_TUNING,
  isPromptModeV3OrNewer,
} from '../contracts/tuning'
import { queryUnifiedStateGraphTopology } from '../memory/state-graph'
import {
  createGenericVisualPlaceMemory,
  locateVisualPlace,
  queryVisualPlaceTopology,
} from '../memory/visual-place-memory'
import { classifyElementZone } from '../perception/scene-key'
import {
  agentToolCapability,
  agentToolInspectCapability,
  verifyToolTransactionWithMutationGuard,
} from '../registry/tool-contract'
import { executeClosedLoopSkill } from '../skills/skill-runner'

function parseNormalizedRegion(raw: unknown): [number, number, number, number] | undefined {
  if (!Array.isArray(raw) || raw.length !== 4)
    return undefined
  const nums = raw.map(Number)
  if (nums.some(v => !Number.isFinite(v)))
    return undefined
  const [x1, y1, x2, y2] = nums as [number, number, number, number]
  if (x1 < 0 || y1 < 0 || x2 > 1 || y2 > 1 || x1 >= x2 || y1 >= y2)
    return undefined
  return [x1, y1, x2, y2]
}

function resolveMacroStepAction(
  step: AtomicMacroStep,
  elements: readonly AtomicUiElement[],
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

  if (step.op === 'click' && step.x !== undefined && step.y !== undefined && !step.nameIncludes)
    return { op: 'click', x: step.x, y: step.y }

  const needle = step.nameIncludes?.trim().toLowerCase()
  const matched = elements.find((el) => {
    if (el.disabled)
      return false
    if (step.role && el.role.toLowerCase() !== step.role.toLowerCase())
      return false
    if (!needle)
      return true
    const hay = `${el.name} ${el.description ?? ''}`.toLowerCase()
    return hay.includes(needle)
  })
  if (!matched)
    return undefined

  switch (step.op) {
    case 'click':
      if (matched.source === 'ocr' || matched.source === 'detector') {
        return {
          op: 'click',
          x: Math.round(matched.bbox.x + matched.bbox.width / 2),
          y: Math.round(matched.bbox.y + matched.bbox.height / 2),
        }
      }
      return { op: 'click', ref: matched.ref }
    case 'hover':
      if (matched.source === 'ocr' || matched.source === 'detector') {
        return {
          op: 'hover',
          x: Math.round(matched.bbox.x + matched.bbox.width / 2),
          y: Math.round(matched.bbox.y + matched.bbox.height / 2),
        }
      }
      return { op: 'hover', ref: matched.ref }
    case 'select':
      return step.value !== undefined ? { op: 'select', ref: matched.ref, value: step.value } : undefined
    case 'type':
      return step.text !== undefined ? { op: 'type', ref: matched.ref, text: step.text } : undefined
    case 'scroll':
      return { op: 'scroll', ref: matched.ref, deltaX: step.deltaX, deltaY: step.deltaY }
    case 'drag':
      return {
        op: 'drag',
        fromRef: matched.ref,
        toX: step.x,
        toY: step.y,
      }
  }
}

/**
 * Denormalizes VLM `[0..1000]` normalized pointer coordinates when a raw `(x, y)` action
 * exceeds the current client viewport dimensions (`x > viewport.width || y > viewport.height`)
 * while remaining inside `[0, 1000]`, clamping safely inside the addressable client viewport.
 */
export function denormalizePointerPointIfOutOfViewport(params: {
  x: number
  y: number
  viewport?: { width: number, height: number }
}): { x: number, y: number, rescaled: boolean } {
  return resolvePointerViewportPoint(params)
}

const NON_TEXT_INPUT_ROLES = new Set([
  'button',
  'checkbox',
  'radio',
  'switch',
  'slider',
  'spinbutton',
  'option',
  'menuitem',
  'tab',
  'link',
  'img',
  'progressbar',
])

const NON_TEXT_INPUT_TYPES = new Set([
  'button',
  'checkbox',
  'color',
  'file',
  'hidden',
  'image',
  'radio',
  'range',
  'reset',
  'submit',
])

/**
 * Resolves an omitted `action.ref` on `op: "type"` when the current surface observation
 * exposes exactly one enabled non-synthesized text-input element (`textbox`, `searchbox`,
 * text `<input>`, or `<textarea>`). Excludes non-text `<input>` roles/types (checkbox, radio,
 * button, slider, etc.) and leaves `action` untouched when 0 or `>= 2` text inputs exist.
 */
export function resolveImplicitSoleTextboxAction(
  action: AtomicUiAction,
  elements: readonly AtomicUiElement[],
): AtomicUiAction {
  if (action.op !== 'type' || action.ref)
    return action

  const textInputs = elements.filter((el) => {
    if (el.disabled || el.source === 'ocr' || el.source === 'detector')
      return false
    const role = el.role.toLowerCase()
    const tag = el.tag.toLowerCase()
    const inputType = ((el as { inputType?: string }).inputType ?? '').toLowerCase()
    if (NON_TEXT_INPUT_ROLES.has(role))
      return false
    if (inputType && NON_TEXT_INPUT_TYPES.has(inputType))
      return false
    return (
      role === 'textbox'
      || role === 'searchbox'
      || tag === 'textarea'
      || (tag === 'input' && (role === '' || role === 'input' || role === 'textbox' || role === 'searchbox'))
    )
  })

  if (textInputs.length === 1)
    return { ...action, ref: textInputs[0]!.ref }

  return action
}

const RESOLVED_VIEWPORT_COORDS_SYMBOL = Symbol.for('airi.resolvedViewportCoords')

interface ResolvedViewportCoordsFlags {
  point?: boolean
  from?: boolean
  to?: boolean
}

function attachResolvedViewportCoords<T extends AtomicUiAction>(
  action: T,
  flags: ResolvedViewportCoordsFlags,
): T {
  if (!flags.point && !flags.from && !flags.to)
    return action
  Object.defineProperty(action, RESOLVED_VIEWPORT_COORDS_SYMBOL, {
    value: flags,
    enumerable: false,
    configurable: true,
  })
  return action
}

function readResolvedViewportCoords(action: AtomicUiAction): ResolvedViewportCoordsFlags | undefined {
  return (action as Record<PropertyKey, unknown>)[RESOLVED_VIEWPORT_COORDS_SYMBOL] as ResolvedViewportCoordsFlags | undefined
}

export function normalizeRawPointerActionCoordinates(
  action: AtomicUiAction,
  viewport?: { width: number, height: number },
): AtomicUiAction {
  if (!viewport || viewport.width <= 0 || viewport.height <= 0)
    return action
  const priorFlags = readResolvedViewportCoords(action)
  if ((action.op === 'click' || action.op === 'hover') && !action.ref && action.x !== undefined && action.y !== undefined) {
    if (priorFlags?.point)
      return action
    const pt = denormalizePointerPointIfOutOfViewport({ x: action.x, y: action.y, viewport })
    const out: AtomicUiAction = action.op === 'click'
      ? {
          op: 'click',
          x: pt.x,
          y: pt.y,
          ...(action.doubleClick !== undefined ? { doubleClick: action.doubleClick } : {}),
        }
      : { op: 'hover', x: pt.x, y: pt.y }
    return pt.rescaled ? attachResolvedViewportCoords(out, { point: true }) : out
  }
  if (action.op === 'drag') {
    const hasRawFrom = !action.fromRef && action.fromX !== undefined && action.fromY !== undefined && !priorFlags?.from
    const hasRawTo = !action.toRef && action.toX !== undefined && action.toY !== undefined && !priorFlags?.to
    if (hasRawFrom && hasRawTo) {
      const fx = action.fromX!
      const fy = action.fromY!
      const tx = action.toX!
      const ty = action.toY!
      const allInNormalizedRange = fx >= 0 && fx <= 1000 && fy >= 0 && fy <= 1000 && tx >= 0 && tx <= 1000 && ty >= 0 && ty <= 1000
      const anyExceedsViewport = fx > viewport.width || fy > viewport.height || tx > viewport.width || ty > viewport.height
      if (allInNormalizedRange && anyExceedsViewport) {
        const maxX = Math.max(1, viewport.width - 2)
        const maxY = Math.max(1, viewport.height - 2)
        return attachResolvedViewportCoords({
          ...action,
          fromX: Math.min(maxX, Math.max(1, Math.round((fx / 1000) * viewport.width))),
          fromY: Math.min(maxY, Math.max(1, Math.round((fy / 1000) * viewport.height))),
          toX: Math.min(maxX, Math.max(1, Math.round((tx / 1000) * viewport.width))),
          toY: Math.min(maxY, Math.max(1, Math.round((ty / 1000) * viewport.height))),
        }, { from: true, to: true })
      }
      const fromPt = denormalizePointerPointIfOutOfViewport({ x: fx, y: fy, viewport })
      const toPt = denormalizePointerPointIfOutOfViewport({ x: tx, y: ty, viewport })
      return attachResolvedViewportCoords({
        ...action,
        fromX: fromPt.x,
        fromY: fromPt.y,
        toX: toPt.x,
        toY: toPt.y,
      }, { from: fromPt.rescaled || priorFlags?.from, to: toPt.rescaled || priorFlags?.to })
    }
    if (hasRawFrom) {
      const fromPt = denormalizePointerPointIfOutOfViewport({ x: action.fromX!, y: action.fromY!, viewport })
      return attachResolvedViewportCoords(
        { ...action, fromX: fromPt.x, fromY: fromPt.y },
        { from: fromPt.rescaled || priorFlags?.from, to: priorFlags?.to },
      )
    }
    if (hasRawTo) {
      const toPt = denormalizePointerPointIfOutOfViewport({ x: action.toX!, y: action.toY!, viewport })
      return attachResolvedViewportCoords(
        { ...action, toX: toPt.x, toY: toPt.y },
        { from: priorFlags?.from, to: toPt.rescaled || priorFlags?.to },
      )
    }
  }
  return action
}

export function resolveSynthesizedElementPointerAction(
  action: AtomicUiAction,
  elements: readonly AtomicUiElement[],
  viewport?: { width: number, height: number },
): AtomicUiAction {
  const normalized = normalizeRawPointerActionCoordinates(action, viewport)
  const normFlags = readResolvedViewportCoords(normalized)
  if ((normalized.op === 'click' || normalized.op === 'hover') && normalized.ref) {
    const matched = elements.find(el => el.ref === normalized.ref)
    if (matched && (matched.source === 'ocr' || matched.source === 'detector')) {
      const cx = Math.round(matched.bbox.x + matched.bbox.width / 2)
      const cy = Math.round(matched.bbox.y + matched.bbox.height / 2)
      return attachResolvedViewportCoords(
        normalized.op === 'click'
          ? {
              op: 'click',
              x: cx,
              y: cy,
              ...(normalized.doubleClick !== undefined ? { doubleClick: normalized.doubleClick } : {}),
            }
          : { op: 'hover', x: cx, y: cy },
        { point: true },
      )
    }
  }
  if (normalized.op === 'drag' && (normalized.fromRef || normalized.toRef)) {
    const fromMatched = normalized.fromRef ? elements.find(el => el.ref === normalized.fromRef) : undefined
    const toMatched = normalized.toRef ? elements.find(el => el.ref === normalized.toRef) : undefined
    const fromIsSynth = Boolean(fromMatched && (fromMatched.source === 'ocr' || fromMatched.source === 'detector'))
    const toIsSynth = Boolean(toMatched && (toMatched.source === 'ocr' || toMatched.source === 'detector'))
    if (fromIsSynth || toIsSynth) {
      return attachResolvedViewportCoords({
        op: 'drag',
        ...(fromIsSynth && fromMatched
          ? {
              fromX: Math.round(fromMatched.bbox.x + fromMatched.bbox.width / 2),
              fromY: Math.round(fromMatched.bbox.y + fromMatched.bbox.height / 2),
            }
          : (normalized.fromRef
              ? { fromRef: normalized.fromRef }
              : { fromX: normalized.fromX, fromY: normalized.fromY })),
        ...(toIsSynth && toMatched
          ? {
              toX: Math.round(toMatched.bbox.x + toMatched.bbox.width / 2),
              toY: Math.round(toMatched.bbox.y + toMatched.bbox.height / 2),
            }
          : (normalized.toRef
              ? { toRef: normalized.toRef }
              : { toX: normalized.toX, toY: normalized.toY })),
      }, {
        from: fromIsSynth || normFlags?.from,
        to: toIsSynth || normFlags?.to,
      })
    }
  }
  return normalized
}

function formatZoneInspectLine(el: AtomicUiElement): string {
  const flags: string[] = []
  if (el.disabled)
    flags.push('disabled')
  if (el.inDialog)
    flags.push('in_dialog')
  if (el.highlighted)
    flags.push('highlighted')
  if (el.containerBadgeDelta?.length)
    flags.push(`+badge="${el.containerBadgeDelta.slice(0, 2).join(', ')}"`)
  if (el.source === 'ocr')
    flags.push('canvas_target')
  const flagStr = flags.length > 0 ? ` (${flags.join(', ')})` : ''
  const cx = Math.round(el.bbox.x + el.bbox.width / 2)
  const cy = Math.round(el.bbox.y + el.bbox.height / 2)
  return `${el.ref} [${el.role}] "${el.name || el.tag}"${flagStr} @${cx},${cy}`
}

export const KERNEL_TRUSTED_OBSERVATION_SYMBOL = Symbol.for('airi.game-agent.trustedObservation')
export const DISALLOWED_DYNAMIC_TOOL_CAPABILITIES = new Set(['ui.act', 'ui.run_macro'])

export interface SessionCheckpointRecord {
  slotId: string
  label: string
  sceneKey?: string
  surfaceHash?: string
  savedAt: string
}

export function createAtomicSurfaceToolAdapters(params: {
  driver: AtomicSurfaceDriver
  safetyPolicy: GameSafetyPolicy
  getMacro?: (macroId: string) => GenericLearnedMacro | undefined
  getSkill?: (skillId: string) => RegisteredSkillEntry | undefined
  onSkillOutcome?: (skillId: string, result: ClosedLoopSkillExecutionResult) => void
  onMicroStepObservation?: (observation: AtomicSurfaceObservation, microStepIndex: number) => Promise<void> | void
  checkMicroStepInterrupt?: (observation: AtomicSurfaceObservation, microStepIndex: number) => Promise<{ interrupt: boolean, reason?: string, effectTag?: string } | undefined> | { interrupt: boolean, reason?: string, effectTag?: string } | undefined
  getPlaceMemory?: () => GenericVisualPlaceMemory
  getStateGraph?: () => UnifiedStateGraph
  getEntityTable?: () => GenericEntityTableState
  getCurrentSceneKey?: () => string | undefined
  getLatestObservation?: () => AtomicSurfaceObservation | undefined
  runPolicy?: RunPolicy
  isRecoveryRestoreAllowed?: () => boolean
  onCheckpointSaved?: (record: SessionCheckpointRecord) => void
  onCheckpointRestored?: (params: { slotId: string, observation: AtomicSurfaceObservation, reason?: string }) => Promise<void> | void
  getLatestCheckpointSlotId?: () => string | undefined
  getCheckpoints?: () => readonly SessionCheckpointRecord[]
  tuning?: RuntimeTuning
  consequenceLexicon?: ConsequenceLexicon
  consequencePolicy?: ConsequenceCommitPolicy
}): AgentToolAdapterRegistration[] {
  const {
    driver,
    safetyPolicy,
    getMacro,
    getSkill,
    onSkillOutcome,
    onMicroStepObservation,
    checkMicroStepInterrupt,
    getPlaceMemory,
    getStateGraph,
    getEntityTable,
    getCurrentSceneKey,
    getLatestObservation,
  } = params
  const tuning = params.tuning ?? DEFAULT_RUNTIME_TUNING
  const lexicon = params.consequenceLexicon ?? DEFAULT_COMMON_UI_LEXICON
  const consequencePolicy = params.consequencePolicy
  let lastObservation: AtomicSurfaceObservation | undefined
  let lastActResult: AtomicActionExecutionResult | undefined
  let lastMacroResult: AtomicActionExecutionResult | undefined

  const observeAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.ui-observe',
      kind: 'executor',
      capabilities: [agentToolInspectCapability('ui.observe')],
      inputSchemaVersion: 'atomic-ui-observe-request/v1',
      outputSchemaVersion: 'atomic-surface-observation/v1',
      priority: 100,
      sideEffects: [],
      preconditions: [],
      interruptEvents: ['surface_closed', 'unexpected_state_mutation'],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => {
        const payload = (input && typeof input === 'object' ? input : {}) as {
          expectedRevision?: string
        }
        return {
          transactionId,
          toolId: 'tool.ui-observe',
          capability,
          mutationMode: 'read_only',
          stateRevisionBefore: payload.expectedRevision,
          input,
          expectedEffects: ['atomic_observation_captured'],
          forbiddenEffects: ['read_only_inspect_mutated_state'],
          evidenceRefs,
          status: 'prepared',
          preparedAt: new Date().toISOString(),
        }
      },
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const payload = (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as {
          includeScreenshot?: boolean
        }
        const obs = await driver.observe({ includeScreenshot: Boolean(payload.includeScreenshot) })
        lastObservation = obs
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.ui-observe',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: ['ui.observe'],
          evidenceRefs: [...prepared.evidenceRefs, ...obs.evidenceRefs],
        }
      },
      verify: ({ prepared, dispatch, observation, evidenceRefs }): AgentToolVerificationReceipt => {
        const obs = (observation ?? lastObservation) as AtomicSurfaceObservation | undefined
        const raw: AgentToolVerificationReceipt = {
          transactionId: prepared.transactionId,
          toolId: 'tool.ui-observe',
          status: dispatch.status === 'dispatched' && obs ? 'confirmed' : 'contradicted',
          observedAt: new Date().toISOString(),
          observedEffects: obs ? ['atomic_observation_captured'] : [],
          unmetExpectedEffects: obs ? [] : ['atomic_observation_captured'],
          unexpectedEffects: [],
          stateRevisionAfter: obs?.surfaceHash,
          stateMutated: prepared.stateRevisionBefore !== undefined
            && obs?.surfaceHash !== undefined
            && prepared.stateRevisionBefore !== obs.surfaceHash,
          evidenceRefs: [...evidenceRefs, ...(obs?.evidenceRefs ?? [])],
        }
        return verifyToolTransactionWithMutationGuard({
          prepared,
          dispatch,
          verification: raw,
        })
      },
      inspect: async ({ requestId, capability, input, evidenceRefs }): Promise<AgentToolInspectResult<AtomicSurfaceObservation>> => {
        const payload = (input && typeof input === 'object' ? input : {}) as {
          includeScreenshot?: boolean
          expectedRevision?: string
        }
        const obs = await driver.observe({ includeScreenshot: Boolean(payload.includeScreenshot) })
        lastObservation = obs
        const revBefore = payload.expectedRevision ?? obs.surfaceHash
        const revAfter = obs.surfaceHash
        return {
          requestId,
          toolId: 'tool.ui-observe',
          capability,
          inspectedAt: new Date().toISOString(),
          data: obs,
          stateRevisionBefore: revBefore,
          stateRevisionAfter: revAfter,
          stateMutated: revBefore !== revAfter,
          evidenceRefs: [...evidenceRefs, ...obs.evidenceRefs],
        }
      },
    },
  }

  let lastScreenshot: {
    path?: string
    base64?: string
    region?: [number, number, number, number]
    beforeHash?: string
    afterHash?: string
  } | undefined
  const screenshotAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.ui-screenshot',
      kind: 'executor',
      capabilities: [agentToolInspectCapability('ui.screenshot')],
      inputSchemaVersion: 'atomic-ui-screenshot-request/v1',
      outputSchemaVersion: 'atomic-ui-screenshot-result/v1',
      priority: 95,
      sideEffects: [],
      preconditions: [],
      interruptEvents: ['unexpected_state_mutation'],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.ui-screenshot',
        capability,
        mutationMode: 'read_only',
        stateRevisionBefore: lastObservation?.surfaceHash,
        input,
        expectedEffects: ['screenshot_captured'],
        forbiddenEffects: ['read_only_inspect_mutated_state'],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const beforeHash = lastObservation?.surfaceHash
        const payload = (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as {
          label?: string
          region?: unknown
        }
        const region = parseNormalizedRegion(payload.region)
        let shot: { path?: string, base64?: string, region?: [number, number, number, number] } | undefined
        if (driver.captureScreenshot) {
          shot = await driver.captureScreenshot(payload.label ?? 'inspect', region ? { region } : undefined)
        }
        else {
          const obs = await driver.observe({ includeScreenshot: true })
          lastObservation = obs
          shot = { path: obs.screenshotPath, base64: obs.screenshotBase64 }
        }

        const skipReObserve = Boolean(
          driver.captureScreenshot
          && lastObservation
          && (region || lastObservation.surfaceMode === 'pixel'),
        )
        let afterHash = beforeHash
        if (!skipReObserve) {
          const afterObs = await driver.observe({ includeScreenshot: false })
          lastObservation = afterObs
          afterHash = afterObs.surfaceHash
        }

        lastScreenshot = { ...shot, region: shot?.region ?? region, beforeHash, afterHash }
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.ui-screenshot',
          status: shot && (shot.path || shot.base64) ? 'dispatched' : 'failed',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: ['ui.screenshot'],
          evidenceRefs: [...prepared.evidenceRefs, ...(shot?.path ? [`shot:${shot.path}`] : [])],
        }
      },
      verify: ({ prepared, dispatch, observation, evidenceRefs }): AgentToolVerificationReceipt => {
        const shot = (observation ?? lastScreenshot) as { path?: string, base64?: string, afterHash?: string } | undefined
        const ok = dispatch.status === 'dispatched' && Boolean(shot?.path || shot?.base64)
        const raw: AgentToolVerificationReceipt = {
          transactionId: prepared.transactionId,
          toolId: 'tool.ui-screenshot',
          status: ok ? 'confirmed' : 'contradicted',
          observedAt: new Date().toISOString(),
          observedEffects: ok ? ['screenshot_captured'] : [],
          unmetExpectedEffects: ok ? [] : ['screenshot_captured'],
          unexpectedEffects: [],
          stateRevisionAfter: shot?.afterHash ?? prepared.stateRevisionBefore,
          stateMutated: prepared.stateRevisionBefore !== undefined
            && shot?.afterHash !== undefined
            && prepared.stateRevisionBefore !== shot.afterHash,
          evidenceRefs,
        }
        return verifyToolTransactionWithMutationGuard({
          prepared,
          dispatch,
          verification: raw,
        })
      },
      inspect: async ({ requestId, capability, input, evidenceRefs }): Promise<AgentToolInspectResult<{
        path?: string
        base64?: string
        region?: [number, number, number, number]
        afterHash?: string
      }>> => {
        const beforeHash = lastObservation?.surfaceHash
        const payload = (input && typeof input === 'object' ? input : {}) as {
          label?: string
          region?: unknown
        }
        const region = parseNormalizedRegion(payload.region)
        const shot = driver.captureScreenshot
          ? await driver.captureScreenshot(payload.label ?? 'inspect', region ? { region } : undefined)
          : undefined

        const skipReObserve = Boolean(
          driver.captureScreenshot
          && shot
          && lastObservation
          && (region || lastObservation.surfaceMode === 'pixel'),
        )
        const obs = skipReObserve
          ? lastObservation!
          : await driver.observe({ includeScreenshot: !shot })
        lastObservation = obs

        const finalShot = {
          path: shot?.path ?? obs.screenshotPath,
          base64: shot?.base64 ?? obs.screenshotBase64,
          region: shot?.region ?? region,
          beforeHash,
          afterHash: obs.surfaceHash,
        }
        lastScreenshot = finalShot
        const mutated = beforeHash !== undefined && beforeHash !== obs.surfaceHash
        return {
          requestId,
          toolId: 'tool.ui-screenshot',
          capability,
          inspectedAt: new Date().toISOString(),
          data: finalShot,
          stateRevisionBefore: beforeHash ?? obs.surfaceHash,
          stateRevisionAfter: obs.surfaceHash,
          stateMutated: mutated,
          evidenceRefs: [...evidenceRefs, ...(finalShot.path ? [`shot:${finalShot.path}`] : [])],
        }
      },
    },
  }

  let lastOcrResult: {
    available: boolean
    reason?: string
    lines: AtomicVisibleTextLine[]
    rawText: string
    afterHash?: string
  } | undefined
  const ocrAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.ui-ocr',
      kind: 'executor',
      capabilities: [agentToolInspectCapability('ui.ocr')],
      inputSchemaVersion: 'atomic-ui-ocr-request/v1',
      outputSchemaVersion: 'atomic-ui-ocr-result/v1',
      priority: 90,
      sideEffects: [],
      preconditions: [],
      interruptEvents: ['unexpected_state_mutation'],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.ui-ocr',
        capability,
        mutationMode: 'read_only',
        stateRevisionBefore: lastObservation?.surfaceHash,
        input,
        expectedEffects: ['visible_text_inspected'],
        forbiddenEffects: ['read_only_inspect_mutated_state'],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const beforeHash = lastObservation?.surfaceHash
        const payload = (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as { region?: unknown }
        const region = parseNormalizedRegion(payload.region)
        if (!driver.readVisibleText) {
          lastOcrResult = {
            available: false,
            reason: 'No OCR reader configured on this surface driver.',
            lines: [],
            rawText: '',
            afterHash: beforeHash,
          }
        }
        else {
          const ocr = await driver.readVisibleText(region ? { region } : undefined)
          lastOcrResult = {
            available: true,
            lines: ocr.lines,
            rawText: ocr.rawText,
            afterHash: beforeHash,
          }
        }
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.ui-ocr',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: ['ui.ocr'],
          evidenceRefs: prepared.evidenceRefs,
        }
      },
      verify: ({ prepared, dispatch, observation, evidenceRefs }): AgentToolVerificationReceipt => {
        const data = (observation ?? lastOcrResult) as { afterHash?: string } | undefined
        const afterHash = data?.afterHash ?? prepared.stateRevisionBefore
        const mutated = prepared.stateRevisionBefore !== undefined
          && afterHash !== undefined
          && prepared.stateRevisionBefore !== afterHash
        const raw: AgentToolVerificationReceipt = {
          transactionId: prepared.transactionId,
          toolId: 'tool.ui-ocr',
          status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
          observedAt: new Date().toISOString(),
          observedEffects: dispatch.status === 'dispatched' ? ['visible_text_inspected'] : [],
          unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['visible_text_inspected'],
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
      inspect: async ({ requestId, capability, input, evidenceRefs }): Promise<AgentToolInspectResult<{
        available: boolean
        reason?: string
        lines: AtomicVisibleTextLine[]
        rawText: string
        afterHash?: string
      }>> => {
        const beforeHash = lastObservation?.surfaceHash
        const payload = (input && typeof input === 'object' ? input : {}) as { region?: unknown }
        const region = parseNormalizedRegion(payload.region)
        const result = driver.readVisibleText
          ? {
              available: true,
              ...(await driver.readVisibleText(region ? { region } : undefined)),
              afterHash: beforeHash,
            }
          : {
              available: false,
              reason: 'No OCR reader configured on this surface driver.',
              lines: [] as AtomicVisibleTextLine[],
              rawText: '',
              afterHash: beforeHash,
            }
        lastOcrResult = result
        return {
          requestId,
          toolId: 'tool.ui-ocr',
          capability,
          inspectedAt: new Date().toISOString(),
          data: result,
          stateRevisionBefore: beforeHash ?? 'none',
          stateRevisionAfter: beforeHash ?? 'none',
          stateMutated: false,
          evidenceRefs,
        }
      },
    },
  }

  let lastLocateResult: (VisualPlaceLocationResult & { afterHash?: string }) | undefined
  const locateFrameAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.memory-locate-frame',
      kind: 'executor',
      capabilities: [agentToolInspectCapability('memory.locate_frame')],
      inputSchemaVersion: 'atomic-memory-locate-frame-request/v1',
      outputSchemaVersion: 'atomic-memory-locate-frame-result/v1',
      priority: 90,
      sideEffects: [],
      preconditions: [],
      interruptEvents: ['unexpected_state_mutation'],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.memory-locate-frame',
        capability,
        mutationMode: 'read_only',
        stateRevisionBefore: lastObservation?.surfaceHash,
        input,
        expectedEffects: ['frame_place_queried'],
        forbiddenEffects: ['read_only_inspect_mutated_state'],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const beforeHash = lastObservation?.surfaceHash
        const payload = (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as {
          matchThreshold?: number
          ambiguityMargin?: number
        }
        const memory = getPlaceMemory?.() ?? createGenericVisualPlaceMemory()
        const located = locateVisualPlace(memory, lastObservation?.frameMetrics, {
          matchThreshold: typeof payload.matchThreshold === 'number'
            ? payload.matchThreshold
            : tuning.perception.placeMatchThreshold,
          ambiguityMargin: typeof payload.ambiguityMargin === 'number'
            ? payload.ambiguityMargin
            : tuning.perception.placeAmbiguityMargin,
          darkFrameLuminance: tuning.perception.darkFrameLuminance,
        })
        lastLocateResult = { ...located, afterHash: beforeHash }
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.memory-locate-frame',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: ['memory.locate_frame'],
          evidenceRefs: prepared.evidenceRefs,
        }
      },
      verify: ({ prepared, dispatch, observation, evidenceRefs }): AgentToolVerificationReceipt => {
        const data = (observation ?? lastLocateResult) as { afterHash?: string } | undefined
        const afterHash = data?.afterHash ?? prepared.stateRevisionBefore
        const mutated = prepared.stateRevisionBefore !== undefined
          && afterHash !== undefined
          && prepared.stateRevisionBefore !== afterHash
        const raw: AgentToolVerificationReceipt = {
          transactionId: prepared.transactionId,
          toolId: 'tool.memory-locate-frame',
          status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
          observedAt: new Date().toISOString(),
          observedEffects: dispatch.status === 'dispatched' ? ['frame_place_queried'] : [],
          unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['frame_place_queried'],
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
      inspect: async ({ requestId, capability, input, evidenceRefs }): Promise<AgentToolInspectResult<VisualPlaceLocationResult>> => {
        const beforeHash = lastObservation?.surfaceHash
        const payload = (input && typeof input === 'object' ? input : {}) as {
          matchThreshold?: number
          ambiguityMargin?: number
        }
        const memory = getPlaceMemory?.() ?? createGenericVisualPlaceMemory()
        const located = locateVisualPlace(memory, lastObservation?.frameMetrics, {
          matchThreshold: typeof payload.matchThreshold === 'number'
            ? payload.matchThreshold
            : tuning.perception.placeMatchThreshold,
          ambiguityMargin: typeof payload.ambiguityMargin === 'number'
            ? payload.ambiguityMargin
            : tuning.perception.placeAmbiguityMargin,
          darkFrameLuminance: tuning.perception.darkFrameLuminance,
        })
        lastLocateResult = { ...located, afterHash: beforeHash }
        return {
          requestId,
          toolId: 'tool.memory-locate-frame',
          capability,
          inspectedAt: new Date().toISOString(),
          data: located,
          stateRevisionBefore: beforeHash ?? 'none',
          stateRevisionAfter: beforeHash ?? 'none',
          stateMutated: false,
          evidenceRefs,
        }
      },
    },
  }

  const buildTopologySummary = (requestedSceneId?: string): VisualPlaceTopologySummary => {
    const activeObs = getLatestObservation?.() ?? lastObservation
    if (isPromptModeV3OrNewer(tuning.promptMode) && activeObs?.surfaceMode !== 'pixel' && getStateGraph) {
      const targetScene = requestedSceneId ?? getCurrentSceneKey?.() ?? activeObs?.layerV2?.sceneKey
      const unified = queryUnifiedStateGraphTopology(getStateGraph(), targetScene)
      return {
        currentPlaceId: unified.currentSceneKey,
        knownPlaceCount: unified.knownSceneCount,
        landmarkPlaceIds: [],
        outgoingTransitions: unified.outgoingTransitions.map(edge => ({
          actionKey: edge.actionSig,
          toPlaceId: edge.toSceneKey,
          count: edge.count,
          isLargeJump: false,
        })),
        blockedActions: unified.blockedActions,
        unexploredActions: unified.unexploredActions,
        ...(unified.nearestFrontier
          ? {
              nearestFrontier: {
                targetPlaceId: unified.nearestFrontier.targetSceneKey,
                unexploredActions: unified.nearestFrontier.unexploredActions,
                path: unified.nearestFrontier.path.map(p => ({
                  fromPlaceId: p.fromSceneKey,
                  actionKey: p.actionSig,
                  toPlaceId: p.toSceneKey,
                })),
              },
            }
          : {}),
        summaryText: unified.summaryText,
      }
    }
    const memory = getPlaceMemory?.() ?? createGenericVisualPlaceMemory()
    const locatedId = requestedSceneId ?? locateVisualPlace(memory, activeObs?.frameMetrics, {
      matchThreshold: tuning.perception.placeMatchThreshold,
      ambiguityMargin: tuning.perception.placeAmbiguityMargin,
      darkFrameLuminance: tuning.perception.darkFrameLuminance,
    }).placeId
    return queryVisualPlaceTopology(memory, {
      currentPlaceId: locatedId,
      availableKeys: activeObs?.availableKeys,
    })
  }

  let lastTopologyResult: (VisualPlaceTopologySummary & { afterHash?: string }) | undefined
  const queryTopologyAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.memory-query-topology',
      kind: 'executor',
      capabilities: [agentToolInspectCapability('memory.query_topology')],
      inputSchemaVersion: 'atomic-memory-query-topology-request/v1',
      outputSchemaVersion: 'atomic-memory-query-topology-result/v1',
      priority: 88,
      sideEffects: [],
      preconditions: [],
      interruptEvents: ['unexpected_state_mutation'],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.memory-query-topology',
        capability,
        mutationMode: 'read_only',
        stateRevisionBefore: (getLatestObservation?.() ?? lastObservation)?.surfaceHash,
        input,
        expectedEffects: ['state_topology_queried'],
        forbiddenEffects: ['read_only_inspect_mutated_state'],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const beforeHash = (getLatestObservation?.() ?? lastObservation)?.surfaceHash
        const payload = (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as {
          placeId?: string
          sceneKey?: string
        }
        const topology = buildTopologySummary(payload.sceneKey ?? payload.placeId)
        lastTopologyResult = { ...topology, afterHash: beforeHash }
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.memory-query-topology',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: ['memory.query_topology'],
          evidenceRefs: prepared.evidenceRefs,
        }
      },
      verify: ({ prepared, dispatch, observation, evidenceRefs }): AgentToolVerificationReceipt => {
        const data = (observation ?? lastTopologyResult) as { afterHash?: string } | undefined
        const afterHash = data?.afterHash ?? prepared.stateRevisionBefore
        const mutated = prepared.stateRevisionBefore !== undefined
          && afterHash !== undefined
          && prepared.stateRevisionBefore !== afterHash
        const raw: AgentToolVerificationReceipt = {
          transactionId: prepared.transactionId,
          toolId: 'tool.memory-query-topology',
          status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
          observedAt: new Date().toISOString(),
          observedEffects: dispatch.status === 'dispatched' ? ['state_topology_queried'] : [],
          unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['state_topology_queried'],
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
      inspect: async ({ requestId, capability, input, evidenceRefs }): Promise<AgentToolInspectResult<VisualPlaceTopologySummary>> => {
        const beforeHash = (getLatestObservation?.() ?? lastObservation)?.surfaceHash
        const payload = (input && typeof input === 'object' ? input : {}) as {
          placeId?: string
          sceneKey?: string
        }
        const topology = buildTopologySummary(payload.sceneKey ?? payload.placeId)
        lastTopologyResult = { ...topology, afterHash: beforeHash }
        return {
          requestId,
          toolId: 'tool.memory-query-topology',
          capability,
          inspectedAt: new Date().toISOString(),
          data: topology,
          stateRevisionBefore: beforeHash ?? 'none',
          stateRevisionAfter: beforeHash ?? 'none',
          stateMutated: false,
          evidenceRefs,
        }
      },
    },
  }

  const actAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.ui-act',
      kind: 'executor',
      capabilities: [agentToolCapability('ui.act')],
      inputSchemaVersion: 'atomic-ui-act-request/v1',
      outputSchemaVersion: 'atomic-ui-act-receipt/v1',
      priority: 100,
      sideEffects: ['surface.input'],
      preconditions: ['ui.observe.available'],
      interruptEvents: ['forbidden_control_blocked', 'unexpected_effect'],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => {
        const payload = (input && typeof input === 'object' ? input : {}) as {
          stateRevisionBefore?: string
        }
        return {
          transactionId,
          toolId: 'tool.ui-act',
          capability,
          mutationMode: 'commit',
          stateRevisionBefore: payload.stateRevisionBefore ?? lastObservation?.surfaceHash,
          input,
          expectedEffects: ['action_dispatched'],
          forbiddenEffects: ['forbidden_control_blocked'],
          evidenceRefs,
          status: 'prepared',
          preparedAt: new Date().toISOString(),
        }
      },
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const payload = (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as {
          action?: AtomicUiAction
          observation?: AtomicSurfaceObservation
          settleMs?: number
        }
        const action = payload.action
        if (!action) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.ui-act',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: 'ui.act requires action payload.',
            evidenceRefs: prepared.evidenceRefs,
          }
        }

        const trustedKernelObs = (payload as Record<PropertyKey, unknown>)[KERNEL_TRUSTED_OBSERVATION_SYMBOL] as AtomicSurfaceObservation | undefined
        const obs = trustedKernelObs
          ?? (getLatestObservation
            ? (getLatestObservation() ?? lastObservation ?? await driver.observe())
            : (lastObservation ?? payload.observation ?? await driver.observe()))
        const boundAction = resolveImplicitSoleTextboxAction(action, obs?.elements ?? [])
        const normalizedAction = normalizeRawPointerActionCoordinates(boundAction, obs?.viewport)
        const driverAction = resolveSynthesizedElementPointerAction(normalizedAction, obs?.elements ?? [], obs?.viewport)
        const auditElements = obs?.safetyAuditElements?.length
          ? [...obs.elements, ...obs.safetyAuditElements]
          : (obs?.elements ?? [])
        const blocked = actionMatchesForbiddenPattern(
          normalizedAction,
          auditElements,
          safetyPolicy.forbiddenTextPatterns,
          obs?.viewport,
        ) ?? (driverAction !== normalizedAction
          ? actionMatchesForbiddenPattern(
              driverAction,
              auditElements,
              safetyPolicy.forbiddenTextPatterns,
              obs?.viewport,
            )
          : undefined)
        if (blocked) {
          lastActResult = obs
            ? {
                dispatched: false,
                actionSummary: `blocked:${blocked}`,
                blockedByPolicy: blocked,
                unexpectedEffects: ['forbidden_control_blocked'],
                afterObservation: obs,
                evidenceRefs: [`policy-blocked:${blocked}`],
              }
            : undefined
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.ui-act',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: `Blocked by safetyPolicy.forbiddenTextPatterns: ${blocked}`,
            evidenceRefs: prepared.evidenceRefs,
          }
        }

        const consequenceViolation = checkActionConsequenceViolation(
          normalizedAction,
          auditElements,
          lexicon,
          consequencePolicy,
          obs?.viewport,
        ) ?? (driverAction !== normalizedAction
          ? checkActionConsequenceViolation(
              driverAction,
              auditElements,
              lexicon,
              consequencePolicy,
              obs?.viewport,
            )
          : undefined)
        if (consequenceViolation) {
          const effectTag = `consequence_blocked:${consequenceViolation.consequence}`
          lastActResult = obs
            ? {
                dispatched: false,
                actionSummary: `blocked:${effectTag}`,
                unexpectedEffects: [effectTag],
                afterObservation: obs,
                evidenceRefs: [`consequence-blocked:${consequenceViolation.consequence}:${consequenceViolation.label}`],
              }
            : undefined
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.ui-act',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: `Blocked by consequencePolicy (${consequenceViolation.consequence}): ${consequenceViolation.label}`,
            evidenceRefs: prepared.evidenceRefs,
          }
        }

        const res = await driver.executeAction({
          action: driverAction,
          forbiddenTextPatterns: safetyPolicy.forbiddenTextPatterns,
          settleMs: payload.settleMs,
        })
        lastActResult = res
        if (res.afterObservation)
          lastObservation = res.afterObservation

        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.ui-act',
          status: res.dispatched ? 'dispatched' : 'failed',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: res.dispatched ? [res.actionSummary] : [],
          message: res.error ?? (res.blockedByPolicy ? `Blocked by policy: ${res.blockedByPolicy}` : undefined),
          ...(res.refRebound ? { metadata: { refRebound: res.refRebound } } : {}),
          evidenceRefs: [...prepared.evidenceRefs, ...res.evidenceRefs],
        }
      },
      verify: ({ prepared, dispatch, observation, evidenceRefs }): AgentToolVerificationReceipt => {
        const res = (observation ?? lastActResult) as AtomicActionExecutionResult | undefined
        if (dispatch.status !== 'dispatched' || !res || !res.dispatched) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.ui-act',
            status: 'contradicted',
            observedAt: new Date().toISOString(),
            observedEffects: [],
            unmetExpectedEffects: prepared.expectedEffects,
            unexpectedEffects: res?.blockedByPolicy ? ['forbidden_control_blocked'] : (res?.unexpectedEffects ?? []),
            stateRevisionAfter: res?.afterObservation.surfaceHash,
            stateMutated: false,
            evidenceRefs: [...evidenceRefs, ...(res?.evidenceRefs ?? [])],
          }
        }

        const revChanged = prepared.stateRevisionBefore !== undefined
          && res.afterObservation.surfaceHash !== prepared.stateRevisionBefore
        const unexpectedEffects = [...(res.unexpectedEffects ?? [])]
        return verifyToolTransactionWithMutationGuard({
          prepared,
          dispatch,
          verification: {
            transactionId: prepared.transactionId,
            toolId: 'tool.ui-act',
            status: unexpectedEffects.length > 0 ? 'unexpected_effect' : 'confirmed',
            observedAt: new Date().toISOString(),
            observedEffects: ['action_dispatched', ...(revChanged ? ['surface_changed'] : [])],
            unmetExpectedEffects: [],
            unexpectedEffects,
            stateRevisionAfter: res.afterObservation.surfaceHash,
            stateMutated: revChanged,
            evidenceRefs: [...evidenceRefs, ...res.evidenceRefs],
          },
        })
      },
    },
  }

  const runMacroAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.ui-run-macro',
      kind: 'executor',
      capabilities: [agentToolCapability('ui.run_macro')],
      inputSchemaVersion: 'atomic-ui-run-macro-request/v1',
      outputSchemaVersion: 'atomic-ui-act-receipt/v1',
      priority: 95,
      sideEffects: ['surface.input'],
      preconditions: ['ui.observe.available'],
      interruptEvents: ['forbidden_control_blocked', 'unexpected_effect'],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => {
        const payload = (input && typeof input === 'object' ? input : {}) as {
          stateRevisionBefore?: string
        }
        return {
          transactionId,
          toolId: 'tool.ui-run-macro',
          capability,
          mutationMode: 'commit',
          stateRevisionBefore: payload.stateRevisionBefore ?? lastObservation?.surfaceHash,
          input,
          expectedEffects: ['macro_completed'],
          forbiddenEffects: ['forbidden_control_blocked'],
          evidenceRefs,
          status: 'prepared',
          preparedAt: new Date().toISOString(),
        }
      },
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const payload = (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as {
          macroId?: string
          steps?: readonly AtomicMacroStep[]
          observation?: AtomicSurfaceObservation
        }
        const trustedKernelObs = (payload as Record<PropertyKey, unknown>)[KERNEL_TRUSTED_OBSERVATION_SYMBOL] as AtomicSurfaceObservation | undefined
        if (Array.isArray(payload.steps) && payload.steps.length > 0 && (getMacro || getSkill || getLatestObservation)) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.ui-run-macro',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: 'Unregistered inline macro steps are disallowed in ui.run_macro; register via memory.register_macro first.',
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const skillEntry = payload.macroId && getSkill ? getSkill(payload.macroId) : undefined
        if (skillEntry) {
          const initialObs = trustedKernelObs ?? getLatestObservation?.() ?? lastObservation ?? await driver.observe()
          lastObservation = initialObs
          const skillRes = await executeClosedLoopSkill({
            spec: skillEntry.spec,
            driver,
            initialObservation: initialObs,
            safetyPolicy,
            tuning,
            consequenceLexicon: lexicon,
            consequencePolicy,
            entityTable: getEntityTable?.(),
            stateGraph: getStateGraph?.(),
            onMicroStepObservation,
            checkMicroStepInterrupt,
          })
          lastObservation = skillRes.afterObservation
          lastMacroResult = skillRes
          onSkillOutcome?.(skillEntry.spec.skillId, skillRes)
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.ui-run-macro',
            status: skillRes.dispatched ? 'dispatched' : 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: skillRes.deliveredActions,
            message: skillRes.error,
            evidenceRefs: [...prepared.evidenceRefs, ...skillRes.evidenceRefs],
          }
        }

        const macro = payload.macroId && getMacro ? getMacro(payload.macroId) : undefined
        const steps = macro?.steps ?? (!getMacro && !getSkill && !getLatestObservation ? payload.steps : undefined) ?? []
        if (steps.length === 0) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.ui-run-macro',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: `Unknown or empty macro: ${payload.macroId ?? '(inline)'}`,
            evidenceRefs: prepared.evidenceRefs,
          }
        }

        let currentObs = trustedKernelObs ?? getLatestObservation?.() ?? lastObservation ?? await driver.observe()
        lastObservation = currentObs
        const delivered: string[] = []
        const allEvidence = [...prepared.evidenceRefs]
        const macroStopEffects: string[] = []

        for (const step of steps) {
          const forbiddenStep = findForbiddenPatternMatch(
            [step.nameIncludes, step.value, step.text, step.key],
            safetyPolicy.forbiddenTextPatterns,
          )
          if (forbiddenStep) {
            lastMacroResult = {
              dispatched: false,
              actionSummary: delivered.join(' -> '),
              blockedByPolicy: forbiddenStep,
              unexpectedEffects: ['forbidden_control_blocked'],
              afterObservation: currentObs,
              evidenceRefs: allEvidence,
            }
            return {
              transactionId: prepared.transactionId,
              toolId: 'tool.ui-run-macro',
              status: 'failed',
              dispatchedAt: new Date().toISOString(),
              deliveredActions: delivered,
              message: `Macro step blocked by policy: ${forbiddenStep}`,
              evidenceRefs: allEvidence,
            }
          }

          const stepConsequenceViolation = checkMacroStepConsequenceViolation(
            step,
            lexicon,
            consequencePolicy,
          )
          if (stepConsequenceViolation) {
            const effectTag = `consequence_blocked:${stepConsequenceViolation.consequence}`
            lastMacroResult = {
              dispatched: false,
              actionSummary: delivered.join(' -> '),
              unexpectedEffects: [effectTag],
              afterObservation: currentObs,
              evidenceRefs: allEvidence,
            }
            return {
              transactionId: prepared.transactionId,
              toolId: 'tool.ui-run-macro',
              status: 'failed',
              dispatchedAt: new Date().toISOString(),
              deliveredActions: delivered,
              message: `Macro step blocked by consequencePolicy (${stepConsequenceViolation.consequence}): ${stepConsequenceViolation.label}`,
              evidenceRefs: allEvidence,
            }
          }

          const resolved = resolveMacroStepAction(step, currentObs.elements)
          if (!resolved) {
            if (step.optional)
              continue
            lastMacroResult = {
              dispatched: false,
              actionSummary: delivered.join(' -> '),
              error: `Macro could not locate element for step ${JSON.stringify(step)}`,
              afterObservation: currentObs,
              evidenceRefs: allEvidence,
            }
            return {
              transactionId: prepared.transactionId,
              toolId: 'tool.ui-run-macro',
              status: 'failed',
              dispatchedAt: new Date().toISOString(),
              deliveredActions: delivered,
              message: `Macro element not found for step: ${step.nameIncludes ?? step.op}`,
              evidenceRefs: allEvidence,
            }
          }

          const driverStepAction = resolveSynthesizedElementPointerAction(resolved, currentObs.elements, currentObs.viewport)
          const currentAuditElements = currentObs.safetyAuditElements?.length
            ? [...currentObs.elements, ...currentObs.safetyAuditElements]
            : currentObs.elements
          const blockedAction = actionMatchesForbiddenPattern(
            resolved,
            currentAuditElements,
            safetyPolicy.forbiddenTextPatterns,
            currentObs.viewport,
          ) ?? (driverStepAction !== resolved
            ? actionMatchesForbiddenPattern(
                driverStepAction,
                currentAuditElements,
                safetyPolicy.forbiddenTextPatterns,
                currentObs.viewport,
              )
            : undefined)
          if (blockedAction) {
            lastMacroResult = {
              dispatched: false,
              actionSummary: delivered.join(' -> '),
              blockedByPolicy: blockedAction,
              unexpectedEffects: ['forbidden_control_blocked'],
              afterObservation: currentObs,
              evidenceRefs: allEvidence,
            }
            return {
              transactionId: prepared.transactionId,
              toolId: 'tool.ui-run-macro',
              status: 'failed',
              dispatchedAt: new Date().toISOString(),
              deliveredActions: delivered,
              message: `Macro action blocked by policy: ${blockedAction}`,
              evidenceRefs: allEvidence,
            }
          }

          const resolvedConsequenceViolation = checkActionConsequenceViolation(
            resolved,
            currentAuditElements,
            lexicon,
            consequencePolicy,
            currentObs.viewport,
          ) ?? (driverStepAction !== resolved
            ? checkActionConsequenceViolation(
                driverStepAction,
                currentAuditElements,
                lexicon,
                consequencePolicy,
                currentObs.viewport,
              )
            : undefined)
          if (resolvedConsequenceViolation) {
            const effectTag = `consequence_blocked:${resolvedConsequenceViolation.consequence}`
            lastMacroResult = {
              dispatched: false,
              actionSummary: delivered.join(' -> '),
              unexpectedEffects: [effectTag],
              afterObservation: currentObs,
              evidenceRefs: allEvidence,
            }
            return {
              transactionId: prepared.transactionId,
              toolId: 'tool.ui-run-macro',
              status: 'failed',
              dispatchedAt: new Date().toISOString(),
              deliveredActions: delivered,
              message: `Macro target blocked by consequencePolicy (${resolvedConsequenceViolation.consequence}): ${resolvedConsequenceViolation.label}`,
              evidenceRefs: allEvidence,
            }
          }

          const execRes = await driver.executeAction({
            action: driverStepAction,
            forbiddenTextPatterns: safetyPolicy.forbiddenTextPatterns,
          })
          currentObs = execRes.afterObservation
          lastObservation = currentObs
          // `M13-1-R5 P0-04 B` & `M13-Int-FINAL P0-02`: Invoke `onMicroStepObservation` AND
          // `checkMicroStepInterrupt` IMMEDIATELY after obtaining `afterObservation`, BEFORE `step.optional` `continue`!
          await onMicroStepObservation?.(currentObs, delivered.length + 1)
          allEvidence.push(...execRes.evidenceRefs)
          if (execRes.dispatched)
            delivered.push(execRes.actionSummary)

          const homeostaticAbort = await checkMicroStepInterrupt?.(currentObs, delivered.length)
          if (homeostaticAbort?.interrupt) {
            macroStopEffects.push(homeostaticAbort.effectTag ?? 'macro_stopped_homeostatic_survival')
            break
          }

          if (!execRes.dispatched) {
            if (step.optional)
              continue
            lastMacroResult = {
              ...execRes,
              actionSummary: delivered.join(' -> ') || execRes.actionSummary,
              evidenceRefs: allEvidence,
            }
            return {
              transactionId: prepared.transactionId,
              toolId: 'tool.ui-run-macro',
              status: 'failed',
              dispatchedAt: new Date().toISOString(),
              deliveredActions: delivered,
              message: execRes.error ?? 'Macro step execution failed',
              evidenceRefs: allEvidence,
            }
          }

          const diffRatio = currentObs.diffFromPrevious?.pixelDiffRatio
          if (
            step.stopOnNoVisualChange
            && ((diffRatio !== undefined && diffRatio < tuning.perception.pixelStaticDiff)
              || (diffRatio === undefined && currentObs.diffFromPrevious?.changed === false))
          ) {
            macroStopEffects.push('macro_stopped_no_visual_change')
            break
          }
          if (
            step.stopOnLargeVisualJump
            && diffRatio !== undefined
            && diffRatio > tuning.perception.pixelSceneCutDiff
          ) {
            macroStopEffects.push('macro_stopped_scene_jump')
            break
          }
        }

        lastMacroResult = {
          dispatched: true,
          actionSummary: `macro:${payload.macroId ?? 'inline'}(${delivered.join(' -> ')})`,
          unexpectedEffects: macroStopEffects,
          afterObservation: currentObs,
          evidenceRefs: allEvidence,
        }
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.ui-run-macro',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: delivered,
          evidenceRefs: allEvidence,
        }
      },
      verify: ({ prepared, dispatch, observation, evidenceRefs }): AgentToolVerificationReceipt => {
        const res = (observation ?? lastMacroResult) as AtomicActionExecutionResult | undefined
        if (dispatch.status !== 'dispatched' || !res || !res.dispatched) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.ui-run-macro',
            status: 'contradicted',
            observedAt: new Date().toISOString(),
            observedEffects: [],
            unmetExpectedEffects: prepared.expectedEffects,
            unexpectedEffects: res?.blockedByPolicy ? ['forbidden_control_blocked'] : (res?.unexpectedEffects ?? []),
            stateRevisionAfter: res?.afterObservation.surfaceHash,
            stateMutated: false,
            evidenceRefs: [...evidenceRefs, ...(res?.evidenceRefs ?? [])],
          }
        }
        const revChanged = prepared.stateRevisionBefore !== undefined
          && res.afterObservation.surfaceHash !== prepared.stateRevisionBefore
        const unexpectedEffects = res.unexpectedEffects ?? []
        return verifyToolTransactionWithMutationGuard({
          prepared,
          dispatch,
          verification: {
            transactionId: prepared.transactionId,
            toolId: 'tool.ui-run-macro',
            status: unexpectedEffects.length > 0 ? 'unexpected_effect' : 'confirmed',
            observedAt: new Date().toISOString(),
            observedEffects: ['macro_completed', ...(revChanged ? ['surface_changed'] : [])],
            unmetExpectedEffects: [],
            unexpectedEffects,
            stateRevisionAfter: res.afterObservation.surfaceHash,
            stateMutated: revChanged,
            evidenceRefs: [...evidenceRefs, ...res.evidenceRefs],
          },
        })
      },
    },
  }

  let lastInspectZoneSummary: { text: string, afterHash?: string } | undefined
  const inspectZoneAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.ui-inspect-zone',
      kind: 'executor',
      capabilities: [agentToolInspectCapability('ui.inspect_zone')],
      inputSchemaVersion: 'atomic-ui-inspect-zone-request/v1',
      outputSchemaVersion: 'atomic-ui-inspect-zone-result/v1',
      priority: 89,
      sideEffects: [],
      preconditions: [],
      interruptEvents: ['unexpected_state_mutation'],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.ui-inspect-zone',
        capability,
        mutationMode: 'read_only',
        stateRevisionBefore: (getLatestObservation?.() ?? lastObservation)?.surfaceHash,
        input,
        expectedEffects: ['zone_elements_inspected'],
        forbiddenEffects: ['read_only_inspect_mutated_state'],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        const obs = getLatestObservation?.() ?? lastObservation ?? await driver.observe({ includeScreenshot: false })
        lastObservation = obs
        const payload = (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as {
          zone?: string
        }
        const targetZone = payload.zone?.trim().toLowerCase()
        const byZone = new Map<string, AtomicUiElement[]>()
        for (const el of obs.elements) {
          const z = el.zone ?? classifyElementZone(el, obs.viewport)
          const list = byZone.get(z) ?? []
          list.push(el)
          byZone.set(z, list)
        }
        let summaryText: string
        const matchedZoneKey = targetZone
          ? [...byZone.keys()].find(k => k.toLowerCase() === targetZone || k.toLowerCase().includes(targetZone))
          : undefined
        if (matchedZoneKey) {
          const items = byZone.get(matchedZoneKey) ?? []
          const enabledCount = items.filter(e => !e.disabled).length
          const disabledCount = items.length - enabledCount
          const lines = items.slice(0, 40).map(formatZoneInspectLine)
          summaryText = `Zone "${matchedZoneKey}" (${enabledCount} enabled, ${disabledCount} disabled):\n${lines.join('\n')}`
        }
        else {
          const overview = [...byZone.entries()].map(([z, items]) => {
            const en = items.filter(e => !e.disabled).length
            return `${z}: ${en} enabled / ${items.length} total`
          })
          summaryText = `Available zones (${byZone.size}): ${overview.join(' | ')}`
        }
        lastInspectZoneSummary = { text: summaryText, afterHash: obs.surfaceHash }
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.ui-inspect-zone',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: ['ui.inspect_zone'],
          evidenceRefs: prepared.evidenceRefs,
        }
      },
      verify: ({ prepared, dispatch, observation, evidenceRefs }): AgentToolVerificationReceipt => {
        const data = (typeof observation === 'string'
          ? { text: observation, afterHash: prepared.stateRevisionBefore }
          : (observation ?? lastInspectZoneSummary)) as { text?: string, afterHash?: string } | undefined
        const afterHash = data?.afterHash ?? prepared.stateRevisionBefore
        const mutated = prepared.stateRevisionBefore !== undefined
          && afterHash !== undefined
          && prepared.stateRevisionBefore !== afterHash
        const raw: AgentToolVerificationReceipt = {
          transactionId: prepared.transactionId,
          toolId: 'tool.ui-inspect-zone',
          status: dispatch.status === 'dispatched' ? 'confirmed' : 'contradicted',
          observedAt: new Date().toISOString(),
          observedEffects: dispatch.status === 'dispatched' ? ['zone_elements_inspected'] : [],
          unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['zone_elements_inspected'],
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
      inspect: async ({ requestId, capability, input, evidenceRefs }): Promise<AgentToolInspectResult<string>> => {
        const beforeObs = getLatestObservation?.() ?? lastObservation
        const beforeHash = beforeObs?.surfaceHash
        const obs = beforeObs ?? await driver.observe({ includeScreenshot: false })
        lastObservation = obs
        const payload = (input && typeof input === 'object' ? input : {}) as {
          zone?: string
        }
        const targetZone = payload.zone?.trim().toLowerCase()
        const byZone = new Map<string, AtomicUiElement[]>()
        for (const el of obs.elements) {
          const z = el.zone ?? classifyElementZone(el, obs.viewport)
          const list = byZone.get(z) ?? []
          list.push(el)
          byZone.set(z, list)
        }
        let summaryText: string
        const matchedZoneKey = targetZone
          ? [...byZone.keys()].find(k => k.toLowerCase() === targetZone || k.toLowerCase().includes(targetZone))
          : undefined
        if (matchedZoneKey) {
          const items = byZone.get(matchedZoneKey) ?? []
          const enabledCount = items.filter(e => !e.disabled).length
          const disabledCount = items.length - enabledCount
          const lines = items.slice(0, 40).map(formatZoneInspectLine)
          summaryText = `Zone "${matchedZoneKey}" (${enabledCount} enabled, ${disabledCount} disabled):\n${lines.join('\n')}`
        }
        else {
          const overview = [...byZone.entries()].map(([z, items]) => {
            const en = items.filter(e => !e.disabled).length
            return `${z}: ${en} enabled / ${items.length} total`
          })
          summaryText = `Available zones (${byZone.size}): ${overview.join(' | ')}`
        }
        lastInspectZoneSummary = { text: summaryText, afterHash: obs.surfaceHash }
        return {
          requestId,
          toolId: 'tool.ui-inspect-zone',
          capability,
          inspectedAt: new Date().toISOString(),
          data: summaryText.slice(0, 1800),
          stateRevisionBefore: beforeHash ?? obs.surfaceHash,
          stateRevisionAfter: obs.surfaceHash,
          stateMutated: beforeHash !== undefined && beforeHash !== obs.surfaceHash,
          evidenceRefs,
        }
      },
    },
  }

  let lastCheckpointResult: SessionCheckpointRecord | undefined
  const checkpointAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.session-checkpoint',
      kind: 'executor',
      capabilities: [agentToolCapability('session.checkpoint')],
      inputSchemaVersion: 'atomic-session-checkpoint-request/v1',
      outputSchemaVersion: 'atomic-session-checkpoint-receipt/v1',
      priority: 87,
      sideEffects: ['session.checkpoint'],
      preconditions: [],
      interruptEvents: [],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.session-checkpoint',
        capability,
        mutationMode: 'commit',
        stateRevisionBefore: (getLatestObservation?.() ?? lastObservation)?.surfaceHash,
        input,
        expectedEffects: ['checkpoint_saved'],
        forbiddenEffects: [],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        if (!driver.checkpoint) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.session-checkpoint',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: 'Driver does not implement checkpoint().',
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const payload = (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as {
          label?: string
        }
        const label = payload.label?.trim() || 'branch'
        const saved = await driver.checkpoint(label)
        const currObs = getLatestObservation?.() ?? lastObservation
        const rec: SessionCheckpointRecord = {
          slotId: saved.slotId,
          label,
          sceneKey: getCurrentSceneKey?.() ?? currObs?.layerV2?.sceneKey,
          surfaceHash: currObs?.surfaceHash,
          savedAt: new Date().toISOString(),
        }
        lastCheckpointResult = rec
        params.onCheckpointSaved?.(rec)
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.session-checkpoint',
          status: 'dispatched',
          dispatchedAt: rec.savedAt,
          deliveredActions: [`session.checkpoint:${rec.slotId}(${label})`],
          evidenceRefs: [...prepared.evidenceRefs, `checkpoint:${rec.slotId}`],
        }
      },
      verify: ({ prepared, dispatch, evidenceRefs }): AgentToolVerificationReceipt => ({
        transactionId: prepared.transactionId,
        toolId: 'tool.session-checkpoint',
        status: dispatch.status === 'dispatched' && lastCheckpointResult ? 'confirmed' : 'contradicted',
        observedAt: new Date().toISOString(),
        observedEffects: dispatch.status === 'dispatched' ? ['checkpoint_saved'] : [],
        unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['checkpoint_saved'],
        unexpectedEffects: [],
        stateRevisionAfter: lastCheckpointResult?.surfaceHash ?? prepared.stateRevisionBefore,
        stateMutated: false,
        evidenceRefs,
      }),
    },
  }

  let lastRestoredObs: AtomicSurfaceObservation | undefined
  const restoreAdapter: AgentToolAdapterRegistration = {
    manifest: {
      componentId: 'tool.session-restore',
      kind: 'executor',
      capabilities: [agentToolCapability('session.restore')],
      inputSchemaVersion: 'atomic-session-restore-request/v1',
      outputSchemaVersion: 'atomic-session-restore-receipt/v1',
      priority: 86,
      sideEffects: ['session.restore', 'surface.input'],
      preconditions: [],
      interruptEvents: [],
    },
    implementation: {
      prepare: ({ transactionId, capability, input, evidenceRefs }): AgentPreparedToolCall => ({
        transactionId,
        toolId: 'tool.session-restore',
        capability,
        mutationMode: 'commit',
        stateRevisionBefore: (getLatestObservation?.() ?? lastObservation)?.surfaceHash,
        input,
        expectedEffects: ['checkpoint_restored'],
        forbiddenEffects: [],
        evidenceRefs,
        status: 'prepared',
        preparedAt: new Date().toISOString(),
      }),
      execute: async (prepared): Promise<AgentToolDispatchReceipt> => {
        if (!driver.restore) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.session-restore',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: 'Driver does not implement restore().',
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        if (params.runPolicy?.checkpoint === 'recovery' && params.isRecoveryRestoreAllowed && !params.isRecoveryRestoreAllowed()) {
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.session-restore',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: 'RunPolicy checkpoint="recovery" permits restore only when recovering from an active stall or diagnostic alert.',
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const payload = (prepared.input && typeof prepared.input === 'object' ? prepared.input : {}) as {
          slotId?: string
          reason?: string
        }
        const availableCheckpoints = params.getCheckpoints?.()
        const rawRequestedSlot = payload.slotId?.trim()
        let slotId = rawRequestedSlot || params.getLatestCheckpointSlotId?.()
        if (availableCheckpoints) {
          if (availableCheckpoints.length === 0) {
            lastRestoredObs = undefined
            return {
              transactionId: prepared.transactionId,
              toolId: 'tool.session-restore',
              status: 'failed',
              dispatchedAt: new Date().toISOString(),
              deliveredActions: [],
              message: 'Cannot restore: no checkpoint has been saved yet in this session.',
              evidenceRefs: prepared.evidenceRefs,
            }
          }
          if (slotId && !availableCheckpoints.some(c => c.slotId === slotId)) {
            const byLabel = [...availableCheckpoints].reverse().find(
              c => c.label.toLowerCase() === slotId!.toLowerCase(),
            )
            if (byLabel) {
              slotId = byLabel.slotId
            }
            else {
              lastRestoredObs = undefined
              const validIds = availableCheckpoints.map(c => `${c.slotId}(${c.label})`).join(', ')
              return {
                transactionId: prepared.transactionId,
                toolId: 'tool.session-restore',
                status: 'failed',
                dispatchedAt: new Date().toISOString(),
                deliveredActions: [],
                message: `Unknown checkpoint slotId "${slotId}". Valid saved checkpoints: [${validIds}]. Retry session.restore with an exact saved slotId.`,
                evidenceRefs: prepared.evidenceRefs,
              }
            }
          }
        }
        if (!slotId) {
          lastRestoredObs = undefined
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.session-restore',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: 'No checkpoint slotId provided and no prior checkpoint exists in this session.',
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        let restoreRes: { observation?: AtomicSurfaceObservation } | void
        try {
          restoreRes = await driver.restore(slotId)
        }
        catch (err) {
          lastRestoredObs = undefined
          const msg = err instanceof Error ? err.message : String(err)
          return {
            transactionId: prepared.transactionId,
            toolId: 'tool.session-restore',
            status: 'failed',
            dispatchedAt: new Date().toISOString(),
            deliveredActions: [],
            message: `Checkpoint restore failed for "${slotId}": ${msg}`,
            evidenceRefs: prepared.evidenceRefs,
          }
        }
        const prevObs = getLatestObservation?.() ?? lastObservation
        const restoredObs = restoreRes?.observation ?? await driver.observe({
          includeScreenshot: prevObs?.surfaceMode === 'pixel',
        })
        lastObservation = restoredObs
        lastRestoredObs = restoredObs
        await params.onCheckpointRestored?.({ slotId, observation: restoredObs, reason: payload.reason })
        return {
          transactionId: prepared.transactionId,
          toolId: 'tool.session-restore',
          status: 'dispatched',
          dispatchedAt: new Date().toISOString(),
          deliveredActions: [`session.restore:${slotId}`],
          evidenceRefs: [...prepared.evidenceRefs, `restore:${slotId}`],
        }
      },
      verify: ({ prepared, dispatch, evidenceRefs }): AgentToolVerificationReceipt => ({
        transactionId: prepared.transactionId,
        toolId: 'tool.session-restore',
        status: dispatch.status === 'dispatched' && Boolean(lastRestoredObs) ? 'confirmed' : 'contradicted',
        observedAt: new Date().toISOString(),
        observedEffects: dispatch.status === 'dispatched' ? ['checkpoint_restored'] : [],
        unmetExpectedEffects: dispatch.status === 'dispatched' ? [] : ['checkpoint_restored'],
        unexpectedEffects: [],
        stateRevisionAfter: lastRestoredObs?.surfaceHash ?? prepared.stateRevisionBefore,
        stateMutated: prepared.stateRevisionBefore !== undefined
          && lastRestoredObs?.surfaceHash !== undefined
          && prepared.stateRevisionBefore !== lastRestoredObs.surfaceHash,
        evidenceRefs,
      }),
    },
  }

  // Guardrail 1: Expose session.checkpoint & session.restore ONLY when both the driver
  // declares checkpoint capability AND RunPolicy.checkpoint !== 'forbidden'.
  const checkpointAllowed = isPromptModeV3OrNewer(tuning.promptMode)
    && Boolean(driver.capabilities?.checkpoint && driver.checkpoint && driver.restore)
    && (params.runPolicy?.checkpoint ?? 'forbidden') !== 'forbidden'

  return [
    observeAdapter,
    screenshotAdapter,
    ocrAdapter,
    locateFrameAdapter,
    // NOTICE: Only register `memory.query_topology` in `v2-structured`, `v2.2`, and `v3.0+` modes so
    // `v1-sft-compat` (and frozen historical `v2.1` golden fixtures) preserve byte-exact tool descriptors.
    ...(tuning.promptMode === 'v2-structured' || tuning.promptMode === 'v2.2' || isPromptModeV3OrNewer(tuning.promptMode) ? [queryTopologyAdapter] : []),
    ...(isPromptModeV3OrNewer(tuning.promptMode) ? [inspectZoneAdapter] : []),
    ...(checkpointAllowed ? [checkpointAdapter, restoreAdapter] : []),
    actAdapter,
    runMacroAdapter,
  ]
}
