import type {
  AtomicSurfaceObservation,
  AtomicUiAction,
  AtomicUiElement,
} from '../contracts/surface'
import type {
  AtomicAgentArmConfig,
  AtomicAgentArmId,
  AtomicAgentDecisionAudit,
  AtomicAgentMemoryNote,
  AtomicParsedModelResponse,
  AtomicRawObservationSnapshot,
} from '../contracts/trace'
import type { RuntimeTuning } from '../contracts/tuning'
import type { MemoryLifetime } from '../memory/memory-ledger-tool'

export type {
  AgentModelIdentity,
  AtomicAgentArmConfig,
  AtomicAgentArmId,
  AtomicAgentDecisionAudit,
  AtomicAgentMemoryNote,
  AtomicAgentSessionResult,
  AtomicAgentStepTrace,
  AtomicDecisionPayload,
  AtomicModelDecision,
  AtomicParsedModelResponse,
  AtomicProposal,
  AtomicRawLlmAttempt,
  AtomicRawObservationSnapshot,
  AtomicRawTurnRecord,
  AtomicReceipt,
  AtomicTierMemory,
  GenericToolAgentSessionResult,
  GenericToolArmId,
  GenericToolStepTrace,
} from '../contracts/trace'

const THINK_BLOCK_RE = /<think>([\s\S]*?)<\/think>/gi
const ALLOWED_ATOMIC_OPS = new Set(['click', 'select', 'type', 'press_key', 'drag', 'scroll', 'hover', 'wait'])
const ALLOWED_LIFETIMES = new Set<MemoryLifetime>(['turn', 'scene', 'episode', 'persistent'])

export function getAtomicAgentArmConfig(
  armId: AtomicAgentArmId,
  tuning?: RuntimeTuning,
): AtomicAgentArmConfig {
  const tieredMaxTools = tuning?.budgets.maxToolCallsPerTurn ?? 3
  switch (armId) {
    case 'heuristic-smoke':
      return {
        armId,
        useModel: false,
        enableShortCircuit: true,
        alwaysThink: false,
        enableMemory: true,
        enableDiagnostics: true,
        maxToolCallsPerTurn: 0,
      }
    case 'bare-think':
      return {
        armId,
        useModel: true,
        enableShortCircuit: false,
        alwaysThink: true,
        enableMemory: false,
        enableDiagnostics: false,
        maxToolCallsPerTurn: Math.min(1, tieredMaxTools),
      }
    case 'airi-tiered-no-diag':
      return {
        armId,
        useModel: true,
        enableShortCircuit: true,
        alwaysThink: false,
        enableMemory: true,
        enableDiagnostics: false,
        maxToolCallsPerTurn: tieredMaxTools,
      }
    case 'airi-tiered-full':
      return {
        armId,
        useModel: true,
        enableShortCircuit: true,
        alwaysThink: false,
        enableMemory: true,
        enableDiagnostics: true,
        maxToolCallsPerTurn: tieredMaxTools,
      }
  }
}

export function describeAtomicActionTarget(action: AtomicUiAction, elements: readonly AtomicUiElement[]): {
  targetKey?: string
  summary: string
} {
  const findEl = (ref?: string) => (ref ? elements.find(el => el.ref === ref) : undefined)
  switch (action.op) {
    case 'click': {
      const el = findEl(action.ref)
      const label = el?.name || (action.x !== undefined ? `xy(${action.x},${action.y})` : (action.ref ?? 'click'))
      return { targetKey: el?.name || action.ref || `${action.x},${action.y}`, summary: `click ${label}` }
    }
    case 'select': {
      const el = findEl(action.ref)
      return { targetKey: el?.name || action.ref, summary: `select ${el?.name || action.ref}=${action.value}` }
    }
    case 'type': {
      const el = findEl(action.ref)
      return { targetKey: el?.name || action.ref, summary: `type "${action.text.slice(0, 24)}"` }
    }
    case 'press_key': {
      const rep = (action.repeat ?? 1) > 1 ? ` x${action.repeat}` : ''
      return { targetKey: `key:${action.key}`, summary: `press_key ${action.key}${rep}` }
    }
    case 'drag': {
      const fromEl = findEl(action.fromRef)
      const toEl = findEl(action.toRef)
      const label = `${fromEl?.name || action.fromRef || `${action.fromX},${action.fromY}`} -> ${toEl?.name || action.toRef || `${action.toX},${action.toY}`}`
      return { targetKey: toEl?.name || action.toRef || fromEl?.name, summary: `drag ${label}` }
    }
    case 'scroll':
      return { targetKey: action.ref ?? 'viewport', summary: `scroll(${action.deltaX ?? 0},${action.deltaY ?? 0})` }
    case 'hover': {
      const el = findEl(action.ref)
      return { targetKey: el?.name || action.ref, summary: `hover ${el?.name || action.ref || `${action.x},${action.y}`}` }
    }
    case 'wait':
      return { targetKey: 'wait', summary: `wait(${action.ms}ms)` }
  }
}

export function buildAtomicApproachSignatures(params: {
  op: string
  targetKey?: string
  macroId?: string
}): string[] {
  const sigs: string[] = []
  if (params.targetKey) {
    sigs.push(`target:${params.targetKey}`)
    sigs.push(`${params.op}:${params.targetKey}`)
  }
  else {
    sigs.push(`op:${params.op}`)
  }
  if (params.macroId)
    sigs.push(`macro:${params.macroId}`)
  return sigs
}

function parseRawAtomicUiAction(raw: unknown): AtomicUiAction | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw))
    return undefined
  const obj = raw as Record<string, unknown>
  const op = String(obj.op ?? '').trim().toLowerCase()
  if (!ALLOWED_ATOMIC_OPS.has(op))
    return undefined

  const strOrUndef = (v: unknown) => (typeof v === 'string' && v.trim() ? v.trim() : undefined)
  const numOrUndef = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)

  switch (op) {
    case 'click': {
      const ref = strOrUndef(obj.ref)
      const x = numOrUndef(obj.x)
      const y = numOrUndef(obj.y)
      if (!ref && (x === undefined || y === undefined))
        return undefined
      return { op: 'click', ref, x, y, doubleClick: obj.doubleClick === true ? true : undefined }
    }
    case 'hover': {
      const ref = strOrUndef(obj.ref)
      const x = numOrUndef(obj.x)
      const y = numOrUndef(obj.y)
      if (!ref && (x === undefined || y === undefined))
        return undefined
      return { op: 'hover', ref, x, y }
    }
    case 'select': {
      const ref = strOrUndef(obj.ref)
      const value = obj.value !== undefined ? String(obj.value) : undefined
      if (!ref || value === undefined)
        return undefined
      return { op: 'select', ref, value }
    }
    case 'type': {
      const ref = strOrUndef(obj.ref)
      const text = typeof obj.text === 'string' ? obj.text : undefined
      if (text === undefined)
        return undefined
      return { op: 'type', ref, text, submit: obj.submit === true ? true : undefined }
    }
    case 'press_key': {
      const key = strOrUndef(obj.key)
      if (!key)
        return undefined
      const rawRepeat = numOrUndef(obj.repeat)
      const repeat = rawRepeat !== undefined ? Math.min(4, Math.max(1, Math.round(rawRepeat))) : undefined
      const holdMs = numOrUndef(obj.holdMs)
      return { op: 'press_key', key, repeat, holdMs }
    }
    case 'drag': {
      const fromRef = strOrUndef(obj.fromRef)
      const toRef = strOrUndef(obj.toRef)
      const fromX = numOrUndef(obj.fromX)
      const fromY = numOrUndef(obj.fromY)
      const toX = numOrUndef(obj.toX)
      const toY = numOrUndef(obj.toY)
      if (!fromRef && (fromX === undefined || fromY === undefined))
        return undefined
      if (!toRef && (toX === undefined || toY === undefined))
        return undefined
      return { op: 'drag', fromRef, fromX, fromY, toRef, toX, toY }
    }
    case 'scroll':
      return {
        op: 'scroll',
        ref: strOrUndef(obj.ref),
        deltaX: numOrUndef(obj.deltaX),
        deltaY: numOrUndef(obj.deltaY) ?? 320,
      }
    case 'wait':
      return { op: 'wait', ms: Math.min(5000, Math.max(200, numOrUndef(obj.ms) ?? 1200)) }
    default:
      return undefined
  }
}

function stripTrailingJsonCommas(text: string): string {
  return text.replace(/,\s*([}\]])/g, '$1')
}

function extractLastBalancedJsonObject(text: string): string | undefined {
  let depth = 0
  let start = -1
  let inString = false
  let escaped = false
  let lastObject: string | undefined
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]!
    if (escaped) {
      escaped = false
      continue
    }
    if (inString) {
      if (ch === '\\')
        escaped = true
      else if (ch === '"')
        inString = false
      continue
    }
    if (ch === '"') {
      inString = true
      continue
    }
    if (ch === '{') {
      if (depth === 0)
        start = i
      depth += 1
    }
    else if (ch === '}') {
      if (depth > 0) {
        depth -= 1
        if (depth === 0 && start !== -1) {
          lastObject = text.slice(start, i + 1)
          start = -1
        }
      }
    }
  }
  return lastObject
}

export function parseAtomicAgentResponse(
  rawOutput: string,
  validRefs: readonly string[],
  options?: {
    availableKeys?: readonly string[]
  },
): AtomicParsedModelResponse {
  const text = String(rawOutput ?? '')
  const thoughts: string[] = []
  let body = text.replace(THINK_BLOCK_RE, (_full, inner: string) => {
    const trimmed = inner.trim()
    if (trimmed)
      thoughts.push(trimmed)
    return ''
  }).trim()

  const danglingIdx = body.toLowerCase().indexOf('<think>')
  if (danglingIdx !== -1 && !body.toLowerCase().includes('</think>', danglingIdx)) {
    const tail = body.slice(danglingIdx + 7).trim()
    if (tail)
      thoughts.push(tail)
    body = body.slice(0, danglingIdx).trim()
  }

  const thought = thoughts.join('\n').trim()
  if (!body) {
    return {
      ok: false,
      thought,
      parseMode: 'error',
      error: 'Empty JSON body after stripping <think> content.',
    }
  }

  let jsonCandidate: string | undefined
  let fencedMatch = false
  const fenceStart = body.indexOf('```')
  if (fenceStart !== -1) {
    const firstNewline = body.indexOf('\n', fenceStart + 3)
    const fenceEnd = firstNewline !== -1 ? body.indexOf('```', firstNewline + 1) : -1
    if (firstNewline !== -1 && fenceEnd > firstNewline) {
      jsonCandidate = body.slice(firstNewline + 1, fenceEnd).trim()
      fencedMatch = true
    }
  }
  if (!jsonCandidate) {
    const firstBrace = body.indexOf('{')
    const lastBrace = body.lastIndexOf('}')
    if (firstBrace !== -1 && lastBrace > firstBrace)
      jsonCandidate = body.slice(firstBrace, lastBrace + 1)
  }

  if (!jsonCandidate) {
    return {
      ok: false,
      thought,
      parseMode: 'error',
      error: `No JSON object found in model output: ${body.slice(0, 140)}`,
    }
  }

  let parsedRaw: unknown
  let salvaged = false
  try {
    parsedRaw = JSON.parse(jsonCandidate)
  }
  catch (firstErr) {
    try {
      parsedRaw = JSON.parse(stripTrailingJsonCommas(jsonCandidate))
      salvaged = true
    }
    catch {
      const balancedLast = extractLastBalancedJsonObject(body)
      if (balancedLast) {
        try {
          parsedRaw = JSON.parse(stripTrailingJsonCommas(balancedLast))
          salvaged = true
        }
        catch (err) {
          return {
            ok: false,
            thought,
            parseMode: 'error',
            error: `Invalid JSON: ${err instanceof Error ? err.message : String(err)}`,
          }
        }
      }
      else {
        return {
          ok: false,
          thought,
          parseMode: 'error',
          error: `Invalid JSON: ${firstErr instanceof Error ? firstErr.message : String(firstErr)}`,
        }
      }
    }
  }

  if (!parsedRaw || typeof parsedRaw !== 'object' || Array.isArray(parsedRaw)) {
    return {
      ok: false,
      thought,
      parseMode: 'error',
      error: 'Model response JSON must be an object.',
    }
  }

  const record = parsedRaw as Record<string, unknown>
  const parseMode: 'strict' | 'extracted' = !salvaged && (text.trimStart().startsWith('{') || fencedMatch)
    ? 'strict'
    : 'extracted'
  const rationale = String(record.rationale ?? record.plan ?? '').trim() || 'Atomic action selected.'
  const modeRaw = String(record.mode ?? (record.capability ? 'tool_call' : (record.macroId ? 'run_macro' : 'act'))).trim().toLowerCase()

  if (modeRaw === 'tool_call') {
    const capability = String(record.capability ?? '').trim()
    if (!capability) {
      return {
        ok: false,
        thought,
        parseMode: 'error',
        error: 'tool_call requires non-empty capability string.',
      }
    }
    const input = record.input && typeof record.input === 'object' && !Array.isArray(record.input)
      ? record.input as Record<string, unknown>
      : {}
    return {
      ok: true,
      thought,
      parseMode,
      decision: {
        mode: 'tool_call',
        capability,
        input,
        rationale,
      },
    }
  }

  const goalStatusRaw = String(record.goalStatus ?? 'in_progress').trim()
  const goalStatus = (goalStatusRaw === 'achieved' || goalStatusRaw === 'need_long_horizon')
    ? goalStatusRaw
    : 'in_progress'

  const memoryNotes: AtomicAgentMemoryNote[] = Array.isArray(record.memoryNotes)
    ? record.memoryNotes
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        .map(item => ({
          key: String(item.key ?? '').trim(),
          scope: String(item.scope ?? 'general').trim() || 'general',
          fact: String(item.fact ?? '').trim(),
          hidden: Boolean(item.hidden),
          ...(typeof item.lifetime === 'string' && ALLOWED_LIFETIMES.has(item.lifetime as MemoryLifetime)
            ? { lifetime: item.lifetime as MemoryLifetime }
            : {}),
          ...(typeof item.sceneKey === 'string' && item.sceneKey.trim()
            ? { sceneKey: item.sceneKey.trim() }
            : {}),
        }))
        .filter(item => item.key.length > 0 && item.fact.length > 0)
    : []

  let decisionAudit: AtomicAgentDecisionAudit | undefined
  if (record.decisionAudit && typeof record.decisionAudit === 'object' && !Array.isArray(record.decisionAudit)) {
    const rawAudit = record.decisionAudit as Record<string, unknown>
    decisionAudit = {
      diagnosisId: String(rawAudit.diagnosisId ?? '').trim(),
      acknowledgedHypothesisId: String(rawAudit.acknowledgedHypothesisId ?? '').trim(),
      changedApproach: Boolean(rawAudit.changedApproach),
      correctionSummary: String(rawAudit.correctionSummary ?? '').trim(),
      verificationPlan: Array.isArray(rawAudit.verificationPlan)
        ? rawAudit.verificationPlan.map(item => String(item ?? '').trim()).filter(Boolean)
        : [],
    }
  }

  if (modeRaw === 'run_macro') {
    const macroId = String(record.macroId ?? '').trim()
    if (!macroId) {
      return {
        ok: false,
        thought,
        parseMode: 'error',
        error: 'run_macro requires non-empty macroId.',
      }
    }
    return {
      ok: true,
      thought,
      parseMode,
      decision: {
        mode: 'run_macro',
        macroId,
        goalStatus,
        rationale,
        memoryNotes,
        decisionAudit,
      },
    }
  }

  const rawAction = record.action ?? record
  const action = parseRawAtomicUiAction(rawAction)
  if (!action) {
    return {
      ok: false,
      thought,
      parseMode: 'error',
      error: 'Missing or invalid atomic action object.',
    }
  }

  const refSet = new Set(validRefs)
  if ('ref' in action && action.ref && !refSet.has(action.ref)) {
    return {
      ok: false,
      thought,
      parseMode: 'error',
      error: `Element ref "${action.ref}" does not exist in current observation.`,
    }
  }
  if (action.op === 'drag' && ((action.fromRef && !refSet.has(action.fromRef)) || (action.toRef && !refSet.has(action.toRef)))) {
    return {
      ok: false,
      thought,
      parseMode: 'error',
      error: 'Drag fromRef/toRef does not exist in current observation.',
    }
  }

  if (action.op === 'press_key' && options?.availableKeys && options.availableKeys.length > 0) {
    const canonicalByLower = new Map(
      options.availableKeys.map(key => [key.trim().toLowerCase(), key.trim()]),
    )
    const canonical = canonicalByLower.get(action.key.trim().toLowerCase())
    if (!canonical) {
      return {
        ok: false,
        thought,
        parseMode: 'error',
        error: `Undeclared press_key "${action.key}". Allowed keys: [${options.availableKeys.join(', ')}].`,
      }
    }
    action.key = canonical
  }

  return {
    ok: true,
    thought,
    parseMode,
    decision: {
      mode: 'act',
      action,
      goalStatus,
      rationale,
      memoryNotes,
      decisionAudit,
    },
  }
}

function clampNorm1000(val: number, maxDim: number): number {
  if (!Number.isFinite(val) || !Number.isFinite(maxDim) || maxDim <= 0)
    return 0
  return Math.max(0, Math.min(1000, Math.round((val / maxDim) * 1000)))
}

/** Normalize raw viewport coordinates into `[0, 1000]` integer space; leave semantic `ref` / key ops untouched. */
export function normalizeAtomicActionTo1000(
  action: AtomicUiAction,
  viewport: { width: number, height: number },
): Record<string, unknown> {
  const vw = Math.max(1, viewport.width || 1)
  const vh = Math.max(1, viewport.height || 1)
  const out: Record<string, unknown> = { ...action }
  if (typeof out.x === 'number')
    out.x = clampNorm1000(out.x, vw)
  if (typeof out.y === 'number')
    out.y = clampNorm1000(out.y, vh)
  if (typeof out.fromX === 'number')
    out.fromX = clampNorm1000(out.fromX, vw)
  if (typeof out.fromY === 'number')
    out.fromY = clampNorm1000(out.fromY, vh)
  if (typeof out.toX === 'number')
    out.toX = clampNorm1000(out.toX, vw)
  if (typeof out.toY === 'number')
    out.toY = clampNorm1000(out.toY, vh)
  return out
}

/** Strip inline base64 image payloads while preserving full `elements[]`, text blocks, dialog flags, and `[0, 1000]` centers. */
export function stripObservationForRawTrace(obs: AtomicSurfaceObservation): AtomicRawObservationSnapshot {
  const { screenshotBase64: _stripped, ...rest } = obs
  const vw = Math.max(1, obs.viewport?.width || 1)
  const vh = Math.max(1, obs.viewport?.height || 1)
  const elementsNormalizedCenters: Record<string, [number, number]> = {}
  for (const el of obs.elements) {
    if (!el.ref || !el.bbox)
      continue
    elementsNormalizedCenters[el.ref] = [
      clampNorm1000(el.bbox.x + el.bbox.width / 2, vw),
      clampNorm1000(el.bbox.y + el.bbox.height / 2, vh),
    ]
  }
  return {
    ...structuredClone(rest),
    elementsNormalizedCenters,
  }
}
