import type { AtomicUiAction, AtomicUiElement } from '../contracts/surface'

import { resolvePointerViewportPoint } from '../contracts/surface'

export interface StateGraphActionStats {
  changed: number
  unchanged: number
}

export interface StateGraphTransitionEdge {
  toSceneKey: string
  count: number
  lastStep: number
}

export interface StateGraphActionBinding {
  subjectEntityId?: string
  effectFingerprint?: string
  lastObservedStep: number
  lastObservedPhase?: 'before' | 'after'
}

export interface StateGraphNode {
  sceneKey: string
  label?: string
  firstSeenStep: number
  lastSeenStep: number
  visitCount: number
  candidateActions: string[]
  actionStats: Record<string, StateGraphActionStats>
  transitions: Record<string, Record<string, StateGraphTransitionEdge>>
  actionBindings?: Record<string, StateGraphActionBinding>
  restoredFrom?: string[]
}

export interface UnifiedStateGraph {
  nodes: Record<string, StateGraphNode>
}

export interface UnifiedStateGraphPathStep {
  fromSceneKey: string
  actionSig: string
  toSceneKey: string
}

export interface UnifiedStateGraphTopologySummary {
  currentSceneKey?: string
  knownSceneCount: number
  outgoingTransitions: Array<{
    actionSig: string
    toSceneKey: string
    count: number
  }>
  blockedActions: string[]
  unexploredActions: string[]
  nearestFrontier?: {
    targetSceneKey: string
    unexploredActions: string[]
    path: UnifiedStateGraphPathStep[]
  }
  summaryText: string
}

const EPHEMERAL_ACTION_REF_RE = /^(?:e|ov|d)\d+$/i

function quantizeViewportGridCell(
  x: number,
  y: number,
  viewport?: { width: number, height: number },
): string {
  if (viewport && viewport.width > 0 && viewport.height > 0) {
    const col = Math.min(7, Math.max(0, Math.floor((x / viewport.width) * 8)))
    const row = Math.min(7, Math.max(0, Math.floor((y / viewport.height) * 8)))
    return `grid(${col},${row})`
  }
  return `grid(${Math.max(0, Math.floor(x / 64))},${Math.max(0, Math.floor(y / 64))})`
}

function normalizePointerActionForGraph(
  action: AtomicUiAction,
  viewport?: { width: number, height: number },
): AtomicUiAction {
  if (!viewport || viewport.width <= 0 || viewport.height <= 0)
    return action
  if ((action.op === 'click' || action.op === 'hover') && !action.ref && action.x !== undefined && action.y !== undefined) {
    const pt = resolvePointerViewportPoint({ x: action.x, y: action.y, viewport })
    return action.op === 'click'
      ? { op: 'click', x: pt.x, y: pt.y, ...(action.doubleClick !== undefined ? { doubleClick: action.doubleClick } : {}) }
      : { op: 'hover', x: pt.x, y: pt.y }
  }
  if (action.op === 'drag') {
    const hasRawFrom = !action.fromRef && action.fromX !== undefined && action.fromY !== undefined
    const hasRawTo = !action.toRef && action.toX !== undefined && action.toY !== undefined
    if (hasRawFrom && hasRawTo) {
      const fx = action.fromX!
      const fy = action.fromY!
      const tx = action.toX!
      const ty = action.toY!
      const allInNormalizedRange = fx >= 0 && fx <= 1000 && fy >= 0 && fy <= 1000 && tx >= 0 && tx <= 1000 && ty >= 0 && ty <= 1000
      const anyExceedsViewport = fx > viewport.width || fy > viewport.height || tx > viewport.width || ty > viewport.height
      if (allInNormalizedRange && anyExceedsViewport) {
        const fromPt = resolvePointerViewportPoint({ x: fx, y: fy, viewport, forceBothNorm1000: true })
        const toPt = resolvePointerViewportPoint({ x: tx, y: ty, viewport, forceBothNorm1000: true })
        return { ...action, fromX: fromPt.x, fromY: fromPt.y, toX: toPt.x, toY: toPt.y }
      }
      const fromPt = resolvePointerViewportPoint({ x: fx, y: fy, viewport })
      const toPt = resolvePointerViewportPoint({ x: tx, y: ty, viewport })
      return { ...action, fromX: fromPt.x, fromY: fromPt.y, toX: toPt.x, toY: toPt.y }
    }
    if (hasRawFrom) {
      const fromPt = resolvePointerViewportPoint({ x: action.fromX!, y: action.fromY!, viewport })
      return { ...action, fromX: fromPt.x, fromY: fromPt.y }
    }
    if (hasRawTo) {
      const toPt = resolvePointerViewportPoint({ x: action.toX!, y: action.toY!, viewport })
      return { ...action, toX: toPt.x, toY: toPt.y }
    }
  }
  return action
}

function hasDuplicateNormalizedElementLabel(
  elements: readonly AtomicUiElement[] | undefined,
  normalizedLabel: string,
): boolean {
  if (!elements || elements.length < 2)
    return false
  let count = 0
  const needle = normalizedLabel.toLowerCase()
  for (const el of elements) {
    if (el.disabled || el.tag.toLowerCase() === 'canvas')
      continue
    const clean = el.name.replace(/\s+/g, ' ').trim().toLowerCase()
    if (clean === needle) {
      count += 1
      if (count >= 2)
        return true
    }
  }
  return false
}

function resolveCanonicalElementTargetLabel(params: {
  ref?: string
  x?: number
  y?: number
  elements?: readonly AtomicUiElement[]
  viewport?: { width: number, height: number }
  defaultRole?: string
}): string {
  const { ref, x, y, elements, viewport, defaultRole } = params
  let matched = ref && elements ? elements.find(el => el.ref === ref) : undefined

  if (!matched && x !== undefined && y !== undefined && elements && elements.length > 0) {
    let bestArea = Number.POSITIVE_INFINITY
    for (const el of elements) {
      if (el.disabled || el.tag.toLowerCase() === 'canvas')
        continue
      const { bbox } = el
      if (bbox.width <= 0 || bbox.height <= 0)
        continue
      if (x >= bbox.x && x <= bbox.x + bbox.width && y >= bbox.y && y <= bbox.y + bbox.height) {
        const area = bbox.width * bbox.height
        if (area < bestArea) {
          bestArea = area
          matched = el
        }
      }
    }
  }

  if (matched) {
    const cx = matched.bbox.x + matched.bbox.width / 2
    const cy = matched.bbox.y + matched.bbox.height / 2
    const cleanName = matched.name.replace(/\s+/g, ' ').trim()
    if (cleanName && !EPHEMERAL_ACTION_REF_RE.test(cleanName)) {
      if (hasDuplicateNormalizedElementLabel(elements, cleanName))
        return `${cleanName}@${quantizeViewportGridCell(cx, cy, viewport)}`
      return cleanName
    }
    const cleanDesc = (matched.description ?? '').replace(/\s+/g, ' ').trim()
    if (cleanDesc && !EPHEMERAL_ACTION_REF_RE.test(cleanDesc))
      return cleanDesc
    const role = (matched.role || matched.tag || defaultRole || 'target').trim().toLowerCase() || 'target'
    return `${role}@${quantizeViewportGridCell(cx, cy, viewport)}`
  }

  if (x !== undefined && y !== undefined) {
    const prefix = defaultRole ? `${defaultRole.trim().toLowerCase()}@` : ''
    return `${prefix}${quantizeViewportGridCell(x, y, viewport)}`
  }

  return defaultRole ?? 'target'
}

/**
 * Deterministic, ephemeral-ref-free action signature shared symmetrically between
 * Stage 1 (`recordStateGraphScene`) and Stage 6 (`recordStateGraphTransition`) (`M13-1 F4` + `M13-1-R2 P1-08`).
 *
 * Applies the exact same `[0..1000]` -> physical viewport coordinate normalization as
 * `surface-tools.ts` across `click`, `hover`, and `drag`, disambiguates same-label distinct
 * controls via `@grid(col,row)`, strips `press_key` `xN` repeats, and never emits transient
 * `e\d+` / `ov\d+` / `d\d+` element refs.
 */
export function buildCanonicalStateGraphActionSignature(params: {
  action?: AtomicUiAction
  macroId?: string
  elements?: readonly AtomicUiElement[]
  viewport?: { width: number, height: number }
}): string {
  if (params.macroId && params.macroId.trim().length > 0)
    return `macro:${params.macroId.trim()}`
  const rawAction = params.action
  if (!rawAction)
    return ''
  const action = normalizePointerActionForGraph(rawAction, params.viewport)

  switch (action.op) {
    case 'press_key':
      return `press_key ${action.key.trim().toLowerCase()}`
    case 'click':
      return `click ${resolveCanonicalElementTargetLabel({
        ref: action.ref,
        x: action.x,
        y: action.y,
        elements: params.elements,
        viewport: params.viewport,
      })}`
    case 'hover':
      return `hover ${resolveCanonicalElementTargetLabel({
        ref: action.ref,
        x: action.x,
        y: action.y,
        elements: params.elements,
        viewport: params.viewport,
      })}`
    case 'select':
      return `select ${resolveCanonicalElementTargetLabel({
        ref: action.ref,
        elements: params.elements,
        viewport: params.viewport,
      })}=${action.value.trim()}`
    case 'type': {
      const target = resolveCanonicalElementTargetLabel({
        ref: action.ref,
        elements: params.elements,
        viewport: params.viewport,
        defaultRole: 'textbox',
      })
      const cleanText = action.text.replace(/\s+/g, ' ').trim().toLowerCase().slice(0, 48)
      return cleanText ? `type ${target}: ${cleanText}` : `type ${target}`
    }
    case 'drag': {
      const fromLabel = resolveCanonicalElementTargetLabel({
        ref: action.fromRef,
        x: action.fromX,
        y: action.fromY,
        elements: params.elements,
        viewport: params.viewport,
      })
      const toLabel = resolveCanonicalElementTargetLabel({
        ref: action.toRef,
        x: action.toX,
        y: action.toY,
        elements: params.elements,
        viewport: params.viewport,
      })
      return `drag ${fromLabel} -> ${toLabel}`
    }
    case 'scroll': {
      const scrollTarget = action.ref
        ? resolveCanonicalElementTargetLabel({
            ref: action.ref,
            elements: params.elements,
            viewport: params.viewport,
            defaultRole: 'viewport',
          })
        : 'viewport'
      return `scroll ${scrollTarget} (${Math.sign(action.deltaX ?? 0)},${Math.sign(action.deltaY ?? 0)})`
    }
    case 'wait':
      return 'wait'
  }
}

export function createUnifiedStateGraph(): UnifiedStateGraph {
  return {
    nodes: {},
  }
}

export function recordStateGraphScene(
  graph: UnifiedStateGraph,
  params: {
    sceneKey: string
    label?: string
    candidateActions?: readonly string[]
    stepIndex: number
  },
): UnifiedStateGraph {
  const { sceneKey, label, stepIndex } = params
  if (!sceneKey)
    return graph
  const prev = graph.nodes[sceneKey]
  const mergedCandidates = [...new Set([
    ...(prev?.candidateActions ?? []),
    ...(params.candidateActions ?? []).filter(Boolean),
  ])].slice(0, 24)

  const nextNode: StateGraphNode = {
    sceneKey,
    label: label || prev?.label,
    firstSeenStep: prev?.firstSeenStep ?? stepIndex,
    lastSeenStep: stepIndex,
    visitCount: (prev?.visitCount ?? 0) + 1,
    candidateActions: mergedCandidates,
    actionStats: prev?.actionStats ? { ...prev.actionStats } : {},
    transitions: prev?.transitions ? structuredClone(prev.transitions) : {},
    ...(prev?.actionBindings ? { actionBindings: structuredClone(prev.actionBindings) } : {}),
    ...(prev?.restoredFrom ? { restoredFrom: [...prev.restoredFrom] } : {}),
  }

  return {
    nodes: {
      ...graph.nodes,
      [sceneKey]: nextNode,
    },
  }
}

export function recordStateGraphTransition(
  graph: UnifiedStateGraph,
  params: {
    fromSceneKey: string
    toSceneKey?: string
    actionSig: string
    uiChanged: boolean
    stepIndex: number
  },
): UnifiedStateGraph {
  const { fromSceneKey, toSceneKey, actionSig, uiChanged, stepIndex } = params
  if (!fromSceneKey || !actionSig)
    return graph

  const existing = graph.nodes[fromSceneKey] ?? {
    sceneKey: fromSceneKey,
    firstSeenStep: stepIndex,
    lastSeenStep: stepIndex,
    visitCount: 1,
    candidateActions: [],
    actionStats: {},
    transitions: {},
  }

  const prevStat = existing.actionStats[actionSig] ?? { changed: 0, unchanged: 0 }
  const nextStats: Record<string, StateGraphActionStats> = {
    ...existing.actionStats,
    [actionSig]: {
      changed: prevStat.changed + (uiChanged ? 1 : 0),
      unchanged: prevStat.unchanged + (uiChanged ? 0 : 1),
    },
  }

  const nextTransitions = structuredClone(existing.transitions)
  if (uiChanged && toSceneKey && toSceneKey !== fromSceneKey) {
    const byDest = nextTransitions[actionSig] ?? {}
    const prevEdge = byDest[toSceneKey]
    byDest[toSceneKey] = {
      toSceneKey,
      count: (prevEdge?.count ?? 0) + 1,
      lastStep: stepIndex,
    }
    nextTransitions[actionSig] = byDest
  }

  const candidateActions = existing.candidateActions.includes(actionSig)
    ? existing.candidateActions
    : [...existing.candidateActions, actionSig].slice(0, 24)

  return {
    nodes: {
      ...graph.nodes,
      [fromSceneKey]: {
        ...existing,
        lastSeenStep: stepIndex,
        candidateActions,
        actionStats: nextStats,
        transitions: nextTransitions,
      },
    },
  }
}

export function recordStateGraphRestoreEdge(
  graph: UnifiedStateGraph,
  params: {
    restoredToSceneKey: string
    fromSceneKey: string
    stepIndex: number
  },
): UnifiedStateGraph {
  const { restoredToSceneKey, fromSceneKey, stepIndex } = params
  if (!restoredToSceneKey || !fromSceneKey)
    return graph
  const existing = graph.nodes[restoredToSceneKey] ?? {
    sceneKey: restoredToSceneKey,
    firstSeenStep: stepIndex,
    lastSeenStep: stepIndex,
    visitCount: 1,
    candidateActions: [],
    actionStats: {},
    transitions: {},
  }
  const restoredFrom = [...new Set([...(existing.restoredFrom ?? []), fromSceneKey])]
  return {
    nodes: {
      ...graph.nodes,
      [restoredToSceneKey]: {
        ...existing,
        lastSeenStep: stepIndex,
        restoredFrom,
      },
    },
  }
}

const BARE_CANONICAL_PRESS_KEYS = new Set([
  'up',
  'down',
  'left',
  'right',
  'a',
  'b',
  'start',
  'select',
  'enter',
  'space',
  'escape',
  'tab',
])

/**
 * Canonical action-binding lookup/storage key (`M13-1-R8 P1-06`):
 * ensures Pixel directional frontier queries (`'right'`) and executed `press_key` actions
 * (`'press_key right'`) resolve to the exact same canonical key across StateGraph, BFS, Local, and Pixel paths!
 */
export function normalizeCanonicalGraphActionBindingKey(actionSig: string): string {
  const collapsed = actionSig.normalize('NFC').replace(/\s+/g, ' ').trim().toLowerCase()
  if (!collapsed)
    return ''
  if (BARE_CANONICAL_PRESS_KEYS.has(collapsed))
    return `press_key ${collapsed}`
  return collapsed
}

export function recordStateGraphActionBinding(
  graph: UnifiedStateGraph,
  params: {
    sceneKey: string
    actionSig: string
    subjectEntityId?: string
    effectFingerprint?: string
    stepIndex: number
    observedPhase?: 'before' | 'after'
  },
): UnifiedStateGraph {
  const sceneKey = params.sceneKey.trim()
  const rawActionSig = params.actionSig.trim()
  const canonActionKey = normalizeCanonicalGraphActionBindingKey(rawActionSig)
  const subjectEntityId = params.subjectEntityId?.trim() || undefined
  const effectFingerprint = params.effectFingerprint?.trim() || undefined
  if (!sceneKey || !canonActionKey || (!subjectEntityId && !effectFingerprint))
    return graph

  const existing = graph.nodes[sceneKey] ?? {
    sceneKey,
    firstSeenStep: params.stepIndex,
    lastSeenStep: params.stepIndex,
    visitCount: 1,
    candidateActions: [],
    actionStats: {},
    transitions: {},
  }
  const prevBindings = existing.actionBindings ? structuredClone(existing.actionBindings) : {}
  const prevEntry = prevBindings[canonActionKey] ?? prevBindings[rawActionSig] ?? prevBindings[rawActionSig.toLowerCase()]
  // `M13-1-FINAL P1-06`: Require BOTH same step AND matching `observedPhase` (`before` vs `after`) when merging
  // partial probes so `after` probes never cross-contaminate with `before` probes on the same step!
  const sameStepPairedProbe = Boolean(
    prevEntry
    && prevEntry.lastObservedStep === params.stepIndex
    && (params.observedPhase === undefined || prevEntry.lastObservedPhase === params.observedPhase),
  )
  const sameSubjectAsPrev = Boolean(
    subjectEntityId
    && prevEntry?.subjectEntityId
    && prevEntry.subjectEntityId.normalize('NFC').trim().toLowerCase() === subjectEntityId.normalize('NFC').trim().toLowerCase(),
  )
  // `M13-1-R8/FINAL P1-06`: Never inherit a previous subject's `effectFingerprint` onto a different subject (or an
  // unrelated earlier step/phase's partial binding), preventing synthetic `(newSubject, oldEffect)` combinations!
  const resolvedSubject = subjectEntityId
    ?? (sameStepPairedProbe ? prevEntry?.subjectEntityId : undefined)
  const resolvedEffect = effectFingerprint
    ?? ((sameStepPairedProbe && (!subjectEntityId || !prevEntry?.subjectEntityId || sameSubjectAsPrev))
      ? prevEntry?.effectFingerprint
      : undefined)
  const merged: StateGraphActionBinding = {
    ...(resolvedSubject ? { subjectEntityId: resolvedSubject } : {}),
    ...(resolvedEffect ? { effectFingerprint: resolvedEffect } : {}),
    lastObservedStep: params.stepIndex,
    ...(params.observedPhase ? { lastObservedPhase: params.observedPhase } : {}),
  }
  prevBindings[canonActionKey] = merged
  if (rawActionSig !== canonActionKey)
    delete prevBindings[rawActionSig]
  if (rawActionSig.toLowerCase() !== canonActionKey)
    delete prevBindings[rawActionSig.toLowerCase()]

  return {
    nodes: {
      ...graph.nodes,
      [sceneKey]: {
        ...existing,
        actionBindings: prevBindings,
      },
    },
  }
}

export function resolveStateGraphActionBinding(
  graph: UnifiedStateGraph | undefined,
  sceneKey: string | undefined,
  actionSig: string,
): StateGraphActionBinding | undefined {
  if (!graph || !sceneKey || !actionSig.trim())
    return undefined
  const trimmedScene = sceneKey.trim()
  const node = graph.nodes[trimmedScene]
    ?? Object.values(graph.nodes).find(n => n.sceneKey.trim().toLowerCase() === trimmedScene.toLowerCase())
  if (!node?.actionBindings)
    return undefined
  const cleanAct = actionSig.trim()
  const canonAct = normalizeCanonicalGraphActionBindingKey(cleanAct)
  const barePressKey = canonAct.startsWith('press_key ') ? canonAct.slice('press_key '.length) : undefined
  return node.actionBindings[canonAct]
    ?? node.actionBindings[cleanAct]
    ?? node.actionBindings[cleanAct.toLowerCase()]
    ?? (barePressKey ? node.actionBindings[barePressKey] : undefined)
}

export function collectStateGraphActionBindingsMap(
  graph: UnifiedStateGraph | undefined,
  currentSceneKey?: string,
): Record<string, { subjectEntityId?: string, effectFingerprint?: string }> {
  const out: Record<string, { subjectEntityId?: string, effectFingerprint?: string }> = {}
  if (!graph)
    return out
  const normCurrent = currentSceneKey?.trim().toLowerCase()
  for (const node of Object.values(graph.nodes)) {
    if (!node.actionBindings)
      continue
    const normNodeScene = node.sceneKey.trim().toLowerCase()
    for (const [actKey, binding] of Object.entries(node.actionBindings)) {
      const canonAct = normalizeCanonicalGraphActionBindingKey(actKey)
      const entry = {
        ...(binding.subjectEntityId ? { subjectEntityId: binding.subjectEntityId } : {}),
        ...(binding.effectFingerprint ? { effectFingerprint: binding.effectFingerprint } : {}),
      }
      out[`${node.sceneKey}::${actKey}`] = entry
      out[`${normNodeScene}::${actKey.toLowerCase()}`] = entry
      if (canonAct) {
        out[`${normNodeScene}::${canonAct}`] = entry
        if (canonAct.startsWith('press_key '))
          out[`${normNodeScene}::${canonAct.slice('press_key '.length)}`] = entry
      }
      if (normCurrent && normNodeScene === normCurrent) {
        out[actKey] = entry
        out[actKey.toLowerCase()] = entry
        if (canonAct) {
          out[canonAct] = entry
          if (canonAct.startsWith('press_key '))
            out[canonAct.slice('press_key '.length)] = entry
        }
      }
    }
  }
  return out
}

function getUnexploredForNode(node: StateGraphNode): string[] {
  const statEntries = Object.entries(node.actionStats)
  return node.candidateActions.filter((act) => {
    const stat = node.actionStats[act]
    if (stat && (stat.changed > 0 || stat.unchanged > 0))
      return false
    if (act.startsWith('type ') && !act.includes(': ')) {
      const prefix = `${act}: `
      const typedAny = statEntries.some(([k, s]) => k.startsWith(prefix) && (s.changed > 0 || s.unchanged > 0))
      if (typedAny)
        return false
    }
    return true
  })
}

/**
 * Cross-genre BFS topology query over `UnifiedStateGraph` (works identically on
 * `place-xxx` RPG rooms, `domscope-*` web screens, `canvas-choice:*` AVG branches,
 * and `if-room:*` text-adventure rooms).
 */
export function queryUnifiedStateGraphTopology(
  graph: UnifiedStateGraph,
  currentSceneKey?: string,
): UnifiedStateGraphTopologySummary {
  const knownSceneCount = Object.keys(graph.nodes).length
  const currNode = currentSceneKey ? graph.nodes[currentSceneKey] : undefined
  if (!currNode || !currentSceneKey) {
    return {
      currentSceneKey,
      knownSceneCount,
      outgoingTransitions: [],
      blockedActions: [],
      unexploredActions: [],
      summaryText: `StateGraph: ${knownSceneCount} scene(s) recorded; current scene not yet anchored.`,
    }
  }

  const outgoingTransitions: UnifiedStateGraphTopologySummary['outgoingTransitions'] = []
  for (const [actionSig, destMap] of Object.entries(currNode.transitions)) {
    for (const edge of Object.values(destMap)) {
      outgoingTransitions.push({
        actionSig,
        toSceneKey: edge.toSceneKey,
        count: edge.count,
      })
    }
  }

  const blockedActions = Object.entries(currNode.actionStats)
    .filter(([, stat]) => stat.unchanged > 0 && stat.changed === 0)
    .map(([act]) => act)
  const unexploredActions = getUnexploredForNode(currNode)

  let nearestFrontier: UnifiedStateGraphTopologySummary['nearestFrontier']
  if (unexploredActions.length === 0) {
    const queue: Array<{ sceneKey: string, path: UnifiedStateGraphPathStep[] }> = [
      { sceneKey: currentSceneKey, path: [] },
    ]
    const visited = new Set<string>([currentSceneKey])
    while (queue.length > 0) {
      const item = queue.shift()!
      const node = graph.nodes[item.sceneKey]
      if (!node)
        continue
      if (item.sceneKey !== currentSceneKey) {
        const nodeUnexplored = getUnexploredForNode(node)
        if (nodeUnexplored.length > 0) {
          nearestFrontier = {
            targetSceneKey: item.sceneKey,
            unexploredActions: nodeUnexplored,
            path: item.path,
          }
          break
        }
      }
      for (const [act, destMap] of Object.entries(node.transitions)) {
        for (const edge of Object.values(destMap)) {
          if (!visited.has(edge.toSceneKey)) {
            visited.add(edge.toSceneKey)
            queue.push({
              sceneKey: edge.toSceneKey,
              path: [
                ...item.path,
                {
                  fromSceneKey: item.sceneKey,
                  actionSig: act,
                  toSceneKey: edge.toSceneKey,
                },
              ],
            })
          }
        }
      }
    }
  }

  const outStr = outgoingTransitions.length > 0
    ? outgoingTransitions.slice(0, 6).map(e => `${e.actionSig}->${e.toSceneKey}`).join(', ')
    : 'none'
  const unexpStr = unexploredActions.length > 0 ? unexploredActions.slice(0, 6).join(', ') : 'none'
  const blkStr = blockedActions.length > 0 ? blockedActions.slice(0, 6).join(', ') : 'none'
  const frontierStr = nearestFrontier
    ? ` | nearestFrontier=${nearestFrontier.targetSceneKey} via [${nearestFrontier.path.map(p => p.actionSig).join(' -> ')}]`
    : ''

  return {
    currentSceneKey,
    knownSceneCount,
    outgoingTransitions,
    blockedActions,
    unexploredActions,
    ...(nearestFrontier ? { nearestFrontier } : {}),
    summaryText: `StateGraph(${currentSceneKey}, scenes=${knownSceneCount}): edges=[${outStr}] | unexplored=[${unexpStr}] | noEffect=[${blkStr}]${frontierStr}`,
  }
}
