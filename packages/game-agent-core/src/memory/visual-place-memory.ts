import type { AtomicFrameMetrics } from '../contracts/surface'

import { DEFAULT_RUNTIME_TUNING } from '../contracts/tuning'

export interface VisualPlaceActionStats {
  changed: number
  unchanged: number
  jumped: number
}

export interface VisualPlaceTransitionEdge {
  toPlaceId: string
  count: number
  lastStep: number
  isLargeJump: boolean
}

export interface VisualPlaceAnchor {
  placeId: string
  perceptualHash: string
  firstSeenStep: number
  lastSeenStep: number
  visitCount: number
  label?: string
  isLandmark?: boolean
  actionOutcomes?: Record<string, VisualPlaceActionStats>
  /** Directed state-transition edges: `actionKey -> toPlaceId -> edgeStats`. */
  transitions?: Record<string, Record<string, VisualPlaceTransitionEdge>>
}

export interface VisualPlaceLocationResult {
  status: 'matched' | 'ambiguous' | 'novel' | 'transitioning' | 'unavailable'
  placeId?: string
  label?: string
  distance?: number
  runnerUpDistance?: number
  visitCount?: number
  candidates?: Array<{ placeId: string, distance: number, label?: string }>
  knownPlaceCount: number
  reason?: string
}

export interface VisualPlaceTopologyStep {
  fromPlaceId: string
  actionKey: string
  toPlaceId: string
}

export interface VisualPlaceTopologySummary {
  currentPlaceId?: string
  knownPlaceCount: number
  landmarkPlaceIds: string[]
  outgoingTransitions: Array<{
    actionKey: string
    toPlaceId: string
    count: number
    isLargeJump: boolean
  }>
  blockedActions: string[]
  unexploredActions: string[]
  nearestFrontier?: {
    targetPlaceId: string
    unexploredActions: string[]
    path: VisualPlaceTopologyStep[]
  }
  summaryText: string
}

export interface GenericVisualPlaceMemory {
  nextId: number
  anchors: VisualPlaceAnchor[]
}

const POPCOUNT = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4] as const
const DEFAULT_EXPLORATION_KEYS = ['up', 'down', 'left', 'right'] as const

export function createGenericVisualPlaceMemory(): GenericVisualPlaceMemory {
  return {
    nextId: 1,
    anchors: [],
  }
}

/**
 * Computes a 64-bit horizontal difference hash (9x8 grid) from a grayscale pixel buffer.
 */
export function computeDifferenceHashFromGrayscale(
  pixels: Uint8Array,
  width: number,
  height: number,
): string {
  const cols = 9
  const rows = 8
  if (width < 2 || height < 1 || pixels.length < width * height)
    return ''

  const sample = (gx: number, gy: number): number => {
    if (width === cols && height === rows)
      return pixels[gy * cols + gx] ?? 0
    const sx = Math.min(width - 1, Math.floor((gx * width) / cols))
    const sy = Math.min(height - 1, Math.floor((gy * height) / rows))
    return pixels[sy * width + sx] ?? 0
  }

  let hex = ''
  let nibble = 0
  let nibbleBits = 0
  for (let y = 0; y < rows; y += 1) {
    for (let x = 0; x < cols - 1; x += 1) {
      const bit = sample(x, y) > sample(x + 1, y) ? 1 : 0
      nibble = (nibble << 1) | bit
      nibbleBits += 1
      if (nibbleBits === 4) {
        hex += nibble.toString(16)
        nibble = 0
        nibbleBits = 0
      }
    }
  }
  return hex
}

export function hammingDistanceHex(left: string, right: string): number {
  if (!left || !right || left.length !== right.length)
    return Number.POSITIVE_INFINITY

  let distance = 0
  for (let i = 0; i < left.length; i += 1) {
    const a = Number.parseInt(left[i]!, 16)
    const b = Number.parseInt(right[i]!, 16)
    if (Number.isNaN(a) || Number.isNaN(b))
      return Number.POSITIVE_INFINITY
    distance += POPCOUNT[a ^ b]!
  }
  return distance
}

/**
 * Queries advisory visual place identity without throwing or mutating anchors.
 * Dark transition frames and near-tied candidates fail safe to non-poisoning statuses.
 */
export function locateVisualPlace(
  memory: GenericVisualPlaceMemory,
  metrics?: AtomicFrameMetrics,
  options: {
    matchThreshold?: number
    ambiguityMargin?: number
    darkFrameLuminance?: number
  } = {},
): VisualPlaceLocationResult {
  const knownPlaceCount = memory.anchors.length
  if (!metrics?.perceptualHash) {
    return {
      status: 'unavailable',
      knownPlaceCount,
      reason: 'no_perceptual_hash',
    }
  }

  const darkThreshold = options.darkFrameLuminance ?? DEFAULT_RUNTIME_TUNING.perception.darkFrameLuminance
  const isDark = Boolean(metrics.isDarkFrame)
    || (metrics.meanLuminance !== undefined && metrics.meanLuminance < darkThreshold)
  if (isDark) {
    return {
      status: 'transitioning',
      knownPlaceCount,
      reason: 'dark_frame',
    }
  }

  const matchThreshold = options.matchThreshold ?? DEFAULT_RUNTIME_TUNING.perception.placeMatchThreshold
  const ambiguityMargin = options.ambiguityMargin ?? DEFAULT_RUNTIME_TUNING.perception.placeAmbiguityMargin

  const ranked = memory.anchors
    .map(anchor => ({
      anchor,
      distance: hammingDistanceHex(metrics.perceptualHash!, anchor.perceptualHash),
    }))
    .filter(item => Number.isFinite(item.distance))
    .sort((a, b) => a.distance - b.distance)

  const best = ranked[0]
  if (!best || best.distance > matchThreshold) {
    return {
      status: 'novel',
      knownPlaceCount,
      ...(best ? { distance: best.distance } : {}),
    }
  }

  const runnerUp = ranked[1]
  if (
    runnerUp
    && runnerUp.distance <= matchThreshold
    && (runnerUp.distance - best.distance) < ambiguityMargin
  ) {
    return {
      status: 'ambiguous',
      distance: best.distance,
      runnerUpDistance: runnerUp.distance,
      candidates: ranked.slice(0, 3).map(entry => ({
        placeId: entry.anchor.placeId,
        distance: entry.distance,
        label: entry.anchor.label,
      })),
      knownPlaceCount,
      reason: 'multiple_close_visual_anchors',
    }
  }

  return {
    status: 'matched',
    placeId: best.anchor.placeId,
    label: best.anchor.label,
    distance: best.distance,
    visitCount: best.anchor.visitCount,
    knownPlaceCount,
  }
}

function computeLandmarkScore(anchor: VisualPlaceAnchor): number {
  const outDegree = Object.keys(anchor.transitions ?? {}).length
  return anchor.visitCount + outDegree * 2 + (anchor.label ? 4 : 0)
}

function evictVisualPlaceAnchorsWithLandmarkProtection(
  anchors: readonly VisualPlaceAnchor[],
  maxAnchors: number,
  maxLandmarks: number,
): VisualPlaceAnchor[] {
  if (anchors.length <= maxAnchors)
    return [...anchors]

  // Cap protected landmarks so repeated battle/portal jumps cannot starve fresh anchors
  const effectiveLandmarkBudget = Math.max(0, Math.min(maxLandmarks, Math.max(1, maxAnchors - 1)))
  const protectedLandmarkIds = new Set(
    anchors
      .filter(a => a.isLandmark)
      .sort((a, b) => computeLandmarkScore(b) - computeLandmarkScore(a) || b.lastSeenStep - a.lastSeenStep)
      .slice(0, effectiveLandmarkBudget)
      .map(a => a.placeId),
  )

  const sorted = [...anchors].sort((a, b) => {
    const aProtected = protectedLandmarkIds.has(a.placeId) ? 1 : 0
    const bProtected = protectedLandmarkIds.has(b.placeId) ? 1 : 0
    if (aProtected !== bProtected)
      return aProtected - bProtected
    return a.lastSeenStep - b.lastSeenStep
  })
  const keptSet = new Set(sorted.slice(sorted.length - maxAnchors).map(item => item.placeId))
  return anchors.filter(item => keptSet.has(item.placeId))
}

/**
 * Updates advisory place memory only on clean matched or novel frames.
 * Dark transitions and ambiguous matches never overwrite or append anchors.
 */
export function recordVisualPlace(
  memory: GenericVisualPlaceMemory,
  metrics: AtomicFrameMetrics | undefined,
  stepIndex: number,
  label?: string,
  options?: {
    matchThreshold?: number
    ambiguityMargin?: number
    darkFrameLuminance?: number
    maxAnchors?: number
    maxLandmarks?: number
    isLandmark?: boolean
  },
): { memory: GenericVisualPlaceMemory, result: VisualPlaceLocationResult } {
  const located = locateVisualPlace(memory, metrics, options)
  if (
    located.status === 'unavailable'
    || located.status === 'transitioning'
    || located.status === 'ambiguous'
    || !metrics?.perceptualHash
  ) {
    return { memory, result: located }
  }

  if (located.status === 'matched' && located.placeId) {
    let updatedVisitCount = (located.visitCount ?? 1) + 1
    const anchors = memory.anchors.map((anchor) => {
      if (anchor.placeId !== located.placeId)
        return anchor
      updatedVisitCount = anchor.visitCount + 1
      return {
        ...anchor,
        lastSeenStep: stepIndex,
        visitCount: updatedVisitCount,
        ...(label ? { label } : {}),
        ...((options?.isLandmark || label) ? { isLandmark: true } : {}),
      }
    })
    return {
      memory: {
        ...memory,
        anchors,
      },
      result: {
        ...located,
        visitCount: updatedVisitCount,
      },
    }
  }

  const newPlaceId = `place-${String(memory.nextId).padStart(3, '0')}`
  const nextAnchor: VisualPlaceAnchor = {
    placeId: newPlaceId,
    perceptualHash: metrics.perceptualHash,
    firstSeenStep: stepIndex,
    lastSeenStep: stepIndex,
    visitCount: 1,
    ...(label ? { label } : {}),
    ...((options?.isLandmark || label) ? { isLandmark: true } : {}),
  }

  const maxAnchors = options?.maxAnchors ?? DEFAULT_RUNTIME_TUNING.perception.maxVisualPlaceAnchors
  const maxLandmarks = options?.maxLandmarks ?? DEFAULT_RUNTIME_TUNING.perception.maxVisualPlaceLandmarks
  const anchors = evictVisualPlaceAnchorsWithLandmarkProtection(
    [...memory.anchors, nextAnchor],
    maxAnchors,
    maxLandmarks,
  )

  return {
    memory: {
      nextId: memory.nextId + 1,
      anchors,
    },
    result: {
      ...located,
      status: 'novel',
      placeId: newPlaceId,
      visitCount: 1,
      knownPlaceCount: anchors.length,
    },
  }
}

/**
 * Records observed pixel-surface movement/transition affordances per key at an anchor place.
 */
export function recordVisualPlaceActionOutcome(
  memory: GenericVisualPlaceMemory,
  placeId: string | undefined,
  actionKey: string,
  outcome: 'changed' | 'unchanged' | 'jumped',
): GenericVisualPlaceMemory {
  const normalizedKey = actionKey.trim().toLowerCase()
  if (!placeId || !normalizedKey)
    return memory

  let matched = false
  const anchors = memory.anchors.map((anchor) => {
    if (anchor.placeId !== placeId)
      return anchor
    matched = true
    const prevStats = anchor.actionOutcomes?.[normalizedKey] ?? { changed: 0, unchanged: 0, jumped: 0 }
    return {
      ...anchor,
      ...(outcome === 'jumped' ? { isLandmark: true } : {}),
      actionOutcomes: {
        ...anchor.actionOutcomes,
        [normalizedKey]: {
          ...prevStats,
          [outcome]: prevStats[outcome] + 1,
        },
      },
    }
  })

  return matched ? { ...memory, anchors } : memory
}

/**
 * Records a directed state-transition edge (`fromPlaceId --actionKey--> toPlaceId`)
 * so the state graph can answer frontier and shortest-backtrack queries across
 * spatial maps, menu graphs, and branching dialogue screens alike.
 */
export function recordVisualPlaceTransition(
  memory: GenericVisualPlaceMemory,
  params: {
    fromPlaceId: string | undefined
    toPlaceId: string | undefined
    actionKey: string
    stepIndex: number
    isLargeJump?: boolean
  },
): GenericVisualPlaceMemory {
  const normalizedKey = params.actionKey.trim().toLowerCase()
  const { fromPlaceId, toPlaceId } = params
  if (!fromPlaceId || !toPlaceId || !normalizedKey || fromPlaceId === toPlaceId)
    return memory

  const isPortal = Boolean(params.isLargeJump)
  let updated = false
  const anchors = memory.anchors.map((anchor) => {
    if (anchor.placeId === fromPlaceId) {
      updated = true
      const byAction = anchor.transitions?.[normalizedKey] ?? {}
      const prevEdge = byAction[toPlaceId]
      const nextEdge: VisualPlaceTransitionEdge = {
        toPlaceId,
        count: (prevEdge?.count ?? 0) + 1,
        lastStep: params.stepIndex,
        isLargeJump: Boolean(prevEdge?.isLargeJump || isPortal),
      }
      return {
        ...anchor,
        ...(isPortal ? { isLandmark: true } : {}),
        transitions: {
          ...anchor.transitions,
          [normalizedKey]: {
            ...byAction,
            [toPlaceId]: nextEdge,
          },
        },
      }
    }
    if (isPortal && anchor.placeId === toPlaceId && !anchor.isLandmark) {
      updated = true
      return {
        ...anchor,
        isLandmark: true,
      }
    }
    return anchor
  })

  return updated ? { ...memory, anchors } : memory
}

const UNAMBIGUOUS_DIRECTIONAL_KEYS = new Set<string>([
  'up',
  'down',
  'left',
  'right',
  'arrowup',
  'arrowdown',
  'arrowleft',
  'arrowright',
  'kp_up',
  'kp_down',
  'kp_left',
  'kp_right',
  'north',
  'south',
  'east',
  'west',
  'w',
  's',
])

/**
 * Checks whether a key token represents spatial directional navigation rather than
 * confirm/cancel/menu interaction (`a`, `b`, `start`, `select`, `Enter`, `Space`).
 * Treats `a` and `d` as directional ONLY when `availableKeys` explicitly declares WASD (`w` and `s`).
 */
export function isDirectionalNavigationKey(
  rawKey: string,
  availableKeys?: readonly string[],
): boolean {
  const k = rawKey.trim().toLowerCase()
  if (!k)
    return false
  if (UNAMBIGUOUS_DIRECTIONAL_KEYS.has(k))
    return true
  if ((k === 'a' || k === 'd') && availableKeys && availableKeys.length > 0) {
    const normSet = new Set(availableKeys.map(item => item.trim().toLowerCase()))
    return normSet.has('w') && normSet.has('s') && normSet.has('d')
  }
  return false
}

/**
 * Detects whether an observation currently has a dialogue/message box overlay open so
 * dialogue box open/close visual diffs never pollute spatial place passability.
 */
export function observationHasDialogueOverlay(
  obs: {
    hasActiveDialog?: boolean
    visibleTextBlocks?: ReadonlyArray<{ region: string, text: string }>
    layerV2?: { ocrBlocks?: ReadonlyArray<{ zone?: string, text: string }> }
  } | undefined,
): boolean {
  if (!obs)
    return false
  if (obs.hasActiveDialog)
    return true
  if (obs.visibleTextBlocks?.some(b => /dialog|bottom|textbox|message/i.test(b.region) && b.text.trim().length > 0))
    return true
  if (obs.layerV2?.ocrBlocks?.some(b => b.zone === 'bottom_dialog' && b.text.trim().length > 0))
    return true
  return false
}

function getCandidateNavigationKeys(availableKeys?: readonly string[]): string[] {
  if (!availableKeys || availableKeys.length === 0)
    return [...DEFAULT_EXPLORATION_KEYS]
  const normalized = availableKeys.map(k => k.trim().toLowerCase()).filter(Boolean)
  const directional = normalized.filter(k => isDirectionalNavigationKey(k, normalized))
  return directional.length > 0 ? directional : normalized.slice(0, 6)
}

function computeAnchorUnexploredActions(
  anchor: VisualPlaceAnchor,
  candidateKeys: readonly string[],
  minBlockedUnchangedCount = 2,
): string[] {
  const outcomes = anchor.actionOutcomes ?? {}
  const transitions = anchor.transitions ?? {}
  return candidateKeys.filter((key) => {
    const stats = outcomes[key]
    const hasSettledOutcome = Boolean(
      stats && (stats.changed > 0 || stats.jumped > 0 || stats.unchanged >= minBlockedUnchangedCount),
    )
    const hasEdge = Boolean(transitions[key] && Object.keys(transitions[key]!).length > 0)
    return !hasSettledOutcome && !hasEdge
  })
}

/**
 * Queries the state-transition graph around `currentPlaceId` for outgoing edges,
 * verified blocked actions, untried actions, and the BFS shortest path along
 * known edges to the nearest frontier state with unexplored actions.
 */
export function queryVisualPlaceTopology(
  memory: GenericVisualPlaceMemory,
  params: {
    currentPlaceId?: string
    availableKeys?: readonly string[]
    minBlockedUnchangedCount?: number
    directionalOnly?: boolean
  } = {},
): VisualPlaceTopologySummary {
  const minBlocked = Math.max(1, params.minBlockedUnchangedCount ?? 2)
  const directionalOnly = params.directionalOnly !== false
  const anchorById = new Map(memory.anchors.map(a => [a.placeId, a]))
  const candidateKeys = getCandidateNavigationKeys(params.availableKeys)
  const landmarkPlaceIds = memory.anchors.filter(a => a.isLandmark).map(a => a.placeId)
  const current = params.currentPlaceId ? anchorById.get(params.currentPlaceId) : undefined

  if (!current) {
    return {
      currentPlaceId: params.currentPlaceId,
      knownPlaceCount: memory.anchors.length,
      landmarkPlaceIds,
      outgoingTransitions: [],
      blockedActions: [],
      unexploredActions: candidateKeys,
      summaryText: `knownPlaces=${memory.anchors.length} | currentPlace=unmatched | untried=[${candidateKeys.join(', ')}]`,
    }
  }

  const outgoingTransitions: VisualPlaceTopologySummary['outgoingTransitions'] = []
  for (const [actionKey, targets] of Object.entries(current.transitions ?? {})) {
    if (directionalOnly && !isDirectionalNavigationKey(actionKey, params.availableKeys))
      continue
    const bestEdge = Object.values(targets).sort((a, b) => b.count - a.count || b.lastStep - a.lastStep)[0]
    if (bestEdge) {
      outgoingTransitions.push({
        actionKey,
        toPlaceId: bestEdge.toPlaceId,
        count: bestEdge.count,
        isLargeJump: bestEdge.isLargeJump,
      })
    }
  }

  const blockedActions = Object.entries(current.actionOutcomes ?? {})
    .filter(([key, stats]) =>
      (!directionalOnly || isDirectionalNavigationKey(key, params.availableKeys))
      && stats.unchanged >= minBlocked
      && stats.changed === 0
      && stats.jumped === 0,
    )
    .map(([key]) => key)

  const unexploredActions = computeAnchorUnexploredActions(current, candidateKeys, minBlocked)

  let nearestFrontier: VisualPlaceTopologySummary['nearestFrontier']
  if (unexploredActions.length === 0 && memory.anchors.length > 1) {
    const visited = new Set<string>([current.placeId])
    const queue: Array<{ placeId: string, path: VisualPlaceTopologyStep[] }> = [
      { placeId: current.placeId, path: [] },
    ]
    while (queue.length > 0) {
      const node = queue.shift()!
      const anchor = anchorById.get(node.placeId)
      if (!anchor)
        continue
      if (node.placeId !== current.placeId) {
        const frontierUntried = computeAnchorUnexploredActions(anchor, candidateKeys, minBlocked)
        if (frontierUntried.length > 0) {
          nearestFrontier = {
            targetPlaceId: node.placeId,
            unexploredActions: frontierUntried,
            path: node.path,
          }
          break
        }
      }
      for (const [actionKey, targets] of Object.entries(anchor.transitions ?? {})) {
        const bestEdge = Object.values(targets).sort((a, b) => b.count - a.count || b.lastStep - a.lastStep)[0]
        if (!bestEdge || visited.has(bestEdge.toPlaceId) || !anchorById.has(bestEdge.toPlaceId))
          continue
        visited.add(bestEdge.toPlaceId)
        queue.push({
          placeId: bestEdge.toPlaceId,
          path: [
            ...node.path,
            {
              fromPlaceId: node.placeId,
              actionKey,
              toPlaceId: bestEdge.toPlaceId,
            },
          ],
        })
      }
    }
  }

  const edgeDesc = outgoingTransitions.map(e => `${e.actionKey}->${e.toPlaceId}${e.isLargeJump ? '(jump)' : ''}`).join(', ') || 'none'
  const frontierDesc = nearestFrontier
    ? ` | nearestFrontier=${nearestFrontier.targetPlaceId} via [${nearestFrontier.path.map(p => p.actionKey).join(' -> ')}] untried=[${nearestFrontier.unexploredActions.join(', ')}]`
    : ''
  const summaryText = `place=${current.placeId} | edges=[${edgeDesc}] | blocked=[${blockedActions.join(', ') || 'none'}] | untried=[${unexploredActions.join(', ') || 'none'}]${frontierDesc}`

  return {
    currentPlaceId: current.placeId,
    knownPlaceCount: memory.anchors.length,
    landmarkPlaceIds,
    outgoingTransitions,
    blockedActions,
    unexploredActions,
    nearestFrontier,
    summaryText,
  }
}

/**
 * Summarizes recorded key affordances (blocked/moved/transitioned) for a matched place anchor.
 */
export function formatVisualPlaceAffordances(
  memory: GenericVisualPlaceMemory,
  placeId: string | undefined,
): string | undefined {
  if (!placeId)
    return undefined
  const anchor = memory.anchors.find(item => item.placeId === placeId)
  if (!anchor?.actionOutcomes)
    return undefined

  const entries = Object.entries(anchor.actionOutcomes)
  if (entries.length === 0)
    return undefined

  const summarizeBucket = (field: keyof VisualPlaceActionStats, label: string): string | undefined => {
    const items = entries
      .filter(([, stats]) => stats[field] > 0)
      .sort((a, b) => b[1][field] - a[1][field] || a[0].localeCompare(b[0]))
      .slice(0, 4)
      .map(([key, stats]) => `${key}(${stats[field]}x)`)
    return items.length > 0 ? `${label}=[${items.join(', ')}]` : undefined
  }

  const parts = [
    summarizeBucket('unchanged', 'blocked'),
    summarizeBucket('changed', 'moved'),
    summarizeBucket('jumped', 'transitioned'),
  ].filter((part): part is string => Boolean(part))

  return parts.length > 0 ? parts.join(' | ') : undefined
}

/**
 * Formats a compact 1–2 line passive spatial topology & directional passability
 * summary for `v2.1` prompts so the agent sees verified blocked, passable, and
 * untried actions plus the nearest unexplored frontier path without invoking a tool.
 */
export function formatPassiveVisualPlaceTopology(
  memory: GenericVisualPlaceMemory,
  params: {
    currentPlaceId?: string
    availableKeys?: readonly string[]
    minBlockedUnchangedCount?: number
    directionalOnly?: boolean
  } = {},
): string | undefined {
  if (!params.currentPlaceId || memory.anchors.length === 0)
    return undefined
  const current = memory.anchors.find(item => item.placeId === params.currentPlaceId)
  if (!current)
    return undefined

  const directionalOnly = params.directionalOnly !== false
  const topo = queryVisualPlaceTopology(memory, params)
  const edgeByKey = new Map(
    topo.outgoingTransitions.map(edge => [
      edge.actionKey,
      `${edge.actionKey}->${edge.toPlaceId}${edge.isLargeJump ? '(jump)' : ''}`,
    ]),
  )
  const passable: string[] = [...edgeByKey.values()]
  for (const [key, stats] of Object.entries(current.actionOutcomes ?? {})) {
    if (directionalOnly && !isDirectionalNavigationKey(key, params.availableKeys))
      continue
    if (!edgeByKey.has(key) && (stats.changed > 0 || stats.jumped > 0))
      passable.push(key)
  }

  const line1 = `Spatial Topology: blocked=[${topo.blockedActions.join(', ') || 'none'}] | passable=[${passable.join(', ') || 'none'}] | untried=[${topo.unexploredActions.join(', ') || 'none'}]`
  if (!topo.nearestFrontier)
    return line1

  const pathStr = topo.nearestFrontier.path.map(step => step.actionKey).join(' -> ')
  const line2 = `Nearest Frontier: ${topo.nearestFrontier.targetPlaceId} via [${pathStr}] untried=[${topo.nearestFrontier.unexploredActions.join(', ')}]`
  return `${line1}\n${line2}`
}
