import type { ConsequenceLexicon } from '../contracts/consequence-policy'
import type { AgentDiagnosticAssessment } from '../contracts/diagnostics'
import type { ZoneTruncationSummary } from '../contracts/observation-v2'
import type {
  AtomicSurfaceObservation,
  AtomicUiAction,
  AtomicUiElement,
  GameValidationProfile,
} from '../contracts/surface'
import type { RuntimeTuning } from '../contracts/tuning'
import type { VisualPlaceLocationResult } from '../memory/visual-place-memory'
import type { AgentToolDescriptor } from '../registry/tool-contract'
import type { DeliberationMode } from './tactical-deliberation'

import {
  DEFAULT_COMMON_UI_LEXICON,
  getEnabledActionButtons,
  isReversibleNavigationButton,
  isSafeFallbackDomElement,
} from '../contracts/consequence-policy'
import {
  DEFAULT_RUNTIME_TUNING,
  isPromptModeV3OrNewer,
  isPromptModeV31OrNewer,
  isPromptModeV32OrNewer,
} from '../contracts/tuning'
import {
  DEFAULT_CANVAS_KEYBOARD_EXPLORATION_KEYS,
  isPureCanvasSurfaceObservation,
} from '../diagnostics/canonical-progress'
import { describeSemanticContextScope } from '../diagnostics/progress-diagnostics'
import { classifyElementZone } from '../perception/scene-key'
import { buildAtomicApproachSignatures } from './response-parser'
import { formatDeliberationGuardrailBlock } from './tactical-deliberation'

function formatElementLine(el: AtomicUiElement, isV3 = false): string {
  const flags: string[] = []
  if (el.disabled)
    flags.push('disabled')
  if (el.inDialog)
    flags.push('in_dialog')
  if (el.inNavigation)
    flags.push('in_nav')
  if (isV3 && el.highlighted)
    flags.push('highlighted')
  if (isV3 && el.containerBadgeDelta && el.containerBadgeDelta.length > 0)
    flags.push(`+badge="${el.containerBadgeDelta.slice(0, 2).join(', ')}"`)
  if (isV3 && el.source === 'ocr')
    flags.push('canvas_target')
  if (el.checked !== undefined)
    flags.push(`checked=${el.checked}`)
  if (el.pressed !== undefined)
    flags.push(`pressed=${el.pressed}`)
  if (el.expanded !== undefined)
    flags.push(`expanded=${el.expanded}`)
  if (el.value !== undefined && el.value !== '')
    flags.push(`val=${el.value}`)
  if (el.options?.length)
    flags.push(`options=[${el.options.slice(0, 12).join(', ')}]`)
  const region = el.regionHint ? ` in(${el.regionHint})` : ''
  const desc = el.description && el.description !== el.name ? ` — ${el.description.slice(0, 90)}` : ''
  const coords = `@${Math.round(el.bbox.x + el.bbox.width / 2)},${Math.round(el.bbox.y + el.bbox.height / 2)}`
  const flagStr = flags.length > 0 ? ` (${flags.join(', ')})` : ''
  return `${el.ref} [${el.role}] "${el.name || el.tag}"${flagStr}${region} ${coords}${desc}`
}

function getZoneOrderRank(zone: string): number {
  if (zone === 'dialog')
    return 0
  if (zone === 'input')
    return 1
  if (zone === 'choices')
    return 2
  if (zone === 'action_panel' || zone.startsWith('aside:'))
    return 3
  if (zone === 'bottom_bar')
    return 4
  if (zone === 'side_panel')
    return 5
  if (zone === 'main_board')
    return 6
  if (zone === 'nav')
    return 99
  return 7
}

export function selectZoneBudgetedElements(params: {
  enabledElements: readonly AtomicUiElement[]
  addedElements?: readonly string[]
  changedElements?: readonly string[]
  viewport: { width: number, height: number }
  maxEnabled: number
  minPerZone: number
}): {
  selected: AtomicUiElement[]
  truncatedZones: ZoneTruncationSummary[]
} {
  const { enabledElements, viewport, maxEnabled, minPerZone } = params
  const addedSet = new Set(params.addedElements ?? [])
  const changedRefs = new Set(
    (params.changedElements ?? [])
      .map(line => /^(e\d+)\[/.exec(line)?.[1])
      .filter((r): r is string => Boolean(r)),
  )

  const indexed = enabledElements.map((el, idx) => {
    const zone = el.zone ?? classifyElementZone(el, viewport)
    const isAddedOrChanged = addedSet.has(`${el.ref}[${el.role}] ${el.name || el.tag}`) || changedRefs.has(el.ref)
    const priority
      = (el.inDialog ? 1000 : 0)
        + (el.highlighted ? 400 : 0)
        + ((el.containerBadgeDelta?.length ?? 0) > 0 ? 300 : 0)
        + (isAddedOrChanged ? 150 : 0)
        + (!el.inNavigation ? 80 : 0)
        + (el.name ? 10 : 0)
    return { el, idx, zone, priority }
  })

  if (indexed.length <= maxEnabled) {
    const sortedAll = [...indexed].sort((a, b) => (b.priority - a.priority) || (a.idx - b.idx))
    return {
      selected: sortedAll.map(item => item.el),
      truncatedZones: [],
    }
  }

  const byZone = new Map<string, typeof indexed>()
  for (const item of indexed) {
    const list = byZone.get(item.zone) ?? []
    list.push(item)
    byZone.set(item.zone, list)
  }
  for (const list of byZone.values())
    list.sort((a, b) => (b.priority - a.priority) || (a.idx - b.idx))

  const orderedZones = [...byZone.keys()].sort((a, b) => getZoneOrderRank(a) - getZoneOrderRank(b))
  const pickedIdxSet = new Set<number>()
  const pickedItems: typeof indexed = []

  // Pass 1: Reserve up to `minPerZone` slots per non-`nav` zone in round-robin order so bottom/choice/input panels never starve even under tight `maxEnabled`
  const nonNavZones = orderedZones.filter(zone => zone !== 'nav')
  for (let round = 0; round < minPerZone && pickedItems.length < maxEnabled; round++) {
    for (const zone of nonNavZones) {
      if (pickedItems.length >= maxEnabled)
        break
      const list = byZone.get(zone) ?? []
      const item = list[round]
      if (!item || pickedIdxSet.has(item.idx))
        continue
      pickedIdxSet.add(item.idx)
      pickedItems.push(item)
    }
  }

  // Pass 2: Fill remaining budget globally by priority score
  if (pickedItems.length < maxEnabled) {
    const remaining = indexed
      .filter(item => !pickedIdxSet.has(item.idx))
      .sort((a, b) => (b.priority - a.priority) || (a.idx - b.idx))
    for (const item of remaining) {
      if (pickedItems.length >= maxEnabled)
        break
      pickedIdxSet.add(item.idx)
      pickedItems.push(item)
    }
  }

  // Pass 3 (`M8.1-1`): For any truncated non-`nav` container zone (such as an 88-card modal `'dialog'`),
  // reserve tail/footer slots via same-zone middle-item swap so footer action buttons are never starved
  // by a homogeneous middle list while preserving exact per-zone and global `maxEnabled` budgets.
  for (const zone of orderedZones) {
    if (zone === 'nav')
      continue
    const zoneList = byZone.get(zone) ?? []
    const zonePicked = pickedItems.filter(it => it.zone === zone)
    if (zoneList.length <= zonePicked.length || zonePicked.length < 2)
      continue

    const isDominantZone = zone === 'dialog' || zonePicked.length >= Math.ceil(maxEnabled / 2)
    const rawTailQuota = isDominantZone
      ? Math.min(4, Math.max(2, minPerZone))
      : Math.min(2, Math.max(2, Math.floor(minPerZone / 2)))
    const tailQuota = zonePicked.length < 4
      ? 1
      : Math.min(rawTailQuota, Math.max(1, Math.floor(zonePicked.length / 3)))

    const zoneByDom = [...zoneList].sort((a, b) => a.idx - b.idx)
    let maxBottomY = 0
    for (const it of zoneByDom) {
      const bottom = it.el.bbox.y + it.el.bbox.height
      if (bottom > maxBottomY)
        maxBottomY = bottom
    }

    const midStart = Math.floor(zoneByDom.length * 0.2)
    const midEnd = Math.max(midStart + 1, Math.floor(zoneByDom.length * 0.8))
    const midSlice = zoneByDom.slice(midStart, midEnd)
    const midNameLengths = midSlice.map(it => it.el.name.trim().length).sort((a, b) => a - b)
    const bulkMedianNameLen = midNameLengths[Math.floor(midNameLengths.length / 2)] ?? 0
    const containerFreq = new Map<string, number>()
    let bulkContainerId: string | undefined
    let bulkContainerMax = 0
    for (const it of midSlice) {
      if (!it.el.containerId)
        continue
      const next = (containerFreq.get(it.el.containerId) ?? 0) + 1
      containerFreq.set(it.el.containerId, next)
      if (next > bulkContainerMax) {
        bulkContainerMax = next
        bulkContainerId = it.el.containerId
      }
    }

    const tailWindowSize = Math.min(
      zoneByDom.length,
      Math.max(tailQuota * 3, Math.ceil(zoneByDom.length * 0.18)),
    )
    const tailWindow = zoneByDom.slice(-tailWindowSize)
    const lastTwoMinIdx = zoneByDom[Math.max(0, zoneByDom.length - 2)]!.idx

    const scoredTail = tailWindow.map((it) => {
      const bottom = it.el.bbox.y + it.el.bbox.height
      const nameLen = it.el.name.trim().length
      let footerScore = 0
      if (maxBottomY > 0 && bottom >= maxBottomY - 64)
        footerScore += 3
      if (nameLen > 0 && nameLen <= 16)
        footerScore += bulkMedianNameLen > 18 ? 3 : 1
      if (bulkContainerId && it.el.containerId && it.el.containerId !== bulkContainerId)
        footerScore += 2
      if (it.idx >= lastTwoMinIdx)
        footerScore += 2
      return { it, footerScore }
    })

    const footerCandidates = scoredTail.filter(item => item.footerScore > 0)
    const rankedTailPool = footerCandidates.length > 0 ? footerCandidates : scoredTail
    rankedTailPool.sort((a, b) =>
      (b.footerScore - a.footerScore)
      || (b.it.priority - a.it.priority)
      || (b.it.idx - a.it.idx),
    )

    const desiredTail = rankedTailPool.slice(0, tailQuota).map(s => s.it)
    const desiredTailIdxSet = new Set(desiredTail.map(it => it.idx))
    const missingTail = desiredTail.filter(it => !pickedIdxSet.has(it.idx))
    if (missingTail.length === 0)
      continue

    // Evictable middle items from the same zone (protecting head `protectedHeadCount` and `desiredTail`)
    const zonePickedOrdered = [...zonePicked].sort((a, b) => (b.priority - a.priority) || (a.idx - b.idx))
    const protectedHeadCount = Math.max(1, Math.min(minPerZone, zonePickedOrdered.length - tailQuota))
    const protectedHeadIdxSet = new Set(zonePickedOrdered.slice(0, protectedHeadCount).map(it => it.idx))
    const evictable = zonePickedOrdered
      .filter(it => !protectedHeadIdxSet.has(it.idx) && !desiredTailIdxSet.has(it.idx))
      .reverse() // lowest priority / latest middle items evicted first

    // `V1-07`: Evict middle items outside `protectedHeadIdxSet` and `desiredTailIdxSet` WITHOUT a secondary
    // `evictable.priority > tailItem.priority` veto so `+badge` cards can never starve reserved footer Submit/Cancel controls!
    let evictCursor = 0
    for (const tailItem of missingTail) {
      const victim = evictable[evictCursor++]
      if (!victim)
        break
      pickedIdxSet.delete(victim.idx)
      const removeAt = pickedItems.findIndex(p => p.idx === victim.idx)
      if (removeAt >= 0)
        pickedItems.splice(removeAt, 1, tailItem)
      else
        pickedItems.push(tailItem)
      pickedIdxSet.add(tailItem.idx)
    }
  }

  pickedItems.sort((a, b) => (b.priority - a.priority) || (a.idx - b.idx))

  const shownByZone = new Map<string, number>()
  for (const item of pickedItems)
    shownByZone.set(item.zone, (shownByZone.get(item.zone) ?? 0) + 1)

  const truncatedZones: ZoneTruncationSummary[] = []
  for (const zone of orderedZones) {
    const totalCount = byZone.get(zone)?.length ?? 0
    const shownCount = shownByZone.get(zone) ?? 0
    if (totalCount > shownCount) {
      truncatedZones.push({
        zone,
        shownCount,
        totalCount,
        hiddenCount: totalCount - shownCount,
      })
    }
  }

  return {
    selected: pickedItems.map(item => item.el),
    truncatedZones,
  }
}

export function buildAtomicGameAgentPrompt(params: {
  profile: GameValidationProfile
  effectiveGoal?: string
  toolDescriptors: readonly AgentToolDescriptor[]
  observation: AtomicSurfaceObservation
  memoryDigest: string
  scratchpad: readonly string[]
  diagnosis?: AgentDiagnosticAssessment
  escalationKind?: string
  escalationDetail?: string
  enableThinking: boolean
  stepIndex: number
  placeLocation?: VisualPlaceLocationResult
  placeAffordances?: string
  passiveTopologySummary?: string
  turnZoomImages?: readonly string[]
  previousScreenshotBase64?: string
  previousFrameWasDark?: boolean
  progressAdvisory?: string
  deliberationMode?: DeliberationMode
  tacticalTempoAdvisory?: string
  narrativeSearchCoolingActive?: boolean
  hasPriorNarrativeArchive?: boolean
  tuning?: RuntimeTuning
}): {
  system: string
  user: string
  imageBase64?: string
  imagesBase64?: string[]
  dualFrameAttached?: boolean
} {
  const tuning = params.tuning ?? DEFAULT_RUNTIME_TUNING
  const isV3 = isPromptModeV3OrNewer(tuning.promptMode)
  const isV31 = isPromptModeV31OrNewer(tuning.promptMode)
  const isV32 = isPromptModeV32OrNewer(tuning.promptMode)
  const isV2Structured = tuning.promptMode === 'v2-structured'
    || tuning.promptMode === 'v2.1'
    || tuning.promptMode === 'v2.2'
    || isV3
  const hasPassiveTopology = tuning.promptMode === 'v2.1' || tuning.promptMode === 'v2.2' || isV3

  const obs = params.observation
  const enabledElements = obs.elements.filter(el => !el.disabled)
  const disabledElements = obs.elements.filter(el => el.disabled)

  let truncatedZones: ZoneTruncationSummary[] = []
  let elementLines: string[]
  if (isV3) {
    const budgeted = selectZoneBudgetedElements({
      enabledElements,
      addedElements: obs.diffFromPrevious?.addedElements,
      changedElements: obs.diffFromPrevious?.changedElements,
      viewport: obs.viewport,
      maxEnabled: tuning.budgets.maxElementLinesEnabled,
      minPerZone: tuning.budgets.minElementsPerZone,
    })
    truncatedZones = budgeted.truncatedZones
    elementLines = [
      ...budgeted.selected.map(el => formatElementLine(el, true)),
      ...truncatedZones.map(
        z => `... (+${z.hiddenCount} more enabled in zone "${z.zone}" — call ui.inspect_zone {"zone":"${z.zone}"})`,
      ),
      ...disabledElements.slice(0, tuning.budgets.maxElementLinesDisabled).map(el => formatElementLine(el, true)),
    ]
  }
  else {
    const addedSet = new Set(obs.diffFromPrevious?.addedElements ?? [])
    const prioritizedEnabled = [...enabledElements].sort((a, b) => {
      const aDialog = a.inDialog ? 1 : 0
      const bDialog = b.inDialog ? 1 : 0
      if (aDialog !== bDialog)
        return bDialog - aDialog
      const aNav = a.inNavigation ? 1 : 0
      const bNav = b.inNavigation ? 1 : 0
      if (aNav !== bNav)
        return aNav - bNav
      const aNew = addedSet.has(`${a.ref}[${a.role}] ${a.name || a.tag}`) ? 1 : 0
      const bNew = addedSet.has(`${b.ref}[${b.role}] ${b.name || b.tag}`) ? 1 : 0
      if (aNew !== bNew)
        return bNew - aNew
      return (b.name ? 1 : 0) - (a.name ? 1 : 0)
    })

    elementLines = [
      ...prioritizedEnabled.slice(0, tuning.budgets.maxElementLinesEnabled).map(el => formatElementLine(el, false)),
      ...disabledElements.slice(0, tuning.budgets.maxElementLinesDisabled).map(el => formatElementLine(el, false)),
    ]
  }

  const hasInspectZoneDescriptor = params.toolDescriptors.some(tool => tool.componentId === 'tool.ui-inspect-zone')
  const exposeInspectZoneTool = isV3 && truncatedZones.length > 0 && hasInspectZoneDescriptor
  const visibleDescriptors = params.toolDescriptors.filter((tool) => {
    if (!isV2Structured && tool.componentId === 'tool.memory-query-topology')
      return false
    if (tool.componentId === 'tool.ui-inspect-zone' && !exposeInspectZoneTool)
      return false
    if (tool.componentId === 'tool.memory-search-narrative' && !isV31)
      return false
    if (!isV32 && tool.capabilities.some((c) => {
      const cap = String(c)
      return cap === 'epistemic.search' || cap.endsWith(':epistemic.search')
        || cap === 'epistemic.consult' || cap.endsWith(':epistemic.consult')
        || cap === 'epistemic.request_research' || cap.endsWith(':epistemic.request_research')
    })) {
      return false
    }
    return true
  })
  const exposeCheckpointTools = isV3 && visibleDescriptors.some(tool => tool.componentId === 'tool.session-checkpoint')
  const exposeNarrativeSearchTool = isV31 && visibleDescriptors.some(tool => tool.componentId === 'tool.memory-search-narrative')
  // `M13-Int-FINAL P2-01`: Only expose registered `epistemic.search` / `epistemic.consult` in the `tool_call`
  // capability template under `v3.2` so `v1-sft-compat`, `v2.2`, `v3.0`, and `v3.1` remain 100% byte-frozen!
  const exposeEpistemicSearchTool = isV32 && visibleDescriptors.some(tool =>
    tool.capabilities.some(c => String(c) === 'epistemic.search' || String(c).endsWith(':epistemic.search')),
  )
  const exposeEpistemicConsultTool = isV32 && visibleDescriptors.some(tool =>
    tool.capabilities.some(c => String(c) === 'epistemic.consult' || String(c).endsWith(':epistemic.consult')),
  )
  const epistemicCapabilityUnion = `${exposeEpistemicSearchTool ? '|epistemic.search' : ''}${exposeEpistemicConsultTool ? '|epistemic.consult' : ''}`
  const epistemicUsageHint = (exposeEpistemicSearchTool || exposeEpistemicConsultTool)
    ? ` For verified impasse research (${[
      ...(exposeEpistemicSearchTool ? ['capability="epistemic.search"'] : []),
      ...(exposeEpistemicConsultTool ? ['capability="epistemic.consult"'] : []),
    ].join(' or ')}): input={"query":"...","question?":"..."} (only after local probes fail).`
    : ''
  const narrativeSearchCooledDown = isV32 && (
    Boolean(params.narrativeSearchCoolingActive)
    || params.scratchpad.some(line => line.startsWith('Tool [memory.search_narrative] =>'))
  )
  const toolLines = visibleDescriptors
    .map(tool => `- ${tool.componentId} (${tool.capabilities.join(', ')})`)
    .join('\n')

  const isPixelSurface = isV32
    ? (obs.surfaceMode ? obs.surfaceMode === 'pixel' : (obs.elements.length === 0 && Boolean(obs.availableKeys?.length)))
    : (obs.surfaceMode === 'pixel' || (obs.elements.length === 0 && Boolean(obs.availableKeys?.length)))
  const forbiddenList = params.profile.safetyPolicy.forbiddenTextPatterns.join(', ') || 'none'
  const hasAttachedFullShot = Boolean(obs.screenshotBase64)

  // NOTICE: Dual-frame comparison is strictly disabled in `v1-sft-compat` mode so
  // SFT models trained on v1 single-frame + optional zoom prompts experience zero distribution skew.
  const attachPriorFrame = Boolean(
    isV2Structured
    && isPixelSurface
    && params.enableThinking
    && tuning.perception.pixelTier2DualFrame
    && params.previousScreenshotBase64
    && !params.previousFrameWasDark
    && !obs.frameMetrics?.isDarkFrame
    && obs.screenshotBase64
    && params.previousScreenshotBase64 !== obs.screenshotBase64,
  )

  const system = [
    'You are AIRI, a general-purpose interactive game agent operating purely through universal atomic observation, input & memory tools.',
    `Goal: ${params.effectiveGoal ?? params.profile.goal}`,
    `Strict Safety Forbidden Patterns (NEVER interact with matching controls): [${forbiddenList}]`,
    `Registered Tools:\n${toolLines}`,
    '',
    'Output ONE JSON object only (no markdown outside JSON):',
    isV2Structured
      ? '1. Optional tool call before acting (capture screenshot or zoomed crop, query OCR/place topology, write memory, record rule, or save reusable workflow macro):'
      : '1. Optional tool call before acting (capture screenshot or zoomed crop, query OCR/place memory, write memory, record rule, or save reusable workflow macro):',
    isV2Structured
      ? `   {"mode":"tool_call","capability":"ui.screenshot|ui.ocr${exposeInspectZoneTool ? '|ui.inspect_zone' : ''}${exposeCheckpointTools ? '|session.checkpoint|session.restore' : ''}|memory.locate_frame|memory.query_topology${exposeNarrativeSearchTool ? '|memory.search_narrative' : ''}${epistemicCapabilityUnion}|memory.query|memory.write|memory.record_rule|memory.register_macro","input":{...},"rationale":"..."}`
      : '   {"mode":"tool_call","capability":"ui.screenshot|ui.ocr|memory.locate_frame|memory.query|memory.write|memory.record_rule|memory.register_macro","input":{...},"rationale":"..."}',
    isPixelSurface
      ? (isV2Structured
          ? `   For zoomed inspection: capability="ui.screenshot", input={"label":"zoom","region":[x1,y1,x2,y2]} (normalized 0..1 coordinates).${hasAttachedFullShot ? ' The full current screenshot is ALREADY attached — do NOT call ui.screenshot without a zoom region.' : ''} For text reading: capability="ui.ocr", input={"region":[0,0.6,1,1]} (region optional). For explored transition edges & nearest frontier path: capability="memory.query_topology", input={}.${exposeNarrativeSearchTool ? ' For searching earlier dialogue/clues: capability="memory.search_narrative", input={"query":"...","speaker?":"...","sceneKey?":"..."}.' : ''}${exposeCheckpointTools ? ' For state checkpoint/restore: capability="session.checkpoint", input={"label":"..."}; capability="session.restore", input={"slotId":"..."}.' : ''}${epistemicUsageHint}`
          : `   For zoomed inspection: capability="ui.screenshot", input={"label":"zoom","region":[x1,y1,x2,y2]} (normalized 0..1 coordinates).${hasAttachedFullShot ? ' The full current screenshot is ALREADY attached — do NOT call ui.screenshot without a zoom region.' : ''} For text reading: capability="ui.ocr", input={"region":[0,0.6,1,1]} (region optional).`)
      : `   ${hasAttachedFullShot ? 'The full current screenshot is ALREADY attached — do NOT call ui.screenshot without a normalized zoom region [x1,y1,x2,y2]. ' : ''}${exposeInspectZoneTool ? 'For hidden elements in a truncated zone: capability="ui.inspect_zone", input={"zone":"<zone>"}. ' : ''}${exposeNarrativeSearchTool ? 'For exact earlier dialogue/clue recall: capability="memory.search_narrative", input={"query":"...","speaker?":"...","sceneKey?":"..."}. ' : ''}${exposeCheckpointTools ? 'For branch save/restore: capability="session.checkpoint", input={"label":"..."}; capability="session.restore", input={"slotId":"..."}. ' : ''}${epistemicUsageHint ? `${epistemicUsageHint.trimStart()} ` : ''}For memory.register_macro: input={"macroId":"...","name":"...","description":"...","steps":[{"op":"click","nameIncludes":"..."}]}`,
    '2. Atomic input action:',
    isPixelSurface
      ? '   {"mode":"act","action":{"op":"press_key","key":"<from availableKeys>","repeat":1}|{"op":"wait","ms":800},"goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[{"key":"...","scope":"general","fact":"...","hidden":false}]}'
      : '   {"mode":"act","action":{"op":"click|select|type|press_key|drag|scroll|hover|wait",...},"goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[{"key":"...","scope":"general","fact":"...","hidden":false}]}',
    isPixelSurface
      ? `   Allowed press_key keys: [${obs.availableKeys?.join(', ') || 'up, down, left, right, a, b, start, select'}]. repeat may be 1..4 (omit or 1 for single tile/menu press; 2..3 along clear corridors).`
      : (isV3
          ? '   Action fields: click:{op:"click",ref}|{op:"click",x,y}; select:{op:"select",ref,value}; type:{op:"type",ref?,text,submit?:true}; press_key:{op:"press_key",key:"ArrowLeft|ArrowUp|ArrowRight|ArrowDown|Enter|Escape|..."}; drag:{op:"drag",fromRef?,toRef?,fromX?,fromY?,toX?,toY?}; scroll:{op:"scroll",ref?,deltaY:320}; wait:{op:"wait",ms:1500}.'
          : '   Action fields: click:{op:"click",ref}|{op:"click",x,y}; select:{op:"select",ref,value}; type:{op:"type",ref?,text,submit?}; press_key:{op:"press_key",key:"ArrowLeft|ArrowUp|ArrowRight|ArrowDown|Enter|Escape|..."}; drag:{op:"drag",fromRef?,toRef?,fromX?,fromY?,toX?,toY?}; scroll:{op:"scroll",ref?,deltaY:320}; wait:{op:"wait",ms:1500}.'),
    '3. Execute a learned macro from memory:',
    '   {"mode":"run_macro","macroId":"...","goalStatus":"in_progress|achieved","rationale":"...","memoryNotes":[]}',
    '',
    'General Exploration Principles:',
    ...(isPixelSurface
      ? [
          '- Ground every decision directly in the attached current screen image and frame diffs; never hallucinate unseen map layout or outcomes.',
          '- If isDarkFrame=true or a transition animation is still settling, issue {"op":"wait","ms":800}.',
          `- Inspect pixelDiffPrev: if your previous input had pixelDiffPrev < ${tuning.perception.pixelStaticDiff}, that input had no visual effect (blocked by a boundary or misaligned with target/menu). Re-examine the image and try a different direction, alignment, or button.`,
          '- Use repeat=1 near entrances, objects, corners, dialogues, or menus; use repeat=2..3 only across clearly unobstructed open paths.',
          '- When small on-screen text is blurry or hard to confirm, call capability="ui.ocr" (with optional region [x1,y1,x2,y2]). When repeating multi-step sequences (such as advancing multi-page dialogues or traversing a clear corridor), save a reusable macro via capability="memory.register_macro" (with stopOnNoVisualChange:true / stopOnLargeVisualJump:true) and execute it with mode="run_macro".',
          '- When you discover useful interactions or repeatable sequences, record them with memory.record_rule / memory.register_macro.',
          '- Set goalStatus="achieved" ONLY when the CURRENT visible image directly confirms the goal has been completed (issue op="wait" with goalStatus="achieved" if no further input is needed).',
        ]
      : [
          '- Discover how the interface works via ui.observe diffs: click a promising control or press arrow keys, observe what panels or buttons appear, then act or confirm.',
          '- Avoid repeatedly clicking non-game navigation chrome (in_nav header/footer links) unless the explicit goal requires returning from another screen.',
          '- When you discover useful game rules or repeatable multi-step workflows, store them with memory.record_rule / memory.register_macro.',
          ...(isV31 && exposeCheckpointTools
            ? ['- Before committing to an unknown or potentially irreversible branch choice when session.checkpoint is available (and [Saved Checkpoints] has no save for the current scene yet), output mode="tool_call" with capability="session.checkpoint" FIRST (do NOT output mode="act" until after the checkpoint receipt appears in Tool Scratchpad); if a branch reaches a dead-end or trap with no enabled forward controls, output mode="tool_call" with capability="session.restore".']
            : []),
          ...(isV31 && exposeNarrativeSearchTool
            ? [isV32
                ? (narrativeSearchCooledDown
                    ? '- Recent memory.search_narrative results for this turn, scene, or recent step window are already available — commit your decision directly from existing evidence without repeating memory.search_narrative unless a brand-new unverified scene/claim appears.'
                    : (params.hasPriorNarrativeArchive === false
                        ? '- No earlier-step narrative archive exists yet — act directly from the current visible scene without calling memory.search_narrative.'
                        : '- Before committing to a multi-choice deduction answer or presenting/submitting an item or statement against earlier scenes, call mode="tool_call" with capability="memory.search_narrative" FIRST (when not already searched in this turn, scene, or recent step window) to verify the exact archived quote, timestamp, or fact before acting.'))
                : '- When a question, puzzle, or input requires exact names, numbers, timestamps, or testimonies from earlier scenes, call capability="memory.search_narrative" to verify the verbatim active-timeline quote before answering.']
            : []),
          '- If all strategic controls appear disabled because another participant or animation is running, use {"op":"wait","ms":1500}.',
        ]),
    (!isV32 && params.diagnosis && params.diagnosis.status !== 'resolved')
      ? '- CRITICAL: An open diagnosis is active. You MUST include decisionAudit ({diagnosisId, acknowledgedHypothesisId, changedApproach:true, correctionSummary, verificationPlan[]}) and avoid failedApproachSignatures.'
      : '',
    params.enableThinking
      ? 'Thinking Mode: ENABLED (Tier 2 deliberation). Reason concisely and decisively, then immediately output the single JSON object.'
      : 'Fast Mode: Tier 1 direct decision. Output strict JSON directly.',
  ].filter(Boolean).join('\n')

  const regionLines = obs.visibleTextBlocks
    .slice(0, 16)
    .map((block) => {
      const clean = block.text.replace(/\s+/g, ' ').trim()
      const clipped = (isV3 && clean.startsWith('…') && clean.length > 260)
        ? `…${clean.slice(-259)}`
        : clean.slice(0, 260)
      return `- [${block.region}] ${clipped}`
    })

  const diffLines: string[] = []
  if (obs.diffFromPrevious) {
    const d = obs.diffFromPrevious
    diffLines.push(`changed=${d.changed}${d.pixelDiffRatio !== undefined ? ` | pixelDiffPrev=${d.pixelDiffRatio.toFixed(4)}` : ''}`)
    if (d.addedElements.length > 0)
      diffLines.push(`+elements: ${d.addedElements.slice(0, 10).join(', ')}`)
    if (d.removedElements.length > 0)
      diffLines.push(`-elements: ${d.removedElements.slice(0, 10).join(', ')}`)
    if (d.changedElements.length > 0)
      diffLines.push(`~changed: ${d.changedElements.slice(0, 8).join(', ')}`)
    if (d.addedTextSnippets.length > 0)
      diffLines.push(`+text: ${d.addedTextSnippets.slice(0, 4).join(' | ')}`)
  }

  const telemetryParts: string[] = []
  if (obs.frameMetrics) {
    const fm = obs.frameMetrics
    telemetryParts.push(`frame=${fm.frameNumber ?? '?'}`)
    telemetryParts.push(`luminance=${fm.meanLuminance !== undefined ? fm.meanLuminance.toFixed(1) : '?'}`)
    telemetryParts.push(`isDarkFrame=${Boolean(fm.isDarkFrame)}`)
    if (fm.diffFromStart !== undefined)
      telemetryParts.push(`pixelDiffStart=${fm.diffFromStart.toFixed(4)}`)
  }
  if (params.placeLocation) {
    const pl = params.placeLocation
    telemetryParts.push(`advisoryPlace=${pl.status}${pl.placeId ? `:${pl.placeId}(v=${pl.visitCount ?? 1})` : ''}${pl.reason ? `[${pl.reason}]` : ''}`)
  }
  if (params.placeAffordances)
    telemetryParts.push(`placeAffordances={${params.placeAffordances}}`)
  if (isV3 && obs.layerV2?.focus)
    telemetryParts.push(`focus=${obs.layerV2.focus.description}`)
  if (attachPriorFrame)
    telemetryParts.push('dualFrame=prev_then_curr')

  const diagBlock = (!isV32 && params.diagnosis && params.diagnosis.status !== 'resolved')
    ? [
        'OPEN DIAGNOSTIC ASSESSMENT:',
        `- diagnosisId: ${params.diagnosis.diagnosisId}`,
        `- hypothesisId: ${params.diagnosis.hypotheses[0]?.hypothesisId ?? ''}`,
        ...(isV2Structured ? [`- contextScope: ${describeSemanticContextScope(obs)}`] : []),
        `- summary: ${params.diagnosis.trigger.summary}`,
        `- failedApproachSignatures: ${params.diagnosis.failedApproachSignatures.join(', ') || 'none'}`,
        `- correctionRequirements: ${params.diagnosis.correctionRequirements.join(' | ')}`,
      ].join('\n')
    : (isV32 && params.progressAdvisory ? params.progressAdvisory : '')
  const deliberationBlock = isV32 ? formatDeliberationGuardrailBlock(params.deliberationMode) : ''
  const tempoAdvisoryBlock = (isV32 && params.tacticalTempoAdvisory) ? params.tacticalTempoAdvisory : ''

  const emptyElementsFallbackHint = isV32
    ? '(none — click(x,y) / drag directly on the attached screenshot, or use press_key / wait)'
    : '(none — use press_key or wait or capture screenshot)'
  const surfaceSummaryLine = isPixelSurface
    ? `Available Hardware Keys: [${obs.availableKeys?.join(', ') || 'up, down, left, right, a, b, start, select'}]`
    : `Interactive Elements (${enabledElements.length} enabled, ${disabledElements.length} disabled):\n${elementLines.join('\n') || emptyElementsFallbackHint}`

  const user = [
    `Step ${params.stepIndex} | mode=${obs.surfaceMode ?? 'dom'} | hash=${obs.surfaceHash} | viewport=${obs.viewport.width}x${obs.viewport.height} | activeDialog=${obs.hasActiveDialog} | hasCanvas=${obs.hasCanvas}`,
    obs.url ? `URL: ${obs.url}${obs.title ? ` (${obs.title})` : ''}` : '',
    telemetryParts.length > 0 ? `Frame Telemetry: ${telemetryParts.join(' | ')}` : '',
    (hasPassiveTopology && isPixelSurface && params.passiveTopologySummary) ? params.passiveTopologySummary : '',
    params.escalationKind ? `Escalation: ${params.escalationKind} — ${params.escalationDetail ?? ''}` : '',
    diagBlock,
    deliberationBlock,
    tempoAdvisoryBlock,
    diffLines.length > 0 ? `Surface Diff Since Previous Step:\n${diffLines.join('\n')}` : '',
    `Working Memory:\n${params.memoryDigest}`,
    regionLines.length > 0 ? `Visible Text Regions:\n${regionLines.join('\n')}` : '',
    surfaceSummaryLine,
    params.scratchpad.length > 0 ? `Tool Scratchpad (this turn):\n${params.scratchpad.join('\n')}` : '',
  ].filter(Boolean).join('\n\n')

  const imagesBase64 = obs.screenshotBase64
    ? [
        ...(attachPriorFrame && params.previousScreenshotBase64 ? [params.previousScreenshotBase64] : []),
        obs.screenshotBase64,
        ...(params.turnZoomImages ?? []),
      ]
    : (params.turnZoomImages && params.turnZoomImages.length > 0 ? [...params.turnZoomImages] : undefined)

  return {
    system,
    user,
    imageBase64: obs.screenshotBase64 ?? imagesBase64?.[0],
    imagesBase64,
    dualFrameAttached: attachPriorFrame,
  }
}

export function selectHeuristicAtomicAction(params: {
  observation: AtomicSurfaceObservation
  diagnosis?: AgentDiagnosticAssessment
  failedSignatures: readonly string[]
  recentTargets: readonly (string | undefined)[]
  consequenceLexicon?: ConsequenceLexicon
  tuning?: RuntimeTuning
  preferCanvasKeyboardFallback?: boolean
}): { action: AtomicUiAction, rationale: string } {
  const { observation, diagnosis, recentTargets } = params
  const lexicon = params.consequenceLexicon ?? DEFAULT_COMMON_UI_LEXICON
  const tuning = params.tuning ?? DEFAULT_RUNTIME_TUNING
  const enabledNeutralButtons = getEnabledActionButtons(observation, lexicon)
  const enabledReversibleNavButtons = observation.elements.filter(el => isReversibleNavigationButton(el, lexicon))
  const forbiddenSigs = new Set([
    ...(diagnosis?.failedApproachSignatures ?? []),
    ...params.failedSignatures,
  ])

  const lastTarget = recentTargets[recentTargets.length - 1]

  if (
    isPromptModeV32OrNewer(tuning.promptMode)
    && params.preferCanvasKeyboardFallback
    && isPureCanvasSurfaceObservation(observation)
    && !(observation.availableKeys && observation.availableKeys.length > 0)
  ) {
    const candidateKeys = DEFAULT_CANVAS_KEYBOARD_EXPLORATION_KEYS.filter(
      k => !forbiddenSigs.has(`target:key:${k}`) && !forbiddenSigs.has(`press_key:key:${k}`),
    )
    const pool = candidateKeys.length > 0 ? candidateKeys : [...DEFAULT_CANVAS_KEYBOARD_EXPLORATION_KEYS]
    const recentlyUsed = new Set(recentTargets.slice(-Math.max(1, pool.length - 1)))
    const nextKey = pool.find(k => !recentlyUsed.has(`key:${k}`))
      ?? pool.find(k => `key:${k}` !== lastTarget)
      ?? pool[0]!
    return {
      action: { op: 'press_key', key: nextKey },
      rationale: `Heuristic atomic fallback probed keyboard key ${nextKey} on pure-canvas surface after repeated ineffective pointer clicks.`,
    }
  }

  const isCompliant = (el: AtomicUiElement) => {
    const sigs = buildAtomicApproachSignatures({ op: 'click', targetKey: el.name || el.ref })
    return !sigs.some(sig => forbiddenSigs.has(sig))
  }

  const candidateButtons = enabledNeutralButtons.length > 0
    ? enabledNeutralButtons
    : enabledReversibleNavButtons

  const scored = candidateButtons
    .filter(el => isSafeFallbackDomElement(el, tuning.perception.navHeaderSafeTopPx) && isCompliant(el))
    .map((el) => {
      let score = 0
      if (el.inDialog)
        score += 30
      if (isPromptModeV3OrNewer(tuning.promptMode) && el.highlighted)
        score += 25
      if (isPromptModeV3OrNewer(tuning.promptMode) && (el.containerBadgeDelta?.length ?? 0) > 0)
        score += 20
      if (observation.diffFromPrevious?.addedElements.some(line => line.startsWith(`${el.ref}[`)))
        score += 20
      if (el.name && el.name !== lastTarget)
        score += 10
      if (el.role === 'link' || el.tag === 'a')
        score -= 15
      else if (el.role === 'button')
        score += 5
      return { el, score }
    })
    .sort((a, b) => b.score - a.score)

  if (scored.length > 0) {
    const chosen = scored[0]!.el
    return {
      action: { op: 'click', ref: chosen.ref },
      rationale: `Heuristic atomic fallback clicked ${chosen.ref} (${chosen.name || chosen.role}).`,
    }
  }

  if (observation.availableKeys && observation.availableKeys.length > 0) {
    const compliantKeys = observation.availableKeys.filter(
      k => !forbiddenSigs.has(`target:key:${k}`) && !forbiddenSigs.has(`press_key:key:${k}`),
    )
    const pool = compliantKeys.length > 0 ? compliantKeys : observation.availableKeys
    const recentlyUsed = new Set(recentTargets.slice(-Math.max(1, pool.length - 1)))
    const nextKey = pool.find(k => !recentlyUsed.has(`key:${k}`))
      ?? pool.find(k => `key:${k}` !== lastTarget)
      ?? pool[0]!
    return {
      action: { op: 'press_key', key: nextKey },
      rationale: `Heuristic atomic fallback pressed hardware key ${nextKey}.`,
    }
  }

  if (observation.hasCanvas || observation.visibleTextBlocks.some(b => /\b(?:score|tile|moves?|grid|arrow|wasd)\b/i.test(b.text))) {
    const keys: readonly string[] = isPromptModeV32OrNewer(tuning.promptMode)
      ? DEFAULT_CANVAS_KEYBOARD_EXPLORATION_KEYS
      : ['ArrowLeft', 'ArrowDown', 'ArrowRight', 'ArrowUp']
    const candidateKeys = keys.filter(
      k => !forbiddenSigs.has(`target:key:${k}`) && !forbiddenSigs.has(`press_key:key:${k}`),
    )
    const key = candidateKeys[0] ?? keys[0]!
    return {
      action: { op: 'press_key', key },
      rationale: `Heuristic atomic fallback pressed keyboard key ${key}.`,
    }
  }

  if (isPromptModeV3OrNewer(tuning.promptMode)) {
    const enabledTextInput = observation.elements.find(
      el => !el.disabled
        && !el.inNavigation
        && (el.role === 'textbox' || ((el.tag === 'input' || el.tag === 'textarea') && el.role !== 'switch' && el.role !== 'checkbox' && el.role !== 'radio')),
    )
    if (enabledTextInput) {
      return {
        action: { op: 'type', ref: enabledTextInput.ref, text: 'look', submit: true },
        rationale: `Heuristic atomic fallback typed exploratory "look" into ${enabledTextInput.ref}.`,
      }
    }
  }

  return {
    action: { op: 'wait', ms: 1200 },
    rationale: 'No enabled non-forbidden buttons available; waiting cleanly.',
  }
}
