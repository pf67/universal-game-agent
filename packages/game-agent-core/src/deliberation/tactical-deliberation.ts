import type { ConsequenceLexicon } from '../contracts/consequence-policy'
import type {
  AtomicSurfaceObservation,
  AtomicUiElement,
  OfflineEvaluatedState,
} from '../contracts/surface'
import type { PromptRenderMode } from '../contracts/tuning'
import type { TimelineMemoryState } from '../memory/memory-scopes'
import type { AgentToolDescriptor } from '../registry/tool-contract'

import {
  classifyAllTextConsequences,
  DEFAULT_COMMON_UI_LEXICON,
  isDestructiveConsequence,
} from '../contracts/consequence-policy'
import {
  findForbiddenPatternMatch,
  isSynthesizedLongProseDialogueLine,
} from '../contracts/surface'
import { isPromptModeV32OrNewer } from '../contracts/tuning'
import { classifyElementZone } from '../perception/scene-key'

export type DeliberationMode
  = | 'standard'
    | 'tactical_multi_candidate'
    | 'evidence_cross_check'
    | 'tactical_and_evidence'

export interface ResolveDeliberationModeParams {
  promptMode: PromptRenderMode
  observation: AtomicSurfaceObservation
  enableThinking: boolean
  enableMemory: boolean
  stepIndex: number
  currentSceneKey?: string
  timelineMemory?: TimelineMemoryState
  toolDescriptors: readonly AgentToolDescriptor[]
  scratchpad?: readonly string[]
  evalState?: OfflineEvaluatedState
  consequenceLexicon?: ConsequenceLexicon
  forbiddenTextPatterns?: readonly string[]
  narrativeSearchCooldownSteps?: number
}

const QUANTITATIVE_TOKEN_RE = /\b\d+\s*\/\s*\d+\b|[+-]\d+|\b\d+%|\b\d+\b/
const INTERROGATIVE_MARKER_RE = /[?？]/
const CJK_CHAR_RE = /[\u3400-\u9FFF]/g
const CLAUSE_PUNCT_RE = /[，、；。]|,\s|;\s|\.\s/
const PARENTHETICAL_HINT_RE = /^[([（【].*[)\]）】]$/
const TEXT_ENTRY_ROLES = new Set(['textbox', 'searchbox', 'combobox', 'spinbutton'])
const NON_TEXT_INPUT_ROLES = new Set(['button', 'switch', 'checkbox', 'radio', 'slider', 'link', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'tab', 'option'])

function countCjk(text: string): number {
  let n = 0
  for (const _ of text.matchAll(CJK_CHAR_RE))
    n += 1
  return n
}

function isEnabledTextEntryControl(el: AtomicUiElement): boolean {
  if (el.disabled || el.inNavigation)
    return false
  const role = el.role.trim().toLowerCase()
  const tag = el.tag.trim().toLowerCase()
  if (TEXT_ENTRY_ROLES.has(role))
    return true
  if (NON_TEXT_INPUT_ROLES.has(role))
    return false
  if (tag === 'textarea' || tag === 'select')
    return true
  if (tag === 'input' && (role === '' || role === 'input') && el.checked === undefined)
    return true
  return false
}

function isEnabledNonNavInteractiveElement(
  el: AtomicUiElement,
  viewport: { width: number, height: number },
): boolean {
  if (el.disabled || el.inNavigation)
    return false
  if (el.tag === 'canvas')
    return false
  const zone = el.zone ?? classifyElementZone(el, viewport)
  if (zone === 'nav')
    return false
  if (isEnabledTextEntryControl(el))
    return true
  const text = `${el.name} ${el.description ?? ''} ${el.value ?? ''}`.trim()
  return text.length > 0
}

function isNonDestructiveCandidate(
  el: AtomicUiElement,
  lexicon: ConsequenceLexicon,
): boolean {
  const combined = `${el.name} ${el.description ?? ''} ${el.value ?? ''}`.trim()
  const classes = classifyAllTextConsequences(combined, lexicon)
  return !classes.some(c => isDestructiveConsequence(c))
}

function isNeutralStrategicCandidate(
  el: AtomicUiElement,
  lexicon: ConsequenceLexicon,
): boolean {
  const combined = `${el.name} ${el.description ?? ''} ${el.value ?? ''}`.trim()
  const classes = classifyAllTextConsequences(combined, lexicon)
  return classes.length === 1 && classes[0] === 'neutral'
}

function isPrimaryChoiceControl(
  el: AtomicUiElement,
  lexicon: ConsequenceLexicon,
): boolean {
  if (isEnabledTextEntryControl(el))
    return false
  const role = el.role.trim().toLowerCase()
  const tag = el.tag.trim().toLowerCase()
  if (['switch', 'checkbox'].includes(role))
    return false
  if (['select', 'textarea'].includes(tag))
    return false
  const combined = `${el.name} ${el.description ?? ''} ${el.value ?? ''}`.trim()
  if (!combined)
    return false
  const classes = classifyAllTextConsequences(combined, lexicon)
  return classes.length === 1 && classes[0] === 'neutral'
}

function matchesAnyForbiddenControlPattern(
  el: AtomicUiElement,
  forbiddenPatterns: readonly string[],
): boolean {
  if (forbiddenPatterns.length === 0)
    return false
  return Boolean(findForbiddenPatternMatch([el.name, el.description, el.value], forbiddenPatterns))
}

/**
 * Geometric OCR choice/presentation detector (`M10-2`, `I2 = 0`):
 * On Canvas/Win32 surfaces where controls are synthesized purely from OCR (`source === 'ocr'`),
 * prevents ordinary character dialogue containing `?`/`？` (`s70`) or unaligned illustration subtitles (`s106`)
 * from misfiring `evidence_cross_check`, while firing deterministically on vertically stacked choice bars
 * (`s220`: aligned `centerX`/`leftX`, uniform height, non-overlapping vertical gaps) or horizontally aligned
 * side-by-side choice/presentation items.
 */
export function hasStructuredOcrChoiceGroup(
  observation: AtomicSurfaceObservation,
  primaryChoiceControls: readonly AtomicUiElement[],
  forbiddenPatterns: readonly string[] = [],
): boolean {
  const vp = observation.viewport
  if (!vp || vp.width < 200 || vp.height < 200)
    return false

  const ocrCandidates = primaryChoiceControls.filter((el) => {
    if (el.source !== 'ocr')
      return false
    if (el.zone === 'hud' || el.zone === 'nav')
      return false
    if (matchesAnyForbiddenControlPattern(el, forbiddenPatterns))
      return false
    if (isSynthesizedLongProseDialogueLine(el, vp, forbiddenPatterns))
      return false

    const { y, width, height } = el.bbox
    if (y < vp.height * 0.14 || width < 24 || width > vp.width * 0.55 || height < 14 || height > vp.height * 0.14)
      return false

    const trimmed = el.name.trim()
    if (!trimmed || trimmed.length > 42 || PARENTHETICAL_HINT_RE.test(trimmed))
      return false
    const cjkCount = countCjk(trimmed)
    if (cjkCount > 20)
      return false
    if (CLAUSE_PUNCT_RE.test(trimmed) && cjkCount >= 14)
      return false
    return true
  })

  if (ocrCandidates.length < 2)
    return false

  for (let i = 0; i < ocrCandidates.length; i++) {
    const a = ocrCandidates[i]!.bbox
    const aCx = a.x + a.width / 2
    const aCy = a.y + a.height / 2
    for (let j = i + 1; j < ocrCandidates.length; j++) {
      const b = ocrCandidates[j]!.bbox
      const minH = Math.min(a.height, b.height)
      if (Math.abs(a.height - b.height) > Math.max(12, minH * 0.45))
        continue

      const widthRatio = Math.max(a.width, b.width) / Math.max(1, Math.min(a.width, b.width))

      // 1. Vertically stacked aligned choice column above the bottom dialogue prose band
      if (a.y < vp.height * 0.66 && b.y < vp.height * 0.66) {
        const verticalGap = Math.max(b.y - (a.y + a.height), a.y - (b.y + b.height))
        const bCx = b.x + b.width / 2
        const xAligned = Math.abs(aCx - bCx) <= vp.width * 0.04 || Math.abs(a.x - b.x) <= vp.width * 0.03
        if (verticalGap >= 8 && verticalGap <= vp.height * 0.18 && widthRatio <= 2.4 && xAligned)
          return true
      }

      // 2. Horizontally aligned choice / item-presentation row
      if (a.y >= vp.height * 0.16 && a.y < vp.height * 0.66 && b.y >= vp.height * 0.16 && b.y < vp.height * 0.66) {
        const bCy = b.y + b.height / 2
        const horizontalGap = Math.max(b.x - (a.x + a.width), a.x - (b.x + b.width))
        const yAligned = Math.abs(aCy - bCy) <= Math.max(14, minH * 0.5)
        if (yAligned && horizontalGap >= 12 && horizontalGap <= vp.width * 0.35 && widthRatio <= 2.2)
          return true
      }
    }
  }

  return false
}

function exposesNarrativeSearchCapability(toolDescriptors: readonly AgentToolDescriptor[]): boolean {
  return toolDescriptors.some(
    tool => tool.componentId === 'tool.memory-search-narrative'
      || tool.capabilities.includes('tool.inspect:memory.search_narrative'),
  )
}

export function hasRecentNarrativeSearchExecution(params: {
  stepIndex: number
  currentSceneKey?: string
  surfaceHash?: string
  timelineMemory?: TimelineMemoryState
  scratchpad?: readonly string[]
  cooldownSteps?: number
}): boolean {
  if (params.scratchpad?.some(line => line.startsWith('Tool [memory.search_narrative] =>')))
    return true

  const tl = params.timelineMemory
  if (!tl)
    return false

  const trimmedScene = params.currentSceneKey?.trim()
  if (trimmedScene && tl.lastNarrativeSearchSceneKey && tl.lastNarrativeSearchSceneKey === trimmedScene)
    return true

  const trimmedHash = params.surfaceHash?.trim()
  if (trimmedHash && tl.lastNarrativeSearchSurfaceHash && tl.lastNarrativeSearchSurfaceHash === trimmedHash)
    return true

  const cooldownSteps = Math.max(1, params.cooldownSteps ?? 2)
  if (
    tl.lastNarrativeSearchStep !== undefined
    && params.stepIndex >= tl.lastNarrativeSearchStep
    && (params.stepIndex - tl.lastNarrativeSearchStep) <= cooldownSteps
  ) {
    return true
  }

  return false
}

export function hasPriorStepNarrativeHistory(
  timelineMemory: TimelineMemoryState | undefined,
  currentStepIndex: number,
): boolean {
  if (!timelineMemory)
    return false
  return timelineMemory.narrativeArchive.some(line => line.stepIndex < currentStepIndex)
    || timelineMemory.episodicBeats.some(beat => beat.stepIndex < currentStepIndex)
}

export function shouldTriggerEvidenceCrossCheck(params: Omit<ResolveDeliberationModeParams, 'enableThinking'>): boolean {
  if (!isPromptModeV32OrNewer(params.promptMode))
    return false
  if (!params.enableMemory)
    return false

  const obs = params.observation
  if (obs.frameMetrics?.isDarkFrame)
    return false
  const isPixelSurface = obs.surfaceMode
    ? obs.surfaceMode === 'pixel'
    : (obs.elements.length === 0 && Boolean(obs.availableKeys?.length))
  if (isPixelSurface)
    return false

  if (!exposesNarrativeSearchCapability(params.toolDescriptors))
    return false

  const tl = params.timelineMemory
  if (!tl || !hasPriorStepNarrativeHistory(tl, params.stepIndex))
    return false

  const cooldownSteps = Math.max(1, params.narrativeSearchCooldownSteps ?? 2)
  if (hasRecentNarrativeSearchExecution({
    stepIndex: params.stepIndex,
    currentSceneKey: params.currentSceneKey,
    surfaceHash: obs.surfaceHash,
    timelineMemory: tl,
    scratchpad: params.scratchpad,
    cooldownSteps,
  })) {
    return false
  }

  const lexicon = params.consequenceLexicon ?? DEFAULT_COMMON_UI_LEXICON
  const forbiddenPatterns = params.forbiddenTextPatterns ?? []
  const enabledNonNav = obs.elements.filter(el => isEnabledNonNavInteractiveElement(el, obs.viewport))
  const nonDestructive = enabledNonNav.filter(
    el => isNonDestructiveCandidate(el, lexicon) && !matchesAnyForbiddenControlPattern(el, forbiddenPatterns),
  )
  const primaryChoiceControls = nonDestructive.filter(
    el => isPrimaryChoiceControl(el, lexicon) && !isSynthesizedLongProseDialogueLine(el, obs.viewport, forbiddenPatterns),
  )
  const nativeDomPrimaryChoices = primaryChoiceControls.filter(
    el => el.source !== 'ocr' && el.source !== 'detector',
  )
  const textEntryControls = nonDestructive.filter(el => isEnabledTextEntryControl(el))

  const hasInterrogativeText = obs.visibleTextBlocks.some(b => INTERROGATIVE_MARKER_RE.test(b.text))
    || (obs.layerV2?.ocrBlocks?.some(b => INTERROGATIVE_MARKER_RE.test(b.text)) ?? false)
  const hasDialogContext = obs.hasActiveDialog || nonDestructive.some(el => Boolean(el.inDialog))
  const hasExplicitOptionRoles = nativeDomPrimaryChoices.filter(
    el => ['option', 'radio', 'menuitemradio'].includes(el.role.toLowerCase()),
  ).length >= 2

  const hasInterrogativeOrModalInput = textEntryControls.length > 0 && (hasInterrogativeText || hasDialogContext)
  const hasBranchOrPresentationWindow = (nativeDomPrimaryChoices.length >= 2 || textEntryControls.length > 0)
    ? (
        (hasDialogContext && nativeDomPrimaryChoices.length >= 2)
        || hasExplicitOptionRoles
        || (hasInterrogativeText && nativeDomPrimaryChoices.length >= 2)
        || hasInterrogativeOrModalInput
      )
    : hasStructuredOcrChoiceGroup(obs, primaryChoiceControls, forbiddenPatterns)

  if (!hasBranchOrPresentationWindow)
    return false

  const hasNumericScoreEvaluator = params.evalState?.objectiveScore !== undefined
    || params.evalState?.targetObjectiveScore !== undefined
  if (hasNumericScoreEvaluator && !hasInterrogativeOrModalInput) {
    const hasSpeakerDialogue = tl.narrativeArchive.some(
      line => line.stepIndex < params.stepIndex && Boolean(line.speaker && line.speaker.trim()),
    ) || tl.episodicBeats.some(beat => beat.stepIndex < params.stepIndex && beat.kind === 'curated')
    const hasNarrativeLeads = Object.values(tl.leadLedger.leads).some(
      lead => lead.kind === 'narrative_mystery' || lead.kind === 'item_clue' || lead.kind === 'npc_quest',
    )
    if (!hasSpeakerDialogue && !hasNarrativeLeads)
      return false
  }

  return true
}

export function shouldTriggerTacticalMultiCandidate(params: {
  promptMode: PromptRenderMode
  observation: AtomicSurfaceObservation
  enableThinking: boolean
  consequenceLexicon?: ConsequenceLexicon
  forbiddenTextPatterns?: readonly string[]
}): boolean {
  if (!isPromptModeV32OrNewer(params.promptMode) || !params.enableThinking)
    return false

  const obs = params.observation
  if (obs.frameMetrics?.isDarkFrame)
    return false
  const isPixelSurface = obs.surfaceMode
    ? obs.surfaceMode === 'pixel'
    : (obs.elements.length === 0 && Boolean(obs.availableKeys?.length))
  if (isPixelSurface)
    return false

  const lexicon = params.consequenceLexicon ?? DEFAULT_COMMON_UI_LEXICON
  const forbiddenPatterns = params.forbiddenTextPatterns ?? []
  const candidates = obs.elements.filter(
    el => el.source !== 'detector'
      && isEnabledNonNavInteractiveElement(el, obs.viewport)
      && isNeutralStrategicCandidate(el, lexicon)
      && !matchesAnyForbiddenControlPattern(el, forbiddenPatterns)
      && !isSynthesizedLongProseDialogueLine(el, obs.viewport, forbiddenPatterns),
  )

  if (candidates.length < 3)
    return false

  let badgeOrHighlightCount = 0
  let quantitativeCandidateCount = 0
  const distinctZones = new Set<string>()
  const distinctRegionHints = new Set<string>()
  const distinctInteractiveRoles = new Set<string>()

  for (const el of candidates) {
    const zone = el.zone ?? classifyElementZone(el, obs.viewport)
    distinctZones.add(zone)
    if (el.regionHint && el.regionHint.trim())
      distinctRegionHints.add(el.regionHint.trim().toLowerCase())

    if (el.highlighted || (el.containerBadgeDelta?.length ?? 0) > 0)
      badgeOrHighlightCount += 1

    const label = `${el.name} ${el.description ?? ''} ${el.value ?? ''}`.trim()
    if (QUANTITATIVE_TOKEN_RE.test(label) || (el.containerBadgeDelta?.some(b => QUANTITATIVE_TOKEN_RE.test(b)) ?? false))
      quantitativeCandidateCount += 1

    distinctInteractiveRoles.add(el.role.trim().toLowerCase())
  }

  const hasVisibleResourceHud = obs.visibleTextBlocks.some(b => /\b\d+\s*\/\s*\d+\b/.test(b.text))
  const hasMultiDimensionalResources = (badgeOrHighlightCount >= 1 && quantitativeCandidateCount >= 1)
    || quantitativeCandidateCount >= 2
    || (quantitativeCandidateCount >= 1 && hasVisibleResourceHud)
  const hasHeterogeneousActionRoles = distinctZones.size >= 2
    || distinctRegionHints.size >= 2
    || distinctInteractiveRoles.size >= 2

  const isPureOcrSurface = candidates.every(el => el.source === 'ocr')
  if (isPureOcrSurface)
    return hasMultiDimensionalResources

  return hasMultiDimensionalResources || hasHeterogeneousActionRoles
}

export function resolveDeliberationMode(params: ResolveDeliberationModeParams): DeliberationMode {
  if (!isPromptModeV32OrNewer(params.promptMode))
    return 'standard'

  const needsEvidence = shouldTriggerEvidenceCrossCheck(params)
  const needsTactical = shouldTriggerTacticalMultiCandidate({
    promptMode: params.promptMode,
    observation: params.observation,
    enableThinking: params.enableThinking,
    consequenceLexicon: params.consequenceLexicon,
    forbiddenTextPatterns: params.forbiddenTextPatterns,
  })

  if (needsTactical && needsEvidence)
    return 'tactical_and_evidence'
  if (needsEvidence)
    return 'evidence_cross_check'
  if (needsTactical)
    return 'tactical_multi_candidate'
  return 'standard'
}

export function formatDeliberationGuardrailBlock(mode: DeliberationMode | undefined): string {
  if (!mode || mode === 'standard')
    return ''

  const lines: string[] = [`[Deliberation Guardrail (${mode})]:`]
  if (mode === 'evidence_cross_check' || mode === 'tactical_and_evidence') {
    lines.push(
      '- Evidence Cross-Check: Before committing to an option, item presentation, or answer referencing earlier scenes, call mode="tool_call" with capability="memory.search_narrative" using concrete proper nouns, numbers, or claims from the current prompt to verify the verbatim archived record.',
    )
  }
  if (mode === 'tactical_multi_candidate' || mode === 'tactical_and_evidence') {
    lines.push(
      '- Tactical Multi-Candidate Check: In <think>, evaluate resource/cost constraints, action ordering synergies, and target trade-offs across enabled (!disabled) candidates; do NOT pass or end the turn prematurely while positive-value affordable actions remain, then output ONE atomic JSON decision.',
    )
  }
  return lines.join('\n')
}
