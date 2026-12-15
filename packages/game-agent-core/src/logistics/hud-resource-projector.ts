import type { AtomicSurfaceObservation } from '../contracts/surface'
import type { ResourceChannelObservationInput } from './homeostatic-logistics-planner'
import type {
  ResourceChannel,
  ResourceDepletionEffect,
  ResourceRefreshScope,
  ResourceRole,
} from './logistics-contracts'

import { entriesOwnRecord, getOwnRecordValue } from './logistics-contracts'

export type HudResourceDepletionConsequence
  = | 'terminal_failure'
    | 'action_disabled'
    | 'currency'

export interface ProjectedHudResourceChannel {
  readonly channelId: string
  readonly canonicalKey: string
  readonly label: string
  readonly value: number
  readonly capacity?: number
  readonly depletionConsequence: HudResourceDepletionConsequence
  readonly role: ResourceRole
  readonly depletionEffect: ResourceDepletionEffect
  readonly refreshScope: ResourceRefreshScope
  readonly sourceKind: 'visible_text' | 'ocr_block' | 'element'
  readonly rawSnippet: string
  readonly confidence: number
}

interface ResourceLabelSpec {
  readonly canonicalKey: string
  readonly aliases: readonly string[]
  readonly depletionConsequence: HudResourceDepletionConsequence
  readonly role: ResourceRole
  readonly depletionEffect: ResourceDepletionEffect
  readonly refreshScope: ResourceRefreshScope
}

const RESOURCE_LABEL_SPECS: readonly ResourceLabelSpec[] = [
  // Terminal survival channels (depletion -> terminal failure risk)
  {
    canonicalKey: 'base_hp',
    aliases: ['base hp', 'core hp', 'nexus hp', '基地生命', '基地血量', '核心生命'],
    depletionConsequence: 'terminal_failure',
    role: 'survival',
    depletionEffect: 'terminal_risk',
    refreshScope: 'service',
  },
  {
    canonicalKey: 'hp',
    aliases: ['player hp', 'party hp', 'team hp', 'hit points', 'hitpoints', 'health', 'life', 'lives', 'vitality', 'hp', '生命值', '血量', '生命'],
    depletionConsequence: 'terminal_failure',
    role: 'survival',
    depletionEffect: 'terminal_risk',
    refreshScope: 'service',
  },
  {
    canonicalKey: 'integrity',
    aliases: ['hull integrity', 'integrity', 'hull', '耐久度', '耐久'],
    depletionConsequence: 'terminal_failure',
    role: 'survival',
    depletionEffect: 'terminal_risk',
    refreshScope: 'service',
  },
  {
    canonicalKey: 'credibility',
    aliases: ['credibility', 'trust', '威信', '信誉'],
    depletionConsequence: 'terminal_failure',
    role: 'survival',
    depletionEffect: 'terminal_risk',
    refreshScope: 'service',
  },
  {
    canonicalKey: 'sanity',
    aliases: ['sanity', '理智值', '理智'],
    depletionConsequence: 'terminal_failure',
    role: 'survival',
    depletionEffect: 'terminal_risk',
    refreshScope: 'service',
  },
  // Action / consumable / tactical energy channels
  {
    canonicalKey: 'dp',
    aliases: ['deployment points', 'deploy points', 'dp', '部署费用'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'encounter',
  },
  {
    canonicalKey: 'mp',
    aliases: ['mana', 'mp', '法力值', '法力', '魔力'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'service',
  },
  {
    canonicalKey: 'pp',
    aliases: ['pp'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'service',
  },
  {
    canonicalKey: 'sp',
    aliases: ['skill points', 'sp'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'encounter',
  },
  {
    canonicalKey: 'ap',
    aliases: ['action points', 'ap'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'turn',
  },
  {
    canonicalKey: 'energy',
    aliases: ['energy', '能量'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'encounter',
  },
  {
    canonicalKey: 'stamina',
    aliases: ['stamina', '体力值', '体力'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'service',
  },
  {
    canonicalKey: 'ammo',
    aliases: ['ammo', 'ammunition', '弹药'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'service',
  },
  {
    canonicalKey: 'fuel',
    aliases: ['fuel', '燃料'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'service',
  },
  {
    canonicalKey: 'charge',
    aliases: ['skill charge', 'charge', '技能充能', '充能'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'encounter',
  },
  {
    canonicalKey: 'shield',
    aliases: ['shield', '护盾'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'reduced_options',
    refreshScope: 'encounter',
  },
  {
    canonicalKey: 'cost',
    aliases: ['cost', '费用'],
    depletionConsequence: 'action_disabled',
    role: 'action',
    depletionEffect: 'action_disabled',
    refreshScope: 'encounter',
  },
  // Currency / stock channels
  {
    canonicalKey: 'gold',
    aliases: ['gold', 'coins', 'coin', 'credits', 'money', '金币', '金钱', '货币'],
    depletionConsequence: 'currency',
    role: 'stock',
    depletionEffect: 'reduced_options',
    refreshScope: 'persistent',
  },
]

interface FlattenedAliasEntry {
  readonly alias: string
  readonly isAscii: boolean
  readonly spec: ResourceLabelSpec
}

const FLATTENED_ALIASES: readonly FlattenedAliasEntry[] = RESOURCE_LABEL_SPECS
  .flatMap(spec =>
    spec.aliases.map(alias => ({
      alias,
      isAscii: /^[a-z0-9\s]+$/i.test(alias),
      spec,
    })),
  )
  .sort((a, b) => b.alias.length - a.alias.length)

function escapeRegExp(raw: string): string {
  return raw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

const ALIAS_ALTERNATION = FLATTENED_ALIASES
  .map(entry => escapeRegExp(entry.alias).replace(/\s+/g, '\\s+'))
  .join('|')

const ALIAS_LOOKUP = new Map<string, FlattenedAliasEntry>(
  FLATTENED_ALIASES.map(entry => [entry.alias.toLowerCase().replace(/\s+/g, ' '), entry]),
)

const ADVERSARIAL_OWNER_PREFIX_RE = /(?:^|[\s|·•,([\-:])(?:enemy|boss|opponent|rival|foe|hostile|target|敌方|敌人|对手|首领|目标)[\s\-_:：]*$/iu
const EXCLUDED_NON_RESOURCE_PREFIX_RE = /(?:^|[\s|·•,([\-:])(?:wave|waves|stage|stages|floor|room|level|lvl|lv|turn|turns|round|rounds|step|steps|score|points|pts|defeated|kills?|killed|enemies|page|pg|fps|ping|combo|streak|rank|tier|chapter|act|day|year|month|time|date|波次|关卡|回合|步数|分数|得分|积分|歼敌|击杀|页|第\s*\d+\s*页|帧率|连击|章节|日期|时间)[\s.\-_:：]*$/iu
const SENTENCE_PROSE_PUNCT_RE = /[。！？!?]/u
const MAX_PLAUSIBLE_HUD_VALUE = 100_000_000

// Label-first patterns:
//   1. `<label> [:=\s]+ <cur> / <max>`  (e.g. `Base HP: 3/3`, `HP 24/30`, `生命值: 80/100`)
//   2. `<label> [:=\s]+ <cur>%`         (e.g. `Integrity: 75%`, `能量 100%`)
//   3. `<label> \s*[:=：]\s* <cur>`      (e.g. `DP: 22`, `Gold: 150`, `费用：18`)
//   4. `<label> \s+ <cur>`              (e.g. `DP 22`, `HP 20`, `血量 80` in HUD/concise context)
const LABEL_FIRST_RE = new RegExp(
  `(${ALIAS_ALTERNATION})(?:\\s*([:=：])\\s*|\\s+)(\\d+(?:\\.\\d+)?)(?:\\s*\\/\\s*(\\d+(?:\\.\\d+)?)|\\s*(%))?`,
  'giu',
)

// Value-first patterns (strictly require `/` or `%` to avoid matching `"3 lives left"` or `"10 gold coins"` in prose):
//   1. `<cur> / <max> <label>` (e.g. `3/3 HP`, `15/20 PP`)
//   2. `<cur>% <label>`        (e.g. `85% HP`, `40% Hull`)
const VALUE_FIRST_RE = new RegExp(
  `(\\d+(?:\\.\\d+)?)(?:\\s*\\/\\s*(\\d+(?:\\.\\d+)?)|\\s*(%))\\s*(${ALIAS_ALTERNATION})`,
  'giu',
)

function maskTemporalAndDateTokens(text: string): string {
  const mask = (m: string) => ' '.repeat(m.length)
  return text
    // ISO / slash dates (`2026-12-14`, `2026/12/14`)
    .replace(/\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b/g, mask)
    // Clock timestamps (`16:57`, `23:15:08`)
    .replace(/\b\d{1,2}:\d{2}(?::\d{2})?\b/g, mask)
    // CJK dates (`12月14日`, `2026年12月14日`)
    .replace(/(?:\d{2,4}年)?\d{1,2}月\d{1,2}日/gu, mask)
}

function isAsciiWordChar(ch: string | undefined): boolean {
  return Boolean(ch && /\w/.test(ch))
}

function hasValidBoundaryForEntry(
  text: string,
  startIdx: number,
  endIdx: number,
  entry: FlattenedAliasEntry,
): boolean {
  if (!entry.isAscii)
    return true
  const prev = startIdx > 0 ? text[startIdx - 1] : undefined
  const next = endIdx < text.length ? text[endIdx] : undefined
  return !isAsciiWordChar(prev) && !isAsciiWordChar(next)
}

function overlapsSpan(usedSpans: readonly [number, number][], start: number, end: number): boolean {
  return usedSpans.some(([s, e]) => start < e && end > s)
}

interface TextCandidateSource {
  readonly text: string
  readonly sourceKind: 'visible_text' | 'ocr_block' | 'element'
  readonly isHudRegion: boolean
  readonly isDialogProseRegion: boolean
  readonly confidence: number
}

function collectCandidateTextSources(observation: AtomicSurfaceObservation): TextCandidateSource[] {
  const sources: TextCandidateSource[] = []

  for (const block of observation.visibleTextBlocks ?? []) {
    const clean = block.text.replace(/\s+/g, ' ').trim()
    if (!clean)
      continue
    const reg = block.region.toLowerCase()
    const isHud = /hud|header|status|top|bar|stat|sidebar|panel|party|resource/i.test(reg)
    const isDialog = /dialog|subtitle|caption|narrative|story|log/i.test(reg)
    sources.push({
      text: clean.slice(0, 600),
      sourceKind: 'visible_text',
      isHudRegion: isHud,
      isDialogProseRegion: isDialog,
      confidence: isHud ? 0.95 : 0.88,
    })
  }

  for (const ocr of observation.layerV2?.ocrBlocks ?? []) {
    const clean = ocr.text.replace(/\s+/g, ' ').trim()
    if (!clean)
      continue
    const conf = ocr.confidence ?? 0.85
    if (conf < 0.55)
      continue
    const isHud = ocr.zone === 'top_hud'
    const isDialog = ocr.zone === 'bottom_dialog'
    sources.push({
      text: clean.slice(0, 400),
      sourceKind: 'ocr_block',
      isHudRegion: isHud,
      isDialogProseRegion: isDialog,
      confidence: Math.min(0.95, conf),
    })
  }

  for (const el of observation.elements ?? []) {
    if (el.inNavigation)
      continue
    if (el.role === 'link' || el.tag === 'a')
      continue
    const combined = [el.name?.trim(), el.description?.trim()]
      .filter((part): part is string => Boolean(part))
      .join(' ')
      .replace(/\s+/g, ' ')
      .trim()
    if (!combined || combined.length > 140)
      continue
    const isHud = el.zone === 'top_bar' || el.zone === 'side_panel' || el.zone === 'bottom_bar'
    sources.push({
      text: combined,
      sourceKind: 'element',
      isHudRegion: isHud,
      isDialogProseRegion: false,
      confidence: el.source === 'ocr' ? 0.8 : 0.86,
    })
  }

  return sources
}

function resolveChannelId(
  canonicalKey: string,
  existingChannels?: Readonly<Record<string, ResourceChannel>>,
): { channelId: string, existing?: ResourceChannel } {
  if (!existingChannels)
    return { channelId: canonicalKey }

  const exactBare = getOwnRecordValue(existingChannels, canonicalKey)
  if (exactBare)
    return { channelId: exactBare.channelId, existing: exactBare }

  const exactHud = getOwnRecordValue(existingChannels, `hud:${canonicalKey}`)
  if (exactHud)
    return { channelId: exactHud.channelId, existing: exactHud }

  for (const [, ch] of entriesOwnRecord(existingChannels)) {
    const cid = ch.channelId.trim().toLowerCase()
    const owner = ch.ownerKey.trim().toLowerCase()
    if (cid === canonicalKey || cid === `hud:${canonicalKey}` || owner === canonicalKey || cid.endsWith(`:${canonicalKey}`))
      return { channelId: ch.channelId, existing: ch }
  }
  return { channelId: canonicalKey }
}

const SPEC_BY_CANONICAL_KEY = new Map<string, ResourceLabelSpec>(
  RESOURCE_LABEL_SPECS.map(spec => [spec.canonicalKey, spec]),
)

/**
 * Resolves generic cross-genre `role`, `depletionEffect`, and `refreshScope` for a canonical
 * resource key (e.g. `base_hp`, `dp`, `gold`, `pp`, `credibility`), returning `undefined`
 * for custom/unclassified explicit semantic channels so callers preserve their default policy.
 */
export function resolveGenericHudResourceMetadata(channelKey: string): {
  readonly canonicalKey: string
  readonly depletionConsequence: HudResourceDepletionConsequence
  readonly role: ResourceRole
  readonly depletionEffect: ResourceDepletionEffect
  readonly refreshScope: ResourceRefreshScope
} | undefined {
  const norm = channelKey.trim().toLowerCase().replace(/^hud:/, '')
  const direct = SPEC_BY_CANONICAL_KEY.get(norm)
  if (direct) {
    return {
      canonicalKey: direct.canonicalKey,
      depletionConsequence: direct.depletionConsequence,
      role: direct.role,
      depletionEffect: direct.depletionEffect,
      refreshScope: direct.refreshScope,
    }
  }
  const aliasEntry = ALIAS_LOOKUP.get(norm.replace(/_/g, ' '))
  if (!aliasEntry)
    return undefined
  return {
    canonicalKey: aliasEntry.spec.canonicalKey,
    depletionConsequence: aliasEntry.spec.depletionConsequence,
    role: aliasEntry.spec.role,
    depletionEffect: aliasEntry.spec.depletionEffect,
    refreshScope: aliasEntry.spec.refreshScope,
  }
}

function isPlausibleResourceReading(cur: number, cap?: number): boolean {
  if (!Number.isFinite(cur) || cur < 0 || cur > MAX_PLAUSIBLE_HUD_VALUE)
    return false
  if (cap !== undefined) {
    if (!Number.isFinite(cap) || cap <= 0 || cap > MAX_PLAUSIBLE_HUD_VALUE)
      return false
    // Reject obvious misparses where current exceeds 4x capacity (while permitting shields/overheal up to 4x)
    if (cur > cap * 4)
      return false
  }
  return true
}

function rankProjectedCandidate(cand: ProjectedHudResourceChannel, isHudRegion: boolean): number {
  let score = cand.confidence * 10
  if (cand.capacity !== undefined)
    score += 50
  if (isHudRegion)
    score += 20
  if (cand.sourceKind === 'visible_text')
    score += 10
  else if (cand.sourceKind === 'ocr_block')
    score += 6
  return score
}

/**
 * Pure, game-agnostic numeric HUD resource projector (`M14-1A`, `I2 = 0`):
 * Extracts cross-genre survival (`HP`, `Base HP`, `Credibility`, `Integrity`, `Sanity`, ...),
 * tactical action (`DP`, `MP`, `PP`, `Energy`, `Stamina`, `Ammo`, `Charge`, `Shield`, ...),
 * and currency (`Gold`, `Coins`, ...) readings from `visibleTextBlocks`, OCR blocks, and
 * non-navigation UI element labels while rejecting progress counters (`Wave`, `Stage`, `Turn`,
 * `Score`, `Kills`, `Page 1/1`), timestamps (`16:57`), dates, and enemy/boss health bars.
 */
export function projectNumericHudResourcesFromObservation(
  observation: AtomicSurfaceObservation,
  options: {
    existingChannels?: Readonly<Record<string, ResourceChannel>>
  } = {},
): ProjectedHudResourceChannel[] {
  const sources = collectCandidateTextSources(observation)
  if (sources.length === 0)
    return []

  const bestByChannel = new Map<string, { item: ProjectedHudResourceChannel, rank: number }>()

  const considerCandidate = (item: ProjectedHudResourceChannel, isHudRegion: boolean) => {
    const rank = rankProjectedCandidate(item, isHudRegion)
    const prev = bestByChannel.get(item.channelId)
    if (!prev || rank > prev.rank)
      bestByChannel.set(item.channelId, { item, rank })
  }

  for (const src of sources) {
    const masked = maskTemporalAndDateTokens(src.text)
    const usedSpans: Array<[number, number]> = []
    const hasProsePunctuation = SENTENCE_PROSE_PUNCT_RE.test(src.text)

    // Pass 1: `<label> [:=\s]+ <cur>(/<max> | %)?`
    LABEL_FIRST_RE.lastIndex = 0
    for (let match = LABEL_FIRST_RE.exec(masked); match !== null; match = LABEL_FIRST_RE.exec(masked)) {
      const fullStart = match.index
      const fullEnd = fullStart + match[0].length
      if (overlapsSpan(usedSpans, fullStart, fullEnd))
        continue

      const rawLabel = match[1]!
      const separator = match[2]
      const rawCur = match[3]!
      const rawMax = match[4]
      const rawPct = match[5]

      const normLabel = rawLabel.toLowerCase().replace(/\s+/g, ' ').trim()
      const entry = ALIAS_LOOKUP.get(normLabel)
      if (!entry)
        continue

      const labelEnd = fullStart + rawLabel.length
      if (!hasValidBoundaryForEntry(masked, fullStart, labelEnd, entry))
        continue

      // Ensure numeric tail is not glued into an identifier or trailing time/slash fragment (e.g. `HP 10a`, `1/1/2026`)
      const trailingChar = masked[fullEnd]
      if (isAsciiWordChar(trailingChar))
        continue
      if (trailingChar === '/' && !rawMax)
        continue

      // Reject bare space-separated scalar `<label> <num>` inside narrative sentence prose
      const hasExplicitStructure = Boolean(separator || rawMax || rawPct)
      if (!hasExplicitStructure && (src.isDialogProseRegion || hasProsePunctuation))
        continue

      const prefixWindow = masked.slice(Math.max(0, fullStart - 28), fullStart)
      if (ADVERSARIAL_OWNER_PREFIX_RE.test(prefixWindow))
        continue
      if (EXCLUDED_NON_RESOURCE_PREFIX_RE.test(prefixWindow))
        continue

      const cur = Number(rawCur)
      const cap = rawMax !== undefined
        ? Number(rawMax)
        : (rawPct === '%' ? 100 : undefined)
      if (!isPlausibleResourceReading(cur, cap))
        continue

      usedSpans.push([fullStart, fullEnd])
      const resolved = resolveChannelId(entry.spec.canonicalKey, options.existingChannels)
      const finalCap = cap ?? resolved.existing?.estimate?.capacity
      considerCandidate({
        channelId: resolved.channelId,
        canonicalKey: entry.spec.canonicalKey,
        label: rawLabel.trim(),
        value: cur,
        ...(finalCap !== undefined ? { capacity: finalCap } : {}),
        depletionConsequence: entry.spec.depletionConsequence,
        role: resolved.existing?.role ?? entry.spec.role,
        depletionEffect: resolved.existing?.depletionEffect ?? entry.spec.depletionEffect,
        refreshScope: resolved.existing?.refreshScope ?? entry.spec.refreshScope,
        sourceKind: src.sourceKind,
        rawSnippet: src.text.slice(fullStart, fullEnd).trim(),
        confidence: hasExplicitStructure ? src.confidence : Math.max(0.7, src.confidence - 0.08),
      }, src.isHudRegion)
    }

    // Pass 2: `<cur>/<max> <label>` or `<cur>% <label>`
    VALUE_FIRST_RE.lastIndex = 0
    for (let match = VALUE_FIRST_RE.exec(masked); match !== null; match = VALUE_FIRST_RE.exec(masked)) {
      const fullStart = match.index
      const fullEnd = fullStart + match[0].length
      if (overlapsSpan(usedSpans, fullStart, fullEnd))
        continue

      const rawCur = match[1]!
      const rawMax = match[2]
      const rawPct = match[3]
      const rawLabel = match[4]!

      const normLabel = rawLabel.toLowerCase().replace(/\s+/g, ' ').trim()
      const entry = ALIAS_LOOKUP.get(normLabel)
      if (!entry)
        continue

      const labelStart = fullEnd - rawLabel.length
      if (!hasValidBoundaryForEntry(masked, labelStart, fullEnd, entry))
        continue
      if (fullStart > 0 && isAsciiWordChar(masked[fullStart - 1]))
        continue

      const prefixWindow = masked.slice(Math.max(0, fullStart - 28), fullStart)
      if (ADVERSARIAL_OWNER_PREFIX_RE.test(prefixWindow))
        continue
      if (EXCLUDED_NON_RESOURCE_PREFIX_RE.test(prefixWindow))
        continue

      const cur = Number(rawCur)
      const cap = rawMax !== undefined
        ? Number(rawMax)
        : (rawPct === '%' ? 100 : undefined)
      if (!isPlausibleResourceReading(cur, cap))
        continue

      usedSpans.push([fullStart, fullEnd])
      const resolved = resolveChannelId(entry.spec.canonicalKey, options.existingChannels)
      const finalCap = cap ?? resolved.existing?.estimate?.capacity
      considerCandidate({
        channelId: resolved.channelId,
        canonicalKey: entry.spec.canonicalKey,
        label: rawLabel.trim(),
        value: cur,
        ...(finalCap !== undefined ? { capacity: finalCap } : {}),
        depletionConsequence: entry.spec.depletionConsequence,
        role: resolved.existing?.role ?? entry.spec.role,
        depletionEffect: resolved.existing?.depletionEffect ?? entry.spec.depletionEffect,
        refreshScope: resolved.existing?.refreshScope ?? entry.spec.refreshScope,
        sourceKind: src.sourceKind,
        rawSnippet: src.text.slice(fullStart, fullEnd).trim(),
        confidence: src.confidence,
      }, src.isHudRegion)
    }
  }

  return [...bestByChannel.values()]
    .map(entry => entry.item)
    .sort((a, b) => a.channelId.localeCompare(b.channelId))
}

/**
 * Builds a non-overwriting `layerV2.semantic` patch (`resource:<key>.current` / `.capacity`)
 * from generic HUD numeric observations so downstream semantic readers and runtime logistics
 * share a single authoritative resource view without overwriting explicit driver probes.
 */
export function buildProjectedHudSemanticPatch(
  observation: AtomicSurfaceObservation,
  existingSemantic?: Readonly<Record<string, string | number | boolean>>,
): Record<string, string | number | boolean> | undefined {
  const projected = projectNumericHudResourcesFromObservation(observation)
  if (projected.length === 0)
    return undefined

  const existing = existingSemantic ?? observation.layerV2?.semantic ?? {}
  const hasExplicitEntityHp = Object.keys(existing).some(k => /^entity:[^.]+\.(?:hp|hpratio)$/i.test(k.trim()))
  const patch: Record<string, string | number | boolean> = {}
  let addedAny = false
  for (const item of projected) {
    if (item.canonicalKey === 'hp' && hasExplicitEntityHp)
      continue
    const curKey = `resource:${item.canonicalKey}.current`
    const bareKey = `resource:${item.canonicalKey}`
    if (existing[curKey] === undefined && existing[bareKey] === undefined) {
      patch[curKey] = item.value
      addedAny = true
    }
    if (item.capacity !== undefined) {
      const capKey = `resource:${item.canonicalKey}.capacity`
      if (existing[capKey] === undefined) {
        patch[capKey] = item.capacity
        addedAny = true
      }
    }
  }
  return addedAny ? patch : undefined
}

/**
 * Converts projected HUD resources into `ResourceChannelObservationInput[]` ready for
 * `observeAndDecayResourceChannels` (used uniformly in Stage 2, Stage 6, and live micro-step interrupts).
 */
export function buildHudResourceChannelObservations(params: {
  observation: AtomicSurfaceObservation
  stepIndex: number
  phase: 'before' | 'after' | 'micro_step'
  existingChannels?: Readonly<Record<string, ResourceChannel>>
}): ResourceChannelObservationInput[] {
  const projected = projectNumericHudResourcesFromObservation(params.observation, {
    existingChannels: params.existingChannels,
  })
  if (projected.length === 0)
    return []

  const evidenceRef = `hud:${params.observation.surfaceHash}:s${params.stepIndex}:${params.phase}`
  return projected.map(item => ({
    channelId: item.channelId,
    ownerKey: item.canonicalKey,
    role: item.role,
    value: item.value,
    ...(item.capacity !== undefined ? { capacity: item.capacity } : {}),
    confidence: item.confidence,
    refreshScope: item.refreshScope,
    depletionEffect: item.depletionEffect,
    evidenceRef,
  }))
}
