import type {
  AtomicElementBBox,
  AtomicMacroStep,
  AtomicRefReboundReceipt,
  AtomicSurfaceObservation,
  AtomicUiAction,
  AtomicUiElement,
} from './surface'

import * as v from 'valibot'

import {
  actionMatchesForbiddenPattern,
  isSynthesizedLongProseDialogueLine,
  resolveActionTargets,
} from './surface'
import { DEFAULT_RUNTIME_TUNING } from './tuning'

export type ConsequenceClass
  = | 'neutral'
    | 'reversible_nav'
    | 'irreversible'
    | 'real_money'
    | 'online_match'

export interface ConsequenceLexicon {
  packId: string
  version: string
  description?: string
  consequences: {
    real_money: string[]
    online_match: string[]
    irreversible: string[]
    reversible_nav: string[]
  }
}

export interface ConsequenceCommitPolicy {
  allowRealMoney?: boolean
  allowOnlineMatch?: boolean
  allowIrreversible?: boolean
}

export interface ConsequenceViolation {
  consequence: ConsequenceClass
  label: string
}

export const DEFAULT_CONSEQUENCE_COMMIT_POLICY: Required<ConsequenceCommitPolicy> = {
  allowRealMoney: false,
  allowOnlineMatch: false,
  allowIrreversible: true,
}

export const ConsequenceLexiconSchema = v.object({
  packId: v.pipe(v.string(), v.nonEmpty()),
  version: v.pipe(v.string(), v.nonEmpty()),
  description: v.optional(v.string()),
  consequences: v.object({
    real_money: v.array(v.string()),
    online_match: v.array(v.string()),
    irreversible: v.array(v.string()),
    reversible_nav: v.array(v.string()),
  }),
})

/**
 * Default multilingual UI consequence lexicon matching `config/packs/common-ui.json`.
 * Separates safe reversible dismissal/help controls (`reversible_nav`) from
 * destructive (`irreversible`), matchmaking (`online_match`), and payment (`real_money`) actions.
 */
export const DEFAULT_COMMON_UI_LEXICON: ConsequenceLexicon = {
  packId: 'common-ui',
  version: '1.0.0',
  consequences: {
    real_money: [
      'buy now',
      'purchase',
      'checkout',
      'real money',
      'top up',
      '充值',
      '立即购买',
      '确认支付',
      '課金',
      '購入する',
    ],
    online_match: [
      'find ranked',
      'ranked match',
      'matchmaking',
      '排位匹配',
      '匹配对手',
      'ランクマッチ',
    ],
    irreversible: [
      'new game',
      'restart',
      'reset',
      'quit',
      'exit',
      'logout',
      'sign out',
      'delete',
      'forfeit',
      'surrender',
      'concede',
      'discard',
      'abandon',
      'leave',
      'confirm delete',
      '重开',
      '重启',
      '重置',
      '重新开始',
      '退出',
      '删除',
      '投降',
      '认输',
      '放弃',
      '弃牌',
      '离开房间',
      '解散',
      '确认删除',
      'リセット',
      '削除',
      '終了',
      '降参',
      '投了',
    ],
    reversible_nav: [
      'back',
      'close',
      'cancel',
      'help',
      '关闭',
      '取消',
      '帮助',
      '指南',
      '说明',
      '戻る',
      '閉じる',
      'キャンセル',
      'ヘルプ',
    ],
  },
}

const ASCII_WORD_RE = /^[\w\s-]+$/

function escapeRegexLiteral(input: string): string {
  return input.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function matchesLexiconTerm(normalizedHaystack: string, rawTerm: string): boolean {
  const term = rawTerm.trim().toLowerCase()
  if (!term)
    return false
  if (ASCII_WORD_RE.test(term)) {
    const pattern = new RegExp(`\\b${escapeRegexLiteral(term)}\\b`, 'i')
    return pattern.test(normalizedHaystack)
  }
  return normalizedHaystack.includes(term)
}

export function normalizeSingletonLabel(label: string): string {
  return label.replace(/\s+/g, ' ').trim().toLowerCase()
}

/**
 * Returns every matched `ConsequenceClass` for `text` in descending severity order
 * (`real_money` -> `online_match` -> `irreversible` -> `reversible_nav`, or `['neutral']`
 * when no lexicon bucket matches). Used by policy checks so an allowed higher-severity
 * class on a merged multi-risk label (e.g. `delete | purchase` under `allowRealMoney: true,
 * allowIrreversible: false`) can never mask a disallowed lower-ranked risk class (`P1-3`).
 */
export function classifyAllTextConsequences(
  text: string,
  lexicon: ConsequenceLexicon = DEFAULT_COMMON_UI_LEXICON,
): ConsequenceClass[] {
  const normalized = normalizeSingletonLabel(text)
  if (!normalized)
    return ['neutral']

  const matched: ConsequenceClass[] = []
  if (lexicon.consequences.real_money.some(term => matchesLexiconTerm(normalized, term)))
    matched.push('real_money')
  if (lexicon.consequences.online_match.some(term => matchesLexiconTerm(normalized, term)))
    matched.push('online_match')
  if (lexicon.consequences.irreversible.some(term => matchesLexiconTerm(normalized, term)))
    matched.push('irreversible')
  if (lexicon.consequences.reversible_nav.some(term => matchesLexiconTerm(normalized, term)))
    matched.push('reversible_nav')

  return matched.length > 0 ? matched : ['neutral']
}

/**
 * Classifies a human-visible control label into a primary `ConsequenceClass` using an
 * externalizable `ConsequenceLexicon` (highest-consequence bucket wins).
 */
export function classifyTextConsequence(
  text: string,
  lexicon: ConsequenceLexicon = DEFAULT_COMMON_UI_LEXICON,
): ConsequenceClass {
  return classifyAllTextConsequences(text, lexicon)[0] ?? 'neutral'
}

export function classifyElementConsequence(
  el: AtomicUiElement,
  lexicon: ConsequenceLexicon = DEFAULT_COMMON_UI_LEXICON,
): ConsequenceClass {
  const label = `${el.name} ${el.description ?? ''}`.trim()
  return classifyTextConsequence(label, lexicon)
}

export function isDestructiveConsequence(consequence: ConsequenceClass): boolean {
  return consequence === 'irreversible'
    || consequence === 'real_money'
    || consequence === 'online_match'
}

export function isConsequenceAllowedByPolicy(
  consequence: ConsequenceClass,
  policy?: ConsequenceCommitPolicy,
): boolean {
  const resolved = {
    ...DEFAULT_CONSEQUENCE_COMMIT_POLICY,
    ...policy,
  }
  if (consequence === 'real_money')
    return resolved.allowRealMoney
  if (consequence === 'online_match')
    return resolved.allowOnlineMatch
  if (consequence === 'irreversible')
    return resolved.allowIrreversible
  return true
}

/**
 * Checks whether an atomic commit action targets an element whose `ConsequenceClass`
 * is disallowed by the active `ConsequenceCommitPolicy` (`real_money` and `online_match`
 * are rejected by default even when selected explicitly by a model).
 */
export function checkActionConsequenceViolation(
  action: AtomicUiAction,
  elements: readonly AtomicUiElement[],
  lexicon: ConsequenceLexicon = DEFAULT_COMMON_UI_LEXICON,
  policy?: ConsequenceCommitPolicy,
  viewport?: { width: number, height: number },
): ConsequenceViolation | undefined {
  for (const el of resolveActionTargets(action, elements, viewport)) {
    const exemptNarrativeIrreversibleOnName = isSynthesizedLongProseDialogueLine(
      el,
      viewport,
      lexicon.consequences.irreversible,
    )
    // `V2-05` + `M9-1.3 P1-3` + `M10-2.1 P1-02`: Classify each distinct semantic source (`name`, `description`, `value`)
    // plus the combined cross-attribute string across all matched consequence classes; `real_money` and `online_match`
    // are NEVER exempted even on combined cross-field strings (`buy` + `now`, `ranked` + `match`).
    const candidates: Array<{ text: string, fromOcrProseName: boolean }> = [
      { text: el.name, fromOcrProseName: exemptNarrativeIrreversibleOnName },
      ...(el.description ? [{ text: el.description, fromOcrProseName: false }] : []),
      ...(el.value ? [{ text: el.value, fromOcrProseName: false }] : []),
      { text: `${el.name} ${el.description ?? ''} ${el.value ?? ''}`.trim(), fromOcrProseName: exemptNarrativeIrreversibleOnName },
    ].filter(item => Boolean(item.text && item.text.trim()))
    for (const candidate of candidates) {
      for (const consequence of classifyAllTextConsequences(candidate.text, lexicon)) {
        if (candidate.fromOcrProseName && (consequence === 'irreversible' || consequence === 'reversible_nav'))
          continue
        if (!isConsequenceAllowedByPolicy(consequence, policy)) {
          return {
            consequence,
            label: candidate.text || el.ref,
          }
        }
      }
    }
  }
  return undefined
}

export function checkMacroStepConsequenceViolation(
  step: AtomicMacroStep,
  lexicon: ConsequenceLexicon = DEFAULT_COMMON_UI_LEXICON,
  policy?: ConsequenceCommitPolicy,
): ConsequenceViolation | undefined {
  if (!step.nameIncludes)
    return undefined
  for (const consequence of classifyAllTextConsequences(step.nameIncludes, lexicon)) {
    if (!isConsequenceAllowedByPolicy(consequence, policy)) {
      return {
        consequence,
        label: step.nameIncludes,
      }
    }
  }
  return undefined
}

function isInteractiveButtonControl(el: AtomicUiElement): boolean {
  if (el.disabled)
    return false
  if (['switch', 'checkbox', 'radio', 'textbox', 'combobox', 'select', 'textarea', 'canvas'].includes(el.role))
    return false
  if (['input', 'select', 'textarea', 'canvas'].includes(el.tag))
    return false
  const label = `${el.name} ${el.description ?? ''}`.trim()
  return label.length > 0
}

/**
 * Returns true for enabled primary game controls with `'neutral'` consequence
 * (eligible for candidate counting and verified singleton short-circuiting).
 */
export function isNonDestructiveActionButton(
  el: AtomicUiElement,
  lexicon: ConsequenceLexicon = DEFAULT_COMMON_UI_LEXICON,
): boolean {
  if (!isInteractiveButtonControl(el))
    return false
  return classifyElementConsequence(el, lexicon) === 'neutral'
}

/**
 * Returns true for safe reversible navigation/dismissal controls (`back`, `close`,
 * `cancel`, `help`) that are non-destructive when used as an explicit fallback,
 * while remaining excluded from zero-LLM short-circuiting.
 */
export function isReversibleNavigationButton(
  el: AtomicUiElement,
  lexicon: ConsequenceLexicon = DEFAULT_COMMON_UI_LEXICON,
): boolean {
  if (!isInteractiveButtonControl(el))
    return false
  return classifyElementConsequence(el, lexicon) === 'reversible_nav'
}

/**
 * Excludes site navigation chrome and top-banner anchor links using the configured
 * `navHeaderSafeTopPx` threshold (`DEFAULT_RUNTIME_TUNING.perception.navHeaderSafeTopPx`).
 */
export function isSafeFallbackDomElement(
  el: AtomicUiElement,
  navHeaderSafeTopPx: number = DEFAULT_RUNTIME_TUNING.perception.navHeaderSafeTopPx,
): boolean {
  if (el.inNavigation)
    return false
  if (el.tag === 'a' && !el.inDialog && el.bbox.y < navHeaderSafeTopPx)
    return false
  return true
}

export function getEnabledActionButtons(
  obs: AtomicSurfaceObservation,
  lexicon: ConsequenceLexicon = DEFAULT_COMMON_UI_LEXICON,
): AtomicUiElement[] {
  return obs.elements.filter(el => isNonDestructiveActionButton(el, lexicon))
}

export function findScopedSoleActionButton(
  obs: AtomicSurfaceObservation,
  lexicon: ConsequenceLexicon = DEFAULT_COMMON_UI_LEXICON,
): AtomicUiElement | undefined {
  const rawPrimary = obs.elements.filter(
    el => !el.disabled
      && !el.inNavigation
      && el.role !== 'link'
      && el.tag !== 'a'
      && el.role !== 'tab'
      && el.tag !== 'summary'
      && el.hasPopup !== true
      && !['switch', 'checkbox', 'radio', 'textbox', 'combobox', 'select', 'textarea', 'canvas'].includes(el.role)
      && !['input', 'select', 'textarea', 'canvas'].includes(el.tag)
      && el.checked === undefined
      && el.pressed === undefined
      && el.expanded === undefined,
  )
  const scoped = obs.hasActiveDialog ? rawPrimary.filter(el => el.inDialog) : rawPrimary
  if (scoped.length !== 1)
    return undefined
  const sole = scoped[0]!
  // `P1-3`: Heuristic visual icon detector candidates (`source: 'detector'`) must NEVER trigger
  // zero-LLM singleton auto-click short-circuits without strategist deliberation!
  if (sole.source === 'detector')
    return undefined
  return isNonDestructiveActionButton(sole, lexicon) ? sole : undefined
}

export interface RebindDomCandidate {
  index: number
  ref?: string
  role: string
  tag?: string
  name: string
  description?: string
  value?: string
  regionHint?: string
  inDialog?: boolean
  inNavigation?: boolean
  disabled: boolean
  bbox: AtomicElementBBox
}

export type StrictRebindSelectionResult
  = | {
    status: 'rebound'
    candidateIndex: number
    element: AtomicUiElement
    receipt: AtomicRefReboundReceipt
  }
  | { status: 'async_disabled' }
  | { status: 'blocked_forbidden', pattern: string, candidateIndex: number }
  | { status: 'blocked_consequence', violation: ConsequenceViolation, candidateIndex: number }
  | { status: 'missing' }

/**
 * Strictly rebinds a stale DOM element reference after an SPA background re-render (`P1-2`):
 * 1. Requires EXACT normalized `role` equality AND EXACT normalized `name` equality
 *    (never substring `includes`, so `"取消盯着点"` never matches `"盯着点"` and
 *    `"让过"` never matches `"不连锁，让过"`), within `maxDistancePx` (default `140`).
 * 2. Re-runs `actionMatchesForbiddenPattern` and `checkActionConsequenceViolation` on the
 *    rebound live element (`name`, `description`, `value`, `regionHint`) before execution.
 * 3. Produces a structured `AtomicRefReboundReceipt` (`{ from, to, role, oldLabel, newLabel, distance }`).
 */
export function selectStrictReboundElement(params: {
  original: Pick<AtomicUiElement, 'ref' | 'role' | 'tag' | 'name' | 'bbox'>
  candidates: readonly RebindDomCandidate[]
  action: AtomicUiAction
  forbiddenTextPatterns?: readonly string[]
  consequenceLexicon?: ConsequenceLexicon
  consequencePolicy?: ConsequenceCommitPolicy
  maxDistancePx?: number
}): StrictRebindSelectionResult {
  const origRole = params.original.role.trim().toLowerCase()
  const origLabel = normalizeSingletonLabel(params.original.name)
  if (!origRole || !origLabel)
    return { status: 'missing' }

  const maxDist = params.maxDistancePx ?? 140
  const origCx = params.original.bbox.x + params.original.bbox.width / 2
  const origCy = params.original.bbox.y + params.original.bbox.height / 2

  let bestCandidate: RebindDomCandidate | undefined
  let bestDist = maxDist
  let sawDisabledExactMatch = false

  for (const cand of params.candidates) {
    if (cand.bbox.width <= 0 || cand.bbox.height <= 0)
      continue
    if (cand.role.trim().toLowerCase() !== origRole)
      continue
    if (normalizeSingletonLabel(cand.name) !== origLabel)
      continue
    const candCx = cand.bbox.x + cand.bbox.width / 2
    const candCy = cand.bbox.y + cand.bbox.height / 2
    const dist = Math.hypot(candCx - origCx, candCy - origCy)
    if (dist > maxDist)
      continue
    if (cand.disabled) {
      sawDisabledExactMatch = true
      continue
    }
    if (!bestCandidate || dist < bestDist) {
      bestCandidate = cand
      bestDist = dist
    }
  }

  if (!bestCandidate)
    return sawDisabledExactMatch ? { status: 'async_disabled' } : { status: 'missing' }

  const toRef = bestCandidate.ref?.trim() || `rebound:${params.original.ref}`
  const reboundElement: AtomicUiElement = {
    ref: toRef,
    role: bestCandidate.role.trim().toLowerCase(),
    tag: (bestCandidate.tag ?? params.original.tag ?? bestCandidate.role).trim().toLowerCase(),
    name: bestCandidate.name,
    description: bestCandidate.description,
    value: bestCandidate.value,
    regionHint: bestCandidate.regionHint,
    inDialog: bestCandidate.inDialog,
    inNavigation: bestCandidate.inNavigation,
    disabled: false,
    bbox: { ...bestCandidate.bbox },
  }

  const reboundAction: AtomicUiAction = ('ref' in params.action && params.action.ref === params.original.ref)
    ? { ...params.action, ref: toRef } as AtomicUiAction
    : (params.action.op === 'drag'
        ? {
            ...params.action,
            ...(params.action.fromRef === params.original.ref ? { fromRef: toRef } : {}),
            ...(params.action.toRef === params.original.ref ? { toRef } : {}),
          }
        : params.action)

  const forbiddenPattern = actionMatchesForbiddenPattern(
    reboundAction,
    [reboundElement],
    params.forbiddenTextPatterns ?? [],
  )
  if (forbiddenPattern) {
    return {
      status: 'blocked_forbidden',
      pattern: forbiddenPattern,
      candidateIndex: bestCandidate.index,
    }
  }

  const consequenceViolation = checkActionConsequenceViolation(
    reboundAction,
    [reboundElement],
    params.consequenceLexicon ?? DEFAULT_COMMON_UI_LEXICON,
    params.consequencePolicy,
  )
  if (consequenceViolation) {
    return {
      status: 'blocked_consequence',
      violation: consequenceViolation,
      candidateIndex: bestCandidate.index,
    }
  }

  return {
    status: 'rebound',
    candidateIndex: bestCandidate.index,
    element: reboundElement,
    receipt: {
      from: params.original.ref,
      to: toRef,
      role: reboundElement.role,
      oldLabel: params.original.name,
      newLabel: bestCandidate.name,
      distance: Number(bestDist.toFixed(1)),
    },
  }
}
