import type { AtomicSurfaceObservation, AtomicUiElement } from '../contracts/surface'
import type { GenericMemoryLedgerState } from '../memory/memory-ledger-tool'

export type GenericModalPanelKind = 'forced_submission_modal' | 'none'

export interface DetectedModalPanelState {
  readonly panelKind: GenericModalPanelKind
  readonly primarySubmitControls: readonly string[]
  readonly primarySubmitRefs: readonly string[]
  readonly selectableSlotCount: number
  readonly hasDismissControl: boolean
  readonly advisoryLine?: string
}

const DISMISS_VISUAL_ICON_RE = /close\/dismiss|\bclose\b|\bdismiss\b/i
const DISMISS_CONTROL_NAME_RE = /(?:^|\b)(?:close|cancel|back|exit|dismiss|leave|return|abort|esc|escape)(?:\b|$)|[×✕✖✗]|关闭|返回|取消|退出|离开/iu
const DESTRUCTIVE_OR_DISMISS_EXCLUDE_RE = /\b(?:close|cancel|back|exit|dismiss|delete|remove|reset|surrender|quit|forfeit|discard|abandon|buy|purchase)\b|[×✕✖✗]|关闭|返回|取消|退出|删除|重置|投降|放弃|丢弃|购买/iu
const PRIMARY_SUBMIT_CONTROL_RE = /^(?:submit|confirm|present|select|apply|equip|commit|ok|done|choose|accept|send)(?:\s+[\w-]{1,14})?$|^(?:出示|提交|确认|确定|选择|决定|装备|应用)[\s()（）[\]【】]*$/iu
const VISUAL_GRID_SLOT_RE = /\bgrid\s*item\s*slot\b|\bslot\s*#?\d+\b/i
const SYSTEM_CORNER_ICON_RE = /\b(?:top|bottom)-(?:left|right)\s+icon\s+control\b/i
const PAGINATION_LABEL_RE = /^\d+\s*\/\s*\d+$/

const SELECTABLE_OPTION_ROLES = new Set([
  'option',
  'radio',
  'checkbox',
  'menuitem',
  'listitem',
  'tab',
])

const EXIT_OR_CLOSE_PANEL_CONSTRAINT_RE = /(?:close|exit|leave|dismiss|back\s+out\s+of)\s+(?:the\s+|this\s+|current\s+)?(?:modal|panel|menu|dialog|popup|overlay|screen|inventory|drawer|sub-?layer)|click\s+(?:the\s+)?(?:top-?right\s+|corner\s+)?(?:close|exit|dismiss|x)\b|(?:点击|点|按).{0,12}(?:关闭按钮|关闭图标|右上角关闭|退出按钮|返回按钮)|(?:关闭|退出|离开)(?:该|当前|此)?(?:界面|面板|弹窗|菜单|窗口|栏)|关闭按钮.{0,8}(?:退出|返回)/iu

function isDismissControlElement(el: AtomicUiElement): boolean {
  if (el.disabled)
    return false
  const name = el.name.trim()
  const desc = (el.description ?? '').trim()
  if (el.source === 'detector' && (DISMISS_VISUAL_ICON_RE.test(name) || DISMISS_VISUAL_ICON_RE.test(desc)))
    return true
  if (name.length > 0 && name.length <= 24 && DISMISS_CONTROL_NAME_RE.test(name))
    return true
  if (desc.length > 0 && desc.length <= 28 && DISMISS_VISUAL_ICON_RE.test(desc))
    return true
  return false
}

function isPrimarySubmitControlElement(el: AtomicUiElement): boolean {
  if (el.disabled || el.inNavigation)
    return false
  if (el.role === 'link' || el.tag === 'a')
    return false
  const name = el.name.trim()
  if (name.length === 0 || name.length > 24)
    return false
  if (DESTRUCTIVE_OR_DISMISS_EXCLUDE_RE.test(name))
    return false
  return PRIMARY_SUBMIT_CONTROL_RE.test(name)
}

function isSelectableOptionOrSlotElement(
  el: AtomicUiElement,
  submitRefSet: ReadonlySet<string>,
  hasActiveDialog: boolean,
): boolean {
  if (el.disabled || el.inNavigation || submitRefSet.has(el.ref))
    return false
  if (el.role === 'link' || el.tag === 'a')
    return false
  const name = el.name.trim()
  const desc = (el.description ?? '').trim()
  if (SYSTEM_CORNER_ICON_RE.test(name))
    return false
  if (PAGINATION_LABEL_RE.test(name))
    return false
  if (VISUAL_GRID_SLOT_RE.test(name) || VISUAL_GRID_SLOT_RE.test(desc))
    return true
  if (SELECTABLE_OPTION_ROLES.has(el.role.toLowerCase()))
    return true
  if (hasActiveDialog && el.inDialog && (el.role === 'button' || el.tag === 'button') && name.length > 0 && name.length <= 48)
    return true
  return false
}

export function formatForcedSubmissionModalAdvisory(primarySubmitControls: readonly string[]): string {
  const submitList = primarySubmitControls.slice(0, 3).map(s => `"${s}"`).join(', ')
  return `[Modal State: forced_submission_modal]: Mandatory selection/submission panel with NO close/exit control (primary submit: ${submitList || 'submit'}). Do NOT click empty corners or attempt to close/exit this panel; select the target slot/option first and click the primary submit control to proceed.`
}

/**
 * Pure, cross-genre `forced_submission_modal` detector (`M14-1C`, `I2 = 0`):
 * Detects a mandatory selection/submission panel whenever:
 * 1. At least 1 enabled primary submit/confirm/present control exists;
 * 2. Selectable slots/options co-exist (`>= 2` visual grid item slots, explicit option/tab/radio roles,
 *    or selectable controls inside an active modal dialog);
 * 3. ZERO enabled close/cancel/back/exit/dismiss controls (text or visual close icon) exist.
 */
export function detectGenericModalPanelState(
  observation: AtomicSurfaceObservation,
): DetectedModalPanelState {
  const enabled = (observation.elements ?? []).filter(el => !el.disabled)
  if (enabled.length === 0) {
    return {
      panelKind: 'none',
      primarySubmitControls: [],
      primarySubmitRefs: [],
      selectableSlotCount: 0,
      hasDismissControl: false,
    }
  }

  const hasDismissControl = enabled.some(isDismissControlElement)
  const submitElements = enabled.filter(isPrimarySubmitControlElement)
  const submitRefSet = new Set(submitElements.map(el => el.ref))
  const primarySubmitControls = [...new Set(submitElements.map(el => el.name.trim()).filter(Boolean))]
  const primarySubmitRefs = submitElements.map(el => el.ref)

  const selectableSlots = enabled.filter(el =>
    isSelectableOptionOrSlotElement(el, submitRefSet, Boolean(observation.hasActiveDialog)),
  )

  const isForcedSubmission = !hasDismissControl
    && submitElements.length >= 1
    && selectableSlots.length >= 2

  return {
    panelKind: isForcedSubmission ? 'forced_submission_modal' : 'none',
    primarySubmitControls,
    primarySubmitRefs,
    selectableSlotCount: selectableSlots.length,
    hasDismissControl,
    ...(isForcedSubmission ? { advisoryLine: formatForcedSubmissionModalAdvisory(primarySubmitControls) } : {}),
  }
}

/**
 * Identifies generic modal-closing / panel-exiting prescriptive constraints (e.g.
 * "click top-right close button to exit panel") so they can be invalidated on a
 * `forced_submission_modal` without touching non-conflicting factual or safety rules.
 */
export function isExitOrClosePanelConstraintText(text: string): boolean {
  const clean = text.trim()
  if (!clean)
    return false
  return EXIT_OR_CLOSE_PANEL_CONSTRAINT_RE.test(clean)
}

/**
 * Retracts stale `mrs_constraint_*` rules (and any conflicting exit/close panel beliefs)
 * from the active ledger when entering a `forced_submission_modal`, strictly preserving
 * all non-conflicting rules and factual clues.
 */
export function retractConflictingExitConstraintsForForcedModal(
  ledger: GenericMemoryLedgerState,
): {
  ledger: GenericMemoryLedgerState
  invalidatedRuleIds: string[]
  invalidatedFactKeys: string[]
} {
  const invalidatedRuleIds: string[] = []
  const invalidatedFactKeys: string[] = []

  const nextRules = { ...ledger.rules }
  for (const [ruleId, rule] of Object.entries(ledger.rules)) {
    const isMrsRule = ruleId.startsWith('mrs_constraint_')
      || rule.sourceRef.startsWith('meta-reflection:')
    if (!isMrsRule)
      continue
    if (isExitOrClosePanelConstraintText(`${rule.title} ${rule.summary}`)) {
      delete nextRules[ruleId]
      invalidatedRuleIds.push(ruleId)
    }
  }

  const nextFacts = { ...ledger.facts }
  for (const [key, fact] of Object.entries(ledger.facts)) {
    const isConstraintLike = key.startsWith('mrs_constraint_')
      || fact.scope === 'strategy'
      || fact.scope === 'tactic'
      || fact.scope === 'rule'
      || fact.scope === 'ui'
    if (!isConstraintLike)
      continue
    if (isExitOrClosePanelConstraintText(fact.fact)) {
      delete nextFacts[key]
      invalidatedFactKeys.push(key)
    }
  }

  if (invalidatedRuleIds.length === 0 && invalidatedFactKeys.length === 0) {
    return {
      ledger,
      invalidatedRuleIds,
      invalidatedFactKeys,
    }
  }

  return {
    ledger: {
      ...ledger,
      revision: ledger.revision + 1,
      rules: nextRules,
      facts: nextFacts,
    },
    invalidatedRuleIds,
    invalidatedFactKeys,
  }
}
