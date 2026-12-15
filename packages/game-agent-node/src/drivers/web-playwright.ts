import type { Buffer } from 'node:buffer'

import type {
  AtomicActionExecutionResult,
  AtomicRefReboundReceipt,
  AtomicSurfaceDriver,
  AtomicSurfaceObservation,
  AtomicUiAction,
  AtomicUiElement,
  AtomicVisibleTextBlock,
  AtomicVisibleTextLine,
  ConsequenceCommitPolicy,
  ConsequenceLexicon,
  GameValidationProfile,
  RebindDomCandidate,
} from '@proj-airi/game-agent-core'

import process from 'node:process'

import { existsSync } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  actionMatchesForbiddenPattern,
  checkActionConsequenceViolation,
  computeAtomicUiDiff,
  computeGenericTextDigest,
  findForbiddenPatternMatch,
  resolvePointerViewportPoint,
  selectStrictReboundElement,
} from '@proj-airi/game-agent-core'

import { loadWorkspaceSharp } from './image-utils'

export interface WebLocator {
  first: () => WebLocator
  count: () => Promise<number>
  isVisible: () => Promise<boolean>
  isEnabled: () => Promise<boolean>
  scrollIntoViewIfNeeded: (options?: { timeout?: number }) => Promise<void>
  click: (options?: { timeout?: number }) => Promise<void>
  dblclick: (options?: { timeout?: number }) => Promise<void>
  hover: (options?: { timeout?: number }) => Promise<void>
  fill: (value: string) => Promise<void>
  selectOption: (value: string | { label: string }) => Promise<string[]>
  textContent: () => Promise<string | null>
  getAttribute: (name: string) => Promise<string | null>
  evaluate: <TArg, TResult>(fn: (el: unknown, arg: TArg) => TResult, arg?: TArg) => Promise<TResult>
}

export interface WebPage {
  addInitScript: (script: string) => Promise<void>
  exposeBinding?: (name: string, callback: (source: unknown, ...args: unknown[]) => unknown) => Promise<void>
  on?: (event: string, listener: (...args: unknown[]) => void) => void
  goto: (url: string, options?: { waitUntil?: string, timeout?: number }) => Promise<unknown>
  waitForTimeout: (timeout: number) => Promise<void>
  evaluate: <TArg, TResult>(fn: (arg: TArg) => TResult, arg?: TArg) => Promise<TResult>
  locator: (selector: string) => WebLocator
  getByRole?: (role: string, options?: { name?: string, exact?: boolean }) => WebLocator
  keyboard: {
    press: (key: string) => Promise<void>
    type?: (text: string) => Promise<void>
  }
  mouse: {
    move: (x: number, y: number, options?: { steps?: number }) => Promise<void>
    click: (x: number, y: number) => Promise<void>
    dblclick: (x: number, y: number) => Promise<void>
    down: () => Promise<void>
    up: () => Promise<void>
    wheel: (deltaX: number, deltaY: number) => Promise<void>
  }
  screenshot: (options: { path?: string }) => Promise<Buffer>
}

export interface WebBrowserContext {
  newPage: () => Promise<WebPage>
  close: () => Promise<void>
}

export interface WebBrowser {
  newContext: (options?: { viewport?: { width: number, height: number } }) => Promise<WebBrowserContext>
  close: () => Promise<void>
}

function findWorkspaceRoot(): string {
  let curr = resolve(dirname(fileURLToPath(import.meta.url)))
  for (let depth = 0; depth < 8; depth += 1) {
    if (existsSync(resolve(curr, 'pnpm-workspace.yaml')))
      return curr
    const parent = dirname(curr)
    if (parent === curr)
      break
    curr = parent
  }
  return process.cwd()
}

export function loadPlaywrightChromium(): { launch: (options: { headless: boolean }) => Promise<WebBrowser> } {
  const repoRoot = findWorkspaceRoot()
  const pnpmPkgFromRoot = resolve(repoRoot, 'node_modules/.pnpm/node_modules/playwright/package.json')
  const pnpmPkgFromCwd = resolve(process.cwd(), 'node_modules/.pnpm/node_modules/playwright/package.json')
  const pkgPath = existsSync(pnpmPkgFromRoot) ? pnpmPkgFromRoot : pnpmPkgFromCwd
  const req = existsSync(pkgPath)
    ? createRequire(pkgPath)
    : createRequire(import.meta.url)
  const mod = req('playwright') as {
    chromium: { launch: (options: { headless: boolean }) => Promise<WebBrowser> }
  }
  return mod.chromium
}

const UNIFIED_DIALOG_SELECTOR = 'dialog, [role="dialog"], [role="alertdialog"], [aria-modal="true"], .modal[aria-hidden="false"]'

export interface ModalAwareDomScrollArg {
  ref?: string
  dx: number
  dy: number
  dialogSelector: string
}

export interface ModalAwareDomScrollResult {
  status: 'scrolled' | 'boundary' | 'blocked_outside_dialog' | 'wheel_fallback'
  handledInDom: boolean
  moved: boolean
  reason?: string
  selectedScrollTag?: string
  selectedScrollId?: string
  wheelFallbackPoint?: { x: number, y: number }
}

/**
 * Self-contained browser-side modal & scrollable-container resolver (`R2-08` + `R2-09`).
 * Serialized into `page.evaluate(executeModalAwareDomScrollInBrowser, arg)` in production AND
 * directly callable against a DOM tree in offline unit tests (zero browser launch required).
 */
export function executeModalAwareDomScrollInBrowser(arg: ModalAwareDomScrollArg): ModalAwareDomScrollResult {
  const isVisibleNode = (el: Element): boolean => {
    const closedDetails = el.closest('details:not([open])')
    if (closedDetails) {
      const directSummary = Array.from(closedDetails.children).find(c => c.tagName.toLowerCase() === 'summary')
      if (!directSummary || !directSummary.contains(el))
        return false
    }
    const html = el as HTMLElement
    const st = window.getComputedStyle(html)
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0')
      return false
    const r = html.getBoundingClientRect()
    return r.width > 0 && r.height > 0
  }

  const allDialogs = Array.from(document.querySelectorAll(arg.dialogSelector)).filter(
    (d): d is HTMLElement => d instanceof HTMLElement && !d.closest('[data-airi-collector-overlay]') && isVisibleNode(d),
  )

  // `R2-08`: Resolve topmost active modal by leaf-nesting, activeElement focus, hit-test, and numeric z-index
  let activeDialog: HTMLElement | undefined
  if (allDialogs.length > 0) {
    const leafDialogs = allDialogs.filter(d => !allDialogs.some(other => other !== d && d.contains(other)))
    const pool = leafDialogs.length > 0 ? leafDialogs : allDialogs
    const activeEl = document.activeElement
    const parseZ = (el: HTMLElement): number => {
      let cur: HTMLElement | null = el
      let best = 0
      while (cur && cur !== document.body && cur !== document.documentElement) {
        const z = Number.parseInt(window.getComputedStyle(cur).zIndex || '', 10)
        if (Number.isFinite(z) && z > best)
          best = z
        cur = cur.parentElement
      }
      return best
    }
    const rankedDialogs = pool.map((dlg, domOrder) => {
      const rect = dlg.getBoundingClientRect()
      const cx = Math.round(rect.left + rect.width / 2)
      const cy = Math.round(rect.top + rect.height / 2)
      const hitEl = typeof document.elementFromPoint === 'function' ? document.elementFromPoint(cx, cy) : null
      const hitOwned = hitEl ? (dlg === hitEl || dlg.contains(hitEl)) : false
      const focusOwned = activeEl && activeEl !== document.body ? dlg.contains(activeEl) : false
      return {
        dlg,
        domOrder,
        hitOwned: hitOwned ? 1 : 0,
        focusOwned: focusOwned ? 1 : 0,
        zIndex: parseZ(dlg),
      }
    })
    rankedDialogs.sort((a, b) =>
      (b.hitOwned - a.hitOwned)
      || (b.focusOwned - a.focusOwned)
      || (b.zIndex - a.zIndex)
      || (b.domOrder - a.domOrder),
    )
    activeDialog = rankedDialogs[0]?.dlg
  }

  const wantVertical = Math.abs(arg.dy) >= Math.abs(arg.dx)
  const inspectScrollMetrics = (el: HTMLElement) => {
    const st = window.getComputedStyle(el)
    if (st.display === 'none' || st.visibility === 'hidden') {
      return { scrollableOnAxis: false, canMoveNow: false, room: 0, scrollSpan: 0 }
    }
    const isRootScroller = el === document.scrollingElement || el === document.documentElement || el === document.body
    if (wantVertical) {
      const hasOverflowY = isRootScroller || /auto|scroll|overlay/i.test(st.overflowY)
      const spanY = el.scrollHeight - el.clientHeight
      const scrollableOnAxis = arg.dy !== 0 && hasOverflowY && spanY > 4
      const roomY = arg.dy > 0
        ? (el.scrollHeight - el.clientHeight - el.scrollTop)
        : (arg.dy < 0 ? el.scrollTop : 0)
      return {
        scrollableOnAxis,
        canMoveNow: scrollableOnAxis && roomY > 1,
        room: Math.max(0, roomY),
        scrollSpan: Math.max(0, spanY),
      }
    }
    const hasOverflowX = isRootScroller || /auto|scroll|overlay/i.test(st.overflowX)
    const spanX = el.scrollWidth - el.clientWidth
    const scrollableOnAxis = arg.dx !== 0 && hasOverflowX && spanX > 4
    const roomX = arg.dx > 0
      ? (el.scrollWidth - el.clientWidth - el.scrollLeft)
      : (arg.dx < 0 ? el.scrollLeft : 0)
    return {
      scrollableOnAxis,
      canMoveNow: scrollableOnAxis && roomX > 1,
      room: Math.max(0, roomX),
      scrollSpan: Math.max(0, spanX),
    }
  }

  const interactiveDescSelector = 'button, a[href], input, select, textarea, summary, [role="button"], [role="option"], [role="menuitem"], [role="tab"], [data-airi-ref]'

  const collectRankedScrollablesInRoot = (root: Element) => {
    const candidates: Array<{
      el: HTMLElement
      canMoveNow: boolean
      isSubstantialList: number
      interactiveCount: number
      area: number
      scrollSpan: number
      depth: number
    }> = []
    const walk = (node: Element, depth: number) => {
      if (node instanceof HTMLElement && !node.closest('[data-airi-collector-overlay]')) {
        const rect = node.getBoundingClientRect()
        if (rect.width > 0 && rect.height > 0) {
          const metrics = inspectScrollMetrics(node)
          if (metrics.scrollableOnAxis) {
            const interactiveCount = node.querySelectorAll(interactiveDescSelector).length
            const area = rect.width * rect.height
            // `R2-09`: Substantial list containers (`>= 3` interactive controls or `>= 30,000 px^2` & height `>= 80px`)
            // outrank tiny 40px nested card description micro-scrollboxes!
            const isMicroBox = rect.height < 80 || area < 16_000
            const isSubstantialList = (!isMicroBox && (interactiveCount >= 3 || area >= 30_000)) ? 1 : 0
            candidates.push({
              el: node,
              canMoveNow: metrics.canMoveNow,
              isSubstantialList,
              interactiveCount,
              area,
              scrollSpan: metrics.scrollSpan,
              depth,
            })
          }
        }
      }
      for (const child of Array.from(node.children))
        walk(child, depth + 1)
    }
    walk(root, 0)
    candidates.sort((a, b) =>
      (Number(b.canMoveNow) - Number(a.canMoveNow))
      || (b.isSubstantialList - a.isSubstantialList)
      || (b.interactiveCount - a.interactiveCount)
      || (b.area - a.area)
      || (b.scrollSpan - a.scrollSpan)
      || (a.depth - b.depth),
    )
    return candidates
  }

  const applyScrollStep = (el: HTMLElement): boolean => {
    const beforeTop = el.scrollTop
    const beforeLeft = el.scrollLeft
    if (typeof el.scrollBy === 'function')
      el.scrollBy(arg.dx, arg.dy)
    if (el.scrollTop === beforeTop && el.scrollLeft === beforeLeft) {
      const maxTop = Math.max(0, el.scrollHeight - el.clientHeight)
      const maxLeft = Math.max(0, el.scrollWidth - el.clientWidth)
      el.scrollTop = Math.max(0, Math.min(maxTop, beforeTop + arg.dy))
      el.scrollLeft = Math.max(0, Math.min(maxLeft, beforeLeft + arg.dx))
    }
    return el.scrollTop !== beforeTop || el.scrollLeft !== beforeLeft
  }

  let refEl: HTMLElement | undefined
  if (arg.ref) {
    const escaped = arg.ref.replace(/["\\]/g, '\\$&')
    const found = document.querySelector(`[data-airi-ref="${escaped}"]`)
    if (found instanceof HTMLElement)
      refEl = found
  }

  // `R2-08`: Never allow a background `ref` outside the currently active modal dialog to scroll the background!
  if (activeDialog && refEl && !activeDialog.contains(refEl)) {
    return {
      status: 'blocked_outside_dialog',
      handledInDom: true,
      moved: false,
      reason: 'ref_outside_active_dialog',
    }
  }

  let sawAnyAxisScrollable = false

  // 1. If an explicit `ref` was given, walk `refEl` -> ancestors (bounded by `activeDialog` when open),
  // bubbling past inner containers that have already hit their directional scroll boundary (`R2-09`)!
  if (refEl) {
    const boundaryRoot = activeDialog ?? refEl.closest(arg.dialogSelector) ?? undefined
    let cursor: HTMLElement | null = refEl
    while (cursor) {
      const metrics = inspectScrollMetrics(cursor)
      if (metrics.scrollableOnAxis) {
        sawAnyAxisScrollable = true
        if (metrics.canMoveNow && applyScrollStep(cursor)) {
          const rect = cursor.getBoundingClientRect()
          return {
            status: 'scrolled',
            handledInDom: true,
            moved: true,
            selectedScrollTag: cursor.tagName.toLowerCase(),
            selectedScrollId: cursor.id || undefined,
            wheelFallbackPoint: {
              x: Math.round(rect.left + rect.width / 2),
              y: Math.round(rect.top + rect.height / 2),
            },
          }
        }
      }
      if (boundaryRoot && cursor === boundaryRoot)
        break
      cursor = cursor.parentElement
    }

    // If `refEl` wasn't inside a scrollable ancestor yet, check descendants inside `boundaryRoot ?? refEl`
    const searchScope = boundaryRoot ?? refEl
    const scopedCandidates = collectRankedScrollablesInRoot(searchScope)
    if (scopedCandidates.length > 0)
      sawAnyAxisScrollable = true
    for (const cand of scopedCandidates) {
      if (cand.canMoveNow && applyScrollStep(cand.el)) {
        const rect = cand.el.getBoundingClientRect()
        return {
          status: 'scrolled',
          handledInDom: true,
          moved: true,
          selectedScrollTag: cand.el.tagName.toLowerCase(),
          selectedScrollId: cand.el.id || undefined,
          wheelFallbackPoint: {
            x: Math.round(rect.left + rect.width / 2),
            y: Math.round(rect.top + rect.height / 2),
          },
        }
      }
    }
  }

  // 2. Active modal dialog without explicit `ref` (or when `ref` lookup missed):
  if (activeDialog) {
    const dialogCandidates = collectRankedScrollablesInRoot(activeDialog)
    if (dialogCandidates.length > 0)
      sawAnyAxisScrollable = true
    for (const cand of dialogCandidates) {
      if (cand.canMoveNow && applyScrollStep(cand.el)) {
        const rect = cand.el.getBoundingClientRect()
        return {
          status: 'scrolled',
          handledInDom: true,
          moved: true,
          selectedScrollTag: cand.el.tagName.toLowerCase(),
          selectedScrollId: cand.el.id || undefined,
          wheelFallbackPoint: {
            x: Math.round(rect.left + rect.width / 2),
            y: Math.round(rect.top + rect.height / 2),
          },
        }
      }
    }

    // If scrollable DOM containers exist in the modal and ALL are at directional boundary,
    // return structured `boundary` WITHOUT firing wheel events that could leak to background!
    if (sawAnyAxisScrollable) {
      return {
        status: 'boundary',
        handledInDom: true,
        moved: false,
        reason: 'scroll_boundary_reached',
      }
    }

    // `R2-08`: Do NOT emit potentially background-bleeding native `mouse.wheel` merely because a static
    // or hidden `<canvas>` / `[role="grid"]` exists in the dialog! Only allow wheel fallback when an
    // explicitly opted-in `[data-airi-wheel-consumer="true"]` element inside `activeDialog` is visibly
    // hit at the dialog center via `document.elementFromPoint`.
    const rect = activeDialog.getBoundingClientRect()
    const centerX = Math.round(rect.left + rect.width / 2)
    const centerY = Math.round(rect.top + rect.height / 2)
    const hitAtCenter = (typeof document.elementFromPoint === 'function' && rect.width > 0 && rect.height > 0)
      ? document.elementFromPoint(centerX, centerY)
      : null
    const declaredWheelConsumer = hitAtCenter && activeDialog.contains(hitAtCenter) && typeof hitAtCenter.closest === 'function'
      ? hitAtCenter.closest('[data-airi-wheel-consumer="true"]')
      : null
    if (
      !declaredWheelConsumer
      || !activeDialog.contains(declaredWheelConsumer)
      || !(declaredWheelConsumer instanceof HTMLElement)
      || !isVisibleNode(declaredWheelConsumer)
    ) {
      return {
        status: 'boundary',
        handledInDom: true,
        moved: false,
        reason: 'modal_has_no_scrollable_container',
      }
    }

    return {
      status: 'wheel_fallback',
      handledInDom: false,
      moved: false,
      wheelFallbackPoint: {
        x: centerX,
        y: centerY,
      },
    }
  }

  // 3. No active modal: try document/root scrollable containers before falling back to mouse wheel
  if (!refEl && document.documentElement) {
    const pageCandidates = collectRankedScrollablesInRoot(document.documentElement)
    if (pageCandidates.length > 0)
      sawAnyAxisScrollable = true
    for (const cand of pageCandidates) {
      if (cand.canMoveNow && applyScrollStep(cand.el)) {
        const rect = cand.el.getBoundingClientRect()
        return {
          status: 'scrolled',
          handledInDom: true,
          moved: true,
          selectedScrollTag: cand.el.tagName.toLowerCase(),
          selectedScrollId: cand.el.id || undefined,
          wheelFallbackPoint: {
            x: Math.round(rect.left + rect.width / 2),
            y: Math.round(rect.top + rect.height / 2),
          },
        }
      }
    }
    if (sawAnyAxisScrollable) {
      return {
        status: 'boundary',
        handledInDom: true,
        moved: false,
        reason: 'scroll_boundary_reached',
      }
    }
  }

  if (sawAnyAxisScrollable) {
    return {
      status: 'boundary',
      handledInDom: true,
      moved: false,
      reason: 'scroll_boundary_reached',
    }
  }

  return {
    status: 'wheel_fallback',
    handledInDom: false,
    moved: false,
  }
}

function escapeCssAttrValue(value: string): string {
  return value.replaceAll('\\', '\\\\').replaceAll('"', '\\"')
}

function normalizeKeyboardKey(rawKey: string): string {
  const k = rawKey.trim()
  switch (k.toLowerCase()) {
    case 'left':
    case 'arrowleft':
      return 'ArrowLeft'
    case 'right':
    case 'arrowright':
      return 'ArrowRight'
    case 'up':
    case 'arrowup':
      return 'ArrowUp'
    case 'down':
    case 'arrowdown':
      return 'ArrowDown'
    case 'enter':
    case 'return':
      return 'Enter'
    case 'esc':
    case 'escape':
      return 'Escape'
    case 'space':
    case ' ':
      return 'Space'
    default:
      return k
  }
}

const RESOLVED_VIEWPORT_COORDS_SYMBOL = Symbol.for('airi.resolvedViewportCoords')

interface ResolvedViewportCoordsFlags {
  point?: boolean
  from?: boolean
  to?: boolean
}

export interface ResolveWebPointerPointParams {
  x: number
  y: number
  viewport: { width: number, height: number }
  pureCanvas: boolean
  coordSpace?: 'viewport' | 'norm1000'
}

/**
 * Resolves a browser pointer coordinate into viewport pixels aligned with the `norm1000`
 * contract used on visual surfaces:
 * - On pure-canvas surfaces (`hasCanvas === true` with zero non-canvas DOM controls),
 *   raw `[0..1000]` visual coordinates (not already resolved from an OCR/detector `ref` or
 *   prior viewport conversion) are bijectively denormalized onto `viewport`.
 * - On mixed/DOM pages, raw viewport coordinates remain untouched (preserving exact pixel
 *   clicks & safety hit-testing), while out-of-viewport `[0..1000]` coordinates are still
 *   rescued via `resolvePointerViewportPoint`.
 */
export function resolveWebPointerPoint(
  params: ResolveWebPointerPointParams,
): { x: number, y: number, rescaled: boolean } {
  const { x, y, viewport, pureCanvas, coordSpace } = params
  if (!Number.isFinite(x) || !Number.isFinite(y) || viewport.width <= 2 || viewport.height <= 2)
    return { x: Math.round(x), y: Math.round(y), rescaled: false }

  if (coordSpace === 'viewport') {
    return {
      x: Math.min(viewport.width - 1, Math.max(0, Math.round(x))),
      y: Math.min(viewport.height - 1, Math.max(0, Math.round(y))),
      rescaled: false,
    }
  }

  const inNorm1000Range = x >= 0 && x <= 1000 && y >= 0 && y <= 1000
  const forceNorm1000 = (coordSpace === 'norm1000' || pureCanvas) && inNorm1000Range
  return resolvePointerViewportPoint({
    x,
    y,
    viewport,
    forceBothNorm1000: forceNorm1000,
  })
}

export function isPureCanvasDomObservation(obs: Pick<AtomicSurfaceObservation, 'hasCanvas' | 'elements'>): boolean {
  return Boolean(
    obs.hasCanvas
    && obs.elements.every(el => el.tag.toLowerCase() === 'canvas' || el.source === 'ocr' || el.source === 'detector'),
  )
}

function normalizeVolatileClockText(input: string): string {
  return input
    .replace(/\b\d+\s*:\s*\d+\b/g, '')
    .replace(/\d+\s*秒/g, '')
    .replace(/\b\d+\s*s\b/gi, '')
    .replace(/\s+/g, ' ')
    .trim()
}

export async function createPlaywrightAtomicSurfaceDriver(params: {
  page: WebPage
  profile: GameValidationProfile
  screenshotDir?: string
  consequenceLexicon?: ConsequenceLexicon
  consequencePolicy?: ConsequenceCommitPolicy
  ocrUrl?: string
}): Promise<AtomicSurfaceDriver> {
  const { page, profile, screenshotDir, consequenceLexicon, consequencePolicy, ocrUrl } = params
  const viewport = profile.viewport ?? { width: 1600, height: 1000 }
  let obsSeq = 0
  let shotSeq = 0
  let previousObservation: AtomicSurfaceObservation | undefined
  let consecutivePureCanvasNoEffectClicks = 0

  const captureScreenshot = async (
    label: string,
    options?: { region?: [number, number, number, number] },
  ): Promise<{ path?: string, base64?: string, region?: [number, number, number, number] }> => {
    const cleanLabel = label.replace(/[^\w-]+/g, '-').replace(/^-|-$/g, '') || 'frame'
    let buf = await page.screenshot({ path: undefined })
    const region = options?.region
    if (region) {
      const sharp = loadWorkspaceSharp()
      const meta = await sharp(buf).metadata()
      const imgW = meta.width ?? viewport.width
      const imgH = meta.height ?? viewport.height
      const [x1, y1, x2, y2] = region
      const left = Math.max(0, Math.min(imgW - 2, Math.floor(x1 * imgW)))
      const top = Math.max(0, Math.min(imgH - 2, Math.floor(y1 * imgH)))
      const width = Math.max(2, Math.min(imgW - left, Math.ceil((x2 - x1) * imgW)))
      const height = Math.max(2, Math.min(imgH - top, Math.ceil((y2 - y1) * imgH)))
      buf = await sharp(buf).extract({ left, top, width, height }).png().toBuffer()
    }
    const base64 = buf.toString('base64')
    if (!screenshotDir)
      return { base64, ...(region ? { region } : {}) }
    await mkdir(screenshotDir, { recursive: true })
    const file = resolve(screenshotDir, `${String(++shotSeq).padStart(3, '0')}-${cleanLabel}.png`)
    await writeFile(file, buf)
    return { path: file, base64, ...(region ? { region } : {}) }
  }

  const readVisibleText: AtomicSurfaceDriver['readVisibleText'] = ocrUrl
    ? async (options) => {
      try {
        const sharp = loadWorkspaceSharp()
        const fullBuf = await page.screenshot({ path: undefined })
        const meta = await sharp(fullBuf).metadata()
        const fullW = meta.width ?? viewport.width
        const fullH = meta.height ?? viewport.height
        let cropLeft = 0
        let cropTop = 0
        let targetBuf = fullBuf
        if (options?.region) {
          const [x1, y1, x2, y2] = options.region
          cropLeft = Math.max(0, Math.min(fullW - 2, Math.floor(x1 * fullW)))
          cropTop = Math.max(0, Math.min(fullH - 2, Math.floor(y1 * fullH)))
          const width = Math.max(2, Math.min(fullW - cropLeft, Math.ceil((x2 - x1) * fullW)))
          const height = Math.max(2, Math.min(fullH - cropTop, Math.ceil((y2 - y1) * fullH)))
          targetBuf = await sharp(fullBuf).extract({ left: cropLeft, top: cropTop, width, height }).png().toBuffer()
        }
        const endpoint = `${ocrUrl.replace(/\/+$/, '')}/ocr`
        const resp = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            imageDataUrl: `data:image/png;base64,${targetBuf.toString('base64')}`,
          }),
          signal: AbortSignal.timeout(12000),
        })
        if (!resp.ok)
          return { lines: [], rawText: '' }
        const data = await resp.json() as {
          lines?: Array<{
            text?: string
            score?: number
            confidence?: number
            box?: Array<{ x: number, y: number }> | [number, number, number, number]
          }>
          text?: string
        }
        const lines: AtomicVisibleTextLine[] = (Array.isArray(data.lines) ? data.lines : [])
          .filter(item => typeof item?.text === 'string' && item.text.trim().length > 0)
          .map((item) => {
            let normBox: [number, number, number, number] | undefined
            if (Array.isArray(item.box) && item.box.length === 4 && typeof item.box[0] === 'number') {
              normBox = item.box as [number, number, number, number]
            }
            else if (Array.isArray(item.box) && item.box.length > 0) {
              const pts = item.box as Array<{ x: number, y: number }>
              const xs = pts.map(p => cropLeft + p.x)
              const ys = pts.map(p => cropTop + p.y)
              normBox = [
                Number((Math.min(...xs) / fullW).toFixed(4)),
                Number((Math.min(...ys) / fullH).toFixed(4)),
                Number((Math.max(...xs) / fullW).toFixed(4)),
                Number((Math.max(...ys) / fullH).toFixed(4)),
              ]
            }
            return {
              text: item.text!.trim(),
              score: item.score ?? item.confidence,
              box: normBox,
            }
          })
        const rawText = data.text?.trim() || lines.map(l => l.text).join('\n')
        return { lines, rawText }
      }
      catch {
        return { lines: [], rawText: '' }
      }
    }
    : undefined

  const latestPolicyElementsByObsId = new Map<string, AtomicUiElement[]>()

  const snapshotDom = async (options?: { includeScreenshot?: boolean }): Promise<AtomicSurfaceObservation> => {
    const rawDom = await page.evaluate((forbiddenPatterns: readonly string[]) => {
      const dialogSelector = 'dialog, [role="dialog"], [role="alertdialog"], [aria-modal="true"], .modal[aria-hidden="false"]'
      document.querySelectorAll('[data-airi-ref]').forEach(node => node.removeAttribute('data-airi-ref'))

      const isVisible = (el: Element): boolean => {
        const closedDetails = el.closest('details:not([open])')
        if (closedDetails) {
          const directSummary = Array.from(closedDetails.children).find(c => c.tagName.toLowerCase() === 'summary')
          if (!directSummary || !directSummary.contains(el))
            return false
        }
        const html = el as HTMLElement
        const style = window.getComputedStyle(html)
        if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0')
          return false
        const rect = html.getBoundingClientRect()
        return rect.width > 0 && rect.height > 0
      }

      const normText = (txt: string | null | undefined): string =>
        (txt ?? '').replace(/\s+/g, ' ').trim()

      const extractOwnLabelText = (el: Element): string => {
        const labelledBy = el.getAttribute('aria-labelledby')
        if (labelledBy) {
          const parts = labelledBy
            .split(/\s+/)
            .map(id => id ? normText(document.getElementById(id)?.textContent) : '')
            .filter(Boolean)
          if (parts.length > 0)
            return parts.join(' ')
        }
        const idAttr = el.getAttribute('id')
        if (idAttr && typeof document.querySelector === 'function') {
          const escapedId = idAttr.replace(/["\\]/g, '\\$&')
          const explicitLabel = document.querySelector(`label[for="${escapedId}"]`)
          if (explicitLabel) {
            const lblTxt = normText(explicitLabel.textContent)
            if (lblTxt)
              return lblTxt
          }
        }
        const label = typeof el.closest === 'function' ? el.closest('label') : null
        if (label) {
          if (typeof label.cloneNode === 'function') {
            const clone = label.cloneNode(true) as HTMLElement
            if (typeof clone.querySelectorAll === 'function')
              clone.querySelectorAll('input, select, textarea').forEach(node => node.remove())
            const labelTxt = normText(clone.textContent)
            if (labelTxt)
              return labelTxt
          }
          else {
            const labelTxt = normText(label.textContent)
            if (labelTxt)
              return labelTxt
          }
        }
        return ''
      }

      const elements: AtomicUiElement[] = []
      const policyElements: AtomicUiElement[] = []
      let hiddenPolicySeq = 1
      const interactiveSelector = 'button, a[href], input, select, textarea, summary, [role="button"], [role="link"], [role="menuitem"], [role="option"], [role="tab"], [role="checkbox"], [role="switch"], [role="radio"], [role="combobox"], [role="gridcell"], [tabindex]:not([tabindex="-1"]), canvas'
      const interactiveNodes = Array.from(document.querySelectorAll(interactiveSelector))

      const pointerExtraNodes: Element[] = []
      const interactiveSet = new Set<Element>(interactiveNodes)
      for (const cand of Array.from(document.querySelectorAll('div, span, li, article'))) {
        if (interactiveSet.has(cand) || cand.closest('[data-airi-collector-overlay]'))
          continue
        if (cand.querySelector(interactiveSelector))
          continue
        const html = cand as HTMLElement
        const style = window.getComputedStyle(html)
        if (style.cursor !== 'pointer' || style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0')
          continue
        const parentCursor = cand.parentElement ? window.getComputedStyle(cand.parentElement).cursor : 'auto'
        if (parentCursor === 'pointer')
          continue
        const rect = html.getBoundingClientRect()
        if (rect.width < 16 || rect.height < 16 || rect.width > 640 || rect.height > 260)
          continue
        const txt = normText(cand.textContent)
        if (txt.length >= 1 && txt.length <= 80) {
          pointerExtraNodes.push(cand)
          interactiveSet.add(cand)
        }
      }

      const allCandidateNodes = [...interactiveNodes, ...pointerExtraNodes]
      const pointerExtraSet = new Set<Element>(pointerExtraNodes)
      const seenElements = new Set<Element>()
      const containerIdMap = new Map<Element, string>()
      let containerSeq = 1
      let refSeq = 1
      let hasCanvas = false
      let canvasDigest = ''
      const visibleCanvases: Array<{ el: HTMLCanvasElement, rect: DOMRect }> = []

      const resolveExclusiveContainer = (el: Element): Element | undefined => {
        let exclusive: Element | undefined
        let curr: Element | null = el.parentElement
        let depth = 0
        while (curr && depth < 5) {
          const cTag = curr.tagName.toLowerCase()
          if (cTag === 'body' || cTag === 'html' || cTag === 'main' || cTag === 'header' || cTag === 'nav' || cTag === 'footer')
            break
          let count = 0
          for (const node of allCandidateNodes) {
            if ((node as HTMLElement).tagName?.toLowerCase() !== 'canvas' && curr.contains(node)) {
              count += 1
              if (count > 1)
                break
            }
          }
          if (count > 1)
            break
          exclusive = curr
          curr = curr.parentElement
          depth += 1
        }
        return exclusive
      }

      const extractContainerShortTokens = (container: Element): string[] => {
        const tokens: string[] = []
        const seen = new Set<string>()
        const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT)
        let node = walker.nextNode()
        while (node && tokens.length < 14) {
          const parentTag = node.parentElement?.tagName.toLowerCase()
          if (parentTag !== 'script' && parentTag !== 'style') {
            const t = normText(node.textContent)
            if (t.length >= 2 && t.length <= 24 && !seen.has(t)) {
              seen.add(t)
              tokens.push(t)
            }
          }
          node = walker.nextNode()
        }
        return tokens
      }

      const buildRelativeStyleSig = (el: Element, container?: Element): string => {
        const elStyle = window.getComputedStyle(el as HTMLElement)
        const cStyle = container ? window.getComputedStyle(container as HTMLElement) : undefined
        const ariaHl = el.getAttribute('aria-selected') === 'true'
          || Boolean(el.getAttribute('aria-current'))
          || el.getAttribute('data-highlighted') === 'true'
          || el.getAttribute('data-valid-target') === 'true'
          || container?.getAttribute('aria-selected') === 'true'
          || container?.getAttribute('data-highlighted') === 'true'
          || container?.getAttribute('data-valid-target') === 'true'
        const elOutlineActive = elStyle.outlineStyle !== 'none' && Number.parseFloat(elStyle.outlineWidth || '0') >= 1.5
        const cOutlineActive = Boolean(cStyle && cStyle.outlineStyle !== 'none' && Number.parseFloat(cStyle.outlineWidth || '0') >= 1.5)
        const rawShadow = (cStyle && cStyle.boxShadow !== 'none') ? cStyle.boxShadow : elStyle.boxShadow
        const hasRingShadow = rawShadow !== 'none' && /0(?:px)?\s+0(?:px)?\s+\d+px\s+[1-9]/i.test(rawShadow)
        const borderSig = cStyle && Number.parseFloat(cStyle.borderTopWidth || '0') > 0
          ? cStyle.borderTopColor
          : elStyle.borderTopColor
        const bgSig = cStyle && cStyle.backgroundColor !== 'rgba(0, 0, 0, 0)'
          ? cStyle.backgroundColor
          : elStyle.backgroundColor
        const parts: string[] = []
        if (ariaHl)
          parts.push('aria_hl=1')
        if (elOutlineActive || cOutlineActive)
          parts.push(`outline=active:${cOutlineActive ? cStyle!.outlineColor : elStyle.outlineColor}`)
        if (hasRingShadow)
          parts.push(`shadow=ring:${rawShadow.slice(0, 32)}`)
        parts.push(`b=${borderSig}`)
        parts.push(`bg=${bgSig}`)
        return parts.join('|')
      }

      for (const el of allCandidateNodes) {
        if (seenElements.has(el))
          continue
        seenElements.add(el)
        if (el.closest('[data-airi-collector-overlay]'))
          continue
        if (!isVisible(el))
          continue

        const tag = el.tagName.toLowerCase()
        if (tag === 'canvas') {
          hasCanvas = true
          const cEl = el as HTMLCanvasElement
          const cRect = cEl.getBoundingClientRect()
          if (cEl.width > 0 && cEl.height > 0 && cRect.width > 0 && cRect.height > 0)
            visibleCanvases.push({ el: cEl, rect: cRect })
        }

        const html = el as HTMLElement & {
          disabled?: boolean
          checked?: boolean
          value?: string
        }
        const isPointerExtra = pointerExtraSet.has(el)
        const inputType = tag === 'input' ? (el.getAttribute('type') ?? '').trim().toLowerCase() : ''
        const isValueLabelButtonInput = tag === 'input' && /^(?:button|submit|reset|image)$/.test(inputType)
        const isButtonInput = isValueLabelButtonInput || (tag === 'input' && (inputType === 'file' || inputType === 'color'))
        const isCheckableInput = tag === 'input' && (inputType === 'checkbox' || inputType === 'radio')
        const isSliderInput = tag === 'input' && inputType === 'range'
        const buttonInputValue = isValueLabelButtonInput ? normText(html.value || el.getAttribute('value')) : ''
        const defaultTagRole = isButtonInput
          ? 'button'
          : (isCheckableInput
              ? inputType
              : (isSliderInput ? 'slider' : (tag === 'a' ? 'link' : (tag === 'textarea' ? 'textbox' : tag))))
        const role = (el.getAttribute('role') ?? (isPointerExtra ? 'button' : defaultTagRole)).toLowerCase()
        const ariaLabel = normText(el.getAttribute('aria-label'))
        const ariaDescriptionText = normText(el.getAttribute('aria-description'))
        const titleAttrText = normText(el.getAttribute('title'))
        const description = (ariaDescriptionText || titleAttrText) || undefined
        const ownVisibleText = tag !== 'select' ? normText(el.textContent) : ''
        const ownLabelText = (tag === 'select' || tag === 'input' || tag === 'textarea') ? extractOwnLabelText(el) : ''
        const placeholderText = (tag === 'select' || (tag === 'input' && !isButtonInput) || tag === 'textarea')
          ? normText(el.getAttribute('placeholder'))
          : ''
        const altText = (tag === 'input' && inputType === 'image') ? normText(el.getAttribute('alt')) : ''

        let name = ariaLabel
        if (!name && isValueLabelButtonInput)
          name = buttonInputValue
        if (!name && (ownLabelText || placeholderText))
          name = ownLabelText || placeholderText
        if (!name && altText)
          name = altText
        if (!name && tag !== 'select')
          name = ownVisibleText
        if (!name)
          name = description ?? ''

        let optionsList: string[] | undefined
        let val = typeof html.value === 'string' ? html.value : (el.getAttribute('value') ?? undefined)
        if (tag === 'select') {
          const selectEl = el as HTMLSelectElement
          val = selectEl.value
          optionsList = Array.from(selectEl.options)
            .slice(0, 16)
            .map(opt => `${opt.value}=${normText(opt.text)}`)
        }
        const genericValText = normText(val)

        const rect = html.getBoundingClientRect()
        const bbox = {
          x: Math.round(rect.x),
          y: Math.round(rect.y),
          width: Math.round(rect.width),
          height: Math.round(rect.height),
        }
        const inDialog = Boolean(el.closest(dialogSelector))
        const inNavigation = Boolean(el.closest('header, nav, footer, [role="banner"], [role="navigation"], [role="contentinfo"]')) || undefined
        const isDisabled = Boolean(html.disabled) || el.getAttribute('aria-disabled') === 'true'
        const crossFieldPolicyPairs: string[] = []
        for (const primaryTxt of [name, ariaLabel, ownLabelText, buttonInputValue, genericValText, ownVisibleText]) {
          if (!primaryTxt)
            continue
          for (const auxTxt of [ariaDescriptionText, titleAttrText]) {
            if (auxTxt)
              crossFieldPolicyPairs.push(`${primaryTxt} ${auxTxt}`)
          }
        }
        const distinctPolicySourceTexts = [...new Set(
          [name, ownLabelText, buttonInputValue, genericValText, ownVisibleText, ariaDescriptionText, titleAttrText, ...crossFieldPolicyPairs]
            .map(s => s.trim())
            .filter(Boolean),
        )]
        const policyTextsToEmit = distinctPolicySourceTexts.length > 0 ? distinctPolicySourceTexts : [name]

        // `R2-03` + `V2-04` + `V2-05` + `M10-2.2/2.3 P1-A/B` P0: Hide `forbiddenPatterns` elements from model-visible `elements`,
        // while emitting independent per-source AND cross-field `policyElements` entries (`name`, `ownLabelText`, `buttonInputValue`,
        // `genericValText`, `textContent`, `aria-description`, `title`) so cross-attribute risk phrases and `<label>` file inputs are ALWAYS blocked!
        const hay = `${name} ${ownLabelText} ${buttonInputValue} ${genericValText} ${ownVisibleText} ${ariaDescriptionText} ${titleAttrText}`.toLowerCase()
        if (forbiddenPatterns.some(pat => hay.includes(pat.toLowerCase()))) {
          const hiddenRef = `policy-hidden-${hiddenPolicySeq++}`
          for (const srcText of policyTextsToEmit) {
            policyElements.push({
              ref: hiddenRef,
              source: isPointerExtra ? 'dom_pointer' : 'dom',
              role,
              tag,
              name: srcText,
              description,
              value: val?.slice(0, 80),
              disabled: isDisabled,
              bbox,
              inDialog,
              inNavigation,
            })
          }
          continue
        }

        const ref = `e${refSeq++}`
        el.setAttribute('data-airi-ref', ref)

        const ariaChecked = el.getAttribute('aria-checked')
        const ariaPressed = el.getAttribute('aria-pressed')
        const ariaExpanded = el.getAttribute('aria-expanded')
        const landmarkNode = el.closest('[aria-label], dialog, [role="dialog"], section, article, aside, header, main, nav, footer, [role="banner"], [role="navigation"], [role="main"], [role="complementary"], [role="contentinfo"]')
        const regionHint = normText(landmarkNode?.getAttribute('aria-label')) || undefined
        const landmarkTarget = el.closest('dialog, [role="dialog"], header, nav, footer, main, aside, [role="banner"], [role="navigation"], [role="main"], [role="complementary"], [role="contentinfo"]')
        const landmark = landmarkTarget
          ? (landmarkTarget.getAttribute('role') || landmarkTarget.tagName).toLowerCase()
          : undefined
        const exclusiveContainer = (!inNavigation && tag !== 'canvas') ? resolveExclusiveContainer(el) : undefined
        let containerId: string | undefined
        let containerTokens: string[] | undefined
        if (exclusiveContainer) {
          containerId = containerIdMap.get(exclusiveContainer)
          if (!containerId) {
            containerId = `c${containerSeq++}`
            containerIdMap.set(exclusiveContainer, containerId)
          }
          containerTokens = extractContainerShortTokens(exclusiveContainer)
        }
        const visualStyleSig = (!inNavigation && tag !== 'canvas')
          ? buildRelativeStyleSig(el, exclusiveContainer)
          : undefined

        const builtEl: AtomicUiElement = {
          ref,
          source: isPointerExtra ? 'dom_pointer' : 'dom',
          role,
          tag,
          name: name.slice(0, 140),
          description: description?.slice(0, 160),
          value: val?.slice(0, 80),
          options: optionsList,
          checked: ariaChecked !== null ? ariaChecked === 'true' : (isCheckableInput && typeof html.checked === 'boolean' ? html.checked : undefined),
          pressed: ariaPressed !== null ? ariaPressed === 'true' : undefined,
          expanded: ariaExpanded !== null ? ariaExpanded === 'true' : undefined,
          disabled: isDisabled,
          bbox,
          regionHint,
          landmark,
          inDialog,
          inNavigation,
          hasPopup: (Boolean(el.getAttribute('aria-haspopup')) || tag === 'summary') || undefined,
          ...(containerId ? { containerId } : {}),
          ...(containerTokens && containerTokens.length > 0 ? { containerTokens } : {}),
          ...(visualStyleSig ? { visualStyleSig } : {}),
        }
        elements.push(builtEl)
        for (const srcText of policyTextsToEmit) {
          policyElements.push({
            ...builtEl,
            name: srcText,
          })
        }
      }

      // Composite ALL visible `<canvas>` layers in DOM paint order onto a 48x48 RGBA probe so
      // multi-layer HTML5 engines (background + sprites + UI/dialog overlays) accurately reflect
      // visual transitions in `surfaceHash` and invalidate stale OCR caches.
      if (visibleCanvases.length > 0) {
        try {
          const probeW = 48
          const probeH = 48
          const probe = document.createElement('canvas')
          probe.width = probeW
          probe.height = probeH
          const pCtx = probe.getContext('2d')
          if (pCtx) {
            let minX = Number.POSITIVE_INFINITY
            let minY = Number.POSITIVE_INFINITY
            let maxX = Number.NEGATIVE_INFINITY
            let maxY = Number.NEGATIVE_INFINITY
            for (const entry of visibleCanvases) {
              minX = Math.min(minX, entry.rect.left)
              minY = Math.min(minY, entry.rect.top)
              maxX = Math.max(maxX, entry.rect.right)
              maxY = Math.max(maxY, entry.rect.bottom)
            }
            const spanW = Math.max(1, maxX - minX)
            const spanH = Math.max(1, maxY - minY)
            let drewAnyLayer = false
            for (const entry of visibleCanvases) {
              try {
                const dx = ((entry.rect.left - minX) / spanW) * probeW
                const dy = ((entry.rect.top - minY) / spanH) * probeH
                const dw = Math.max(1, (entry.rect.width / spanW) * probeW)
                const dh = Math.max(1, (entry.rect.height / spanH) * probeH)
                pCtx.drawImage(entry.el, dx, dy, dw, dh)
                drewAnyLayer = true
              }
              catch {
                // Skip individually tainted or unreadable canvas layers
              }
            }
            if (drewAnyLayer) {
              const data = pCtx.getImageData(0, 0, probeW, probeH).data
              let hash = 2166136261
              for (let i = 0; i < data.length; i += 4) {
                hash ^= data[i]!
                hash = Math.imul(hash, 16777619)
                hash ^= data[i + 1]!
                hash = Math.imul(hash, 16777619)
                hash ^= data[i + 2]!
                hash = Math.imul(hash, 16777619)
                hash ^= data[i + 3]!
                hash = Math.imul(hash, 16777619)
              }
              canvasDigest = (hash >>> 0).toString(16).padStart(8, '0')
            }
          }
        }
        catch {
          // Tainted or non-2D-readable canvas falls back gracefully
        }
      }

      const visibleTextBlocks: AtomicVisibleTextBlock[] = []
      const seenBlocks = new Set<string>()
      const blockNodes = document.querySelectorAll(
        'header, main, nav, dialog, [role="dialog"], [role="main"], [role="region"], [role="status"], [role="alert"], section, article, aside, h1, h2, h3, [aria-label]',
      )
      for (const el of blockNodes) {
        if (!isVisible(el))
          continue
        if (el.tagName.toLowerCase() === 'button' || el.tagName.toLowerCase() === 'input')
          continue
        const region = normText(el.getAttribute('aria-label') ?? el.getAttribute('role') ?? el.tagName.toLowerCase())
        const rawText = normText(el.textContent)
        const htmlBlock = el as HTMLElement
        const isScrolledContainer = rawText.length > 360
          && (htmlBlock.scrollTop > 0 || htmlBlock.scrollHeight > htmlBlock.clientHeight + 8)
        const text = isScrolledContainer ? `…${rawText.slice(-355)}` : rawText.slice(0, 360)
        if (!text)
          continue
        const dedupKey = `${region}:${text}`
        if (seenBlocks.has(dedupKey))
          continue
        seenBlocks.add(dedupKey)
        visibleTextBlocks.push({ region, text })
      }

      if (visibleTextBlocks.length === 0 && document.body) {
        const bodyClone = document.body.cloneNode(true) as HTMLElement
        bodyClone.querySelectorAll('script, style, noscript, template').forEach(node => node.remove())
        const bodyText = normText(bodyClone.textContent).slice(0, 600)
        if (bodyText)
          visibleTextBlocks.push({ region: 'body', text: bodyText })
      }

      const hasActiveDialog = Boolean(
        Array.from(document.querySelectorAll(dialogSelector)).find(isVisible),
      )

      return {
        url: window.location.href,
        title: document.title,
        hasCanvas,
        canvasDigest,
        hasActiveDialog,
        visibleTextBlocks,
        elements,
        policyElements,
      }
    }, profile.safetyPolicy.forbiddenTextPatterns)

    const canonicalLines: string[] = [
      `dialog:${rawDom.hasActiveDialog}`,
      `canvas:${rawDom.hasCanvas}`,
    ]
    if (rawDom.hasCanvas && rawDom.canvasDigest && rawDom.elements.every(el => el.tag === 'canvas'))
      canonicalLines.push(`canvas_grid:${rawDom.canvasDigest}`)
    for (const block of rawDom.visibleTextBlocks.slice(0, 24))
      canonicalLines.push(`${block.region}=${normalizeVolatileClockText(block.text)}`)
    for (const el of rawDom.elements) {
      canonicalLines.push([
        el.role,
        normalizeVolatileClockText(el.name),
        el.disabled ? '1' : '0',
        el.checked === undefined ? '' : (el.checked ? 'c1' : 'c0'),
        el.pressed === undefined ? '' : (el.pressed ? 'p1' : 'p0'),
        el.expanded === undefined ? '' : (el.expanded ? 'e1' : 'e0'),
        el.value ?? '',
        el.inDialog ? 'd' : 'b',
      ].join('|'))
    }

    const surfaceHash = computeGenericTextDigest(canonicalLines.join('\n'))
    let screenshotPath: string | undefined
    let screenshotBase64: string | undefined
    if (options?.includeScreenshot) {
      const shot = await captureScreenshot('observe')
      screenshotPath = shot.path
      screenshotBase64 = shot.base64
    }

    const observationId = `obs-${++obsSeq}-${surfaceHash}`
    const fullPolicyElements = Array.isArray((rawDom as { policyElements?: AtomicUiElement[] }).policyElements)
      ? (rawDom as { policyElements: AtomicUiElement[] }).policyElements
      : rawDom.elements
    latestPolicyElementsByObsId.set(observationId, fullPolicyElements)
    if (latestPolicyElementsByObsId.size > 16) {
      const oldestKey = latestPolicyElementsByObsId.keys().next().value
      if (oldestKey !== undefined)
        latestPolicyElementsByObsId.delete(oldestKey)
    }
    return {
      observationId,
      surfaceHash,
      url: rawDom.url,
      title: rawDom.title,
      viewport,
      hasCanvas: rawDom.hasCanvas,
      hasActiveDialog: rawDom.hasActiveDialog,
      visibleTextBlocks: rawDom.visibleTextBlocks,
      elements: rawDom.elements,
      screenshotPath,
      screenshotBase64,
      capturedAt: new Date().toISOString(),
      evidenceRefs: [`dom:${observationId}`],
    }
  }

  const observe = async (options?: { includeScreenshot?: boolean }): Promise<AtomicSurfaceObservation> => {
    const current = await snapshotDom(options)
    current.diffFromPrevious = computeAtomicUiDiff(previousObservation, current)
    previousObservation = current
    return current
  }

  const executeAction = async (execParams: {
    action: AtomicUiAction
    forbiddenTextPatterns?: readonly string[]
    settleMs?: number
  }): Promise<AtomicActionExecutionResult> => {
    const { action: rawAction } = execParams
    const forbidden = execParams.forbiddenTextPatterns ?? profile.safetyPolicy.forbiddenTextPatterns
    const preObs = previousObservation ?? await observe()
    const policyTargets = latestPolicyElementsByObsId.get(preObs.observationId) ?? preObs.elements

    // Resolve pure-canvas `norm1000` (and out-of-viewport `norm1000`) coordinates into viewport
    // pixels BEFORE policy/consequence checks and live `elementFromPoint` hit-testing so safety
    // interception and physical pointer dispatch always inspect the exact same viewport pixel.
    const pureCanvasSurface = isPureCanvasDomObservation(preObs)
    const preResolvedFlags = (rawAction as Record<PropertyKey, unknown>)[RESOLVED_VIEWPORT_COORDS_SYMBOL] as ResolvedViewportCoordsFlags | undefined
    let action: AtomicUiAction = rawAction
    if ((rawAction.op === 'click' || rawAction.op === 'hover') && !rawAction.ref && rawAction.x !== undefined && rawAction.y !== undefined) {
      const pt = resolveWebPointerPoint({
        x: rawAction.x,
        y: rawAction.y,
        viewport: preObs.viewport,
        pureCanvas: pureCanvasSurface,
        coordSpace: preResolvedFlags?.point ? 'viewport' : undefined,
      })
      if (pt.x !== rawAction.x || pt.y !== rawAction.y) {
        action = rawAction.op === 'click'
          ? {
              op: 'click',
              x: pt.x,
              y: pt.y,
              ...(rawAction.doubleClick !== undefined ? { doubleClick: rawAction.doubleClick } : {}),
            }
          : { op: 'hover', x: pt.x, y: pt.y }
      }
    }
    else if (rawAction.op === 'drag') {
      const hasRawFrom = !rawAction.fromRef && rawAction.fromX !== undefined && rawAction.fromY !== undefined
      const hasRawTo = !rawAction.toRef && rawAction.toX !== undefined && rawAction.toY !== undefined
      if (hasRawFrom || hasRawTo) {
        const fromPt = hasRawFrom
          ? resolveWebPointerPoint({
              x: rawAction.fromX!,
              y: rawAction.fromY!,
              viewport: preObs.viewport,
              pureCanvas: pureCanvasSurface,
              coordSpace: preResolvedFlags?.from ? 'viewport' : undefined,
            })
          : undefined
        const toPt = hasRawTo
          ? resolveWebPointerPoint({
              x: rawAction.toX!,
              y: rawAction.toY!,
              viewport: preObs.viewport,
              pureCanvas: pureCanvasSurface,
              coordSpace: preResolvedFlags?.to ? 'viewport' : undefined,
            })
          : undefined
        action = {
          ...rawAction,
          ...(fromPt ? { fromX: fromPt.x, fromY: fromPt.y } : {}),
          ...(toPt ? { toX: toPt.x, toY: toPt.y } : {}),
        }
      }
    }

    const preBlocked = actionMatchesForbiddenPattern(action, policyTargets, forbidden, preObs.viewport)
    if (preBlocked) {
      return {
        dispatched: false,
        actionSummary: `blocked:${preBlocked}`,
        blockedByPolicy: preBlocked,
        unexpectedEffects: ['forbidden_control_blocked'],
        afterObservation: preObs,
        evidenceRefs: [`policy-blocked:${preBlocked}`],
      }
    }

    const preConseq = checkActionConsequenceViolation(
      action,
      policyTargets,
      consequenceLexicon,
      consequencePolicy,
      preObs.viewport,
    )
    if (preConseq) {
      const tag = `consequence_blocked:${preConseq.consequence}`
      return {
        dispatched: false,
        actionSummary: `blocked:${tag}`,
        error: `Blocked by consequencePolicy (${preConseq.consequence}): ${preConseq.label}`,
        unexpectedEffects: [tag],
        afterObservation: preObs,
        evidenceRefs: [`consequence-blocked:${preConseq.consequence}:${preConseq.label}`],
      }
    }

    const snapWithDiff = async (): Promise<AtomicSurfaceObservation> => {
      const snap = await snapshotDom()
      snap.diffFromPrevious = computeAtomicUiDiff(preObs, snap)
      previousObservation = snap
      return snap
    }

    let lastRefAsyncDisabled = false
    let lastRefRebound: AtomicRefReboundReceipt | undefined
    let lastRebindBlockedForbidden: string | undefined
    let lastRebindBlockedConsequence: { consequence: string, label: string } | undefined

    const buildRebindBlockedResult = async (fallbackRef: string, fallbackSummary: string): Promise<AtomicActionExecutionResult | undefined> => {
      if (lastRebindBlockedForbidden) {
        return {
          dispatched: false,
          actionSummary: `blocked:${lastRebindBlockedForbidden}`,
          blockedByPolicy: lastRebindBlockedForbidden,
          unexpectedEffects: ['forbidden_control_blocked'],
          afterObservation: await snapWithDiff(),
          evidenceRefs: [`rebind-policy-blocked:${fallbackRef}:${lastRebindBlockedForbidden}`],
        }
      }
      if (lastRebindBlockedConsequence) {
        const tag = `consequence_blocked:${lastRebindBlockedConsequence.consequence}`
        return {
          dispatched: false,
          actionSummary: `blocked:${tag}`,
          error: `${fallbackSummary} rebound target blocked by consequencePolicy (${lastRebindBlockedConsequence.consequence}): ${lastRebindBlockedConsequence.label}`,
          unexpectedEffects: [tag],
          afterObservation: await snapWithDiff(),
          evidenceRefs: [`rebind-consequence-blocked:${lastRebindBlockedConsequence.consequence}:${lastRebindBlockedConsequence.label}`],
        }
      }
      return undefined
    }

    const resolveRefLocator = async (ref: string): Promise<WebLocator | undefined> => {
      lastRefAsyncDisabled = false
      lastRefRebound = undefined
      lastRebindBlockedForbidden = undefined
      lastRebindBlockedConsequence = undefined
      const preEl = preObs.elements.find(e => e.ref === ref)
      const loc = page.locator(`[data-airi-ref="${escapeCssAttrValue(ref)}"]`).first()
      if (await loc.count() > 0) {
        const visible = await loc.isVisible().catch(() => false)
        let enabled = await loc.isEnabled().catch(() => false)
        if (visible && !enabled) {
          await page.waitForTimeout(350)
          enabled = await loc.isEnabled().catch(() => false)
        }
        if (visible && enabled)
          return loc
        if (visible && !enabled)
          lastRefAsyncDisabled = true
      }

      if (preEl?.name) {
        const candidates = await page.evaluate((dlgSel: string): RebindDomCandidate[] => {
          document.querySelectorAll('[data-airi-rebind-idx]').forEach(n => n.removeAttribute('data-airi-rebind-idx'))
          const normText = (txt: string | null | undefined): string =>
            (txt ?? '').replace(/\s+/g, ' ').trim()
          const extractOwnLabelText = (el: Element): string => {
            const labelledBy = el.getAttribute('aria-labelledby')
            if (labelledBy) {
              const refEl = document.getElementById(labelledBy)
              if (refEl)
                return normText(refEl.textContent)
            }
            const label = el.closest('label')
            if (label) {
              const clone = label.cloneNode(true) as HTMLElement
              clone.querySelectorAll('input, select, textarea').forEach(node => node.remove())
              const labelTxt = normText(clone.textContent)
              if (labelTxt)
                return labelTxt
            }
            return ''
          }

          const nodes = Array.from(document.querySelectorAll(
            'button, a[href], input, select, textarea, summary, [role="button"], [role="link"], [role="menuitem"], [role="option"], [role="tab"], [role="checkbox"], [role="switch"], [role="radio"], [role="combobox"], [role="gridcell"], [tabindex]:not([tabindex="-1"])',
          ))
          const collected: RebindDomCandidate[] = []
          let idx = 0
          for (const node of nodes) {
            if (node.closest('[data-airi-collector-overlay]'))
              continue
            const closedDetails = node.closest('details:not([open])')
            if (closedDetails) {
              const directSummary = Array.from(closedDetails.children).find(c => c.tagName.toLowerCase() === 'summary')
              if (!directSummary || !directSummary.contains(node))
                continue
            }
            const html = node as HTMLElement & { disabled?: boolean, value?: string }
            const style = window.getComputedStyle(html)
            if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0')
              continue
            const rect = html.getBoundingClientRect()
            if (rect.width <= 0 || rect.height <= 0)
              continue
            const tag = node.tagName.toLowerCase()
            const role = (node.getAttribute('role') ?? (tag === 'a' ? 'link' : (tag === 'textarea' ? 'textbox' : tag))).toLowerCase()
            const ariaLabel = normText(node.getAttribute('aria-label'))
            const description = normText(node.getAttribute('aria-description') || node.getAttribute('title')) || undefined
            let name = ariaLabel
            if (!name && (tag === 'select' || tag === 'input' || tag === 'textarea'))
              name = extractOwnLabelText(node) || normText(node.getAttribute('placeholder'))
            if (!name && tag !== 'select')
              name = normText(node.textContent)
            if (!name)
              name = description ?? ''

            const landmarkNode = node.closest('[aria-label], dialog, [role="dialog"], section, article, aside, header, main, nav, footer, [role="banner"], [role="navigation"], [role="main"], [role="complementary"], [role="contentinfo"]')
            const regionHint = normText(landmarkNode?.getAttribute('aria-label')) || undefined
            const inDialog = Boolean(node.closest(dlgSel))
            const inNavigation = Boolean(node.closest('header, nav, footer, [role="banner"], [role="navigation"], [role="contentinfo"]')) || undefined
            const candIdx = idx++
            node.setAttribute('data-airi-rebind-idx', String(candIdx))
            collected.push({
              index: candIdx,
              ref: normText(node.getAttribute('data-airi-ref')) || `live-e${candIdx + 1}`,
              role,
              tag,
              name: name.slice(0, 140),
              description: description?.slice(0, 160),
              value: typeof html.value === 'string' ? html.value.slice(0, 80) : undefined,
              regionHint,
              inDialog,
              inNavigation,
              disabled: Boolean(html.disabled) || node.getAttribute('aria-disabled') === 'true',
              bbox: {
                x: Math.round(rect.x),
                y: Math.round(rect.y),
                width: Math.round(rect.width),
                height: Math.round(rect.height),
              },
            })
          }
          return collected
        }, UNIFIED_DIALOG_SELECTOR).catch((): RebindDomCandidate[] => [])

        const selection = selectStrictReboundElement({
          original: preEl,
          candidates,
          action,
          forbiddenTextPatterns: forbidden,
          consequenceLexicon,
          consequencePolicy,
        })

        if (selection.status === 'rebound') {
          await page.evaluate((arg: { candIdx: number, refId: string }) => {
            const target = document.querySelector(`[data-airi-rebind-idx="${arg.candIdx}"]`)
            if (target) {
              // `R2-10`: Atomically strip any stale duplicate `data-airi-ref` from old DOM nodes
              // BEFORE attaching to `target` so `.first()` never hits the old disabled/detached node!
              const escapedRef = arg.refId.replace(/["\\]/g, '\\$&')
              document.querySelectorAll(`[data-airi-ref="${escapedRef}"]`).forEach(n => n.removeAttribute('data-airi-ref'))
              target.setAttribute('data-airi-ref', arg.refId)
            }
            document.querySelectorAll('[data-airi-rebind-idx]').forEach(n => n.removeAttribute('data-airi-rebind-idx'))
          }, { candIdx: selection.candidateIndex, refId: ref }).catch(() => undefined)

          const reboundLoc = page.locator(`[data-airi-ref="${escapeCssAttrValue(ref)}"]`).first()
          if (await reboundLoc.count() > 0) {
            lastRefRebound = selection.receipt
            return reboundLoc
          }
        }
        else {
          await page.evaluate(() => {
            document.querySelectorAll('[data-airi-rebind-idx]').forEach(n => n.removeAttribute('data-airi-rebind-idx'))
          }).catch(() => undefined)
          if (selection.status === 'async_disabled')
            lastRefAsyncDisabled = true
          else if (selection.status === 'blocked_forbidden')
            lastRebindBlockedForbidden = selection.pattern
          else if (selection.status === 'blocked_consequence')
            lastRebindBlockedConsequence = selection.violation
        }
      }
      return undefined
    }

    const verifyLiveLocatorBeforeCommit = async (
      loc: WebLocator,
      refId: string,
    ): Promise<AtomicActionExecutionResult | undefined> => {
      const preEl = preObs.elements.find(e => e.ref === refId)
      const [txt, aria, ariaDesc, title, attrRole, evalMeta] = await Promise.all([
        loc.textContent().catch(() => ''),
        loc.getAttribute('aria-label').catch(() => ''),
        loc.getAttribute('aria-description').catch(() => ''),
        loc.getAttribute('title').catch(() => ''),
        loc.getAttribute('role').catch(() => ''),
        page.evaluate((arg: { __verifyLiveRef: true, refId: string, dlgSel: string }) => {
          const escaped = arg.refId.replace(/["\\]/g, '\\$&')
          const rawNode = document.querySelector(`[data-airi-ref="${escaped}"]`)
          if (!rawNode)
            return null
          const node = rawNode as HTMLElement & { disabled?: boolean, value?: string }
          const norm = (s: string | null | undefined) => (s ?? '').replace(/\s+/g, ' ').trim()
          const extractOwnLabel = (el: Element): string => {
            const labelledBy = el.getAttribute('aria-labelledby')
            if (labelledBy && typeof document.getElementById === 'function') {
              const parts = labelledBy
                .split(/\s+/)
                .map(id => id ? norm(document.getElementById(id)?.textContent) : '')
                .filter(Boolean)
              if (parts.length > 0)
                return parts.join(' ')
            }
            const idAttr = el.getAttribute('id')
            if (idAttr && typeof document.querySelector === 'function') {
              const escapedId = idAttr.replace(/["\\]/g, '\\$&')
              const explicitLabel = document.querySelector(`label[for="${escapedId}"]`)
              if (explicitLabel) {
                const lblTxt = norm(explicitLabel.textContent)
                if (lblTxt)
                  return lblTxt
              }
            }
            const label = typeof el.closest === 'function' ? el.closest('label') : null
            if (label) {
              if (typeof label.cloneNode === 'function') {
                const clone = label.cloneNode(true) as HTMLElement
                if (typeof clone.querySelectorAll === 'function')
                  clone.querySelectorAll('input, select, textarea').forEach(child => child.remove())
                const labelTxt = norm(clone.textContent)
                if (labelTxt)
                  return labelTxt
              }
              else {
                const labelTxt = norm(label.textContent)
                if (labelTxt)
                  return labelTxt
              }
            }
            return ''
          }
          const tag = node.tagName.toLowerCase()
          const inputType = tag === 'input' ? (node.getAttribute('type') ?? '').trim().toLowerCase() : ''
          const isValueLabelButtonInput = tag === 'input' && /^(?:button|submit|reset|image)$/.test(inputType)
          const isButtonInput = isValueLabelButtonInput || (tag === 'input' && (inputType === 'file' || inputType === 'color'))
          const isCheckableInput = tag === 'input' && (inputType === 'checkbox' || inputType === 'radio')
          const isSliderInput = tag === 'input' && inputType === 'range'
          const inputValue = isValueLabelButtonInput ? norm(node.value || node.getAttribute('value')) : ''
          let rawValue = typeof node.value === 'string' ? node.value : (node.getAttribute('value') ?? undefined)
          if (tag === 'select')
            rawValue = (node as unknown as HTMLSelectElement).value
          const genericValue = norm(rawValue)
          const explicitRole = node.getAttribute('role')
          const defaultTagRole = isButtonInput
            ? 'button'
            : (isCheckableInput
                ? inputType
                : (isSliderInput ? 'slider' : (tag === 'a' ? 'link' : (tag === 'textarea' ? 'textbox' : tag))))
          const role = (explicitRole ?? defaultTagRole).toLowerCase()
          const rect = typeof node.getBoundingClientRect === 'function'
            ? node.getBoundingClientRect()
            : { x: 0, y: 0, width: 1, height: 1 }
          const ariaLabel = norm(node.getAttribute('aria-label'))
          const ariaDescription = norm(node.getAttribute('aria-description'))
          const textContent = tag !== 'select' ? norm(node.textContent) : ''
          const titleText = norm(node.getAttribute('title'))
          const description = (ariaDescription || titleText) || undefined
          const ownLabelText = (tag === 'select' || tag === 'input' || tag === 'textarea') ? extractOwnLabel(node) : ''
          const placeholderText = (tag === 'select' || (tag === 'input' && !isButtonInput) || tag === 'textarea')
            ? norm(node.getAttribute('placeholder'))
            : ''
          const altText = (tag === 'input' && inputType === 'image') ? norm(node.getAttribute('alt')) : ''
          let name = ariaLabel
          if (!name && isValueLabelButtonInput)
            name = inputValue
          if (!name && (ownLabelText || placeholderText))
            name = ownLabelText || placeholderText
          if (!name && altText)
            name = altText
          if (!name && tag !== 'select')
            name = textContent
          if (!name)
            name = description ?? ''
          const inDialog = typeof node.closest === 'function' ? Boolean(node.closest(arg.dlgSel)) : false
          const inNavigation = typeof node.closest === 'function'
            ? Boolean(node.closest('header, nav, footer, [role="banner"], [role="navigation"], [role="contentinfo"]')) || undefined
            : undefined
          return {
            __liveElementIdentity: true as const,
            explicitRole,
            isButtonInput,
            role,
            tag,
            name,
            ownLabelText,
            ariaLabel,
            ariaDescription,
            textContent,
            titleText,
            inputValue,
            rawValue,
            genericValue,
            description,
            disabled: Boolean(node.disabled) || node.getAttribute('aria-disabled') === 'true',
            inDialog,
            inNavigation,
            bbox: {
              x: Math.round(rect.x),
              y: Math.round(rect.y),
              width: Math.round(rect.width),
              height: Math.round(rect.height),
            },
          }
        }, { __verifyLiveRef: true as const, refId, dlgSel: UNIFIED_DIALOG_SELECTOR }).catch(() => null),
      ])

      const liveMeta = (evalMeta && typeof evalMeta === 'object' && '__liveElementIdentity' in evalMeta)
        ? evalMeta
        : undefined
      // `V2-04` P0: Fail closed when live DOM identity evaluation fails (NEVER fall back to stale historical `preEl` text/description)!
      if (!liveMeta) {
        return {
          dispatched: false,
          actionSummary: `blocked:unverified_ref:${refId}`,
          error: `Live DOM identity verification failed for ${refId}.`,
          unexpectedEffects: ['live_locator_unverified'],
          afterObservation: await snapWithDiff(),
          evidenceRefs: [`live-ref:unverified:${refId}`],
        }
      }

      const normLiveStr = (s: string | null | undefined) => (s ?? '').replace(/\s+/g, ' ').trim()
      const explicitAttrRole = normLiveStr(liveMeta.explicitRole ?? attrRole).toLowerCase()
      const resolvedLiveTag = liveMeta.tag
      // `V2-05`: Preserve inferred `'button'` role for `dom_pointer` (`cursor: pointer`) nodes when tag & missing `role` attribute remain unchanged!
      const resolvedLiveRole = explicitAttrRole
        || (preEl?.source === 'dom_pointer' && resolvedLiveTag === preEl.tag
          ? 'button'
          : (liveMeta.role || undefined))
      const liveTxt = normLiveStr(liveMeta.textContent) || normLiveStr(txt)
      const liveAria = normLiveStr(liveMeta.ariaLabel) || normLiveStr(aria)
      const liveAriaDesc = normLiveStr(liveMeta.ariaDescription) || normLiveStr(ariaDesc)
      const liveTitle = normLiveStr(liveMeta.titleText) || normLiveStr(title)
      const liveOwnLabel = normLiveStr(liveMeta.ownLabelText)
      const liveInputValue = normLiveStr(liveMeta.inputValue)
      const liveGenericValue = normLiveStr(liveMeta.genericValue ?? liveMeta.rawValue) || liveInputValue
      const fullLiveName = liveMeta.name || liveAria || liveInputValue || liveOwnLabel || liveTxt || liveAriaDesc || liveTitle
      const liveName = fullLiveName.slice(0, 140)
      const liveDesc = (liveAriaDesc || liveTitle) || liveMeta.description || undefined

      const forbiddenHit = findForbiddenPatternMatch(
        [fullLiveName, liveOwnLabel, liveTxt, liveAria, liveAriaDesc, liveTitle, liveInputValue, liveGenericValue, liveDesc],
        forbidden,
      )
      if (forbiddenHit) {
        return {
          dispatched: false,
          actionSummary: `blocked:${forbiddenHit}`,
          blockedByPolicy: forbiddenHit,
          unexpectedEffects: ['forbidden_control_blocked'],
          afterObservation: await snapWithDiff(),
          evidenceRefs: [`live-policy-blocked:${forbiddenHit}`],
        }
      }

      const livePolicyEl: AtomicUiElement = {
        ref: refId,
        source: preEl?.source ?? 'dom',
        role: resolvedLiveRole ?? 'button',
        tag: resolvedLiveTag,
        name: fullLiveName,
        description: liveDesc,
        value: typeof liveMeta.rawValue === 'string' ? liveMeta.rawValue.slice(0, 80) : (liveGenericValue || undefined),
        disabled: liveMeta.disabled,
        bbox: liveMeta.bbox,
        inDialog: liveMeta.inDialog,
        inNavigation: liveMeta.inNavigation,
      }

      // `R2-10` + `V2-05` + `M10-2.2/2.3 P1-A` P0: Evaluate `checkActionConsequenceViolation` on BOTH the full live element
      // (`name` + `description` + generic `value`) AND every per-source & cross-attribute pair (`aria-label="Buy"` + `aria-description="now"`,
      // `<button aria-label="Continue">` mutating `value="Buy Now"`) so live property/attribute mutations can NEVER bypass policy!
      const liveCrossPairs: string[] = []
      for (const primaryTxt of [fullLiveName, liveAria, liveOwnLabel, liveInputValue, liveGenericValue, liveTxt]) {
        if (!primaryTxt)
          continue
        for (const auxTxt of [liveAriaDesc, liveTitle, liveDesc, liveGenericValue]) {
          if (auxTxt && auxTxt !== primaryTxt)
            liveCrossPairs.push(`${primaryTxt} ${auxTxt}`)
        }
      }
      const liveLabelCandidates = [
        ...new Set(
          [fullLiveName, liveOwnLabel, liveTxt, liveAria, liveAriaDesc, liveTitle, liveInputValue, liveGenericValue, liveDesc, ...liveCrossPairs]
            .filter((s): s is string => Boolean(s && s.trim())),
        ),
      ]
      const liveConseq = checkActionConsequenceViolation(
        action,
        [livePolicyEl],
        consequenceLexicon,
        consequencePolicy,
        preObs.viewport,
      ) ?? (liveLabelCandidates.length > 0 ? liveLabelCandidates : [fullLiveName])
        .map(candidateName => checkActionConsequenceViolation(
          action,
          [{ ...livePolicyEl, name: candidateName, description: liveDesc }],
          consequenceLexicon,
          consequencePolicy,
          preObs.viewport,
        ))
        .find(Boolean)
      if (liveConseq) {
        const tag = `consequence_blocked:${liveConseq.consequence}`
        return {
          dispatched: false,
          actionSummary: `blocked:${tag}`,
          error: `Live element ${refId} blocked by consequencePolicy (${liveConseq.consequence}): ${liveConseq.label}`,
          unexpectedEffects: [tag],
          afterObservation: await snapWithDiff(),
          evidenceRefs: [`live-consequence-blocked:${liveConseq.consequence}:${liveConseq.label}`],
        }
      }

      // `R2-10`: Reject in-place stale semantic mutation when a non-editable control (including button-like `<input>`) changed its visible label/role
      const isEditableControl = (livePolicyEl.tag === 'input' && !liveMeta.isButtonInput && livePolicyEl.role !== 'checkbox' && livePolicyEl.role !== 'radio' && livePolicyEl.role !== 'slider')
        || livePolicyEl.tag === 'textarea'
        || livePolicyEl.tag === 'select'
        || livePolicyEl.role === 'textbox'
      if (preEl && !lastRefRebound && !isEditableControl) {
        const norm = (s: string) => s.replace(/\s+/g, ' ').trim().toLowerCase()
        const preNorm = norm(preEl.name)
        const liveNorm = norm(liveName)
        if (
          (preEl.role && resolvedLiveRole && preEl.role !== resolvedLiveRole)
          || (preNorm.length > 0 && liveNorm.length > 0 && preNorm !== liveNorm)
        ) {
          return {
            dispatched: false,
            actionSummary: `${action.op}:${refId}`,
            error: `Element ${refId} mutated semantic identity in place ("${preEl.name}" -> "${liveName}") before commit.`,
            unexpectedEffects: ['async_ui_advanced_before_action'],
            afterObservation: await snapWithDiff(),
            evidenceRefs: [`dom:in_place_identity_mutated:${refId}`],
          }
        }
      }

      return undefined
    }

    const verifyLiveCoordinateBeforeCommit = async (
      x: number,
      y: number,
      syntheticOp: 'click' | 'hover',
    ): Promise<AtomicActionExecutionResult | undefined> => {
      const hitMeta = await page.evaluate((arg: { px: number, py: number, dlgSel: string }) => {
        if (typeof document === 'undefined' || typeof document.elementFromPoint !== 'function')
          return null
        const rawHit = document.elementFromPoint(arg.px, arg.py)
        if (!rawHit) {
          return {
            __livePointHit: true as const,
            empty: true as const,
          }
        }
        const interactiveSel = 'button, a[href], input, select, textarea, summary, [role="button"], [role="link"], [role="menuitem"], [role="option"], [role="tab"], [role="checkbox"], [role="switch"], [role="radio"], [role="combobox"], [role="gridcell"], [tabindex]:not([tabindex="-1"])'
        let target: Element = rawHit
        const interactiveAncestor = rawHit.closest(interactiveSel)
        if (interactiveAncestor) {
          target = interactiveAncestor
        }
        else {
          let cur: Element | null = rawHit
          let depth = 0
          while (cur && depth < 4) {
            if (cur instanceof HTMLElement && window.getComputedStyle(cur).cursor === 'pointer') {
              target = cur
              break
            }
            cur = cur.parentElement
            depth += 1
          }
        }
        const html = target as HTMLElement & { disabled?: boolean, value?: string }
        const norm = (s: string | null | undefined) => (s ?? '').replace(/\s+/g, ' ').trim()
        const extractOwnLabel = (el: Element): string => {
          const labelledBy = el.getAttribute('aria-labelledby')
          if (labelledBy && typeof document.getElementById === 'function') {
            const parts = labelledBy
              .split(/\s+/)
              .map(id => id ? norm(document.getElementById(id)?.textContent) : '')
              .filter(Boolean)
            if (parts.length > 0)
              return parts.join(' ')
          }
          const idAttr = el.getAttribute('id')
          if (idAttr && typeof document.querySelector === 'function') {
            const escapedId = idAttr.replace(/["\\]/g, '\\$&')
            const explicitLabel = document.querySelector(`label[for="${escapedId}"]`)
            if (explicitLabel) {
              const lblTxt = norm(explicitLabel.textContent)
              if (lblTxt)
                return lblTxt
            }
          }
          const label = typeof el.closest === 'function' ? el.closest('label') : null
          if (label) {
            if (typeof label.cloneNode === 'function') {
              const clone = label.cloneNode(true) as HTMLElement
              if (typeof clone.querySelectorAll === 'function')
                clone.querySelectorAll('input, select, textarea').forEach(child => child.remove())
              const labelTxt = norm(clone.textContent)
              if (labelTxt)
                return labelTxt
            }
            else {
              const labelTxt = norm(label.textContent)
              if (labelTxt)
                return labelTxt
            }
          }
          return ''
        }
        const tag = target.tagName.toLowerCase()
        const inputType = tag === 'input' ? (target.getAttribute('type') ?? '').trim().toLowerCase() : ''
        const isValueLabelButtonInput = tag === 'input' && /^(?:button|submit|reset|image)$/.test(inputType)
        const isButtonInput = isValueLabelButtonInput || (tag === 'input' && (inputType === 'file' || inputType === 'color'))
        const isCheckableInput = tag === 'input' && (inputType === 'checkbox' || inputType === 'radio')
        const isSliderInput = tag === 'input' && inputType === 'range'
        const inputValue = isValueLabelButtonInput ? norm(html.value || target.getAttribute('value')) : ''
        let rawValue = typeof html.value === 'string' ? html.value : (target.getAttribute('value') ?? undefined)
        if (tag === 'select')
          rawValue = (target as unknown as HTMLSelectElement).value
        const genericValue = norm(rawValue)
        const defaultTagRole = isButtonInput
          ? 'button'
          : (isCheckableInput
              ? inputType
              : (isSliderInput ? 'slider' : (tag === 'a' ? 'link' : (tag === 'textarea' ? 'textbox' : tag))))
        const role = (target.getAttribute('role') ?? defaultTagRole).toLowerCase()
        const ariaLabel = norm(target.getAttribute('aria-label'))
        const ariaDescription = norm(target.getAttribute('aria-description'))
        const textContent = tag !== 'select' ? norm(target.textContent) : ''
        const titleText = norm(target.getAttribute('title'))
        const description = (ariaDescription || titleText) || undefined
        const ownLabelText = (tag === 'select' || tag === 'input' || tag === 'textarea') ? extractOwnLabel(target) : ''
        const placeholderText = (tag === 'select' || (tag === 'input' && !isButtonInput) || tag === 'textarea')
          ? norm(target.getAttribute('placeholder'))
          : ''
        const altText = (tag === 'input' && inputType === 'image') ? norm(target.getAttribute('alt')) : ''
        let name = ariaLabel
        if (!name && isValueLabelButtonInput)
          name = inputValue
        if (!name && (ownLabelText || placeholderText))
          name = ownLabelText || placeholderText
        if (!name && altText)
          name = altText
        if (!name && tag !== 'select')
          name = textContent
        if (!name)
          name = description ?? ''
        const rect = html.getBoundingClientRect()
        return {
          __livePointHit: true as const,
          empty: false as const,
          role,
          tag,
          name,
          ownLabelText,
          ariaLabel,
          ariaDescription,
          textContent,
          titleText,
          inputValue,
          rawValue,
          genericValue,
          description,
          disabled: Boolean(html.disabled) || target.getAttribute('aria-disabled') === 'true',
          inDialog: Boolean(target.closest(arg.dlgSel)),
          inNavigation: Boolean(target.closest('header, nav, footer, [role="banner"], [role="navigation"], [role="contentinfo"]')) || undefined,
          bbox: {
            x: Math.round(rect.x),
            y: Math.round(rect.y),
            width: Math.max(1, Math.round(rect.width)),
            height: Math.max(1, Math.round(rect.height)),
          },
        }
      }, { px: x, py: y, dlgSel: UNIFIED_DIALOG_SELECTOR }).catch(() => null)

      // `V2-04` P0: Fail closed when live hit-testing fails or returns an unverified response!
      if (!hitMeta || typeof hitMeta !== 'object' || !('__livePointHit' in hitMeta)) {
        return {
          dispatched: false,
          actionSummary: 'blocked:unverified_coordinate',
          error: `Live coordinate hit-test verification failed at (${x},${y}).`,
          unexpectedEffects: ['coordinate_hit_unverified'],
          afterObservation: await snapWithDiff(),
          evidenceRefs: ['live-point:unverified'],
        }
      }
      if ('empty' in hitMeta && hitMeta.empty) {
        return undefined
      }

      const hitForbidden = findForbiddenPatternMatch(
        [hitMeta.name, hitMeta.ownLabelText, hitMeta.textContent, hitMeta.ariaLabel, hitMeta.ariaDescription, hitMeta.titleText, hitMeta.inputValue, hitMeta.genericValue, hitMeta.description],
        forbidden,
      )
      if (hitForbidden) {
        return {
          dispatched: false,
          actionSummary: `blocked:${hitForbidden}`,
          blockedByPolicy: hitForbidden,
          unexpectedEffects: ['forbidden_control_blocked'],
          afterObservation: await snapWithDiff(),
          evidenceRefs: [`live-point-policy-blocked:${hitForbidden}`],
        }
      }

      const livePointEl: AtomicUiElement = {
        ref: 'live-point-hit',
        source: 'dom',
        role: hitMeta.role,
        tag: hitMeta.tag,
        name: hitMeta.name,
        description: hitMeta.description,
        value: typeof hitMeta.rawValue === 'string' ? hitMeta.rawValue.slice(0, 80) : (hitMeta.genericValue || undefined),
        disabled: hitMeta.disabled,
        bbox: {
          x: Math.min(hitMeta.bbox.x, x),
          y: Math.min(hitMeta.bbox.y, y),
          width: Math.max(hitMeta.bbox.width, x - Math.min(hitMeta.bbox.x, x) + 1),
          height: Math.max(hitMeta.bbox.height, y - Math.min(hitMeta.bbox.y, y) + 1),
        },
        inDialog: hitMeta.inDialog,
        inNavigation: hitMeta.inNavigation,
      }
      const syntheticPointAction: AtomicUiAction = syntheticOp === 'hover'
        ? { op: 'hover', ref: 'live-point-hit' }
        : { op: 'click', ref: 'live-point-hit' }
      const pointCrossPairs: string[] = []
      for (const primaryTxt of [hitMeta.name, hitMeta.ariaLabel, hitMeta.ownLabelText, hitMeta.inputValue, hitMeta.genericValue, hitMeta.textContent]) {
        if (!primaryTxt)
          continue
        for (const auxTxt of [hitMeta.ariaDescription, hitMeta.titleText, hitMeta.description, hitMeta.genericValue]) {
          if (auxTxt && auxTxt !== primaryTxt)
            pointCrossPairs.push(`${primaryTxt} ${auxTxt}`)
        }
      }
      const pointLabels = [
        ...new Set(
          [hitMeta.name, hitMeta.ownLabelText, hitMeta.textContent, hitMeta.ariaLabel, hitMeta.ariaDescription, hitMeta.titleText, hitMeta.inputValue, hitMeta.genericValue, hitMeta.description, ...pointCrossPairs]
            .filter((s): s is string => Boolean(s && s.trim())),
        ),
      ]
      const pointConseq = checkActionConsequenceViolation(
        syntheticPointAction,
        [livePointEl],
        consequenceLexicon,
        consequencePolicy,
        preObs.viewport,
      ) ?? (pointLabels.length > 0 ? pointLabels : [hitMeta.name])
        .map(candidateName => checkActionConsequenceViolation(
          syntheticPointAction,
          [{ ...livePointEl, name: candidateName, description: hitMeta.description }],
          consequenceLexicon,
          consequencePolicy,
          preObs.viewport,
        ))
        .find(Boolean)
      if (pointConseq) {
        const tag = `consequence_blocked:${pointConseq.consequence}`
        return {
          dispatched: false,
          actionSummary: `blocked:${tag}`,
          error: `Coordinate (${x},${y}) hit live target blocked by consequencePolicy (${pointConseq.consequence}): ${pointConseq.label}`,
          unexpectedEffects: [tag],
          afterObservation: await snapWithDiff(),
          evidenceRefs: [`live-point-consequence-blocked:${pointConseq.consequence}:${pointConseq.label}`],
        }
      }
      return undefined
    }

    let actionSummary = String(action.op)
    try {
      switch (action.op) {
        case 'wait': {
          const waitMs = Math.min(5000, Math.max(150, action.ms))
          await page.waitForTimeout(waitMs)
          actionSummary = `wait(${waitMs}ms)`
          const afterWait = await snapWithDiff()
          return {
            dispatched: true,
            actionSummary,
            afterObservation: afterWait,
            evidenceRefs: [`act:wait:${afterWait.surfaceHash}`],
          }
        }
        case 'press_key': {
          const key = normalizeKeyboardKey(action.key)
          const repeat = Math.min(4, Math.max(1, Math.floor(action.repeat ?? 1)))
          for (let i = 0; i < repeat; i++) {
            await page.keyboard.press(key)
            await page.waitForTimeout(80)
          }
          actionSummary = repeat > 1 ? `press_key(${key}x${repeat})` : `press_key(${key})`
          break
        }
        case 'click': {
          if (action.ref) {
            const loc = await resolveRefLocator(action.ref)
            if (!loc) {
              const blockedRes = await buildRebindBlockedResult(action.ref, `click:${action.ref}`)
              if (blockedRes)
                return blockedRes
              return {
                dispatched: false,
                actionSummary: `click:${action.ref}`,
                error: `Element ${action.ref} is not visible or enabled.`,
                ...(lastRefAsyncDisabled ? { unexpectedEffects: ['async_ui_advanced_before_action'] } : {}),
                afterObservation: await snapWithDiff(),
                evidenceRefs: [`dom:ref_unavailable:${action.ref}`],
              }
            }
            const targetEl = preObs.elements.find(e => e.ref === action.ref)
            await loc.scrollIntoViewIfNeeded?.({ timeout: 1500 }).catch(() => undefined)
            const liveCommitViolation = await verifyLiveLocatorBeforeCommit(loc, action.ref)
            if (liveCommitViolation)
              return liveCommitViolation
            if (action.doubleClick) {
              await loc.dblclick({ timeout: 2500 })
            }
            else {
              try {
                await loc.click({ timeout: 2500 })
              }
              catch (clickErr) {
                const [stillVisible, stillEnabled] = await Promise.all([
                  loc.isVisible().catch(() => false),
                  loc.isEnabled().catch(() => false),
                ])
                if (!stillVisible || !stillEnabled) {
                  return {
                    dispatched: false,
                    actionSummary: `click:${action.ref}`,
                    error: `Element ${action.ref} became unavailable during click.`,
                    unexpectedEffects: ['async_ui_advanced_before_action'],
                    afterObservation: await snapWithDiff(),
                    evidenceRefs: [`dom:async_unavailable:${action.ref}`],
                  }
                }
                return {
                  dispatched: false,
                  actionSummary: `click:${action.ref}`,
                  error: `Element ${action.ref} click was occluded or intercepted: ${clickErr instanceof Error ? clickErr.message : String(clickErr)}`,
                  unexpectedEffects: ['click_occluded_or_intercepted'],
                  afterObservation: await snapWithDiff(),
                  evidenceRefs: [`dom:click_occluded:${action.ref}`],
                }
              }
            }
            actionSummary = `click(${targetEl?.name || action.ref})`
          }
          else if (action.x !== undefined && action.y !== undefined) {
            const pointViolation = await verifyLiveCoordinateBeforeCommit(action.x, action.y, 'click')
            if (pointViolation)
              return pointViolation
            if (action.doubleClick) {
              await page.mouse.dblclick(action.x, action.y)
            }
            else {
              await page.mouse.move(action.x, action.y)
              await page.mouse.click(action.x, action.y)
            }
            actionSummary = `click(${action.x},${action.y})`
          }
          break
        }
        case 'hover': {
          if (action.ref) {
            const loc = await resolveRefLocator(action.ref)
            if (!loc) {
              const blockedRes = await buildRebindBlockedResult(action.ref, `hover:${action.ref}`)
              if (blockedRes)
                return blockedRes
              return {
                dispatched: false,
                actionSummary: `hover:${action.ref}`,
                error: `Element ${action.ref} not available.`,
                afterObservation: await snapWithDiff(),
                evidenceRefs: [`dom:ref_unavailable:${action.ref}`],
              }
            }
            const liveHoverViolation = await verifyLiveLocatorBeforeCommit(loc, action.ref)
            if (liveHoverViolation)
              return liveHoverViolation
            await loc.hover()
            actionSummary = `hover(${action.ref})`
          }
          else if (action.x !== undefined && action.y !== undefined) {
            const hoverPointViolation = await verifyLiveCoordinateBeforeCommit(action.x, action.y, 'hover')
            if (hoverPointViolation)
              return hoverPointViolation
            await page.mouse.move(action.x, action.y)
            actionSummary = `hover(${action.x},${action.y})`
          }
          break
        }
        case 'select': {
          const loc = await resolveRefLocator(action.ref)
          if (!loc) {
            const blockedRes = await buildRebindBlockedResult(action.ref, `select:${action.ref}`)
            if (blockedRes)
              return blockedRes
            return {
              dispatched: false,
              actionSummary: `select:${action.ref}`,
              error: `Select element ${action.ref} not available.`,
              afterObservation: await snapWithDiff(),
              evidenceRefs: [`dom:ref_unavailable:${action.ref}`],
            }
          }
          const liveSelectViolation = await verifyLiveLocatorBeforeCommit(loc, action.ref)
          if (liveSelectViolation)
            return liveSelectViolation

          // `R2-10`: Resolve option by `value` vs `label` read-only BEFORE dispatching a single commit!
          const selectMode = await loc.evaluate((rawEl: unknown, desired: string) => {
            if (!rawEl || typeof rawEl !== 'object' || !('options' in (rawEl as Record<string, unknown>)))
              return 'value' as const
            const opts = Array.from((rawEl as HTMLSelectElement).options ?? [])
            if (opts.some(o => o.value === desired))
              return 'value' as const
            const normDesired = desired.replace(/\s+/g, ' ').trim()
            if (opts.some(o => (o.label || o.text || '').replace(/\s+/g, ' ').trim() === normDesired))
              return 'label' as const
            return 'not_found' as const
          }, action.value).catch(() => 'value' as const)

          if (selectMode === 'not_found') {
            return {
              dispatched: false,
              actionSummary: `select:${action.ref}`,
              error: `Option "${action.value}" not found on select element ${action.ref}.`,
              afterObservation: await snapWithDiff(),
              evidenceRefs: [`dom:select_option_missing:${action.ref}`],
            }
          }
          await loc.selectOption(selectMode === 'label' ? { label: action.value } : action.value)
          actionSummary = `select(${action.ref}=${action.value})`
          break
        }
        case 'type': {
          const textInputs = preObs.elements.filter(el =>
            !el.disabled
            && el.source !== 'ocr'
            && el.source !== 'detector'
            && (
              el.role.toLowerCase() === 'textbox'
              || el.role.toLowerCase() === 'searchbox'
              || el.tag.toLowerCase() === 'input'
              || el.tag.toLowerCase() === 'textarea'
            ),
          )
          if (action.ref) {
            const loc = await resolveRefLocator(action.ref)
            if (!loc) {
              const blockedRes = await buildRebindBlockedResult(action.ref, `type:${action.ref}`)
              if (blockedRes)
                return blockedRes
              return {
                dispatched: false,
                actionSummary: `type:${action.ref}`,
                error: `Input element ${action.ref} not available.`,
                afterObservation: await snapWithDiff(),
                evidenceRefs: [`dom:ref_unavailable:${action.ref}`],
              }
            }
            const liveTypeViolation = await verifyLiveLocatorBeforeCommit(loc, action.ref)
            if (liveTypeViolation)
              return liveTypeViolation
            await loc.fill(action.text)
          }
          else {
            const activeIsEditable = await page.evaluate(() => {
              const active = document.activeElement as HTMLElement | null
              if (!active)
                return false
              if (active.isContentEditable)
                return true
              const tag = active.tagName.toLowerCase()
              if (tag === 'textarea')
                return true
              if (tag === 'input') {
                const inputType = ((active as HTMLInputElement).type || 'text').toLowerCase()
                return !['button', 'checkbox', 'radio', 'submit', 'reset', 'file', 'image', 'color', 'range', 'hidden'].includes(inputType)
              }
              return false
            }).catch(() => false)

            if (textInputs.length >= 2 && !activeIsEditable) {
              return {
                dispatched: false,
                actionSummary: 'type:missing_ref',
                error: 'Multiple input elements visible; specify action.ref for op="type".',
                afterObservation: await snapWithDiff(),
                evidenceRefs: ['dom:type_ambiguous_missing_ref'],
              }
            }
            if (textInputs.length === 1 && !activeIsEditable) {
              const soleRef = textInputs[0]!.ref
              const loc = await resolveRefLocator(soleRef)
              if (!loc) {
                const blockedRes = await buildRebindBlockedResult(soleRef, `type:${soleRef}`)
                if (blockedRes)
                  return blockedRes
                return {
                  dispatched: false,
                  actionSummary: `type:${soleRef}`,
                  error: `Sole input element ${soleRef} is no longer available; refusing blind keyboard type.`,
                  afterObservation: await snapWithDiff(),
                  evidenceRefs: [`dom:ref_unavailable:${soleRef}`],
                }
              }
              const liveSoleViolation = await verifyLiveLocatorBeforeCommit(loc, soleRef)
              if (liveSoleViolation)
                return liveSoleViolation
              await loc.fill(action.text)
            }
            else if ((activeIsEditable || (textInputs.length === 0 && preObs.hasCanvas)) && page.keyboard.type) {
              await page.keyboard.type(action.text)
            }
            else {
              return {
                dispatched: false,
                actionSummary: 'type:no_editable_focus',
                error: 'No editable input element or focused editable node available for op="type".',
                afterObservation: await snapWithDiff(),
                evidenceRefs: ['dom:type_no_editable_focus'],
              }
            }
          }
          const nonCanvasEnabledControls = preObs.elements.filter(
            el => !el.disabled && el.source !== 'ocr' && el.source !== 'detector' && el.tag.toLowerCase() !== 'canvas',
          )
          const shouldImplicitSubmit = action.submit === undefined
            && textInputs.length === 1
            && nonCanvasEnabledControls.length === 1
            && nonCanvasEnabledControls[0]!.ref === textInputs[0]!.ref
          if (action.submit === true || shouldImplicitSubmit)
            await page.keyboard.press('Enter')
          actionSummary = `type("${action.text.slice(0, 24)}")`
          break
        }
        case 'scroll': {
          const dx = action.deltaX ?? 0
          const dy = action.deltaY ?? 320
          // Resolve `action.ref` first if provided so rebound `data-airi-ref` attributes are attached
          if (action.ref)
            await resolveRefLocator(action.ref)

          const scrollDomRes = await page.evaluate(
            executeModalAwareDomScrollInBrowser,
            { ref: action.ref, dx, dy, dialogSelector: UNIFIED_DIALOG_SELECTOR },
          ).catch((): Partial<ModalAwareDomScrollResult> & { evalFailed: true } => ({
            evalFailed: true,
          }))

          const hasValidStatus = Boolean(
            scrollDomRes
            && typeof scrollDomRes === 'object'
            && (
              scrollDomRes.status === 'scrolled'
              || scrollDomRes.status === 'boundary'
              || scrollDomRes.status === 'blocked_outside_dialog'
              || scrollDomRes.status === 'wheel_fallback'
            ),
          )
          const hasValidWheelFallbackPoint = scrollDomRes?.wheelFallbackPoint === undefined || (
            scrollDomRes.wheelFallbackPoint !== null
            && typeof scrollDomRes.wheelFallbackPoint === 'object'
            && typeof scrollDomRes.wheelFallbackPoint.x === 'number'
            && Number.isFinite(scrollDomRes.wheelFallbackPoint.x)
            && typeof scrollDomRes.wheelFallbackPoint.y === 'number'
            && Number.isFinite(scrollDomRes.wheelFallbackPoint.y)
          )

          if (
            !scrollDomRes
            || typeof scrollDomRes !== 'object'
            || ('evalFailed' in scrollDomRes && scrollDomRes.evalFailed)
            || typeof scrollDomRes.handledInDom !== 'boolean'
            || typeof scrollDomRes.moved !== 'boolean'
            || !hasValidStatus
            || !hasValidWheelFallbackPoint
          ) {
            return {
              dispatched: false,
              actionSummary: `blocked:unverified_scroll(${dx},${dy})`,
              error: 'Live DOM scroll evaluation failed or returned malformed result; refusing blind wheel fallback.',
              unexpectedEffects: ['scroll_target_unverified'],
              afterObservation: await snapWithDiff(),
              evidenceRefs: [`dom:scroll_unverified:${dx},${dy}`],
            }
          }

          if (scrollDomRes.status === 'blocked_outside_dialog') {
            return {
              dispatched: false,
              actionSummary: `scroll:${action.ref ?? 'outside_dialog'}`,
              error: `Scroll target ${action.ref ?? ''} lies outside the active modal dialog.`,
              unexpectedEffects: ['scroll_outside_active_dialog'],
              afterObservation: await snapWithDiff(),
              evidenceRefs: [`dom:scroll_outside_active_dialog:${action.ref ?? ''}`],
            }
          }

          if (scrollDomRes.status === 'boundary' || (scrollDomRes.handledInDom && !scrollDomRes.moved)) {
            return {
              dispatched: false,
              actionSummary: `scroll_boundary(${dx},${dy})`,
              error: 'Scroll container is already at its directional scroll boundary.',
              unexpectedEffects: ['scroll_at_boundary'],
              afterObservation: await snapWithDiff(),
              evidenceRefs: [`dom:scroll_boundary:${dx},${dy}`],
            }
          }

          if (scrollDomRes.status === 'scrolled' && scrollDomRes.handledInDom && scrollDomRes.moved) {
            actionSummary = `scroll(${dx},${dy})`
            break
          }

          if (scrollDomRes.status === 'wheel_fallback' && scrollDomRes.handledInDom === false) {
            if (preObs.hasActiveDialog && !scrollDomRes.wheelFallbackPoint) {
              return {
                dispatched: false,
                actionSummary: `scroll(${dx},${dy})`,
                error: 'Active modal dialog present without verifiable scroll container or wheel target point.',
                unexpectedEffects: ['scroll_modal_target_unverified'],
                afterObservation: await snapWithDiff(),
                evidenceRefs: ['dom:scroll_modal_unverified'],
              }
            }
            if (scrollDomRes.wheelFallbackPoint) {
              await page.mouse.move(
                scrollDomRes.wheelFallbackPoint.x,
                scrollDomRes.wheelFallbackPoint.y,
              )
            }
            await page.mouse.wheel(dx, dy)
            actionSummary = `scroll(${dx},${dy})`
            break
          }

          return {
            dispatched: false,
            actionSummary: `blocked:unverified_scroll(${dx},${dy})`,
            error: 'Live DOM scroll evaluation returned contradictory status/handledInDom state; refusing blind wheel fallback.',
            unexpectedEffects: ['scroll_target_unverified'],
            afterObservation: await snapWithDiff(),
            evidenceRefs: [`dom:scroll_unverified:${dx},${dy}`],
          }
        }
        case 'drag': {
          const resolveCenter = async (ref?: string, x?: number, y?: number) => {
            if (x !== undefined && y !== undefined)
              return { x, y }
            if (!ref)
              return undefined
            const el = preObs.elements.find(item => item.ref === ref)
            return el
              ? { x: Math.round(el.bbox.x + el.bbox.width / 2), y: Math.round(el.bbox.y + el.bbox.height / 2) }
              : undefined
          }
          const fromPt = await resolveCenter(action.fromRef, action.fromX, action.fromY)
          const toPt = await resolveCenter(action.toRef, action.toX, action.toY)
          if (!fromPt || !toPt) {
            return {
              dispatched: false,
              actionSummary: 'drag:missing_endpoints',
              error: 'Drag requires valid source and destination.',
              afterObservation: await snapWithDiff(),
              evidenceRefs: ['dom:drag_missing_endpoints'],
            }
          }
          const fromPointViolation = await verifyLiveCoordinateBeforeCommit(fromPt.x, fromPt.y, 'click')
          if (fromPointViolation)
            return fromPointViolation
          const toPointViolation = await verifyLiveCoordinateBeforeCommit(toPt.x, toPt.y, 'click')
          if (toPointViolation)
            return toPointViolation
          await page.mouse.move(fromPt.x, fromPt.y)
          let mousePressed = false
          try {
            await page.mouse.down()
            mousePressed = true
            await page.mouse.move(toPt.x, toPt.y, { steps: 10 })
            await page.mouse.up()
            mousePressed = false
          }
          finally {
            if (mousePressed)
              await page.mouse.up().catch(() => undefined)
          }
          actionSummary = `drag(${fromPt.x},${fromPt.y}->${toPt.x},${toPt.y})`
          break
        }
      }
    }
    catch (err) {
      return {
        dispatched: false,
        actionSummary,
        error: err instanceof Error ? err.message : String(err),
        afterObservation: await snapWithDiff(),
        evidenceRefs: ['dom:action_error'],
      }
    }

    await page.waitForTimeout(execParams.settleMs ?? 550)
    let afterObs = await snapshotDom()
    const settleDeadline = Date.now() + 2000
    while (afterObs.surfaceHash === preObs.surfaceHash && Date.now() < settleDeadline) {
      await page.waitForTimeout(250)
      afterObs = await snapshotDom()
    }

    const countEnabled = (o: AtomicSurfaceObservation) => o.elements.filter(el => !el.disabled && !el.inNavigation).length
    const countDisabled = (o: AtomicSurfaceObservation) => o.elements.filter(el => el.disabled && !el.inNavigation).length
    const countEnabledDialog = (o: AtomicSurfaceObservation) => o.elements.filter(el => !el.disabled && el.inDialog).length
    const preEnabled = countEnabled(preObs)
    const preDisabled = countDisabled(preObs)
    const isSevereBusy = (o: AtomicSurfaceObservation) =>
      (preEnabled >= 3 && countEnabled(o) <= 1)
      || (o.hasActiveDialog && countEnabledDialog(o) === 0)
    if (isSevereBusy(afterObs)) {
      const busyDeadline = Date.now() + 2400
      while (isSevereBusy(afterObs) && Date.now() < busyDeadline) {
        await page.waitForTimeout(300)
        afterObs = await snapshotDom()
      }
    }
    else if (
      execParams.action.op === 'click'
      && preEnabled >= 6
      && countEnabled(afterObs) <= preEnabled - 2
      && countDisabled(afterObs) > preDisabled
    ) {
      const dippedEnabled = countEnabled(afterObs)
      const settleDipDeadline = Date.now() + 1800
      while (
        countEnabled(afterObs) <= dippedEnabled
        && countDisabled(afterObs) > preDisabled
        && countEnabledDialog(afterObs) === 0
        && Date.now() < settleDipDeadline
      ) {
        await page.waitForTimeout(300)
        afterObs = await snapshotDom()
      }
    }

    afterObs.diffFromPrevious = computeAtomicUiDiff(preObs, afterObs)
    const pureCanvasPointerNoEffect = pureCanvasSurface
      && (action.op === 'click' || action.op === 'hover')
      && afterObs.surfaceHash === preObs.surfaceHash
      && !afterObs.diffFromPrevious.changed
    if (pureCanvasPointerNoEffect) {
      consecutivePureCanvasNoEffectClicks += 1
    }
    else {
      consecutivePureCanvasNoEffectClicks = 0
    }
    const pureCanvasKeyboardProbeRefs = pureCanvasPointerNoEffect && consecutivePureCanvasNoEffectClicks >= 2
      ? ['canvas:pointer_no_effect', 'canvas:suggest_keyboard_probe']
      : []
    if (pureCanvasKeyboardProbeRefs.length > 0) {
      afterObs.evidenceRefs = [...afterObs.evidenceRefs, ...pureCanvasKeyboardProbeRefs]
    }
    previousObservation = afterObs
    return {
      dispatched: true,
      actionSummary,
      ...(lastRefRebound ? { refRebound: lastRefRebound } : {}),
      afterObservation: afterObs,
      evidenceRefs: [
        `act:${afterObs.surfaceHash}`,
        ...(lastRefRebound ? [`dom:ref_rebound:${lastRefRebound.from}->${lastRefRebound.to}:d=${lastRefRebound.distance}`] : []),
        ...pureCanvasKeyboardProbeRefs,
      ],
    }
  }

  const checkpointSlots = new Map<string, {
    url: string
    origin: string
    localStorageAvailable: boolean
    sessionStorageAvailable: boolean
    localStorageEntries: Array<[string, string]>
    sessionStorageEntries: Array<[string, string]>
    hasAppSaveHook: boolean
    appState?: unknown
  }>()
  let checkpointSeq = 0

  const checkpoint: AtomicSurfaceDriver['checkpoint'] = async (label) => {
    const clean = label.replace(/[^\w-]+/g, '-').replace(/^-|-$/g, '').slice(0, 24) || 'slot'
    const slotId = `cp-${++checkpointSeq}-${clean}`
    const snap = await page.evaluate(() => {
      const win = window as unknown as { __airiSaveState?: () => unknown }
      let ls: Array<[string, string]> = []
      let ss: Array<[string, string]> = []
      let lsAvailable = false
      let ssAvailable = false
      try {
        const storage = window.localStorage
        const keys: Array<[string, string]> = []
        for (let i = 0; i < storage.length; i++) {
          const k = storage.key(i)
          if (k !== null)
            keys.push([k, storage.getItem(k) ?? ''])
        }
        ls = keys
        lsAvailable = true
      }
      catch {
        // file:// or sandboxed context without localStorage
      }
      try {
        const storage = window.sessionStorage
        const keys: Array<[string, string]> = []
        for (let i = 0; i < storage.length; i++) {
          const k = storage.key(i)
          if (k !== null)
            keys.push([k, storage.getItem(k) ?? ''])
        }
        ss = keys
        ssAvailable = true
      }
      catch {
        // file:// or sandboxed context without sessionStorage
      }
      const hasAppSaveHook = typeof win.__airiSaveState === 'function'
      return {
        url: window.location.href,
        origin: window.location.origin,
        localStorageAvailable: lsAvailable,
        sessionStorageAvailable: ssAvailable,
        localStorageEntries: ls,
        sessionStorageEntries: ss,
        hasAppSaveHook,
        appState: hasAppSaveHook ? win.__airiSaveState!() : undefined,
      }
    })
    checkpointSlots.set(slotId, snap)
    return { slotId }
  }

  const restore: AtomicSurfaceDriver['restore'] = async (slotId) => {
    const snap = checkpointSlots.get(slotId)
    if (!snap)
      throw new Error(`Unknown web checkpoint slotId: ${slotId}`)
    const currentUrl = await page.evaluate(() => window.location.href)
    if (currentUrl !== snap.url)
      await page.goto(snap.url, { waitUntil: 'domcontentloaded', timeout: 30000 })

    const restoreEval = await page.evaluate(async (payload) => {
      if (payload.origin && payload.origin !== 'null' && window.location.origin !== payload.origin) {
        return {
          ok: false as const,
          error: `Origin mismatch during checkpoint restore: expected "${payload.origin}", got "${window.location.origin}".`,
        }
      }

      if (payload.localStorageAvailable) {
        try {
          window.localStorage.clear()
          for (const [k, val] of payload.localStorageEntries)
            window.localStorage.setItem(k, val)
          if (
            window.localStorage.length !== payload.localStorageEntries.length
            || payload.localStorageEntries.some(([k, val]) => window.localStorage.getItem(k) !== val)
          ) {
            return {
              ok: false as const,
              error: `localStorage readback verification mismatch after restore (expected ${payload.localStorageEntries.length} exact entries, got ${window.localStorage.length}).`,
            }
          }
        }
        catch (err) {
          return {
            ok: false as const,
            error: `Failed to restore localStorage: ${err instanceof Error ? err.message : String(err)}`,
          }
        }
      }

      if (payload.sessionStorageAvailable) {
        try {
          window.sessionStorage.clear()
          for (const [k, val] of payload.sessionStorageEntries)
            window.sessionStorage.setItem(k, val)
          if (
            window.sessionStorage.length !== payload.sessionStorageEntries.length
            || payload.sessionStorageEntries.some(([k, val]) => window.sessionStorage.getItem(k) !== val)
          ) {
            return {
              ok: false as const,
              error: `sessionStorage readback verification mismatch after restore (expected ${payload.sessionStorageEntries.length} exact entries, got ${window.sessionStorage.length}).`,
            }
          }
        }
        catch (err) {
          return {
            ok: false as const,
            error: `Failed to restore sessionStorage: ${err instanceof Error ? err.message : String(err)}`,
          }
        }
      }

      const win = window as unknown as { __airiLoadState?: (state: unknown) => boolean | Promise<boolean> | void }
      if (typeof win.__airiLoadState === 'function') {
        if (payload.hasAppSaveHook || payload.appState !== undefined) {
          const loadResult = await win.__airiLoadState(payload.appState)
          if (loadResult === false) {
            return {
              ok: false as const,
              error: 'Application rejected checkpoint restore (__airiLoadState returned false).',
            }
          }
          return { ok: true as const, restoredInPlaceByHook: true }
        }
      }
      else if (payload.hasAppSaveHook) {
        return {
          ok: false as const,
          error: 'Checkpoint required __airiLoadState hook, which is missing on target page.',
        }
      }

      return { ok: true as const, restoredInPlaceByHook: false }
    }, snap)

    if (!restoreEval.ok)
      throw new Error(restoreEval.error)

    // `R2-11`: Whenever no in-place `__airiLoadState` hook handled restoration, ALWAYS re-navigate / reload
    // AFTER writing `localStorage` and `sessionStorage` (covering empty-storage rollback, sessionStorage-only
    // checkpoints, and cross-URL navigation where storage had not yet been written during initial goto!).
    if (!restoreEval.restoredInPlaceByHook) {
      if (!snap.localStorageAvailable && !snap.sessionStorageAvailable && !snap.hasAppSaveHook) {
        throw new Error(`Cannot verify web checkpoint restore for "${slotId}": neither Web Storage nor __airiLoadState is available.`)
      }
      await page.goto(snap.url, { waitUntil: 'domcontentloaded', timeout: 30000 })
    }

    await page.waitForTimeout(180)
    // `V2-07`: UNCONDITIONALLY re-verify final URL, origin, and state/storage AFTER restore + settle
    // (including when `__airiLoadState` hook handled restoration!) so hook-induced redirects or storage drift fail closed!
    const postRestoreVerified = await page.evaluate(async (arg: {
      __postRestoreVerify: true
      snap: typeof snap
      restoredInPlaceByHook: boolean
    }) => {
      const s = arg.snap
      if ((s.origin && s.origin !== 'null' && window.location.origin !== s.origin) || window.location.href !== s.url)
        return false
      const win = window as unknown as { __airiVerifyState?: (state: unknown) => boolean | Promise<boolean> }
      if (arg.restoredInPlaceByHook && typeof win.__airiVerifyState === 'function') {
        const hookVerified = Boolean(await win.__airiVerifyState(s.appState))
        if (!hookVerified)
          return false
      }
      const lsOk = !s.localStorageAvailable || (
        window.localStorage.length === s.localStorageEntries.length
        && s.localStorageEntries.every(([k, v]) => window.localStorage.getItem(k) === v)
      )
      const ssOk = !s.sessionStorageAvailable || (
        window.sessionStorage.length === s.sessionStorageEntries.length
        && s.sessionStorageEntries.every(([k, v]) => window.sessionStorage.getItem(k) === v)
      )
      return lsOk && ssOk
    }, { __postRestoreVerify: true as const, snap, restoredInPlaceByHook: restoreEval.restoredInPlaceByHook })
    if (!postRestoreVerified) {
      throw new Error(`Checkpoint post-restore verification failed for "${slotId}".`)
    }
    // `R2-11`: Clear `previousObservation` before observing restored state so no cross-worldline fake diff is synthesized!
    previousObservation = undefined
    consecutivePureCanvasNoEffectClicks = 0
    const observation = await observe({ includeScreenshot: false })
    return { observation }
  }

  return {
    capabilities: {
      driverId: 'web-playwright',
      clockModel: 'turn_based_dom',
      inputModes: ['dom_ref', 'pointer', 'keyboard', 'text'],
      nativeLayers: ['text', 'elements'],
      checkpoint: {
        maxSlots: 8,
        supportsBranchTree: true,
      },
      supportsRegionScreenshot: true,
      supportsOcr: Boolean(ocrUrl),
      supportsSaveLoad: true,
    },
    observe,
    executeAction,
    captureScreenshot,
    checkpoint,
    restore,
    ...(readVisibleText ? { readVisibleText } : {}),
  }
}

export interface WebPageHydrationSettleResult {
  readonly hydrated: boolean
  readonly polls: number
  readonly extraWaitMs: number
  readonly enabledInteractiveCount: number
  readonly disabledButtonCount: number
}

/**
 * Generic SPA hydration settle helper (`M14-1D`, `I2 = 0`):
 * After the base `initialSettleMs` (default `600ms`), checks whether visible non-navigation
 * primary buttons are still all `disabled` or the page still declares `aria-busy="true"`.
 * When interactive controls are already enabled, incurs `0ms` extra latency; otherwise waits
 * in short `pollIntervalMs` (`300ms`) increments up to `maxExtraWaitMs` (`2400ms`).
 */
export async function waitForWebPageHydrationSettle(
  page: Pick<WebPage, 'evaluate' | 'waitForTimeout'>,
  options: {
    initialSettleMs?: number
    maxExtraWaitMs?: number
    pollIntervalMs?: number
  } = {},
): Promise<WebPageHydrationSettleResult> {
  const initialSettleMs = Math.max(0, options.initialSettleMs ?? 600)
  const maxExtraWaitMs = Math.max(0, Math.min(5000, options.maxExtraWaitMs ?? 2400))
  const pollIntervalMs = Math.max(50, Math.min(1000, options.pollIntervalMs ?? 300))

  if (initialSettleMs > 0)
    await page.waitForTimeout(initialSettleMs)

  const inspectReadiness = async () => page.evaluate(() => {
    const isVisible = (el: Element): boolean => {
      if (!(el instanceof HTMLElement))
        return false
      const st = window.getComputedStyle(el)
      if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0')
        return false
      const r = el.getBoundingClientRect()
      return r.width > 0 && r.height > 0
    }
    const inNavChrome = (el: Element): boolean => Boolean(el.closest('nav, header, [role="navigation"], [role="banner"]'))
    const hasCanvas = Boolean(document.querySelector('canvas'))
    const busyNodes = Array.from(document.querySelectorAll('[aria-busy="true"], [role="progressbar"]'))
    const hasLoadingIndicator = busyNodes.some(isVisible)
    const controls = Array.from(document.querySelectorAll('button, [role="button"], input:not([type="hidden"]), select, textarea'))
    let enabledInteractiveCount = 0
    let disabledButtonCount = 0
    for (const el of controls) {
      if (!isVisible(el) || inNavChrome(el))
        continue
      const htmlEl = el as HTMLButtonElement
      const isDisabled = Boolean(htmlEl.disabled) || el.getAttribute('aria-disabled') === 'true'
      if (isDisabled) {
        if (el.tagName.toLowerCase() === 'button' || el.getAttribute('role') === 'button')
          disabledButtonCount += 1
      }
      else {
        enabledInteractiveCount += 1
      }
    }
    return {
      hasCanvas,
      hasLoadingIndicator,
      enabledInteractiveCount,
      disabledButtonCount,
    }
  }).catch(() => ({
    hasCanvas: false,
    hasLoadingIndicator: false,
    enabledInteractiveCount: 1,
    disabledButtonCount: 0,
  }))

  let extraWaitMs = 0
  let polls = 0
  let lastSnap = await inspectReadiness()
  polls += 1

  const isHydrated = (snap: typeof lastSnap): boolean => {
    if (snap.disabledButtonCount > 0 && snap.enabledInteractiveCount === 0)
      return false
    if (snap.hasLoadingIndicator && snap.enabledInteractiveCount === 0 && !snap.hasCanvas)
      return false
    return true
  }

  while (!isHydrated(lastSnap) && extraWaitMs < maxExtraWaitMs) {
    const stepMs = Math.min(pollIntervalMs, maxExtraWaitMs - extraWaitMs)
    await page.waitForTimeout(stepMs)
    extraWaitMs += stepMs
    lastSnap = await inspectReadiness()
    polls += 1
  }

  return {
    hydrated: isHydrated(lastSnap),
    polls,
    extraWaitMs,
    enabledInteractiveCount: lastSnap.enabledInteractiveCount,
    disabledButtonCount: lastSnap.disabledButtonCount,
  }
}
